"""Read-only replay of a completed Part 2 run and its corresponding feature cache."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import faiss
import numpy as np

from part1_baseline.config import CATEGORIES, SHOTS, SEEDS
from part2_anomalydino.protocol import feature_cache_from_manifest, load_references
from .core import calibration, heat_calibration, heat_strength, local_peak, opaque_id

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_source_checksum(path, expected):
    """Accept only byte-identical code modulo Windows/Git line-ending conversion."""
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    candidates = {"raw": hashlib.sha256(raw).hexdigest(),
                  "CRLF_to_LF": hashlib.sha256(lf).hexdigest(),
                  "LF_to_CRLF": hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
    if expected not in candidates.values():
        raise ValueError(f"Original Part 2 source identity mismatch: {path}")
    return next(name for name, digest in candidates.items() if digest == expected)


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def top_score(patch):
    flat = np.asarray(patch, dtype=np.float32).ravel()
    k = max(1, int(.01 * len(flat)))
    return float(np.mean(np.partition(flat, -k)[-k:]))


class CacheReader:
    """No mkdir, no extraction, no silent cache creation."""
    def __init__(self, folder, manifest):
        self.folder = Path(folder)
        identity = read_json(self.folder / "identity.json")
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        if self.folder.name != fingerprint or any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("Cache identity does not match original Part 2 run")
        self.identity = identity
        self.hashes = {}
        self.used = {}

    def get(self, path, angle=None, features=False):
        path = Path(path)
        if path not in self.hashes:
            self.hashes[path] = sha256(path)
        key = hashlib.sha256(f"{self.hashes[path]}|{angle}".encode()).hexdigest()
        target = self.folder / (key + ".npz")
        if not target.is_file():
            raise FileNotFoundError(f"Frozen feature cache missing: {path}, angle={angle}")
        with np.load(target, allow_pickle=False) as item:
            mask, grid = item["mask"], item["grid"]
            if mask.dtype != np.bool_ or mask.shape != (1024,) or tuple(grid) != (32, 32):
                raise ValueError(f"Invalid foreground/grid at {target}")
            result = {"mask": mask, "grid": grid}
            if features:
                values = item["features"]
                if values.shape != (1024, 384) or values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid features at {target}")
                result["features"] = values
        self.used[key] = target.stat().st_size
        return result

    def index(self, paths):
        banks = [self.get(path, angle, True)["features"] for path in paths for angle in range(0, 360, 45)]
        vectors = np.ascontiguousarray(np.concatenate(banks), dtype=np.float32)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatL2(384)
        index.add(vectors)
        return index

    def patch(self, path, index):
        item = self.get(path, features=True)
        mask = item["mask"]
        output = np.zeros(1024, dtype=np.float32)
        if mask.any():
            query = np.ascontiguousarray(item["features"][mask], dtype=np.float32)
            faiss.normalize_L2(query)
            output[mask] = index.search(query, 1)[0][:, 0] / 2
        return output.reshape(32, 32), mask.reshape(32, 32)


def prepare(data_root, part2, feature_cache, out, references):
    data_root, part2, out = Path(data_root), Path(part2), Path(out)
    if (out / "input_manifest.json").exists():
        raise FileExistsError("Prepared inputs already exist; use a fresh output folder")
    manifest = read_json(part2 / "run_manifest.json")
    reference_path = Path(references)
    refs = load_references(reference_path, data_root)
    if sha256(reference_path) != manifest["manifest_sha256"]:
        raise ValueError("Reference manifest checksum mismatch")
    if refs != read_json(part2 / "references.json"):
        raise ValueError("Part 2 serialized reference copy differs from original manifest")
    source_normalization = {}
    for key, path in (("backend_sha256", "part2_anomalydino/backend.py"),
                      ("runner_sha256", "part2_anomalydino/runner.py"),
                      ("metrics_sha256", "part1_baseline/metrics.py")):
        source_normalization[path] = verify_source_checksum(ROOT / path, manifest[key])
    non_identity = {"run_id", "source_commit", "source_dirty", "python", "platform", "cpu", "command"}
    identity = {k: v for k, v in manifest.items() if k not in non_identity}
    if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != manifest["run_id"]:
        raise ValueError("Original run_id identity mismatch")
    if feature_cache is None:
        feature_cache = feature_cache_from_manifest(manifest)
    cache = CacheReader(feature_cache, manifest)
    faiss.omp_set_num_threads(4)
    protocol_sha = sha256(ROOT / "config/part3_protocol.json")
    source_hashes, truth, measurements = {}, [], []
    max_delta, total_rows = 0., 0
    start_all = time.perf_counter()
    for category in CATEGORIES:
        train = data_root / category / "train/good"
        cal_names = sorted(p.name for p in train.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:20]
        for shot in SHOTS:
            for seed in SEEDS:
                stem = f"{category}_shot{shot}_seed{seed}"
                started = time.perf_counter()
                meta_path, csv_path = part2 / f"{stem}.json", part2 / f"{stem}_scores.csv"
                meta = read_json(meta_path)
                if meta["run_id"] != manifest["run_id"] or meta["reference_files"] != refs[category][f"shot{shot}_seed{seed}"]:
                    raise ValueError(f"Run/reference mismatch: {stem}")
                if meta["calibration_files"] != cal_names or set(cal_names) & set(meta["reference_files"]):
                    raise ValueError(f"Calibration split mismatch: {stem}")
                stats = calibration(meta["calibration_scores"])
                if not np.isclose(stats["threshold"], meta["threshold"], atol=1e-12, rtol=0):
                    raise ValueError(f"Calibration threshold mismatch: {stem}")
                index = cache.index([train / name for name in meta["reference_files"]])
                cal_peaks, peak_times = [], []
                cal_started = time.perf_counter()
                for name, old_score in zip(cal_names, meta["calibration_scores"]):
                    patch, mask = cache.patch(train / name, index)
                    delta = abs(top_score(patch) - old_score)
                    max_delta = max(max_delta, delta)
                    if delta > 2e-7:
                        raise ValueError(f"Calibration score replay differs: {stem}/{name}, delta={delta}")
                    tick = time.perf_counter()
                    cal_peaks.append(local_peak(patch, mask))
                    peak_times.append(time.perf_counter() - tick)
                cal_seconds = time.perf_counter() - cal_started
                heat_stats = heat_calibration(cal_peaks)
                with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                    original = list(csv.DictReader(stream))
                # Labels are used here only to resolve same-basename good/bad paths.
                # They never enter rankings; the selector reads only blind/*.json.
                records, seen = [], set()
                for row in original:
                    kind = {0: "good", 1: "bad"}[int(row["label"])]
                    relative = f"{category}/test/{kind}/{row['file']}"
                    sample_id = opaque_id(relative)
                    if sample_id in seen or Path(row["file"]).name != row["file"]:
                        raise ValueError(f"Duplicate or invalid sample identity: {relative}")
                    seen.add(sample_id)
                    if float(row["threshold"]) != meta["threshold"] or int(row["pred"]) != int(float(row["score"]) > meta["threshold"]):
                        raise ValueError(f"Original CSV decision mismatch: {relative}")
                    path = data_root / relative
                    item = cache.get(path)
                    map_path = part2 / "anomaly_maps" / category / f"shot{shot}_seed{seed}" / kind / (Path(row["file"]).stem + ".npy")
                    patch = np.load(map_path, allow_pickle=False)
                    mask = item["mask"].reshape(32, 32)
                    if patch.shape != (32, 32) or not np.isfinite(patch).all() or np.any(patch[~mask] != 0):
                        raise ValueError(f"Map and cached mask mismatch: {map_path}")
                    delta = abs(top_score(patch) - float(row["score"]))
                    max_delta = max(max_delta, delta)
                    if delta > 2e-7:
                        raise ValueError(f"Test patch score mismatch: {map_path}")
                    tick = time.perf_counter()
                    peak = local_peak(patch, mask)
                    peak_times.append(time.perf_counter() - tick)
                    records.append({"id": sample_id, "score": float(row["score"]), "peak": peak})
                    truth.append({"config": stem, "id": sample_id, "relative_path": relative, "label": int(row["label"])})
                    source_hashes[map_path.relative_to(part2).as_posix()] = sha256(map_path)
                expected = {opaque_id(p.relative_to(data_root).as_posix()) for kind in ("good", "bad")
                            for p in (data_root / category / "test" / kind).iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg")}
                if seen != expected or len(records) != meta["n_test_images"]:
                    raise ValueError(f"Incomplete test inventory: {stem}")
                records.sort(key=lambda r: r["id"])
                strengths = heat_strength([r["peak"] for r in records], heat_stats)
                for row, strength in zip(records, strengths):
                    row["heat_strength"] = float(strength)
                result = {"config": stem, "category": category, "shot": shot, "seed": seed,
                          "parent_run_id": manifest["run_id"], "protocol_sha256": protocol_sha,
                          "calibration": stats, "heat_calibration": heat_stats,
                          "calibration_peaks": cal_peaks, "records": records,
                          "image_auroc": meta["image_auroc"], "pixel_auroc": meta["pixel_auroc"]}
                dump(out / "blind" / (stem + ".json"), result)
                source_hashes[meta_path.name], source_hashes[csv_path.name] = sha256(meta_path), sha256(csv_path)
                total_rows += len(records)
                measurements.append({"config": stem, "category": category, "shot": shot, "seed": seed,
                                     "calibration_retrieval_peak_seconds": cal_seconds,
                                     "local_peak_mean_seconds": float(np.mean(peak_times)),
                                     "local_peak_p95_seconds": float(np.percentile(peak_times, 95)),
                                     "preparation_seconds": time.perf_counter()-started})
                print(f"[prepare] {stem}: n={len(records)} heat={heat_stats['reason']} seconds={time.perf_counter()-started:.1f}", flush=True)
    # Reproduce the original input dataset digest, including references/masks.
    dataset_hash = hashlib.sha256()
    for category in CATEGORIES:
        train = data_root / category / "train/good"
        train_names = sorted(p.name for p in train.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        selected = set(train_names[:20])
        for names in refs[category].values():
            selected.update(names)
        inputs = [train / name for name in sorted(selected)]
        for subdir in ("test/good", "test/bad", "ground_truth/bad"):
            inputs.extend(sorted((data_root / category / subdir).glob("*")))
        for path in inputs:
            content_hash = cache.hashes.get(path) or sha256(path)
            dataset_hash.update(f"{path.relative_to(data_root).as_posix()}:{content_hash}\n".encode())
    if dataset_hash.hexdigest() != manifest["dataset_sha256"]:
        raise ValueError("Dataset bytes differ from original Part 2 run")
    if total_rows != 11520 or len(measurements) != 72:
        raise ValueError("Incomplete formal matrix")
    write_csv(out / "evaluation_truth.csv", truth)
    write_csv(out / "preparation_timing.csv", measurements)
    dump(out / "source_checksums.json", source_hashes)
    dump(out / "input_manifest.json", {
        "status": "PASS", "configs": 72, "records": total_rows, "parent_run_id": manifest["run_id"],
        "protocol_sha256": protocol_sha, "source_checksums_sha256": sha256(out / "source_checksums.json"),
        "truth_sha256": sha256(out / "evaluation_truth.csv"), "dataset_sha256": dataset_hash.hexdigest(),
        "references_sha256": sha256(reference_path), "cache_identity": cache.identity,
        "source_checksum_normalization": source_normalization,
        "cache_files_used": len(cache.used), "maximum_score_replay_error": max_delta,
        "preparation_seconds": time.perf_counter()-start_all,
        "device": f"CPU, 4 FAISS threads; frozen {manifest['device']}-run features",
        "gpu_memory": None, "python": platform.python_version(), "numpy": np.__version__, "faiss": faiss.__version__,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "input_paths": {"data_root": str(data_root), "part2_results": str(part2), "feature_cache": str(feature_cache)},
        "code_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted((ROOT / "part3_selective").glob("*.py"))}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--part2-results", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, help="Override the cache recorded by Part 2 after moving it; supply its exact fingerprint directory")
    parser.add_argument("--references", type=Path, required=True, help="Original Part 1 reference manifest, not the reformatted Part 2 copy")
    parser.add_argument("--output", type=Path, default=Path("results_part3"))
    args = parser.parse_args()
    prepare(args.data_root, args.part2_results, args.feature_cache, args.output, args.references)


if __name__ == "__main__":
    main()
