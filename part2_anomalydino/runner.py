"""Run AnomalyDINO configurations under the shared Part 1 protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from PIL import Image
import torch

from part1_baseline.config import CATEGORIES, N_CALIBRATION, SEEDS, SHOTS
from part1_baseline.dataset import list_sorted_files
from part1_baseline.metrics import average_precision_score, roc_auc_score
from .backend import DinoBackend, sha256
from .protocol import load_references


def dump(path: Path, data):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def evaluate(backend, category, shot, seed, refs, root, out_dir, run_id):
    name = f"{category}_shot{shot}_seed{seed}"
    target = out_dir / f"{name}.json"
    if target.exists():
        prior = json.loads(target.read_text(encoding="utf-8"))
        if prior.get("run_id") == run_id and (out_dir / f"{name}_scores.csv").is_file():
            print(f"[resume] {name}", flush=True)
            return prior
        raise RuntimeError(f"Result configuration differs at {target}; choose a new output directory")
    started = time.perf_counter()
    train = root / category / "train" / "good"
    if backend.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(backend.device)
    index, efficiency = backend.index([train / n for n in refs])
    calibration = list_sorted_files(str(train))[:N_CALIBRATION]
    cal_scores = [backend.score(backend.get(train / n), index)[0] for n in calibration]
    threshold = float(np.percentile(cal_scores, 95))
    records, pixel_scores, pixel_labels = [], [], []
    map_dir = out_dir / "anomaly_maps" / category / f"shot{shot}_seed{seed}"
    times, feature_times = [], []
    for kind, label in [("good", 0), ("bad", 1)]:
        folder = root / category / "test" / kind
        (map_dir / kind).mkdir(parents=True, exist_ok=True)
        for filename in list_sorted_files(str(folder)):
            item = backend.get(folder / filename)
            score, patch_map, amap, scoring_seconds = backend.score(item, index)
            feature_seconds = float(item["extraction_seconds"]) + float(item["masking_seconds"])
            times.append(scoring_seconds)
            feature_times.append(feature_seconds)
            if label:
                mask_path = root / category / "ground_truth" / "bad" / (Path(filename).stem + ".png")
                mask = np.asarray(Image.open(mask_path).convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
            else:
                mask = np.zeros((448, 448), dtype=bool)
            pred = int(score > threshold)
            records.append({"file": filename, "label": label, "score": score, "threshold": threshold,
                            "pred": pred, "error": "FP" if pred and not label else "FN" if label and not pred else ""})
            np.save(map_dir / kind / f"{Path(filename).stem}.npy", patch_map)
            pixel_scores.append(amap.ravel())
            pixel_labels.append(mask.ravel())
    with (out_dir / f"{name}_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["file", "label", "score", "threshold", "pred", "error"])
        writer.writeheader()
        writer.writerows(records)
    labels = np.array([r["label"] for r in records], dtype=np.uint8)
    scores = np.array([r["score"] for r in records])
    pixel_labels = np.concatenate(pixel_labels)
    pixel_scores = np.concatenate(pixel_scores)
    good, bad = labels == 0, labels == 1
    result = {
        "run_id": run_id, "category": category, "shot": shot, "seed": seed,
        "reference_files": refs, "calibration_files": calibration, "calibration_scores": cal_scores,
        "threshold": threshold, "image_auroc": roc_auc_score(labels, scores),
        "image_ap": average_precision_score(labels, scores),
        "pixel_auroc": roc_auc_score(pixel_labels, pixel_scores),
        "ok_ng_fpr_on_good": float(np.mean(scores[good] > threshold)),
        "ok_ng_fnr_on_bad": float(np.mean(scores[bad] <= threshold)),
        "n_test_images": len(records), "n_pixels": int(pixel_labels.size),
        "resolution": 448, "device": backend.device, "faiss": "cpu",
        "mean_feature_seconds": float(np.mean(feature_times)), "mean_scoring_seconds": float(np.mean(times)),
        "mean_inference_seconds": float(np.mean(np.array(times) + np.array(feature_times))),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(backend.device)) if backend.device.startswith("cuda") else None,
        "timing_note": "feature/mask timings at cache creation plus current scoring; excludes image decoding, disk cache IO and evaluation; CPU has no GPU-memory measurement",
        "wall_seconds_with_cache": time.perf_counter() - started, **efficiency,
    }
    dump(target, result)
    print(f"[done] {name}: image={result['image_auroc']:.4f} pixel={result['pixel_auroc']:.4f} wall={result['wall_seconds_with_cache']:.1f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/VisA_pytorch/1cls"))
    parser.add_argument("--references", type=Path, default=Path("results_part1/references.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("results_part2"))
    parser.add_argument("--weights", type=Path, default=Path("D:/SteamLibrary/fewshot-envs/wheels/dinov2_vits14_pretrain.pth"))
    parser.add_argument("--cache-dir", type=Path, default=Path("D:/SteamLibrary/fewshot-envs/part2_feature_cache"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda:0"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--shots", nargs="+", choices=SHOTS, type=int, default=SHOTS)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    args = parser.parse_args()
    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu (results will record the CPU device).")
    refs = load_references(args.references, args.data_root)
    dataset_digest = hashlib.sha256()
    for category in CATEGORIES:
        train = args.data_root / category / "train" / "good"
        train_names = list_sorted_files(str(train))
        selected = set(train_names[:N_CALIBRATION])
        for names in refs[category].values():
            selected.update(names)
        inputs = [train / n for n in sorted(selected)]
        for subdir in ("test/good", "test/bad", "ground_truth/bad"):
            inputs.extend(sorted((args.data_root / category / subdir).glob("*")))
        for path in inputs:
            dataset_digest.update(f"{path.relative_to(args.data_root).as_posix()}:{sha256(path)}\n".encode())
    backend = DinoBackend(args.weights, args.cache_dir, args.device, args.threads)
    identity = {
        **backend.identity, "manifest_sha256": sha256(args.references), "threads": args.threads,
        "dataset_sha256": dataset_digest.hexdigest(), "backend_sha256": sha256(Path(__file__).with_name("backend.py")),
        "scoring": "official top floor(1%) of 1024 patch distances including background zeros",
        "geometry": "project square448; upstream shorter-edge geometry adapted for comparison",
        "mask_ref_images": False, "mask_test_images": True, "rotations": list(range(0, 360, 45)),
        "evaluation": "shared Part1 metrics; tie-aware AUROC/AP; 448 masks nearest; normal images included",
        "runner_sha256": sha256(Path(__file__)),
        "metrics_sha256": sha256(Path(__file__).resolve().parents[1] / "part1_baseline" / "metrics.py"),
    }
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.results_dir / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8"))["run_id"] != run_id:
        raise RuntimeError("Output directory belongs to another run; choose a new directory")
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dump(manifest_path, {"run_id": run_id, **identity, "source_commit": source_sha,
                        "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                        "python": platform.python_version(), "platform": platform.platform(),
                        "cpu": platform.processor(), "command": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
    dump(args.results_dir / "references.json", refs)
    summary = []
    print(f"[run] device={args.device} threads={args.threads} run_id={run_id}", flush=True)
    for category in args.categories:
        for shot in args.shots:
            for seed in args.seeds:
                summary.append(evaluate(backend, category, shot, seed, refs[category][f"shot{shot}_seed{seed}"], args.data_root, args.results_dir, run_id))
                dump(args.results_dir / "summary.json", summary)
    print(f"[finished] {len(summary)} configurations", flush=True)


if __name__ == "__main__":
    main()
