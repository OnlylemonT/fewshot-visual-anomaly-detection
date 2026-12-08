"""Paired candle, 4-shot, reference-set 0 AnomalyDINO input geometry check."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Prepared VisA 1cls directory")
    parser.add_argument("--split", type=Path, required=True, help="Official VisA split_csv/1cls.csv")
    parser.add_argument("--references", type=Path, default=ROOT / "config/references.json")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Dedicated experiment output and cache directory")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    from PIL import Image
    from torchvision import transforms
    import cv2
    import faiss
    import numpy as np
    import sklearn
    import torchvision
    from part1_baseline.dataset import list_sorted_files, select_reference_files
    from part2_anomalydino.backend import DinoBackend, sha256
    from part2_anomalydino.runner import dump, evaluate

    weights_hash = sha256(args.weights)
    if weights_hash != "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9":
        raise ValueError("Expected official dinov2_vits14_pretrain.pth")
    with args.split.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["object"] == "candle"]
    train_names = sorted(Path(row["image"]).name for row in rows if row["split"] == "train")
    refs = json.loads(args.references.read_text(encoding="utf-8"))["candle"]["shot4_seed0"]
    names = train_names[:20]
    if len(train_names) != 900 or refs != select_reference_files(train_names, 4, 0):
        raise ValueError("candle train split and the archived 4-shot reference set must match")
    category = args.data_root / "candle"
    if list_sorted_files(category / "train/good")[:20] != names:
        raise ValueError("The 20 calibration files must be the first 20 from official candle training")
    paths = [category / "train/good" / name for name in names + refs]
    for label, directory in [("normal", "good"), ("anomaly", "bad")]:
        expected = sorted(Path(row["image"]).name for row in rows if row["split"] == "test" and row["label"] == label)
        folder = category / "test" / directory
        if len(expected) != 100 or list_sorted_files(folder) != expected:
            raise ValueError(f"Expected the complete official 100-image candle {label} test list")
        paths.extend(folder / filename for filename in expected)
        if label == "anomaly":
            paths.extend(category / "ground_truth/bad" / Path(name).with_suffix(".png") for name in expected)
    inputs = {p.relative_to(args.data_root).as_posix(): sha256(p) for p in paths}
    identity = {
        "preset": "candle/shot4_seed0", "references": refs, "calibration": names,
        "split_sha256": sha256(args.split), "references_sha256": sha256(args.references),
        "weights_sha256": weights_hash,
        "inputs_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
        "script_sha256": sha256(Path(__file__)), "backend_sha256": sha256(ROOT / "part2_anomalydino/backend.py"),
        "runner_sha256": sha256(ROOT / "part2_anomalydino/runner.py"),
        "metrics_sha256": sha256(ROOT / "part1_baseline/metrics.py"),
        "device": args.device, "threads": args.threads, "python": platform.python_version(),
        "numpy": np.__version__, "sklearn": sklearn.__version__, "faiss": faiss.__version__,
        "torchvision": torchvision.__version__, "opencv": cv2.__version__, "pillow": Image.__version__,
        "map_evaluation": "Both arms upsample and smooth raw distances at 448x448 and use the same mask resize.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for arm in ["project_square", "upstream_short_edge"]:
        output = args.out / arm
        output.mkdir(exist_ok=True)
        backend = DinoBackend(args.weights, args.out / "feature_cache", args.device, args.threads)
        if arm == "upstream_short_edge":
            # The pinned upstream prepare_image() crops the transformed tensor's
            # bottom/right edges to whole patches. Only change the Resize target.
            pipeline = backend.wrapper.transform.transforms.copy()
            pipeline[0] = transforms.Resize(448, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)
            backend.wrapper.transform = transforms.Compose(pipeline)
            backend.identity["resize"] = "PIL BICUBIC shorter edge 448 + upstream bottom/right patch crop"
        details = {**identity, **backend.identity, "arm": arm}
        run_id = hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()
        # Caches cannot cross geometries, dependency versions or input sets.
        backend.cache = args.out / "feature_cache" / run_id
        backend.cache.mkdir(parents=True, exist_ok=True)
        dump(backend.cache / "identity.json", details)
        probe = np.asarray(Image.open(paths[0]).convert("RGB"))
        _, grid = backend.wrapper.prepare_image(probe)
        result = evaluate(backend, "candle", 4, 0, refs, args.data_root, output, run_id)
        summaries[arm] = {
            "run_id": run_id, "first_calibration_shape_hw": list(probe.shape[:2]), "first_patch_grid_hw": list(grid),
            **{key: result[key] for key in ("image_auroc", "pixel_auroc", "threshold", "ok_ng_fpr_on_good",
                                             "ok_ng_fnr_on_bad", "n_test_images", "memory_bank_patches")},
        }
        dump(output / "geometry_manifest.json", details)
    change = {metric: 100 * (summaries["upstream_short_edge"][metric] - summaries["project_square"][metric])
              for metric in ("image_auroc", "pixel_auroc")}
    dump(args.out / "paired.json", {"arms": summaries, "short_edge_minus_square_percentage_points": change})
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
