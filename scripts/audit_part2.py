"""Audit every Part 2 CSV/map/threshold against the shared input manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from part1_baseline.config import CATEGORIES, SHOTS, SEEDS
from part2_anomalydino.protocol import load_references


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/VisA_pytorch/1cls"))
    parser.add_argument("--references", type=Path, default=Path("results_part1/references.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("results_part2"))
    args = parser.parse_args()
    refs = load_references(args.references, args.data_root)
    manifest = json.loads((args.results_dir / "run_manifest.json").read_text(encoding="utf-8"))
    from part2_anomalydino.backend import sha256
    assert manifest["runner_sha256"] == sha256(Path(__file__).resolve().parents[1] / "part2_anomalydino/runner.py")
    assert manifest["backend_sha256"] == sha256(Path(__file__).resolve().parents[1] / "part2_anomalydino/backend.py")
    assert manifest["metrics_sha256"] == sha256(Path(__file__).resolve().parents[1] / "part1_baseline/metrics.py")
    assert manifest["manifest_sha256"] == hashlib.sha256(args.references.read_bytes()).hexdigest()
    summary = json.loads((args.results_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 72
    summary_by_key = {(r["category"], r["shot"], r["seed"]): r for r in summary}
    assert set(summary_by_key) == {(c, k, s) for c in CATEGORIES for k in SHOTS for s in SEEDS}
    checked_images = checked_maps = 0
    for category in CATEGORIES:
        train = sorted(p.name for p in (args.data_root / category / "train/good").iterdir())
        expected = [(p.name, label, kind) for label, kind in [(0, "good"), (1, "bad")]
                    for p in sorted((args.data_root / category / "test" / kind).iterdir())]
        for shot in SHOTS:
            for seed in SEEDS:
                name = f"{category}_shot{shot}_seed{seed}"
                result = json.loads((args.results_dir / f"{name}.json").read_text(encoding="utf-8"))
                assert summary_by_key[(category, shot, seed)] == result
                assert result["run_id"] == manifest["run_id"]
                assert result["device"] == manifest["device"]
                for field in ("mean_feature_seconds", "mean_scoring_seconds", "mean_inference_seconds"):
                    assert np.isfinite(result[field]) and result[field] > 0
                if result["device"] == "cpu":
                    assert result["peak_gpu_memory_bytes"] is None
                else:
                    assert result["peak_gpu_memory_bytes"] > 0
                assert result["reference_files"] == refs[category][f"shot{shot}_seed{seed}"]
                assert result["calibration_files"] == train[:20]
                assert not set(result["reference_files"]).intersection(train[:20])
                threshold = float(np.percentile(result["calibration_scores"], 95))
                assert len(result["calibration_scores"]) == 20 and np.isfinite(threshold)
                assert threshold == result["threshold"]
                with (args.results_dir / f"{name}_scores.csv").open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    assert reader.fieldnames == ["file", "label", "score", "threshold", "pred", "error"]
                    rows = list(reader)
                assert [(r["file"], int(r["label"])) for r in rows] == [(n, l) for n, l, _ in expected]
                assert result["n_test_images"] == len(expected)
                assert result["n_pixels"] == len(expected) * 448 * 448
                for row, (_, label, kind) in zip(rows, expected):
                    score = float(row["score"])
                    pred = int(score > threshold)
                    assert np.isfinite(score) and float(row["threshold"]) == threshold
                    assert int(row["pred"]) == pred
                    assert row["error"] == ("FP" if pred and not label else "FN" if label and not pred else "")
                    patch = np.load(args.results_dir / "anomaly_maps" / category / f"shot{shot}_seed{seed}" / kind / (Path(row["file"]).stem + ".npy"))
                    assert patch.shape == (32, 32) and np.isfinite(patch).all()
                    # The official image score uses all patches, floor(top1%).
                    k = int(patch.size * .01)
                    native_score = float(np.mean(sorted(patch.flatten(), reverse=True)[:k]))
                    assert native_score == score
                    checked_maps += 1
                labels = [int(r["label"]) for r in rows]
                scores = [float(r["score"]) for r in rows]
                assert abs(roc_auc_score(labels, scores) - result["image_auroc"]) < 1e-12
                assert abs(average_precision_score(labels, scores) - result["image_ap"]) < 1e-12
                checked_images += len(rows)
        print(f"PASS: {category}, all 12 configs and {len(expected)} test images", flush=True)
    output = {"status": "PASS", "configs": 72, "image_records": checked_images,
              "patch_maps": checked_maps, "reference_sha256": manifest["manifest_sha256"],
              "checks": ["exact references", "20 calibration images excluded", "95th percentile thresholds",
                         "executed runner/backend/shared-metric hashes match current source",
                         "all test images", "CSV schema", "predictions/errors", "finite 32x32 maps",
                         "official patch scores", "image AUROC/AP vs sklearn"]}
    (args.results_dir / "audit.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
