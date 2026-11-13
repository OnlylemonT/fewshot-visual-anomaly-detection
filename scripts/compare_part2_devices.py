"""Compare two complete, audited DINO runs without mixing device timings."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part2_anomalydino.summarize import aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, default=Path("results_part2"))
    parser.add_argument("--gpu", type=Path, default=Path("results_part2/gpu"))
    args = parser.parse_args()
    runs = []
    for folder in (args.cpu, args.gpu):
        assert json.loads((folder / "audit.json").read_text())["status"] == "PASS"
        manifest = json.loads((folder / "run_manifest.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        aggregate(summary)  # Enforce the exact 72 configurations.
        runs.append((manifest, {(r["category"], r["shot"], r["seed"]): r for r in summary}))
    left, right = runs
    for key in ("manifest_sha256", "weights_sha256", "dataset_sha256", "runner_sha256",
                "backend_sha256", "metrics_sha256", "official_commit", "dinov2_commit"):
        assert left[0][key] == right[0][key], key
    differences = {key: [] for key in ("image_auroc", "pixel_auroc", "image_ap")}
    records = disagreements = 0
    max_score_difference = 0.0
    for key, a in left[1].items():
        b = right[1][key]
        assert a["reference_files"] == b["reference_files"]
        assert a["calibration_files"] == b["calibration_files"]
        for metric in differences:
            differences[metric].append(abs(a[metric] - b[metric]))
        category, shot, seed = key
        name = f"{category}_shot{shot}_seed{seed}_scores.csv"
        paired = []
        for folder in (args.cpu, args.gpu):
            with (folder / name).open(encoding="utf-8", newline="") as stream:
                paired.append(list(csv.DictReader(stream)))
        assert len(paired[0]) == len(paired[1])
        for x, y in zip(*paired):
            assert (x["file"], x["label"]) == (y["file"], y["label"])
            records += 1
            disagreements += x["pred"] != y["pred"]
            max_score_difference = max(max_score_difference, abs(float(x["score"]) - float(y["score"])))
    result = {"status": "COMPARED", "configs": 72, "image_records": records,
              "cpu_run_id": left[0]["run_id"], "gpu_run_id": right[0]["run_id"],
              "max_absolute_metric_difference": {k: max(v) for k, v in differences.items()},
              "max_absolute_image_score_difference": max_score_difference,
              "prediction_disagreements": disagreements,
              "note": "Numerical comparison only; concurrent run timings are not a speedup benchmark."}
    (args.cpu / "device_comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
