"""Aggregate Part 2 JSON records without mixing categories and seeds."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results_part2")
args = parser.parse_args()
root = Path(args.results_dir)
records = []
for path in sorted(root.glob("*_shot*_seed*.json")):
    records.append(json.loads(path.read_text(encoding="utf-8")))
if not records:
    raise SystemExit(f"No Part 2 JSON records found in {root}")

rows = []
for shot in sorted({int(r["shot"]) for r in records}):
    group = [r for r in records if int(r["shot"]) == shot]
    for metric in ("image_auroc", "image_ap", "pixel_auroc"):
        per_seed = []
        for seed in sorted({int(r["seed"]) for r in group}):
            seed_group = [r[metric] for r in group if int(r["seed"]) == seed]
            per_seed.append(float(np.mean(seed_group)))
        rows.append({"shot": shot, "metric": metric, "mean": float(np.mean(per_seed)), "std_across_seed_macro": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan"), "seed_macro_values": per_seed})
out = root / "summary_by_shot.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=["shot", "metric", "mean", "std_across_seed_macro", "seed_macro_values"])
    writer.writeheader()
    writer.writerows(rows)
(root / "summary_by_shot.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {out}")
