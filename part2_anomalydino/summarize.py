"""Require the complete 72-configuration matrix, then aggregate by seed."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from part1_baseline.config import CATEGORIES, SEEDS, SHOTS


def aggregate(records):
    keyed = {(r["category"], r["shot"], r["seed"]): r for r in records}
    expected = {(c, k, s) for c in CATEGORIES for k in SHOTS for s in SEEDS}
    if set(keyed) != expected or len(records) != len(expected):
        raise ValueError(f"Require exactly 72 configurations; missing={sorted(expected-set(keyed))}")
    rows = []
    for shot in SHOTS:
        for metric in ("image_auroc", "image_ap", "pixel_auroc"):
            for category in [*CATEGORIES, "MACRO"]:
                if category == "MACRO":
                    values = [float(np.mean([keyed[(c, shot, s)][metric] for c in CATEGORIES])) for s in SEEDS]
                else:
                    values = [float(keyed[(category, shot, s)][metric]) for s in SEEDS]
                rows.append({"shot": shot, "category": category, "metric": metric,
                             "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
                             "seed0": values[0], "seed1": values[1], "seed2": values[2]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_part2"))
    args = parser.parse_args()
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.results_dir.glob("*_shot*_seed*.json"))]
    rows = aggregate(records)
    with (args.results_dir / "summary_by_shot.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.results_dir / "summary_by_shot.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        if row["category"] == "MACRO":
            print(f"shot={row['shot']} {row['metric']}: {row['mean']:.6f} +/- {row['std']:.6f}")


if __name__ == "__main__":
    main()
