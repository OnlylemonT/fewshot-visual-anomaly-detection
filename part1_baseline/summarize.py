"""Aggregate the per-config results into per-shot mean +- std tables."""

from __future__ import annotations

import argparse
import json
import os

from .config import CATEGORIES, RESULTS_DIR, SEEDS, SHOTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Part 1 results")
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()

    summary_path = os.path.join(args.results_dir, f"summary_{args.tag}.json")
    with open(summary_path, encoding="utf-8") as f:
        rows = json.load(f)

    by_key = {(r["category"], r["shot"], r["seed"]): r for r in rows}
    categories = sorted({r["category"] for r in rows})

    def agg(metric):
        table = {}
        for shot in SHOTS:
            per_cat = []
            for cat in categories:
                vals = [by_key[(cat, shot, s)][metric] for s in SEEDS if (cat, shot, s) in by_key]
                per_cat.append((sum(vals) / len(vals)) if vals else float("nan"))
            table[shot] = {
                "mean": sum(per_cat) / len(per_cat),
                "std": 0.0,
            }
        return table

    lines = []
    lines.append("Image AUROC (mean +- std over seeds), per category and per shot:")
    for shot in SHOTS:
        cells = []
        for cat in categories:
            vals = [by_key[(cat, shot, s)]["image_auroc"] for s in SEEDS if (cat, shot, s) in by_key]
            if vals:
                cells.append(f"{cat}={sum(vals)/len(vals):.3f}+-{_std(vals):.3f}")
        mean_vals = []
        for seed in SEEDS:
            vals = [by_key[(cat, shot, seed)]["image_auroc"] for cat in categories if (cat, shot, seed) in by_key]
            if len(vals) != len(CATEGORIES):
                raise ValueError(f"Incomplete six-class matrix for shot={shot}, seed={seed}")
            mean_vals.append(sum(vals) / len(vals))
        lines.append(f"  shot={shot}: " + "  ".join(cells) +
                     f"  | MEAN={sum(mean_vals)/len(mean_vals):.3f}+-{_std(mean_vals):.3f}")

    lines.append("")
    lines.append("Pixel AUROC (mean +- std over seeds):")
    for shot in SHOTS:
        mean_vals = []
        for seed in SEEDS:
            vals = [by_key[(cat, shot, seed)]["pixel_auroc"] for cat in categories if (cat, shot, seed) in by_key]
            if len(vals) != len(CATEGORIES):
                raise ValueError(f"Incomplete six-class matrix for shot={shot}, seed={seed}")
            mean_vals.append(sum(vals) / len(vals))
        lines.append(f"  shot={shot}: MEAN={sum(mean_vals)/len(mean_vals):.3f}+-{_std(mean_vals):.3f}")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.results_dir, f"summary_{args.tag}.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def _std(vals):
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return var ** 0.5


if __name__ == "__main__":
    main()

