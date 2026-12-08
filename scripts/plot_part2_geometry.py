"""Render the fixed candle bad/058.JPG geometry comparison from saved patch maps."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/AnomalyDINO"))
from src.utils import dists2map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output JPEG")
    args = parser.parse_args()
    source = args.data_root / "candle"
    with Image.open(source / "test/bad/058.JPG") as image:
        rgb = np.asarray(image.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC))
    with Image.open(source / "ground_truth/bad/058.png") as image:
        mask = np.asarray(image.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
    panels, titles, captions = [rgb, mask], ["Input", "Ground truth"], ["", f"{mask.sum()} marked pixels"]
    for arm, label in [("project_square", "Square input"), ("upstream_short_edge", "Short-edge input")]:
        folder = args.run / arm
        patch = np.load(folder / "anomaly_maps/candle/shot4_seed0/bad/058.npy", allow_pickle=False)
        panels.append(dists2map(patch, (448, 448)))
        titles.append(label)
        with (folder / "candle_shot4_seed0_scores.csv").open(newline="") as file:
            row = next(row for row in csv.DictReader(file) if row["file"] == "058.JPG" and row["label"] == "1")
        captions.append(f"score {float(row['score']):.4f}  /  Q95 {float(row['threshold']):.4f}   "
                        + ("NG" if row["pred"] == "1" else "OK"))
    vmax = max(float(array.max()) for array in panels[2:])
    ys, xs = np.nonzero(mask)
    width = 56
    x = int(np.clip(round(xs.mean()) - width // 2, 0, 448 - width))
    y = int(np.clip(round(ys.mean()) - width // 2, 0, 448 - width))
    fig, axes = plt.subplots(2, 4, figsize=(11.4, 6.0), gridspec_kw={"height_ratios": [1.0, 0.64]})
    fig.subplots_adjust(left=0.08, right=0.93, bottom=0.09, top=0.82, wspace=0.10, hspace=0.04)
    fig.suptitle("Candle  ·  bad/058.JPG  ·  4-shot, reference set 0", fontsize=15, y=0.96)
    axes[0, 0].set_ylabel("Full 448 × 448", fontsize=10)
    axes[1, 0].set_ylabel("56 × 56 detail", fontsize=10)
    for j, array in enumerate(panels):
        options = {}
        if j == 1:
            options = {"cmap": "gray", "vmin": 0, "vmax": 1}
        elif j >= 2:
            options = {"cmap": "magma", "vmin": 0, "vmax": vmax}
        axes[0, j].set_title(titles[j], fontsize=12)
        full = axes[0, j].imshow(array, interpolation="nearest", **options)
        axes[0, j].add_patch(Rectangle((x-0.5, y-0.5), width, width, fill=False, edgecolor="#28c7ce", lw=1.2))
        axes[1, j].imshow(array[y:y+width, x:x+width], interpolation="nearest", **options)
        axes[1, j].set_xlabel(captions[j], fontsize=8)
        for ax in axes[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    color_axis = fig.add_axes([0.95, 0.40, 0.008, 0.29])
    fig.colorbar(full, cax=color_axis).ax.tick_params(labelsize=7)
    color_axis.set_title("Score", fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=145, pil_kwargs={"quality": 92})
    plt.close(fig)


if __name__ == "__main__":
    main()
