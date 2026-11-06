"""Reorganize the raw VisA download into the MVTec-style 1cls layout.

Equivalent to spot-diff's utils/prepare_data.py --split-type 1cls, but limited
to the six required categories and reading the split from split_csv/1cls.csv.
Anomaly masks are binarized to 0/255.
"""

from __future__ import annotations

import csv
import os
import shutil

from PIL import Image
import numpy as np

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def main() -> None:
    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_folder = os.path.join(proj, "data")
    save_root = os.path.join(proj, "data", "VisA_pytorch", "1cls")
    split_file = os.path.join(data_folder, "split_csv", "1cls.csv")

    for cat in CATEGORIES:
        for sub in [
            os.path.join(cat, "train", "good"),
            os.path.join(cat, "test", "good"),
            os.path.join(cat, "test", "bad"),
            os.path.join(cat, "ground_truth", "bad"),
        ]:
            os.makedirs(os.path.join(save_root, sub), exist_ok=True)

    with open(split_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            category, split, label, image_path, mask_path = row
            if category not in CATEGORIES:
                continue
            label = "good" if label == "normal" else "bad"
            img_name = image_path.split("/")[-1]
            src = os.path.join(data_folder, image_path)
            dst = os.path.join(save_root, category, split, label, img_name)
            shutil.copyfile(src, dst)

            if split == "test" and label == "bad":
                mask_src = os.path.join(data_folder, mask_path)
                mask = np.array(Image.open(mask_src).convert("L"))
                mask[mask != 0] = 255
                mask_name = mask_path.split("/")[-1]
                Image.fromarray(mask).save(
                    os.path.join(save_root, category, "ground_truth", "bad", mask_name)
                )

    print(f"Prepared data in {save_root}")


if __name__ == "__main__":
    main()

