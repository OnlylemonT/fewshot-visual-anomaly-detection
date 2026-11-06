"""VisA data access and the few-shot reference-selection protocol."""

from __future__ import annotations

import json
import os

from .config import N_CALIBRATION


def list_sorted_files(folder: str) -> list[str]:
    return sorted(os.listdir(folder))


def category_paths(data_root: str, category: str) -> dict[str, str]:
    base = os.path.join(data_root, category)
    return {
        "train_good": os.path.join(base, "train", "good"),
        "test_good": os.path.join(base, "test", "good"),
        "test_bad": os.path.join(base, "test", "bad"),
        "mask_bad": os.path.join(base, "ground_truth", "bad"),
    }


def select_reference_files(train_good_files: list[str], shot: int, seed: int) -> list[str]:
    """Pick reference images with AnomalyDINO's deterministic slice scheme.

    Calibration images (the first N_CALIBRATION sorted names) are excluded from
    the pool first, per assignment Section 5.1 Step 3. The remaining sorted
    names are then sliced as [seed*shot:(seed+1)*shot], exactly like the
    official code's `sorted(files)[seed*n:(seed+1)*n]`.
    """
    pool = train_good_files[N_CALIBRATION:]
    return pool[seed * shot:(seed + 1) * shot]


def save_references(references: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(references, f, indent=2, ensure_ascii=False)

