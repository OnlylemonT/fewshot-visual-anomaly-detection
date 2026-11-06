"""Shared configuration for the Part 1 template-difference baseline.

The values below mirror the assignment PDF (Section 5.1) and the official
AnomalyDINO data protocol so the baseline can later be compared fairly with
AnomalyDINO.
"""

from __future__ import annotations

import os

# Project root (two levels up from this file).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The six required VisA categories (assignment Section 6.1).
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]

# Shots and seeds required by the assignment.
SHOTS = [1, 2, 4, 8]
SEEDS = [0, 1, 2]

# AnomalyDINO uses dinov2_vits14 at resolution 448 with "agnostic" preprocessing.
# For square VisA images this is equivalent to a 448x448 BICUBIC resize.
RESOLUTION = 448

# Part 1 Section 5.1 Step 3: reserve the first 20 normal training files
# (sorted order) for OK/NG threshold calibration. They are excluded from every
# reference selection.
N_CALIBRATION = 20

# OK/NG threshold percentile over the calibration image scores.
THRESHOLD_PERCENTILE = 95.0

# Resolution at which the pixel-level AUROC is evaluated. The difference map is
# computed at RESOLUTION x RESOLUTION; masks are resized to this size.
PIXEL_EVAL_SIZE = RESOLUTION

# Gaussian smoothing applied to the difference map (sigma), matching the
# smoothing used by AnomalyDINO's dists2map() helper.
SMOOTH_SIGMA = 4.0

# Data layout produced by spot-diff's prepare_data.py --split-type 1cls.
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "VisA_pytorch", "1cls")

# Where Part 1 outputs are written.
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results_part1")

