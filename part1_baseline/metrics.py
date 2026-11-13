"""Threshold-free evaluation metrics implemented with numpy only.

We intentionally avoid scikit-learn so the baseline runs with only numpy and
Pillow installed. Equal scores share a threshold/rank, including background
zeros in AnomalyDINO maps, so sample ordering cannot change the metrics.
"""

from __future__ import annotations

import numpy as np


def roc_auc_score(y_true, y_score) -> float:
    """Area under the ROC curve.

    y_true: binary labels (0/1 or bool).
    y_score: real-valued scores where larger means more anomalous.
    """
    y = np.asarray(y_true)
    # Keep the input dtype: pixel-level scores can be large float32 arrays and
    # upcasting them would double peak memory for no accuracy gain (AUROC only
    # depends on the ordering).
    s = np.asarray(y_score)
    y = (y != 0)

    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="stable")
    sorted_scores = s[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(s)]
    starts = np.r_[0, ends[:-1]]
    cumulative = np.cumsum(y[order], dtype=np.int64)
    group_positives = np.diff(np.r_[0, cumulative[ends - 1]])
    average_ranks = (starts.astype(np.float64) + ends + 1) / 2
    sum_ranks = float(np.dot(group_positives, average_ranks))
    return (sum_ranks - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)


def average_precision_score(y_true, y_score) -> float:
    """Average precision (area under the precision-recall curve)."""
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    y = (y != 0)

    n_pos = int(np.count_nonzero(y))
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-s, kind="stable")
    sorted_scores = s[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(s)]
    cum_tp = np.cumsum(y[order], dtype=np.int64)[ends - 1]
    prec = cum_tp / ends
    rec = cum_tp / n_pos

    # AP = sum over threshold changes of (rec[i] - rec[i-1]) * prec[i]
    rec_shift = np.concatenate(([0.0], rec[:-1]))
    ap = float(np.sum((rec - rec_shift) * prec))
    return ap


def mean_top1p(values: np.ndarray) -> float:
    """Mean of the top 1% of values (AnomalyDINO's image-score aggregation)."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    k = max(1, int(round(len(flat) * 0.01)))
    if k == 0:
        k = 1
    top = np.partition(flat, -k)[-k:]
    return float(top.mean())


def aggregate_score(map2d: np.ndarray, method: str) -> float:
    """Collapse a smoothed anomaly map to a single image-level score.

    ``top1p`` is the original aggregation (mean of top 1%). ``max`` and
    ``p999`` are tail statistics that are far less diluted by normal
    background when the defect covers only a handful of pixels.
    """
    flat = np.asarray(map2d, dtype=np.float64).ravel()
    if method == "top1p":
        return mean_top1p(flat)
    if method == "max":
        return float(flat.max())
    if method == "p999":
        return float(np.percentile(flat, 99.9))
    if method == "p99":
        return float(np.percentile(flat, 99.0))
    raise ValueError(f"Unknown aggregation method: {method}")

