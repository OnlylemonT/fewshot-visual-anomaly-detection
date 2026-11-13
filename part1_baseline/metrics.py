"""Threshold-free evaluation metrics implemented with numpy only.

We intentionally avoid scikit-learn so the baseline runs with only numpy and
Pillow installed. AUROC uses the rank formulation (Mann-Whitney U); ties are
ignored because the continuous score maps make exact ties negligible.
"""

from __future__ import annotations

import numpy as np


def roc_auc_score(y_true, y_score) -> float:
    """Area under the ROC curve.

    y_true: binary labels (0/1 or bool).
    y_score: real-valued scores where larger means more anomalous.

    Ties are handled by averaging ranks, so a tied score contributes 0.5 to
    every positive/negative pair. This matters for DINO, whose foreground mask
    produces many exact-zero scores.
    """
    y = (np.asarray(y_true) != 0)
    s = np.asarray(y_score, dtype=np.float64)

    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    if s.size <= 1_000_000:
        # Exact average ranks; fine for image-level scores.
        order = np.argsort(s, kind="mergesort")
        s_sorted = s[order]
        start = np.searchsorted(s_sorted, s_sorted, side="left").astype(np.float64) + 1.0
        end = np.searchsorted(s_sorted, s_sorted, side="right").astype(np.float64)
        ranks = np.empty_like(s, dtype=np.float64)
        ranks[order] = (start + end) / 2.0
        sum_ranks = float(ranks[y].sum())
        return (sum_ranks - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)

    # Histogram form for large pixel-level arrays: exact for ties, bounded
    # memory, and accurate to ~1e-4 for continuous scores.
    lo, hi = float(s.min()), float(s.max())
    if hi <= lo:
        return 0.5
    edges = np.linspace(lo, hi, 100_001)
    pos_hist, _ = np.histogram(s, bins=edges, weights=y.astype(np.float64))
    neg_hist, _ = np.histogram(s, bins=edges, weights=(~y).astype(np.float64))
    cum_pos = np.cumsum(pos_hist) - pos_hist
    pos_higher = n_pos - cum_pos - pos_hist
    auc = float(np.sum(neg_hist * (pos_higher + 0.5 * pos_hist))) / (n_pos * n_neg)
    return auc


def average_precision_score(y_true, y_score) -> float:
    """Average precision (area under the precision-recall curve)."""
    y = (np.asarray(y_true) != 0)
    s = np.asarray(y_score, dtype=np.float64)

    n_pos = int(np.count_nonzero(y))
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order].astype(np.float64)
    s_sorted = s[order]
    cum_tp = np.cumsum(y_sorted)
    cum_fp = np.cumsum(1.0 - y_sorted)

    # Evaluate the PR curve only at the last occurrence of each distinct score
    # (ties grouped), matching sklearn's average_precision_score.
    last = np.where(np.diff(s_sorted) != 0)[0]
    idx = np.append(last, len(s_sorted) - 1)
    prec = cum_tp[idx] / (cum_tp[idx] + cum_fp[idx])
    rec = cum_tp[idx] / n_pos

    rec_full = np.concatenate(([0.0], rec))
    prec_full = np.concatenate(([1.0], prec))
    ap = float(np.sum((rec_full[1:] - rec_full[:-1]) * prec_full[1:]))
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

