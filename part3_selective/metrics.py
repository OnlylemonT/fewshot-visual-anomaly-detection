"""Evaluation only: reviewed items are neither automatic successes nor errors."""
from __future__ import annotations

import numpy as np
from part1_baseline.metrics import roc_auc_score


def fnr_at_fpr(labels, scores, max_fpr=0.05):
    """Empirical ROC diagnostic with complete tied-score groups, no interpolation."""
    y, s = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=float)
    if y.shape != s.shape or y.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("Invalid ROC inputs")
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if not n_pos or not n_neg:
        return None
    order = np.argsort(-s, kind="stable")
    sorted_scores, sorted_labels = s[order], y[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(y)]
    tp = np.r_[0, np.cumsum(sorted_labels)[ends-1]]
    fp = np.r_[0, np.cumsum(~sorted_labels)[ends-1]]
    allowed = fp / n_neg <= max_fpr + 1e-12
    best = np.flatnonzero(allowed)[np.argmax(tp[allowed])]
    return {"fnr": float(1 - tp[best] / n_pos), "fpr": float(fp[best] / n_neg),
            "threshold": None if best == 0 else float(sorted_scores[ends[best-1]-1]),
            "rule": "score >= diagnostic threshold; test ROC only, not deployment"}


def evaluate(labels, scores, threshold, reviewed) -> dict:
    y, s, review = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=float), np.asarray(reviewed, dtype=bool)
    if y.shape != s.shape or review.shape != s.shape or s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("Invalid evaluation arrays")
    pred, auto = s > threshold, ~review
    n_pos, n_neg, n_auto = int(y.sum()), int((~y).sum()), int(auto.sum())
    fn, fp = int((auto & y & ~pred).sum()), int((auto & ~y & pred).sum())
    subset_roc = fnr_at_fpr(y[auto], s[auto])
    auc = roc_auc_score(y[auto], s[auto]) if y[auto].any() and (~y[auto]).any() else None
    result = {"n": len(y), "n_defects": n_pos, "n_normal": n_neg,
              "reviewed": int(review.sum()), "coverage": n_auto / len(y) if len(y) else None,
              "auto_fn": fn, "auto_fp": fp,
              "total_leak_rate": fn / n_pos if n_pos else None,
              "auto_false_reject_rate": fp / n_neg if n_neg else None,
              "selective_risk": (fn + fp) / n_auto if n_auto else None,
              "auto_subset_auroc": auc,
              "auto_subset_fnr_at_fpr05": subset_roc["fnr"] if subset_roc else None}
    for decision, mask in (("OK", auto & ~pred), ("NG", auto & pred), ("REVIEW", review)):
        for name, truth in (("normal", ~y), ("defect", y)):
            result[f"{decision}_{name}"] = int((mask & truth).sum())
    return result


def partial_risk_area(coverage, risk, lower=0.85) -> dict:
    """Linear trapezoids over a shared coverage domain; normalized value is mean risk."""
    x, y = np.asarray(coverage), np.asarray(risk)
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) == 0 or x[0] > lower + 1e-12 or x[-1] < 1 - 1e-12:
        raise ValueError("Curve does not span the common integration domain")
    interior = (x > lower) & (x < 1)
    xx = np.r_[lower, x[interior], 1.0]
    yy = np.interp(xx, x, y)
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    area = float(trapezoid(yy, xx))
    return {"coverage_lower": lower, "area": area, "normalized_area": area / (1-lower)}
