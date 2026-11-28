"""Label-free selection rules. Truth is deliberately absent from this module."""
from __future__ import annotations

import hashlib
import math
import numpy as np


def opaque_id(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()


def calibration(scores) -> dict:
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) != 20 or not np.isfinite(values).all():
        raise ValueError("Exactly 20 finite normal calibration scores required")
    q25, q75, threshold = np.percentile(values, [25, 75, 95], method="linear")
    scale, source = float(q75 - q25), "iqr"
    if scale == 0:
        scale, source = float(np.std(values, ddof=0)), "population_std"
    if scale == 0:
        scale, source = 1.0, "absolute_distance_online_disabled"
    return {"threshold": float(threshold), "scale": scale, "scale_source": source,
            "online_enabled": source != "absolute_distance_online_disabled"}


def local_peak(patch_map, foreground) -> float | None:
    """Maximum foreground local contrast, excluding the center itself."""
    values, mask = np.asarray(patch_map), np.asarray(foreground)
    if values.ndim != 2 or mask.shape != values.shape or mask.dtype != np.bool_:
        raise ValueError("A 2D distance map and matching boolean foreground are required")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite patch map")
    padded_v = np.pad(np.where(mask, values, 0).astype(float), 1)
    padded_m = np.pad(mask.astype(int), 1)
    total, count = np.zeros(values.shape), np.zeros(values.shape, dtype=int)
    h, w = values.shape
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) != (1, 1):
                total += padded_v[dy:dy+h, dx:dx+w]
                count += padded_m[dy:dy+h, dx:dx+w]
    valid = mask & (count >= 3)
    if not valid.any():
        return None
    return float(np.max(values[valid] - total[valid] / count[valid]))


def heat_calibration(peaks) -> dict:
    if len(peaks) != 20 or any(p is None or not np.isfinite(p) for p in peaks):
        return {"enabled": False, "reason": "invalid_calibration_neighborhood", "median": None, "iqr": None}
    q25, median, q75 = np.percentile(peaks, [25, 50, 75], method="linear")
    iqr = float(q75 - q25)
    return {"enabled": iqr > 0, "reason": "ok" if iqr > 0 else "zero_calibration_iqr",
            "median": float(median), "iqr": iqr}


def heat_strength(peaks, stats) -> np.ndarray:
    values = np.array([np.nan if p is None else p for p in peaks], dtype=float)
    out = np.zeros(len(values))
    valid = np.isfinite(values)
    if stats["enabled"]:
        out[valid] = np.clip((values[valid] - stats["median"]) / (2 * stats["iqr"]), 0, 1)
    return out


def quotas(k: int) -> tuple[int, int]:
    if k < 0:
        raise ValueError("Negative review count")
    # Exact integer half-up rounding of 0.1*K, including K=5,15,...
    ng = (k + 5) // 10
    return k - ng, ng


def common_count(pred, budget: float) -> int:
    pred = np.asarray(pred, dtype=bool)
    if pred.ndim != 1 or not 0 <= budget <= 1:
        raise ValueError("Invalid budget or prediction shape")
    n_ok, n_ng = int((~pred).sum()), int(pred.sum())
    for k in range(math.floor(budget * len(pred) + 1e-12), -1, -1):
        ok, ng = quotas(k)
        if k <= n_ok and ok <= n_ok and ng <= n_ng:
            return k
    return 0


def rankings(ids, scores, stats, strength=None, random_seed=None):
    ids, scores = np.asarray(ids, dtype=str), np.asarray(scores, dtype=float)
    if scores.ndim != 1 or ids.shape != scores.shape or len(set(ids)) != len(ids):
        raise ValueError("Unique IDs and one-dimensional matching scores required")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    pred = scores > stats["threshold"]
    distance = np.abs(scores - stats["threshold"]) / stats["scale"]
    rank = distance.copy()
    if strength is not None:
        strength = np.asarray(strength, dtype=float)
        if strength.shape != scores.shape or not np.isfinite(strength).all() or np.any((strength < 0) | (strength > 1)):
            raise ValueError("Invalid heat strength")
        rank[~pred] /= 1 + strength[~pred]
    tie = np.array([opaque_id(s) for s in ids])
    groups = []
    rng = np.random.default_rng(random_seed) if random_seed is not None else None
    for side in (False, True):
        candidates = np.flatnonzero(pred == side)
        if rng is None:
            candidates = candidates[np.lexsort((tie[candidates], rank[candidates]))]
        else:
            candidates = rng.permutation(candidates[np.argsort(ids[candidates], kind="stable")])
        groups.append(candidates)
    return tuple(groups)


def select(order, n: int, k: int, ratio="9:1") -> np.ndarray:
    if ratio not in ("9:1", "10:0"):
        raise ValueError("Unknown quota ratio")
    ok, ng = quotas(k) if ratio == "9:1" else (k, 0)
    if ok > len(order[0]) or ng > len(order[1]):
        raise ValueError("Infeasible quota; compute a common count first")
    selected = np.zeros(n, dtype=bool)
    selected[order[0][:ok]] = True
    selected[order[1][:ng]] = True
    return selected


def online_review(scores, stats, strength=None) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    if not stats["online_enabled"]:
        return np.zeros(values.shape, dtype=bool)
    pred = values > stats["threshold"]
    distance = np.abs(values - stats["threshold"]) / stats["scale"]
    if strength is not None:
        strength = np.asarray(strength, dtype=float)
        if strength.shape != values.shape or not np.isfinite(strength).all() or np.any((strength < 0) | (strength > 1)):
            raise ValueError("Invalid heat strength")
        distance[~pred] /= 1 + strength[~pred]
    return distance <= np.where(pred, 0.05, 0.25)
