"""Shared statistical and evaluation metrics used across calibration and evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np


def mae(pred: Sequence[float], truth: Sequence[float]) -> float:
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    return float(np.mean(np.abs(p - t)))


def rmse(pred: Sequence[float], truth: Sequence[float]) -> float:
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    return float(math.sqrt(float(np.mean((p - t) ** 2))))


def r2_score(pred: Sequence[float], truth: Sequence[float]) -> float | None:
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if p.size < 2:
        return None
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    if ss_tot <= 0.0:
        return None
    ss_res = float(np.sum((p - t) ** 2))
    return float(1.0 - ss_res / ss_tot)


def average_ranks(values: Sequence[float]) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    for v in np.unique(x):
        mask = x == v
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[ok], ya[ok]
    if xa.size < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return None
    return float(np.corrcoef(xa, ya)[0, 1])


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[ok], ya[ok]
    if xa.size < 4 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return None
    return float(np.corrcoef(average_ranks(xa), average_ranks(ya))[0, 1])


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def binary_prf(y_true: Iterable[int], y_pred: Iterable[int]) -> dict:
    """Precision, recall, F1, specificity, accuracy, and confusion counts for 0/1 arrays."""
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(y_pred), dtype=int)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    specificity = tn / max(tn + fp, 1)
    accuracy = (tp + tn) / max(len(y), 1)
    return {
        "n": int(len(y)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "accuracy": float(accuracy),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def qwk(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = 5) -> float:
    """Quadratic weighted kappa over ``num_classes`` ordinal levels."""
    t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    if t.size == 0:
        return float("nan")
    obs = np.zeros((num_classes, num_classes), dtype=np.float64)
    for ti, pi in zip(t, p):
        obs[ti, pi] += 1.0
    weights = (
        np.array([[(i - j) ** 2 for j in range(num_classes)] for i in range(num_classes)], dtype=np.float64)
        / max((num_classes - 1) ** 2, 1)
    )
    expected = np.outer(obs.sum(1), obs.sum(0)) / max(obs.sum(), 1.0)
    denom = float((weights * expected).sum())
    if denom <= 0.0:
        return float("nan")
    return float(1.0 - (weights * obs).sum() / denom)


def bootstrap_ci(
    values: Sequence[float] | Callable[[np.ndarray], float],
    n_items: int | None = None,
    *,
    n_boot: int = 1000,
    seed: int = 20261028,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for either a vector mean or an index statistic."""
    rng = np.random.default_rng(seed)
    if callable(values):
        if n_items is None or n_items <= 0:
            return (float("nan"), float("nan"))
        samples = sorted(float(values(rng.integers(0, n_items, size=n_items))) for _ in range(n_boot))
    else:
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return (float("nan"), float("nan"))
        samples = sorted(float(arr[rng.integers(0, arr.size, size=arr.size)].mean()) for _ in range(n_boot))
    lo_idx = max(0, int(math.floor((alpha / 2.0) * len(samples))))
    hi_idx = min(len(samples) - 1, int(math.floor((1.0 - alpha / 2.0) * len(samples))))
    return (float(samples[lo_idx]), float(samples[hi_idx]))
