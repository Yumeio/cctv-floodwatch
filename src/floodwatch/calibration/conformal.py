"""Split-conformal CQR calibration for centimetre intervals."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from floodwatch.schema.record import CALIBRATION_SOURCES

MODES = ("scaled", "additive")


class CalibrationError(ValueError):
    pass


def coverage(lo, hi, y) -> float:
    lo_a, hi_a, y_a = (np.asarray(v, dtype=np.float64) for v in (lo, hi, y))
    return float(np.mean((y_a >= lo_a) & (y_a <= hi_a))) if len(y_a) else float("nan")


def _scale(lo, hi, mode: str, min_width: float) -> np.ndarray:
    lo_a, hi_a = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    if mode == "additive":
        return np.ones_like(lo_a)
    return np.maximum(hi_a - lo_a, float(min_width))


def fit_conformal(
    lo,
    hi,
    y,
    *,
    alpha: float = 0.2,
    mode: str = "scaled",
    min_width: float = 2.0,
    min_n: int = 30,
    source: str = "cm_check",
) -> dict:
    if mode not in MODES:
        raise CalibrationError(f"mode must be one of {MODES}")
    if source not in CALIBRATION_SOURCES:
        raise CalibrationError(f"source must be one of {sorted(CALIBRATION_SOURCES)}")
    lo_a, hi_a, y_a = (np.asarray(v, dtype=np.float64) for v in (lo, hi, y))
    ok = np.isfinite(lo_a) & np.isfinite(hi_a) & np.isfinite(y_a)
    lo_a, hi_a, y_a = lo_a[ok], hi_a[ok], y_a[ok]
    n = int(len(y_a))
    if n < min_n:
        raise CalibrationError(f"need at least {min_n} calibration pairs, got {n}")
    if not 0.0 < alpha < 1.0:
        raise CalibrationError("alpha must be in (0, 1)")
    scores = np.maximum(lo_a - y_a, y_a - hi_a) / _scale(lo_a, hi_a, mode, min_width)
    k = min(math.ceil((n + 1) * (1.0 - alpha)), n)
    q = float(np.sort(scores)[k - 1])
    return {
        "method": f"cqr-{mode}",
        "alpha": float(alpha),
        "q": q,
        "n": n,
        "min_width_cm": float(min_width),
        "source": source,
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "coverage_before": coverage(lo_a, hi_a, y_a),
    }


def apply(cal: dict | None, est: float, lo: float, hi: float) -> tuple[float, float]:
    """Return calibrated ``(lo, hi)`` keeping ``lo >= 0`` and ``lo <= est <= hi``."""
    if cal is None:
        return float(lo), float(hi)
    mode = cal["method"].split("-", 1)[1]
    sc = float(_scale(np.array([lo]), np.array([hi]), mode, cal["min_width_cm"])[0])
    new_lo = max(0.0, float(lo) - float(cal["q"]) * sc)
    new_hi = float(hi) + float(cal["q"]) * sc
    return float(min(new_lo, est)), float(max(new_hi, est))


def apply_many(cal: dict | None, est, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    out = [apply(cal, float(e), float(a), float(b)) for e, a, b in zip(est, lo, hi)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def save(cal: dict, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cal, indent=2), encoding="utf-8")


def load(path: str | Path) -> dict:
    target = Path(path)
    cal = json.loads(target.read_text(encoding="utf-8"))
    for key in ("method", "alpha", "q", "n", "min_width_cm", "source"):
        if key not in cal:
            raise CalibrationError(f"{target}: missing {key!r}")
    if cal["source"] not in CALIBRATION_SOURCES:
        raise CalibrationError(f"{target}: unknown source {cal['source']!r}")
    return cal


def fit_from_csv(
    pairs_csv: str | Path,
    *,
    source: str,
    alpha: float = 0.2,
    mode: str = "scaled",
    min_width: float = 2.0,
    min_n: int = 30,
) -> dict:
    with open(pairs_csv, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return fit_conformal(
        [float(r["lo_cm"]) for r in rows],
        [float(r["hi_cm"]) for r in rows],
        [float(r["truth_cm"]) for r in rows],
        alpha=alpha,
        mode=mode,
        min_width=min_width,
        min_n=min_n,
        source=source,
    )
