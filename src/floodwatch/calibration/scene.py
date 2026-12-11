"""Site-specific scene calibration: ``depth_cm = a * water_fraction ** b`` + two-regime intervals + blocked CV."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.config.gates import cctv_calibration_gates
from floodwatch.core.stats import bootstrap_ci, mae, r2_score, rmse

REQUIRED_KEYS = (
    "a",
    "b",
    "interval_rule",
    "threshold_cm",
    "half_width_below_cm",
    "half_width_above_cm",
    "water_fraction_range",
)
DEFAULT_NOMINAL_COVERAGE = 0.8
FALLBACK_MIN_CM = 25.0
SUPPORTED_INTERVAL_RULES = ("two_regime",)
TRUTH_BANDS: tuple[tuple[float, float], ...] = ((5.0, 8.0), (8.0, 12.0), (12.0, 17.0), (17.0, 21.0))


def auto_depth_bands(depths: Sequence[float] | np.ndarray, n_bands: int = 4) -> tuple[tuple[float, float], ...]:
    """Build contiguous depth bands automatically from the empirical truth distribution."""
    y = np.asarray(depths, dtype=np.float64)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return TRUTH_BANDS
    lo, hi = float(y.min()), float(y.max())
    if hi - lo < 1e-6:
        b_lo = max(0.0, math.floor(lo))
        b_hi = math.ceil(hi) + 1.0
        return ((b_lo, b_hi),)
    qs = np.linspace(0.0, 1.0, max(2, int(n_bands) + 1))
    edges = np.quantile(y, qs)
    rounded: list[float] = [math.floor(float(edges[0]) * 100.0) / 100.0]
    for e in edges[1:-1]:
        val = round(float(e), 1)
        if val > rounded[-1]:
            rounded.append(val)
    top = round(math.ceil(float(edges[-1]) * 100.0) / 100.0 + 0.01, 2)
    if top <= rounded[-1]:
        top = round(rounded[-1] + 0.5, 2)
    rounded.append(top)
    return tuple((rounded[i], rounded[i + 1]) for i in range(len(rounded) - 1))


class SceneDepthError(ValueError):
    """Raised when a scene calibration is malformed or unidentifiable."""


def _finite(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def load(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    try:
        cal = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SceneDepthError(f"{target}: invalid JSON: {exc}") from exc
    if not isinstance(cal, dict):
        raise SceneDepthError(f"{target}: calibration must be a JSON object")
    missing = [key for key in REQUIRED_KEYS if key not in cal]
    if missing:
        raise SceneDepthError(f"{target}: missing required key(s): {', '.join(missing)}")
    for key in ("a", "b"):
        if _finite(cal.get(key)) is None:
            raise SceneDepthError(f"{target}: {key!r} must be a finite number")
    for key in ("threshold_cm", "half_width_below_cm", "half_width_above_cm"):
        val = _finite(cal.get(key))
        if val is None or val < 0.0:
            raise SceneDepthError(f"{target}: {key!r} must be a finite number >= 0")
    wf_range = cal.get("water_fraction_range")
    if not (isinstance(wf_range, (list, tuple)) and len(wf_range) == 2 and all(_finite(v) is not None for v in wf_range)):
        raise SceneDepthError(f"{target}: 'water_fraction_range' must be [lo, hi]")
    return cal


def _empirical_coverage(cal: dict[str, Any]) -> float | None:
    metrics = cal.get("metrics") or {}
    candidates = (
        cal.get("empirical_coverage"),
        metrics.get("coverage") if isinstance(metrics, dict) else None,
        (metrics.get("oof") or {}).get("coverage") if isinstance(metrics, dict) else None,
        (cal.get("gate") or {}).get("coverage"),
    )
    for val in candidates:
        num = _finite(val)
        if num is not None:
            return num
    return None


def _nominal_coverage(cal: dict[str, Any]) -> float:
    val = _finite(cal.get("interval_nominal_coverage"))
    return val if val is not None and 0.0 < val < 1.0 else DEFAULT_NOMINAL_COVERAGE


def fallback_interval(estimate_cm: float) -> list[float]:
    return [0.0, max(1.5 * float(estimate_cm), FALLBACK_MIN_CM)]


def _two_regime_interval(cal: dict[str, Any], estimate_cm: float) -> list[float] | None:
    threshold = _finite(cal.get("threshold_cm"))
    below = _finite(cal.get("half_width_below_cm"))
    above = _finite(cal.get("half_width_above_cm"))
    if threshold is None or below is None or above is None or below < 0.0 or above < 0.0:
        return None
    hw = below if estimate_cm < threshold else above
    lo, hi = max(0.0, estimate_cm - hw), estimate_cm + hw
    if math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo <= estimate_cm <= hi:
        return [lo, hi]
    return None


def _outside_domain(water_fraction: float, cal: dict[str, Any]) -> str | None:
    wf_range = cal.get("water_fraction_range")
    if not (isinstance(wf_range, (list, tuple)) and len(wf_range) == 2):
        return None
    lo, hi = _finite(wf_range[0]), _finite(wf_range[1])
    if lo is None or hi is None or lo > hi:
        return None
    if water_fraction < lo:
        return "below"
    return "above" if water_fraction > hi else None


def _range_bound_cm(cal: dict[str, Any], side: str | None) -> float | None:
    depth_range = cal.get("depth_range_cm") or cal.get("range_cm")
    if side is None or not (isinstance(depth_range, (list, tuple)) and len(depth_range) == 2):
        return None
    return _finite(depth_range[0] if side == "below" else depth_range[1])


def apply(cal: dict[str, Any], water_fraction: float | None) -> dict[str, Any]:
    """Predict depth cm and domain-guarded interval from ``water_fraction``."""
    if not isinstance(cal, dict):
        raise SceneDepthError("calibration must be a dict")
    a, b = _finite(cal.get("a")), _finite(cal.get("b"))
    if a is None or b is None:
        raise SceneDepthError("calibration is missing usable 'a'/'b'")
    rule = cal.get("interval_rule") or cal.get("method")
    common = {
        "scope": cal.get("scope"),
        "empirical_coverage": _empirical_coverage(cal),
        "interval_rule": rule,
        "water_model": cal.get("water_model"),
        "nominal_coverage": _nominal_coverage(cal),
    }

    wf = _finite(water_fraction)
    if wf is None:
        return {
            "estimate_cm": None,
            "interval_cm": None,
            "extrapolated": True,
            "side": None,
            "bound_cm": None,
            "abstain": True,
            "abstain_reason": "out_of_domain",
            **common,
        }

    estimate = max(0.0, a * (wf**b)) if wf > 0.0 else 0.0
    interval = _two_regime_interval(cal, estimate) if rule in SUPPORTED_INTERVAL_RULES else None
    if interval is None:
        interval = fallback_interval(estimate)

    side = _outside_domain(wf, cal)
    extrapolated = side is not None
    if extrapolated:
        interval = fallback_interval(estimate)
    return {
        "estimate_cm": float(estimate),
        "interval_cm": [float(interval[0]), float(interval[1])],
        "extrapolated": bool(extrapolated),
        "side": side,
        "bound_cm": _range_bound_cm(cal, side),
        "abstain": bool(extrapolated),
        "abstain_reason": "out_of_domain" if extrapolated else None,
        **common,
    }


def fit_power_law(fractions: Iterable[float], depths: Iterable[float]) -> tuple[float, float]:
    """Fit ``depth_cm = a * water_fraction ** b`` in log-log space on positive pairs."""
    f = np.asarray(list(fractions), dtype=np.float64)
    d = np.asarray(list(depths), dtype=np.float64)
    ok = np.isfinite(f) & np.isfinite(d) & (f > 0.0) & (d > 0.0)
    f, d = f[ok], d[ok]
    if f.size < 2 or np.unique(np.round(f, 8)).size < 2:
        raise SceneDepthError("need at least 2 distinct positive (water_fraction, depth_cm) pairs")
    b, log_a = np.polyfit(np.log(f), np.log(d), 1)
    a = float(np.exp(log_a))
    if not (math.isfinite(a) and math.isfinite(float(b))) or a <= 0.0:
        raise SceneDepthError("non-finite or non-positive power-law fit")
    return a, float(b)


def fit_two_regime_half_widths(
    pred: Sequence[float],
    truth: Sequence[float],
    *,
    threshold_cm: float = 10.0,
    alpha: float = 0.2,
    min_half_width: float = 1.0,
) -> tuple[float, float]:
    """Conformal-quantile half-widths below and above ``threshold_cm``."""
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    abs_err = np.abs(y - p)
    q_target = 1.0 - alpha

    def _q(arr: np.ndarray) -> float:
        if arr.size == 0:
            return float(min_half_width)
        k = min(math.ceil((arr.size + 1) * q_target), arr.size)
        return max(float(min_half_width), float(np.sort(arr)[k - 1]))

    below = abs_err[p < threshold_cm]
    above = abs_err[p >= threshold_cm]
    return _q(below), _q(above)


def _interval_metrics(pred: np.ndarray, lo: np.ndarray, hi: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    err = pred - truth
    inside = (truth >= lo) & (truth <= hi)
    ci_lo, ci_hi = bootstrap_ci(np.abs(err), n_boot=1000, seed=0)
    return {
        "n": int(len(truth)),
        "mae_cm": round(mae(pred, truth), 3),
        "mae_ci95": [round(ci_lo, 3), round(ci_hi, 3)],
        "coverage": round(float(np.mean(inside)), 3),
        "mean_width_cm": round(float(np.mean(hi - lo)), 3),
        "rmse_cm": round(rmse(pred, truth), 3),
        "bias_cm": round(float(np.mean(err)), 3),
        "r2": None if (r2 := r2_score(pred, truth)) is None else round(r2, 3),
    }


def band_breakdown(
    pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    truth: np.ndarray,
    bands: Sequence[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    resolved_bands = auto_depth_bands(truth) if bands is None else bands
    rows: list[dict[str, Any]] = []
    for b_lo, b_hi in resolved_bands:
        mask = (truth >= b_lo) & (truth < b_hi)
        if not mask.any():
            continue
        p, l_b, h_b, y = pred[mask], lo[mask], hi[mask], truth[mask]
        rows.append(
            {
                "band": f"[{b_lo:g},{b_hi:g})",
                "n": int(mask.sum()),
                "mae_cm": round(mae(p, y), 3),
                "bias_cm": round(float(np.mean(p - y)), 3),
                "coverage": round(float(np.mean((y >= l_b) & (y <= h_b))), 3),
                "mean_width_cm": round(float(np.mean(h_b - l_b)), 3),
            }
        )
    return rows


def blocked_cv_evaluate(
    fractions: Sequence[float],
    depths: Sequence[float],
    *,
    n_folds: int = 8,
    threshold_cm: float | None = None,
    alpha: float = 0.2,
    bands: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Contiguous temporal block cross-validation (no random split leakage)."""
    f = np.asarray(fractions, dtype=np.float64)
    y = np.asarray(depths, dtype=np.float64)
    n = len(f)
    if n < n_folds * 2:
        raise SceneDepthError(f"need at least {n_folds * 2} frames for {n_folds}-fold CV, got {n}")
    folds = np.array_split(np.arange(n), n_folds)
    oof_pred = np.empty(n, dtype=np.float64)
    oof_lo = np.empty(n, dtype=np.float64)
    oof_hi = np.empty(n, dtype=np.float64)

    for test_idx in folds:
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        a, b = fit_power_law(f[train_mask], y[train_mask])
        tr_pred = a * np.power(np.maximum(f[train_mask], 1e-9), b)
        fold_thr = float(np.median(y[train_mask])) if threshold_cm is None else float(threshold_cm)
        hw_b, hw_a = fit_two_regime_half_widths(tr_pred, y[train_mask], threshold_cm=fold_thr, alpha=alpha)
        te_pred = a * np.power(np.maximum(f[test_idx], 1e-9), b)
        hw = np.where(te_pred < fold_thr, hw_b, hw_a)
        oof_pred[test_idx] = te_pred
        oof_lo[test_idx] = np.maximum(0.0, te_pred - hw)
        oof_hi[test_idx] = te_pred + hw

    summary = _interval_metrics(oof_pred, oof_lo, oof_hi, y)
    summary["bands"] = band_breakdown(oof_pred, oof_lo, oof_hi, y, bands=bands)
    return summary


def stress_split_evaluate(
    fractions: Sequence[float],
    depths: Sequence[float],
    *,
    cut_ratio: float = 0.6,
    threshold_cm: float | None = None,
    alpha: float = 0.2,
) -> dict[str, Any]:
    """Forward (first 60% -> last 40%) and reverse temporal extrapolation checks."""
    f = np.asarray(fractions, dtype=np.float64)
    y = np.asarray(depths, dtype=np.float64)
    cut = int(round(cut_ratio * len(f)))
    out: dict[str, Any] = {}
    for name, tr, te in (
        ("forward", slice(None, cut), slice(cut, None)),
        ("reverse", slice(cut, None), slice(None, cut)),
    ):
        a, b = fit_power_law(f[tr], y[tr])
        tr_pred = a * np.power(np.maximum(f[tr], 1e-9), b)
        split_thr = float(np.median(y[tr])) if threshold_cm is None else float(threshold_cm)
        hw_b, hw_a = fit_two_regime_half_widths(tr_pred, y[tr], threshold_cm=split_thr, alpha=alpha)
        te_pred = a * np.power(np.maximum(f[te], 1e-9), b)
        hw = np.where(te_pred < split_thr, hw_b, hw_a)
        out[name] = _interval_metrics(te_pred, np.maximum(0.0, te_pred - hw), te_pred + hw, y[te])
    return out


def fit_scene_calibration(
    fractions: Sequence[float],
    depths: Sequence[float],
    *,
    camera: str = "custom_camera",
    date: str = "",
    water_model: str = "water_presence_v1",
    scope: str = "site-specific CCTV calibration",
    source: str = "cm_check",
    threshold_cm: float | None = None,
    alpha: float = 0.2,
    n_folds: int = 8,
    bands: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Fit full power-law + two-regime interval and attach honest blocked-CV gate metrics."""
    f = np.asarray(fractions, dtype=np.float64)
    y = np.asarray(depths, dtype=np.float64)
    ok = np.isfinite(f) & np.isfinite(y) & (f > 0.0) & (y > 0.0)
    f, y = f[ok], y[ok]
    a, b = fit_power_law(f, y)
    pred = a * np.power(f, b)
    resolved_thr = round(float(np.median(y)), 2) if threshold_cm is None else float(threshold_cm)
    hw_b, hw_a = fit_two_regime_half_widths(pred, y, threshold_cm=resolved_thr, alpha=alpha)
    oof = blocked_cv_evaluate(f, y, n_folds=n_folds, threshold_cm=threshold_cm, alpha=alpha, bands=bands)
    stress = stress_split_evaluate(f, y, threshold_cm=threshold_cm, alpha=alpha)
    gates = cctv_calibration_gates(oof)
    passed = all(gates.values())
    return {
        "kind": "cctv_scene_powerlaw",
        "method": "two_regime",
        "a": round(a, 5),
        "b": round(b, 5),
        "n": int(len(f)),
        "source": source,
        "alpha": float(alpha),
        "interval_rule": "two_regime",
        "threshold_cm": float(resolved_thr),
        "half_width_below_cm": round(hw_b, 3),
        "half_width_above_cm": round(hw_a, 3),
        "interval_nominal_coverage": round(1.0 - alpha, 3),
        "scope": scope,
        "camera": camera,
        "date": date,
        "water_fraction_range": [float(f.min()), float(f.max())],
        "depth_range_cm": [float(y.min()), float(y.max())],
        "range_cm": [float(y.min()), float(y.max())],
        "water_model": water_model,
        "valid_only_for_this_camera": True,
        "calibrated": bool(passed and source == "cm_check"),
        "usable": bool(passed),
        "empirical_coverage": oof["coverage"],
        "metrics": {"oof": oof, **stress},
        "gate": {
            "pass": bool(passed),
            "checks": gates,
            "mae_cm": oof["mae_cm"],
            "coverage": oof["coverage"],
            "n": int(len(f)),
        },
    }
