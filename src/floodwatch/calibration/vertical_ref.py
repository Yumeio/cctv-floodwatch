"""Vertical reference segments: pole, signpost, or wall with known height -> local depth."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from floodwatch.calibration.scene import fit_power_law as _fit_power_law_ab
from floodwatch.calibration.static_ref import resolve_xy

WET_THRESHOLD = 0.5
ENDPOINT_SIGMA_PX = 1.0
MIN_SEGMENT_PX = 20.0
Z80 = 1.2815515655446004


class VerticalRefError(ValueError):
    """Malformed segment or input unable to yield a depth."""


def _as_mask(mask: Any) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        if arr.shape[0] <= 4 and arr.shape[0] < arr.shape[1] and arr.shape[0] < arr.shape[2]:
            arr = arr.argmax(0) if arr.shape[0] > 1 else arr[0]
        elif arr.shape[-1] <= 4:
            arr = arr[..., 0]
        else:
            raise VerticalRefError(f"mask shape {arr.shape} is not single-channel")
    if arr.ndim != 2:
        raise VerticalRefError(f"mask must be 2D, got shape {arr.shape}")
    return arr if arr.dtype == np.bool_ else (arr > 0.5)


def _window_fraction(row: np.ndarray, x_center: float, half_width: int, mode: str, offset: int | None = None) -> float:
    width = row.size
    hw = max(1, int(half_width))
    xc = int(round(x_center))
    if mode == "center":
        x0, x1 = max(0, xc - hw), min(width, xc + hw + 1)
        return float(row[x0:x1].mean()) if x1 > x0 else math.nan
    if mode != "sides":
        raise VerticalRefError(f"mode must be 'center' or 'sides', got {mode!r}")
    gap = hw + 3 if offset is None else max(hw + 1, int(offset))
    vals: list[np.ndarray] = []
    for c in (xc - gap, xc + gap):
        x0, x1 = max(0, c - hw), min(width, c + hw + 1)
        if x1 > x0:
            vals.append(row[x0:x1])
    if not vals:
        x0, x1 = max(0, xc - hw), min(width, xc + hw + 1)
        return float(row[x0:x1].mean()) if x1 > x0 else math.nan
    return float(np.concatenate(vals).mean())


def waterline_y(
    mask: Any,
    base_xy: Sequence[float],
    top_xy: Sequence[float],
    *,
    half_width: int = 6,
    mode: str = "sides",
    offset_px: int | None = None,
) -> dict[str, Any]:
    wet = _as_mask(mask)
    height, _ = wet.shape
    if not (isinstance(base_xy, (list, tuple)) and len(base_xy) == 2):
        raise VerticalRefError("base_xy must be [x, y]")
    if not (isinstance(top_xy, (list, tuple)) and len(top_xy) == 2):
        raise VerticalRefError("top_xy must be [x, y]")
    x_base, y_base = float(base_xy[0]), float(base_xy[1])
    x_top, y_top = float(top_xy[0]), float(top_xy[1])
    if not all(math.isfinite(v) for v in (x_base, y_base, x_top, y_top)):
        raise VerticalRefError("segment coordinates must be finite")
    if y_base < y_top:
        y_base, y_top = y_top, y_base
        x_base, x_top = x_top, x_base
    y0 = max(0, int(math.ceil(y_top)))
    y1 = min(height - 1, int(math.floor(y_base)))
    if y1 - y0 < 2:
        raise VerticalRefError("segment is outside frame or shorter than 2 px")

    rows: list[int] = []
    fractions: list[float] = []
    span = y_base - y_top
    for y in range(y0, y1 + 1):
        x = x_base if span == 0 else x_base + (x_top - x_base) * (y - y_base) / (y_top - y_base)
        frac = _window_fraction(wet[y], x, half_width, mode, offset_px)
        if math.isfinite(frac):
            rows.append(y)
            fractions.append(frac)
    if len(rows) < 3:
        raise VerticalRefError("no valid mask pixels along segment")

    frac_arr = np.asarray(fractions, dtype=np.float64)
    row_arr = np.asarray(rows, dtype=np.float64)
    is_wet = frac_arr >= WET_THRESHOLD
    if not is_wet[-1]:
        return {"y": float(y_base), "sigma_px": ENDPOINT_SIGMA_PX, "bound": "below", "wet_fraction": 0.0, "y_base": float(y_base), "y_top": float(y_top)}
    if is_wet[0]:
        return {"y": float(y_top), "sigma_px": ENDPOINT_SIGMA_PX, "bound": "above", "wet_fraction": 1.0, "y_base": float(y_base), "y_top": float(y_top)}

    boundary: float | None = None
    for i in range(len(rows) - 1, 0, -1):
        if is_wet[i] and not is_wet[i - 1]:
            f_dry, f_wet = frac_arr[i - 1], frac_arr[i]
            t = (WET_THRESHOLD - f_dry) / (f_wet - f_dry) if f_wet != f_dry else 0.0
            boundary = float(row_arr[i - 1] + t * (row_arr[i] - row_arr[i - 1]))
            break
    if boundary is None:
        boundary = float(row_arr[is_wet].min())
    transition = int(np.sum((frac_arr > 0.2) & (frac_arr < 0.8)))
    sigma = max(ENDPOINT_SIGMA_PX, 0.5 * float(max(1, transition)))
    return {
        "y": boundary,
        "sigma_px": float(min(10.0, sigma)),
        "bound": None,
        "wet_fraction": float(frac_arr[is_wet].mean()),
        "y_base": float(y_base),
        "y_top": float(y_top),
    }


def segment_estimate(
    segment: dict[str, Any],
    point: dict[str, Any] | None,
    mask: Any,
    *,
    half_width: int | None = None,
    endpoint_sigma_px: float = ENDPOINT_SIGMA_PX,
    frame_size: Sequence[float] | None = None,
    coord_space: str = "pixel",
) -> dict[str, Any]:
    if not isinstance(segment, dict):
        raise VerticalRefError("segment must be an object")
    raw_base_xy = segment.get("base_xy") or (point or {}).get("xy")
    raw_top_xy = segment.get("top_xy")
    if not raw_base_xy or not raw_top_xy:
        raise VerticalRefError("segment needs base_xy/top_xy (or a linked point)")
    wet = _as_mask(mask)
    mh, mw = wet.shape
    eff_space = str(segment.get("coord_space") or coord_space or "pixel")
    base_xy = list(resolve_xy(raw_base_xy, (mw, mh), frame_size=frame_size, coord_space=eff_space))
    top_xy = list(resolve_xy(raw_top_xy, (mw, mh), frame_size=frame_size, coord_space=eff_space))
    height_cm = float(segment.get("height_cm") or 0.0)
    if not math.isfinite(height_cm) or height_cm <= 0.0:
        raise VerticalRefError("segment.height_cm must be > 0")
    height_sd_raw = segment.get("height_sd_cm")
    height_sd = float(height_sd_raw) if height_sd_raw is not None else 0.10 * height_cm
    if not math.isfinite(height_sd) or height_sd < 0.0:
        raise VerticalRefError("segment.height_sd_cm must be >= 0")
    mode = str(segment.get("mode") or "sides")
    sx = (
        float(mw) / float(frame_size[0])
        if (eff_space == "pixel" and frame_size is not None and len(frame_size) == 2 and float(frame_size[0]) > 0.0)
        else 1.0
    )
    hw = int(half_width if half_width is not None else segment.get("half_width") or 6)
    raw_obj_half = float(segment.get("object_half_width_px") or 0.0)
    obj_half = int(round(raw_obj_half * sx)) if raw_obj_half > 0.0 else 0
    offset = hw + 3 + max(0, obj_half) if mode == "sides" else None
    min_px = float(segment.get("min_segment_px") or MIN_SEGMENT_PX)

    wl = waterline_y(wet, base_xy, top_xy, half_width=hw, mode=mode, offset_px=offset)
    y_base, y_top = float(wl["y_base"]), float(wl["y_top"])
    delta = y_base - y_top
    if abs(delta) < min_px:
        return {
            "usable": False,
            "reason": "segment_too_short",
            "name": segment.get("name"),
            "point": (point or {}).get("name"),
            "segment_px": abs(delta),
        }

    f = min(max((y_base - float(wl["y"])) / delta if delta else 0.0, 0.0), 1.0)
    sigma_f = math.sqrt(endpoint_sigma_px**2 + float(wl["sigma_px"]) ** 2 + endpoint_sigma_px**2) / abs(delta)
    sigma_depth = math.sqrt((height_cm * sigma_f) ** 2 + (f * height_sd) ** 2)
    depth = f * height_cm
    bound = wl["bound"]
    if bound == "above":
        depth, f = height_cm, 1.0
        lo, mid, hi = depth, depth, depth + 2.0 * Z80 * sigma_depth
    elif bound == "below":
        depth, f = 0.0, 0.0
        lo, mid, hi = 0.0, 0.0, Z80 * sigma_depth
    else:
        lo, mid, hi = max(0.0, depth - Z80 * sigma_depth), depth, depth + Z80 * sigma_depth

    z_base = None if point is None else point.get("ground_cm")
    z_tol = 0.0 if point is None else float(point.get("tol_cm") or 0.0)
    if z_base is None:
        z_base = segment.get("base_elevation_cm")
        z_tol = float(segment.get("base_elevation_tol_cm") or 0.0)
    if z_base is not None:
        z_base = float(z_base)
    level_cm = None if z_base is None else z_base + depth
    level_interval = None
    if level_cm is not None:
        sigma_level = math.sqrt(sigma_depth**2 + z_tol**2)
        level_interval = [max(0.0, level_cm - Z80 * sigma_level), level_cm + Z80 * sigma_level]

    return {
        "usable": True,
        "name": segment.get("name"),
        "kind": segment.get("kind"),
        "point": (point or {}).get("name"),
        "base_xy": [round(float(v), 2) for v in base_xy],
        "top_xy": [round(float(v), 2) for v in top_xy],
        "height_cm": round(height_cm, 2),
        "height_sd_cm": round(height_sd, 2),
        "height_method": segment.get("height_method"),
        "segment_px": round(abs(delta), 1),
        "waterline_y": round(float(wl["y"]), 2),
        "waterline_sigma_px": round(float(wl["sigma_px"]), 2),
        "wet_fraction": round(float(wl["wet_fraction"]), 4),
        "f": round(float(f), 4),
        "sigma_f": round(float(sigma_f), 4),
        "depth_cm": round(float(depth), 2),
        "sigma_cm": round(float(sigma_depth), 2),
        "interval_cm": [round(float(lo), 2), round(float(mid), 2), round(float(hi), 2)],
        "bound": bound,
        "severity": bool((point or {}).get("severity", segment.get("severity", False))),
        "z_base_cm": None if z_base is None else round(z_base, 2),
        "level_cm": None if level_cm is None else round(level_cm, 2),
        "level_interval_cm": None if level_interval is None else [round(float(v), 2) for v in level_interval],
    }


def fuse_estimates(estimates: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    usable = [e for e in estimates if e.get("usable")]
    if not usable:
        return None
    points = [e for e in usable if e.get("bound") is None]
    if not points:
        best = min(usable, key=lambda e: float(e.get("sigma_cm") or 1e9))
        return {
            "estimate_cm": float(best["depth_cm"]),
            "interval_cm": [float(best["interval_cm"][0]), float(best["interval_cm"][2])],
            "sigma_cm": float(best.get("sigma_cm") or 0.0),
            "n": 1,
            "spread_cm": 0.0,
            "sources": [best.get("name")],
            "bound": best.get("bound"),
            "inconsistent": False,
            "members": [],
        }

    groups: dict[Any, list[dict[str, Any]]] = {}
    for idx, est in enumerate(points):
        key = est.get("point") or tuple(est.get("base_xy") or ()) or est.get("name") or idx
        groups.setdefault(key, []).append(est)

    reps: list[dict[str, Any]] = []
    inconsistent = False
    members: list[dict[str, Any]] = []

    def central(est: dict[str, Any]) -> bool:
        f = est.get("f")
        return f is None or 0.15 <= float(f) <= 0.85

    for grp in groups.values():
        best = min(grp, key=lambda e: (not central(e), float(e.get("sigma_cm") or 1e9)))
        reps.append(best)
        for est in grp:
            gap = abs(float(est["depth_cm"]) - float(best["depth_cm"]))
            tol = max(3.0, 0.25 * max(abs(float(best["depth_cm"])), abs(float(est["depth_cm"]))))
            if est is not best and gap > tol:
                inconsistent = True
            members.append(
                {
                    "name": est.get("name"),
                    "depth_cm": est.get("depth_cm"),
                    "sigma_cm": est.get("sigma_cm"),
                    "f": est.get("f"),
                    "selected": est is best,
                }
            )

    weights = np.asarray([1.0 / max(float(e.get("sigma_cm") or 1e-6), 1e-6) ** 2 for e in reps], dtype=np.float64)
    values = np.asarray([float(e["depth_cm"]) for e in reps], dtype=np.float64)
    weights = weights / weights.sum()
    estimate = float(np.sum(weights * values))
    sigma = float(math.sqrt(np.sum((weights**2) * np.asarray([max(float(e.get("sigma_cm") or 0.0), 1e-6) ** 2 for e in reps]))))
    spread = float(math.sqrt(np.sum(weights * (values - estimate) ** 2)))
    if len(reps) > 1 and spread > 2.0 * sigma:
        sigma = spread
    return {
        "estimate_cm": round(estimate, 2),
        "interval_cm": [round(max(0.0, estimate - Z80 * sigma), 2), round(estimate + Z80 * sigma, 2)],
        "sigma_cm": round(sigma, 2),
        "n": len(reps),
        "spread_cm": round(spread, 2),
        "sources": [e.get("name") for e in reps],
        "bound": None,
        "inconsistent": inconsistent,
        "members": members,
    }


def fit_power_law(fractions: Iterable[float], depths: Iterable[float], weights: Iterable[float] | None = None) -> dict[str, Any]:
    f = np.asarray(list(fractions), dtype=np.float64)
    d = np.asarray(list(depths), dtype=np.float64)
    ok = np.isfinite(f) & np.isfinite(d) & (f > 0.0) & (d > 0.0)
    f, d = f[ok], d[ok]
    if f.size < 2 or np.unique(np.round(f, 6)).size < 2:
        raise VerticalRefError("need at least 2 distinct positive (water_fraction, depth_cm) pairs")
    if weights is None:
        a, b = _fit_power_law_ab(f, d)
    else:
        w = np.asarray(list(weights), dtype=np.float64)[ok]
        w = np.where(np.isfinite(w) & (w > 0.0), w, 1.0)
        b_f, log_a = np.polyfit(np.log(f), np.log(d), 1, w=np.sqrt(w))
        a, b = float(np.exp(log_a)), float(b_f)
    pred = a * np.power(f, b)
    resid = pred - d
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((d - d.mean()) ** 2))
    return {
        "a": a,
        "b": b,
        "n": int(f.size),
        "mae_cm": float(np.mean(np.abs(resid))),
        "bias_cm": float(np.mean(resid)),
        "rmse_cm": float(math.sqrt(ss_res / f.size)),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None,
        "fraction_range": [float(f.min()), float(f.max())],
        "depth_range_cm": [float(d.min()), float(d.max())],
        "residuals_cm": [float(v) for v in resid],
    }


def powerlaw_calibration(
    fractions: Iterable[float],
    depths: Iterable[float],
    *,
    weights: Iterable[float] | None = None,
    source: str = "marks",
    alpha: float = 0.2,
    scope: str = "marks-based local depth; heights are inferred or standard, not surveyed",
) -> dict[str, Any]:
    fit = fit_power_law(fractions, depths, weights)
    residuals = np.asarray(fit["residuals_cm"], dtype=np.float64)
    half = max(1.0, float(np.quantile(np.abs(residuals), 0.8))) if residuals.size else 10.0
    lo, hi = fit["depth_range_cm"]
    return {
        "kind": "cctv_scene_powerlaw",
        "method": "two_regime",
        "a": fit["a"],
        "b": fit["b"],
        "n": fit["n"],
        "source": source,
        "alpha": float(alpha),
        "interval_rule": "two_regime",
        "threshold_cm": float(0.5 * (lo + hi)),
        "half_width_below_cm": half,
        "half_width_above_cm": half,
        "interval_nominal_coverage": 0.8,
        "scope": scope,
        "water_fraction_range": fit["fraction_range"],
        "depth_range_cm": fit["depth_range_cm"],
        "range_cm": [lo, hi],
        "fitted_on": source,
        "calibrated": source == "cm_check",
        "usable": True,
        "metrics": {
            "mae_cm": fit["mae_cm"],
            "bias_cm": fit["bias_cm"],
            "rmse_cm": fit["rmse_cm"],
            "r2": fit["r2"],
            "n": fit["n"],
        },
    }
