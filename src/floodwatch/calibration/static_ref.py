"""Static ground references for a fixed camera: per-pixel threshold map, named points, and 3-state road status."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MAX_ERR = 0.10
MIN_GROUND_TOL_CM = 1.0
POINT_BOUNDS = ("value", "upper", "lower")
COORD_SPACES = ("pixel", "normalized")


def resolve_xy(
    xy: tuple[float, float] | list[float],
    target_wh: tuple[int, int],
    *,
    frame_size: tuple[float, float] | list[float] | None = None,
    coord_space: str = "pixel",
) -> tuple[float, float]:
    """Map a reference ``[x, y]`` coordinate to ``target_wh = (width, height)`` pixels."""
    tw, th = float(target_wh[0]), float(target_wh[1])
    x, y = float(xy[0]), float(xy[1])
    if coord_space == "normalized":
        return x * tw, y * th
    if frame_size is not None and len(frame_size) == 2:
        fw, fh = float(frame_size[0]), float(frame_size[1])
        if fw > 0.0 and fh > 0.0 and (abs(fw - tw) > 1e-6 or abs(fh - th) > 1e-6):
            return x * (tw / fw), y * (th / fh)
    return x, y


class StaticRefError(ValueError):
    """Malformed reference file or threshold map, or invalid input shapes."""


def fit_threshold_map(masks: np.ndarray, levels: np.ndarray, max_err: float = DEFAULT_MAX_ERR) -> dict[str, Any]:
    """Learn per-pixel wet/dry cut thresholds from an event sequence ``masks[T,H,W]`` & ``levels[T]``."""
    masks_b = np.asarray(masks).astype(bool)
    levels_f = np.asarray(levels, dtype=np.float64)
    if masks_b.ndim != 3 or levels_f.ndim != 1 or len(masks_b) != len(levels_f):
        raise StaticRefError("masks must be [T, H, W] and levels [T]")
    n = len(levels_f)
    if n < 2:
        raise StaticRefError("at least two frames are needed")
    if not np.all(np.isfinite(levels_f)):
        raise StaticRefError("levels must be finite")

    order = np.argsort(levels_f, kind="stable")
    sorted_levels = levels_f[order]
    wet = masks_b[order].astype(np.int32)
    wet_below = np.concatenate([np.zeros((1,) + wet.shape[1:], np.int32), np.cumsum(wet, 0)])
    total_wet = wet_below[-1]
    k = np.arange(n + 1, dtype=np.int32)[:, None, None]
    disagreements = wet_below + ((n - k) - (total_wet[None] - wet_below))
    index = disagreements.argmin(0)
    err = disagreements.min(0) / float(n)

    lo = np.concatenate([[sorted_levels[0]], sorted_levels])
    hi = np.concatenate([sorted_levels, [sorted_levels[-1]]])
    valid = (index > 0) & (index < n) & (err <= float(max_err))
    return {
        "index": index.astype(np.uint16),
        "lo": lo.astype(np.float32),
        "hi": hi.astype(np.float32),
        "err": err.astype(np.float32),
        "valid": valid,
        "n_frames": n,
        "level_range": [float(sorted_levels[0]), float(sorted_levels[-1])],
        "max_err": float(max_err),
    }


def save_threshold_map(path: str | Path, tmap: dict[str, Any], **meta: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        index=tmap["index"],
        lo=tmap["lo"],
        hi=tmap["hi"],
        valid=tmap["valid"],
        err=np.asarray(tmap["err"], dtype=np.float16),
        meta=json.dumps(
            {
                "n_frames": int(tmap["n_frames"]),
                "level_range": list(tmap["level_range"]),
                "max_err": float(tmap.get("max_err", DEFAULT_MAX_ERR)),
                **meta,
            }
        ),
    )


def load_threshold_map(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    with np.load(target, allow_pickle=False) as data:
        missing = [key for key in ("index", "lo", "hi", "valid", "meta") if key not in data.files]
        if missing:
            raise StaticRefError(f"{target}: missing array(s): {', '.join(missing)}")
        meta = json.loads(str(data["meta"]))
        tmap: dict[str, Any] = {
            "index": data["index"],
            "lo": data["lo"],
            "hi": data["hi"],
            "valid": data["valid"].astype(bool),
            "err": data["err"].astype(np.float32) if "err" in data.files else None,
            **meta,
        }
    if tmap["index"].shape != tmap["valid"].shape or tmap["index"].ndim != 2:
        raise StaticRefError(f"{target}: 'index' and 'valid' must share [H, W] shape")
    if len(tmap["lo"]) != len(tmap["hi"]) or int(tmap["index"].max()) >= len(tmap["lo"]):
        raise StaticRefError(f"{target}: 'lo'/'hi' do not cover every cut in 'index'")
    return tmap


def _fit_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise StaticRefError("mask must be [H, W]")
    if arr.shape != tuple(shape):
        rows = (np.arange(shape[0]) * arr.shape[0] / shape[0]).astype(int)
        cols = (np.arange(shape[1]) * arr.shape[1] / shape[1]).astype(int)
        arr = arr[rows][:, cols]
    return arr.astype(bool)


def estimate_level(mask: np.ndarray, tmap: dict[str, Any], step_cm: float = 0.05) -> dict[str, Any]:
    """Infer water level ``L`` from wet/dry voting of valid threshold-map pixels."""
    valid = tmap["valid"]
    wet = _fit_mask(mask, valid.shape)[valid]
    cuts = tmap["index"][valid].astype(np.int64)
    n_pixels = int(cuts.size)
    if n_pixels == 0:
        return {"level_cm": None, "disagreement": None, "n_pixels": 0, "bound": None}

    n_cuts = len(tmap["lo"])
    n_wet = np.bincount(cuts[wet], minlength=n_cuts).astype(np.float64)
    n_dry = np.bincount(cuts[~wet], minlength=n_cuts).astype(np.float64)
    used = np.flatnonzero(n_wet + n_dry)
    lo = np.asarray(tmap["lo"], dtype=np.float64)[used]
    hi = np.asarray(tmap["hi"], dtype=np.float64)[used]
    n_wet, n_dry = n_wet[used], n_dry[used]

    if not wet.any():
        return {"level_cm": float(lo.min()), "disagreement": 0.0, "n_pixels": n_pixels, "bound": "below"}
    if wet.all():
        return {"level_cm": float(hi.max()), "disagreement": 0.0, "n_pixels": n_pixels, "bound": "above"}

    grid = np.arange(lo.min(), hi.max() + step_cm, step_cm)
    width = np.maximum(hi - lo, 1e-6)
    p_wet = np.clip((grid[None, :] - lo[:, None]) / width[:, None], 0.0, 1.0)
    cost = n_wet @ (1.0 - p_wet) + n_dry @ p_wet
    best = float(cost.min())
    ties = np.flatnonzero(cost <= best + 1e-9)
    return {
        "level_cm": float(grid[ties].mean()),
        "disagreement": best / n_pixels,
        "n_pixels": n_pixels,
        "bound": None,
    }


def point_ground(tmap: dict[str, Any], xy: tuple[float, float], radius: int = 3) -> dict[str, Any]:
    index = tmap["index"]
    h, w = index.shape
    x, y = int(round(xy[0])), int(round(xy[1]))
    if not (0 <= x < w and 0 <= y < h):
        raise StaticRefError(f"point {xy} is outside {w}x{h} map")
    ys, xs = slice(max(0, y - radius), min(h, y + radius + 1)), slice(max(0, x - radius), min(w, x + radius + 1))
    cuts = index[ys, xs].astype(np.int64).ravel()
    n = int(tmap["n_frames"])
    level_lo, level_hi = tmap["level_range"]
    if float(np.mean(cuts == 0)) >= 0.5:
        return {"ground_cm": float(level_lo), "bound": "upper", "tol_cm": 0.0, "n_pixels": int(cuts.size)}
    if float(np.mean(cuts == n)) >= 0.5:
        return {"ground_cm": float(level_hi), "bound": "lower", "tol_cm": 0.0, "n_pixels": int(cuts.size)}
    inside = cuts[(cuts > 0) & (cuts < n)]
    mid = 0.5 * (np.asarray(tmap["lo"], np.float64)[inside] + np.asarray(tmap["hi"], np.float64)[inside])
    p10, p50, p90 = np.percentile(mid, [10, 50, 90])
    return {
        "ground_cm": float(p50),
        "bound": "value",
        "tol_cm": float(max(0.5 * (p90 - p10), MIN_GROUND_TOL_CM)),
        "n_pixels": int(inside.size),
    }


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value))


def load_references(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    try:
        refs = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StaticRefError(f"{target}: invalid JSON: {exc}") from exc
    if not isinstance(refs, dict):
        raise StaticRefError(f"{target}: references must be a JSON object")
    points = refs.get("points", []) or []
    segments = refs.get("segments", []) or []
    if not isinstance(points, list) or not isinstance(segments, list):
        raise StaticRefError(f"{target}: 'points' and 'segments' must be lists")
    if not points and not segments:
        raise StaticRefError(f"{target}: at least one 'point' or 'segment' is required")
    if not isinstance(refs.get("datum"), str) or not refs["datum"]:
        raise StaticRefError(f"{target}: 'datum' must be a non-empty string")
    coord_space = str(refs.get("coord_space") or "pixel")
    if coord_space not in COORD_SPACES:
        raise StaticRefError(f"{target}: 'coord_space' must be one of {COORD_SPACES}")
    frame_size = refs.get("frame_size")
    if frame_size is not None:
        if not (
            isinstance(frame_size, (list, tuple))
            and len(frame_size) == 2
            and all(_finite_number(v) and float(v) > 0.0 for v in frame_size)
        ):
            raise StaticRefError(f"{target}: 'frame_size' must be [width, height] with values > 0")

    def _validate_xy(val: Any, ctx: str) -> None:
        if not (isinstance(val, (list, tuple)) and len(val) == 2 and all(_finite_number(v) for v in val)):
            raise StaticRefError(f"{target}: {ctx} must be [x, y]")
        if coord_space == "normalized" and not (0.0 <= float(val[0]) <= 1.0 and 0.0 <= float(val[1]) <= 1.0):
            raise StaticRefError(f"{target}: {ctx} must be in [0, 1] when coord_space='normalized'")

    point_names: set[str] = set()
    for pt in points:
        name = pt.get("name") if isinstance(pt, dict) else None
        if not name or name in point_names:
            raise StaticRefError(f"{target}: every point needs a unique 'name'")
        point_names.add(name)
        _validate_xy(pt.get("xy"), f"point {name!r}: 'xy'")
        if pt.get("bound") not in POINT_BOUNDS:
            raise StaticRefError(f"{target}: point {name!r}: 'bound' must be one of {POINT_BOUNDS}")
        for key in ("ground_cm", "tol_cm"):
            if not _finite_number(pt.get(key)):
                raise StaticRefError(f"{target}: point {name!r}: {key!r} must be a finite number")
        if pt["tol_cm"] < 0:
            raise StaticRefError(f"{target}: point {name!r}: 'tol_cm' must be >= 0")
        severity = pt.get("severity", False)
        if not isinstance(severity, bool):
            raise StaticRefError(f"{target}: point {name!r}: 'severity' must be bool")
        if severity and pt["bound"] == "upper":
            raise StaticRefError(
                f"{target}: point {name!r}: severity point cannot have bound='upper' (always wet)"
            )

    seg_names: set[str] = set()
    for seg in segments:
        name = seg.get("name") if isinstance(seg, dict) else None
        if not name or name in seg_names:
            raise StaticRefError(f"{target}: every segment needs a unique 'name'")
        seg_names.add(name)
        pt_name = seg.get("point")
        base_xy = seg.get("base_xy")
        if pt_name is not None:
            if pt_name not in point_names:
                raise StaticRefError(f"{target}: segment {name!r}: unknown point {pt_name!r}")
            if base_xy is not None:
                raise StaticRefError(f"{target}: segment {name!r}: provide 'point' or 'base_xy', not both")
        else:
            _validate_xy(base_xy, f"segment {name!r}: 'base_xy'")
        _validate_xy(seg.get("top_xy"), f"segment {name!r}: 'top_xy'")
        if not _finite_number(seg.get("height_cm")) or seg["height_cm"] <= 0:
            raise StaticRefError(f"{target}: segment {name!r}: 'height_cm' must be > 0")
        if "height_sd_cm" in seg and (not _finite_number(seg["height_sd_cm"]) or seg["height_sd_cm"] < 0):
            raise StaticRefError(f"{target}: segment {name!r}: 'height_sd_cm' must be >= 0")
        if seg.get("mode", "sides") not in ("sides", "center"):
            raise StaticRefError(f"{target}: segment {name!r}: 'mode' must be 'sides' or 'center'")
        if "min_segment_px" in seg and (not _finite_number(seg["min_segment_px"]) or seg["min_segment_px"] <= 0):
            raise StaticRefError(f"{target}: segment {name!r}: 'min_segment_px' must be > 0")
        if "object_half_width_px" in seg and (
            not _finite_number(seg["object_half_width_px"]) or seg["object_half_width_px"] < 0
        ):
            raise StaticRefError(f"{target}: segment {name!r}: 'object_half_width_px' must be >= 0")
        if "base_elevation_cm" in seg and not _finite_number(seg["base_elevation_cm"]):
            raise StaticRefError(f"{target}: segment {name!r}: 'base_elevation_cm' must be finite")
        if "base_elevation_tol_cm" in seg and (
            not _finite_number(seg["base_elevation_tol_cm"]) or seg["base_elevation_tol_cm"] < 0
        ):
            raise StaticRefError(f"{target}: segment {name!r}: 'base_elevation_tol_cm' must be >= 0")
        if "severity" in seg and not isinstance(seg["severity"], bool):
            raise StaticRefError(f"{target}: segment {name!r}: 'severity' must be bool")

    refs["coord_space"] = coord_space
    refs["points"] = points
    refs["segments"] = segments
    return refs


def depth_at_point(level_cm: float, level_interval: tuple[float, float], point: dict[str, Any]) -> dict[str, Any]:
    ground, tol, bound = float(point["ground_cm"]), float(point["tol_cm"]), point["bound"]
    lo, hi = float(level_interval[0]), float(level_interval[1])
    depth = max(0.0, float(level_cm) - ground)
    out: dict[str, Any] = {
        "name": point["name"],
        "label": point.get("label"),
        "xy": [float(point["xy"][0]), float(point["xy"][1])],
        "ground_cm": round(ground, 2),
        "depth_cm": round(depth, 2),
        "severity": bool(point.get("severity", False)),
    }
    if bound == "value":
        out.update(
            relation="=",
            interval_cm=[round(max(0.0, lo - ground - tol), 2), round(max(0.0, hi - ground + tol), 2)],
        )
    elif bound == "upper":
        out.update(relation=">=", interval_cm=None)
    else:
        out.update(relation="=" if depth == 0.0 else "<=", interval_cm=[0.0, round(max(0.0, hi - ground), 2)])
    return out


def severity_point(points: list[dict[str, Any]]) -> dict[str, Any] | None:
    marked = [p for p in points if p.get("severity")]
    if not marked:
        return None
    return max(marked, key=lambda p: (p["depth_cm"], (p.get("interval_cm") or [0.0, 0.0])[1]))


def apply_references(refs: dict[str, Any], level_cm: float, level_interval: tuple[float, float]) -> dict[str, Any]:
    points = [depth_at_point(level_cm, level_interval, pt) for pt in refs["points"]]
    severity = [p for p in points if p.get("severity")]
    others = [p for p in points if not p.get("severity")]
    if severity and all(p["depth_cm"] == 0.0 for p in severity):
        state = "water_not_on_road" if any(p["depth_cm"] > 0.0 for p in others) else "dry"
    elif severity:
        state = "road_flooded"
    else:
        state = None
    return {
        "datum": refs["datum"],
        "ground_source": refs.get("ground_source"),
        "road_state": state,
        "points": points,
    }
