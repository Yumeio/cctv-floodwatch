"""C3 hybrid out-of-range estimator for calibrated fixed cameras.

Policy:
- Inside the threshold map's fitted ``level_range`` (and ``bound is None``): use the threshold map.
- Below the threshold map's lower bound (receding shallow limb, monotone): fall back to the fitted
  power law as long as ``water_fraction <= max_water_fraction``.
- Above the fitted range: abstain (``out_of_domain``) rather than extrapolating.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from floodwatch.calibration import scene as scene_cal_mod
from floodwatch.calibration import static_ref
from floodwatch.core.stats import mae


@dataclass(frozen=True)
class HybridConfig:
    allow_lower_powerlaw: bool = True
    allow_upper_extrapolation: bool = False
    lower_margin_cm: float = 0.0


def predict_hybrid(
    mask: np.ndarray,
    water_fraction: float,
    tmap: dict[str, Any],
    scene_cal: dict[str, Any],
    cfg: HybridConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or HybridConfig()
    map_est = static_ref.estimate_level(mask, tmap)
    lo_range, hi_range = (float(v) for v in tmap["level_range"])
    in_map_range = (
        map_est["level_cm"] is not None
        and map_est["bound"] is None
        and (lo_range - cfg.lower_margin_cm) <= float(map_est["level_cm"]) <= hi_range
    )
    if in_map_range:
        lvl = float(map_est["level_cm"])
        pred = scene_cal_mod.apply(scene_cal, water_fraction)
        iv = pred["interval_cm"] or [max(0.0, lvl - 1.0), lvl + 1.0]
        half = 0.5 * (float(iv[1]) - float(iv[0]))
        return {
            "estimate_cm": lvl,
            "interval_cm": [max(0.0, lvl - half), lvl + half],
            "method": "threshold_map",
            "abstain": False,
            "abstain_reason": None,
            "side": None,
        }

    wf_range = scene_cal.get("water_fraction_range") or [0.0, 1.0]
    wf_hi = float(wf_range[1])
    pred = scene_cal_mod.apply(scene_cal, water_fraction)
    is_below = (map_est["bound"] == "below") or (
        map_est["level_cm"] is not None and float(map_est["level_cm"]) < lo_range
    )
    if cfg.allow_lower_powerlaw and is_below and water_fraction <= wf_hi and pred["estimate_cm"] is not None:
        est = float(pred["estimate_cm"])
        return {
            "estimate_cm": est,
            "interval_cm": list(pred["interval_cm"]),
            "method": "hybrid_lower_powerlaw",
            "abstain": False,
            "abstain_reason": None,
            "side": "below",
        }

    if cfg.allow_upper_extrapolation and pred["estimate_cm"] is not None:
        est = float(pred["estimate_cm"])
        return {
            "estimate_cm": est,
            "interval_cm": scene_cal_mod.fallback_interval(est),
            "method": "hybrid_upper_extrapolation",
            "abstain": False,
            "abstain_reason": None,
            "side": "above",
        }

    side = "below" if is_below else "above"
    return {
        "estimate_cm": None,
        "interval_cm": None,
        "method": "hybrid_abstain",
        "abstain": True,
        "abstain_reason": "out_of_domain",
        "side": side,
    }


def evaluate_hybrid_splits(
    masks: np.ndarray,
    levels: Sequence[float],
    *,
    cut_ratio: float = 0.6,
    cfg: HybridConfig | None = None,
) -> dict[str, Any]:
    """Compare ``map``, ``law``, and ``hybrid`` on forward & reverse contiguous splits."""
    masks_b = np.asarray(masks).astype(bool)
    y = np.asarray(levels, dtype=np.float64)
    fractions = masks_b.reshape(len(y), -1).mean(1)
    cut = int(round(cut_ratio * len(y)))
    results: dict[str, Any] = {}

    for name, tr, te in (("forward", slice(None, cut), slice(cut, None)), ("reverse", slice(cut, None), slice(None, cut))):
        tmap = static_ref.fit_threshold_map(masks_b[tr], y[tr])
        cal = scene_cal_mod.fit_scene_calibration(fractions[tr], y[tr], n_folds=min(5, max(2, len(y[tr]) // 4)))
        preds_map, preds_law, preds_hyb = [], [], []
        cov_hyb = []
        for idx in range(*te.indices(len(y))):
            m = masks_b[idx]
            wf = float(fractions[idx])
            m_est = static_ref.estimate_level(m, tmap)
            preds_map.append(m_est["level_cm"])
            raw_law = float(cal["a"] * (wf ** cal["b"])) if wf > 0.0 else None
            preds_law.append(raw_law)
            h = predict_hybrid(m, wf, tmap, cal, cfg=cfg)
            preds_hyb.append(h["estimate_cm"])
            if h["estimate_cm"] is not None and h["interval_cm"] is not None:
                cov_hyb.append(float(h["interval_cm"][0]) <= y[idx] <= float(h["interval_cm"][1]))

        def _score(ps: list[float | None], yt: np.ndarray) -> dict[str, Any]:
            valid = [(p, t) for p, t in zip(ps, yt) if p is not None]
            if not valid:
                return {"n": 0, "abstain": int(len(yt)), "mae_cm": None}
            vp = [x[0] for x in valid]
            vt = [x[1] for x in valid]
            return {"n": len(valid), "abstain": int(len(yt) - len(valid)), "mae_cm": round(mae(vp, vt), 3)}

        yt = y[te]
        hyb_summary = _score(preds_hyb, yt)
        hyb_summary["coverage"] = round(float(np.mean(cov_hyb)), 3) if cov_hyb else None
        results[name] = {
            "map": _score(preds_map, yt),
            "law": _score(preds_law, yt),
            "hybrid": hyb_summary,
        }
    return results
