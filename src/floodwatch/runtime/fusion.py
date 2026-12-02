"""Weighted-mixture fusion of per-object depth distributions in centimetres.

Uses a deterministic 256-point cm grid matching Phase 4's C++ SIMD / CUDA
kernel ``analytical_depth_fusion``. When evidence items carry exact bin
probabilities (``probs`` + ``h_prior``), mixture quantiles are computed
directly from the exact analytical CDF basis without intermediate quantile
interpolation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.config.paths import get_paths
from floodwatch.domain.tables import ObjectTables
from floodwatch.models.depth_cdf import DEFAULT_GRID_SIZE, analytical_mixture_quantiles
from floodwatch.runtime.evidence import interval_80

GRID = DEFAULT_GRID_SIZE


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else (get_paths().configs / "fusion.json")
    return json.loads(target.read_text(encoding="utf-8"))


def evidence_weights(
    evidence: Sequence[dict[str, Any]],
    image_hw: tuple[int, int],
    cfg: dict[str, Any] | None = None,
    tables: ObjectTables | None = None,
) -> np.ndarray:
    """Compute positive object weights (confidence, box size, sharpness, rider penalty)."""
    cfg = cfg or load_config()
    wc = cfg["weights"]
    levels = cfg.get("quantile_levels")
    use_sharpness = bool(wc.get("sharpness_weight", False))
    ref_cm = wc.get("sharpness_ref_cm")
    ref_rel = float(wc.get("sharpness_ref_rel", 0.35))
    rider_mult = float(wc.get("rider_downweight", 0.15))
    tbl = tables or ObjectTables.from_json()

    out = np.empty(len(evidence), dtype=np.float64)
    H = max(float(image_hw[0]), 1.0)
    for i, ev in enumerate(evidence):
        box_h = max(float(ev["box"][3]) - float(ev["box"][1]), 1.0)
        conf = min(max(float(ev.get("conf", 1.0)), 1e-3), 1.0)
        trust = float(wc["group_trust"].get(ev["group"], 1.0))
        w = (conf ** float(wc["conf_power"])) * (min(box_h / H, 1.0) ** float(wc["size_power"])) * trust
        if use_sharpness and "q_cm" in ev:
            iv = interval_80(ev["q_cm"], levels)
            if iv is not None:
                w80 = max(0.0, iv[2] - iv[0])
                if ref_cm is not None:
                    w *= 1.0 / (1.0 + (w80 / max(float(ref_cm), 1e-3)) ** 2)
                else:
                    h_mean = tbl.height_prior(ev["group"])[0]
                    rel_w = w80 / max(h_mean, 1.0)
                    w *= 1.0 / (1.0 + (rel_w / max(ref_rel, 1e-3)) ** 2)
        if ev.get("is_rider"):
            w *= rider_mult
        out[i] = w
    return np.maximum(out, 1e-9)


def _cdf_on_grid(q: np.ndarray, levels: np.ndarray, x: np.ndarray) -> np.ndarray:
    q = np.maximum.accumulate(np.asarray(q, dtype=np.float64)) + np.arange(len(q)) * 1e-9
    span = max(float(q[-1] - q[0]), 1e-6)
    lo = max(0.0, float(q[0]) - span / max(len(q) - 1, 1))
    hi = float(q[-1]) + span / max(len(q) - 1, 1)
    xp = np.concatenate([[lo - 1e-9], q, [hi + 1e-9]])
    fp = np.concatenate([[0.0], levels, [1.0]])
    return np.interp(x, xp, fp)


def mixture_quantiles(
    q_cm: np.ndarray,
    weights: np.ndarray,
    levels: Sequence[float],
    at: Sequence[float],
    *,
    grid_size: int = GRID,
) -> np.ndarray:
    q_arr = np.atleast_2d(np.asarray(q_cm, dtype=np.float64))
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    lv = np.asarray(levels, dtype=np.float64)
    x_hi = float(q_arr.max() + (q_arr.max() - q_arr.min()) / max(len(lv) - 1, 1) + 1.0)
    x = np.linspace(0.0, max(x_hi, 1.0), int(grid_size))
    cdf = np.zeros_like(x)
    for wi, qi in zip(w, q_arr):
        cdf += wi * _cdf_on_grid(qi, lv, x)
    cdf = np.maximum.accumulate(cdf)
    q_at = np.asarray(at, dtype=np.float64)
    q_lo = np.maximum(q_at - 1e-9, 0.0)
    q_hi = np.minimum(q_at + 1e-9, 1.0)
    return 0.5 * (np.interp(q_lo, cdf, x) + np.interp(q_hi, cdf, x))


def fuse(
    evidence: Sequence[dict[str, Any]],
    image_hw: tuple[int, int],
    cfg: dict[str, Any] | None = None,
    image_level: str | None = None,
    tables: ObjectTables | None = None,
) -> dict[str, Any] | None:
    if not evidence:
        return None
    cfg = cfg or load_config()
    tbl = tables or ObjectTables.from_json()
    levels = np.asarray(cfg["quantile_levels"], dtype=np.float64)
    cov = float(cfg["nominal_coverage"])
    mode = image_level or cfg["image_level"]
    q = np.asarray([e["q_cm"] for e in evidence], dtype=np.float64)
    if q.shape[1] != len(levels):
        raise ValueError(f"evidence has {q.shape[1]} quantiles, config expects {len(levels)}")
    w = evidence_weights(evidence, image_hw, cfg, tables=tbl)
    wn = w / w.sum()
    used = np.ones(len(evidence), dtype=bool)
    if mode == "deepest":
        keep = w >= float(cfg["deepest_weight_floor"]) * w.max()
        med = q[:, len(levels) // 2]
        pick = int(np.argmax(np.where(keep, med, -np.inf)))
        used = np.zeros(len(evidence), dtype=bool)
        used[pick] = True
    elif mode != "weighted":
        raise ValueError(f"image_level must be weighted|deepest, got {mode!r}")

    lo_p, hi_p = (1.0 - cov) / 2.0, (1.0 + cov) / 2.0
    used_items = [e for e, keep_i in zip(evidence, used) if keep_i]
    if all("probs" in e and "h_prior" in e for e in used_items):
        lo, mid, hi = analytical_mixture_quantiles(
            [e["probs"] for e in used_items],
            [e["h_prior"] for e in used_items],
            w[used],
            (lo_p, 0.5, hi_p),
            edges=tbl.edges,
            grid_size=GRID,
        )
    else:
        lo, mid, hi = mixture_quantiles(q[used], w[used], levels, (lo_p, 0.5, hi_p))

    medians = q[:, int(np.argmin(np.abs(levels - 0.5)))]
    spread = float(np.sqrt(np.sum(wn * (medians - np.sum(wn * medians)) ** 2)))
    return {
        "estimate_cm": float(mid),
        "interval_cm": [float(min(lo, mid)), float(max(hi, mid))],
        "nominal_coverage": cov,
        "weights": [float(v) for v in wn],
        "n_evidence": len(evidence),
        "n_used": int(used.sum()),
        "mode": mode,
        "spread_cm": spread,
    }
