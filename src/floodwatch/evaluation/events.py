"""Evaluate temporal smoothing (C2), level hysteresis (G6), and flood events (P3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from floodwatch.config.gates import GATES
from floodwatch.core.stats import mae


def count_transitions(seq: Sequence[Any]) -> int:
    vals = [v for v in seq if v is not None]
    return sum(1 for a, b in zip(vals, vals[1:]) if a != b)


def evaluate_temporal_smoothing(
    raw_cm: Sequence[float | None],
    smoothed_cm: Sequence[float | None],
    truth_cm: Sequence[float],
    raw_levels: Sequence[Any],
    smoothed_levels: Sequence[Any],
) -> dict[str, Any]:
    """Compare raw vs smoothed sequences on MAE, max error, and level flicker reduction (C2 & G6)."""
    pairs_raw = [(r, y) for r, y in zip(raw_cm, truth_cm) if r is not None]
    pairs_sm = [(s, y) for s, y in zip(smoothed_cm, truth_cm) if s is not None]

    mae_raw = mae([p[0] for p in pairs_raw], [p[1] for p in pairs_raw]) if pairs_raw else float("nan")
    mae_sm = mae([p[0] for p in pairs_sm], [p[1] for p in pairs_sm]) if pairs_sm else float("nan")
    max_raw = float(np.max(np.abs(np.array([p[0] for p in pairs_raw]) - np.array([p[1] for p in pairs_raw])))) if pairs_raw else float("nan")
    max_sm = float(np.max(np.abs(np.array([p[0] for p in pairs_sm]) - np.array([p[1] for p in pairs_sm])))) if pairs_sm else float("nan")

    peak_truth = float(np.max(truth_cm)) if len(truth_cm) else 0.0
    peak_sm = float(np.max([p[0] for p in pairs_sm])) if pairs_sm else 0.0
    peak_err = abs(peak_sm - peak_truth)

    tr_raw = count_transitions(raw_levels)
    tr_sm = count_transitions(smoothed_levels)
    flicker_red = (tr_raw - tr_sm) / tr_raw if tr_raw > 0 else 1.0

    return {
        "mae_raw_cm": round(mae_raw, 3) if np.isfinite(mae_raw) else None,
        "mae_smoothed_cm": round(mae_sm, 3) if np.isfinite(mae_sm) else None,
        "max_err_raw_cm": round(max_raw, 3) if np.isfinite(max_raw) else None,
        "max_err_smoothed_cm": round(max_sm, 3) if np.isfinite(max_sm) else None,
        "peak_error_cm": round(peak_err, 3),
        "transitions_raw": tr_raw,
        "transitions_smoothed": tr_sm,
        "flicker_reduction": round(flicker_red, 3),
        "gates": {
            "flicker_reduction>=0.50": flicker_red >= GATES.temporal_flicker_reduction,
            "peak_error<=10cm": peak_err <= GATES.temporal_peak_error_cm,
        },
    }


def evaluate_events(
    detected_events: Sequence[tuple[float, float]],
    truth_events: Sequence[tuple[float, float]],
    total_dry_hours: float = 0.0,
) -> dict[str, Any]:
    """Evaluate event recall, detection latency, and false events per dry hour (P3)."""
    matched = 0
    latencies: list[float] = []
    for t_start, t_end in truth_events:
        hits = [(s, e) for s, e in detected_events if s <= t_end and e >= t_start]
        if hits:
            matched += 1
            latencies.append(min(max(0.0, s - t_start) for s, _ in hits))
    false_events = [
        (s, e)
        for s, e in detected_events
        if not any(s <= te and e >= ts for ts, te in truth_events)
    ]
    recall = matched / len(truth_events) if truth_events else 1.0
    max_lat = max(latencies) if latencies else None
    fpr_h = (len(false_events) / total_dry_hours) if total_dry_hours > 0.0 else None
    return {
        "truth_events": len(truth_events),
        "detected_events": len(detected_events),
        "matched": matched,
        "event_recall": round(recall, 3),
        "max_latency_s": None if max_lat is None else round(max_lat, 2),
        "false_events": len(false_events),
        "false_events_per_hour": None if fpr_h is None else round(fpr_h, 3),
        "gates": {
            "event_recall==1.0": recall >= 1.0,
            "max_latency<=30s": max_lat is not None and max_lat <= GATES.event_latency_max_s,
            "zero_false_events": len(false_events) == 0,
        },
    }
