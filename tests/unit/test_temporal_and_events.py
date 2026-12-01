"""Unit tests for Phase P5 temporal smoothing, hysteresis, event detection, and Schema 3.0 compliance."""

from __future__ import annotations

import numpy as np
from PIL import Image

from floodwatch.runtime.temporal import (
    FloodEventDetector,
    LevelHysteresis,
    TemporalConfig,
    TemporalDepthFilter,
    TemporalProcessor,
)
from floodwatch.schema.record import empty_record, level_block, validate


def _flood_rec(t_sec: float, cm: float | None, flooded: bool) -> dict:
    rec = empty_record("video", "clip.mp4", frame=int(t_sec), t_sec=t_sec)
    rec["flood"].update(is_flooded=flooded, score=0.9 if flooded else 0.05, presence_score=0.9 if flooded else 0.05, water_fraction=0.3 if flooded else 0.0, rule="presence")
    if not flooded:
        rec["level"] = level_block(0.0)
    elif cm is None:
        rec["abstain"] = {"reason": "no_reference_object"}
    else:
        rec["depth"] = {
            "estimate_cm": cm,
            "interval_cm": [max(0.0, cm - 5.0), cm + 5.0],
            "interval_nominal_coverage": 0.8,
            "kind": "estimate",
            "method": "object_fusion",
            "n_evidence": 1,
            "calibrated": False,
            "calibration": None,
        }
        rec["level"] = level_block(cm)
    validate(rec)
    return rec


def test_temporal_filter_rate_clamp_and_scene_cut_reset():
    flt = TemporalDepthFilter(TemporalConfig(window_size=3, max_rate_cm_per_s=2.0, scene_cut_threshold=0.30))
    dark = Image.fromarray(np.full((32, 32, 3), 20, dtype=np.uint8))
    bright = Image.fromarray(np.full((32, 32, 3), 230, dtype=np.uint8))

    s1, r1 = flt.step(10.0, 0.0, image=dark)
    assert s1 == 10.0 and not r1
    # Spike to 80 cm in 1 second gets rate-clamped to 12.0 cm!
    s2, r2 = flt.step(80.0, 1.0, image=dark)
    assert not r2 and s2 <= 12.0

    # Scene cut resets filter history immediately.
    s3, r3 = flt.step(50.0, 2.0, image=bright)
    assert r3 is True and s3 == 50.0


def test_level_hysteresis_stops_flicker():
    hyst = LevelHysteresis(margin_cm=1.5)
    # 12 cm -> b2 (threshold b1/b2 is 10.0 cm)
    assert hyst.update(12.0, True) == 2
    # Slight dip to 9.5 cm stays b2 (must drop <= 8.5 cm to step down!)
    assert hyst.update(9.5, True) == 2
    assert hyst.update(8.0, True) == 1


def test_temporal_processor_events_and_summary():
    proc = TemporalProcessor(TemporalConfig(window_size=3, onset_persistence=3, end_persistence=3))
    # 2 dry -> 1 isolated false spike (ignored!) -> 5 rising flood frames -> 3 dry frames
    seq = [
        (0.0, None, False),
        (1.0, None, False),
        (2.0, 15.0, True),  # isolated spike -> must NOT create event
        (3.0, None, False),
        (4.0, 12.0, True),
        (5.0, 14.0, True),
        (6.0, 16.0, True),
        (7.0, 18.0, True),
        (8.0, 20.0, True),
        (9.0, 22.0, True),
        (10.0, 24.0, True),
        (11.0, None, False),
        (12.0, None, False),
        (13.0, None, False),
    ]
    for t, cm, fl in seq:
        rec = _flood_rec(t, cm, fl)
        proc.process(rec)
        validate(rec)

    summary = proc.summary()
    assert summary.total_frames == len(seq)
    assert len(summary.events) == 1
    ev = summary.events[0]
    assert ev["start_t"] == 4.0
    assert ev["trend"] == "rising"
    assert summary.max_depth_cm is not None and summary.max_depth_cm >= 16.0
    assert FloodEventDetector.classify_trend([(0.0, 30.0), (1.0, 20.0)]) == "receding"
