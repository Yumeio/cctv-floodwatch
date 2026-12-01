"""Unit tests for conformal calibration, scene power-law, static_ref, vertical_ref, single_view, and C3 hybrid."""

from __future__ import annotations

import numpy as np

from floodwatch.calibration import conformal, hybrid, scene, single_view, static_ref, vertical_ref


def test_conformal_cqr_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    y = rng.uniform(5.0, 50.0, size=60)
    lo = np.maximum(0.0, y - 4.0)
    hi = y + 4.0
    y[::5] += 8.0
    cal = conformal.fit_conformal(lo, hi, y, alpha=0.2, mode="scaled", source="cm_check")
    p = tmp_path / "cqr.json"
    conformal.save(cal, p)
    loaded = conformal.load(p)
    n_lo, n_hi = conformal.apply_many(loaded, y, lo, hi)
    assert conformal.coverage(n_lo, n_hi, y) >= 0.78


def test_scene_calibration_fit_cv_and_domain_guard():
    rng = np.random.default_rng(7)
    wf = np.linspace(0.02, 0.35, 120)
    depths = np.maximum(2.0, 32.0 * (wf**0.40) + rng.normal(0.0, 1.5, size=len(wf)))
    cal = scene.fit_scene_calibration(wf, depths, n_folds=8)
    assert cal["gate"]["pass"] is True
    assert cal["calibrated"] is True

    in_dom = scene.apply(cal, 0.15)
    assert not in_dom["abstain"]
    assert abs(in_dom["estimate_cm"] - 32.0 * (0.15**0.40)) < 1.0

    below = scene.apply(cal, 0.005)
    assert below["abstain"] and below["side"] == "below"

    above = scene.apply(cal, 0.60)
    assert above["abstain"] and above["side"] == "above"


def test_static_ref_threshold_map_and_3state_road():
    levels = np.linspace(4.0, 24.0, 21)
    masks = np.zeros((21, 20, 20), dtype=bool)
    for t, lv in enumerate(levels):
        if lv >= 8.0:
            masks[t, 15:, :] = True
        if lv >= 14.0:
            masks[t, 5:15, :] = True
        if lv >= 20.0:
            masks[t, :5, :] = True

    tmap = static_ref.fit_threshold_map(masks, levels)
    est = static_ref.estimate_level(masks[12], tmap)
    assert est["bound"] is None and abs(est["level_cm"] - levels[12]) < 1.5

    refs = {
        "datum": "test gauge",
        "points": [
            {"name": "gutter", "xy": [10, 17], "ground_cm": 8.0, "tol_cm": 1.0, "bound": "value", "severity": False},
            {"name": "lane", "xy": [10, 10], "ground_cm": 14.0, "tol_cm": 1.0, "bound": "value", "severity": True},
        ],
        "segments": [],
    }
    dry = static_ref.apply_references(refs, 5.0, (4.0, 6.0))
    assert dry["road_state"] == "dry"
    off_road = static_ref.apply_references(refs, 10.0, (9.0, 11.0))
    assert off_road["road_state"] == "water_not_on_road"
    flooded = static_ref.apply_references(refs, 18.0, (17.0, 19.0))
    assert flooded["road_state"] == "road_flooded"
    assert static_ref.severity_point(flooded["points"])["name"] == "lane"


def test_vertical_ref_single_view_and_hybrid():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[60:, :] = 1
    seg = {"name": "pole", "base_xy": [50, 90], "top_xy": [50, 10], "height_cm": 200.0, "severity": True}
    est = vertical_ref.segment_estimate(seg, None, mask)
    assert est["usable"] is True
    assert 60.0 < est["depth_cm"] < 90.0

    fused = vertical_ref.fuse_estimates([est])
    assert fused is not None and fused["n"] == 1
    assert abs(single_view.infer_height(168.0, 100.0, 50.0) - 336.0) < 1e-6

    # C3 Hybrid evaluation on monotonic synthetic sequence.
    lv = np.concatenate([np.linspace(24.0, 10.0, 24), np.linspace(9.5, 4.0, 16)])
    ms = np.zeros((len(lv), 20, 20), dtype=bool)
    for i, val in enumerate(lv):
        rows = int(round(min(20, max(1, val / 1.3))))
        ms[i, 20 - rows :, :] = True
    hyb = hybrid.evaluate_hybrid_splits(ms, lv)
    assert hyb["forward"]["hybrid"]["n"] > 0
    assert hyb["reverse"]["hybrid"]["abstain"] > 0
