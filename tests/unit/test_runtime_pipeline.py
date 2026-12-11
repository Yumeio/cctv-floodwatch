"""Unit & regression tests for runtime pipeline and all diagnosed report_examples fixes."""

from __future__ import annotations

import numpy as np
from PIL import Image

from floodwatch.runtime import flood_rule, quality
from floodwatch.runtime.analyzer import FloodAnalyzer, merge_detections
from floodwatch.runtime.evidence import filter_evidence, interval_80
from floodwatch.runtime.fusion import fuse, load_config
from floodwatch.schema.record import validate


def _q_vec(p10: float, p50: float, p90: float, p05: float | None = None, p95: float | None = None) -> list[float]:
    levels = [round(0.05 * i, 2) for i in range(1, 20)]
    p05 = max(0.0, p10 - 0.15 * (p90 - p10)) if p05 is None else p05
    p95 = p90 + 0.15 * (p90 - p10) if p95 is None else p95
    xp = [0.05, 0.10, 0.50, 0.90, 0.95]
    fp = [p05, p10, p50, p90, p95]
    return [float(np.interp(lv, xp, fp)) for lv in levels]


def _make_head(map_fn):
    def head(crops, groups, **_kw):
        out = []
        edges = np.linspace(0.0, 1.0, 20)
        for i, grp in enumerate(groups):
            target_f = map_fn(i, grp)
            mids = 0.5 * (edges[:-1] + edges[1:])
            logits = -((mids - target_f) ** 2) / 0.008
            probs = np.exp(logits - logits.max())
            out.append(probs / probs.sum())
        return np.asarray(out)
    return head


def test_quality_gate_and_two_signal_flood_rule():
    dark = Image.fromarray(np.full((64, 64, 3), 10, dtype=np.uint8))
    q_dark = quality.assess(dark)
    assert not q_dark["hard_reject"] and "dark" in q_dark["flags"]

    occ = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    assert quality.assess(occ)["hard_reject"] is True

    rule = {"kind": "presence", "threshold": 0.254, "min_water_confirm": 0.005}
    # Fix vd22 / vd23: high presence on bone-dry road (water_fraction == 0.0) -> conflict + not flooded.
    v_dry = flood_rule.decide(rule, 0.99, 0.0)
    assert v_dry["is_flooded"] is False and v_dry["conflict"] is True
    v_wet = flood_rule.decide(rule, 0.99, 0.25)
    assert v_wet["is_flooded"] is True and v_wet["conflict"] is False


def test_regression_vd20_deep_person_not_dropped():
    # vd20 had p10=38.7, p50=80.0, p90=107.3 (w80=68.6, rel=0.41) and p05-p95=94.4 -> legacy dropped it!
    q = _q_vec(38.7, 80.0, 107.3, p05=17.8, p95=112.1)
    p10, p50, p90 = interval_80(q)
    assert abs(p50 - 80.0) < 0.1
    assert abs((p90 - p10) - 68.6) < 0.2

    kept, dropped = filter_evidence(
        [{"group": "person", "cls": "person", "box": [217, 110, 462, 281], "conf": 0.77, "q_cm": q}],
        620,
        387,
    )
    assert len(kept) == 1 and len(dropped) == 0


def test_regression_vd06_rider_downweight_and_bike_kept():
    q_bike = _q_vec(1.7, 24.1, 65.4, p05=1.0, p95=84.3)
    q_person = _q_vec(1.0, 17.8, 88.8, p05=0.5, p95=111.7)
    kept, dropped = filter_evidence(
        [
            {"group": "twowheel", "cls": "bicycle", "box": [131, 202, 306, 294], "conf": 0.77, "q_cm": q_bike},
            {"group": "person", "cls": "person", "box": [163, 119, 275, 269], "conf": 0.72, "q_cm": q_person},
        ],
        512,
        384,
    )
    assert len(kept) == 2 and len(dropped) == 0
    rider = [e for e in kept if e["cls"] == "person"][0]
    assert rider.get("is_rider") is True
    fused = fuse(kept, (384, 512), load_config())
    assert fused is not None
    # Bike (sharper & non-rider) dominates over downweighted seated rider.
    assert fused["weights"][0] > fused["weights"][1] * 3.0


def test_regression_vd19_and_vd04_containment_and_dedupe():
    # vd19: car cab box (conf=0.59) trapped inside truck box (conf=0.87) -> cab dropped!
    primary = [
        {"cls": "car", "conf": 0.59, "box": [230, 222, 741, 481], "source": "detector"},
        {"cls": "person", "conf": 0.72, "box": [537, 506, 721, 810], "source": "detector"},
        {"cls": "person", "conf": 0.55, "box": [540, 508, 718, 808], "source": "detector"},  # vd04 duplicate
    ]
    secondary = [{"cls": "truck", "conf": 0.87, "box": [233, 139, 1004, 595], "source": "aux_detector"}]
    merged = merge_detections(primary, secondary, iou=0.5)
    classes = [d["cls"] for d in merged]
    assert "truck" in classes
    assert "car" not in classes
    assert classes.count("person") == 1

    # Cross-class nearly-equal duplicate (car & truck overlapping heavily) keeps truck cleanly.
    dup_mixed = [
        {"cls": "car", "conf": 0.86, "box": [100, 100, 420, 340], "source": "detector"},
        {"cls": "truck", "conf": 0.78, "box": [95, 95, 430, 345], "source": "aux_detector"},
    ]
    cleaned = merge_detections(dup_mixed, [], iou=0.5)
    assert [d["cls"] for d in cleaned] == ["truck"]


def test_overlay_avoids_banner_and_pill_overlap():
    from floodwatch.runtime.overlay import _banner_layout, _place_label_rect, annotate, banner_lines

    img = _textured_image(300, 220)
    rec = {
        "schema": "1.0",
        "source": {"type": "image", "name": "tiny.jpg", "frame": None, "t_sec": None},
        "quality": {"flags": ["evidence_dropped:1"], "hard_reject": False, "null_reason": None},
        "flood": {"is_flooded": True, "score": 0.99, "presence_score": 0.99, "water_fraction": 0.4, "rule": "presence"},
        "level": {"id": 2, "name": "b2", "label_vi": "Vừa", "range_cm": [10.0, 42.5], "p": None},
        "depth": {
            "estimate_cm": 20.0,
            "interval_cm": [10.0, 30.0],
            "interval_nominal_coverage": 0.8,
            "kind": "estimate",
            "method": "object_fusion",
            "n_evidence": 2,
            "calibrated": False,
            "calibration": None,
        },
        "evidence": [
            {"group": "person", "cls": "person", "box": [15, 25, 95, 195], "conf": 0.9, "interval_cm": [10.0, 20.0, 30.0], "weight": 0.5, "table_provenance": "hypothesis", "source": "detector"},
            {"group": "twowheel", "cls": "bicycle", "box": [20, 75, 110, 195], "conf": 0.88, "interval_cm": [12.0, 21.0, 29.0], "weight": 0.5, "table_provenance": "hypothesis", "source": "detector"},
        ],
        "abstain": None,
    }
    vis = annotate(img, rec)
    assert vis.shape == (220, 300, 3)

    # Verify placed pills do not overlap the banner rectangle or each other when free slots exist.
    banner_rect, _, _ = _banner_layout(300, banner_lines(rec), 0.3125)
    occ = [banner_rect]
    r1 = _place_label_rect((15, 25, 95, 195), 70, 12, 4, 300, 220, occ, banner_rect=banner_rect)
    r2 = _place_label_rect((20, 75, 110, 195), 70, 12, 4, 300, 220, occ, banner_rect=banner_rect)
    ix_b1 = max(0, min(r1[2], banner_rect[2]) - max(r1[0], banner_rect[0])) * max(0, min(r1[3], banner_rect[3]) - max(r1[1], banner_rect[1]))
    ix_12 = max(0, min(r1[2], r2[2]) - max(r1[0], r2[0])) * max(0, min(r1[3], r2[3]) - max(r1[1], r2[1]))
    assert ix_b1 == 0 and ix_12 == 0


def _textured_image(w: int, h: int) -> Image.Image:
    rng = np.random.default_rng(123)
    arr = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_regression_vd08_vd18_dry_base_and_vd21_night_override():
    # Mask has water ONLY on the bottom half (y >= 160).
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[160:, :] = 1
    img = _textured_image(400, 300)

    # Person on dry porch (y2=110, no water near feet) + person wading in water (y2=260).
    dets = [
        {"cls": "person", "conf": 0.90, "box": [180, 30, 220, 110], "source": "detector"},
        {"cls": "person", "conf": 0.88, "box": [100, 120, 160, 260], "source": "detector"},
    ]
    # Presence fails completely (0.01, like night alley vd21), but water=0.47 and wet object exists!
    analyzer = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.01, "water_fraction": float(mask.mean()), "water_mask": mask},
        detector=lambda _im: dets,
        head=_make_head(lambda _i, _g: 0.25),
        rule={"kind": "presence", "threshold": 0.254, "min_water_confirm": 0.005, "water_override_threshold": 0.12, "water_override_contact_min": 0.15},
    )
    res = analyzer.analyze(img, name="vd21_night.jpg")
    validate(res.record)
    assert res.record["flood"]["is_flooded"] is True
    assert res.record["flood"]["rule"] == "water_object_override"
    assert len(res.record["evidence"]) == 1
    assert res.record["evidence"][0]["box"][3] == 260.0
    assert any(d["drop_reason"] == "dry_base" for d in res.evidence_dropped)


def test_analyzer_branches_scene_vertical_and_abstain():
    img = _textured_image(320, 240)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[160:, :] = 1

    # Flooded without objects -> abstain: no_reference_object
    ab_analyzer = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.95, "water_fraction": 0.33, "water_mask": mask},
        detector=lambda _im: [],
        head=_make_head(lambda _i, _g: 0.2),
    )
    res_ab = ab_analyzer.analyze(img, name="empty.jpg")
    validate(res_ab.record)
    assert res_ab.record["abstain"]["reason"] == "no_reference_object"

    # Flooded without objects, WITH vertical segment -> static_segment depth
    refs = {
        "datum": "post foot",
        "points": [],
        "segments": [{"name": "post", "base_xy": [100, 220], "top_xy": [100, 40], "height_cm": 180.0, "severity": True}],
    }
    seg_analyzer = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.95, "water_fraction": 0.33, "water_mask": mask},
        detector=lambda _im: [],
        head=_make_head(lambda _i, _g: 0.2),
        references=refs,
    )
    res_seg = seg_analyzer.analyze(img, name="post.jpg")
    validate(res_seg.record)
    assert res_seg.record["depth"]["method"] == "static_segment"
    assert res_seg.record["depth"]["estimate_cm"] > 40.0

    # Detected static roadside object (e.g. bollard) yields depth from water_mask without SubmergenceNet
    from floodwatch.domain.tables import ObjectTables

    base_tbl = ObjectTables.from_json()
    ext_raw = dict(base_tbl.raw)
    ext_raw["static_classes"] = {"bollard": {"mean": 80.0, "sd": 8.0}}
    ext_tbl = ObjectTables(raw=ext_raw, edges=base_tbl.edges)
    det_static = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.95, "water_fraction": float(mask.mean()), "water_mask": mask},
        detector=lambda _im: [{"cls": "bollard", "conf": 0.9, "box": [120, 100, 150, 220], "source": "detector"}],
        head=_make_head(lambda _i, _g: 0.2),
        tables=ext_tbl,
    )
    res_bol = det_static.analyze(img, name="bollard.jpg")
    validate(res_bol.record)
    assert res_bol.record["abstain"] is None and res_bol.record["depth"] is not None
    assert res_bol.record["depth"]["method"] == "static_segment"
    assert 30.0 <= res_bol.record["depth"]["estimate_cm"] <= 55.0


def test_early_exit_gating_skips_detector_and_head_on_dry_frames():
    img = _textured_image(320, 240)
    dry_mask = np.zeros((240, 320), dtype=np.uint8)
    calls = {"det": 0, "head": 0}

    def counting_det(_im):
        calls["det"] += 1
        return [{"cls": "person", "conf": 0.9, "box": [100, 80, 160, 220], "source": "detector"}]

    def counting_head(crops, groups, **_kw):
        calls["head"] += 1
        return _make_head(lambda _i, _g: 0.2)(crops, groups)

    # 1. Bone-dry frame (water_fraction < 0.001 AND presence < 0.05) -> skips detector & head!
    an = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.01, "water_fraction": 0.0, "water_mask": dry_mask},
        detector=counting_det,
        head=counting_head,
    )
    res_dry = an.analyze(img, name="dry.jpg")
    validate(res_dry.record)
    assert res_dry.early_exit is True
    assert calls["det"] == 0 and calls["head"] == 0
    assert res_dry.timings["detector_ms"] == 0.0 and res_dry.timings["head_ms"] == 0.0
    assert res_dry.record["flood"]["is_flooded"] is False
    assert res_dry.record["level"]["name"] == "b0"

    # 2. Borderline frame (presence >= 0.05) -> does NOT early exit.
    an_border = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.08, "water_fraction": 0.0, "water_mask": dry_mask},
        detector=counting_det,
        head=counting_head,
    )
    res_border = an_border.analyze(img, name="borderline.jpg")
    validate(res_border.record)
    assert res_border.early_exit is False
    assert calls["det"] == 1

    # 3. Explicitly disabling early_exit runs detector even on bone-dry frame.
    an_off = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.001, "water_fraction": 0.0, "water_mask": dry_mask},
        detector=counting_det,
        head=counting_head,
        early_exit=False,
    )
    res_off = an_off.analyze(img, name="dry_no_ee.jpg")
    validate(res_off.record)
    assert res_off.early_exit is False
    assert calls["det"] == 2
