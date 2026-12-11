"""Unit tests for the 4 ODU-decoupling patches and the automated camera audit/config advisor."""

from __future__ import annotations

import csv
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from floodwatch.audit.camera import audit_camera_frames, format_report_markdown
from floodwatch.calibration import drift, scene, static_ref, vertical_ref
from floodwatch.cli.main import main as cli_main
from floodwatch.evaluation import cctv_calibration, suite
from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.overlay import annotate
from floodwatch.runtime.sources import Frame
from floodwatch.schema.record import validate


def _make_street_scene(w: int = 320, h: int = 240, *, seed: int = 42, flood_bottom: bool = False) -> Image.Image:
    """Synthetic rich-texture urban street scene with rigid upper structures + lower road."""
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), 130, dtype=np.uint8)
    # Upper static background: buildings, windows, poles, signs (high ORB corner density)
    for bx in range(10, w - 30, 44):
        bh = int(rng.integers(55, 115))
        bw = int(rng.integers(28, 40))
        color = tuple(int(c) for c in rng.integers(60, 210, size=3))
        cv2.rectangle(canvas, (bx, h // 2 - bh), (bx + bw, h // 2 + 12), color, -1)
        cv2.rectangle(canvas, (bx, h // 2 - bh), (bx + bw, h // 2 + 12), (30, 30, 30), 1)
        for wy in range(h // 2 - bh + 8, h // 2, 16):
            for wx in range(bx + 5, bx + bw - 8, 12):
                cv2.rectangle(canvas, (wx, wy), (wx + 6, wy + 8), (240, 240, 220), -1)
    # Streetlight pole + sign on upper left
    cv2.line(canvas, (52, 18), (52, h // 2 + 20), (40, 40, 40), 3)
    cv2.rectangle(canvas, (38, 28), (68, 52), (220, 60, 40), -1)
    cv2.putText(canvas, "STOP", (41, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    # Fine texture noise
    noise = rng.integers(-12, 13, size=canvas.shape, dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Lower road (bottom 35%)
    road_y = int(round(h * 0.65))
    if flood_bottom:
        canvas[road_y:, :] = np.array([115, 135, 145], dtype=np.uint8)
        for ry in range(road_y + 8, h, 14):
            cv2.line(canvas, (0, ry), (w, ry), (160, 185, 195), 1)
    else:
        canvas[road_y:, :] = np.array([75, 78, 82], dtype=np.uint8)
        cv2.line(canvas, (0, road_y + 20), (w, road_y + 20), (210, 210, 200), 2)
    return Image.fromarray(canvas, mode="RGB")


def _make_head(target_f: float = 0.25):
    def head(crops, groups, **_kw):
        edges = np.linspace(0.0, 1.0, 20)
        mids = 0.5 * (edges[:-1] + edges[1:])
        logits = -((mids - target_f) ** 2) / 0.008
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        return np.tile(probs, (len(groups), 1))

    return head


def test_patch1_odu_decoupled_scene_calibration_and_cli(tmp_path):
    # Non-ODU wide depth range (25..95 cm) must get dynamic bands & auto median threshold_cm.
    rng = np.random.default_rng(11)
    wf = np.linspace(0.04, 0.60, 120)
    depths = np.maximum(10.0, 115.0 * (wf**0.52) + rng.normal(0.0, 1.2, size=len(wf)))
    cal = scene.fit_scene_calibration(wf, depths, camera="CAM-HCM-01", water_model="water_presence_v21_trt_fp16")
    assert cal["camera"] == "CAM-HCM-01"
    assert cal["water_model"] == "water_presence_v21_trt_fp16"
    assert cal["threshold_cm"] > 35.0  # auto median, not hardcoded 10.0 cm
    bands = cal["metrics"]["oof"]["bands"]
    assert len(bands) >= 3
    assert sum(b["n"] for b in bands) == len(depths)

    # CLI works with generic depth_cm column and custom --threshold-cm
    csv_path = tmp_path / "cam_hcm.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["water_fraction", "depth_cm"])
        w.writeheader()
        for f_i, d_i in zip(wf, depths):
            w.writerow({"water_fraction": f"{f_i:.6f}", "depth_cm": f"{d_i:.3f}"})
    out_json = tmp_path / "cam_hcm_cal.json"
    rc = cctv_calibration.main(
        [
            "--frames",
            str(csv_path),
            "--out",
            str(out_json),
            "--camera",
            "CAM-HCM-01",
            "--water-model",
            "water_presence_v21_trt_fp16",
            "--threshold-cm",
            "55.0",
        ]
    )
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["camera"] == "CAM-HCM-01"
    assert saved["threshold_cm"] == 55.0

    # Suite scorecard uses dynamic camera name instead of hardcoded ODU-1
    card = suite.build_suite_scorecard(scene_calibration_path=out_json, runs_dir=tmp_path)
    assert card["gates"][0]["gate"] == "CAM-HCM-01 Scene Calibration (3A)"
    assert card["gates"][0]["pass"] is True


def test_patch2_scene_ood_fallback_and_hybrid_runtime():
    img = _make_street_scene(320, 240, flood_bottom=True)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[120:, :] = 1  # water_fraction = 0.50 (above fitted range [0.02, 0.30])
    cal = {
        "a": 32.0,
        "b": 0.40,
        "interval_rule": "two_regime",
        "threshold_cm": 10.0,
        "half_width_below_cm": 1.5,
        "half_width_above_cm": 1.0,
        "water_fraction_range": [0.02, 0.30],
        "depth_range_cm": [6.0, 20.0],
        "source": "cm_check",
    }
    dets = [{"cls": "person", "conf": 0.92, "box": [110, 70, 175, 220], "source": "detector"}]

    # 1. With fallback_on_scene_ood=True (default) + usable object -> falls back to object_fusion!
    an_fb = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.96, "water_fraction": 0.50, "water_mask": mask},
        detector=lambda _im: dets,
        head=_make_head(0.25),
        scene_calibration=cal,
        prefer_scene=True,
        fallback_on_scene_ood=True,
    )
    res_fb = an_fb.analyze(img, name="ood_fb.jpg")
    validate(res_fb.record)
    assert res_fb.record["abstain"] is None
    assert res_fb.record["depth"]["method"] == "object_fusion"
    assert "scene_out_of_domain_fallback" in res_fb.record["quality"]["flags"]
    assert "scene_ood:above" in res_fb.record["quality"]["flags"]

    # 2. With fallback_on_scene_ood=False -> strict ABSTAIN(out_of_domain) preserved.
    an_strict = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.96, "water_fraction": 0.50, "water_mask": mask},
        detector=lambda _im: dets,
        head=_make_head(0.25),
        scene_calibration=cal,
        prefer_scene=True,
        fallback_on_scene_ood=False,
    )
    res_strict = an_strict.analyze(img, name="ood_strict.jpg")
    validate(res_strict.record)
    assert res_strict.record["abstain"]["reason"] == "out_of_domain"

    # 3. With use_hybrid=True and threshold_map -> receding shallow frame uses hybrid_lower_powerlaw!
    levels = np.linspace(10.0, 22.0, 13)
    masks_seq = np.zeros((13, 24, 32), dtype=bool)
    for i, lv in enumerate(levels):
        rows = int(round(lv - 8.0))
        masks_seq[i, max(0, 24 - rows) :, :] = True
    tmap = static_ref.fit_threshold_map(masks_seq, levels)
    shallow_mask = np.zeros((240, 320), dtype=np.uint8)
    shallow_mask[235:, :] = 1  # below tmap lower bound -> triggers hybrid_lower_powerlaw
    an_hyb = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.90, "water_fraction": float(shallow_mask.mean()), "water_mask": shallow_mask},
        detector=lambda _im: [],
        head=_make_head(0.2),
        scene_calibration=cal,
        threshold_map=tmap,
        prefer_scene=True,
        use_hybrid=True,
    )
    res_hyb = an_hyb.analyze(img, name="hyb_shallow.jpg")
    validate(res_hyb.record)
    assert res_hyb.record["abstain"] is None
    assert res_hyb.record["depth"]["method"] == "scene_distilled"
    assert res_hyb.record["depth"]["calibration"]["interval_rule"] == "hybrid_lower_powerlaw"


def test_patch3_resolution_independent_references_and_overlay(tmp_path):
    # Normalized references JSON validates cleanly and rejects >1.0 coords.
    ref_ok = {
        "datum": "pole foot",
        "coord_space": "normalized",
        "frame_size": [640, 480],
        "points": [{"name": "foot", "xy": [0.5, 0.9], "ground_cm": 0.0, "tol_cm": 0.0, "bound": "value", "severity": True}],
        "segments": [{"name": "pole", "point": "foot", "top_xy": [0.5, 0.1], "height_cm": 200.0, "severity": True}],
    }
    p_ok = tmp_path / "refs_norm.json"
    p_ok.write_text(json.dumps(ref_ok), encoding="utf-8")
    loaded = static_ref.load_references(p_ok)
    assert loaded["coord_space"] == "normalized"

    ref_bad = dict(ref_ok, points=[{"name": "foot", "xy": [1.5, 0.5], "ground_cm": 0.0, "tol_cm": 0.0, "bound": "value"}])
    p_bad = tmp_path / "refs_bad.json"
    p_bad.write_text(json.dumps(ref_bad), encoding="utf-8")
    with pytest.raises(static_ref.StaticRefError):
        static_ref.load_references(p_bad)

    # Identical depth estimate across 320x240, 640x480, 1280x960 for both normalized & pixel+frame_size!
    seg_norm = {"name": "pole", "base_xy": [0.5, 0.9], "top_xy": [0.5, 0.1], "height_cm": 200.0, "severity": True}
    seg_pix = {"name": "pole", "base_xy": [320, 432], "top_xy": [320, 48], "height_cm": 200.0, "severity": True}
    depths_norm, depths_pix = [], []
    for w, h in ((320, 240), (640, 480), (1280, 960)):
        m = np.zeros((h, w), dtype=np.uint8)
        m[int(round(h * 0.6)) :, :] = 1  # waterline at 0.6 -> submerged fraction = (0.9 - 0.6)/(0.9 - 0.1) = 0.375 -> 75 cm
        e_n = vertical_ref.segment_estimate(seg_norm, None, m, coord_space="normalized")
        e_p = vertical_ref.segment_estimate(seg_pix, None, m, frame_size=[640, 480], coord_space="pixel")
        depths_norm.append(e_n["depth_cm"])
        depths_pix.append(e_p["depth_cm"])
        assert abs(e_n["depth_cm"] - 75.0) < 4.0
        assert abs(e_p["depth_cm"] - 75.0) < 4.0
    assert max(depths_norm) - min(depths_norm) < 2.0
    assert max(depths_pix) - min(depths_pix) < 2.0

    # End-to-end FloodAnalyzer + overlay annotate with normalized references on different frame resolution
    img = _make_street_scene(480, 360, flood_bottom=True)
    m480 = np.zeros((360, 480), dtype=np.uint8)
    m480[int(360 * 0.6) :, :] = 1
    an = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.95, "water_fraction": 0.40, "water_mask": m480},
        detector=lambda _im: [],
        head=_make_head(0.2),
        references=loaded,
    )
    res = an.analyze(img, name="norm_ref.jpg")
    validate(res.record)
    assert res.record["depth"]["method"] == "static_segment"
    assert abs(res.record["depth"]["estimate_cm"] - 75.0) < 5.0
    vis = annotate(img, res.record, m480)
    assert vis.shape == (360, 480, 3)


def test_patch4_camera_drift_guard_and_analyzer_auto_fallback():
    ref_dry = _make_street_scene(320, 240, seed=7, flood_bottom=False)
    same_flooded = _make_street_scene(320, 240, seed=7, flood_bottom=True)
    guard = drift.CameraDriftGuard(ref_dry, drift.DriftConfig(top_fraction=0.65))

    # 1. Fixed camera with road flooded -> stays aligned (no false drift alarm!)
    aligned = guard.assess(same_flooded, force=True)
    assert aligned["drifted"] is False
    assert aligned["status"] == "aligned"

    # 2. Rotated 12 degrees -> detected as drifted!
    arr = np.asarray(same_flooded)
    rot_m = cv2.getRotationMatrix2D((160.0, 120.0), 12.0, 1.0)
    rotated = Image.fromarray(cv2.warpAffine(arr, rot_m, (320, 240), borderMode=cv2.BORDER_REFLECT))
    d_rot = guard.assess(rotated, force=True)
    assert d_rot["drifted"] is True
    assert d_rot["reason"] in ("camera_rotated", "scene_mismatch", "camera_shifted")

    # 3. Completely different street scene -> scene_mismatch!
    other_scene = _make_street_scene(320, 240, seed=999, flood_bottom=True)
    d_other = guard.assess(other_scene, force=True)
    assert d_other["drifted"] is True

    # 4. Inside FloodAnalyzer: drifted camera disables prefer_scene & falls back to object_fusion!
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[150:, :] = 1
    cal = {
        "a": 32.0,
        "b": 0.40,
        "interval_rule": "two_regime",
        "threshold_cm": 10.0,
        "half_width_below_cm": 1.5,
        "half_width_above_cm": 1.0,
        "water_fraction_range": [0.02, 0.60],
        "depth_range_cm": [5.0, 30.0],
        "source": "cm_check",
    }
    dets = [{"cls": "person", "conf": 0.91, "box": [110, 75, 175, 220], "source": "detector"}]
    an = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.95, "water_fraction": 0.35, "water_mask": mask},
        detector=lambda _im: dets,
        head=_make_head(0.25),
        scene_calibration=cal,
        prefer_scene=True,
        drift_guard=drift.CameraDriftGuard(ref_dry, drift.DriftConfig(top_fraction=0.65)),
    )
    # Aligned frame uses scene_distilled
    res_ok = an.analyze(same_flooded, name="aligned.jpg")
    validate(res_ok.record)
    assert res_ok.record["depth"]["method"] == "scene_distilled"
    assert "camera_drift_detected" not in res_ok.record["quality"]["flags"]

    # Rotated frame disables scene_distilled and safely falls back to object_fusion
    res_drifted = an.analyze(rotated, name="rotated.jpg")
    validate(res_drifted.record)
    assert "camera_drift_detected" in res_drifted.record["quality"]["flags"]
    assert res_drifted.record["depth"]["method"] == "object_fusion"
    assert res_drifted.drift is not None and res_drifted.drift["drifted"] is True


def test_camera_audit_tool_dry_hotspot_and_moving_scenarios(tmp_path):
    # Scenario A: Clean fixed dry camera with distant small vehicles (height ~30 px < default 40 px)
    base_img = _make_street_scene(640, 480, seed=15, flood_bottom=False)
    dry_mask = np.zeros((480, 640), dtype=np.uint8)
    frames_a = [Frame(base_img, "2026-12-10T00:00:00Z", "cam_a.mp4", i, i, float(i)) for i in range(10)]
    an_a = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.01, "water_fraction": 0.0, "water_mask": dry_mask},
        detector=lambda _im: [{"cls": "car", "conf": 0.85, "box": [220, 260, 265, 290], "source": "detector"}],
        head=_make_head(0.2),
    )
    out_a = tmp_path / "audit_a"
    rep_a = audit_camera_frames(frames_a, an_a, camera_id="cam_a", expected_state="dry", out_dir=out_a)
    assert rep_a["overall_score"] >= 70.0
    assert rep_a["metrics"]["stability"]["classification"] == "fixed_stable"
    assert rep_a["metrics"]["dry_hygiene"]["early_exit_rate"] == 1.0
    assert rep_a["metrics"]["object_geometry"]["too_small_rate"] == 1.0
    # Verify emitted config auto-tuned min_box_height_px below 40 and generated normalized references!
    fus_a = json.loads((out_a / "recommended_configs" / "fusion_cam_a.json").read_text(encoding="utf-8"))
    assert fus_a["min_box_height_px"] < 40
    sc_a = json.loads((out_a / "recommended_configs" / "scene_cam_a.json").read_text(encoding="utf-8"))
    assert sc_a["fallback_on_scene_ood"] is True
    assert sc_a["drift_guard"]["enabled"] is True
    refs_a = json.loads((out_a / "recommended_configs" / "references_cam_a.json").read_text(encoding="utf-8"))
    assert refs_a["coord_space"] == "normalized"
    assert (out_a / "recommended_configs" / "reference_frame.jpg").is_file()
    assert (out_a / "audit_report.md").is_file()
    md_a = format_report_markdown(rep_a)
    assert "cam_a" in md_a and "Bảng điểm 6 Trụ cột" in md_a

    # Scenario B: Dry camera with persistent static water hotspot in top-right quadrant (river/roof)
    hot_mask = np.zeros((480, 640), dtype=np.uint8)
    hot_mask[20:140, 440:620] = 1  # ~7% persistent area in top-right
    an_b = FloodAnalyzer(
        scene=lambda _im: {"presence": 0.02, "water_fraction": float(hot_mask.mean()), "water_mask": hot_mask},
        detector=lambda _im: [],
        head=_make_head(0.2),
    )
    rep_b = audit_camera_frames(frames_a[:8], an_b, camera_id="cam_hotspot", expected_state="dry", out_dir=tmp_path / "audit_b")
    hs = rep_b["metrics"]["dry_hygiene"]["hotspot"]
    assert hs["persistent_wet_area_pct"] > 0.04
    assert hs["hotspot_quadrant"] == "top-right"
    assert rep_b["pillars"]["dry_hygiene_and_early_exit"]["score"] < rep_a["pillars"]["dry_hygiene_and_early_exit"]["score"]

    # Scenario C: Moving / PTZ rotating camera -> classifies moving_or_ptz and recommends Tier 3 (--moving-camera)
    arr_base = np.asarray(base_img)
    moving_frames = []
    for i in range(8):
        angle = i * 4.5
        rot_m = cv2.getRotationMatrix2D((320.0, 240.0), angle, 1.0)
        im_i = Image.fromarray(cv2.warpAffine(arr_base, rot_m, (640, 480), borderMode=cv2.BORDER_REFLECT))
        moving_frames.append(Frame(im_i, "2026-12-10T00:00:00Z", "ptz.mp4", i, i, float(i)))
    out_c = tmp_path / "audit_c"
    rep_c = audit_camera_frames(moving_frames, an_a, camera_id="cam_ptz", expected_state="dry", out_dir=out_c)
    assert rep_c["metrics"]["stability"]["classification"] == "moving_or_ptz"
    assert rep_c["recommended_tier"] == "tier3_object_fusion_cqr_vlm"
    assert "--moving-camera" in rep_c["recommended_cli"]
    assert not (out_c / "recommended_configs" / "scene_cam_ptz.json").exists()

    # CLI help dispatch works cleanly
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["audit", "camera", "--help"])
    assert exc_info.value.code == 0
