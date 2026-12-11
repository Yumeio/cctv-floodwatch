"""Automated camera onboarding audit, 6-pillar scoring, and optimal config advisor.

Inspects a real video, image folder, or live RTSP sample from a new or rotated camera
to evaluate image quality, dry-frame early-exit hygiene, persistent static water
false-positive hotspots, reference-object pixel geometry, camera stability/drift,
depth/calibration health, and runtime capacity — then emits a ready-to-use config
bundle (`fusion`, `scene`, `references` template, `temporal`, and `reference_frame.jpg`).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.calibration.drift import CameraDriftGuard, DriftConfig
from floodwatch.calibration.static_ref import resolve_xy
from floodwatch.config.paths import get_paths, relpath, resolve_asset
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso
from floodwatch.runtime import flood_rule
from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.evidence import is_truncated
from floodwatch.runtime.fusion import load_config
from floodwatch.runtime.quality import assess as quality_assess
from floodwatch.runtime.sources import Frame, RtspSource, is_stream_url, open_source
from floodwatch.runtime.stages import build_registry, load_stages
from floodwatch.runtime.temporal import TemporalConfig, TemporalProcessor

_HOTSPOT_GRID = (96, 128)  # (H, W) compact grid for static water hotspot accumulation


def _safe_id(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "camera_new"


def _pct(arr: Sequence[float], q: float) -> float | None:
    if not arr:
        return None
    return round(float(np.percentile(np.asarray(arr, dtype=np.float64), q)), 4)


def _grade(score: float) -> str:
    if score >= 85.0:
        return "A"
    if score >= 70.0:
        return "B"
    if score >= 55.0:
        return "C"
    return "D"


def _status_from_ratio(score: float, max_score: float) -> str:
    r = score / max(max_score, 1e-6)
    if r >= 0.80:
        return "PASS"
    if r >= 0.55:
        return "WARN"
    return "FAIL"


def _downsample_mask(mask: np.ndarray, target_hw: tuple[int, int] = _HOTSPOT_GRID) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr.argmax(0) if arr.shape[0] <= 4 else arr[..., 0]
    arr_b = (arr > 0).astype(np.float32)
    th, tw = target_hw
    if arr_b.shape == (th, tw):
        return arr_b
    rows = (np.arange(th) * arr_b.shape[0] / th).astype(int)
    cols = (np.arange(tw) * arr_b.shape[1] / tw).astype(int)
    return arr_b[rows][:, cols]


def _hotspot_summary(mask_sum: np.ndarray | None, n_masks: int) -> dict[str, Any]:
    if mask_sum is None or n_masks < 3:
        return {
            "persistent_wet_area_pct": 0.0,
            "hotspot_quadrant": None,
            "hotspot_bbox_norm": None,
        }
    freq = mask_sum / float(n_masks)
    hot = freq >= 0.50
    area_pct = float(hot.mean())
    if area_pct <= 0.0:
        return {
            "persistent_wet_area_pct": 0.0,
            "hotspot_quadrant": None,
            "hotspot_bbox_norm": None,
        }
    ys, xs = np.nonzero(hot)
    h, w = hot.shape
    cy = float(ys.mean()) / float(h)
    cx = float(xs.mean()) / float(w)
    vert = "top" if cy < 0.5 else "bottom"
    horiz = "left" if cx < 0.5 else "right"
    bbox_norm = [
        round(float(xs.min()) / float(w), 3),
        round(float(ys.min()) / float(h), 3),
        round(float(xs.max() + 1) / float(w), 3),
        round(float(ys.max() + 1) / float(h), 3),
    ]
    return {
        "persistent_wet_area_pct": round(area_pct, 4),
        "hotspot_quadrant": f"{vert}-{horiz}",
        "hotspot_bbox_norm": bbox_norm,
    }


def _audit_existing_references(
    references: dict[str, Any] | None,
    frame_wh: tuple[int, int],
) -> dict[str, Any]:
    if not references:
        return {"present": False, "n_points": 0, "n_segments": 0, "segments": [], "warnings": []}
    w, h = frame_wh
    fsize = references.get("frame_size")
    cspace = str(references.get("coord_space") or "pixel")
    seg_info: list[dict[str, Any]] = []
    warnings: list[str] = []
    pts = {p["name"]: p for p in (references.get("points") or [])}

    for seg in references.get("segments") or []:
        raw_b = seg.get("base_xy") or (pts.get(seg.get("point")) or {}).get("xy")
        raw_t = seg.get("top_xy")
        if not raw_b or not raw_t:
            continue
        bx, by = resolve_xy(raw_b, (w, h), frame_size=fsize, coord_space=cspace)
        tx, ty = resolve_xy(raw_t, (w, h), frame_size=fsize, coord_space=cspace)
        span_px = abs(by - ty)
        in_bounds = (0.0 <= bx <= w and 0.0 <= by <= h and 0.0 <= tx <= w and 0.0 <= ty <= h)
        min_px = float(seg.get("min_segment_px") or 20.0)
        status = "ok"
        if not in_bounds:
            status = "out_of_bounds"
            warnings.append(f"Segment {seg.get('name')!r} nằm ngoài khung hình {w}x{h}.")
        elif span_px < min_px:
            status = "unusable_too_short"
            warnings.append(
                f"Segment {seg.get('name')!r} quá ngắn ({span_px:.1f} px < {min_px:.0f} px) — sẽ bị bỏ qua lúc chạy."
            )
        elif span_px < 60.0:
            status = "short_noisy"
            warnings.append(
                f"Segment {seg.get('name')!r} hơi ngắn ({span_px:.1f} px < 60 px) — sai số hình học theo pixel sẽ lớn."
            )
        seg_info.append(
            {
                "name": seg.get("name"),
                "span_px": round(span_px, 1),
                "height_cm": seg.get("height_cm"),
                "cm_per_px": round(float(seg.get("height_cm") or 0.0) / max(span_px, 1.0), 3),
                "in_bounds": in_bounds,
                "status": status,
            }
        )
    if fsize and cspace == "pixel" and (int(fsize[0]) != w or int(fsize[1]) != h):
        warnings.append(
            f"Độ phân giải video ({w}x{h}) khác references.frame_size ({int(fsize[0])}x{int(fsize[1])}); "
            "hệ thống sẽ tự co giãn tọa độ, nhưng khuyến nghị chuyển sang coord_space='normalized'."
        )
    return {
        "present": True,
        "coord_space": cspace,
        "frame_size": fsize,
        "n_points": len(references.get("points") or []),
        "n_segments": len(seg_info),
        "segments": seg_info,
        "warnings": warnings,
    }


def _recommend_configs(
    *,
    camera_id: str,
    frame_wh: tuple[int, int],
    base_fusion: dict[str, Any],
    inferred_state: str,
    dry_metrics: dict[str, Any],
    obj_metrics: dict[str, Any],
    stability: dict[str, Any],
    depth_metrics: dict[str, Any],
    perf_metrics: dict[str, Any],
    has_existing_scene_cal: bool,
    has_existing_refs: bool,
) -> dict[str, Any]:
    w, h = frame_wh
    rec_fusion = json.loads(json.dumps(base_fusion))
    fusion_notes: list[str] = []

    # 1. Tune min_box_height_px / min_box_width_px based on measured object heights
    p25_h = obj_metrics.get("box_height_p25_px")
    too_small_rate = float(obj_metrics.get("too_small_rate") or 0.0)
    cur_min_h = int(rec_fusion.get("min_box_height_px", 40))
    cur_min_w = int(rec_fusion.get("min_box_width_px", 20))
    if p25_h is not None and too_small_rate >= 0.20 and p25_h < cur_min_h:
        new_min_h = max(24, min(cur_min_h, int(math.floor(p25_h * 0.85))))
        new_min_w = max(12, min(cur_min_w, int(round(new_min_h * 0.5))))
        rec_fusion["min_box_height_px"] = new_min_h
        rec_fusion["min_box_width_px"] = new_min_w
        fusion_notes.append(
            f"Giảm min_box_height_px ({cur_min_h} -> {new_min_h}) và min_box_width_px ({cur_min_w} -> {new_min_w}) "
            f"vì {too_small_rate * 100:.1f}% vật thể trong góc cam mới nhỏ hơn ngưỡng cũ."
        )
    elif obj_metrics.get("box_height_p10_px") is not None and float(obj_metrics["box_height_p10_px"]) >= 90.0:
        fusion_notes.append("Vật thể gần và rõ nét (P10 >= 90 px); giữ nguyên min_box_height_px=40 để lọc vật nền quá xa.")

    # 2. Tune detector confidence if twowheel/motorcycle dominates
    grp_counts = obj_metrics.get("group_counts") or {}
    total_objs = sum(int(v) for v in grp_counts.values())
    if total_objs >= 5 and (grp_counts.get("twowheel", 0) / float(total_objs)) >= 0.45:
        rec_fusion.setdefault("detector", {})["conf"] = 0.20
        fusion_notes.append("Tỷ lệ xe hai bánh/xe máy cao (>=45%) -> hạ detector.conf xuống 0.20 để giảm bỏ sót.")

    # 3. Early-exit recommendation
    ee_cfg = rec_fusion.setdefault("early_exit", {"enabled": True, "max_water_fraction": 0.001, "max_presence_score": 0.05})
    ee_cfg["enabled"] = True
    hotspot_pct = float((dry_metrics.get("hotspot") or {}).get("persistent_wet_area_pct") or 0.0)
    if hotspot_pct >= 0.005:
        fusion_notes.append(
            f"Phát hiện vùng giả nước cố định ({hotspot_pct * 100:.2f}% khung hình) — nên xoay cam tránh vùng này "
            "thay vì nới max_water_fraction để bảo toàn độ nhạy ngập nông."
        )

    rec_fusion["_audit_camera_id"] = camera_id
    rec_fusion["_audit_notes"] = fusion_notes

    # 4. Stability -> Architecture Tier & Scene/Temporal configs
    stab_class = stability["classification"]
    is_moving = stab_class == "moving_or_ptz"
    if is_moving:
        recommended_tier = "tier3_object_fusion_cqr_vlm"
        tier_label = "Tầng 3: Nhánh tổng quát (object_fusion + CQR + VLM, tắt scene_config cố định)"
    elif has_existing_scene_cal and float(depth_metrics.get("ood_rate") or 0.0) <= 0.15:
        recommended_tier = "tier2_scene_calibrated_hybrid"
        tier_label = "Tầng 2: Camera cố định đã hiệu chuẩn (scene_calibration + hybrid + drift_guard)"
    else:
        recommended_tier = "tier1_vertical_ref_plus_object_fusion"
        tier_label = "Tầng 1: Camera cố định kết hợp vạch/cọc đo tĩnh (vertical_ref + object_fusion + drift_guard)"

    # Drift guard thresholds matched to measured jitter
    p95_shift = float(stability.get("p95_shift_frac") or 0.0)
    max_rot = float(stability.get("max_rotation_deg") or 0.0)
    drift_guard_cfg = {
        "enabled": not is_moving,
        "work_width": 320,
        "top_fraction": 0.65,
        "max_shift_frac": round(max(0.04, min(0.10, p95_shift * 2.5 + 0.015)), 3),
        "max_rotation_deg": round(max(2.5, min(6.0, max_rot * 1.5 + 1.0)), 1),
        "max_scale_delta": 0.08,
        "check_every_n": 5,
    }

    references_template = {
        "camera": camera_id,
        "datum": "local foot of marked vertical reference; replace with surveyed datum if available",
        "coord_space": "normalized",
        "frame_size": [w, h],
        "points": [
            {
                "name": "road_mark_foot",
                "label": "Chân cột/vạch đo trên mặt đường (chấm tọa độ chuẩn hóa [0..1] trên reference_frame.jpg)",
                "xy": [0.5, 0.80],
                "ground_cm": 0.0,
                "tol_cm": 0.0,
                "bound": "value",
                "severity": True,
            }
        ],
        "segments": [
            {
                "name": "pole_low_50cm",
                "label": "Vạch sơn 50 cm đo ngập nông (nên đo thực tế bằng thước dây, chiều dài ảnh >= 60 px)",
                "point": "road_mark_foot",
                "top_xy": [0.5, 0.65],
                "height_cm": 50.0,
                "height_sd_cm": 1.5,
                "height_method": "tape",
                "mode": "sides",
                "object_half_width_px": 4,
                "severity": True,
            },
            {
                "name": "pole_high_150cm",
                "label": "Mốc 150 cm đo ngập sâu (b3-b4)",
                "point": "road_mark_foot",
                "top_xy": [0.5, 0.35],
                "height_cm": 150.0,
                "height_sd_cm": 3.0,
                "height_method": "tape",
                "mode": "sides",
                "object_half_width_px": 4,
                "severity": True,
            },
        ],
    }

    scene_template: dict[str, Any] | None = None
    if not is_moving:
        scene_template = {
            "name": camera_id,
            "scope": f"Fixed camera {camera_id} ({w}x{h}); auto-generated by floodwatch audit camera",
            "reference_frame": "reference_frame.jpg",
            "drift_guard": drift_guard_cfg,
            "prefer_scene": False,
            "use_hybrid": False,
            "fallback_on_scene_ood": True,
            "notes": [
                "Điền tọa độ chuẩn hóa [0..1] thực tế vào references_<camera_id>.json rồi thêm khóa 'references' vào file này.",
                "Chỉ thêm khóa 'calibration' và đặt prefer_scene=true sau khi fit scene calibration bằng chính model water_presence v1 và đạt Gate 3A.",
            ],
        }

    # Temporal & operational CLI recommendation
    sample_fps = 1.0
    use_vlm = bool(
        is_moving
        or float(depth_metrics.get("abstain_rate") or 0.0) >= 0.15
        or float(obj_metrics.get("frames_with_objects_rate") or 0.0) < 0.35
        or not has_existing_refs
    )
    temporal_cfg = {
        "sample_fps": sample_fps,
        "window_size": 5,
        "max_rate_cm_per_s": 2.0,
        "hysteresis_cm": 1.5,
        "onset_persistence": 3,
        "end_persistence": 5 if not is_moving else 3,
        "moving_camera": is_moving,
        "enable_vlm_slow_path": use_vlm,
        "recommend_cpp_edge_engine": bool(is_moving or (not has_existing_scene_cal and not has_existing_refs)),
    }

    cli_parts = [
        "python -m floodwatch analyze <stream_or_video>",
        f"--fusion recommended_configs/fusion_{camera_id}.json",
        "--runtime trt",
        f"--sample-fps {sample_fps:g}",
        "--max-rate-cm-s 2.0",
        "--hysteresis-cm 1.5",
        "--no-annotate",
    ]
    if is_moving:
        cli_parts.append("--moving-camera")
    elif scene_template is not None:
        cli_parts.append(f"--scene-config recommended_configs/scene_{camera_id}.json")
    if use_vlm:
        cli_parts.append("--vlm")

    return {
        "recommended_tier": recommended_tier,
        "tier_label": tier_label,
        "fusion_config": rec_fusion,
        "scene_config": scene_template,
        "references_template": references_template,
        "temporal_config": temporal_cfg,
        "recommended_cli": " ".join(cli_parts),
    }


def audit_camera_frames(
    frames: Iterable[Frame],
    analyzer: FloodAnalyzer,
    *,
    camera_id: str = "camera_new",
    expected_state: str = "auto",
    scene_config: dict[str, Any] | None = None,
    det_probe_frames: int = 30,
    max_frames: int = 120,
    target_sample_fps: float = 1.0,
    out_dir: Path | None = None,
    emit_configs: bool = True,
) -> dict[str, Any]:
    """Audit a sequence of frames from a camera and return structured scoring + optimal configs."""
    if expected_state not in ("auto", "dry", "flooded", "mixed"):
        raise ValueError(f"expected_state must be auto|dry|flooded|mixed, got {expected_state!r}")

    collected_images: list[tuple[int, float, Image.Image, dict[str, Any]]] = []
    q_laps: list[float] = []
    q_means: list[float] = []
    q_stds: list[float] = []
    q_blur = q_dark = q_over = q_low_c = q_reject = 0

    wfs: list[float] = []
    pres_scores: list[float] = []
    dry_wfs: list[float] = []
    dry_pres: list[float] = []
    flooded_flags: list[bool] = []
    early_exits = 0
    conflict_frames = 0
    drift_flagged_frames = 0

    mask_sum: np.ndarray | None = None
    n_masks = 0
    dry_mask_sum: np.ndarray | None = None
    n_dry_masks = 0

    # Object geometry tracking (from normal wet frames + diagnostic detector probes on dry frames)
    probed_frames = 0
    frames_with_dynamic_objs = 0
    raw_box_heights: list[float] = []
    raw_box_widths: list[float] = []
    person_aspects: list[float] = []
    too_small_boxes = 0
    truncated_boxes = 0
    total_dynamic_boxes = 0
    class_counts: collections.Counter[str] = collections.Counter()
    group_counts: collections.Counter[str] = collections.Counter()

    # Depth / calibration tracking
    abstain_counts: collections.Counter[str] = collections.Counter()
    method_counts: collections.Counter[str] = collections.Counter()
    interval_widths_cm: list[float] = []
    depth_estimates_cm: list[float] = []

    # Timings
    t_total_ms: list[float] = []
    t_scene_ms: list[float] = []
    t_det_ms: list[float] = []
    t_head_ms: list[float] = []
    t_dry_ms: list[float] = []
    t_wet_ms: list[float] = []

    temporal = TemporalProcessor(TemporalConfig(), scale=analyzer.scale)
    frame_wh: tuple[int, int] | None = None
    best_ref_img: Image.Image | None = None
    best_ref_lap = -1.0
    records_out: list[dict[str, Any]] = []

    cfg = analyzer.cfg
    min_bh = float(cfg.get("min_box_height_px", 40))
    min_bw = float(cfg.get("min_box_width_px", 20))
    trunc_margin = float((cfg.get("evidence") or {}).get("truncation_margin_px", 2.0))

    n_frames = 0
    for idx, fr in enumerate(frames):
        if max_frames > 0 and n_frames >= max_frames:
            break
        rgb = fr.image.convert("RGB")
        W, H = rgb.size
        frame_wh = (W, H)
        t_sec = float(fr.t_sec if fr.t_sec is not None else (idx / max(target_sample_fps, 1e-3)))

        q = quality_assess(rgb)
        qm = q.get("metrics") or {}
        lap = float(qm.get("laplacian_var") or 0.0)
        q_laps.append(lap)
        q_means.append(float(qm.get("brightness_mean") or 0.0))
        q_stds.append(float(qm.get("contrast_std") or 0.0))
        q_flags = set(q.get("flags") or [])
        q_blur += int("blur" in q_flags)
        q_dark += int("dark" in q_flags)
        q_over += int("overexposed" in q_flags)
        q_low_c += int("low_contrast" in q_flags)
        q_reject += int(bool(q.get("hard_reject")))

        if not q.get("hard_reject") and lap > best_ref_lap:
            best_ref_lap = lap
            best_ref_img = rgb.copy()

        res = analyzer.analyze(rgb, name=camera_id, frame=idx, t_sec=t_sec, source_type="video")
        rec = temporal.process(res.record, image=rgb)
        records_out.append(rec)

        tot_ms = float(res.timings.get("total_ms", 0.0))
        t_total_ms.append(tot_ms)
        t_scene_ms.append(float(res.timings.get("scene_ms", 0.0)))
        if res.timings.get("detector_ms", 0.0) > 0.0:
            t_det_ms.append(float(res.timings["detector_ms"]))
        if res.timings.get("head_ms", 0.0) > 0.0:
            t_head_ms.append(float(res.timings["head_ms"]))
        if res.early_exit:
            early_exits += 1
            t_dry_ms.append(tot_ms)
        else:
            t_wet_ms.append(tot_ms)

        fl = rec["flood"]
        is_fl = bool(fl.get("is_flooded"))
        flooded_flags.append(is_fl)
        wf = fl.get("water_fraction")
        ps = fl.get("presence_score")
        if wf is not None:
            wfs.append(float(wf))
            if not is_fl:
                dry_wfs.append(float(wf))
        if ps is not None:
            pres_scores.append(float(ps))
            if not is_fl:
                dry_pres.append(float(ps))

        rec_flags = set((rec.get("quality") or {}).get("flags") or [])
        if rec_flags.intersection({"presence_water_conflict", "scene_object_conflict", "scene_level_disagreement", "segment_depth_disagreement"}):
            conflict_frames += 1
        if "camera_drift_detected" in rec_flags:
            drift_flagged_frames += 1

        if res.water_mask is not None:
            ds_m = _downsample_mask(res.water_mask)
            mask_sum = ds_m if mask_sum is None else (mask_sum + ds_m)
            n_masks += 1
            if not is_fl:
                dry_mask_sum = ds_m if dry_mask_sum is None else (dry_mask_sum + ds_m)
                n_dry_masks += 1

        if is_fl:
            ab = rec.get("abstain")
            dp = rec.get("depth")
            if ab is not None:
                abstain_counts[str(ab.get("reason") or "unknown")] += 1
            elif dp is not None:
                method_counts[str(dp.get("method") or "unknown")] += 1
                depth_estimates_cm.append(float(dp["estimate_cm"]))
                iv = dp.get("interval_cm")
                if iv and len(iv) == 2:
                    interval_widths_cm.append(max(0.0, float(iv[1]) - float(iv[0])))

        # Object geometry probe: reuse detections when Stage 2 ran, or probe dry frames up to det_probe_frames.
        dets_for_probe: list[dict[str, Any]] | None = None
        if not res.early_exit and not q.get("hard_reject"):
            dets_for_probe = list(res.detections)
        elif not q.get("hard_reject") and probed_frames < det_probe_frames:
            try:
                dets_for_probe = list(analyzer.detector(rgb))
            except Exception:
                dets_for_probe = []

        if dets_for_probe is not None:
            probed_frames += 1
            has_dyn = False
            for d in dets_for_probe:
                cls_name = str(d.get("cls") or "")
                class_counts[cls_name] += 1
                if analyzer.tables.is_static_class(cls_name):
                    continue
                try:
                    grp = analyzer.tables.group_of(cls_name)
                except Exception:
                    continue
                box = d.get("box")
                if not box or len(box) != 4:
                    continue
                bw = max(0.0, float(box[2]) - float(box[0]))
                bh = max(0.0, float(box[3]) - float(box[1]))
                has_dyn = True
                total_dynamic_boxes += 1
                group_counts[grp] += 1
                raw_box_widths.append(bw)
                raw_box_heights.append(bh)
                if bh < min_bh or bw < min_bw:
                    too_small_boxes += 1
                if is_truncated(box, W, H, margin=trunc_margin):
                    truncated_boxes += 1
                if cls_name == "person" and bh > 1.0:
                    person_aspects.append(bw / bh)
            if has_dyn:
                frames_with_dynamic_objs += 1

        # Retain lightweight copies for stability analysis (at most 60 frames evenly)
        if len(collected_images) < 60:
            collected_images.append((idx, t_sec, rgb.copy(), q))
        n_frames += 1

    if n_frames == 0 or frame_wh is None:
        raise ValueError("no decodable frames found in source")

    W, H = frame_wh
    n_flooded = sum(flooded_flags)
    flooded_rate = n_flooded / float(n_frames)
    early_exit_rate = early_exits / float(n_frames)
    p50_wf = _pct(wfs, 50) or 0.0

    # Infer state when expected_state == 'auto'
    if expected_state == "auto":
        if flooded_rate <= 0.15 and p50_wf < 0.02:
            inferred_state = "dry"
        elif flooded_rate >= 0.70:
            inferred_state = "flooded"
        else:
            inferred_state = "mixed"
    else:
        inferred_state = expected_state

    # ---- Pillar 1: Image & Optical Quality (15 pts) ----
    hard_reject_rate = q_reject / float(n_frames)
    blur_rate = q_blur / float(n_frames)
    bad_exp_rate = (q_dark + q_over) / float(n_frames)
    p1_score = 15.0
    p1_score -= 6.0 * min(1.0, hard_reject_rate / 0.15)
    p1_score -= 4.0 * min(1.0, blur_rate / 0.30)
    p1_score -= 3.0 * min(1.0, bad_exp_rate / 0.40)
    if min(W, H) < 320:
        p1_score -= 2.0
    elif max(W, H) > 1920:
        p1_score -= 1.0
    p1_score = round(max(0.0, p1_score), 1)

    quality_metrics = {
        "frame_size": [W, H],
        "n_frames": n_frames,
        "hard_reject_rate": round(hard_reject_rate, 4),
        "blur_rate": round(blur_rate, 4),
        "dark_rate": round(q_dark / float(n_frames), 4),
        "overexposed_rate": round(q_over / float(n_frames), 4),
        "low_contrast_rate": round(q_low_c / float(n_frames), 4),
        "laplacian_p50": _pct(q_laps, 50),
        "brightness_p50": _pct(q_means, 50),
        "contrast_p50": _pct(q_stds, 50),
    }

    # ---- Pillar 2: Dry-Baseline Hygiene & Early-Exit (25 pts) ----
    hotspot_src_sum = dry_mask_sum if n_dry_masks >= 3 else (mask_sum if inferred_state == "dry" else None)
    hotspot_src_n = n_dry_masks if n_dry_masks >= 3 else (n_masks if inferred_state == "dry" else 0)
    hotspot = _hotspot_summary(hotspot_src_sum, hotspot_src_n)
    conflict_rate = conflict_frames / float(n_frames)
    persistent_area = float(hotspot["persistent_wet_area_pct"])

    if inferred_state == "dry":
        fp_rate = flooded_rate
        p2_ee = 10.0 * min(1.0, early_exit_rate / 0.85)
        p2_fp = 10.0 * (1.0 - min(1.0, fp_rate / 0.10))
        p2_hot = 5.0 * (1.0 - min(1.0, persistent_area / 0.03))
        p2_score = round(max(0.0, p2_ee + p2_fp + p2_hot), 1)
    elif inferred_state == "flooded":
        p2_wf = 15.0 if p50_wf >= 0.01 else 15.0 * (p50_wf / 0.01)
        p2_conf = 10.0 * (1.0 - min(1.0, conflict_rate / 0.25))
        p2_score = round(max(0.0, p2_wf + p2_conf), 1)
    else:
        n_dry = max(1, n_frames - n_flooded)
        ee_on_dry = early_exits / float(n_dry)
        p2_ee = 10.0 * min(1.0, ee_on_dry / 0.80)
        p2_conf = 10.0 * (1.0 - min(1.0, conflict_rate / 0.25))
        p2_hot = 5.0 * (1.0 - min(1.0, persistent_area / 0.03))
        p2_score = round(max(0.0, p2_ee + p2_conf + p2_hot), 1)

    dry_metrics = {
        "inferred_state": inferred_state,
        "flooded_rate": round(flooded_rate, 4),
        "early_exit_rate": round(early_exit_rate, 4),
        "conflict_rate": round(conflict_rate, 4),
        "water_fraction_p50": _pct(wfs, 50),
        "water_fraction_p95": _pct(wfs, 95),
        "water_fraction_max": round(float(max(wfs)), 5) if wfs else None,
        "presence_p50": _pct(pres_scores, 50),
        "presence_p95": _pct(pres_scores, 95),
        "dry_water_fraction_p95": _pct(dry_wfs, 95),
        "hotspot": hotspot,
    }

    # ---- Pillar 3: Reference Object Geometry & Scale (20 pts) ----
    frames_with_obj_rate = frames_with_dynamic_objs / float(max(probed_frames, 1))
    too_small_rate = too_small_boxes / float(max(total_dynamic_boxes, 1)) if total_dynamic_boxes else 0.0
    truncated_rate = truncated_boxes / float(max(total_dynamic_boxes, 1)) if total_dynamic_boxes else 0.0
    person_ar_p50 = _pct(person_aspects, 50)
    steep_tilt_suspected = person_ar_p50 is not None and person_ar_p50 > 0.75

    if total_dynamic_boxes == 0:
        p3_score = 11.0  # Neutral when scene has no traffic during clip; prompt vertical_ref/VLM
    else:
        p3_avail = 6.0 * min(1.0, frames_with_obj_rate / 0.30)
        p3_scale = 8.0 * (1.0 - min(1.0, too_small_rate / 0.50))
        p3_frame = 6.0 * (1.0 - min(1.0, truncated_rate / 0.40))
        if steep_tilt_suspected:
            p3_frame = max(0.0, p3_frame - 2.5)
        p3_score = round(max(0.0, p3_avail + p3_scale + p3_frame), 1)

    obj_metrics = {
        "probed_frames": probed_frames,
        "frames_with_objects_rate": round(frames_with_obj_rate, 4),
        "total_dynamic_boxes": total_dynamic_boxes,
        "too_small_rate": round(too_small_rate, 4),
        "truncated_rate": round(truncated_rate, 4),
        "box_height_p10_px": _pct(raw_box_heights, 10),
        "box_height_p25_px": _pct(raw_box_heights, 25),
        "box_height_p50_px": _pct(raw_box_heights, 50),
        "box_height_p90_px": _pct(raw_box_heights, 90),
        "box_width_p50_px": _pct(raw_box_widths, 50),
        "person_aspect_ratio_p50": person_ar_p50,
        "steep_tilt_suspected": steep_tilt_suspected,
        "class_counts": dict(class_counts),
        "group_counts": dict(group_counts),
    }

    # ---- Pillar 4: Camera Stability & Existing Scene-Config Compatibility (15 pts) ----
    ref_guard = analyzer.drift_guard
    using_existing_ref = ref_guard is not None
    if ref_guard is None and best_ref_img is not None:
        ref_guard = CameraDriftGuard(best_ref_img, DriftConfig(check_every_n=1))

    shifts: list[float] = []
    rots: list[float] = []
    scales: list[float] = []
    n_drifted = 0
    drift_reasons: collections.Counter[str] = collections.Counter()
    if ref_guard is not None and len(collected_images) >= 2:
        for _, _, cim, _ in collected_images:
            d_out = ref_guard.assess(cim, force=True)
            shifts.append(float(d_out["shift_frac"]))
            rots.append(float(d_out["rotation_deg"]))
            scales.append(float(d_out["scale_delta"]))
            if d_out["drifted"]:
                n_drifted += 1
                if d_out.get("reason"):
                    drift_reasons[str(d_out["reason"])] += 1

    n_stab = max(len(shifts), 1)
    drift_rate = n_drifted / float(n_stab) if shifts else 0.0
    p95_shift = _pct(shifts, 95) or 0.0
    max_shift = round(float(max(shifts)), 4) if shifts else 0.0
    max_rot = round(float(max(rots)), 2) if rots else 0.0
    max_scale = round(float(max(scales)), 4) if scales else 0.0

    if drift_rate > 0.25 or max_shift > 0.08 or max_rot > 5.0:
        stab_class = "moving_or_ptz"
        p4_score = 4.0
    elif drift_rate > 0.05 or p95_shift > 0.015 or max_rot > 1.5:
        stab_class = "fixed_shaky"
        p4_score = 10.5
    else:
        stab_class = "fixed_stable"
        p4_score = 15.0

    ref_audit = _audit_existing_references(analyzer.references, (W, H))
    if ref_audit["present"]:
        bad_segs = sum(1 for s in ref_audit["segments"] if s["status"] in ("out_of_bounds", "unusable_too_short"))
        if bad_segs > 0:
            p4_score = max(0.0, p4_score - 3.5)

    stability_metrics = {
        "classification": stab_class,
        "compared_against": "existing_scene_reference_frame" if using_existing_ref else "sharpest_video_frame",
        "checked_frames": len(shifts),
        "drift_rate": round(drift_rate, 4),
        "drift_flagged_in_runtime": drift_flagged_frames,
        "p95_shift_frac": p95_shift,
        "max_shift_frac": max_shift,
        "max_rotation_deg": max_rot,
        "max_scale_delta": max_scale,
        "drift_reasons": dict(drift_reasons),
        "references_check": ref_audit,
    }

    # ---- Pillar 5: Depth & Calibration Health (15 pts) ----
    temp_summary = temporal.summary().to_dict()
    total_abstains = sum(abstain_counts.values())
    abstain_rate = total_abstains / float(max(n_flooded, 1)) if n_flooded > 0 else 0.0
    ood_rate = abstain_counts.get("out_of_domain", 0) / float(max(n_flooded, 1)) if n_flooded > 0 else 0.0
    median_iv_width = _pct(interval_widths_cm, 50)

    if n_flooded > 0:
        p5_ab = 7.0 * (1.0 - min(1.0, abstain_rate / 0.50))
        p5_conf = 4.0 * (1.0 - min(1.0, conflict_rate / 0.25))
        raw_tr = int(temp_summary.get("level_transitions_raw", 0))
        sm_tr = int(temp_summary.get("level_transitions_smoothed", 0))
        flicker_ok = 1.0 if raw_tr <= 1 else min(1.0, max(0.25, 1.0 - (sm_tr / float(max(raw_tr, 1))) * 0.5))
        p5_stab = 4.0 * flicker_ok
        p5_score = round(max(0.0, p5_ab + p5_conf + p5_stab), 1)
    else:
        # Dry-only readiness score
        has_valid_seg = any(s["status"] == "ok" for s in ref_audit.get("segments") or [])
        p5_score = 15.0 if has_valid_seg else (12.0 if frames_with_obj_rate >= 0.25 else 8.5)

    depth_metrics = {
        "n_flooded_frames": n_flooded,
        "abstain_rate": round(abstain_rate, 4),
        "ood_rate": round(ood_rate, 4),
        "abstain_counts": dict(abstain_counts),
        "method_counts": dict(method_counts),
        "depth_p50_cm": _pct(depth_estimates_cm, 50),
        "depth_max_cm": round(float(max(depth_estimates_cm)), 2) if depth_estimates_cm else None,
        "interval_width_p50_cm": median_iv_width,
        "temporal_summary": temp_summary,
    }

    # ---- Pillar 6: Runtime Throughput & Multi-Camera Capacity (10 pts) ----
    mean_ms = round(float(np.mean(t_total_ms)), 2) if t_total_ms else 0.0
    p50_ms = round(float(np.percentile(t_total_ms, 50)), 2) if t_total_ms else 0.0
    p95_ms = round(float(np.percentile(t_total_ms, 95)), 2) if t_total_ms else 0.0
    fps = round(1000.0 / max(mean_ms, 1e-3), 2) if mean_ms > 0.0 else 0.0
    max_streams_1fps = int(max(1, math.floor(0.75 * fps))) if fps > 0.0 else 1

    if mean_ms <= 50.0:
        p6_score = 10.0
    elif mean_ms <= 120.0:
        p6_score = 8.0
    elif mean_ms <= 250.0:
        p6_score = 6.0
    else:
        p6_score = 4.0

    perf_metrics = {
        "mean_total_ms": mean_ms,
        "p50_total_ms": p50_ms,
        "p95_total_ms": p95_ms,
        "mean_scene_ms": round(float(np.mean(t_scene_ms)), 2) if t_scene_ms else 0.0,
        "mean_detector_ms": round(float(np.mean(t_det_ms)), 2) if t_det_ms else 0.0,
        "mean_head_ms": round(float(np.mean(t_head_ms)), 2) if t_head_ms else 0.0,
        "mean_dry_ms": round(float(np.mean(t_dry_ms)), 2) if t_dry_ms else None,
        "mean_wet_ms": round(float(np.mean(t_wet_ms)), 2) if t_wet_ms else None,
        "effective_fps": fps,
        "est_max_cameras_at_1fps": max_streams_1fps,
        "runtime_backend": analyzer.versions.get("runtime_backend", "custom"),
    }

    # ---- Aggregate Score & Actionable Issues ----
    pillars = {
        "image_quality": {"score": p1_score, "max": 15.0, "status": _status_from_ratio(p1_score, 15.0)},
        "dry_hygiene_and_early_exit": {"score": p2_score, "max": 25.0, "status": _status_from_ratio(p2_score, 25.0)},
        "object_geometry": {"score": p3_score, "max": 20.0, "status": _status_from_ratio(p3_score, 20.0)},
        "camera_stability": {"score": p4_score, "max": 15.0, "status": _status_from_ratio(p4_score, 15.0)},
        "depth_and_calibration": {"score": p5_score, "max": 15.0, "status": _status_from_ratio(p5_score, 15.0)},
        "runtime_capacity": {"score": p6_score, "max": 10.0, "status": _status_from_ratio(p6_score, 10.0)},
    }
    total_score = round(sum(float(v["score"]) for v in pillars.values()), 1)
    grade = _grade(total_score)

    issues: list[dict[str, str]] = []
    if min(W, H) < 320:
        issues.append({"severity": "WARN", "area": "image_quality", "message": f"Độ phân giải thấp ({W}x{H}); khuyến nghị 960x540 hoặc 1280x720."})
    if max(W, H) > 1920:
        issues.append({"severity": "INFO", "area": "runtime_capacity", "message": f"Luồng đầu vào quá lớn ({W}x{H}); nên dùng sub-stream 720p để tối đa công suất."})
    if blur_rate >= 0.15:
        issues.append({"severity": "WARN", "area": "image_quality", "message": f"{blur_rate*100:.1f}% frame bị mờ (blur) — kiểm tra focus/lau ống kính."})
    if (q_dark / float(n_frames)) >= 0.25:
        issues.append({"severity": "WARN", "area": "image_quality", "message": f"{q_dark/float(n_frames)*100:.1f}% frame quá tối — tăng phơi sáng hoặc bật --vlm lọc nhiễu đêm."})
    if inferred_state == "dry" and flooded_rate > 0.03:
        issues.append({"severity": "FAIL", "area": "dry_hygiene", "message": f"Báo ngập giả {flooded_rate*100:.1f}% trên video khô — kiểm tra phản chiếu/sông trong FOV hoặc refit flood_rule."})
    if persistent_area >= 0.005:
        issues.append({
            "severity": "WARN",
            "area": "dry_hygiene",
            "message": f"Vùng giả nước cố định ở góc {hotspot['hotspot_quadrant']} chiếm {persistent_area*100:.2f}% khung hình -> làm giảm Early-Exit. Nên xoay cam loại vùng này.",
        })
    if too_small_rate >= 0.20:
        issues.append({
            "severity": "WARN",
            "area": "object_geometry",
            "message": f"{too_small_rate*100:.1f}% vật thể bị loại do nhỏ hơn {min_bh:.0f}x{min_bw:.0f} px -> đã tự đề xuất hạ min_box trong fusion_{camera_id}.json.",
        })
    if truncated_rate >= 0.25:
        issues.append({"severity": "WARN", "area": "object_geometry", "message": f"{truncated_rate*100:.1f}% vật thể bị cắt sát mép khung hình -> nên mở rộng góc nhìn / đặt cam lùi lại."})
    if steep_tilt_suspected:
        issues.append({"severity": "WARN", "area": "object_geometry", "message": f"Tỷ lệ w/h của person cao (P50={person_ar_p50:.2f}) — nghi ngờ góc cam chúc quá đứng (top-down); nên giữ góc chúc 15°-35°."})
    if stab_class == "moving_or_ptz":
        issues.append({"severity": "FAIL" if (analyzer.scene_calibration or analyzer.references) else "INFO", "area": "camera_stability", "message": f"Camera có chuyển động/xoay lớn (max_shift={max_shift:.3f}, max_rot={max_rot:.1f}°) -> KHÔNG dùng scene_calibration/references cố định; bật --moving-camera."})
    elif stab_class == "fixed_shaky":
        issues.append({"severity": "WARN", "area": "camera_stability", "message": f"Camera rung lắc nhẹ (p95_shift={p95_shift:.3f}) -> đã tự nới ngưỡng drift_guard trong scene_{camera_id}.json."})
    for rw in ref_audit.get("warnings") or []:
        issues.append({"severity": "WARN", "area": "references", "message": rw})
    if n_flooded > 0 and abstain_rate >= 0.25:
        issues.append({"severity": "WARN", "area": "depth_and_calibration", "message": f"Tỷ lệ ABSTAIN cao ({abstain_rate*100:.1f}%, chi tiết {dict(abstain_counts)}) -> nên bổ sung vạch đo tĩnh (vertical_ref) và bật --vlm."})
    if n_flooded > 0 and ood_rate > 0.05:
        issues.append({"severity": "FAIL", "area": "depth_and_calibration", "message": f"scene_calibration vượt miền ở {ood_rate*100:.1f}% frame ngập -> cần fit lại calibration trên dải rộng hơn và giữ fallback_on_scene_ood=true."})

    recommendations = _recommend_configs(
        camera_id=camera_id,
        frame_wh=(W, H),
        base_fusion=cfg,
        inferred_state=inferred_state,
        dry_metrics=dry_metrics,
        obj_metrics=obj_metrics,
        stability=stability_metrics,
        depth_metrics=depth_metrics,
        perf_metrics=perf_metrics,
        has_existing_scene_cal=analyzer.scene_calibration is not None,
        has_existing_refs=bool(ref_audit["present"]),
    )

    emitted_files: dict[str, str] = {}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "frames.jsonl", "w", encoding="utf-8") as fh:
            for r in records_out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        emitted_files["frames_jsonl"] = str(out_dir / "frames.jsonl")

        if emit_configs:
            cfg_dir = out_dir / "recommended_configs"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            ref_p: Path | None = None
            if best_ref_img is not None:
                ref_p = cfg_dir / "reference_frame.jpg"
                best_ref_img.save(ref_p, quality=92)
                emitted_files["reference_frame"] = str(ref_p)
            fus_p = cfg_dir / f"fusion_{camera_id}.json"
            write_json(fus_p, recommendations["fusion_config"])
            emitted_files["fusion_config"] = str(fus_p)

            tmp_p = cfg_dir / f"temporal_{camera_id}.json"
            write_json(tmp_p, recommendations["temporal_config"])
            emitted_files["temporal_config"] = str(tmp_p)

            if recommendations["scene_config"] is not None:
                sc_payload = dict(recommendations["scene_config"])
                if ref_p is not None:
                    sc_payload["reference_frame"] = relpath(ref_p)
                sc_p = cfg_dir / f"scene_{camera_id}.json"
                write_json(sc_p, sc_payload)
                emitted_files["scene_config"] = str(sc_p)
                refs_p = cfg_dir / f"references_{camera_id}.json"
                write_json(refs_p, recommendations["references_template"])
                emitted_files["references_template"] = str(refs_p)
                recommendations["recommended_cli"] = recommendations["recommended_cli"].replace(
                    f"recommended_configs/scene_{camera_id}.json", relpath(sc_p)
                )
            recommendations["recommended_cli"] = recommendations["recommended_cli"].replace(
                f"recommended_configs/fusion_{camera_id}.json", relpath(fus_p)
            )

    report: dict[str, Any] = {
        "generated_at": now_iso(),
        "camera_id": camera_id,
        "overall_score": total_score,
        "grade": grade,
        "pillars": pillars,
        "metrics": {
            "quality": quality_metrics,
            "dry_hygiene": dry_metrics,
            "object_geometry": obj_metrics,
            "stability": stability_metrics,
            "depth": depth_metrics,
            "performance": perf_metrics,
        },
        "issues": issues,
        "recommended_tier": recommendations["recommended_tier"],
        "tier_label": recommendations["tier_label"],
        "recommended_cli": recommendations["recommended_cli"],
        "recommended_temporal": recommendations["temporal_config"],
        "emitted_files": emitted_files,
        "existing_scene_config": scene_config.get("name") if isinstance(scene_config, dict) else None,
    }

    if out_dir is not None:
        write_json(out_dir / "audit_report.json", report)
        (out_dir / "audit_report.md").write_text(format_report_markdown(report), encoding="utf-8")
        report["emitted_files"]["audit_report_json"] = str(out_dir / "audit_report.json")
        report["emitted_files"]["audit_report_md"] = str(out_dir / "audit_report.md")

    return report


def format_report_markdown(report: dict[str, Any]) -> str:
    """Render a readable Vietnamese/technical camera onboarding scorecard & config guide."""
    m = report["metrics"]
    q, dry, obj, stab, dp, perf = (
        m["quality"],
        m["dry_hygiene"],
        m["object_geometry"],
        m["stability"],
        m["depth"],
        m["performance"],
    )
    lines = [
        f"# Báo cáo Kiểm định & Chấm điểm Config Camera: `{report['camera_id']}`",
        "",
        f"- **Thời điểm:** {report['generated_at']}",
        f"- **Điểm tổng hợp:** **{report['overall_score']} / 100** — **Hạng {report['grade']}**",
        f"- **Kiến trúc đề xuất:** {report['tier_label']}",
        f"- **Phân loại ổn định cam:** `{stab['classification']}` | **Trạng thái video:** `{dry['inferred_state']}` | **Khung hình:** `{q['frame_size'][0]}x{q['frame_size'][1]}` (`n={q['n_frames']}`)",
        "",
        "## 1. Bảng điểm 6 Trụ cột",
        "",
        "| Trụ cột | Điểm | Tối đa | Trạng thái | Chỉ số chính |",
        "|---|---:|---:|---|---|",
        f"| 1. Chất lượng ảnh & ánh sáng | {report['pillars']['image_quality']['score']} | 15 | **{report['pillars']['image_quality']['status']}** | blur={q['blur_rate']*100:.1f}%, dark={q['dark_rate']*100:.1f}%, reject={q['hard_reject_rate']*100:.1f}% |",
        f"| 2. Nền khô & Early-Exit | {report['pillars']['dry_hygiene_and_early_exit']['score']} | 25 | **{report['pillars']['dry_hygiene_and_early_exit']['status']}** | early_exit={dry['early_exit_rate']*100:.1f}%, wf_p95={dry['water_fraction_p95']}, hotspot={dry['hotspot']['persistent_wet_area_pct']*100:.2f}% |",
        f"| 3. Hình học vật thể tham chiếu | {report['pillars']['object_geometry']['score']} | 20 | **{report['pillars']['object_geometry']['status']}** | boxes={obj['total_dynamic_boxes']}, too_small={obj['too_small_rate']*100:.1f}%, h_p50={obj['box_height_p50_px']} px |",
        f"| 4. Độ ổn định & chống lệch cam | {report['pillars']['camera_stability']['score']} | 15 | **{report['pillars']['camera_stability']['status']}** | `{stab['classification']}`, p95_shift={stab['p95_shift_frac']}, max_rot={stab['max_rotation_deg']}° |",
        f"| 5. Độ tin cậy đo độ sâu | {report['pillars']['depth_and_calibration']['score']} | 15 | **{report['pillars']['depth_and_calibration']['status']}** | flooded={dp['n_flooded_frames']}, abstain={dp['abstain_rate']*100:.1f}%, methods={dp['method_counts']} |",
        f"| 6. Hiệu năng & sức chứa Edge | {report['pillars']['runtime_capacity']['score']} | 10 | **{report['pillars']['runtime_capacity']['status']}** | mean={perf['mean_total_ms']} ms ({perf['effective_fps']} FPS), ~{perf['est_max_cameras_at_1fps']} cam/GPU @1FPS |",
        "",
        "## 2. Các vấn đề phát hiện & Khuyến nghị chỉnh sửa",
        "",
    ]
    if not report["issues"]:
        lines.append("- Không phát hiện vấn đề nghiêm trọng nào; góc đặt camera đạt chuẩn vận hành.")
    else:
        for item in report["issues"]:
            lines.append(f"- **[{item['severity']}]** (`{item['area']}`): {item['message']}")

    lines.extend(
        [
            "",
            "## 3. Lệnh chạy đề xuất (Công suất tối đa & Sai số tối thiểu)",
            "",
            "```bash",
            report["recommended_cli"],
            "```",
            "",
        ]
    )
    if report["emitted_files"]:
        lines.append("## 4. Các file cấu hình đã tự động sinh")
        lines.append("")
        for k, v in report["emitted_files"].items():
            lines.append(f"- `{k}`: `{v}`")
        lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    paths = get_paths()
    ap = argparse.ArgumentParser(
        prog="floodwatch audit camera",
        description="Audit a new/rotated camera from real video/frames, score config (0-100), and generate optimal JSON configs.",
    )
    ap.add_argument("source", help="video file, folder of images, image file, or rtsp:// URL")
    ap.add_argument("--camera-id", default=None, help="camera identifier (default: derived from source name)")
    ap.add_argument("--out-dir", default=None, help="output directory (default: out/camera_audit/<camera_id>)")
    ap.add_argument("--expected-state", choices=["auto", "dry", "flooded", "mixed"], default="auto")
    ap.add_argument("--sample-fps", type=float, default=1.0, help="sampling FPS for video/stream")
    ap.add_argument("--max-frames", type=int, default=120, help="maximum sampled frames to audit")
    ap.add_argument("--det-probe-frames", type=int, default=30, help="dry frames on which to probe detector for object geometry")
    ap.add_argument("--scene-config", default=None, help="optional existing scene config JSON to validate against this video")
    ap.add_argument("--fusion", default=None, help="optional fusion config JSON to audit")
    ap.add_argument("--flood-rule", default=None, help="optional flood rule JSON")
    ap.add_argument("--runtime", choices=["pytorch", "onnx", "trt"], default="pytorch")
    ap.add_argument("--device", default=None, help="cpu, cuda:0 ...")
    ap.add_argument("--models-dir", default=None, help="override v1 models directory")
    ap.add_argument("--no-emit-configs", action="store_true", help="only write audit report without generating recommended_configs/")
    ap.add_argument("--quiet", action="store_true")
    ap.set_defaults(default_root=str(paths.root))
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    paths = get_paths()
    src_str = str(args.source)
    cam_id = _safe_id(args.camera_id or (Path(src_str).stem if not is_stream_url(src_str) else "rtsp_camera"))
    out_dir = Path(args.out_dir) if args.out_dir else (paths.root / "out" / "camera_audit" / cam_id)

    cfg = dict(load_config(args.fusion))
    scene_config = None
    if args.scene_config:
        sc_path = resolve_asset(args.scene_config, paths)
        scene_config = json.loads(sc_path.read_text(encoding="utf-8"))
        scene_config.setdefault("_base_dir", str(sc_path.parent))

    reg = build_registry(args.models_dir, paths=paths)
    stages = load_stages(
        device=args.device,
        cfg=cfg,
        registry=reg,
        scene_config=scene_config,
        paths=paths,
        runtime_backend=args.runtime,
    )
    rule_path = args.flood_rule or flood_rule.default_rule_path(stages.versions, paths.configs)
    rule = flood_rule.load_rule(rule_path)
    analyzer = FloodAnalyzer(
        stages.scene,
        stages.detector,
        stages.head,
        fusion_cfg=cfg,
        rule=rule,
        versions=stages.versions,
        scene_calibration=stages.scene_calibration,
        prefer_scene=stages.prefer_scene,
        references=stages.references,
        threshold_map=stages.threshold_map,
        use_hybrid=stages.use_hybrid,
        fallback_on_scene_ood=stages.fallback_on_scene_ood,
        drift_guard=stages.drift_guard,
    )

    if is_stream_url(src_str):
        source: Iterable[Frame] = RtspSource(src_str, sample_fps=args.sample_fps, max_frames=args.max_frames)
    else:
        source = open_source(src_str, sample_fps=args.sample_fps)

    report = audit_camera_frames(
        source,
        analyzer,
        camera_id=cam_id,
        expected_state=args.expected_state,
        scene_config=scene_config,
        det_probe_frames=args.det_probe_frames,
        max_frames=args.max_frames,
        target_sample_fps=args.sample_fps,
        out_dir=out_dir,
        emit_configs=not args.no_emit_configs,
    )
    if not args.quiet:
        print(format_report_markdown(report))
    return 0 if report["overall_score"] >= 55.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
