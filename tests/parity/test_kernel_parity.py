"""Parity tests comparing Phase 4 CUDA kernels (all kernels) against Python/NumPy golden references."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

from floodwatch.core.geometry import square_crop_box
from floodwatch.domain.scale import DepthScale
from floodwatch.domain.tables import ObjectTables
from floodwatch.models.depth_cdf import analytical_cm_quantiles
from floodwatch.runtime import flood_rule
from floodwatch.runtime.evidence import (
    box_water_contact,
    dedupe_detections,
    filter_evidence,
    suppress_contained_vehicles,
)
from floodwatch.runtime.fusion import fuse, load_config
from floodwatch.runtime.onnx_stages import _normalize_rgb, _sigmoid
from floodwatch.runtime.quality import assess as py_quality_assess

fw = pytest.importorskip("_floodwatch_engine")


@pytest.fixture(scope="module")
def arena():
    return fw.DeviceArena(1920, 1080, 0)


# ---------------------------------------------------------------------------
# Quality Gate: quality_gate_fused parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,shape,kind",
    [
        ("random_vga", (480, 640, 3), "random"),
        ("random_hd_odd", (723, 1277, 3), "random"),
        ("solid_black", (480, 640, 3), "black"),
        ("solid_white", (480, 640, 3), "white"),
        ("occluded_midgray", (360, 480, 3), "midgray"),
        ("checkerboard_sharp", (256, 384, 3), "checker"),
    ],
)
def test_quality_gate_parity(arena, case_name: str, shape: tuple[int, int, int], kind: str) -> None:
    rng = np.random.default_rng(42)
    h, w, _c = shape
    if kind == "random":
        bgr = rng.integers(0, 256, size=shape, dtype=np.uint8)
    elif kind == "black":
        bgr = np.zeros(shape, dtype=np.uint8)
    elif kind == "white":
        bgr = np.full(shape, 255, dtype=np.uint8)
    elif kind == "midgray":
        bgr = np.full(shape, 128, dtype=np.uint8)
    elif kind == "checker":
        yy, xx = np.indices((h, w))
        pat = (((yy // 8) + (xx // 8)) % 2 * 200 + 25).astype(np.uint8)
        bgr = np.stack([pat, pat, pat], axis=-1)
    else:
        raise ValueError(kind)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ref_mean = float(gray.mean())
    ref_var = float(gray.var())
    ref_std = float(gray.std())
    ref_dark = float((gray < 25).mean())
    ref_lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    py_res = py_quality_assess(bgr)

    gpu_res = fw.quality_gate(arena, bgr, is_bgr=True)

    assert abs(gpu_res["brightness_mean"] - ref_mean) < 1e-4, case_name
    var_tol = 1e-2 if ref_var > 100 else 1e-4
    assert abs(gpu_res["brightness_var"] - ref_var) < var_tol, case_name
    assert abs(gpu_res["contrast_std"] - ref_std) < 1e-4, case_name
    assert abs(gpu_res["dark_fraction"] - ref_dark) < 1e-4, case_name
    lap_tol = max(1e-4, 1e-5 * abs(ref_lap_var))
    assert abs(gpu_res["laplacian_var"] - ref_lap_var) < lap_tol, case_name
    assert gpu_res["hard_reject"] == py_res["hard_reject"], case_name
    assert gpu_res["is_night"] == py_res["metrics"]["is_night"], case_name
    if kind in ("black", "white", "midgray"):
        assert gpu_res["edge_density"] == 0.0
    else:
        assert gpu_res["edge_density"] > 0.01


def test_quality_gate_rgb_vs_bgr_consistency(arena) -> None:
    rng = np.random.default_rng(7)
    bgr = rng.integers(0, 256, size=(320, 480, 3), dtype=np.uint8)
    rgb = bgr[..., ::-1].copy()
    r_bgr = fw.quality_gate(arena, bgr, is_bgr=True)
    r_rgb = fw.quality_gate(arena, rgb, is_bgr=False)
    assert abs(r_bgr["brightness_mean"] - r_rgb["brightness_mean"]) < 1e-6
    assert abs(r_bgr["laplacian_var"] - r_rgb["laplacian_var"]) < 1e-6


# ---------------------------------------------------------------------------
# Preprocess WP: preprocess_wp (FP32 float4 & FP16 half2) parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("out_fp16", [False, True])
def test_preprocess_wp_parity(arena, out_fp16: bool) -> None:
    rng = np.random.default_rng(17)

    # 1. Exact 384x384 BGR->RGB + ImageNet norm + HWC->NCHW parity (< 1e-4 FP32, < 1e-2 FP16)
    rgb384 = rng.integers(0, 256, size=(384, 384, 3), dtype=np.uint8)
    bgr384 = rgb384[..., ::-1].copy()
    ref384 = _normalize_rgb(rgb384)[None, ...]
    gpu384 = fw.preprocess_wp(arena, bgr384, is_bgr=True, out_fp16=out_fp16)
    assert gpu384.shape == (1, 3, 384, 384)
    if out_fp16:
        assert gpu384.dtype == np.float16
        assert float(np.max(np.abs(gpu384.astype(np.float32) - ref384))) < 1e-2
    else:
        assert gpu384.dtype == np.float32
        assert float(np.max(np.abs(gpu384 - ref384))) < 1e-4

    # 2. Downsampling 480x640 -> 384x384 against Pillow anti-aliased Image.Resampling.BILINEAR
    rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    bgr = rgb[..., ::-1].copy()
    resized_pil = Image.fromarray(rgb).resize((384, 384), Image.Resampling.BILINEAR)
    ref = _normalize_rgb(np.asarray(resized_pil, dtype=np.uint8))[None, ...]

    gpu = fw.preprocess_wp(arena, bgr, is_bgr=True, out_fp16=out_fp16)
    diff = np.abs(gpu.astype(np.float32) - ref)
    assert float(diff.mean()) < (5e-3 if out_fp16 else 2e-3)
    assert float(np.percentile(diff, 99.5)) < (2.5e-2 if out_fp16 else 1.8e-2)

    # Verify BGR vs RGB flag consistency
    gpu_rgb = fw.preprocess_wp(arena, rgb, is_bgr=False, out_fp16=out_fp16)
    assert np.array_equal(gpu, gpu_rgb)


# ---------------------------------------------------------------------------
# Water Post: water_post_reduce parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,pres_logit,wet_bias",
    [
        ("dry_early_exit", -5.0, -4.0),
        ("wet_flooded", 3.2, 0.5),
        ("presence_unconfirmed_dry_conflict", 4.0, -5.0),
        ("water_override_no_early_exit", -5.0, 0.2),
    ],
)
def test_water_post_parity(arena, case_name: str, pres_logit: float, wet_bias: float) -> None:
    rng = np.random.default_rng(101)
    logits = (rng.normal(wet_bias, 1.2, size=(384, 384))).astype(np.float32)

    # Golden Python reference
    prob = _sigmoid(logits)
    ref_mask = (prob >= 0.5).astype(np.uint8)
    ref_wf = float(ref_mask.mean())
    ref_pres = float(_sigmoid(np.array([pres_logit], dtype=np.float32))[0])
    rule = flood_rule.load_rule()
    verdict = flood_rule.decide(rule, ref_pres, ref_wf)
    cfg = load_config()["early_exit"]
    can_override = ref_wf >= float(rule["water_override_threshold"])
    ref_ee = bool(
        (not verdict["is_flooded"])
        and ref_wf < float(cfg["max_water_fraction"])
        and ref_pres < float(cfg["max_presence_score"])
        and (not can_override)
    )

    gpu = fw.water_post(arena, logits, float(pres_logit), early_exit_enabled=True)

    assert np.array_equal(gpu["water_mask"], ref_mask), case_name
    assert abs(gpu["water_fraction"] - ref_wf) < 1e-6, case_name
    assert abs(gpu["presence"] - ref_pres) < 1e-6, case_name
    assert abs(gpu["flood_score"] - verdict["score"]) < 1e-5, case_name
    assert gpu["is_flooded"] == verdict["is_flooded"], case_name
    assert gpu["conflict"] == verdict["conflict"], case_name
    assert gpu["early_exit_flag"] == ref_ee, case_name


# ---------------------------------------------------------------------------
# (letterbox) & (YOLO decode + NMS + vehicle containment) parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("out_fp16", [False, True])
def test_preprocess_det_parity(arena, out_fp16: bool) -> None:
    h0, w0 = 360, 640  # 16:9 aspect ratio -> top/bottom letterbox padding
    yy, xx = np.meshgrid(np.linspace(0, 255, h0), np.linspace(0, 255, w0), indexing="ij")
    rgb = np.stack([xx, yy, 255.0 - xx], axis=-1).astype(np.uint8)
    bgr = rgb[..., ::-1].copy()

    r = min(512.0 / w0, 512.0 / h0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (512 - nw) / 2.0, (512 - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    resized_f = cv2.resize(rgb.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized_f, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114.0, 114.0, 114.0)
    )
    ref = (padded / 255.0).transpose(2, 0, 1)[None, ...]

    gpu = fw.preprocess_det(arena, bgr, is_bgr=True, out_fp16=out_fp16)
    assert gpu.shape == (1, 3, 512, 512)
    if out_fp16:
        assert gpu.dtype == np.float16
        assert float(np.max(np.abs(gpu.astype(np.float32) - ref))) < 1e-2
    else:
        assert gpu.dtype == np.float32
        assert float(np.max(np.abs(gpu - ref))) < 1e-4


def test_yolo_decode_nms_and_vehicle_containment_parity(arena) -> None:
    w0, h0 = 800, 600
    r = min(512.0 / w0, 512.0 / h0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    left = int(round((512 - nw) / 2.0 - 0.1))
    top = int(round((512 - nh) / 2.0 - 0.1))

    names = {0: "person", 1: "bicycle", 2: "motorcycle", 3: "car", 4: "bus", 5: "truck"}
    raw = np.zeros((1, 10, 5376), dtype=np.float32)

    def put_box(anchor: int, x1: float, y1: float, x2: float, y2: float, cls_id: int, conf: float) -> None:
        cx = 0.5 * (x1 + x2) * r + left
        cy = 0.5 * (y1 + y2) * r + top
        bw = (x2 - x1) * r
        bh = (y2 - y1) * r
        raw[0, 0, anchor] = cx
        raw[0, 1, anchor] = cy
        raw[0, 2, anchor] = bw
        raw[0, 3, anchor] = bh
        raw[0, 4 + cls_id, anchor] = conf

    # 1. Person + overlapping lower-conf duplicate person (should NMS to 1)
    put_box(10, 100, 150, 180, 380, 0, 0.91)
    put_box(11, 104, 152, 182, 382, 0, 0.72)
    # 2. Truck + contained car (cab inside truck -> should suppress car!)
    put_box(50, 250, 120, 620, 460, 5, 0.85)
    put_box(51, 265, 220, 420, 430, 3, 0.88)  # cab override: conf_l(0.85) >= conf_s(0.88) - 0.15
    # 3. Standalone motorcycle
    put_box(200, 650, 260, 760, 440, 2, 0.79)
    # 4. Below-threshold noise
    put_box(300, 50, 50, 120, 180, 0, 0.12)

    # Golden Python reference (mirrors OnnxObjectDetector.__call__)
    pred = raw[0].T
    boxes_cxcywh = pred[:, :4]
    scores_all = pred[:, 4:]
    cls_ids = scores_all.argmax(axis=1)
    confs = scores_all[np.arange(len(cls_ids)), cls_ids]
    keep = confs >= 0.25
    boxes_cxcywh, confs, cls_ids = boxes_cxcywh[keep], confs[keep], cls_ids[keep]
    x1 = np.clip((boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0 - left) / r, 0.0, float(w0))
    y1 = np.clip((boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0 - top) / r, 0.0, float(h0))
    x2 = np.clip((boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0 - left) / r, 0.0, float(w0))
    y2 = np.clip((boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0 - top) / r, 0.0, float(h0))
    xyxy = np.stack([x1, y1, x2, y2], axis=1)

    dets = []
    for cid in np.unique(cls_ids):
        m = cls_ids == cid
        b_cls, c_cls = xyxy[m], confs[m]
        xywh_nms = np.column_stack(
            [b_cls[:, 0], b_cls[:, 1], b_cls[:, 2] - b_cls[:, 0], b_cls[:, 3] - b_cls[:, 1]]
        ).tolist()
        idxs = cv2.dnn.NMSBoxes(xywh_nms, c_cls.tolist(), 0.25, 0.45)
        for idx in np.asarray(idxs).reshape(-1):
            dets.append({"cls": names[int(cid)], "conf": float(c_cls[idx]), "box": [float(v) for v in b_cls[idx]]})
    ref_dets = suppress_contained_vehicles(dedupe_detections(dets, 0.55), 0.70, 0.60)

    gpu_dets = fw.yolo_decode_nms(
        arena, raw, w0, h0, conf_thr=0.25, nms_iou=0.45, dedupe_iou=0.55, min_box_w=0.0, min_box_h=0.0, max_objects=12
    )

    assert len(gpu_dets) == len(ref_dets) == 3
    for g, r_det in zip(gpu_dets, ref_dets):
        assert names[g["cls_id"]] == r_det["cls"]
        assert abs(g["conf"] - r_det["conf"]) < 1e-5
        for k, rv in zip(("x1", "y1", "x2", "y2"), r_det["box"]):
            assert abs(g[k] - rv) < 1e-3


# ---------------------------------------------------------------------------
# ROI RGBM + Geom: batched_roi_rgbm_geom parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("out_fp16", [False, True])
def test_roi_rgbm_geom_parity(arena, out_fp16: bool) -> None:
    h, w = 384, 384  # 1:1 with mask so water_mask sampling is exact
    yy, xx = np.meshgrid(np.linspace(0, 255, h), np.linspace(0, 255, w), indexing="ij")
    rgb = np.stack([xx, yy, 0.5 * (xx + yy)], axis=-1).astype(np.uint8)
    bgr = rgb[..., ::-1].copy()

    # Water mask: bottom half flooded (y >= 220)
    water_mask = np.zeros((384, 384), dtype=np.uint8)
    water_mask[220:, :] = 1

    boxes = np.array(
        [
            [80.0, 120.0, 160.0, 300.0, 0.90],   # standing in water (y2=300 > 220)
            [220.0, 40.0, 300.0, 180.0, 0.85],   # dry (y2=180 < 220)
        ],
        dtype=np.float32,
    )

    # Golden Python reference
    pil_img = Image.fromarray(rgb)
    ref_rois = []
    ref_geoms = []
    for i in range(len(boxes)):
        box = [float(v) for v in boxes[i, :4]]
        cbox = square_crop_box(box, (w, h), 0.35)
        assert cbox is not None
        ci = tuple(int(round(v)) for v in cbox)
        crop_pil = pil_img.crop(ci).resize((224, 224), Image.Resampling.BICUBIC)
        rgb_norm = _normalize_rgb(np.asarray(crop_pil, dtype=np.uint8))

        m_crop = water_mask[ci[1] : ci[3], ci[0] : ci[2]]
        m_img = ImageOps.fit(
            Image.fromarray((m_crop > 0).astype(np.uint8) * 255),
            (224, 224),
            method=Image.Resampling.NEAREST,
        )
        m_ch = (np.asarray(m_img, dtype=np.float32) / 255.0)[None, ...]
        ref_rois.append(np.concatenate([rgb_norm, m_ch], axis=0))

        bw = max(box[2] - box[0], 1.0)
        bh = max(box[3] - box[1], 1.0)
        wc = box_water_contact(box, water_mask)
        assert wc is not None
        bx0, by0, bx1, by1 = int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))
        bwr = float((water_mask[by0:by1, bx0:bx1] > 0).mean())
        ref_geoms.append([bw / bh, bh / h, wc, box[3] / h, bwr])

    ref_roi_arr = np.stack(ref_rois, axis=0)
    ref_geom_arr = np.asarray(ref_geoms, dtype=np.float32)

    gpu = fw.roi_rgbm_geom(arena, bgr, water_mask, boxes, is_bgr=True, out_fp16=out_fp16, use_bicubic=True)
    gpu_roi = gpu["roi_rgbm"]
    gpu_geom = gpu["geom"]

    assert gpu_roi.shape == (2, 4, 224, 224)
    assert gpu_geom.shape == (2, 5)

    # Exact 5D geometry parity (< 1e-4)
    assert float(np.max(np.abs(gpu_geom - ref_geom_arr))) < 1e-4

    # RGB channels (mean abs diff very small; PIL quantizes intermediate resized crop to uint8 whereas CUDA stays float)
    roi_f = gpu_roi.astype(np.float32)
    rgb_mae = float(np.mean(np.abs(roi_f[:, :3] - ref_roi_arr[:, :3])))
    assert rgb_mae < (1e-2 if out_fp16 else 5e-3), f"RGB MAE={rgb_mae}"
    # Mask channel binary accuracy >= 99%
    mask_acc = float(np.mean(roi_f[:, 3] == ref_roi_arr[:, 3]))
    assert mask_acc >= 0.99, f"mask_acc={mask_acc}"


# ---------------------------------------------------------------------------
# Analytical Depth Fusion: analytical_depth_fusion parity tests
# ---------------------------------------------------------------------------


def _py_reference_k6(
    probs: np.ndarray,
    boxes: np.ndarray,
    group_ids: np.ndarray,
    frame_w: int,
    frame_h: int,
    water_fraction: float | None,
) -> dict:
    cfg = load_config()
    tables = ObjectTables.from_json()
    scale = DepthScale.from_json()
    groups = tables.groups
    levels = tuple(cfg["quantile_levels"])
    ecfg = cfg["evidence"]

    raw_ev = []
    for i in range(len(group_ids)):
        grp = groups[int(group_ids[i])]
        mean_h, sd_h = tables.height_prior(grp)
        q = analytical_cm_quantiles(probs[i], mean_h, sd_h, levels, edges=tables.edges)[0]
        wc = float(boxes[i, 5]) if boxes.shape[1] >= 6 and boxes[i, 5] >= 0.0 else None
        raw_ev.append(
            {
                "group": grp,
                "cls": tables.raw["groups"][grp]["classes"][0],
                "box": [float(v) for v in boxes[i, :4]],
                "conf": float(boxes[i, 4]),
                "q_cm": [float(v) for v in q],
                "probs": np.asarray(probs[i], dtype=np.float64),
                "h_prior": (float(mean_h), float(sd_h)),
                "water_contact": wc,
            }
        )

    dummy_mask = np.ones((8, 8), dtype=np.uint8) if water_fraction is not None else None
    kept, dropped = filter_evidence(
        raw_ev,
        frame_w,
        frame_h,
        quantile_levels=levels,
        tables=tables,
        water_mask=dummy_mask,
        water_fraction=water_fraction,
        max_rel_width_80=float(ecfg["max_rel_width_80"]),
        margin=float(ecfg["truncation_margin_px"]),
        water_contact_min=float(ecfg["water_contact_min"]),
        min_mask_frac_for_contact=float(ecfg["min_mask_fraction_for_contact"]),
    )
    fused = fuse(kept, (frame_h, frame_w), cfg, tables=tables) if kept else None
    if fused is None:
        return {"valid": False, "n_evidence": 0, "n_dropped": len(dropped), "level_id": 0}
    return {
        "valid": True,
        "p10_cm": fused["interval_cm"][0],
        "p50_cm": fused["estimate_cm"],
        "p90_cm": fused["interval_cm"][1],
        "spread_cm": fused["spread_cm"],
        "level_id": scale.level_of_cm(fused["estimate_cm"]),
        "n_evidence": len(kept),
        "n_dropped": len(dropped),
    }


def _sharp_probs(rng: np.random.Generator, peak_bin: int) -> np.ndarray:
    logits = np.full(19, -8.0, dtype=np.float64)
    logits[peak_bin] = 3.5
    if peak_bin > 0:
        logits[peak_bin - 1] = 1.5
    if peak_bin < 18:
        logits[peak_bin + 1] = 1.5
    logits += rng.normal(0.0, 0.2, size=19)
    e = np.exp(logits - logits.max())
    return (e / e.sum()).astype(np.float32)


def test_depth_fusion_empty_n0(arena) -> None:
    empty_probs = np.zeros((0, 19), dtype=np.float32)
    empty_boxes = np.zeros((0, 6), dtype=np.float32)
    empty_grps = np.zeros((0,), dtype=np.int32)
    res = fw.depth_fusion(arena, empty_probs, empty_boxes, empty_grps, 640, 480, 0.2, True, False)
    assert res["valid"] is False
    assert res["n_evidence"] == 0
    assert res["level_id"] == 0


def test_depth_fusion_single_and_multi_object_parity(arena) -> None:
    rng = np.random.default_rng(123)
    probs = np.stack(
        [
            _sharp_probs(rng, 6),
            _sharp_probs(rng, 8),
            _sharp_probs(rng, 5),
            _sharp_probs(rng, 4),
            _sharp_probs(rng, 7),
            _sharp_probs(rng, 7),
        ],
        axis=0,
    )
    boxes = np.array(
        [
            [100.0, 120.0, 180.0, 360.0, 0.90, 0.45],
            [260.0, 180.0, 460.0, 340.0, 0.85, 0.60],
            [500.0, 220.0, 620.0, 380.0, 0.80, 0.50],
            [510.0, 150.0, 610.0, 360.0, 0.88, 0.40],
            [1.0, 100.0, 90.0, 300.0, 0.95, 0.80],
            [680.0, 140.0, 760.0, 310.0, 0.92, 0.01],
        ],
        dtype=np.float32,
    )
    group_ids = np.array([0, 1, 3, 0, 0, 1], dtype=np.int32)

    ref = _py_reference_k6(probs, boxes, group_ids, 800, 600, water_fraction=0.25)
    gpu = fw.depth_fusion(arena, probs, boxes, group_ids, 800, 600, 0.25, True, False)

    assert gpu["valid"] == ref["valid"] is True
    assert gpu["n_evidence"] == ref["n_evidence"] == 4
    assert gpu["n_dropped"] == ref["n_dropped"] == 2
    assert gpu["level_id"] == ref["level_id"]
    assert abs(gpu["p10_cm"] - ref["p10_cm"]) < 1e-3
    assert abs(gpu["p50_cm"] - ref["p50_cm"]) < 1e-3
    assert abs(gpu["p90_cm"] - ref["p90_cm"]) < 1e-3
    assert abs(gpu["spread_cm"] - ref["spread_cm"]) < 1e-3
    assert (gpu["obj_flags"][3] & 1) == 1


def test_depth_fusion_max_objects_n12_with_large_group(arena) -> None:
    rng = np.random.default_rng(999)
    n = 12
    probs = np.stack([_sharp_probs(rng, int(rng.integers(3, 14))) for _ in range(n)], axis=0)
    boxes = np.zeros((n, 6), dtype=np.float32)
    group_ids = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 3, 0], dtype=np.int32)
    for i in range(n):
        x1 = 40.0 + i * 75.0
        y1 = 100.0 + (i % 3) * 40.0
        boxes[i] = [x1, y1, x1 + 60.0, y1 + 160.0, float(rng.uniform(0.5, 0.95)), 0.55]

    ref = _py_reference_k6(probs, boxes, group_ids, 1280, 720, water_fraction=0.35)
    gpu = fw.depth_fusion(arena, probs, boxes, group_ids, 1280, 720, 0.35, True, False)

    assert gpu["valid"] == ref["valid"] is True
    assert gpu["n_evidence"] == ref["n_evidence"]
    assert gpu["level_id"] == ref["level_id"]
    assert abs(gpu["p10_cm"] - ref["p10_cm"]) < 2e-3
    assert abs(gpu["p50_cm"] - ref["p50_cm"]) < 2e-3
    assert abs(gpu["p90_cm"] - ref["p90_cm"]) < 2e-3


def test_depth_fusion_logits_mode_parity(arena) -> None:
    rng = np.random.default_rng(55)
    logits = rng.normal(-4.0, 0.5, size=(3, 19)).astype(np.float32)
    logits[0, 5] = 4.0
    logits[1, 9] = 4.5
    logits[2, 7] = 3.8
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)

    boxes = np.array(
        [
            [100.0, 120.0, 180.0, 320.0, 0.88, 0.5],
            [250.0, 150.0, 420.0, 340.0, 0.91, 0.7],
            [480.0, 180.0, 580.0, 360.0, 0.77, 0.6],
        ],
        dtype=np.float32,
    )
    group_ids = np.array([0, 1, 3], dtype=np.int32)

    ref = _py_reference_k6(probs, boxes, group_ids, 800, 600, water_fraction=0.2)
    gpu = fw.depth_fusion(arena, logits, boxes, group_ids, 800, 600, 0.2, True, True)

    assert gpu["valid"] is True
    assert abs(gpu["p50_cm"] - ref["p50_cm"]) < 1e-3
    assert abs(gpu["p10_cm"] - ref["p10_cm"]) < 1e-3
    assert abs(gpu["p90_cm"] - ref["p90_cm"]) < 1e-3
    assert gpu["level_id"] == ref["level_id"]
