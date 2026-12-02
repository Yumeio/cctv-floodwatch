"""Real-checkpoint v2 compatibility & regression tests (skipped unless v2 models exist)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from floodwatch.config.paths import get_paths, resolve_asset
from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.fusion import load_config
from floodwatch.runtime.stages import build_registry, load_stages
from floodwatch.schema.record import validate


def _require_v2_models():
    paths = get_paths()
    reg = build_registry(paths=paths)
    try:
        reg.require(["water_presence", "detector", "submergence"])
    except Exception as exc:
        pytest.skip(f"v2 models unavailable ({exc})")
    return paths, reg


@pytest.mark.needs_models
def test_v2_edge_checkpoints_load_and_run():
    paths, reg = _require_v2_models()
    cfg = load_config()
    stages = load_stages(device="cpu", cfg=cfg, registry=reg, paths=paths)
    assert set(stages.detector.all_classes) >= {"person", "bicycle", "motorcycle", "car", "bus", "truck"}
    assert "water_presence" in stages.versions
    analyzer = FloodAnalyzer(stages.scene, stages.detector, stages.head, fusion_cfg=cfg, versions=stages.versions)

    rng = np.random.default_rng(7)
    im = Image.fromarray(rng.integers(40, 200, size=(384, 512, 3), dtype=np.uint8), mode="RGB")
    res = analyzer.analyze(im, name="v2_synthetic_probe.jpg")
    validate(res.record)
    assert res.timings["total_ms"] > 0.0

    # Also verify v2 ONNX Runtime end-to-end loading & inference.
    if reg.onnx_path("water_presence") is not None:
        onnx_stages = load_stages(device="cpu", cfg=cfg, registry=reg, paths=paths, runtime_backend="onnx")
        onnx_analyzer = FloodAnalyzer(
            onnx_stages.scene,
            onnx_stages.detector,
            onnx_stages.head,
            fusion_cfg=cfg,
            versions=onnx_stages.versions,
        )
        res_onnx = onnx_analyzer.analyze(im, name="v2_onnx_probe.jpg")
        validate(res_onnx.record)
        assert res_onnx.timings["total_ms"] > 0.0

    # Verify v2 native TensorRT FP16 engine loading & inference when CUDA + engines are available.
    import torch

    if torch.cuda.is_available() and reg.engine_path("water_presence") is not None:
        trt_stages = load_stages(device="cuda:0", cfg=cfg, registry=reg, paths=paths, runtime_backend="trt")
        trt_analyzer = FloodAnalyzer(
            trt_stages.scene,
            trt_stages.detector,
            trt_stages.head,
            fusion_cfg=cfg,
            versions=trt_stages.versions,
        )
        res_trt = trt_analyzer.analyze(im, name="v2_trt_probe.jpg")
        validate(res_trt.record)
        assert res_trt.timings["total_ms"] > 0.0


@pytest.mark.needs_models
def test_v2_real_images_flooded_and_early_exit_dry():
    paths, reg = _require_v2_models()
    raw = paths.raw
    if not raw.is_dir():
        pytest.skip(f"raw data dir not found: {raw}")

    targets = {
        "vd19": raw / "FloodDET" / "test" / "Flood_1479.jpg",
        "vd20": raw / "FloodDET" / "test" / "Flood_6934.jpg",
    }
    if not all(p.is_file() for p in targets.values()):
        pytest.skip("target test images missing from FLOODWATCH_DATA")

    cfg = load_config()
    stages = load_stages(cfg=cfg, registry=reg, paths=paths)
    analyzer = FloodAnalyzer(stages.scene, stages.detector, stages.head, fusion_cfg=cfg, versions=stages.versions)

    r19 = analyzer.analyze(Image.open(resolve_asset(targets["vd19"], paths)), name="Flood_1479.jpg")
    validate(r19.record)
    assert r19.early_exit is False
    assert r19.record["flood"]["is_flooded"] is True
    assert r19.record["depth"] is not None
    assert r19.record["depth"]["estimate_cm"] >= 15.0

    r20 = analyzer.analyze(Image.open(resolve_asset(targets["vd20"], paths)), name="Flood_6934.jpg")
    validate(r20.record)
    assert r20.early_exit is False
    assert r20.record["flood"]["is_flooded"] is True
    assert r20.record["depth"] is not None
    assert r20.record["depth"]["estimate_cm"] >= 50.0

    # Verify early-exit gating triggers on real dry non-flooded AlleyFloodNet frames.
    dry_dir = raw / "AlleyFloodNet" / "flood_test_" / "non_flooded"
    if dry_dir.is_dir():
        dry_imgs = sorted(dry_dir.glob("*.jpg"))[:10]
        if dry_imgs:
            ee_hits = 0
            for dp in dry_imgs:
                res_d = analyzer.analyze(Image.open(dp), name=dp.name)
                validate(res_d.record)
                ee_hits += int(res_d.early_exit)
            assert ee_hits >= 1
