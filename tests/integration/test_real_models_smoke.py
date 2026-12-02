"""Real-checkpoint compatibility & regression tests (skipped unless models exist)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from floodwatch.config.paths import get_paths, resolve_asset
from floodwatch.models.registry import ModelRegistry
from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.fusion import load_config
from floodwatch.runtime.stages import load_stages
from floodwatch.schema.record import validate


def _require_models():
    paths = get_paths()
    reg = ModelRegistry(root=paths.models)
    try:
        reg.require(["presence", "water", "detector", "aux_detector", "submergence"])
    except Exception as exc:
        pytest.skip(f"real models unavailable ({exc})")
    return paths, reg


@pytest.mark.needs_models
def test_real_checkpoints_load_and_run():
    paths, reg = _require_models()
    cfg = load_config()
    stages = load_stages(device="cpu", cfg=cfg, registry=reg, paths=paths)
    analyzer = FloodAnalyzer(stages.scene, stages.detector, stages.head, fusion_cfg=cfg, versions=stages.versions)

    rng = np.random.default_rng(7)
    im = Image.fromarray(rng.integers(40, 200, size=(384, 512, 3), dtype=np.uint8), mode="RGB")
    res = analyzer.analyze(im, name="synthetic_probe.jpg")
    validate(res.record)

    # Verify ODU external ONNX/TRT scene loads & validates Schema 3.0 too.
    sc_path = paths.configs / "scene" / "odu_1.json"
    if sc_path.is_file() and (reg.exists("odu_water_onnx") or reg.exists("odu_water")):
        sc_cfg = json.loads(sc_path.read_text(encoding="utf-8"))
        odu_stages = load_stages(device="cpu", cfg=cfg, registry=reg, scene_config=sc_cfg, paths=paths)
        odu_analyzer = FloodAnalyzer(
            odu_stages.scene,
            odu_stages.detector,
            odu_stages.head,
            fusion_cfg=cfg,
            versions=odu_stages.versions,
            scene_calibration=odu_stages.scene_calibration,
            prefer_scene=odu_stages.prefer_scene,
            references=odu_stages.references,
            threshold_map=odu_stages.threshold_map,
        )
        res_odu = odu_analyzer.analyze(im, name="odu_probe.png")
        validate(res_odu.record)


@pytest.mark.needs_models
def test_real_images_vd06_vd19_vd20_fixes():
    paths, reg = _require_models()
    raw = paths.raw
    if not raw.is_dir():
        pytest.skip(f"raw data dir not found: {raw}")

    targets = {
        "vd06": raw / "UrbanFloodImageDataset" / "Sazara" / "image" / "image_11.jpg",
        "vd19": raw / "FloodDET" / "test" / "Flood_1479.jpg",
        "vd20": raw / "FloodDET" / "test" / "Flood_6934.jpg",
    }
    if not all(p.is_file() for p in targets.values()):
        pytest.skip("one or more target test images missing from FLOODWATCH_DATA")

    cfg = load_config()
    stages = load_stages(cfg=cfg, registry=reg, paths=paths)
    analyzer = FloodAnalyzer(stages.scene, stages.detector, stages.head, fusion_cfg=cfg, versions=stages.versions)

    # vd06: previously ABSTAIN -> now produces depth from bicycle (~24-35 cm)
    r06 = analyzer.analyze(Image.open(resolve_asset(targets["vd06"], paths)), name="image_11.jpg").record
    validate(r06)
    assert r06["abstain"] is None and r06["depth"] is not None
    assert 15.0 <= r06["depth"]["estimate_cm"] <= 45.0

    # vd19: previously kept false 'car 14cm' truck-cab box -> cab box suppressed & not dragged down to 7 cm!
    r19 = analyzer.analyze(Image.open(resolve_asset(targets["vd19"], paths)), name="Flood_1479.jpg").record
    validate(r19)
    assert r19["abstain"] is None and r19["depth"] is not None
    assert not any(ev["cls"] == "car" for ev in r19["evidence"])
    assert r19["depth"]["estimate_cm"] >= 20.0

    # vd20: previously ABSTAIN -> now recovers ~80 cm (b3) matching L06 (63-84 cm)!
    r20 = analyzer.analyze(Image.open(resolve_asset(targets["vd20"], paths)), name="Flood_6934.jpg").record
    validate(r20)
    assert r20["abstain"] is None and r20["depth"] is not None
    assert 60.0 <= r20["depth"]["estimate_cm"] <= 95.0
    assert r20["level"] is not None and r20["level"]["name"] == "b3"


@pytest.mark.needs_models
def test_v2_edge_checkpoints_load_and_run():
    paths = get_paths()
    v2_root = paths.models if ModelRegistry(root=paths.models).exists("water_presence") else (paths.models / "models_v2_edge")
    reg = ModelRegistry(root=v2_root)
    try:
        reg.require(["water_presence", "detector", "submergence"])
    except Exception as exc:
        pytest.skip(f"v2 models unavailable ({exc})")

    cfg = load_config()
    stages = load_stages(device="cpu", cfg=cfg, registry=reg, paths=paths)
    assert stages.detector.aux is None
    assert set(stages.detector.all_classes) == {"person", "bicycle", "motorcycle", "car", "bus", "truck"}
    assert "water_presence" in stages.versions
    analyzer = FloodAnalyzer(stages.scene, stages.detector, stages.head, fusion_cfg=cfg, versions=stages.versions)

    rng = np.random.default_rng(7)
    im = Image.fromarray(rng.integers(40, 200, size=(384, 512, 3), dtype=np.uint8), mode="RGB")
    res = analyzer.analyze(im, name="v2_synthetic_probe.jpg")
    validate(res.record)
    assert res.timings["total_ms"] > 0.0

    # Also verify v2 ONNX Runtime end-to-end loading & inference.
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
def test_hybrid_pipeline_v1_scene_and_v2_submergence():
    paths, _ = _require_models()
    if not (paths.models / "manifest_hybrid.json").is_file() or not (paths.models / "models_v2_edge" / "submergence.pt").is_file():
        pytest.skip("hybrid manifest or v2 submergence missing")

    raw = paths.raw
    targets = {
        "vd19": raw / "FloodDET" / "test" / "Flood_1479.jpg",
        "vd21": raw / "AlleyFloodNet" / "flood_test_" / "flooded" / "0f569675-81fe-4a2b-a287-d2bd795d43ba.jpg",
    }
    if not all(p.is_file() for p in targets.values()):
        pytest.skip("hybrid target images missing")

    import torch

    cfg = load_config()
    rt = "trt" if (torch.cuda.is_available() and (paths.models / "models_v2_edge" / "submergence_fp16.engine").is_file()) else "pytorch"
    stages = load_stages(device="cuda:0" if torch.cuda.is_available() else "cpu", cfg=cfg, paths=paths, runtime_backend=rt, hybrid=True)
    analyzer = FloodAnalyzer(stages.scene, stages.detector, stages.head, fusion_cfg=cfg, versions=stages.versions)

    r19 = analyzer.analyze(Image.open(targets["vd19"]), name="Flood_1479.jpg").record
    validate(r19)
    assert r19["depth"] is not None
    assert not any(ev["cls"] == "car" for ev in r19["evidence"])
    assert any(ev["cls"] == "truck" for ev in r19["evidence"])

    r21 = analyzer.analyze(Image.open(targets["vd21"]), name="vd21.jpg").record
    validate(r21)
    assert r21["flood"]["is_flooded"] is True and r21["depth"] is not None
