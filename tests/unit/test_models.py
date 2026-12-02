"""Unit tests for ModelRegistry, SubmergenceNet v1/v2, WaterPresenceNet, and TrtOnnxSegmenter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from floodwatch.core.io import write_json
from floodwatch.models.registry import ModelNotFoundError, ModelRegistry
from floodwatch.models.submergence import (
    SubmergenceNet,
    cm_quantiles,
    expected_fraction,
    fraction_quantiles,
    interval_nll,
)
from floodwatch.models.trt_segmenter import TrtOnnxSegmenter, probability_map
from floodwatch.models.water_seg import WaterPresenceNet, water_presence_loss
from floodwatch.runtime.stages import resolve_scene_backend


class _StubSubBackbone(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(-2, -1)).repeat(1, 64)[:, :128]


class _StubWaterEncoder(nn.Module):
    embed_dim = 32

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape
        logits = x[:, :1, :, :].clone()
        pooled = torch.zeros((b, self.embed_dim), device=x.device, dtype=x.dtype)
        return logits, pooled


def test_model_registry_aliases_and_fail_fast(tmp_path):
    (tmp_path / "det_a.pt").write_bytes(b"weights")
    write_json(
        tmp_path / "manifest.json",
        {"models": {"det_a": {"file": "det_a.pt", "kind": "yolo_det"}, "missing": {"file": "none.pt", "kind": "yolo_cls"}}},
    )
    reg = ModelRegistry(root=tmp_path)
    assert reg.resolve_key("detector") == "det_a"
    assert reg.exists("detector")
    assert reg.sha256("detector") == reg.sha256("det_a")
    with pytest.raises(ModelNotFoundError):
        reg.require(["missing"])


def test_submergence_net_v1_and_v2_and_loss():
    backbone_v1 = (_StubSubBackbone(), nn.Identity(), nn.Identity())
    net_v1 = SubmergenceNet(backbone=backbone_v1, feat_dim=128, in_channels=3, use_geom=False)
    x = torch.randn(4, 3, 64, 64)
    g = torch.tensor([0, 1, 2, 3])
    logits = net_v1(x, g)
    assert logits.shape == (4, 19)
    assert "geom_mlp.0.weight" not in net_v1.state_dict()

    backbone_v2 = (_StubSubBackbone(), nn.Identity(), nn.Identity())
    net_v2 = SubmergenceNet(backbone=backbone_v2, feat_dim=128, in_channels=4, use_geom=True)
    x4 = torch.randn(4, 4, 64, 64)
    geom = torch.tensor([[0.5, 0.3, 0.8]] * 4)
    logits2 = net_v2(x4, g, geom=geom)
    assert logits2.shape == (4, 19)

    edges = torch.linspace(0.0, 1.0, 20)
    loss = interval_nll(logits2, torch.tensor([0.1, 0.2, 0.3, 0.4]), torch.tensor([0.2, 0.4, 0.5, 0.6]), edges, ordinal_weight=0.2, undercall_weight=0.3)
    assert float(loss.detach()) > 0.0

    probs = torch.softmax(logits2, dim=-1).detach().numpy()
    ef = expected_fraction(probs, edges.numpy())
    fq = fraction_quantiles(probs, (0.1, 0.5, 0.9), edges.numpy())
    cq = cm_quantiles(probs, 168.0, 9.0, (0.1, 0.5, 0.9), edges.numpy())
    assert ef.shape == (4,)
    assert fq.shape == (4, 3)
    assert np.all(cq[:, 0] <= cq[:, 1]) and np.all(cq[:, 1] <= cq[:, 2])


def test_water_presence_net_and_loss():
    net = WaterPresenceNet(encoder=_StubWaterEncoder(), embed_dim=32)
    x = torch.randn(2, 3, 64, 64)
    wl, pl = net(x)
    assert wl.shape == (2, 1, 64, 64)
    assert pl.shape == (2,)
    mt = torch.zeros(2, 1, 64, 64)
    mt[0, 0, 32:, :] = 1.0
    pt = torch.tensor([1.0, 0.0])
    loss, parts = water_presence_loss(wl, pl, mt, pt)
    assert float(loss.detach()) > 0.0
    assert "seg_loss" in parts and "presence_loss" in parts


def test_trt_segmenter_bgr_contract_and_probability_map():
    # Create image with pure red top half (RGB=[255,0,0] -> BGR=[0,0,255]) and blue bottom half (RGB=[0,0,255] -> BGR=[255,0,0]).
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[:50, :, 0] = 255
    arr[50:, :, 2] = 255
    im = Image.fromarray(arr, mode="RGB")

    captured: list[np.ndarray] = []

    def fake_infer(batch: np.ndarray) -> np.ndarray:
        captured.append(batch)
        # Water where B channel (index 0 in BGR) > 0.5.
        return (batch[:, :, :, 0:1] > 0.5).astype(np.float32)

    seg = TrtOnnxSegmenter(None, None, predict_fn=fake_infer)
    out = seg.predict(im)
    assert captured[0].shape == (1, 384, 512, 3)
    assert captured[0][0, 10, 10, 2] > 0.9  # red in RGB -> channel 2 in BGR
    assert captured[0][0, 300, 10, 0] > 0.9  # blue in RGB -> channel 0 in BGR
    assert abs(out["fraction"] - 0.5) < 0.05

    p2 = probability_map(np.array([[[[2.0, -2.0]]]], dtype=np.float32).transpose(0, 3, 1, 2))
    assert p2.shape == (1, 1) and float(p2[0, 0]) < 0.1


def test_v2_unified_detector_keeps_all_6_classes_and_auto_selects_segformer(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from floodwatch.runtime import stages as stages_mod

    class _FakeBoxes:
        def __init__(self):
            self.cls = torch.tensor([0.0, 2.0, 5.0])
            self.conf = torch.tensor([0.9, 0.85, 0.88])
            self.xyxy = torch.tensor([[10.0, 10.0, 60.0, 140.0], [100.0, 80.0, 180.0, 160.0], [200.0, 50.0, 360.0, 220.0]])

    class _FakeYolo:
        names = {0: "person", 1: "bicycle", 2: "motorcycle", 3: "car", 4: "bus", 5: "truck"}

        def predict(self, *args, **kwargs):
            return [SimpleNamespace(boxes=_FakeBoxes(), names=self.names)]

    for fname in ("water_presence.pt", "detector.pt", "submergence.pt"):
        (tmp_path / fname).write_bytes(b"stub")
    write_json(
        tmp_path / "manifest.json",
        {
            "version": 2,
            "models": {
                "water_presence": {"file": "water_presence.pt", "kind": "segformer_multitask"},
                "detector": {"file": "detector.pt", "kind": "yolo_det"},
                "submergence": {"file": "submergence.pt", "kind": "torch_submergence"},
            },
        },
    )

    reg = ModelRegistry(root=tmp_path)
    monkeypatch.setattr(reg, "load_yolo", lambda name: _FakeYolo())
    cfg = {
        "detector": {
            "conf": 0.25,
            "detector_classes": ["person", "bicycle", "car", "bus"],
            "aux_classes": ["motorcycle", "truck"],
            "use_aux_detector": True,
        },
        "evidence": {},
    }
    det = stages_mod.ObjectDetector(reg, "cpu", cfg)
    assert det.aux is None
    assert set(det.all_classes) == {"person", "bicycle", "motorcycle", "car", "bus", "truck"}
    preds = det(Image.new("RGB", (400, 300)))
    assert {d["cls"] for d in preds} == {"person", "motorcycle", "truck"}

    # Auto-select segformer_multitask when water_presence exists and scene_config is None.
    monkeypatch.setattr(stages_mod, "HeadRunner", lambda path, dev: SimpleNamespace(ckpt=path, config={}, in_channels=3))
    monkeypatch.setattr(stages_mod, "MultiTaskWaterPresenceStage", lambda ckpt, dev: SimpleNamespace(ckpt=ckpt))
    loaded = stages_mod.load_stages(device="cpu", cfg=cfg, registry=reg, scene_config=None)
    assert loaded.versions["water_presence"]["path"].endswith("water_presence.pt")
    assert getattr(loaded.scene, "ckpt", None) == tmp_path / "water_presence.pt"


def test_onnx_registry_and_stage_runners(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from floodwatch.runtime import onnx_stages
    from floodwatch.runtime import stages as stages_mod

    for fname in ("water_presence.pt", "water_presence.onnx", "detector.pt", "detector.onnx", "submergence.pt", "submergence.onnx"):
        (tmp_path / fname).write_bytes(b"stub")
    write_json(
        tmp_path / "manifest.json",
        {
            "version": 2,
            "models": {
                "water_presence": {"file": "water_presence.pt", "kind": "segformer_multitask", "onnx": "water_presence.onnx"},
                "detector": {"file": "detector.pt", "kind": "yolo_det", "onnx": "detector.onnx"},
                "submergence": {"file": "submergence.pt", "kind": "torch_submergence", "onnx": "submergence.onnx"},
            },
        },
    )
    reg = ModelRegistry(root=tmp_path)
    assert reg.onnx_path("water_presence") == tmp_path / "water_presence.onnx"
    assert reg.onnx_path("detector") == tmp_path / "detector.onnx"
    assert reg.onnx_path("submergence") == tmp_path / "submergence.onnx"

    class _FakeSess:
        def __init__(self, kind: str):
            self.kind = kind

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={"names": "{0: 'person', 2: 'motorcycle', 5: 'truck'}"})

        def get_inputs(self):
            if self.kind == "water":
                return [SimpleNamespace(name="images", shape=["batch", 3, 64, 64])]
            if self.kind == "det":
                return [SimpleNamespace(name="images", shape=[1, 3, 64, 64])]
            return [
                SimpleNamespace(name="crops", shape=["batch", 3, 32, 32]),
                SimpleNamespace(name="groups", shape=["batch"]),
                SimpleNamespace(name="geom", shape=["batch", 3]),
            ]

        def get_outputs(self):
            return [SimpleNamespace(shape=["batch", 19])]

        def run(self, _outs, feed):
            if self.kind == "water":
                wl = np.full((1, 1, 64, 64), 2.0, dtype=np.float32)
                pl = np.array([3.0], dtype=np.float32)
                return [wl, pl]
            if self.kind == "det":
                out = np.zeros((1, 10, 4), dtype=np.float32)
                out[0, :4, 0] = [32.0, 32.0, 20.0, 40.0]
                out[0, 6, 0] = 0.9  # class 2 -> motorcycle
                return [out]
            b = feed["crops"].shape[0]
            return [np.zeros((b, 19), dtype=np.float32)]

    def _fake_ort_session(path, device):
        name = Path(path).name
        if "water" in name:
            return _FakeSess("water"), "onnxruntime-cpu"
        if "detector" in name:
            return _FakeSess("det"), "onnxruntime-cpu"
        return _FakeSess("sub"), "onnxruntime-cpu"

    monkeypatch.setattr(onnx_stages, "_ort_session", _fake_ort_session)
    cfg = {
        "detector": {"conf": 0.25, "detector_classes": ["person", "bicycle", "car", "bus"], "aux_classes": ["motorcycle", "truck"]},
        "evidence": {},
        "version": 2,
    }
    loaded = stages_mod.load_stages(device="cpu", cfg=cfg, registry=reg, runtime_backend="onnx")
    assert loaded.versions["runtime_backend"] == "onnx"
    assert loaded.versions["water_presence"]["backend"] == "onnxruntime-cpu"
    assert loaded.versions["detector"]["backend"] == "onnxruntime-cpu"
    assert loaded.versions["submergence_head"]["backend"] == "onnxruntime-cpu"

    im = Image.new("RGB", (64, 64))
    sc = loaded.scene(im)
    assert sc["presence"] > 0.9 and sc["water_fraction"] == 1.0
    dets = loaded.detector(im)
    assert len(dets) == 1 and dets[0]["cls"] == "motorcycle"
    probs = loaded.head([im], ["person"], geom_features=[[0.5, 0.3, 0.8]])
    assert probs.shape == (1, 19) and abs(float(probs.sum()) - 1.0) < 1e-5

    from floodwatch.runtime import flood_rule
    from floodwatch.runtime.analyzer import FloodAnalyzer

    assert flood_rule.default_rule_path(loaded.versions, Path("configs")).name == "flood_rule_v2.json"
    assert flood_rule.default_rule_path({}, Path("configs")).name == "flood_rule.json"
    an_auto = FloodAnalyzer(lambda _im: {"presence": 0.5, "water_fraction": 0.2, "water_mask": None}, lambda _im: [], lambda *_a, **_kw: np.zeros((0, 19)), versions=loaded.versions)
    assert an_auto.rule["kind"] == "logistic"

    # Verify custom manifest & build_registry(hybrid=True) resolution.
    write_json(
        tmp_path / "manifest_hybrid.json",
        {
            "version": "hybrid",
            "models": {
                "water_presence": {"file": "water_presence.pt", "kind": "segformer_multitask"},
                "detector": {"file": "detector.pt", "kind": "yolo_det"},
                "submergence": {"file": "submergence.pt", "kind": "torch_submergence", "onnx": "submergence.onnx"},
            },
        },
    )
    hreg = stages_mod.build_registry(tmp_path, hybrid=True)
    assert hreg.onnx_path("submergence") == tmp_path / "submergence.onnx"

    # Verify engine_path resolution & runtime_backend='trt' via injected TrtEngineSession.
    for eng_name in ("water_presence_fp16.engine", "detector_fp16.engine", "submergence_fp16.engine"):
        (tmp_path / eng_name).write_bytes(b"engine")
    assert reg.engine_path("water_presence") == tmp_path / "water_presence_fp16.engine"
    assert reg.engine_path("detector") == tmp_path / "detector_fp16.engine"
    assert reg.engine_path("submergence") == tmp_path / "submergence_fp16.engine"

    from floodwatch.runtime import trt_stages

    monkeypatch.setattr(trt_stages, "TrtEngineSession", lambda eng, dev, onnx_path=None: _fake_ort_session(onnx_path or eng, dev)[0])
    trt_loaded = stages_mod.load_stages(device="cuda:0", cfg=cfg, registry=reg, runtime_backend="trt")
    assert trt_loaded.versions["runtime_backend"] == "trt"
    assert trt_loaded.versions["water_presence"]["backend"] == "tensorrt_fp16"
    assert trt_loaded.versions["detector"]["backend"] == "tensorrt_fp16"
    assert trt_loaded.versions["submergence_head"]["backend"] == "tensorrt_fp16"


def test_v2_supports_odu_scene_segmenter_and_trt_cache_rebuild(tmp_path, monkeypatch):
    from floodwatch.models import trt_segmenter as ts_mod
    from floodwatch.runtime import stages as stages_mod

    wrapper = stages_mod._PresenceWithSegmenterStage(
        lambda _im: {"presence": 0.85, "water_fraction": 0.1},
        type("Seg", (), {"predict": staticmethod(lambda _im: {"fraction": 0.33, "mask": np.ones((4, 4), dtype=np.uint8), "backend": "tensorrt"})})(),
        water_model="odu_test",
    )
    out = wrapper(Image.new("RGB", (8, 8)))
    assert out["presence"] == 0.85 and out["water_fraction"] == 0.33 and out["water_backend"] == "tensorrt"

    eng = tmp_path / "odu_old.engine"
    eng.write_bytes(b"old")
    onx = tmp_path / "odu.onnx"
    onx.write_bytes(b"onnx")
    monkeypatch.setattr(ts_mod.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))

    class _FakeTRT:
        __version__ = "10.99.0"

    import sys

    monkeypatch.setitem(sys.modules, "tensorrt", _FakeTRT)

    def fake_backend(path, dev):
        if Path(path) == eng:
            raise RuntimeError("incompatible engine")
        return type("FakeBE", (), {"name": "tensorrt", "infer": lambda _s, b: np.zeros((1, 384, 512, 1), dtype=np.float32)})()

    monkeypatch.setattr(ts_mod, "_TensorRTBackend", fake_backend)
    from floodwatch.runtime import trt_stages

    built: list[Path] = []
    monkeypatch.setattr(
        trt_stages,
        "build_trt_engine",
        lambda src, dst, **_kw: (Path(dst).write_bytes(b"rebuilt"), built.append(Path(dst)))[1],
    )
    seg1 = ts_mod.TrtOnnxSegmenter(eng, onnx_path=onx, device=0)
    assert seg1.backend == "tensorrt" and len(built) == 1
    assert "rebuilt_from_onnx" in seg1.backend_detail
    # Second init should load rebuilt cache immediately without triggering rebuild or trying old incompatible engine.
    seg2 = ts_mod.TrtOnnxSegmenter(eng, onnx_path=onx, device=0)
    assert seg2.backend == "tensorrt" and len(built) == 1


def test_resolve_scene_backend_v1_and_v2(tmp_path):
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    write_json(
        v1_dir / "manifest.json",
        {
            "models": {
                "presence": {"file": "presence.pt", "kind": "yolo_cls"},
                "water": {"file": "water.pt", "kind": "yolo_sem"},
            }
        },
    )
    write_json(
        v2_dir / "manifest.json",
        {"models": {"water_presence": {"file": "water_presence.pt", "kind": "segformer_multitask"}}},
    )
    reg_v1 = ModelRegistry(root=v1_dir)
    reg_v2 = ModelRegistry(root=v2_dir)
    assert resolve_scene_backend(reg_v1) == "yolo"
    assert resolve_scene_backend(reg_v2) == "segformer_multitask"
    assert resolve_scene_backend(reg_v2, {"backend": "trt_onnx"}) == "trt_onnx"
    assert resolve_scene_backend(reg_v2, {"name": "cam", "prefer_scene": False}) == "segformer_multitask"
