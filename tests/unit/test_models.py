"""Unit tests for v1 ModelRegistry, SubmergenceNet, WaterPresenceNet, ONNX/TRT runners, and load_stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from floodwatch.core.io import write_json
from floodwatch.domain.tables import ObjectTables
from floodwatch.models.registry import ModelNotFoundError, ModelRegistry
from floodwatch.models.submergence import (
    SubmergenceNet,
    cm_quantiles,
    expected_fraction,
    fraction_quantiles,
    interval_nll,
)
from floodwatch.models.water_seg import WaterPresenceNet, water_presence_loss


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


def test_model_registry_canonical_v1_and_fail_fast(tmp_path):
    (tmp_path / "detector.pt").write_bytes(b"weights")
    write_json(
        tmp_path / "manifest.json",
        {
            "version": 1,
            "models": {
                "detector": {"file": "detector.pt", "kind": "yolo_det"},
                "missing": {"file": "none.pt", "kind": "segformer_multitask"},
            },
        },
    )
    reg = ModelRegistry(root=tmp_path)
    assert reg.resolve_key("detector") == "detector"
    assert reg.exists("detector")
    assert len(reg.sha256("detector")) == 64
    with pytest.raises(KeyError):
        reg.resolve_key("det_a")
    with pytest.raises(ModelNotFoundError):
        reg.require(["missing"])


def test_submergence_net_v2_dynamic_groups_and_loss():
    backbone_rgb = (_StubSubBackbone(), nn.Identity(), nn.Identity())
    net_rgb = SubmergenceNet(backbone=backbone_rgb, feat_dim=128, in_channels=3, use_geom=False)
    x = torch.randn(4, 3, 64, 64)
    g = torch.tensor([0, 1, 2, 3])
    logits = net_rgb(x, g)
    assert logits.shape == (4, 19)
    assert "geom_mlp.0.weight" not in net_rgb.state_dict()

    # Dynamic 5-group SubmergenceNet with 4-ch RGBM + 5-dim geom.
    backbone_rgbm = (_StubSubBackbone(), nn.Identity(), nn.Identity())
    net_rgbm = SubmergenceNet(
        backbone=backbone_rgbm,
        feat_dim=128,
        num_groups=5,
        in_channels=4,
        use_geom=True,
        geom_dim=5,
    )
    x4 = torch.randn(4, 4, 64, 64)
    g5 = torch.tensor([0, 1, 2, 4])
    geom = torch.tensor([[0.5, 0.3, 0.8, 0.75, 0.6]] * 4)
    logits2 = net_rgbm(x4, g5, geom=geom)
    assert logits2.shape == (4, 19)

    with pytest.raises(ValueError, match="yolo_cls"):
        SubmergenceNet(backbone_name="yolo_cls", pretrained_backbone=False)

    edges = torch.linspace(0.0, 1.0, 20)
    loss = interval_nll(
        logits2,
        torch.tensor([0.1, 0.2, 0.3, 0.4]),
        torch.tensor([0.2, 0.4, 0.5, 0.6]),
        edges,
        ordinal_weight=0.2,
        undercall_weight=0.3,
    )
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


def test_v2_unified_detector_and_load_stages(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from floodwatch.runtime import stages as stages_mod

    class _FakeBoxes:
        def __init__(self):
            self.cls = torch.tensor([0.0, 2.0, 5.0])
            self.conf = torch.tensor([0.9, 0.85, 0.88])
            self.xyxy = torch.tensor(
                [[10.0, 10.0, 60.0, 140.0], [100.0, 80.0, 180.0, 160.0], [200.0, 50.0, 360.0, 220.0]]
            )

    class _FakeYolo:
        names = {0: "person", 1: "bicycle", 2: "motorcycle", 3: "car", 4: "bus", 5: "truck"}

        def predict(self, *args, **kwargs):
            return [SimpleNamespace(boxes=_FakeBoxes(), names=self.names)]

    for fname in ("water_presence.pt", "detector.pt", "submergence.pt"):
        (tmp_path / fname).write_bytes(b"stub")
    write_json(
        tmp_path / "manifest.json",
        {
            "version": 1,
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
            "detector_classes": ["person", "bicycle", "motorcycle", "car", "van_pickup", "bus", "truck", "tricycle"],
        },
        "evidence": {},
    }
    det = stages_mod.ObjectDetector(reg, "cpu", cfg)
    assert set(det.all_classes) == {"person", "bicycle", "motorcycle", "car", "bus", "truck"}
    preds = det(Image.new("RGB", (400, 300)))
    assert {d["cls"] for d in preds} == {"person", "motorcycle", "truck"}

    monkeypatch.setattr(
        stages_mod,
        "HeadRunner",
        lambda path, dev, tables=None: SimpleNamespace(ckpt=path, config={}, in_channels=4),
    )
    monkeypatch.setattr(stages_mod, "MultiTaskWaterPresenceStage", lambda ckpt, dev: SimpleNamespace(ckpt=ckpt))
    loaded = stages_mod.load_stages(device="cpu", cfg=cfg, registry=reg, scene_config=None)
    assert loaded.versions["water_presence"]["path"].endswith("water_presence.pt")
    assert loaded.versions["submergence_head"]["channels"] == "rgbm"
    assert getattr(loaded.scene, "ckpt", None) == tmp_path / "water_presence.pt"


def test_onnx_and_trt_stage_runners_and_group_validation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from floodwatch.runtime import flood_rule, onnx_stages, trt_stages
    from floodwatch.runtime import stages as stages_mod
    from floodwatch.runtime.analyzer import FloodAnalyzer

    for fname in (
        "water_presence.pt",
        "water_presence.onnx",
        "detector.pt",
        "detector.onnx",
        "submergence.pt",
        "submergence.onnx",
    ):
        (tmp_path / fname).write_bytes(b"stub")
    write_json(
        tmp_path / "manifest.json",
        {
            "version": 1,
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
        def __init__(self, kind: str, meta_extra: dict[str, str] | None = None):
            self.kind = kind
            self.meta_extra = meta_extra or {}

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_modelmeta(self):
            meta = {"names": "{0: 'person', 2: 'motorcycle', 5: 'truck'}"}
            meta.update(self.meta_extra)
            return SimpleNamespace(custom_metadata_map=meta)

        def get_inputs(self):
            if self.kind == "water":
                return [SimpleNamespace(name="images", shape=[1, 3, 64, 64])]
            if self.kind == "det":
                return [SimpleNamespace(name="images", shape=[1, 3, 64, 64])]
            return [
                SimpleNamespace(name="crops", shape=["batch", 4, 32, 32]),
                SimpleNamespace(name="groups", shape=["batch"]),
                SimpleNamespace(name="geom", shape=["batch", 5]),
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
        "detector": {"conf": 0.25, "detector_classes": ["person", "bicycle", "motorcycle", "car", "bus", "truck"]},
        "evidence": {},
        "version": 1,
    }
    loaded = stages_mod.load_stages(device="cpu", cfg=cfg, registry=reg, runtime_backend="onnx")
    assert loaded.versions["runtime_backend"] == "onnx"
    assert loaded.versions["water_presence"]["backend"] == "onnxruntime-cpu"
    assert loaded.versions["detector"]["backend"] == "onnxruntime-cpu"
    assert loaded.versions["submergence_head"]["backend"] == "onnxruntime-cpu"
    assert loaded.versions["submergence_head"]["channels"] == "rgbm"

    im = Image.new("RGB", (64, 64))
    sc = loaded.scene(im)
    assert sc["presence"] > 0.9 and sc["water_fraction"] == 1.0
    dets = loaded.detector(im)
    assert len(dets) == 1 and dets[0]["cls"] == "motorcycle"
    probs = loaded.head([im], ["person"], geom_features=[[0.5, 0.3, 0.8, 0.7, 0.5]])
    assert probs.shape == (1, 19) and abs(float(probs.sum()) - 1.0) < 1e-5

    # Single canonical flood_rule.json for v1.
    assert flood_rule.default_rule_path(loaded.versions, Path("configs")).name == "flood_rule.json"
    an_auto = FloodAnalyzer(
        lambda _im: {"presence": 0.5, "water_fraction": 0.2, "water_mask": None},
        lambda _im: [],
        lambda *_a, **_kw: np.zeros((0, 19)),
        versions=loaded.versions,
    )
    assert an_auto.rule["kind"] == "logistic"

    # ONNX group metadata mismatch against ObjectTables raises ValueError.
    with pytest.raises(ValueError, match="do not match object_tables.json groups"):
        onnx_stages.OnnxSubmergenceHead(
            tmp_path / "submergence.onnx",
            session=_FakeSess("sub", meta_extra={"groups": '["person", "car"]'}),
            tables=ObjectTables.from_json(),
        )

    # Verify engine_path resolution & runtime_backend='trt' via injected TrtEngineSession.
    for eng_name in ("water_presence_fp16.engine", "detector_fp16.engine", "submergence_fp16.engine"):
        (tmp_path / eng_name).write_bytes(b"engine")
    assert reg.engine_path("water_presence") == tmp_path / "water_presence_fp16.engine"
    assert reg.engine_path("detector") == tmp_path / "detector_fp16.engine"
    assert reg.engine_path("submergence") == tmp_path / "submergence_fp16.engine"

    monkeypatch.setattr(
        trt_stages,
        "TrtEngineSession",
        lambda eng, dev, onnx_path=None: _fake_ort_session(onnx_path or eng, dev)[0],
    )
    trt_loaded = stages_mod.load_stages(device="cuda:0", cfg=cfg, registry=reg, runtime_backend="trt")
    assert trt_loaded.versions["runtime_backend"] == "trt"
    assert trt_loaded.versions["water_presence"]["backend"] == "tensorrt_fp16"
    assert trt_loaded.versions["detector"]["backend"] == "tensorrt_fp16"
    assert trt_loaded.versions["submergence_head"]["backend"] == "tensorrt_fp16"
