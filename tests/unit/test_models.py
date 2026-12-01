"""Unit tests for ModelRegistry, SubmergenceNet v1/v2, WaterPresenceNet, and TrtOnnxSegmenter."""

from __future__ import annotations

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
