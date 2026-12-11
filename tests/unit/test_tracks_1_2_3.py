"""Unit tests covering Track 1 (scene_segmenter + timelapse), Track 2 (Few-Shot Site Adaptation), and Track 3 (v1 upgrades)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from floodwatch.calibration.site_adapt import (
    _select_clean_dry_reference,
    auto_extract_reference_points,
    compute_water_cue_map,
    finetune_site_decoder,
    fit_power_law_nonlinear,
    fit_sparse_scene_calibration,
)
from floodwatch.datasets.water_seg import WaterPresenceDataset, _apply_reflective_water_aug
from floodwatch.models.water_seg import WaterPresenceNet, buffer_iou_np
from floodwatch.runtime.onnx_stages import CompositeSceneStage, OnnxSceneSegmenterStage
from floodwatch.runtime.sources import VideoSource


class _FakeInput:
    def __init__(self, name: str, shape: list[int]):
        self.name = name
        self.shape = shape


class _FakeOnnxSession:
    def __init__(self, in_shape: list[int], outputs: list[np.ndarray]):
        self._inp = _FakeInput("input", in_shape)
        self._outputs = outputs
        self.last_feed: dict[str, np.ndarray] = {}

    def get_inputs(self):
        return [self._inp]

    def get_outputs(self):
        return [_FakeInput(f"out_{i}", list(o.shape)) for i, o in enumerate(self._outputs)]

    def run(self, _names, feed: dict[str, np.ndarray]):
        self.last_feed = feed
        return self._outputs


class _TinyEncoder(nn.Module):
    embed_dim = 8

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        self.pool_proj = nn.Linear(3, self.embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.conv(x)
        pooled = self.pool_proj(x.mean(dim=(-2, -1)))
        return logits, pooled


def test_track1_onnx_scene_segmenter_nhwc_bgr_and_nchw_rgb(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dummy_onnx = tmp_path / "dummy.onnx"
    dummy_onnx.write_bytes(b"fake")

    # Case 1: ODU-style NHWC BGR [0..1] probability output
    prob_out = np.full((1, 8, 12, 1), 0.75, dtype=np.float32)
    sess_nhwc = _FakeOnnxSession([1, 8, 12, 3], [prob_out])
    monkeypatch.setattr("floodwatch.runtime.onnx_stages._ort_session", lambda p, device="auto": (sess_nhwc, "CPU"))

    stage_bgr = OnnxSceneSegmenterStage(dummy_onnx, input_format="auto", output_is_logits=False, water_threshold=0.5)
    assert stage_bgr.input_format == "nhwc_bgr_01"
    img = Image.new("RGB", (24, 16), color=(10, 20, 30))
    out = stage_bgr(img)
    arr = sess_nhwc.last_feed["input"]
    assert arr.shape == (1, 8, 12, 3)
    # RGB (10,20,30) -> BGR (30,20,10) / 255
    assert np.allclose(arr[0, 0, 0], [30 / 255.0, 20 / 255.0, 10 / 255.0], atol=1e-4)
    assert out["water_mask"].shape == (16, 24)
    assert out["water_fraction"] == pytest.approx(1.0)
    assert out["presence"] is None

    # Case 2: Site-adapted SegFormer NCHW RGB ImageNet + 2 outputs (logits + presence)
    wl_out = np.full((1, 1, 8, 8), 2.0, dtype=np.float32)
    pl_out = np.array([3.0], dtype=np.float32)
    sess_nchw = _FakeOnnxSession([1, 3, 8, 8], [wl_out, pl_out])
    monkeypatch.setattr("floodwatch.runtime.onnx_stages._ort_session", lambda p, device="auto": (sess_nchw, "CPU"))

    stage_rgb = OnnxSceneSegmenterStage(dummy_onnx, input_format="auto", output_is_logits=True, water_threshold=0.5)
    assert stage_rgb.input_format == "nchw_rgb_imagenet"
    out2 = stage_rgb(img)
    assert sess_nchw.last_feed["input"].shape == (1, 3, 8, 8)
    assert out2["water_fraction"] == pytest.approx(1.0)
    assert out2["presence"] > 0.9


def test_track1_composite_scene_stage() -> None:
    calls = {"base": 0}

    def base_stage(_im: Image.Image) -> dict[str, Any]:
        calls["base"] += 1
        return {"water_mask": np.zeros((4, 4), dtype=np.uint8), "water_fraction": 0.0, "presence": 0.88}

    def seg_no_pres(_im: Image.Image) -> dict[str, Any]:
        return {"water_mask": np.ones((4, 4), dtype=np.uint8), "water_fraction": 0.42, "presence": None}

    def seg_with_pres(_im: Image.Image) -> dict[str, Any]:
        return {"water_mask": np.ones((4, 4), dtype=np.uint8), "water_fraction": 0.35, "presence": 0.97}

    im = Image.new("RGB", (4, 4))
    c1 = CompositeSceneStage(base_stage, seg_no_pres)
    r1 = c1(im)
    assert r1["water_fraction"] == pytest.approx(0.42)
    assert r1["presence"] == pytest.approx(0.88)
    assert calls["base"] == 1

    c2 = CompositeSceneStage(base_stage, seg_with_pres)
    r2 = c2(im)
    assert r2["water_fraction"] == pytest.approx(0.35)
    assert r2["presence"] == pytest.approx(0.97)
    assert calls["base"] == 1  # single forward pass!


def test_track1_video_source_frame_interval_s(tmp_path: Path) -> None:
    vid = tmp_path / "timelapse.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
    for i in range(6):
        frame = np.full((24, 32, 3), i * 30, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    frames_default = list(VideoSource(vid, sample_fps=10.0))
    frames_tl = list(VideoSource(vid, sample_fps=10.0, frame_interval_s=5.0))
    assert len(frames_default) == 6
    assert len(frames_tl) == 6
    assert frames_default[2].t_sec == pytest.approx(0.2, abs=1e-2)
    assert frames_tl[2].t_sec == pytest.approx(10.0, abs=1e-3)
    assert frames_tl[5].t_sec == pytest.approx(25.0, abs=1e-3)


def test_track2_nonlinear_curve_fit_and_sparse_calibration() -> None:
    rng = np.random.default_rng(7)
    wfs = np.linspace(0.03, 0.35, 16)
    depths = 32.0 * np.power(wfs, 0.42) + rng.normal(0.0, 0.15, size=wfs.shape)
    a, b = fit_power_law_nonlinear(wfs, depths)
    assert abs(a - 32.0) < 1.5
    assert abs(b - 0.42) < 0.04

    cal = fit_sparse_scene_calibration(wfs, depths, camera="cam_test_01", use_nonlinear=True)
    assert cal["fit_solver"] == "nonlinear_curve_fit"
    assert cal["camera"] == "cam_test_01"
    assert cal["usable"] is True
    assert cal["metrics"]["oof"]["mae_cm"] < 1.0
    assert cal["metrics"]["oof"]["r2"] > 0.95

    # Verify auto_extract_reference_points recovers sloped road elevations from threshold_map
    from floodwatch.calibration import static_ref

    h, w = 48, 64
    levels = np.linspace(6.0, 20.0, 15)
    # Linear road slope: column x turns wet at level = 8 + 10 * (x / w)
    xs = np.linspace(8.0, 18.0, w)[None, :]
    masks = np.stack([np.broadcast_to(lvl >= xs, (h, w)) for lvl in levels], axis=0)
    tmap = static_ref.fit_threshold_map(masks, levels)
    pts = auto_extract_reference_points(tmap, frame_size=(w, h))
    assert len(pts) >= 3
    sev_grounds = [p["ground_cm"] for p in pts if p["severity"]]
    assert sev_grounds and min(sev_grounds) >= 9.0 and max(sev_grounds) <= 18.0


def test_track2_dry_reference_selector_and_reflective_water_cue() -> None:
    rng = np.random.default_rng(123)
    h, w = 64, 64
    road_roi = np.ones((h, w), dtype=bool)

    # Dry matte asphalt: medium gray (~145) + high-frequency grain texture
    dry = np.clip(145 + rng.integers(-22, 23, size=(h, w, 3)), 0, 255).astype(np.uint8)
    # Shallow reflective flood frame: bright sky mirror patch on bottom half, zero base teacher prob!
    shallow = dry.copy()
    shallow[28:56, 8:56] = 235
    # Deep flood frame: smooth dark + bright reflection
    deep = np.full((h, w, 3), 85, dtype=np.uint8)
    deep[:, 32:] = 225

    zero_prob = np.zeros((h, w), dtype=np.float32)
    picked_dry = _select_clean_dry_reference([deep, shallow, dry], [zero_prob, zero_prob, zero_prob], road_roi)
    # Pixel-wise median of 3 or selection favors textured dry asphalt over extreme smooth reflections
    assert picked_dry.shape == (h, w, 3)

    cue = compute_water_cue_map(shallow, dry, zero_prob, road_roi, residual_puddle_boost=False)
    puddle_mean = float(cue[32:52, 12:52].mean())
    dry_mean = float(cue[4:22, 8:56].mean())
    assert puddle_mean > 0.55
    assert dry_mean < 0.15


def test_track2_finetune_site_decoder_smoke_and_cli_help(tmp_path: Path) -> None:
    # Build tiny synthetic WaterPresenceNet checkpoint using a mock encoder via monkeypatch is complex;
    # test directly with WaterPresenceNet + stub encoder saved/loaded via monkeypatch.
    from floodwatch.cli.calibrate import main as cal_main

    with pytest.raises(SystemExit) as exc:
        cal_main(["adapt", "--help"])
    assert exc.value.code == 0

    # Verify finetune_site_decoder runs end-to-end when WaterPresenceNet uses a lightweight encoder
    tiny_net = WaterPresenceNet(encoder=_TinyEncoder(), detach_seg_for_presence=True)
    ckpt = tmp_path / "base.pt"
    torch.save({"model": tiny_net.state_dict(), "config": {"input_size": [32, 32]}}, ckpt)

    orig_cls = WaterPresenceNet

    def _tiny_factory(**kwargs):
        return orig_cls(encoder=_TinyEncoder(), detach_seg_for_presence=kwargs.get("detach_seg_for_presence", True))

    import floodwatch.calibration.site_adapt as sa

    old = sa.WaterPresenceNet
    sa.WaterPresenceNet = _tiny_factory  # type: ignore[assignment]
    try:
        imgs = [Image.new("RGB", (32, 32), color=(100, 120, 140)) for _ in range(6)]
        masks = [np.pad(np.ones((16, 16), dtype=np.uint8), 8) for _ in range(6)]
        info = finetune_site_decoder(
            ckpt,
            imgs,
            masks,
            tmp_path / "out",
            camera_id="unit_cam",
            epochs=2,
            batch_size=2,
            device_name="cpu",
            export_onnx=False,
        )
        assert Path(info["checkpoint"]).is_file()
        assert "val_iou" in info["metrics"]
        assert "val_buffer_iou_5px" in info["metrics"]
    finally:
        sa.WaterPresenceNet = old  # type: ignore[assignment]


def test_track3_detach_seg_for_presence_isolates_gradients() -> None:
    x = torch.randn(2, 3, 16, 16)

    net_detached = WaterPresenceNet(encoder=_TinyEncoder(), detach_seg_for_presence=True)
    _, pl_d = net_detached(x)
    pl_d.sum().backward()
    assert net_detached.encoder.conv.weight.grad is None

    net_coupled = WaterPresenceNet(encoder=_TinyEncoder(), detach_seg_for_presence=False)
    _, pl_c = net_coupled(x)
    pl_c.sum().backward()
    assert net_coupled.encoder.conv.weight.grad is not None
    assert float(net_coupled.encoder.conv.weight.grad.abs().sum()) > 0.0


def test_track3_buffer_iou_np_and_reflective_augmentation(tmp_path: Path) -> None:
    gt = np.zeros((40, 40), dtype=np.uint8)
    gt[10:30, 10:30] = 1
    assert buffer_iou_np(gt, gt, buffer_px=5) == pytest.approx(1.0)

    # Shifted by 2px inside buffer_px=5 -> boundary buffer IoU stays much higher than buffer_px=1
    shifted = np.zeros((40, 40), dtype=np.uint8)
    shifted[12:32, 12:32] = 1
    bi_narrow = buffer_iou_np(gt, shifted, buffer_px=1)
    bi_wide = buffer_iou_np(gt, shifted, buffer_px=5)
    assert bi_wide > bi_narrow
    assert bi_wide > 0.45

    disjoint = np.zeros((40, 40), dtype=np.uint8)
    disjoint[0:5, 0:5] = 1
    assert buffer_iou_np(gt, disjoint, buffer_px=2) == pytest.approx(0.0)

    # Reflective water augmentation brightens water region without modifying background pixels
    base_arr = np.full((64, 64, 3), 70, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[20:50, 20:50] = 1.0
    aug_im = _apply_reflective_water_aug(Image.fromarray(base_arr), mask)
    aug_arr = np.asarray(aug_im, dtype=np.float32)
    # Background pixels outside mask must remain exactly 70
    assert np.all(aug_arr[0:15, 0:15] == 70.0)
    # Water interior must become noticeably brighter (sky reflection)
    assert float(aug_arr[25:45, 25:45].mean()) > 78.0

    # Verify WaterPresenceDataset accepts reflective_prob cleanly
    img_p = tmp_path / "img.png"
    msk_p = tmp_path / "msk.png"
    Image.fromarray(base_arr).save(img_p)
    Image.fromarray((mask * 255).astype(np.uint8)).save(msk_p)
    ds = WaterPresenceDataset(
        [{"image": str(img_p), "mask": str(msk_p), "source": "extra_water", "label": "water"}],
        size=(32, 32),
        train=True,
        reflective_prob=1.0,
    )
    x_t, m_t, p_t, hm, hp, src = ds[0]
    assert x_t.shape == (3, 32, 32)
    assert m_t.shape == (1, 32, 32)
    assert float(p_t) == 1.0
    assert bool(hm) and bool(hp)
    assert src == "extra_water"


def test_track3_colab_v22_parser_flags() -> None:
    spec = importlib.util.spec_from_file_location("train_colab_mod", Path("colab/train_colab.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args(
        [
            "--profile",
            "edge",
            "--extended-13class",
            "--street-focus",
            "--detach-seg-for-presence",
            "--reflective-prob",
            "0.4",
            "--extra-pos-dir",
            "/tmp/pos",
            "--rare-oversample",
        ]
    )
    assert args.extended_13class is True
    assert args.street_focus is True
    assert args.detach_seg_for_presence is True
    assert args.reflective_prob == pytest.approx(0.4)
    assert args.extra_pos_dir == "/tmp/pos"
    assert args.rare_oversample is True
