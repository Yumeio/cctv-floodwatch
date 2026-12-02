"""Unit tests for evaluation metrics, DSU clustering, suite scorecard, and CLI dispatch."""

from __future__ import annotations

import numpy as np

from floodwatch.cli.main import main as cli_main
from floodwatch.data.audit import cluster_phashes
from floodwatch.evaluation.events import evaluate_events, evaluate_temporal_smoothing
from floodwatch.evaluation.presence import metrics_from as presence_metrics
from floodwatch.evaluation.submergence import band_metrics, fband, g2_gates, metrics_by
from floodwatch.evaluation.suite import build_suite_scorecard, format_scorecard_markdown
from floodwatch.evaluation.water import accumulate_iou, summarize_iou


def test_evaluation_metrics_and_scorecard(tmp_path):
    # Submergence G2
    probs = np.zeros((4, 19), dtype=np.float64)
    probs[:, 10] = 1.0
    rows = [{"source": "flooddet", "group": "person", "f_lo": 0.43, "f_hi": 0.56} for _ in range(4)]
    mb = metrics_by(probs, rows)
    assert mb["all"]["cover80"] == 1.0
    bm = band_metrics([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    assert bm["within1"] == 1.0 and all(g2_gates(bm).values())
    assert fband(0.6) == 4

    # Water IoU
    tp, fp, fn, tn = accumulate_iou(np.array([[1, 0], [1, 0]]), np.array([[1, 0], [0, 0]]))
    s_iou = summarize_iou({"s": np.array([tp, fp, fn, tn])})
    assert abs(s_iou["s"]["water_iou"] - 0.5) < 1e-6

    # Presence
    pm = presence_metrics(["flooded", "non_flooded"], ["flooded", "non_flooded"])
    assert pm["macro_f1"] == 1.0

    # Temporal & events
    t_eval = evaluate_temporal_smoothing(
        [10.0, 25.0, 12.0, 14.0],
        [10.0, 12.0, 12.5, 14.0],
        [10.0, 11.0, 12.5, 14.0],
        ["b1", "b2", "b1", "b2"],
        ["b1", "b2", "b2", "b2"],
    )
    assert t_eval["gates"]["flicker_reduction>=0.50"] is True
    e_eval = evaluate_events([(10.0, 50.0)], [(0.0, 45.0)], total_dry_hours=1.0)
    assert e_eval["event_recall"] == 1.0 and e_eval["gates"]["max_latency<=30s"] is True

    # Suite scorecard
    card = build_suite_scorecard(runs_dir=tmp_path)
    md = format_scorecard_markdown(card)
    assert "FloodWatch Gate Scorecard" in md


def test_phash_dsu_and_cli_help():
    clusters = cluster_phashes([0b0000, 0b0001, 0b1111111111111111], threshold=2)
    assert clusters == [[0, 1]]

    for argv in (
        ["--help"],
        ["analyze", "--help"],
        ["calibrate", "--help"],
        ["data", "--help"],
        ["train", "--help"],
        ["eval", "--help"],
        ["audit", "--help"],
    ):
        try:
            rc = cli_main(argv)
            assert rc == 0
        except SystemExit as exc:
            assert exc.code == 0


def test_colab_edge_and_standard_profiles(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("train_colab", Path("colab/train_colab.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    edge_cfg = mod.resolve_profile_args(mod.build_parser().parse_args([]))
    assert edge_cfg["water_arch"] == "segformer_b0"
    assert edge_cfg["detector_model"] == "yolo11n.pt"
    assert edge_cfg["sub_backbone"] == "convnext_atto"

    std_cfg = mod.resolve_profile_args(mod.build_parser().parse_args(["--profile", "standard", "--sub-backbone", "convnext_small"]))
    assert std_cfg["water_arch"] == "segformer_b2"
    assert std_cfg["detector_model"] == "yolo11m.pt"
    assert std_cfg["sub_backbone"] == "convnext_small"

    runs = tmp_path / "runs"
    (runs / "water_presence_v2").mkdir(parents=True)
    (runs / "water_presence_v2" / "best.pt").write_bytes(b"wp")
    (runs / "water_presence_v2" / "water_presence.onnx").write_bytes(b"wp_onnx")
    (runs / "detector_v2" / "weights").mkdir(parents=True)
    (runs / "detector_v2" / "weights" / "best.pt").write_bytes(b"det")
    (runs / "submergence_v2").mkdir(parents=True)
    (runs / "submergence_v2" / "best.pt").write_bytes(b"sub")
    (runs / "submergence_v2" / "submergence.onnx").write_bytes(b"sub_onnx")

    out_m = tmp_path / "models_v2"
    mod.package_models(runs, out_m, profile="edge")
    manifest = json.loads((out_m / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["profile"] == "edge"
    assert manifest["models"]["water_presence"]["onnx"] == "water_presence.onnx"
    assert manifest["models"]["submergence"]["onnx"] == "submergence.onnx"
    assert (out_m / "detector.pt").is_file()


def test_submergence_builder_rasterizes_flood_mask_and_contact(tmp_path):
    from PIL import Image

    from floodwatch.data.builders.submergence import make_crop, rasterize_flood_mask

    src = tmp_path / "scene.jpg"
    Image.new("RGB", (200, 150), (100, 110, 120)).save(src)
    # Flood covers bottom half y >= 80
    fmask = rasterize_flood_mask(
        [{"segmentation": [[0.0, 80.0, 200.0, 80.0, 200.0, 150.0, 0.0, 150.0]], "bbox": [0, 80, 200, 70]}],
        200,
        150,
    )
    assert fmask is not None
    crop_dst = tmp_path / "crop.jpg"
    mask_dst = tmp_path / "mask.png"
    meta = make_crop(src, [60, 40, 40, 80], 200, 150, crop_dst, flood_mask=fmask, mask_dst=mask_dst, level=3)
    assert meta is not None and meta["mask_saved"] is True
    assert meta["water_contact"] > 0.5
    assert crop_dst.is_file() and mask_dst.is_file()
