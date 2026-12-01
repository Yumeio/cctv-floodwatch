"""Unit tests for core helpers and cross-repo path/config resolution."""

from __future__ import annotations

import math

import numpy as np

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.gates import cctv_calibration_gates, detector_gates, submergence_g2_gates
from floodwatch.config.paths import Paths, resolve_asset
from floodwatch.core.geometry import box_area, intersection_area, iou_xyxy, square_crop_box
from floodwatch.core.io import read_json, read_jsonl, write_json, write_jsonl
from floodwatch.core.stats import (
    binary_prf,
    bootstrap_ci,
    mae,
    pearson,
    qwk,
    r2_score,
    rmse,
    spearman,
    wilson_interval,
)
from floodwatch.core.time import format_ts, parse_ts


def test_paths_cross_repo_resolution(tmp_path, monkeypatch):
    ext_models = tmp_path / "ext_models"
    ext_models.mkdir()
    (ext_models / "submergence.pt").write_bytes(b"stub")

    local_root = tmp_path / "repo"
    (local_root / "configs").mkdir(parents=True)
    (local_root / "configs" / "levels.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("FLOODWATCH_ROOT", str(local_root))
    monkeypatch.setenv("FLOODWATCH_MODELS", str(ext_models))

    p = Paths.from_env()
    assert resolve_asset("models/submergence.pt", p) == ext_models / "submergence.pt"
    assert resolve_asset("configs/levels.json", p) == local_root / "configs" / "levels.json"


def test_geometry_helpers():
    assert box_area([10, 20, 30, 50]) == 600.0
    assert intersection_area([0, 0, 10, 10], [5, 5, 15, 15]) == 25.0
    assert math.isclose(iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
    assert square_crop_box([10, 10, 50, 90], (200, 200), context=0.2) is not None
    assert square_crop_box([10, 10, 11, 11], (200, 200)) is None


def test_atomic_io_and_time(tmp_path):
    jp = tmp_path / "nested" / "a.json"
    write_json(jp, {"ok": True, "vi": "Ngập"})
    assert read_json(jp)["vi"] == "Ngập"

    jl = tmp_path / "b.jsonl"
    write_jsonl(jl, [{"a": 1}, {"a": 2}])
    assert len(read_jsonl(jl)) == 2

    dt = parse_ts("2026-11-05T10:00:00Z")
    assert format_ts(dt).startswith("2026-11-05T10:00:00")


def test_stats_and_gates():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert math.isclose(pearson(x, y), 1.0, rel_tol=1e-6)
    assert math.isclose(spearman(x, y), 1.0, rel_tol=1e-6)
    assert math.isclose(mae(x, x), 0.0)
    assert math.isclose(rmse(x, x), 0.0)
    assert math.isclose(r2_score(y, y), 1.0)

    lo, hi = wilson_interval(8, 10)
    assert 0.4 < lo < 0.8 < hi <= 1.0
    b_lo, b_hi = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]))
    assert b_lo <= b_hi

    prf = binary_prf([1, 1, 0, 0], [1, 0, 0, 0])
    assert math.isclose(prf["recall"], 0.5)
    assert math.isclose(prf["specificity"], 1.0)
    assert math.isclose(qwk([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]), 1.0)

    assert len(DATASET_SPECS) == 7
    assert detector_gates({"mAP50": 0.6})["mAP50_ge_0.55"] is True
    assert cctv_calibration_gates({"mae_cm": 1.2, "coverage": 0.8})["oof_mae<=3.0"] is True
    g2 = submergence_g2_gates({"within1": 0.87, "under_call2": 0.05, "recall": {"B4 (>85 cm)": {"recall": 0.65}}})
    assert all(g2.values())
