"""End-to-end parity & performance tests for Phase 4 C++20/CUDA/TensorRT 10 FloodEngine."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from floodwatch.audit.benchmark import run_profile, select_batch_50
from floodwatch.config.paths import get_paths

fw = pytest.importorskip("_floodwatch_engine")

MODELS_DIR = Path("models/v21_edge")
ENGINES_READY = all(
    (MODELS_DIR / name).is_file()
    for name in ("water_presence_fp16.engine", "detector_fp16.engine", "submergence_fp16.engine")
)


@pytest.mark.needs_models
@pytest.mark.skipif(not ENGINES_READY, reason="v21_edge TensorRT FP16 engines not present")
def test_engine_dual_cuda_graphs_and_zero_alloc() -> None:
    eng = fw.FloodEngine(
        models_dir=str(MODELS_DIR),
        enable_early_exit=True,
        enable_cuda_graphs=True,
        enable_temporal=True,
    )
    assert eng.cuda_graphs_active is True
    assert eng.arena_malloc_count == 1
    assert eng.trt_version >= 100000

    # 1. Occluded solid mid-gray -> quality hard_reject -> abstain
    occluded = np.full((360, 480, 3), 128, dtype=np.uint8)
    r_occ = eng.process_frame(occluded, is_bgr=False, t_sec=0.0)
    assert r_occ["quality_hard_reject"] is True
    assert r_occ["abstained"] is True

    # 2. Varying resolutions work without recapturing Dual CUDA Graphs or re-allocating DeviceArena
    rng = np.random.default_rng(7)
    for idx, (h, w) in enumerate([(480, 640), (720, 1280), (540, 960)], start=1):
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        res = eng.process_frame(img, is_bgr=False, t_sec=float(idx))
        assert res["total_ms"] > 0.0
        assert res["level_name"] in ("b0", "b1", "b2", "b3", "b4")
    assert eng.arena_malloc_count == 1
    eng.reset_temporal()


@pytest.mark.needs_models
@pytest.mark.skipif(not ENGINES_READY, reason="v21_edge TensorRT FP16 engines not present")
def test_engine_e2e_50_image_benchmark_and_parity(tmp_path: Path) -> None:
    paths = get_paths()
    pairs = select_batch_50(paths.raw)
    if len(pairs) < 50:
        pytest.skip(f"50 benchmark images not found under {paths.raw} (found {len(pairs)})")

    loaded_pil: list[tuple[str, Image.Image, str]] = []
    loaded_np: list[tuple[str, np.ndarray, str]] = []
    for gt, fp in pairs:
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            loaded_pil.append((gt, rgb, fp.name))
            loaded_np.append((gt, np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)), fp.name))

    eng = fw.FloodEngine(
        models_dir=str(MODELS_DIR),
        enable_early_exit=True,
        enable_cuda_graphs=True,
        enable_temporal=False,
    )
    assert eng.cuda_graphs_active is True

    # Warmup
    for _, arr, _ in loaded_np[:5]:
        eng.process_frame(arr, is_bgr=False)

    lat_all: list[float] = []
    lat_a: list[float] = []
    lat_b: list[float] = []
    cpp_preds: list[tuple[str, str, dict]] = []
    pos_ok = pos_tot = neg_ok = neg_tot = with_depth = ee = 0

    t0 = time.perf_counter()
    for gt, arr, nm in loaded_np:
        ts = time.perf_counter()
        r = eng.process_frame(arr, is_bgr=False)
        lat_all.append((time.perf_counter() - ts) * 1000.0)
        lat_a.append(float(r["graph_a_ms"]))
        lat_b.append(float(r["graph_b_ms"]))
        ee += int(r["early_exit"])
        flooded = bool(r["is_flooded"])
        if gt == "pos":
            pos_tot += 1
            pos_ok += int(flooded)
            with_depth += int(r["has_depth"])
        else:
            neg_tot += 1
            neg_ok += int(not flooded)
        cpp_preds.append((nm, gt, r))
    wall_s = time.perf_counter() - t0

    fps = len(loaded_np) / max(wall_s, 1e-9)
    acc = (pos_ok + neg_ok) / max(pos_tot + neg_tot, 1)

    py_out = tmp_path / "py_trt_ref.jsonl"
    py_res = run_profile("v2_trt_fp16", MODELS_DIR, "trt", "cuda:0", loaded_pil, warmup=3, out_jsonl=py_out)
    py_recs = [json.loads(line) for line in py_out.read_text(encoding="utf-8").splitlines()]

    flood_match = 0
    level_match = 0
    depth_diffs: list[float] = []
    for (nm, gt, cr), pr in zip(cpp_preds, py_recs):
        pf = bool(pr["flood"]["is_flooded"])
        cf = bool(cr["is_flooded"])
        if pf == cf:
            flood_match += 1
        else:
            print(
                f"  MISMATCH {nm} ({gt}): cpp={cf} (wf={cr['water_fraction']:.4f}, p={cr['presence']:.4f}) "
                f"vs py={pf} (wf={pr['flood']['water_fraction']:.4f}, p={pr['flood']['presence_score']:.4f})"
            )
        pl = pr["level"]["name"] if pr.get("level") else None
        cl = cr["level_name"] if not cr["abstained"] else None
        if pl == cl:
            level_match += 1
        if pr.get("depth") and cr["has_depth"]:
            depth_diffs.append(abs(float(pr["depth"]["estimate_cm"]) - float(cr["estimate_cm"])))

    print(
        f"\n[C++ Dual-Graph TRT10] FPS={fps:.2f} | wall={wall_s * 1000:.1f}ms | "
        f"mean={np.mean(lat_all):.2f}ms | p50={np.percentile(lat_all, 50):.2f}ms | "
        f"p95={np.percentile(lat_all, 95):.2f}ms | GraphA={np.mean(lat_a):.2f}ms | "
        f"GraphB={np.mean(lat_b):.2f}ms | EE={ee}/50 | Acc={acc:.2%} "
        f"(POS {pos_ok}/{pos_tot}, NEG {neg_ok}/{neg_tot}, with_depth={with_depth})"
    )
    print(
        f"[Python v2_trt_fp16]   FPS={py_res['fps']:.2f} | wall={py_res['wall_s'] * 1000:.1f}ms | "
        f"mean={py_res['mean_ms']:.2f}ms | p50={py_res['p50_ms']:.2f}ms | p95={py_res['p95_ms']:.2f}ms | "
        f"EE={py_res['early_exits']}/50 | Acc={py_res['accuracy']:.2%} "
        f"(POS {py_res['pos_ok']}/{py_res['pos_total']}, NEG {py_res['neg_ok']}/{py_res['neg_total']})"
    )
    depth_mae = float(np.mean(depth_diffs)) if depth_diffs else 0.0
    print(
        f"[Parity vs Python TRT] flood_match={flood_match}/50 ({flood_match / 50:.1%}) | "
        f"level_match={level_match}/50 ({level_match / 50:.1%}) | "
        f"depth_mae={depth_mae:.2f} cm (n={len(depth_diffs)})"
    )

    assert acc >= 0.96, f"Expected >= 96.00% accuracy, got {acc:.2%}"
    assert flood_match >= 49, f"Expected >= 49/50 flood verdict match vs Python TRT, got {flood_match}/50"
    assert fps >= 50.0, f"Expected >= 50 FPS on RTX 3050, got {fps:.2f} FPS"
