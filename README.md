# FloodWatch

Clean, modular CCTV & street-flood evidence platform (**v1.0 core**) answering three questions per image, video frame, or live stream:
1. **Is it flooded?** (`flood.is_flooded`, two-signal presence + water-fraction logistic rule with contradiction guards and dry-frame early-exit gating)
2. **How many cm?** (`depth.estimate_cm` and `[lo, hi]` interval computed via deterministic analytical CDF, strictly marked `kind: "estimate"`, `calibrated: true` only with real `cm_check` calibration)
3. **Which level?** (`b0–b4` derived from `depth.estimate_cm` via `configs/levels.json`)

## Layout

```text
src/floodwatch/
  cli/           floodwatch <analyze|calibrate|data|train|eval|audit>
  config/        Paths (FLOODWATCH_* env overrides), DatasetSpec, GateThresholds
  core/          device, geometry, atomic I/O, time, stats
  domain/        DepthScale (b0-b4), ObjectTables (dynamic groups, f-bins, height & static priors)
  schema/        Schema 1.0 record construction & strict validation
  models/        ModelRegistry (v1 canonical), WaterPresenceNet, SubmergenceNet, depth_cdf (Analytical CDF)
  calibration/   CQR conformal, scene power-law + CV, static_ref map, vertical_ref, single_view, C3 hybrid
  runtime/       quality gate, flood_rule, C5/contact/rider evidence filter, 256-pt analytical fusion,
                 stateless FloodAnalyzer (with early-exit gating), temporal smoothing/hysteresis/events,
                 PyTorch / ONNX Runtime / TensorRT FP16 stage runners, RTSP/video sources, overlay
  datasets/      SubmergenceDataset (RGB/RGBM + 3D/5D geom), WaterPresenceDataset
  data/          audit (registry/decode/dedupe/verify), D1-D6 quality gates + dataset builders
  training/      detector (YOLO11), water (SegFormer multi-task), submergence (timm RGB/RGBM + geom)
  evaluation/    per-model, flood-rule, CCTV sequence, temporal events, cctv-suite scorecard
colab/           Google Colab T4/L4/A100 training & export orchestrator
configs/         Canonical v1 JSON configs (levels, object_tables, fusion, flood_rule, scenes)
```

## Quick Start

```powershell
# Single image, folder, video, or RTSP stream (PyTorch / ONNX / TensorRT FP16):
python -m floodwatch analyze path\to\image.jpg --runtime trt
python -m floodwatch analyze path\to\video.mp4 --sample-fps 1 --runtime trt
python -m floodwatch analyze "rtsp://camera/stream" --max-seconds 60 --runtime trt

# Benchmark v1 across PyTorch / ONNX / TensorRT FP16 (with optional annotated images):
python -m floodwatch audit bench --out out/benchmark.json
```

## v1 Core Models

| Stage | Edge Profile (Jetson / Camera) | Standard Profile (GPU >= 8 GB) | Role |
|---|---|---|---|
| **1. `water_presence`** | `SegFormer-B0` (`384×384`) | `SegFormer-B2` (`512×512`) | Multi-task water segmentation mask + scene flood presence |
| **2. `detector`** | `YOLO11n` (`512×512`) | `YOLO11m` (`640×640`) | Unified reference-object detector (6-class or 13-class v1) |
| **3. `submergence`** | `ConvNeXt-Atto` (`224×224`, RGBM+geom) | `ConvNeXt-Tiny` (`224×224`, RGBM+geom) | Probabilistic submerged fraction `f` -> deterministic analytical cm CDF |

## Model Evaluation & Usage

- **Usage Guide:** See [USAGE.md](USAGE.md) for installation, CLI commands (`analyze`, `calibrate`, `data`, `train`, `eval`, `audit`), Python API, and C++/CUDA/TensorRT engine builds.
- **Configuration Reference:** See [CONFIG.md](CONFIG.md) for environment variables, `configs/*.json`, scene & calibration schemas, acceptance gates, and temporal settings.
- **Benchmark Comparison:** See [BENCHMARK.md](BENCHMARK.md) for latency/FPS comparisons across PyTorch, ONNX, Python TensorRT FP16, and C++20 Dual CUDA Graphs (`97.54 FPS`), CUDA kernel microbenchmarks (`0.780 ms`), and model evolution (`legacy 4-model` $\rightarrow$ `v1.0`).
- **Model Evaluation:** See [docs/evaluation/README.md](docs/evaluation/README.md) for the full evaluation criteria glossary, `v1.0` acceptance gate scorecard, TensorRT FP16 benchmarks, and real-world visual examples.

## Test & Lint

```powershell
python -m ruff check src tests colab
python -m pytest -m "not needs_models"
python -m pytest -m needs_models -v
```
