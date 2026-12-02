# FloodWatch

Clean, modular CCTV & street-flood evidence platform (**v2-only core**) answering three questions per image, video frame, or live stream:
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
  schema/        Schema 3.0 record construction & strict validation
  models/        ModelRegistry (v2 canonical), WaterPresenceNet, SubmergenceNet, depth_cdf (Analytical CDF)
  calibration/   CQR conformal, scene power-law + CV, static_ref map, vertical_ref, single_view, C3 hybrid
  runtime/       quality gate, flood_rule, C5/contact/rider evidence filter, 256-pt analytical fusion,
                 stateless FloodAnalyzer (with early-exit gating), temporal smoothing/hysteresis/events,
                 PyTorch / ONNX Runtime / TensorRT FP16 stage runners, RTSP/video sources, overlay
  datasets/      SubmergenceDataset (RGB/RGBM + 3D/5D geom), WaterPresenceDataset
  data/          audit (registry/decode/dedupe/verify), D1-D6 quality gates + dataset builders
  training/      detector (YOLO11), water (SegFormer multi-task), submergence (timm RGB/RGBM + geom)
  evaluation/    per-model, flood-rule, CCTV sequence, temporal events, cctv-suite scorecard
colab/           Google Colab T4/L4/A100 training & export orchestrator
configs/         Canonical v2 JSON configs (levels, object_tables, fusion, flood_rule, scenes)
```

## Quick Start

```powershell
# Single image, folder, video, or RTSP stream (PyTorch / ONNX / TensorRT FP16):
python -m floodwatch analyze path\to\image.jpg --runtime trt
python -m floodwatch analyze path\to\video.mp4 --sample-fps 1 --runtime trt
python -m floodwatch analyze "rtsp://camera/stream" --max-seconds 60 --runtime trt

# Benchmark v2 across PyTorch / ONNX / TensorRT FP16 (with optional annotated images):
python -m floodwatch audit bench --out out/benchmark.json
```

## v2 Core Models

| Stage | Edge Profile (Jetson / Camera) | Standard Profile (GPU >= 8 GB) | Role |
|---|---|---|---|
| **1. `water_presence`** | `SegFormer-B0` (`384×384`) | `SegFormer-B2` (`512×512`) | Multi-task water segmentation mask + scene flood presence |
| **2. `detector`** | `YOLO11n` (`512×512`) | `YOLO11m` (`640×640`) | Unified reference-object detector (6-class v2 or 13-class v2.1) |
| **3. `submergence`** | `ConvNeXt-Atto` (`224×224`, RGBM+geom) | `ConvNeXt-Tiny` (`224×224`, RGBM+geom) | Probabilistic submerged fraction `f` -> deterministic analytical cm CDF |

## Test & Lint

```powershell
python -m ruff check src tests colab
python -m pytest -m "not needs_models"
python -m pytest -m needs_models -v
```
