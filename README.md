# FloodWatch

Clean, modular CCTV & street-flood evidence platform answering three questions per image, video frame, or live stream:
1. **Is it flooded?** (`flood.is_flooded`, two-signal presence + water-fraction decision with contradiction guards)
2. **How many cm?** (`depth.estimate_cm` and `[lo, hi]` interval, strictly marked `kind: "estimate"`, `calibrated: true` only with real `cm_check` calibration)
3. **Which level?** (`b0–b4` derived from `depth.estimate_cm` via `configs/levels.json`)

## Layout

```text
src/floodwatch/
  cli/           floodwatch <analyze|calibrate|data|train|eval|audit>
  config/        Paths (FLOODWATCH_* env overrides), DatasetSpec, GateThresholds
  core/          geometry, atomic I/O, time, stats
  domain/        DepthScale (b0-b4), ObjectTables (f-bins & height priors)
  schema/        Schema 3.0 record construction & strict validation
  models/        ModelRegistry, SubmergenceNet (v1 & v2), WaterPresenceNet (SegFormer-B2), TrtOnnxSegmenter
  calibration/   CQR conformal, scene power-law + CV, static_ref map, vertical_ref, single_view, C3 hybrid
  runtime/       quality gate, two-signal flood_rule, C5/contact/rider evidence filter, fusion,
                 stateless FloodAnalyzer, temporal smoothing/hysteresis/events, RTSP/video sources, overlay
  datasets/      SubmergenceDataset (v1 RGB & v2 RGBM+geom), WaterPresenceDataset
  data/          audit (registry/decode/dedupe/verify) + 7 dataset builders
  training/      detector, presence, water (SegFormer-B2 & YOLO), submergence (v1 & v2)
  evaluation/    per-model, flood-rule, CCTV sequence, temporal events, cctv-suite scorecard
colab/           Google Colab T4/L4 training orchestrator & guide
configs/         Canonical JSON/NPZ configs (levels, object_tables, fusion, flood_rule, scenes)
```

## Quick Start (using existing weights & data in `D:\flood`)

```powershell
$env:FLOODWATCH_MODELS = "D:\flood\models"
$env:FLOODWATCH_DATA   = "D:\flood\data"

# Single image, folder, video, or RTSP stream:
python -m floodwatch analyze path\to\image.jpg
python -m floodwatch analyze path\to\video.mp4 --sample-fps 1
python -m floodwatch analyze "rtsp://camera/stream" --max-seconds 60

# Calibrated ODU-1 CCTV scene (external third-party ODU model, site-specific):
python -m floodwatch analyze path\to\odu_frame.png --scene-config configs/scene/odu_1.json
```

## Model Lineages (Internal vs External)

| Role | v1 Local Checkpoints (`D:\flood\models`) | v2 Colab-Optimized (`colab/`) | Origin |
|---|---|---|---|
| **Water + Presence** | `water.pt` (`YOLO26n-sem`) + `presence.pt` (`YOLO26n-cls`) | `WaterPresenceNet` (**SegFormer-B2 Multi-task**) | FloodWatch-trained |
| **Object Detector** | `det_a.pt` (5 classes) + `pretrained/yolo26n.pt` (COCO aux) | **YOLO11m** unified 6 classes (`person, bicycle, motorcycle, car, bus, truck`) | FloodWatch-trained |
| **Submergence Head** | `submergence.pt` (`YOLO26n-cls`, RGB) | **ConvNeXt-Tiny/Small** + box geometry (`RGB/RGBM`) | FloodWatch-trained |
| **ODU-1 Segmenter** | `odu_water_fp16.engine` / `odu_water.onnx` (ResNet50-DeepLabV3+ OS16 + SE) | *(Site-specific ODU-1 only)* | **External Third-Party** (ODU HydroShare, **CC BY 4.0**, Zamanizadeh et al. 2025) |

> **Important:** The ODU model (`odu_water.onnx` / `odu_water_fp16.engine`) is an **external third-party model** rebuilt from ODU HydroShare (`9017a306f36945b18e64b5fffa41919e`, CC BY 4.0). It expects `BGR 512x384 /255` and is strictly valid **only** on camera `ODU-1` (2021-08-16, 5.8–20.6 cm). Do not apply it to other cameras.

## Test & Lint

```powershell
python -m ruff check src tests
python -m pytest -m "not needs_models"
$env:FLOODWATCH_MODELS="D:\flood\models"; $env:FLOODWATCH_DATA="D:\flood\data"; python -m pytest -m needs_models -v
```
