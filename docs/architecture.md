# FloodWatch v2 Architecture

## 1. Runtime Inference Flow (v2-Only Core)

```text
Image / Video Frame / RTSP Stream
  ├─ 1. Quality Gate (quality.py) ─────────── hard_reject (occluded/decode_fail) ─► ABSTAIN(quality_rejected)
  ├─ 2. Water + Presence Stage (stages.py) ── WaterPresenceNet (SegFormer-B0/B2 multi-task: PyTorch / ONNX / TRT FP16)
  │     └─ outputs: presence_score + water_mask + water_fraction
  ├─ 3. Flood Rule (flood_rule.py) ────────── canonical logistic v2 + min_water_confirm / water_object_override
  ├─ 4. Early-Exit Gate (analyzer.py) ─────── water_fraction < 0.001 AND presence < 0.05 (dry)
  │     └─ skip Detector + Submergence ──────► NOT FLOODED (depth=null, level=b0)
  ├─ 5. Depth Branches (analyzer.py):
  │     ├─ A. scene_distilled: site power-law + domain guard + static_ref points (3-state road_state)
  │     ├─ B. object_fusion:   Unified YOLO11 Detector (6-class v2 / 13-class v2.1, dedupe + vehicle containment)
  │     │                      -> SubmergenceNet (RGB/RGBM + 3D/5D geom -> f distribution)
  │     │                      -> Deterministic Analytical CDF (depth_cdf.py, cached 256-pt basis)
  │     │                      -> C5 / water_contact / rider filter -> analytical weighted mixture + CQR calibration
  │     └─ C. static_segment:  vertical pole/signpost/bollard/cone waterline_y -> f * H -> inverse-variance fusion
  ├─ 6. Schema 3.0 Validation (schema/record.py, dynamic groups from configs/object_tables.json)
  └─ 7. Video/Stream Temporal Engine (temporal.py, optional):
        Sliding median + cm/s rate clamp + scene-cut/gap reset
        -> LevelHysteresis (anti-flicker) -> FloodEventDetector (onset/peak/recede/trend) -> summary.json
```

## 2. Core Design Highlights

1. **v2-Only 3-Stage Core**:
   - Single multi-task `water_presence` stage (`SegFormer-B0/B2`), single unified `detector` (`YOLO11n/s/m`), and single `submergence` head (`timm` backbone + RGB/RGBM + geometry) across PyTorch, ONNX Runtime, and native TensorRT FP16.
   - Dynamic object groups loaded directly from `configs/object_tables.json` and validated against checkpoint metadata.
2. **Deterministic Analytical CDF (Phase 3)**:
   - Replaces stochastic Monte Carlo (`n=4096`) and `GRID=4096` resampling with an exact Gauss-Legendre precomputed basis `M[k, j] = P(U_k * H <= z_j)` on a 256-point cm grid (`models/depth_cdf.py`).
   - 100% deterministic, ~100x faster, and serves as the golden mathematical reference for C++20 SIMD / CUDA kernel `K6`.
3. **Dry-Frame Early-Exit Gating (Phase 3)**:
   - When `water_fraction < 0.001` and `presence_score < 0.05` (configurable in `configs/fusion.json`), skips Model 2 (`detector`) and Model 3 (`submergence`) immediately while preserving Schema 3.0 invariants (`level = b0`).
4. **Evidence Quality & Contradiction Guards**:
   - Measures uncertainty strictly on the **80% interval `[p10, p90]`** normalized by group height (`<= 0.62`) with sharpness weighting.
   - Vehicle-family containment suppression drops truck-cab false boxes; rider detection downweights seated riders; `box_water_contact` drops dry-base objects; two-signal guards prevent dry-road false positives and recover low-light wet-object floods.
