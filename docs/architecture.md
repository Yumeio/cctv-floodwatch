# FloodWatch Architecture

## 1. Runtime Inference Flow

```text
Image / Video Frame / RTSP Stream
  ├─ 1. Quality Gate (quality.py) ─────────── hard_reject (occluded/decode_fail) ─► ABSTAIN(quality_rejected)
  ├─ 2. Scene Stage (stages.py) ───────────── presence_score + water_mask + water_fraction
  │     ├─ Generic v1: presence.pt + water.pt (YOLO26n)
  │     ├─ Generic v2: WaterPresenceNet (SegFormer-B2 Multi-task)
  │     └─ ODU-1 only: presence.pt + external TrtOnnxSegmenter (ODU DeepLabV3+ BGR 512x384)
  ├─ 3. Flood Rule (flood_rule.py) ────────── presence + min_water_confirm guard / water_object_override
  │     └─ not flooded (and no override) ────► NOT FLOODED (depth=null, level=b0)
  ├─ 4. Depth Branches (analyzer.py):
  │     ├─ A. scene_distilled: site power-law + domain guard + static_ref points (3-state road_state)
  │     ├─ B. object_fusion:   ObjectDetector (dedupe + vehicle containment)
  │     │                      -> SubmergenceNet (f distribution -> cm = f * H)
  │     │                      -> C5 / water_contact / rider filter -> weighted mixture + CQR calibration
  │     └─ C. static_segment:  vertical pole/signpost waterline_y -> f * H -> inverse-variance fusion
  ├─ 5. Schema 3.0 Validation (schema/record.py)
  └─ 6. Video/Stream Temporal Engine (temporal.py, optional):
        Sliding median + cm/s rate clamp + scene-cut/gap reset
        -> LevelHysteresis (anti-flicker) -> FloodEventDetector (onset/peak/recede/trend) -> summary.json
```

## 2. Key Improvements Over Legacy `D:\flood`

1. **Eliminated Evidence Filter Drops on Valid Deep Floods (`vd20`, `vd06`)**:
   - Measures width strictly on the **80% interval `[p10, p90]`** rather than `[p05, p95]`.
   - Normalises uncertainty by object group height (`(p90 - p10) / H_group <= 0.62`) and weights objects by sharpness.
2. **Eliminated Duplicate & Sub-Part Vehicle Boxes (`vd04`, `vd19`)**:
   - Intra-class NMS across merged detectors plus vehicle-family containment suppression (drops `car` cab boxes trapped inside `truck` boxes).
   - Rider-on-two-wheeler detection downweights seated riders in favour of road-resting bicycles/motorcycles.
3. **Water-Contact Verification (`vd08`, `vd18`, `vd19`)**:
   - Rejects reference objects whose base strip has negligible water contact (`water_contact < 0.05`) when a valid water mask exists.
4. **Two-Signal Flood Contradiction Guards (`vd21`, `vd22`, `vd23`)**:
   - Suppresses dry-surface false positives when `presence` fires with `water_fraction < 0.005`.
   - Recovers low-light / night floods (`water_object_override`) when `water_fraction >= 0.12` and a detected object stands in water.
5. **External ODU Model Isolation**:
   - `odu_water.onnx` / `odu_water_fp16.engine` are explicitly tagged `model_origin: "external_third_party"` (`CC BY 4.0`, ODU HydroShare `9017a306f36945b18e64b5fffa41919e`) and routed cleanly through `TrtOnnxSegmenter` without special-cased control flow in `load_stages()`.
