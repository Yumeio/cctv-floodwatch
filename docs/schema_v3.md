# Schema 3.0 Specification

Every `floodwatch analyze` output line in `results.jsonl` is validated by `floodwatch.schema.record.validate()`.

## Invariants Enforced by `validate()`

1. `schema == "3.0"` and `source.type` in `{"image", "video", "stream"}`.
2. Every centimetre value is an estimate: `depth.kind == "estimate"` (`"measured"` is rejected).
3. `depth.calibrated == True` **if and only if** `depth.calibration.source == "cm_check"`.
4. `abstain != None` requires `depth is None` and `level is None`, with `abstain.reason` in `{"no_reference_object", "quality_rejected", "out_of_domain", "low_confidence"}`.
5. `depth is None` without `abstain` is valid **only** when `flood.is_flooded is False` and `level.id == 0` (`b0`).
6. `0 <= depth.interval_cm[0] <= depth.estimate_cm <= depth.interval_cm[1]`.
7. `level` always equals `DepthScale.level_of_cm(depth.estimate_cm)` under `configs/levels.json`.
8. When temporal video processing is enabled, `record["temporal"]` records `raw_cm`, `smoothed_cm`, `raw_level`, `display_level` (hysteresis), `reset`, `active_event_id`, and `trend`, while `record["depth"]["estimate_cm"]` and `record["level"]` stay mutually consistent.
