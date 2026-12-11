"""Schema 1.0 record construction and strict validation."""

from __future__ import annotations

import json
import math
from typing import Any

from floodwatch.domain.scale import DepthScale
from floodwatch.domain.tables import ObjectTables

SCHEMA_VERSION = "1.0"
DEPTH_KINDS = {"estimate", "measured"}
DEPTH_METHODS = {"object_fusion", "scene_distilled", "static_segment", "fused"}
ABSTAIN_REASONS = {"no_reference_object", "quality_rejected", "out_of_domain", "low_confidence"}
TABLE_PROVENANCE = {"published", "audited", "proposed", "hypothesis"}
CALIBRATION_SOURCES = {"cm_check", "synthetic_testbed"}


class SchemaError(ValueError):
    """Raised when a Schema 1.0 record violates any contract invariant."""


SchemaV1Error = SchemaError
SchemaV3Error = SchemaError  # backward-compatible alias


def _fail(path: str, msg: str) -> None:
    raise SchemaError(f"{path}: {msg}")


def _is_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def empty_record(
    source_type: str = "image",
    name: str | None = None,
    frame: int | None = None,
    t_sec: float | None = None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "source": {"type": source_type, "name": name, "frame": frame, "t_sec": t_sec},
        "quality": {"flags": [], "hard_reject": False, "null_reason": None},
        "flood": {
            "is_flooded": None,
            "score": None,
            "presence_score": None,
            "water_fraction": None,
            "rule": None,
        },
        "level": None,
        "depth": None,
        "evidence": [],
        "abstain": None,
        "model_versions": {},
    }


def level_block(depth_cm: float, p: float | None = None, scale: DepthScale | None = None) -> dict[str, Any]:
    ds = scale or DepthScale.from_json()
    return ds.level_block(depth_cm, p=p)


def validate(
    rec: dict[str, Any],
    scale: DepthScale | None = None,
    tables: ObjectTables | None = None,
) -> None:
    """Validate Schema 1.0 invariants; raises :class:`SchemaError` on the first violation."""
    if not isinstance(rec, dict):
        _fail("$", "record must be an object")
    if rec.get("schema") != SCHEMA_VERSION:
        _fail("schema", f"must be {SCHEMA_VERSION!r}, got {rec.get('schema')!r}")
    for key in ("source", "quality", "flood", "level", "depth", "evidence", "abstain", "model_versions"):
        if key not in rec:
            _fail(key, "missing")
    if not isinstance(rec["source"], dict) or rec["source"].get("type") not in ("image", "video", "stream"):
        _fail("source.type", "must be image|video|stream")

    fl = rec["flood"]
    if not isinstance(fl, dict):
        _fail("flood", "must be an object")
    if fl.get("is_flooded") is not None and not isinstance(fl["is_flooded"], bool):
        _fail("flood.is_flooded", "must be bool or null")
    for key in ("score", "presence_score", "water_fraction"):
        val = fl.get(key)
        if val is not None and not (_is_num(val) and 0.0 <= float(val) <= 1.0):
            _fail(f"flood.{key}", f"must be in [0, 1] or null, got {val!r}")

    ab, depth, level = rec["abstain"], rec["depth"], rec["level"]
    if ab is not None:
        if not isinstance(ab, dict) or ab.get("reason") not in ABSTAIN_REASONS:
            _fail("abstain.reason", f"must be one of {sorted(ABSTAIN_REASONS)}")
        if depth is not None or level is not None:
            _fail("abstain", "an abstaining record must have depth = null and level = null")
    if depth is None and ab is None:
        if fl.get("is_flooded") is not False:
            _fail("depth", "null depth without abstain requires flood.is_flooded == false")
        if not isinstance(level, dict) or level.get("id") != 0:
            _fail("level", "a record judged not flooded must carry level b0")

    ds = scale or DepthScale.from_json()
    if depth is not None:
        if not isinstance(depth, dict):
            _fail("depth", "must be an object")
        if depth.get("kind") not in DEPTH_KINDS:
            _fail("depth.kind", f"must be one of {sorted(DEPTH_KINDS)}")
        if depth.get("kind") == "measured":
            _fail("depth.kind", "the image pipeline must not claim 'measured'")
        if depth.get("method") not in DEPTH_METHODS:
            _fail("depth.method", f"must be one of {sorted(DEPTH_METHODS)}")
        est, iv = depth.get("estimate_cm"), depth.get("interval_cm")
        if not _is_num(est) or float(est) < 0.0:
            _fail("depth.estimate_cm", "must be a number >= 0")
        if not (
            isinstance(iv, list)
            and len(iv) == 2
            and all(_is_num(x) for x in iv)
            and 0.0 <= float(iv[0]) <= float(est) <= float(iv[1])
        ):
            _fail("depth.interval_cm", "must be [lo, hi] with 0 <= lo <= estimate <= hi")
        cov = depth.get("interval_nominal_coverage")
        if not (_is_num(cov) and 0.0 < float(cov) < 1.0):
            _fail("depth.interval_nominal_coverage", "must be in (0, 1)")
        if not isinstance(depth.get("calibrated"), bool):
            _fail("depth.calibrated", "must be bool")
        cal_src = (depth.get("calibration") or {}).get("source")
        if depth["calibrated"] and cal_src != "cm_check":
            _fail("depth.calibrated", "true only when a cm_check calibration was applied")
        if not depth["calibrated"] and cal_src == "cm_check":
            _fail("depth.calibrated", "a cm_check calibration was applied but calibrated is false")
        if not isinstance(depth.get("n_evidence"), int) or depth["n_evidence"] < 1:
            _fail("depth.n_evidence", "must be an integer >= 1")
        if not isinstance(level, dict):
            _fail("level", "required when depth is present")
            return
        want = ds.level_of_cm(float(est))
        if level.get("id") != want or level.get("name") != ds.names[want]:
            _fail("level", f"inconsistent with depth.estimate_cm={est} under levels.json")

    valid_groups = (tables or ObjectTables.from_json()).groups
    for i, ev in enumerate(rec["evidence"]):
        prefix = f"evidence[{i}]"
        if ev.get("group") not in valid_groups:
            _fail(f"{prefix}.group", f"must be one of {valid_groups}")
        box = ev.get("box")
        if not (isinstance(box, list) and len(box) == 4 and all(_is_num(x) for x in box)):
            _fail(f"{prefix}.box", "must be [x0, y0, x1, y1]")
        iv = ev.get("interval_cm")
        if not (
            isinstance(iv, list)
            and len(iv) == 3
            and all(_is_num(x) for x in iv)
            and float(iv[0]) <= float(iv[1]) <= float(iv[2])
        ):
            _fail(f"{prefix}.interval_cm", "must be [p10, median, p90] in ascending order")
        w = ev.get("weight")
        if not (_is_num(w) and 0.0 <= float(w) <= 1.0):
            _fail(f"{prefix}.weight", "must be in [0, 1]")
        if ev.get("table_provenance") not in TABLE_PROVENANCE:
            _fail(f"{prefix}.table_provenance", f"must be one of {sorted(TABLE_PROVENANCE)}")

    if "temporal" in rec and rec["temporal"] is not None:
        temp = rec["temporal"]
        if not isinstance(temp, dict):
            _fail("temporal", "must be an object when present")
        if "smoothed_cm" in temp and temp["smoothed_cm"] is not None:
            if not _is_num(temp["smoothed_cm"]) or float(temp["smoothed_cm"]) < 0.0:
                _fail("temporal.smoothed_cm", "must be a number >= 0 or null")

    try:
        json.dumps(rec)
    except (TypeError, ValueError) as exc:
        _fail("$", f"not JSON-serialisable: {exc}")
