"""Unit tests for domain scales, object tables, and Schema 1.0 invariants."""

from __future__ import annotations

import copy

import pytest

from floodwatch.domain.scale import DepthScale, level_of_cm
from floodwatch.domain.tables import GROUPS, ObjectTables
from floodwatch.schema.record import SchemaError, empty_record, level_block, validate


def test_depth_scale_and_object_tables():
    scale = DepthScale.from_json()
    assert scale.level_of_cm(0.0) == 0
    assert scale.level_of_cm(5.0) == 1
    assert scale.level_of_cm(10.0) == 1
    assert scale.level_of_cm(25.0) == 2
    assert scale.level_of_cm(60.0) == 3
    assert scale.level_of_cm(90.0) == 4
    assert level_of_cm(15.0) == 2

    tables = ObjectTables.from_json()
    assert GROUPS == ("person", "car", "large", "twowheel")
    assert tables.num_bins == 19
    assert tables.group_of("motorcycle") == "twowheel"
    assert tables.group_of("truck") == "large"
    lo, hi = tables.level_interval("flooddet_fraction_hypothesis", 4)
    assert lo < hi

    raw = copy.deepcopy(tables.raw)
    raw["class_priors"] = {"sedan": {"mean": 144.0, "sd": 10.0}}
    raw["static_classes"] = {"bollard": {"mean": 82.0, "sd": 8.0}}
    ext = ObjectTables(raw=raw, edges=tables.edges)
    assert ext.class_height_prior("sedan") == (144.0, 10.0)
    assert ext.class_height_prior("car") == ext.height_prior("car")
    assert ext.is_static_class("bollard") is True
    assert ext.is_static_class("car") is False
    assert ext.class_height_prior("bollard") == (82.0, 8.0)

    # Canonical object_tables.json static_vertical_priors work out of the box too.
    assert tables.is_static_class("traffic_cone") is True
    assert tables.class_height_prior("traffic_cone") == (70.0, 8.0)

    # Dynamic groups: adding a 5th group validates cleanly in ObjectTables & Schema 1.0.
    dyn_raw = copy.deepcopy(tables.raw)
    dyn_raw["groups"]["van_pickup"] = {
        "classes": ["van_pickup"],
        "height_prior_cm": {"mean": 185.0, "sd": 15.0},
    }
    dyn_tbl = ObjectTables(raw=dyn_raw, edges=tables.edges)
    assert dyn_tbl.num_groups == 5
    assert dyn_tbl.group_index("van_pickup") == 4
    rec5 = _valid_flooded_record()
    rec5["evidence"] = [
        {
            "group": "van_pickup",
            "cls": "van_pickup",
            "box": [10.0, 20.0, 120.0, 140.0],
            "conf": 0.9,
            "interval_cm": [15.0, 25.0, 40.0],
            "weight": 1.0,
            "table_provenance": "hypothesis",
            "source": "detector",
        }
    ]
    validate(rec5, tables=dyn_tbl)


def _valid_flooded_record() -> dict:
    rec = empty_record("image", "x.jpg")
    assert rec["schema"] == "1.0"
    rec["flood"].update(is_flooded=True, score=0.9, presence_score=0.9, water_fraction=0.3, rule="presence")
    rec["depth"] = {
        "estimate_cm": 25.0,
        "interval_cm": [15.0, 40.0],
        "interval_nominal_coverage": 0.8,
        "kind": "estimate",
        "method": "object_fusion",
        "n_evidence": 1,
        "calibrated": False,
        "calibration": None,
    }
    rec["level"] = level_block(25.0)
    return rec


def test_schema_v1_valid_and_invariants():
    rec = _valid_flooded_record()
    validate(rec)

    bad = copy.deepcopy(rec)
    bad["depth"]["kind"] = "measured"
    with pytest.raises(SchemaError, match="measured"):
        validate(bad)

    bad = copy.deepcopy(rec)
    bad["depth"]["calibrated"] = True
    with pytest.raises(SchemaError, match="cm_check"):
        validate(bad)

    bad = copy.deepcopy(rec)
    bad["level"] = level_block(0.0)
    with pytest.raises(SchemaError, match="inconsistent"):
        validate(bad)

    bad = copy.deepcopy(rec)
    bad["abstain"] = {"reason": "no_reference_object"}
    with pytest.raises(SchemaError, match="depth = null"):
        validate(bad)

    dry = empty_record("image", "dry.jpg")
    dry["flood"].update(is_flooded=False, score=0.05)
    dry["level"] = level_block(0.0)
    validate(dry)

    dry_bad = copy.deepcopy(dry)
    dry_bad["flood"]["is_flooded"] = True
    with pytest.raises(SchemaError, match="is_flooded == false"):
        validate(dry_bad)
