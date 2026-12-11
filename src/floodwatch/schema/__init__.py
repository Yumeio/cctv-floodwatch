"""Schema 1.0 record package."""

from __future__ import annotations

from floodwatch.schema.record import (
    ABSTAIN_REASONS,
    CALIBRATION_SOURCES,
    DEPTH_KINDS,
    DEPTH_METHODS,
    SCHEMA_VERSION,
    TABLE_PROVENANCE,
    SchemaError,
    SchemaV1Error,
    SchemaV3Error,
    empty_record,
    level_block,
    validate,
)

__all__ = [
    "ABSTAIN_REASONS",
    "CALIBRATION_SOURCES",
    "DEPTH_KINDS",
    "DEPTH_METHODS",
    "SCHEMA_VERSION",
    "SchemaError",
    "SchemaV1Error",
    "SchemaV3Error",
    "TABLE_PROVENANCE",
    "empty_record",
    "level_block",
    "validate",
]
