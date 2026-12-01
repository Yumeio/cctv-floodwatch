"""Object tables: label schemes -> submerged fraction intervals f in [0, 1] and height priors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.config.paths import get_paths

GROUPS: tuple[str, ...] = ("person", "car", "large", "twowheel")


class TablesError(ValueError):
    pass


@dataclass(frozen=True)
class ObjectTables:
    raw: dict[str, Any]
    edges: np.ndarray

    @classmethod
    def from_json(cls, path: str | Path | None = None) -> ObjectTables:
        target = Path(path) if path is not None else (get_paths().configs / "object_tables.json")
        data = json.loads(target.read_text(encoding="utf-8"))
        edges = [float(v) for v in data["f_bin_edges"]]
        if edges[0] != 0.0 or edges[-1] != 1.0 or any(b <= a for a, b in zip(edges, edges[1:])):
            raise TablesError("f_bin_edges must increase strictly from 0 to 1")
        if tuple(data["groups"]) != GROUPS:
            raise TablesError(f"groups must be {GROUPS}, got {tuple(data['groups'])}")
        return cls(raw=data, edges=np.asarray(edges, dtype=np.float64))

    @property
    def num_bins(self) -> int:
        return int(len(self.edges) - 1)

    def group_of(self, object_class: str) -> str:
        for name, spec in self.raw["groups"].items():
            if object_class in spec["classes"]:
                return name
        raise TablesError(f"object class {object_class!r} has no group")

    def height_prior(self, group: str) -> tuple[float, float]:
        if group not in self.raw["groups"]:
            raise TablesError(f"unknown group {group!r}")
        hp = self.raw["groups"][group]["height_prior_cm"]
        return float(hp["mean"]), float(hp["sd"])

    def static_class_spec(self, object_class: str) -> dict[str, Any] | None:
        spec = (self.raw.get("static_classes") or {}).get(object_class)
        return dict(spec) if isinstance(spec, dict) else None

    def is_static_class(self, object_class: str) -> bool:
        return self.static_class_spec(object_class) is not None

    def class_height_prior(self, object_class: str) -> tuple[float, float]:
        """Per-class height prior override (or static class prior), falling back to group prior."""
        override = (self.raw.get("class_priors") or {}).get(object_class) or self.static_class_spec(object_class)
        if isinstance(override, dict):
            hp = override.get("height_prior_cm") if "height_prior_cm" in override else override
            if "mean" in hp and "sd" in hp:
                return float(hp["mean"]), float(hp["sd"])
        return self.height_prior(self.group_of(object_class))

    def level_interval(self, scheme: str, level: int) -> tuple[float, float]:
        sch = self.raw["schemes"].get(scheme)
        if sch is None or "levels_f" not in sch:
            raise TablesError(f"scheme {scheme!r} has no level -> f table")
        key = str(int(level))
        if key not in sch["levels_f"]:
            raise TablesError(f"scheme {scheme!r} has no level {level}")
        lo, hi = sch["levels_f"][key]
        return float(lo), float(hi)

    def point_interval(self, f: float, tol: float | None = None) -> tuple[float, float]:
        if tol is None:
            tol = float(self.raw["schemes"]["synthetic_exact"]["tolerance"])
        val = min(max(float(f), 0.0), 1.0)
        return max(0.0, val - tol), min(1.0, val + tol)

    def provenance(self, scheme: str) -> str:
        if scheme not in self.raw["schemes"]:
            raise TablesError(f"unknown scheme {scheme!r}")
        return str(self.raw["schemes"][scheme]["provenance"])


def tables(path: str | Path | None = None) -> dict[str, Any]:
    return ObjectTables.from_json(path).raw


def f_bin_edges(path: str | Path | None = None) -> np.ndarray:
    return ObjectTables.from_json(path).edges


def num_bins(path: str | Path | None = None) -> int:
    return ObjectTables.from_json(path).num_bins


def group_of(object_class: str, path: str | Path | None = None) -> str:
    return ObjectTables.from_json(path).group_of(object_class)


def group_index(group: str) -> int:
    return GROUPS.index(group)


def height_prior(group: str, path: str | Path | None = None) -> tuple[float, float]:
    return ObjectTables.from_json(path).height_prior(group)


def level_interval(scheme: str, level: int, path: str | Path | None = None) -> tuple[float, float]:
    return ObjectTables.from_json(path).level_interval(scheme, level)


def point_interval(f: float, tol: float | None = None, path: str | Path | None = None) -> tuple[float, float]:
    return ObjectTables.from_json(path).point_interval(f, tol)


def provenance(scheme: str, path: str | Path | None = None) -> str:
    return ObjectTables.from_json(path).provenance(scheme)
