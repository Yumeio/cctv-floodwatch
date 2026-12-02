"""Object tables: label schemes -> submerged fraction intervals f in [0, 1] and height priors.

Groups are loaded dynamically from ``configs/object_tables.json`` so adding or
reordering reference object groups never requires code edits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.config.paths import get_paths

DEFAULT_GROUPS: tuple[str, ...] = ("person", "car", "large", "twowheel")


class TablesError(ValueError):
    pass


def _extract_prior(spec: dict[str, Any]) -> tuple[float, float] | None:
    hp = spec.get("height_prior_cm") if isinstance(spec.get("height_prior_cm"), dict) else spec
    if "mean" in hp and "sd" in hp:
        return float(hp["mean"]), float(hp["sd"])
    if "height_cm" in hp and "sd_cm" in hp:
        return float(hp["height_cm"]), float(hp["sd_cm"])
    return None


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
        groups = data.get("groups")
        if not isinstance(groups, dict) or not groups:
            raise TablesError("object_tables.json must define a non-empty 'groups' mapping")
        for gname, gspec in groups.items():
            if not isinstance(gspec, dict) or not gspec.get("classes"):
                raise TablesError(f"group {gname!r} must define a non-empty 'classes' list")
            prior = _extract_prior(gspec)
            if prior is None or prior[0] <= 0.0 or prior[1] < 0.0:
                raise TablesError(f"group {gname!r} must define a valid height_prior_cm (mean > 0, sd >= 0)")
        return cls(raw=data, edges=np.asarray(edges, dtype=np.float64))

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(self.raw["groups"].keys())

    @property
    def num_groups(self) -> int:
        return len(self.raw["groups"])

    @property
    def num_bins(self) -> int:
        return int(len(self.edges) - 1)

    def group_index(self, group: str) -> int:
        names = self.groups
        if group not in names:
            raise TablesError(f"unknown group {group!r}; known: {names}")
        return names.index(group)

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
        for key in ("static_classes", "static_vertical_priors"):
            mapping = self.raw.get(key)
            if isinstance(mapping, dict) and isinstance(mapping.get(object_class), dict):
                return dict(mapping[object_class])
        return None

    def is_static_class(self, object_class: str) -> bool:
        return self.static_class_spec(object_class) is not None

    def class_height_prior(self, object_class: str) -> tuple[float, float]:
        """Per-class height prior override (or static class prior), falling back to group prior."""
        override = (self.raw.get("class_priors") or {}).get(object_class) or self.static_class_spec(object_class)
        if isinstance(override, dict):
            prior = _extract_prior(override)
            if prior is not None:
                return prior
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


def load_groups(path: str | Path | None = None) -> tuple[str, ...]:
    """Return the canonical ordered tuple of object groups from ``object_tables.json``."""
    return ObjectTables.from_json(path).groups


try:
    GROUPS: tuple[str, ...] = load_groups()
except Exception:
    GROUPS = DEFAULT_GROUPS


def tables(path: str | Path | None = None) -> dict[str, Any]:
    return ObjectTables.from_json(path).raw


def f_bin_edges(path: str | Path | None = None) -> np.ndarray:
    return ObjectTables.from_json(path).edges


def num_bins(path: str | Path | None = None) -> int:
    return ObjectTables.from_json(path).num_bins


def group_of(object_class: str, path: str | Path | None = None) -> str:
    return ObjectTables.from_json(path).group_of(object_class)


def group_index(group: str, path: str | Path | None = None) -> int:
    return ObjectTables.from_json(path).group_index(group)


def height_prior(group: str, path: str | Path | None = None) -> tuple[float, float]:
    return ObjectTables.from_json(path).height_prior(group)


def level_interval(scheme: str, level: int, path: str | Path | None = None) -> tuple[float, float]:
    return ObjectTables.from_json(path).level_interval(scheme, level)


def point_interval(f: float, tol: float | None = None, path: str | Path | None = None) -> tuple[float, float]:
    return ObjectTables.from_json(path).point_interval(f, tol)


def provenance(scheme: str, path: str | Path | None = None) -> str:
    return ObjectTables.from_json(path).provenance(scheme)
