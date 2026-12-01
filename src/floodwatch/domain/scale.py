"""Centimetre depth scale mapping cm -> warning level (b0-b4)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from floodwatch.config.paths import get_paths


@dataclass(frozen=True)
class DepthScale:
    upper_edges_cm: tuple[float, ...]
    names: tuple[str, ...]
    labels_vi: tuple[str, ...]
    version: int = 1

    @classmethod
    def from_json(cls, path: str | Path | None = None) -> DepthScale:
        target = Path(path) if path is not None else (get_paths().configs / "levels.json")
        data = json.loads(target.read_text(encoding="utf-8"))
        edges = tuple(float(v) for v in data["upper_edges_cm"])
        names = tuple(str(v) for v in data["names"])
        labels_vi = tuple(str(v) for v in data["labels_vi"])
        if len(names) != len(edges) + 1 or len(labels_vi) != len(names):
            raise ValueError(f"invalid level scale dimensions in {target}")
        return cls(
            upper_edges_cm=edges,
            names=names,
            labels_vi=labels_vi,
            version=int(data.get("version", 1)),
        )

    def level_of_cm(self, cm: float) -> int:
        if cm is None:
            raise ValueError("cm is None")
        val = float(cm)
        if val <= self.upper_edges_cm[0]:
            return 0
        for idx, edge in enumerate(self.upper_edges_cm[1:], start=1):
            if val <= edge:
                return idx
        return len(self.upper_edges_cm)

    def level_name_of_cm(self, cm: float) -> str:
        return self.names[self.level_of_cm(cm)]

    def level_block(self, cm: float, p: float | None = None) -> dict:
        idx = self.level_of_cm(cm)
        lo = 0.0 if idx == 0 else self.upper_edges_cm[idx - 1]
        hi = self.upper_edges_cm[idx] if idx < len(self.upper_edges_cm) else None
        return {
            "id": idx,
            "name": self.names[idx],
            "label_vi": self.labels_vi[idx],
            "range_cm": [lo, hi],
            "p": p,
        }

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "upper_edges_cm": list(self.upper_edges_cm),
            "names": list(self.names),
            "labels_vi": list(self.labels_vi),
        }


def levels_config(path: str | Path | None = None) -> dict:
    return DepthScale.from_json(path).to_dict()


def level_names(path: str | Path | None = None) -> tuple[str, ...]:
    return DepthScale.from_json(path).names


def level_of_cm(cm: float, path: str | Path | None = None) -> int:
    return DepthScale.from_json(path).level_of_cm(cm)


def level_name_of_cm(cm: float, path: str | Path | None = None) -> str:
    return DepthScale.from_json(path).level_name_of_cm(cm)
