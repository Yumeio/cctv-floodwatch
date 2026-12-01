"""COCO helpers and ordinal level mapping for FloodDET."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS

SPLITS = ["train", "val", "test"]
BAND_OF = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4, 9: 4, 10: 4}
BAND_NAMES = ("b0", "b1", "b2", "b3", "b4")


def band_of(level: int | None) -> str | None:
    if level is None:
        return None
    if level not in BAND_OF:
        raise ValueError(f"FloodDET level must be in 0..10, got {level}")
    return BAND_NAMES[BAND_OF[level]]


def load_coco(split: str, root: Path | None = None) -> dict[str, Any]:
    base = root or DATASET_SPECS["flooddet"].path
    path = base / "Annotations" / f"{split}.json"
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def parse_category(category: dict[str, Any]) -> dict[str, Any]:
    name = category["name"]
    if name == "flood":
        return {"object_type": "flood", "level": None, "band": "flood"}
    object_type, level_text = name.rsplit("_level_", 1)
    level = int(level_text)
    return {"object_type": object_type, "level": level, "band": band_of(level)}


def clip_bbox(bbox: list[float] | tuple[float, ...], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, bw, bh = (float(v) for v in bbox)
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + bw), min(float(height), y + bh)
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)
