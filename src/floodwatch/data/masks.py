"""Water-mask utilities shared across dataset builders and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


def water_fraction(mask_path: Path) -> tuple[float, tuple[int, int]]:
    with Image.open(mask_path) as image:
        arr = np.asarray(image.convert("L"))
    return float((arr > 0).mean()), (arr.shape[1], arr.shape[0])


def region_water_fraction(mask: np.ndarray, box: Sequence[float]) -> tuple[float, int, int]:
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0, 0
    region = mask[y1:y2, x1:x2]
    pixels = int(region.size)
    wet = int((region == 1).sum())
    return (wet / pixels if pixels else 0.0), wet, pixels


def fraction_bin(value: float) -> str:
    if value <= 0.0:
        return "0"
    if value < 0.01:
        return "0-1%"
    if value < 0.05:
        return "1-5%"
    if value < 0.20:
        return "5-20%"
    return ">20%"
