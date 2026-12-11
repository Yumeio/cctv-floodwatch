"""Shared pytest fixtures for FloodWatch unit and integration tests."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def rgb_image() -> Image.Image:
    arr = np.full((240, 320, 3), 120, dtype=np.uint8)
    arr[120:, :, 2] = 200
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def wet_mask() -> np.ndarray:
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[140:, :] = 1
    return mask


def make_quantile_vec(p50: float, half_80: float = 10.0) -> list[float]:
    levels = [round(0.05 * i, 2) for i in range(1, 20)]
    return [max(0.0, p50 + (lv - 0.5) / 0.4 * half_80) for lv in levels]
