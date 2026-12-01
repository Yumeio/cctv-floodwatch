"""Structural protocols for swappable model stages and segmenters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from PIL import Image


@runtime_checkable
class Segmenter(Protocol):
    backend: str | None

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Return ``{"mask": uint8[H,W], "fraction": float, "backend": str}``."""


@runtime_checkable
class SceneStage(Protocol):
    def __call__(self, image: Image.Image) -> dict[str, Any]:
        """Return ``{"presence": float|None, "water_fraction": float|None, "water_mask": ndarray|None}``."""


@runtime_checkable
class DetectorStage(Protocol):
    def __call__(self, image: Image.Image) -> list[dict[str, Any]]:
        """Return ``[{"cls": str, "conf": float, "box": [x0,y0,x1,y1], "source": str}]``."""


@runtime_checkable
class SubmergenceStage(Protocol):
    def __call__(
        self,
        crops: Sequence[Image.Image],
        groups: Sequence[str],
        *,
        water_crops: Sequence[np.ndarray] | None = None,
        geom_features: Sequence[Sequence[float]] | None = None,
    ) -> np.ndarray:
        """Return bin probabilities ``[N, num_bins]`` over submerged-height fraction ``f``."""
