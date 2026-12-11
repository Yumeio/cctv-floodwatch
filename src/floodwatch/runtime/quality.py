"""Frame quality gate (blur, exposure, contrast, occlusion, decode failure)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _to_bgr(source: Any) -> np.ndarray | None:
    if isinstance(source, (str, Path)):
        try:
            data = np.fromfile(str(source), dtype=np.uint8)
        except OSError:
            return None
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if isinstance(source, np.ndarray):
        img = source
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 3 and img.shape[2] == 3:
            return img
        return None
    try:
        arr = np.asarray(source.convert("RGB"))
    except Exception:
        return None
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _failed(reason: str) -> dict[str, Any]:
    return {
        "quality_ok": False,
        "hard_reject": True,
        "flags": [reason],
        "null_reason": reason,
        "metrics": {},
    }


def assess(
    source: Any,
    blur_threshold: float = 30.0,
    dark_threshold: float = 40.0,
    bright_threshold: float = 220.0,
    contrast_threshold: float = 15.0,
) -> dict[str, Any]:
    img = _to_bgr(source)
    if img is None:
        return _failed("decode_failed")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    std = float(gray.std())
    dark_fraction = float((gray < 25).mean())
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float((edges > 0).mean())

    flags: list[str] = []
    if lap_var < blur_threshold:
        flags.append("blur")
    if mean < dark_threshold:
        flags.append("dark")
    if mean > bright_threshold:
        flags.append("overexposed")
    if std < contrast_threshold:
        flags.append("low_contrast")
    if edge_density < 0.002:
        flags.append("no_texture")

    possible_occlusion = std < 3.0 and edge_density < 0.0005 and 40.0 <= mean < 250.0
    if possible_occlusion:
        flags.append("possible_occlusion")

    hard_reject = "possible_occlusion" in flags
    return {
        "quality_ok": not hard_reject,
        "hard_reject": hard_reject,
        "flags": flags,
        "null_reason": "occluded" if possible_occlusion else None,
        "metrics": {
            "laplacian_var": round(lap_var, 3),
            "brightness_mean": round(mean, 3),
            "contrast_std": round(std, 3),
            "dark_fraction": round(dark_fraction, 4),
            "edge_density": round(edge_density, 5),
            "is_night": mean < dark_threshold,
        },
    }


def assess_image(image: Any) -> dict[str, Any]:
    return assess(image)
