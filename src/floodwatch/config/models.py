"""Model weight locations resolved dynamically against ``FLOODWATCH_MODELS``."""

from __future__ import annotations

from pathlib import Path

from floodwatch.config.paths import get_paths


def models_root() -> Path:
    return get_paths().models


def manifest_path() -> Path:
    return models_root() / "manifest.json"


def pretrained_dir() -> Path:
    return models_root() / "pretrained"


def pretrained_detector_weights() -> Path:
    return pretrained_dir() / "yolo26n.pt"


def pretrained_cls_weights() -> Path:
    return pretrained_dir() / "yolo26n-cls.pt"


def pretrained_sem_weights() -> Path:
    return pretrained_dir() / "yolo26n-sem.pt"
