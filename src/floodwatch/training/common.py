"""Shared training helpers: deterministic seeds, device selection, AMP dtype, run dirs."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from floodwatch.config.paths import SEED, get_paths


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name if name not in ("0", "1") else f"cuda:{name}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(dev: torch.device) -> torch.dtype:
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if dev.type == "cuda":
        return torch.float16
    return torch.float32


def run_dir(name: str) -> Path:
    paths = get_paths()
    paths.ensure_dirs()
    path = paths.runs / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def best_weights(path: Path, *, yolo: bool = False) -> Path:
    if yolo:
        best = Path(path) / "weights" / "best.pt"
        last = Path(path) / "weights" / "last.pt"
    else:
        best = Path(path) / "best.pt"
        last = Path(path) / "last.pt"
    return best if best.exists() else last
