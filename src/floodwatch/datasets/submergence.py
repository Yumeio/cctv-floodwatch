"""PyTorch dataset over the submergence manifest (FloodDET + STURM crops, v1 RGB & v2 RGBM+geom)."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from floodwatch.config.paths import get_paths, resolve_asset
from floodwatch.domain.tables import GROUPS

SOURCES = ("flooddet", "sturm", "extra")
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def manifest_path(data_dir: str | Path | None = None) -> Path:
    base = Path(data_dir) if data_dir is not None else (get_paths().processed / "submergence")
    if not base.is_dir() and data_dir is None:
        legacy = get_paths().processed / "severity_cm"
        if legacy.is_dir():
            base = legacy
    return base / "manifest.csv"


def load_manifest(
    data_dir: str | Path | None = None,
    sources: list[str] | tuple[str, ...] | None = None,
    splits: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with open(manifest_path(data_dir), encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if sources and row["source"] not in sources:
                continue
            if splits and row["split"] not in splits:
                continue
            rows.append(row)
    return rows


def square_pad(img: Image.Image, size: int = 256) -> Image.Image:
    """Letterbox to a square and resize without clipping the waterline at the bottom."""
    if img.width == img.height:
        return img.resize((size, size), Image.Resampling.BICUBIC)
    side = max(img.size)
    fill = img.resize((1, 1), Image.Resampling.BILINEAR).getpixel((0, 0))
    return ImageOps.pad(img, (side, side), color=fill, method=Image.Resampling.BICUBIC).resize(
        (size, size), Image.Resampling.BICUBIC
    )


def train_tf(size: int = 224) -> transforms.Compose:
    """Waterline-preserving training augmentation (never bottom-crops feet/tyres)."""
    return transforms.Compose(
        [
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.25, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )


def eval_tf(size: int = 224, *, center_crop: bool = False) -> transforms.Compose:
    resize_op: Any = (
        transforms.CenterCrop(size)
        if center_crop
        else transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC)
    )
    return transforms.Compose(
        [
            resize_op,
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )


class SubmergenceDataset(Dataset):
    """Item: ``(x, group_idx, f_lo, f_hi, weight, source_idx, row_idx, geom)``."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        train: bool = False,
        weights: dict[str, float] | None = None,
        *,
        channels: str = "rgb",
        size: int = 224,
        mask_dropout: float = 0.15,
        geom_dim: int = 3,
    ):
        self.rows = rows
        self.weights = weights or {}
        self.channels = channels
        self.size = int(size)
        self.train = bool(train)
        self.mask_dropout = float(mask_dropout)
        self.geom_dim = int(geom_dim)
        self.tf = train_tf(self.size) if train else eval_tf(self.size)
        self.paths = get_paths()

    def __len__(self) -> int:
        return len(self.rows)

    def _load_mask_channel(self, row: dict[str, Any]) -> torch.Tensor:
        mp = row.get("mask_path")
        if not mp:
            return torch.zeros((1, self.size, self.size), dtype=torch.float32)
        resolved = resolve_asset(mp, self.paths)
        if not resolved.is_file():
            return torch.zeros((1, self.size, self.size), dtype=torch.float32)
        with Image.open(resolved) as m_im:
            sq = square_pad(m_im.convert("L"), self.size)
            arr = (np.asarray(sq, dtype=np.float32) > 127.0).astype(np.float32)[None, ...]
        return torch.from_numpy(arr)

    def __getitem__(self, i: int):
        r = self.rows[i]
        crop_path = resolve_asset(r["crop_path"], self.paths)
        with Image.open(crop_path) as im:
            sq = square_pad(im.convert("RGB"), max(self.size, 256))
            x = self.tf(sq)
        if self.channels == "rgbm":
            if self.train and self.mask_dropout > 0.0 and random.random() < self.mask_dropout:
                m_ch = torch.zeros((1, self.size, self.size), dtype=torch.float32)
            else:
                m_ch = self._load_mask_channel(r)
            x = torch.cat([x, m_ch], dim=0)
        w = float(self.weights.get(r["source"], float(r.get("weight") or 1.0)))
        geom_vals = [
            float(r.get("aspect_ratio") or 1.0),
            float(r.get("rel_height") or 0.25),
            float(r.get("water_contact") or 0.5),
        ]
        if self.geom_dim >= 5:
            geom_vals.extend(
                [
                    float(r.get("bottom_y_norm") or 0.75),
                    float(r.get("box_water_ratio") or geom_vals[2]),
                ]
            )
        geom = torch.tensor(geom_vals[: self.geom_dim], dtype=torch.float32)
        src_name = r["source"] if r["source"] in SOURCES else "extra"
        return (
            x,
            GROUPS.index(r["group"]),
            float(r["f_lo"]),
            float(r["f_hi"]),
            w,
            SOURCES.index(src_name),
            i,
            geom,
        )
