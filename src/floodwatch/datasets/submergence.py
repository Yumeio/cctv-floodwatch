"""PyTorch dataset over the submergence manifest (FloodDET + STURM crops, v1 RGB/RGBM+geom)."""

from __future__ import annotations

import csv
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from floodwatch.config.paths import get_paths, resolve_asset
from floodwatch.domain.tables import ObjectTables

SOURCES = ("flooddet", "sturm", "synth", "extra")
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def _opt_float(val: Any, default: float) -> float:
    if val is None or str(val).strip() == "":
        return float(default)
    return float(val)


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


def square_pad(
    img: Image.Image,
    size: int = 256,
    *,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
    fill: Any = None,
) -> Image.Image:
    """Letterbox to a square and resize without clipping the waterline at the bottom."""
    if img.width == img.height:
        return img if img.size == (size, size) else img.resize((size, size), resample)
    side = max(img.size)
    if fill is None:
        if resample == Image.Resampling.NEAREST:
            fill = 0 if img.mode == "L" else (0, 0, 0)
        else:
            fill = img.resize((1, 1), Image.Resampling.BILINEAR).getpixel((0, 0))
    return ImageOps.pad(img, (side, side), color=fill, method=resample).resize(
        (size, size), resample
    )


def train_tf(size: int = 224, *, hflip: bool = True) -> transforms.Compose:
    """Waterline-preserving training augmentation (never bottom-crops feet/tyres)."""
    ops: list[Any] = [
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
    ]
    if hflip:
        ops.append(transforms.RandomHorizontalFlip(0.5))
    ops.extend(
        [
            transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.25, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )
    return transforms.Compose(ops)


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
        groups: Sequence[str] | None = None,
    ):
        self.rows = rows
        self.weights = weights or {}
        self.channels = channels
        self.size = int(size)
        self.train = bool(train)
        self.mask_dropout = float(mask_dropout)
        self.geom_dim = int(geom_dim)
        self.groups = tuple(groups) if groups is not None else ObjectTables.from_json().groups
        self.group_to_idx = {g: i for i, g in enumerate(self.groups)}
        # Handle horizontal flip explicitly inside __getitem__ so RGB and mask M stay spatially aligned.
        self.tf = train_tf(self.size, hflip=False) if train else eval_tf(self.size)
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
            sq = square_pad(m_im.convert("L"), self.size, resample=Image.Resampling.NEAREST, fill=0)
            arr = (np.asarray(sq, dtype=np.float32) > 0.0).astype(np.float32)[None, ...]
        return torch.from_numpy(arr)

    def __getitem__(self, i: int):
        r = self.rows[i]
        crop_path = resolve_asset(r["crop_path"], self.paths)
        do_flip = bool(self.train and random.random() < 0.5)
        with Image.open(crop_path) as im:
            sq = square_pad(im.convert("RGB"), self.size)
            if do_flip:
                sq = sq.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            x = self.tf(sq)
        if self.channels == "rgbm":
            if self.train and self.mask_dropout > 0.0 and random.random() < self.mask_dropout:
                m_ch = torch.zeros((1, self.size, self.size), dtype=torch.float32)
            else:
                m_ch = self._load_mask_channel(r)
                if do_flip:
                    m_ch = torch.flip(m_ch, dims=(-1,))
            x = torch.cat([x, m_ch], dim=0)
        w = float(self.weights.get(r["source"], _opt_float(r.get("weight"), 1.0)))
        geom_vals = [
            _opt_float(r.get("aspect_ratio"), 1.0),
            _opt_float(r.get("rel_height"), 0.25),
            _opt_float(r.get("water_contact"), 0.5),
        ]
        if self.geom_dim >= 5:
            geom_vals.extend(
                [
                    _opt_float(r.get("bottom_y_norm"), 0.75),
                    _opt_float(r.get("box_water_ratio"), geom_vals[2]),
                ]
            )
        geom = torch.tensor(geom_vals[: self.geom_dim], dtype=torch.float32)
        src_name = r["source"] if r["source"] in SOURCES else "extra"
        return (
            x,
            self.group_to_idx[r["group"]],
            float(r["f_lo"]),
            float(r["f_hi"]),
            w,
            SOURCES.index(src_name),
            i,
            geom,
        )


def _load_square_rgb_chw(path: Path, size: int = 224) -> np.ndarray:
    """Fast OpenCV decode + letterbox-square resize to ``uint8[3, size, size]`` RGB."""
    try:
        import cv2

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if h == w:
                if h != size:
                    interp = cv2.INTER_AREA if h > size else cv2.INTER_CUBIC
                    rgb = cv2.resize(rgb, (size, size), interpolation=interp)
            else:
                side = max(h, w)
                fill = np.rint(rgb.mean(axis=(0, 1))).astype(np.uint8)
                canvas = np.empty((side, side, 3), dtype=np.uint8)
                canvas[:] = fill
                y0, x0 = (side - h) // 2, (side - w) // 2
                canvas[y0 : y0 + h, x0 : x0 + w] = rgb
                interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
                rgb = cv2.resize(canvas, (size, size), interpolation=interp)
            return np.ascontiguousarray(rgb.transpose(2, 0, 1))
    except ImportError:
        pass
    with Image.open(path) as im:
        sq = square_pad(im.convert("RGB"), size)
        return np.ascontiguousarray(np.asarray(sq, dtype=np.uint8).transpose(2, 0, 1))


def preload_submergence_cache(
    rows: list[dict[str, Any]],
    *,
    weights: dict[str, float] | None = None,
    size: int = 224,
    workers: int = 4,
    geom_dim: int = 3,
    groups: Sequence[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Decode and pack ``rows`` into a contiguous ``uint8[N, 3, size, size]`` RAM tensor."""
    paths = get_paths()
    w_map = weights or {}
    grp_names = tuple(groups) if groups is not None else ObjectTables.from_json().groups
    grp_to_idx = {g: i for i, g in enumerate(grp_names)}
    n = len(rows)
    imgs = torch.empty((n, 3, size, size), dtype=torch.uint8)
    imgs_np = imgs.numpy()
    crop_paths = [resolve_asset(r["crop_path"], paths) for r in rows]

    def _fill(idx_path: tuple[int, Path]) -> None:
        idx, p = idx_path
        imgs_np[idx] = _load_square_rgb_chw(p, size=size)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_fill, enumerate(crop_paths)))

    geom_rows: list[list[float]] = []
    for r in rows:
        vals = [
            _opt_float(r.get("aspect_ratio"), 1.0),
            _opt_float(r.get("rel_height"), 0.25),
            _opt_float(r.get("water_contact"), 0.5),
        ]
        if geom_dim >= 5:
            vals.extend(
                [
                    _opt_float(r.get("bottom_y_norm"), 0.75),
                    _opt_float(r.get("box_water_ratio"), vals[2]),
                ]
            )
        geom_rows.append(vals[:geom_dim])

    return {
        "imgs": imgs,
        "groups": torch.tensor([grp_to_idx[r["group"]] for r in rows], dtype=torch.long),
        "f_lo": torch.tensor([float(r["f_lo"]) for r in rows], dtype=torch.float32),
        "f_hi": torch.tensor([float(r["f_hi"]) for r in rows], dtype=torch.float32),
        "weight": torch.tensor(
            [float(w_map.get(r["source"], _opt_float(r.get("weight"), 1.0))) for r in rows],
            dtype=torch.float32,
        ),
        "geom": torch.tensor(geom_rows, dtype=torch.float32),
    }
