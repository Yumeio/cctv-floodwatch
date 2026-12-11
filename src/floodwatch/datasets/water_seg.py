"""PyTorch dataset for v1 SegFormer multi-task water segmentation + presence training."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

from floodwatch.config.paths import get_paths, resolve_asset

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def load_water_manifest(data_dir: str | Path | None = None, split: str | None = None) -> list[dict[str, str]]:
    base = Path(data_dir) if data_dir is not None else (get_paths().processed / "water_seg")
    rows: list[dict[str, str]] = []
    with open(base / "manifest.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if split is not None and row["split"] != split:
                continue
            rows.append(row)
    return rows


def _apply_reflective_water_aug(img: Image.Image, mask_arr: np.ndarray) -> Image.Image:
    """Simulate shallow sky/building-reflective water sheen inside ``mask_arr > 0`` pixels.

    Preserves exact mask geometry while teaching the segmentation decoder that bright,
    low-saturation sky reflections on urban asphalt are still floodwater.
    """
    if float(mask_arr.mean()) < 0.002:
        return img
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]
    m_bin = (mask_arr > 0.5).astype(np.float32)
    # Feather mask slightly inside the water boundary so transitions stay realistic.
    m_pil = Image.fromarray((m_bin * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.5))
    w_soft = (np.asarray(m_pil, dtype=np.float32) / 255.0) * m_bin

    # Mix vertical-flip blurred sky/scene reflection with bright desaturated sky highlight.
    flipped = np.flipud(arr)
    refl_pil = Image.fromarray(np.clip(flipped, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius=random.uniform(2.0, 5.0))
    )
    refl = np.asarray(refl_pil, dtype=np.float32)

    base_luma = random.uniform(175.0, 242.0)
    tint = np.array(
        [
            base_luma + random.uniform(-10.0, 8.0),
            base_luma + random.uniform(-6.0, 8.0),
            base_luma + random.uniform(0.0, 14.0),
        ],
        dtype=np.float32,
    )
    grad_y = np.linspace(random.uniform(0.85, 1.08), random.uniform(0.68, 0.96), h, dtype=np.float32)[:, None, None]
    sky_layer = np.clip(tint[None, None, :] * grad_y, 0.0, 255.0)

    sky_mix = random.uniform(0.45, 0.85)
    target = sky_mix * sky_layer + (1.0 - sky_mix) * refl
    alpha = random.uniform(0.32, 0.72) * w_soft[:, :, None]
    out = (1.0 - alpha) * arr + alpha * target
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


class WaterPresenceDataset(Dataset):
    """Returns ``(image_tensor[3,H,W], mask_tensor[1,H,W], presence_target, has_mask, has_presence, source)``."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        size: tuple[int, int] = (512, 512),
        train: bool = False,
        night_prob: float = 0.20,
        reflective_prob: float = 0.0,
    ):
        self.rows = rows
        self.size = (int(size[0]), int(size[1]))
        self.train = train
        self.night_prob = float(night_prob)
        self.reflective_prob = float(reflective_prob)
        self.paths = get_paths()
        self.to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])
        self.jitter = transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img_path = resolve_asset(r["image"], self.paths)
        with Image.open(img_path) as im:
            img = im.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)

        mask_path = r.get("mask") or ""
        has_mask = bool(mask_path)
        if has_mask:
            resolved_mask = resolve_asset(mask_path, self.paths)
            if resolved_mask.is_file():
                with Image.open(resolved_mask) as m_im:
                    m_resized = m_im.convert("L").resize(self.size, Image.Resampling.NEAREST)
                    mask_arr = (np.asarray(m_resized) > 0).astype(np.float32)
            else:
                has_mask = False
                mask_arr = np.zeros((self.size[1], self.size[0]), dtype=np.float32)
        else:
            mask_arr = np.zeros((self.size[1], self.size[0]), dtype=np.float32)

        if self.train:
            if random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask_arr = np.fliplr(mask_arr).copy()
            img = self.jitter(img)
            if has_mask and self.reflective_prob > 0.0 and random.random() < self.reflective_prob:
                img = _apply_reflective_water_aug(img, mask_arr)
            if random.random() < self.night_prob:
                # Simulate low-light / glare / rain blur without altering mask geometry.
                arr = np.asarray(img, dtype=np.float32) * random.uniform(0.35, 0.70)
                img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
                if random.random() < 0.4:
                    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))

        x = self.to_tensor(img)
        m_t = torch.from_numpy(mask_arr).unsqueeze(0)
        wf = float(r.get("water_fraction") or float(mask_arr.mean()))
        is_flooded = 1.0 if (r.get("label") in ("water", "flooded") or wf > 0.0) else 0.0
        hp_raw = r.get("has_presence")
        has_presence = True if hp_raw in (None, "") else str(hp_raw).strip().lower() not in ("0", "false", "no")
        return (
            x,
            m_t,
            torch.tensor(is_flooded, dtype=torch.float32),
            torch.tensor(has_mask, dtype=torch.bool),
            torch.tensor(has_presence, dtype=torch.bool),
            r.get("source", ""),
        )
