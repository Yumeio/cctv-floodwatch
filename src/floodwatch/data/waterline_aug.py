"""Synthetic bottom-waterline occlusion augmentation for dry traffic/CCTV datasets.

Simulates turbid floodwater covering the lower portion of a street frame so object
detectors trained on dry-road datasets (e.g. VisDrone, BDD100K, OpenImages) retain
high recall when tyres, legs, and bollard bases are submerged.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
from PIL import Image


def apply_waterline_occlusion(
    image: Image.Image,
    yolo_boxes: list[tuple[int, float, float, float, float]],
    *,
    water_top_ratio: float | None = None,
    rng: random.Random | None = None,
    min_visible_height_ratio: float = 0.30,
) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]:
    """Composite a turbid reflective water band over the bottom of ``image``.

    Parameters
    ----------
    image:
        Input RGB PIL image.
    yolo_boxes:
        List of ``(cls_id, cx, cy, bw, bh)`` normalised to ``[0, 1]``.
    water_top_ratio:
        Vertical fraction ``y / H`` where the waterline starts (default random in ``[0.52, 0.80]``).
    min_visible_height_ratio:
        Drop objects whose visible portion above the waterline is smaller than this fraction
        of their original height (avoids teaching impossible fully-submerged labels).
    """
    r = rng or random.Random()
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return image, list(yolo_boxes)

    y_ratio = float(water_top_ratio) if water_top_ratio is not None else r.uniform(0.52, 0.80)
    y_ratio = min(max(y_ratio, 0.35), 0.90)
    y0 = int(round(y_ratio * h))

    # Build a slightly rippled waterline edge along x.
    xs = np.arange(w, dtype=np.float32)
    amp = r.uniform(1.0, max(2.0, 0.008 * h))
    freq = r.uniform(1.0, 3.5) * 2.0 * math.pi / max(float(w), 1.0)
    phase = r.uniform(0.0, 2.0 * math.pi)
    ripple = np.round(amp * np.sin(freq * xs + phase)).astype(np.int32)
    ys = np.arange(h, dtype=np.int32)[:, None]
    edge_y = np.clip(y0 + ripple[None, :], 0, h - 1)
    water_mask = ys >= edge_y

    # Subtle vertical reflection from pixels immediately above the waterline + muddy brown/grey tint.
    band_h = max(1, h - y0)
    src_top = max(0, y0 - band_h)
    above = rgb[src_top:y0, :, :]
    if above.shape[0] > 0:
        reflected = above[::-1, :, :]
        if reflected.shape[0] < band_h:
            pad_n = band_h - reflected.shape[0]
            reflected = np.concatenate([reflected, np.repeat(reflected[-1:, :, :], pad_n, axis=0)], axis=0)
        reflected = reflected[:band_h]
    else:
        reflected = np.zeros((band_h, w, 3), dtype=np.float32)

    # Turbid urban floodwater palette (brownish-olive / grey-blue depending on ambient luma).
    ambient = float(rgb.mean())
    tint_choices = [
        np.array([92.0, 84.0, 66.0], dtype=np.float32),   # muddy brown
        np.array([78.0, 82.0, 74.0], dtype=np.float32),   # murky olive-grey
        np.array([62.0, 72.0, 82.0], dtype=np.float32),   # overcast/rain grey-blue
    ]
    base_tint = r.choice(tint_choices) * np.clip(ambient / 120.0, 0.45, 1.25)
    alpha_tint = r.uniform(0.55, 0.80)
    alpha_refl = r.uniform(0.15, 0.35)

    out = rgb.copy()
    sub = out[y0:, :, :]
    depth_grad = np.linspace(0.85, 1.10, band_h, dtype=np.float32)[:, None, None]
    noise = np.random.default_rng(r.randint(0, 2**31 - 1)).normal(0.0, 4.0, size=sub.shape).astype(np.float32)
    water_rgb = np.clip(
        (1.0 - alpha_tint - alpha_refl) * sub
        + alpha_refl * reflected
        + alpha_tint * base_tint[None, None, :] * depth_grad
        + noise,
        0.0,
        255.0,
    )
    out[y0:, :, :] = water_rgb

    # Soft blend around the rippled waterline seam (3px feather).
    dist = (ys - edge_y).astype(np.float32)
    feather = np.clip((dist + 2.0) / 4.0, 0.0, 1.0)[..., None]
    blended = rgb * (1.0 - feather) + out * feather
    blended = np.where(water_mask[..., None] | (dist[..., None] >= -2.0), blended, rgb)

    kept_boxes: list[tuple[int, float, float, float, float]] = []
    for cid, cx, cy, bw, bh in yolo_boxes:
        by1 = cy - 0.5 * bh
        by2 = cy + 0.5 * bh
        if by1 >= y_ratio:
            # Completely below waterline -> skip submerged ghost box.
            continue
        vis_bottom = min(by2, y_ratio + 0.02)
        vis_h = max(0.0, vis_bottom - by1)
        if bh > 0.0 and (vis_h / bh) < min_visible_height_ratio:
            continue
        # Keep the visible upper-body / partially-submerged box (clamped slightly below waterline).
        new_y2 = min(by2, y_ratio + 0.04) if by2 > y_ratio else by2
        new_bh = max(new_y2 - by1, 1e-4)
        new_cy = by1 + 0.5 * new_bh
        kept_boxes.append((int(cid), float(cx), float(new_cy), float(bw), float(new_bh)))

    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8)), kept_boxes


def parse_yolo_label_lines(lines: list[str]) -> list[tuple[int, float, float, float, float]]:
    out: list[tuple[int, float, float, float, float]] = []
    for ln in lines:
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        out.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return out


def format_yolo_label_lines(boxes: list[tuple[int, float, float, float, float]]) -> list[str]:
    return [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in boxes]


def augment_yolo_sample(
    image_path: Any,
    label_lines: list[str],
    *,
    rng: random.Random | None = None,
) -> tuple[Image.Image, list[str]]:
    """Convenience wrapper taking an image path and YOLO txt lines."""
    with Image.open(image_path) as im:
        boxes = parse_yolo_label_lines(label_lines)
        aug_im, aug_boxes = apply_waterline_occlusion(im, boxes, rng=rng)
    return aug_im, format_yolo_label_lines(aug_boxes)
