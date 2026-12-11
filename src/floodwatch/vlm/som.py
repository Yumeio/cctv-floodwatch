"""Set-of-Mark (SoM) image preparation and lightweight base64 encoding for edge VLMs."""

from __future__ import annotations

import base64
import io
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

CYAN_CONTOUR_RGB = (0, 229, 255)
BOX_COLOR_RGB = (255, 220, 0)
TARGET_BOX_RGB = (255, 64, 64)


def resize_max_edge(image: Image.Image, max_edge_px: int = 512) -> tuple[Image.Image, float]:
    """Resize RGB image so ``max(width, height) <= max_edge_px``; returns ``(img, scale)``."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest <= max_edge_px or max_edge_px <= 0:
        return rgb.copy(), 1.0
    scale = float(max_edge_px) / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return rgb.resize((nw, nh), Image.Resampling.BILINEAR), scale


def _binary_mask_2d(water_mask: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(water_mask)
    if arr.ndim == 3:
        arr = arr.argmax(0) if arr.shape[0] <= 4 else arr[..., 0]
    if arr.ndim != 2:
        return None
    return (arr > 0.5).astype(np.uint8) if np.issubdtype(arr.dtype, np.floating) else (arr > 0).astype(np.uint8)


def _draw_mask_contour(rgb_img: Image.Image, water_mask: np.ndarray) -> Image.Image:
    """Draw a thin 2px cyan contour around the segmented water mask using pure NumPy."""
    mask = _binary_mask_2d(water_mask)
    if mask is None or mask.size == 0 or not mask.any():
        return rgb_img
    w, h = rgb_img.size
    mask_img = Image.fromarray(mask * 255, mode="L").resize((w, h), Image.Resampling.NEAREST)
    m = np.asarray(mask_img, dtype=np.uint8) > 127

    # 4-connected inner boundary, dilated by 1 px for crisp visibility after JPEG compression.
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    edge = m & (~eroded)
    if not edge.any():
        return rgb_img
    ep = np.pad(edge, 1, mode="constant", constant_values=False)
    thick = edge | ep[:-2, 1:-1] | ep[2:, 1:-1] | ep[1:-1, :-2] | ep[1:-1, 2:]

    arr = np.asarray(rgb_img, dtype=np.uint8).copy()
    arr[thick] = CYAN_CONTOUR_RGB
    return Image.fromarray(arr, mode="RGB")


def prepare_som_image(
    image: Image.Image,
    *,
    water_mask: np.ndarray | None = None,
    detections: Sequence[dict[str, Any]] | None = None,
    max_edge_px: int = 512,
    draw_water_contour: bool = True,
    draw_boxes: bool = True,
) -> Image.Image:
    """Build a Set-of-Mark RGB image sized cleanly for 4 GB VRAM edge VLMs."""
    canvas, scale = resize_max_edge(image, max_edge_px=max_edge_px)
    if draw_water_contour and water_mask is not None:
        canvas = _draw_mask_contour(canvas, water_mask)

    if draw_boxes and detections:
        draw = ImageDraw.Draw(canvas)
        for idx, det in enumerate(detections, start=1):
            box = det.get("box") or det.get("box_xyxy")
            if not box or len(box) != 4:
                continue
            x0, y0, x1, y1 = [float(v) * scale for v in box]
            draw.rectangle([x0, y0, x1, y1], outline=BOX_COLOR_RGB, width=2)
            label = f"#{idx} {det.get('class') or det.get('group') or ''}".strip()
            tx, ty = max(0.0, x0), max(0.0, y0 - 12.0)
            draw.rectangle([tx, ty, tx + max(24.0, len(label) * 6.5), ty + 12.0], fill=(0, 0, 0))
            draw.text((tx + 2.0, ty + 1.0), label, fill=BOX_COLOR_RGB)
    return canvas


def compose_audit_pair(
    source_image: Image.Image | None,
    crop_image: Image.Image,
    *,
    box: Sequence[float] | None = None,
    panel_size: int = 256,
) -> Image.Image:
    """Compose a compact side-by-side ``[scene+box | crop]`` pair for offline crop auditing."""
    right, _ = resize_max_edge(crop_image, max_edge_px=panel_size)
    if source_image is None:
        return right

    left, scale = resize_max_edge(source_image, max_edge_px=panel_size)
    if box is not None and len(box) == 4:
        draw = ImageDraw.Draw(left)
        x0, y0, x1, y1 = [float(v) * scale for v in box]
        draw.rectangle([x0, y0, x1, y1], outline=TARGET_BOX_RGB, width=2)

    gap = 6
    out_w = left.width + gap + right.width
    out_h = max(left.height, right.height)
    canvas = Image.new("RGB", (out_w, out_h), (24, 24, 24))
    canvas.paste(left, (0, (out_h - left.height) // 2))
    canvas.paste(right, (left.width + gap, (out_h - right.height) // 2))
    return canvas


def image_to_data_url(image: Image.Image, *, jpeg_quality: int = 85) -> str:
    """Encode a PIL RGB image to a compact JPEG data URL for OpenAI-compatible VLM APIs."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
