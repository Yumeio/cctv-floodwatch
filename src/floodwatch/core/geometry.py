"""Bounding-box and crop geometry shared by builders, evaluation and inference."""

from __future__ import annotations

from collections.abc import Iterable

from PIL import Image

BoxXYWH = tuple[float, float, float, float]
BoxXYXY = tuple[float, float, float, float]


def clip_xywh(bbox: Iterable[float], width: int, height: int) -> BoxXYWH:
    x, y, bw, bh = [float(v) for v in bbox]
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + bw), min(float(height), y + bh)
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def xywh_to_xyxy(bbox: Iterable[float]) -> BoxXYXY:
    x, y, w, h = [float(v) for v in bbox]
    return x, y, x + w, y + h


def expand_box(
    bbox: Iterable[float],
    width: int,
    height: int,
    context: float = 0.35,
) -> BoxXYXY:
    """Expand an ``xyxy`` box by ``context`` on each side, clipped to the image."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    pad_x = (x2 - x1) * float(context)
    pad_y = (y2 - y1) * float(context)
    return (
        max(0.0, x1 - pad_x),
        max(0.0, y1 - pad_y),
        min(float(width), x2 + pad_x),
        min(float(height), y2 + pad_y),
    )


def box_area(bbox: Iterable[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersection_area(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def iou_xyxy(a: Iterable[float], b: Iterable[float]) -> float:
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return float(inter / union) if union > 0.0 else 0.0


def square_crop_box(
    bbox: Iterable[float],
    image_size: tuple[int, int],
    context: float = 0.18,
) -> BoxXYXY | None:
    """Square crop centred on ``bbox``, as used by the severity classifier."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    width, height = image_size
    bw, bh = x2 - x1, y2 - y1
    if bw < 2 or bh < 2:
        return None
    side = max(bw, bh) * (1 + 2 * context)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a = max(0, int(cx - side / 2))
    b = max(0, int(cy - side / 2))
    c = min(width, int(cx + side / 2))
    d = min(height, int(cy + side / 2))
    if c - a < 2 or d - b < 2:
        return None
    return float(a), float(b), float(c), float(d)


def crop_square(
    image: Image.Image,
    bbox: Iterable[float],
    context: float = 0.18,
) -> Image.Image | None:
    box = square_crop_box(bbox, image.size, context)
    if box is None:
        return None
    return image.crop(tuple(int(round(v)) for v in box))


def bbox_of_detection(det: dict) -> BoxXYXY | None:
    box = det.get("bbox_xyxy")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2
