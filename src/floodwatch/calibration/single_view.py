"""Single-view scale: infer a vertical segment height from a known-height reference object nearby."""

from __future__ import annotations

DEFAULT_HEIGHT_CM: dict[str, float] = {
    "person": 168.0,
    "car": 150.0,
    "truck": 300.0,
    "bus": 300.0,
}


def infer_height(reference_height_cm: float, segment_px: float, reference_px: float) -> float:
    if segment_px <= 0 or reference_px <= 0:
        raise ValueError("segment_px and reference_px must be > 0")
    return float(reference_height_cm) * float(segment_px) / float(reference_px)


def select_references(
    detections: list[dict],
    base_xy: tuple[float, float] | list[float],
    class_name: str,
    *,
    max_dx: float = 30.0,
    max_dy: float = 15.0,
    min_px: float = 10.0,
) -> list[dict]:
    bx, by = float(base_xy[0]), float(base_xy[1])
    out = []
    for det in detections:
        if det.get("cls") != class_name:
            continue
        box = det.get("box")
        if not box or len(box) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        height = y1 - y0
        if height < min_px:
            continue
        center = 0.5 * (x0 + x1)
        if abs(center - bx) <= max_dx and abs(y1 - by) <= max_dy:
            out.append({**det, "reference_px": height, "dx": center - bx, "dy": y1 - by})
    return out
