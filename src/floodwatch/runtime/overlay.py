"""Responsive visual overlay for Schema 3.0 records (masks, boxes, segments, points, wrapped banner)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

DEFAULT_COLOR = (200, 200, 200)
GROUP_COLORS = {"person": (0, 0, 255), "car": (0, 200, 0), "large": (255, 120, 0), "twowheel": (0, 215, 255)}
WATER_COLOR = (255, 120, 0)
SEGMENT_COLOR = (0, 165, 255)
WATER_ALPHA = 0.35
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _resize_mask(mask: np.ndarray | None, width: int, height: int) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr.argmax(0) if arr.shape[0] <= 4 else arr[:, :, 0]
    if arr.shape[:2] != (height, width):
        arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_NEAREST)
    return (arr == 1).astype(np.uint8)


def _draw_water_mask(canvas: np.ndarray, mask: np.ndarray | None) -> None:
    if mask is None or not mask.any():
        return
    wet = mask.astype(bool)
    overlay = canvas.copy()
    overlay[wet] = WATER_COLOR
    blended = cv2.addWeighted(canvas, 1.0 - WATER_ALPHA, overlay, WATER_ALPHA, 0)
    canvas[wet] = blended[wet]


def banner_lines(record: dict[str, Any]) -> list[str]:
    fl, ab, dp, lv = record["flood"], record["abstain"], record["depth"], record["level"]

    def sc(v: Any) -> str:
        return "-" if v is None else f"{float(v):.2f}"

    scene = f"presence {sc(fl.get('presence_score'))} | water {sc(fl.get('water_fraction'))} | flood score {sc(fl.get('score'))}"
    if ab:
        head = f"ABSTAIN: {ab['reason']}"
        if ab.get("side") and ab.get("bound_cm") is not None:
            head += f" ({'<' if ab['side'] == 'below' else '>'} {ab['bound_cm']:g} cm at gauge)"
    elif dp is None:
        head = f"NOT FLOODED  ->  level {lv['name']}"
    else:
        cal = "calibrated" if dp["calibrated"] else "estimate, uncalibrated"
        ref = dp.get("reference") or {}
        gauge = ref.get("gauge")
        span = f"[{dp['interval_cm'][0]:.0f}-{dp['interval_cm'][1]:.0f}]"
        if gauge and dp["estimate_cm"] <= 0:
            head = f"WATER OFF THE ROAD  level {lv['name']}  (gauge {gauge['level_cm']:.0f} cm)"
        elif gauge:
            head = f"FLOODED  road ~{dp['estimate_cm']:.0f} cm  {span}  level {lv['name']}  (gauge {gauge['level_cm']:.0f} cm)"
        else:
            method = dp.get("method")
            if method == "static_segment":
                names = [s.get("name") for s in ref.get("segments") or [] if s.get("name")]
                where = f"at {names[0]} " if len(names) == 1 else "vertical refs "
            elif method == "fused":
                where = "object+vertical "
            else:
                where = "gauge " if ref else ""
            head = f"FLOODED  {where}~{dp['estimate_cm']:.0f} cm  {span}  level {lv['name']}  ({cal})"

    lines = [head, scene]
    temp = record.get("temporal")
    if isinstance(temp, dict) and temp.get("display_level"):
        trend = temp.get("trend") or "steady"
        ev_id = temp.get("active_event_id")
        ev_txt = f" | event #{ev_id}" if ev_id else ""
        lines.append(f"temporal: {temp['display_level']} ({trend}){ev_txt}")
    flags = record["quality"].get("flags") or []
    if flags:
        lines.append("flags: " + ", ".join(flags))
    return lines


def _wrap_lines(lines: list[str], font_scale: float, max_width_px: int) -> list[str]:
    wrapped: list[str] = []
    for line in lines:
        words = line.split(" ")
        cur = ""
        for w in words:
            cand = w if not cur else f"{cur} {w}"
            tw = cv2.getTextSize(cand, FONT, font_scale, 1)[0][0]
            if tw <= max_width_px or not cur:
                cur = cand
            else:
                wrapped.append(cur)
                cur = w
        if cur:
            wrapped.append(cur)
    return wrapped


def _draw_evidence(canvas: np.ndarray, evidence: list[dict[str, Any]], font_scale: float) -> None:
    height, width = canvas.shape[:2]
    for ev in evidence:
        x1, y1, x2, y2 = [int(round(v)) for v in ev["box"]]
        color = GROUP_COLORS.get(ev["group"], DEFAULT_COLOR)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        p10, p50, p90 = ev["interval_cm"]
        label = f"{ev['cls']} {p50:.0f}cm [{p10:.0f}-{p90:.0f}]"
        (tw, th), base = cv2.getTextSize(label, FONT, font_scale, 1)
        lx = min(max(x1, 0), max(width - tw - 6, 0))
        top = max(0, y1 - th - base - 4)
        cv2.rectangle(canvas, (lx, top), (min(width - 1, lx + tw + 6), top + th + base + 4), color, -1)
        cv2.putText(canvas, label, (lx + 3, top + th + 1), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def point_label(point: dict[str, Any]) -> str:
    depth = point["depth_cm"]
    if point["relation"] == "=" and depth < 0.5:
        return "dry"
    return f"{'' if point['relation'] == '=' else point['relation']}{depth:.0f} cm"


def _draw_reference_points(canvas: np.ndarray, reference: dict[str, Any] | None, font_scale: float) -> None:
    if not reference or not reference.get("points"):
        return
    height, width = canvas.shape[:2]
    frame = reference.get("frame_size") or [width, height]
    sx, sy = width / float(frame[0]), height / float(frame[1])
    for pt in reference["points"]:
        x, y = int(round(pt["xy"][0] * sx)), int(round(pt["xy"][1] * sy))
        label = point_label(pt)
        cv2.circle(canvas, (x, y), 4, (0, 0, 0), -1)
        cv2.circle(canvas, (x, y), 3, (255, 255, 255), -1)
        (tw, th), _ = cv2.getTextSize(label, FONT, font_scale, 1)
        tx = min(max(x + 7, 0), max(width - tw - 2, 0))
        cv2.putText(canvas, label, (tx, y + th // 2), FONT, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (tx, y + th // 2), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_segments(canvas: np.ndarray, reference: dict[str, Any] | None, font_scale: float) -> None:
    if not reference or not reference.get("segments"):
        return
    height, width = canvas.shape[:2]
    for seg in reference["segments"]:
        base, top = seg.get("base_xy"), seg.get("top_xy")
        if not (base and top):
            continue
        bx, by = int(round(base[0])), int(round(base[1]))
        tx, ty = int(round(top[0])), int(round(top[1]))
        cv2.line(canvas, (bx, by), (tx, ty), SEGMENT_COLOR, 2)
        cv2.circle(canvas, (bx, by), 4, (0, 0, 0), -1)
        cv2.circle(canvas, (bx, by), 3, (255, 255, 255), -1)
        cv2.circle(canvas, (tx, ty), 3, SEGMENT_COLOR, -1)
        wl = seg.get("waterline_y")
        if wl is not None and ty != by:
            t = (float(wl) - by) / (ty - by)
            wx, wy = int(round(bx + t * (tx - bx))), int(round(float(wl)))
            if 0 <= wx < width and 0 <= wy < height:
                cv2.line(canvas, (max(0, wx - 12), wy), (min(width - 1, wx + 12), wy), (0, 0, 0), 3)
                cv2.line(canvas, (max(0, wx - 12), wy), (min(width - 1, wx + 12), wy), (255, 255, 255), 1)
        depth, bound = seg.get("depth_cm"), seg.get("bound")
        if depth is None:
            label = str(seg.get("name") or "segment")
        else:
            prefix = ">=" if bound == "above" else ("<=" if bound == "below" else "")
            label = f"{seg.get('name') or 'segment'} {prefix}{float(depth):.0f}cm"
        (tw, th), base_line = cv2.getTextSize(label, FONT, font_scale, 1)
        lx = min(max(tx, 0), max(width - tw - 6, 0))
        ly = max(th + base_line + 4, ty - 6)
        cv2.rectangle(canvas, (lx, ly - th - base_line - 3), (min(width - 1, lx + tw + 6), ly + base_line), SEGMENT_COLOR, -1)
        cv2.putText(canvas, label, (lx + 3, ly), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_banner(canvas: np.ndarray, lines: list[str], font_scale: float) -> None:
    width = canvas.shape[1]
    wrapped = _wrap_lines(lines, font_scale, max(width - 28, 80))
    sizes = [cv2.getTextSize(t, FONT, font_scale, 1)[0] for t in wrapped]
    box_w = min(max(s[0] for s in sizes) + 20, max(width - 12, 60))
    lh = max(s[1] for s in sizes) + 8
    overlay = canvas.copy()
    cv2.rectangle(overlay, (6, 6), (6 + box_w, 6 + lh * len(wrapped) + 8), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.62, canvas, 0.38, 0, canvas)
    for i, t in enumerate(wrapped):
        cv2.putText(canvas, t, (12, 6 + lh * (i + 1)), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def annotate(image: Image.Image, record: dict[str, Any], water_mask: np.ndarray | None = None) -> np.ndarray:
    """Render Schema 3.0 record onto a BGR uint8 frame with responsive font scaling."""
    canvas = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    width = canvas.shape[1]
    banner_scale = float(np.clip(width / 960.0, 0.36, 0.62))
    label_scale = float(np.clip(width / 1100.0, 0.34, 0.52))
    _draw_water_mask(canvas, _resize_mask(water_mask, image.width, image.height))
    _draw_evidence(canvas, record.get("evidence") or [], label_scale)
    ref = (record.get("depth") or {}).get("reference")
    _draw_segments(canvas, ref, label_scale)
    _draw_reference_points(canvas, ref, label_scale)
    _draw_banner(canvas, banner_lines(record), banner_scale)
    return canvas


def save_annotated_image(path: Path, frame_bgr: np.ndarray, quality: int = 90) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, quality=int(quality))
