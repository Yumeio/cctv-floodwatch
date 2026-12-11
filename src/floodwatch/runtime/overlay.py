"""Responsive visual overlay for Schema 1.0 records (masks, boxes, segments, points, wrapped banner)."""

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


def _rect_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int] | None) -> int:
    if b is None:
        return 0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def _place_label_rect(
    anchor_box: tuple[int, int, int, int],
    tw: int,
    th: int,
    base: int,
    width: int,
    height: int,
    occupied: list[tuple[int, int, int, int]],
    *,
    banner_rect: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Place a label pill near ``anchor_box`` while avoiding the banner and prior pills."""
    pw = min(max(tw + 6, 8), max(width, 8))
    ph = min(max(th + base + 4, 8), max(height, 8))
    x1, y1, x2, y2 = anchor_box
    pref_x = min(max(x1, 0), max(width - pw, 0))
    pref_y = min(max(y1 - ph, 0), max(height - ph, 0))

    raw_cands: list[tuple[int, int]] = [
        (x1, y1 - ph),
        (x1 + 2, y1 + 2),
        (x1, y2 + 2),
        (x2 - pw, y1 - ph),
        (x2 - pw - 2, y1 + 2),
        (x2 - pw, y2 + 2),
    ]
    step = ph + 2
    for k in range(1, 5):
        raw_cands.append((x1, y1 - ph - k * step))
        raw_cands.append((x1, y1 + 2 + k * step))
        raw_cands.append((x1, y2 + 2 + k * step))
    for k in range(1, 3):
        raw_cands.append((x1 + k * (pw // 2 + 4), y1 - ph))
        raw_cands.append((x1 - k * (pw // 2 + 4), y1 - ph))

    best_rect = (pref_x, pref_y, pref_x + pw, pref_y + ph)
    best_cost: tuple[float, int] | None = None
    seen: set[tuple[int, int]] = set()
    for rx, ry in raw_cands:
        cx = min(max(rx, 0), max(width - pw, 0))
        cy = min(max(ry, 0), max(height - ph, 0))
        if (cx, cy) in seen:
            continue
        seen.add((cx, cy))
        rect = (cx, cy, cx + pw, cy + ph)
        banner_pen = 10.0 * _rect_overlap_area(rect, banner_rect)
        other_pen = float(sum(_rect_overlap_area(rect, o) for o in occupied))
        cost = (banner_pen + other_pen, abs(cx - pref_x) + abs(cy - pref_y))
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_rect = rect
            if cost[0] == 0.0:
                break
    occupied.append(best_rect)
    return best_rect


def _draw_evidence(
    canvas: np.ndarray,
    evidence: list[dict[str, Any]],
    font_scale: float,
    occupied: list[tuple[int, int, int, int]] | None = None,
    banner_rect: tuple[int, int, int, int] | None = None,
) -> None:
    height, width = canvas.shape[:2]
    used = occupied if occupied is not None else []
    for ev in evidence:
        x1, y1, x2, y2 = [int(round(v)) for v in ev["box"]]
        color = GROUP_COLORS.get(ev["group"], DEFAULT_COLOR)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        p10, p50, p90 = ev["interval_cm"]
        label = f"{ev['cls']} {p50:.0f}cm [{p10:.0f}-{p90:.0f}]"
        (tw, th), base = cv2.getTextSize(label, FONT, font_scale, 1)
        lx, top, rx, bot = _place_label_rect(
            (x1, y1, x2, y2),
            tw,
            th,
            base,
            width,
            height,
            used,
            banner_rect=banner_rect,
        )
        cv2.rectangle(canvas, (lx, top), (rx, bot), color, -1)
        cv2.putText(canvas, label, (lx + 3, min(bot - 2, top + th + 1)), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def point_label(point: dict[str, Any]) -> str:
    depth = point["depth_cm"]
    if point["relation"] == "=" and depth < 0.5:
        return "dry"
    return f"{'' if point['relation'] == '=' else point['relation']}{depth:.0f} cm"


def _draw_reference_points(canvas: np.ndarray, reference: dict[str, Any] | None, font_scale: float) -> None:
    if not reference or not reference.get("points"):
        return
    height, width = canvas.shape[:2]
    coord_space = str(reference.get("coord_space") or "pixel")
    if coord_space == "normalized":
        sx, sy = float(width), float(height)
    else:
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


def _draw_segments(
    canvas: np.ndarray,
    reference: dict[str, Any] | None,
    font_scale: float,
    occupied: list[tuple[int, int, int, int]] | None = None,
    banner_rect: tuple[int, int, int, int] | None = None,
) -> None:
    if not reference or not reference.get("segments"):
        return
    height, width = canvas.shape[:2]
    used = occupied if occupied is not None else []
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
        lx, ly0, rx, ly1 = _place_label_rect(
            (min(bx, tx), min(by, ty), max(bx, tx), max(by, ty)),
            tw,
            th,
            base_line,
            width,
            height,
            used,
            banner_rect=banner_rect,
        )
        cv2.rectangle(canvas, (lx, ly0), (rx, ly1), SEGMENT_COLOR, -1)
        cv2.putText(canvas, label, (lx + 3, min(ly1 - 2, ly0 + th + 1)), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def _banner_layout(width: int, lines: list[str], font_scale: float) -> tuple[tuple[int, int, int, int], list[str], int]:
    wrapped = _wrap_lines(lines, font_scale, max(width - 28, 80))
    sizes = [cv2.getTextSize(t, FONT, font_scale, 1)[0] for t in wrapped]
    box_w = min(max(s[0] for s in sizes) + 20, max(width - 12, 60))
    lh = max(s[1] for s in sizes) + 8
    rect = (6, 6, 6 + box_w, 6 + lh * len(wrapped) + 8)
    return rect, wrapped, lh


def _draw_banner(canvas: np.ndarray, lines: list[str], font_scale: float) -> None:
    rect, wrapped, lh = _banner_layout(canvas.shape[1], lines, font_scale)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (rect[0], rect[1]), (rect[2], rect[3]), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.62, canvas, 0.38, 0, canvas)
    for i, t in enumerate(wrapped):
        cv2.putText(canvas, t, (12, 6 + lh * (i + 1)), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def annotate(image: Image.Image, record: dict[str, Any], water_mask: np.ndarray | None = None) -> np.ndarray:
    """Render Schema 1.0 record onto a BGR uint8 frame with responsive font scaling & label collision avoidance."""
    canvas = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    width = canvas.shape[1]
    banner_scale = float(np.clip(width / 960.0, 0.30, 0.62))
    label_scale = float(np.clip(width / 1100.0, 0.30, 0.52))
    lines = banner_lines(record)
    banner_rect, _, _ = _banner_layout(width, lines, banner_scale)
    occupied: list[tuple[int, int, int, int]] = [banner_rect]
    _draw_water_mask(canvas, _resize_mask(water_mask, image.width, image.height))
    _draw_evidence(canvas, record.get("evidence") or [], label_scale, occupied=occupied, banner_rect=banner_rect)
    ref = (record.get("depth") or {}).get("reference")
    _draw_segments(canvas, ref, label_scale, occupied=occupied, banner_rect=banner_rect)
    _draw_reference_points(canvas, ref, label_scale)
    _draw_banner(canvas, lines, banner_scale)
    return canvas


def save_annotated_image(path: Path, frame_bgr: np.ndarray, quality: int = 90) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, quality=int(quality))
