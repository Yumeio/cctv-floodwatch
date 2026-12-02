"""Object detection cleanup & C5 evidence filtering.

Includes fixes for the report_examples failure modes:
- ``dedupe_detections``: intra-class & duplicate NMS (fixes double boxes like vd04).
- ``suppress_contained_vehicles``: drops sub-part detections such as a truck cab
  classified as ``car`` inside a higher-confidence ``truck`` box (fixes vd19).
- ``detect_riders``: flags ``person`` riding a ``bicycle``/``motorcycle`` so the
  seated rider does not override the road-resting two-wheeler (fixes vd06).
- ``interval_80`` + group-height-normalized ``max_rel_width_80`` (fixes vd20 & L05-L08).
- ``box_water_contact``: drops objects standing on dry ground/curbs/porches or
  floating above water when a valid water mask exists (fixes vd08, vd18, vd19 cab).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from floodwatch.core.geometry import box_area, intersection_area, iou_xyxy
from floodwatch.domain.tables import ObjectTables

DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
DEFAULT_MAX_REL_WIDTH_80 = 0.62
DEFAULT_TRUNCATION_MARGIN_PX = 2.0
DEFAULT_WATER_CONTACT_MIN = 0.05
DEFAULT_MIN_MASK_FRAC_FOR_CONTACT = 0.06
VEHICLE_CLASSES = {"car", "van_pickup", "bus", "truck"}
LARGE_VEHICLE_CLASSES = {"bus", "truck"}
TWOWHEEL_CLASSES = {"bicycle", "motorcycle", "tricycle"}


def interval_80(
    q_cm: Sequence[float] | None,
    quantile_levels: Sequence[float] | None = None,
) -> tuple[float, float, float] | None:
    """Return ``(p10, p50, p90)`` from a quantile vector."""
    if not q_cm or len(q_cm) < 2:
        return None
    try:
        vals = np.asarray([float(v) for v in q_cm], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if quantile_levels is not None and len(quantile_levels) == len(vals):
        lv = np.asarray(quantile_levels, dtype=np.float64)
        p10 = float(np.interp(0.10, lv, vals))
        p50 = float(np.interp(0.50, lv, vals))
        p90 = float(np.interp(0.90, lv, vals))
        return p10, p50, p90
    if len(vals) == 3:
        return float(vals[0]), float(vals[1]), float(vals[2])
    if len(vals) == 2:
        return float(vals[0]), 0.5 * float(vals[0] + vals[1]), float(vals[1])
    lv = np.linspace(0.05, 0.95, len(vals))
    return float(np.interp(0.10, lv, vals)), float(np.interp(0.50, lv, vals)), float(np.interp(0.90, lv, vals))


def interval_width(
    interval: Sequence[float] | None,
    quantile_levels: Sequence[float] | None = None,
) -> float | None:
    """Width of the 80% interval ``p90 - p10``."""
    iv = interval_80(interval, quantile_levels)
    if iv is None:
        return None
    return max(0.0, iv[2] - iv[0])


def is_truncated(
    box: Sequence[float] | None,
    width: int,
    height: int,
    margin: float = DEFAULT_TRUNCATION_MARGIN_PX,
) -> bool:
    if not box or len(box) != 4:
        return True
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return True
    return x0 <= margin or y0 <= margin or x1 >= width - margin or y1 >= height - margin


def box_water_contact(box: Sequence[float], water_mask: np.ndarray | None) -> float | None:
    """Mean water mask fraction around the lower ground-contact strip of ``box``."""
    if water_mask is None:
        return None
    mask = np.asarray(water_mask)
    if mask.ndim == 3:
        mask = mask.argmax(0) if mask.shape[0] <= 4 else mask[..., 0]
    if mask.ndim != 2 or mask.size == 0:
        return None
    mh, mw = mask.shape
    x0, y0, x1, y1 = (float(v) for v in box)
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    sy0 = max(0, min(mh - 1, int(round(y1 - 0.08 * bh))))
    sy1 = max(sy0 + 1, min(mh, int(round(y1 + max(4.0, 0.04 * bh)))))
    sx0 = max(0, min(mw - 1, int(round(x0 + 0.08 * bw))))
    sx1 = max(sx0 + 1, min(mw, int(round(x1 - 0.08 * bw))))
    patch = mask[sy0:sy1, sx0:sx1]
    if patch.size == 0:
        return None
    return float((patch > 0).mean())


def dedupe_detections(detections: Sequence[dict[str, Any]], iou_thr: float = 0.55) -> list[dict[str, Any]]:
    """Intra-class NMS across merged detectors (keeps highest-confidence box)."""
    ordered = sorted((dict(d) for d in detections), key=lambda d: -float(d.get("conf", 0.0)))
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        cls_name = cand.get("cls")
        box = cand.get("box")
        if not box or len(box) != 4:
            continue
        if any(k.get("cls") == cls_name and iou_xyxy(box, k["box"]) >= iou_thr for k in kept):
            continue
        kept.append(cand)
    return kept


def suppress_contained_vehicles(
    detections: Sequence[dict[str, Any]],
    containment_ratio: float = 0.70,
    cross_class_iou: float = 0.60,
) -> list[dict[str, Any]]:
    """Drop partial sub-part vehicle boxes (e.g. cab inside truck) and cross-class vehicle duplicates."""
    dets = [dict(d) for d in detections]
    keep: list[bool] = [True] * len(dets)
    for i, small in enumerate(dets):
        cls_s = small.get("cls")
        if cls_s not in VEHICLE_CLASSES:
            continue
        area_s = box_area(small["box"])
        if area_s <= 0.0:
            keep[i] = False
            continue
        conf_s = float(small.get("conf", 0.0))
        for j, large in enumerate(dets):
            cls_l = large.get("cls")
            if i == j or cls_l not in VEHICLE_CLASSES:
                continue
            area_l = box_area(large["box"])
            conf_l = float(large.get("conf", 0.0))
            if area_l <= 0.0:
                continue
            # Cross-class duplicate box on the same physical vehicle: prefer large (truck/bus) when confident.
            if cls_s != cls_l and iou_xyxy(small["box"], large["box"]) >= cross_class_iou:
                if cls_l in LARGE_VEHICLE_CLASSES and cls_s == "car" and conf_l >= 0.45 and (conf_s - conf_l) <= 0.35:
                    keep[i] = False
                    break
                if (cls_s not in LARGE_VEHICLE_CLASSES or cls_l in LARGE_VEHICLE_CLASSES) and conf_l > conf_s:
                    keep[i] = False
                    break
            if area_l <= 1.15 * area_s or area_s >= 0.78 * area_l:
                continue
            allow_cab_override = cls_s == "car" and cls_l in LARGE_VEHICLE_CLASSES and conf_l >= conf_s - 0.15
            if conf_l < conf_s and not allow_cab_override:
                continue
            inter = intersection_area(small["box"], large["box"])
            if inter / area_s >= containment_ratio:
                keep[i] = False
                break
    return [d for d, ok in zip(dets, keep) if ok]


def mark_riders(
    items: Sequence[dict[str, Any]],
    overlap_ratio: float = 0.30,
) -> list[dict[str, Any]]:
    """Tag ``person`` items seated on a ``bicycle``/``motorcycle`` with ``is_rider = True``."""
    out = [dict(it) for it in items]
    twowheels = [it for it in out if it.get("cls") in TWOWHEEL_CLASSES or it.get("group") == "twowheel"]
    if not twowheels:
        return out
    for it in out:
        if it.get("cls") != "person" and it.get("group") != "person":
            continue
        pbox = it["box"]
        p_area = box_area(pbox)
        if p_area <= 0.0:
            continue
        for tw in twowheels:
            tbox = tw["box"]
            t_area = box_area(tbox)
            if t_area <= 0.0:
                continue
            inter = intersection_area(pbox, tbox)
            if inter / min(p_area, t_area) >= overlap_ratio:
                tw_h = max(float(tbox[3]) - float(tbox[1]), 1.0)
                if float(pbox[3]) <= float(tbox[3]) + 0.15 * tw_h:
                    it["is_rider"] = True
                    break
    return out


def filter_evidence(
    evidence: Sequence[dict[str, Any]],
    width: int,
    height: int,
    *,
    quantile_levels: Sequence[float] | None = None,
    tables: ObjectTables | None = None,
    water_mask: np.ndarray | None = None,
    water_fraction: float | None = None,
    max_rel_width_80: float = DEFAULT_MAX_REL_WIDTH_80,
    max_width_cm: float | None = None,
    margin: float = DEFAULT_TRUNCATION_MARGIN_PX,
    water_contact_min: float = DEFAULT_WATER_CONTACT_MIN,
    min_mask_frac_for_contact: float = DEFAULT_MIN_MASK_FRAC_FOR_CONTACT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter object evidence items into ``(kept, dropped)`` with explicit ``drop_reason``."""
    tbl = tables or ObjectTables.from_json()
    check_contact = (
        water_mask is not None
        and (water_fraction is None or float(water_fraction) >= min_mask_frac_for_contact)
    )
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for item in evidence:
        reason: str | None = None
        if is_truncated(item.get("box"), width, height, margin):
            reason = "truncated_box"
        else:
            w80 = interval_width(item.get("q_cm"), quantile_levels)
            if w80 is not None:
                if max_width_cm is not None:
                    if w80 > float(max_width_cm):
                        reason = "interval_too_wide"
                else:
                    grp = item.get("group")
                    h_mean = tbl.height_prior(grp)[0] if grp else 168.0
                    if (w80 / max(h_mean, 1.0)) > float(max_rel_width_80):
                        reason = "interval_too_wide"
        if reason is None and check_contact:
            contact = item.get("water_contact")
            if contact is None:
                contact = box_water_contact(item["box"], water_mask)
            if contact is not None and float(contact) < float(water_contact_min):
                reason = "dry_base"

        if reason is None:
            kept.append(dict(item))
        else:
            dropped.append({**item, "drop_reason": reason})

    kept = mark_riders(kept)
    return kept, dropped
