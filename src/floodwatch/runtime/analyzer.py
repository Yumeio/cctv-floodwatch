"""Stateless Schema 1.0 flood-evidence analyzer."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.calibration import conformal as calib
from floodwatch.calibration import hybrid as hybrid_cal
from floodwatch.calibration import scene as scene_depth
from floodwatch.calibration import static_ref, vertical_ref
from floodwatch.core.geometry import iou_xyxy, square_crop_box
from floodwatch.domain.scale import DepthScale
from floodwatch.domain.tables import ObjectTables
from floodwatch.runtime import flood_rule
from floodwatch.runtime.evidence import (
    DEFAULT_MAX_REL_WIDTH_80,
    DEFAULT_MIN_MASK_FRAC_FOR_CONTACT,
    DEFAULT_TRUNCATION_MARGIN_PX,
    DEFAULT_WATER_CONTACT_MIN,
    box_water_contact,
    dedupe_detections,
    filter_evidence,
    suppress_contained_vehicles,
)
from floodwatch.runtime.fusion import fuse, load_config
from floodwatch.runtime.quality import assess as quality_assess
from floodwatch.schema import record as schema_rec

STATIC_OBJECT_TOLERANCE_CM = 20.0
LEVEL_CHECK_TOLERANCE_CM = 3.0
TABLE_PROVENANCE = "hypothesis"
_UNSET: Any = object()


@dataclass
class AnalysisResult:
    record: dict[str, Any]
    water_mask: np.ndarray | None = None
    detections: list[dict[str, Any]] = field(default_factory=list)
    evidence_dropped: list[dict[str, Any]] = field(default_factory=list)
    segment_estimates: list[dict[str, Any]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    early_exit: bool = False
    drift: dict[str, Any] | None = None


Result = AnalysisResult


def merge_detections(
    primary: Sequence[dict],
    secondary: Sequence[dict],
    iou: float = 0.5,
    cross_class_iou: float = 0.60,
) -> list[dict]:
    """Merge primary and secondary detections with duplicate & vehicle-containment suppression."""
    merged = [dict(d) for d in primary]
    for d in secondary:
        if not any(iou_xyxy(d["box"], p["box"]) >= iou for p in primary):
            merged.append(dict(d))
    return suppress_contained_vehicles(dedupe_detections(merged), cross_class_iou=cross_class_iou)


def _clip_box(box: Sequence[float], w: int, h: int) -> list[float]:
    return [
        min(max(float(box[0]), 0.0), float(w)),
        min(max(float(box[1]), 0.0), float(h)),
        min(max(float(box[2]), 0.0), float(w)),
        min(max(float(box[3]), 0.0), float(h)),
    ]


def _crop_mask(water_mask: np.ndarray | None, box: Sequence[float], size: tuple[int, int]) -> np.ndarray | None:
    if water_mask is None:
        return None
    arr = np.asarray(water_mask)
    if arr.ndim == 3:
        arr = arr.argmax(0) if arr.shape[0] <= 4 else arr[..., 0]
    if arr.ndim != 2:
        return None
    mh, mw = arr.shape
    w_img, h_img = size
    sx, sy = mw / max(float(w_img), 1.0), mh / max(float(h_img), 1.0)
    x0 = max(0, min(mw - 1, int(round(box[0] * sx))))
    y0 = max(0, min(mh - 1, int(round(box[1] * sy))))
    x1 = max(x0 + 1, min(mw, int(round(box[2] * sx))))
    y1 = max(y0 + 1, min(mh, int(round(box[3] * sy))))
    return arr[y0:y1, x0:x1]


class FloodAnalyzer:
    """Stateless, thread-safe single-frame flood analyzer emitting validated Schema 1.0 records."""

    def __init__(
        self,
        scene: Callable[[Image.Image], dict[str, Any]],
        detector: Callable[[Image.Image], list[dict[str, Any]]],
        head: Callable[..., np.ndarray],
        *,
        fusion_cfg: dict[str, Any] | None = None,
        rule: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
        versions: dict[str, Any] | None = None,
        quality_fn: Callable[[Image.Image], dict[str, Any]] | None = quality_assess,
        table_provenance: str = TABLE_PROVENANCE,
        scene_calibration: dict[str, Any] | None = None,
        prefer_scene: bool = False,
        references: dict[str, Any] | None = None,
        threshold_map: dict[str, Any] | None = None,
        use_hybrid: bool = False,
        fallback_on_scene_ood: bool = True,
        drift_guard: Any | None = None,
        scale: DepthScale | None = None,
        tables: ObjectTables | None = None,
        early_exit: bool | None = None,
    ):
        self.scene = scene
        self.detector = detector
        self.head = head
        self.versions = dict(versions or {})
        self.cfg = fusion_cfg or load_config()
        self.rule = rule if rule is not None else flood_rule.load_rule(flood_rule.default_rule_path(self.versions))
        self.calibration = calibration
        self.quality_fn = quality_fn
        self.table_provenance = table_provenance
        self.scene_calibration = scene_calibration
        self.prefer_scene = bool(prefer_scene)
        self.references = references
        self.threshold_map = threshold_map
        self.use_hybrid = bool(use_hybrid)
        self.fallback_on_scene_ood = bool(fallback_on_scene_ood)
        self.drift_guard = drift_guard
        self.scale = scale or DepthScale.from_json()
        self.tables = tables or ObjectTables.from_json()
        self.early_exit = early_exit

    def _extract_evidence(
        self,
        image: Image.Image,
        dets: Sequence[dict[str, Any]],
        water_mask: np.ndarray | None,
        water_fraction: float | None,
        timings: dict[str, float] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        W, H = image.size
        cfg = self.cfg
        ecfg = cfg.get("evidence") or {}
        cleaned = suppress_contained_vehicles(
            dedupe_detections(dets, iou_thr=float(ecfg.get("dedupe_iou", 0.55))),
            containment_ratio=float(ecfg.get("vehicle_containment_ratio", 0.70)),
            cross_class_iou=float(ecfg.get("vehicle_cross_class_iou", 0.60)),
        )
        keep: list[dict[str, Any]] = []
        for d in cleaned:
            cls_name = str(d.get("cls") or "")
            if self.tables.is_static_class(cls_name):
                continue
            box = _clip_box(d["box"], W, H)
            if (box[3] - box[1]) < cfg["min_box_height_px"] or (box[2] - box[0]) < cfg["min_box_width_px"]:
                continue
            try:
                grp = self.tables.group_of(cls_name)
            except Exception:
                continue
            keep.append({**d, "box": box, "group": grp})
        if not keep:
            return [], []

        from floodwatch.runtime.fusion import evidence_weights

        w = evidence_weights([{"group": k["group"], "box": k["box"], "conf": k["conf"]} for k in keep], (H, W), cfg, tables=self.tables)
        order = np.argsort(-w)[: int(cfg.get("max_objects", 12))]
        keep = [keep[int(i)] for i in order]

        size = int(cfg["head_size"])
        pairs = [(k, square_crop_box(k["box"], (W, H), cfg["head_context"])) for k in keep]
        valid_pairs = [(k, cbox) for k, cbox in pairs if cbox is not None]
        if not valid_pairs:
            return [], []

        crops: list[Image.Image] = []
        water_crops: list[np.ndarray | None] = []
        geom_features: list[list[float]] = []
        for k, cbox in valid_pairs:
            crops.append(image.crop(tuple(int(round(v)) for v in cbox)).resize((size, size), Image.Resampling.BICUBIC))
            water_crops.append(_crop_mask(water_mask, cbox, (W, H)))
            bw = max(k["box"][2] - k["box"][0], 1.0)
            bh = max(k["box"][3] - k["box"][1], 1.0)
            wc = box_water_contact(k["box"], water_mask)
            box_mask = _crop_mask(water_mask, k["box"], (W, H))
            bwr = float((box_mask > 0).mean()) if (box_mask is not None and box_mask.size) else (0.5 if wc is None else wc)
            bottom_y_norm = float(k["box"][3]) / max(float(H), 1.0)
            geom_features.append([bw / bh, bh / max(float(H), 1.0), 0.5 if wc is None else wc, bottom_y_norm, bwr])

        groups = [k["group"] for k, _ in valid_pairs]
        t_head = time.perf_counter()
        try:
            probs = np.asarray(
                self.head(crops, groups, water_crops=water_crops, geom_features=geom_features),
                dtype=float,
            )
        except TypeError:
            probs = np.asarray(self.head(crops, groups), dtype=float)
        if timings is not None:
            timings["head_ms"] = round((time.perf_counter() - t_head) * 1000.0, 3)

        from floodwatch.models.submergence import cm_quantiles

        levels = tuple(cfg["quantile_levels"])
        raw_ev: list[dict[str, Any]] = []
        for (k, _), p, geom in zip(valid_pairs, probs, geom_features):
            mean_h, sd_h = self.tables.class_height_prior(k["cls"])
            q = cm_quantiles(p, mean_h, sd_h, levels, edges=self.tables.edges)[0]
            raw_ev.append(
                {
                    "group": k["group"],
                    "cls": k["cls"],
                    "box": [round(v, 1) for v in k["box"]],
                    "conf": float(k["conf"]),
                    "source": k.get("source", "detector"),
                    "q_cm": [float(v) for v in q],
                    "probs": np.asarray(p, dtype=np.float64),
                    "h_prior": (float(mean_h), float(sd_h)),
                    "water_contact": None if water_mask is None else geom[2],
                    "table_provenance": self.table_provenance,
                }
            )
        return filter_evidence(
            raw_ev,
            W,
            H,
            quantile_levels=levels,
            tables=self.tables,
            water_mask=water_mask,
            water_fraction=water_fraction,
            max_rel_width_80=float(ecfg.get("max_rel_width_80", DEFAULT_MAX_REL_WIDTH_80)),
            max_width_cm=ecfg.get("max_width_cm"),
            margin=float(ecfg.get("truncation_margin_px", DEFAULT_TRUNCATION_MARGIN_PX)),
            water_contact_min=float(ecfg.get("water_contact_min", DEFAULT_WATER_CONTACT_MIN)),
            min_mask_frac_for_contact=float(ecfg.get("min_mask_frac_for_contact", DEFAULT_MIN_MASK_FRAC_FOR_CONTACT)),
        )

    def _segment_estimates(
        self,
        water_mask: np.ndarray | None,
        references: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        refs = self.references if references is None else references
        segments = (refs or {}).get("segments") or []
        if not segments or water_mask is None:
            return []
        points = {p["name"]: p for p in (refs.get("points") or [])}
        frame_size = refs.get("frame_size")
        coord_space = str(refs.get("coord_space") or "pixel")
        out: list[dict[str, Any]] = []
        for seg in segments:
            pt = points.get(seg.get("point")) if seg.get("point") else None
            try:
                out.append(
                    vertical_ref.segment_estimate(
                        seg,
                        pt,
                        water_mask,
                        frame_size=frame_size,
                        coord_space=coord_space,
                    )
                )
            except Exception as exc:
                out.append({"usable": False, "name": seg.get("name"), "reason": f"{type(exc).__name__}: {exc}"})
        return out

    def _detected_static_segments(
        self,
        image: Image.Image,
        dets: Sequence[dict[str, Any]],
        water_mask: np.ndarray | None,
        water_fraction: float | None,
    ) -> list[dict[str, Any]]:
        """Measure static roadside objects (e.g. bollard, traffic_cone) directly via ``vertical_ref``."""
        if water_mask is None:
            return []
        W, H = image.size
        cfg = self.cfg
        ecfg = cfg.get("evidence") or {}
        margin = float(ecfg.get("truncation_margin_px", DEFAULT_TRUNCATION_MARGIN_PX))
        wc_min = float(ecfg.get("water_contact_min", DEFAULT_WATER_CONTACT_MIN))
        min_wf = float(ecfg.get("min_mask_frac_for_contact", DEFAULT_MIN_MASK_FRAC_FOR_CONTACT))
        out: list[dict[str, Any]] = []
        for idx, d in enumerate(dedupe_detections(dets, iou_thr=float(ecfg.get("dedupe_iou", 0.55)))):
            cls_name = str(d.get("cls") or "")
            spec = self.tables.static_class_spec(cls_name)
            if spec is None:
                continue
            box = _clip_box(d["box"], W, H)
            if (box[3] - box[1]) < cfg["min_box_height_px"] or (box[2] - box[0]) < cfg["min_box_width_px"]:
                continue
            if box[1] <= margin or box[3] >= H - margin:
                continue
            if water_fraction is not None and float(water_fraction) >= min_wf:
                wc = box_water_contact(box, water_mask)
                if wc is not None and wc < wc_min:
                    continue
            mean_h, sd_h = self.tables.class_height_prior(cls_name)
            cx = 0.5 * (box[0] + box[2])
            seg = {
                "name": f"det:{cls_name}:{idx}",
                "kind": "detected_static",
                "base_xy": [cx, box[3]],
                "top_xy": [cx, box[1]],
                "height_cm": mean_h,
                "height_sd_cm": sd_h,
                "object_half_width_px": int(round(0.5 * (box[2] - box[0]))),
                "mode": str(spec.get("mode") or "sides"),
                "severity": True,
            }
            try:
                out.append(vertical_ref.segment_estimate(seg, None, water_mask))
            except Exception as exc:
                out.append({"usable": False, "name": seg["name"], "reason": f"{type(exc).__name__}: {exc}"})
        return out

    @staticmethod
    def _segment_level_sources(estimates: Sequence[dict[str, Any]]) -> tuple[list[dict], float | None, list[float] | None]:
        sources = [e for e in estimates if e.get("usable") and e.get("level_cm") is not None and e.get("level_interval_cm")]
        if not sources:
            return [], None, None
        sigmas = [max((float(e["level_interval_cm"][1]) - float(e["level_interval_cm"][0])) / (2.0 * vertical_ref.Z80), 0.1) for e in sources]
        raw = [1.0 / s**2 for s in sigmas]
        total = sum(raw)
        level = sum(w * float(e["level_cm"]) for w, e in zip(raw, sources)) / total
        sigma = sum((w / total) ** 2 * s**2 for w, s in zip(raw, sigmas)) ** 0.5
        out = [
            {
                "source": f"vertical_segment:{e.get('name')}",
                "level_cm": round(float(e["level_cm"]), 2),
                "interval_cm": [round(float(v), 2) for v in e["level_interval_cm"]],
                "weight": round(float(w / total), 4),
                "bound": e.get("bound"),
            }
            for w, e in zip(raw, sources)
        ]
        return out, round(float(level), 2), [
            round(max(0.0, level - vertical_ref.Z80 * sigma), 2),
            round(level + vertical_ref.Z80 * sigma, 2),
        ]

    def _segment_depth_block(self, estimates: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
        fused = vertical_ref.fuse_estimates(estimates)
        if fused is None:
            return None
        usable = [e for e in estimates if e.get("usable")]
        level_sources, level_fused, level_interval = self._segment_level_sources(usable)
        return {
            "estimate_cm": fused["estimate_cm"],
            "interval_cm": fused["interval_cm"],
            "interval_nominal_coverage": 0.8,
            "kind": "estimate",
            "method": "static_segment",
            "n_evidence": fused["n"],
            "calibrated": False,
            "calibration": None,
            "reference": {
                "datum": (self.references or {}).get("datum"),
                "source": "vertical_segments",
                "segments": usable,
                "level_sources": level_sources,
                "level_fused_cm": level_fused,
                "level_interval_cm": level_interval,
            },
            "fusion": {"mode": "inverse_variance", "spread_cm": fused["spread_cm"], "sources": fused["sources"]},
        }

    def _segment_flags(self, rec: dict[str, Any], estimates: Sequence[dict[str, Any]]) -> None:
        usable = [e for e in estimates if e.get("usable")]
        bounds = [e for e in usable if e.get("bound")]
        unusable = [e for e in estimates if not e.get("usable")]
        if bounds:
            rec["quality"]["flags"].append(f"segment_bound:{len(bounds)}")
        if unusable:
            rec["quality"]["flags"].append(f"segment_unusable:{len(unusable)}")
        fused = vertical_ref.fuse_estimates(estimates)
        if fused is not None and fused.get("inconsistent"):
            rec["quality"]["flags"].append("segment_inconsistent")

    def _attach_segments(self, rec: dict[str, Any], estimates: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
        block = self._segment_depth_block(estimates)
        if block is None or rec.get("depth") is None:
            return block
        depth = rec["depth"]
        ref = depth.setdefault("reference", {})
        ref["segments"] = block["reference"]["segments"]
        ref["segment_source"] = "vertical_segments"
        ref["segment_level_sources"] = block["reference"]["level_sources"]
        ref["segment_level_fused_cm"] = block["reference"]["level_fused_cm"]
        ref["segment_level_interval_cm"] = block["reference"]["level_interval_cm"]
        if abs(float(depth["estimate_cm"]) - float(block["estimate_cm"])) > STATIC_OBJECT_TOLERANCE_CM:
            rec["quality"]["flags"].append("segment_depth_disagreement")
        gauge = (ref.get("gauge") or {}).get("level_cm")
        seg_lvl = block["reference"].get("level_fused_cm")
        if gauge is not None and seg_lvl is not None and abs(float(gauge) - float(seg_lvl)) > LEVEL_CHECK_TOLERANCE_CM:
            rec["quality"]["flags"].append("segment_level_disagreement")
        return block

    def _fuse_with_segments(
        self,
        rec: dict[str, Any],
        fused: dict[str, Any],
        evidence: Sequence[dict[str, Any]],
        estimates: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        severity = [e for e in estimates if e.get("usable") and e.get("bound") is None and e.get("severity")]
        block = self._segment_depth_block(estimates)
        if block is None:
            return None
        if not severity:
            return self._attach_segments(rec, estimates)

        def central(est: dict[str, Any]) -> bool:
            f = est.get("f")
            return f is None or 0.15 <= float(f) <= 0.85

        best = min(severity, key=lambda e: (not central(e), float(e.get("sigma_cm") or 1e9)))
        if abs(float(best["depth_cm"]) - float(fused["estimate_cm"])) > STATIC_OBJECT_TOLERANCE_CM:
            return self._attach_segments(rec, estimates)
        lo, hi = fused["interval_cm"]
        sigma_obj = max((float(hi) - float(lo)) / (2.0 * vertical_ref.Z80), 0.5)
        pseudo = {
            "usable": True,
            "name": "object_fusion",
            "point": "__object_fusion__",
            "depth_cm": float(fused["estimate_cm"]),
            "sigma_cm": sigma_obj,
            "interval_cm": [float(lo), float(fused["estimate_cm"]), float(hi)],
            "bound": None,
        }
        combined = vertical_ref.fuse_estimates([pseudo, best])
        if combined is None:
            return self._attach_segments(rec, estimates)
        rec["depth"].update(
            estimate_cm=combined["estimate_cm"],
            interval_cm=combined["interval_cm"],
            method="fused",
            n_evidence=max(len(evidence), 1) + 1,
            calibrated=False,
            calibration=None,
            fusion={"mode": "object+static_segment", "spread_cm": combined["spread_cm"], "sources": combined["sources"]},
            components=[
                {"source": "object_fusion", "estimate_cm": round(float(fused["estimate_cm"]), 2), "interval_cm": [round(float(lo), 2), round(float(hi), 2)]},
                {"source": f"vertical_segment:{best.get('name')}", "estimate_cm": best.get("depth_cm"), "interval_cm": [best["interval_cm"][0], best["interval_cm"][2]]},
            ],
        )
        self._attach_segments(rec, estimates)
        return block

    def _reference_block(
        self,
        level_cm: float,
        interval: Sequence[float],
        water_mask: np.ndarray | None,
        *,
        references: Any = _UNSET,
        threshold_map: Any = _UNSET,
    ) -> dict[str, Any]:
        refs = self.references if references is _UNSET else references
        tmap = self.threshold_map if threshold_map is _UNSET else threshold_map
        ref = static_ref.apply_references(refs, level_cm, (interval[0], interval[1]))
        ref["frame_size"] = refs.get("frame_size")
        ref["coord_space"] = str(refs.get("coord_space") or "pixel")
        if tmap is not None and water_mask is not None:
            check = static_ref.estimate_level(np.asarray(water_mask) == 1, tmap)
            if check["level_cm"] is not None:
                ref["level_check"] = {
                    "method": "threshold_map",
                    "level_cm": round(check["level_cm"], 2),
                    "bound": check["bound"],
                    "disagreement": round(check["disagreement"], 4),
                    "n_pixels": check["n_pixels"],
                }
        return ref

    def _scene_depth_block(
        self,
        prediction: dict[str, Any],
        water_mask: np.ndarray | None = None,
        *,
        scene_calibration: Any = _UNSET,
        references: Any = _UNSET,
        threshold_map: Any = _UNSET,
    ) -> dict[str, Any]:
        cal = (self.scene_calibration if scene_calibration is _UNSET else scene_calibration) or {}
        refs = self.references if references is _UNSET else references
        tmap = self.threshold_map if threshold_map is _UNSET else threshold_map
        source = cal.get("source")
        calibrated = source == "cm_check" and (cal.get("gate") or {}).get("pass", True) is not False
        est = float(prediction["estimate_cm"])
        lo, hi = prediction["interval_cm"]
        calibration = {
            "source": source,
            "method": prediction.get("interval_rule") or cal.get("method"),
            "alpha": cal.get("alpha", 0.2),
            "n": cal.get("n"),
            "scope": prediction.get("scope"),
            "empirical_coverage": prediction.get("empirical_coverage"),
            "interval_rule": prediction.get("interval_rule"),
            "water_model": prediction.get("water_model"),
        }
        block: dict[str, Any] = {
            "estimate_cm": round(est, 2),
            "interval_cm": [round(min(lo, est), 2), round(max(hi, est), 2)],
            "interval_nominal_coverage": float(prediction.get("nominal_coverage") or 0.8),
            "kind": "estimate",
            "method": "scene_distilled",
            "n_evidence": 1,
            "calibrated": bool(calibrated),
            "calibration": calibration if calibrated else None,
        }
        if refs is not None:
            ref = block["reference"] = self._reference_block(
                block["estimate_cm"],
                block["interval_cm"],
                water_mask,
                references=refs,
                threshold_map=tmap,
            )
            primary = static_ref.severity_point(ref["points"])
            if primary is not None:
                ref["gauge"] = {
                    "level_cm": block["estimate_cm"],
                    "interval_cm": block["interval_cm"],
                    "calibrated": block["calibrated"],
                    "calibration": block["calibration"],
                }
                ref["severity_point"] = primary["name"]
                depth = primary["depth_cm"]
                block.update(
                    estimate_cm=depth,
                    calibrated=False,
                    calibration=None,
                    interval_cm=[min(primary["interval_cm"][0], depth), max(primary["interval_cm"][1], depth)],
                )
        return block

    @staticmethod
    def _evidence_record(ev: dict[str, Any], weight: float, levels: Sequence[float]) -> dict[str, Any]:
        q = np.asarray(ev["q_cm"], dtype=float)
        p10, p50, p90 = (float(np.interp(v, levels, q)) for v in (0.1, 0.5, 0.9))
        return {
            "group": ev["group"],
            "cls": ev["cls"],
            "box": ev["box"],
            "conf": round(ev["conf"], 4),
            "interval_cm": [round(p10, 2), round(p50, 2), round(p90, 2)],
            "weight": round(float(weight), 4),
            "table_provenance": ev["table_provenance"],
            "source": ev["source"],
        }

    def analyze(
        self,
        image: Image.Image,
        name: str | None = None,
        frame: int | None = None,
        t_sec: float | None = None,
        source_type: str | None = None,
    ) -> AnalysisResult:
        t0 = time.perf_counter()
        timings: dict[str, float] = {"quality_ms": 0.0, "scene_ms": 0.0, "detector_ms": 0.0, "head_ms": 0.0}
        rgb = image.convert("RGB")
        W, H = rgb.size
        src_t = source_type or ("image" if frame is None else "video")
        rec = schema_rec.empty_record(src_t, name, frame, t_sec)
        rec["model_versions"] = dict(self.versions)

        def _finish(
            water_mask: np.ndarray | None = None,
            detections: Sequence[dict[str, Any]] = (),
            evidence_dropped: Sequence[dict[str, Any]] = (),
            segment_estimates: Sequence[dict[str, Any]] = (),
            early_exit: bool = False,
            drift: dict[str, Any] | None = None,
        ) -> AnalysisResult:
            timings["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return AnalysisResult(
                rec,
                water_mask=water_mask,
                detections=list(detections),
                evidence_dropped=list(evidence_dropped),
                segment_estimates=list(segment_estimates),
                timings=dict(timings),
                early_exit=early_exit,
                drift=drift,
            )

        if self.quality_fn is not None:
            tq = time.perf_counter()
            q = self.quality_fn(rgb)
            timings["quality_ms"] = round((time.perf_counter() - tq) * 1000.0, 3)
            rec["quality"] = {
                "flags": list(q.get("flags", [])),
                "hard_reject": bool(q.get("hard_reject")),
                "null_reason": q.get("null_reason"),
            }
            if rec["quality"]["hard_reject"]:
                rec["abstain"] = {"reason": "quality_rejected", "detail": q.get("null_reason")}
                schema_rec.validate(rec, scale=self.scale, tables=self.tables)
                return _finish()

        # Camera Drift / Tamper Guard: automatically disable fixed-camera priors when rotated/relocated.
        eff_scene_cal = self.scene_calibration
        eff_refs = self.references
        eff_tmap = self.threshold_map
        eff_prefer_scene = self.prefer_scene
        drift_info: dict[str, Any] | None = None
        if self.drift_guard is not None and (eff_scene_cal is not None or eff_refs is not None):
            t_drift = time.perf_counter()
            drift_info = self.drift_guard.assess(rgb)
            timings["drift_ms"] = round((time.perf_counter() - t_drift) * 1000.0, 3)
            if drift_info.get("drifted"):
                rec["quality"]["flags"].append("camera_drift_detected")
                if drift_info.get("reason"):
                    rec["quality"]["flags"].append(f"camera_drift:{drift_info['reason']}")
                eff_scene_cal = None
                eff_refs = None
                eff_tmap = None
                eff_prefer_scene = False

        ts = time.perf_counter()
        sc = self.scene(rgb)
        timings["scene_ms"] = round((time.perf_counter() - ts) * 1000.0, 3)
        presence, wf, water_mask = sc.get("presence"), sc.get("water_fraction"), sc.get("water_mask")
        verdict = flood_rule.decide(self.rule, presence, wf)
        rec["flood"].update(
            is_flooded=verdict["is_flooded"],
            score=verdict["score"],
            presence_score=presence,
            water_fraction=wf,
            rule=verdict["rule"],
        )
        if verdict.get("conflict"):
            rec["quality"]["flags"].append("presence_water_conflict")
        if verdict["is_flooded"] is None:
            rec["abstain"] = {"reason": "out_of_domain", "detail": "scene models produced no output"}
            schema_rec.validate(rec, scale=self.scale, tables=self.tables)
            return _finish(water_mask=water_mask, drift=drift_info)

        scene_prediction = None
        if eff_scene_cal is not None and wf is not None:
            scene_prediction = scene_depth.apply(eff_scene_cal, wf)
            if self.use_hybrid and eff_tmap is not None and water_mask is not None:
                hyb = hybrid_cal.predict_hybrid(np.asarray(water_mask) == 1, float(wf), eff_tmap, eff_scene_cal)
                scene_prediction = {
                    **scene_prediction,
                    "estimate_cm": hyb["estimate_cm"],
                    "interval_cm": hyb["interval_cm"],
                    "abstain": bool(hyb["abstain"]),
                    "abstain_reason": hyb["abstain_reason"],
                    "side": hyb["side"],
                    "extrapolated": bool(hyb["abstain"]),
                    "interval_rule": hyb["method"],
                }

        # Early-exit gating: on bone-dry frames (low water_fraction AND low presence),
        # skip detector (Model 2) and submergence (Model 3) immediately.
        ee_cfg = self.cfg.get("early_exit") or {}
        ee_enabled = self.early_exit if self.early_exit is not None else bool(ee_cfg.get("enabled", True))
        ee_max_wf = float(ee_cfg.get("max_water_fraction", 0.001))
        ee_max_pres = float(ee_cfg.get("max_presence_score", 0.05))
        override_wf_cfg = self.rule.get("water_override_threshold")
        can_scene_override = bool(eff_prefer_scene and scene_prediction is not None and not scene_prediction["abstain"])
        can_water_override = override_wf_cfg is not None and wf is not None and float(wf) >= float(override_wf_cfg)
        if (
            ee_enabled
            and verdict["is_flooded"] is False
            and wf is not None
            and presence is not None
            and float(wf) < ee_max_wf
            and float(presence) < ee_max_pres
            and not can_scene_override
            and not can_water_override
        ):
            rec["level"] = schema_rec.level_block(0.0, scale=self.scale)
            schema_rec.validate(rec, scale=self.scale, tables=self.tables)
            return _finish(water_mask=water_mask, early_exit=True, drift=drift_info)

        td = time.perf_counter()
        dets = self.detector(rgb)
        timings["detector_ms"] = round((time.perf_counter() - td) * 1000.0, 3)
        evidence, dropped = self._extract_evidence(rgb, dets, water_mask, wf, timings=timings)
        if dropped:
            rec["quality"]["flags"].append(f"evidence_dropped:{len(dropped)}")
        fused = fuse(evidence, (H, W), self.cfg, tables=self.tables) if evidence else None
        levels = self.cfg["quantile_levels"]
        if fused is not None:
            rec["evidence"] = [self._evidence_record(e, w, levels) for e, w in zip(evidence, fused["weights"])]
            if not verdict["is_flooded"] and fused["estimate_cm"] >= float(self.cfg["conflict_cm"]):
                rec["quality"]["flags"].append("scene_object_conflict")

        if not verdict["is_flooded"]:
            override_wf = self.rule.get("water_override_threshold")
            override_c = float(self.rule.get("water_override_contact_min", 0.15))
            has_wet_object = any((e.get("water_contact") or 0.0) >= override_c for e in evidence)
            if eff_prefer_scene and scene_prediction is not None and not scene_prediction["abstain"]:
                rec["flood"].update(is_flooded=True, rule="scene_calibration")
                rec["quality"]["flags"].append("scene_presence_conflict")
            elif override_wf is not None and wf is not None and float(wf) >= float(override_wf) and has_wet_object:
                rec["flood"].update(is_flooded=True, score=float(wf), rule="water_object_override")
                if "presence_water_conflict" not in rec["quality"]["flags"]:
                    rec["quality"]["flags"].append("presence_water_conflict")
            else:
                rec["level"] = schema_rec.level_block(0.0, scale=self.scale)
                schema_rec.validate(rec, scale=self.scale, tables=self.tables)
                return _finish(water_mask=water_mask, detections=dets, evidence_dropped=dropped, drift=drift_info)

        seg_est = (
            (self._segment_estimates(water_mask, references=eff_refs) if eff_refs is not None else [])
            + self._detected_static_segments(rgb, dets, water_mask, wf)
        )

        if scene_prediction is not None:
            if scene_prediction["abstain"]:
                side, bound = scene_prediction.get("side"), scene_prediction.get("bound_cm")
                has_fallback_evidence = fused is not None or any(e.get("usable") for e in seg_est)
                if self.fallback_on_scene_ood and has_fallback_evidence:
                    rec["quality"]["flags"].append("scene_out_of_domain_fallback")
                    if side is not None:
                        rec["quality"]["flags"].append(f"scene_ood:{side}")
                else:
                    where = (
                        f"; {side} fitted range: gauge is {'under' if side == 'below' else 'over'} {bound:g} cm"
                        if side is not None and bound is not None
                        else ""
                    )
                    rec["abstain"] = {
                        "reason": scene_prediction["abstain_reason"] or "out_of_domain",
                        "detail": (
                            f"scene calibration out of domain: water_fraction={wf!r}, "
                            f"estimate={scene_prediction['estimate_cm']!r} cm, "
                            f"range={eff_scene_cal.get('water_fraction_range')}{where}"
                        ),
                        "side": side,
                        "bound_cm": bound,
                    }
                    schema_rec.validate(rec, scale=self.scale, tables=self.tables)
                    return _finish(
                        water_mask=water_mask,
                        detections=dets,
                        evidence_dropped=dropped,
                        segment_estimates=seg_est,
                        drift=drift_info,
                    )

            elif eff_prefer_scene or fused is None:
                rec["depth"] = self._scene_depth_block(
                    scene_prediction,
                    water_mask,
                    scene_calibration=eff_scene_cal,
                    references=eff_refs,
                    threshold_map=eff_tmap,
                )
                self._attach_segments(rec, seg_est)
                self._segment_flags(rec, seg_est)
                ref = rec["depth"].get("reference") or {}
                check = ref.get("level_check")
                gauge_lvl = (ref.get("gauge") or {}).get("level_cm", rec["depth"]["estimate_cm"])
                if check and check["bound"] is None and abs(check["level_cm"] - gauge_lvl) > LEVEL_CHECK_TOLERANCE_CM:
                    rec["quality"]["flags"].append("scene_level_disagreement")
                primary = ref.get("severity_point")
                pts = {p["name"]: p for p in ref.get("points", [])}
                if fused is not None and primary in pts and abs(fused["estimate_cm"] - pts[primary]["depth_cm"]) > STATIC_OBJECT_TOLERANCE_CM:
                    rec["quality"]["flags"].append("vehicle_static_disagreement")
                rec["level"] = schema_rec.level_block(rec["depth"]["estimate_cm"], scale=self.scale)
                schema_rec.validate(rec, scale=self.scale, tables=self.tables)
                return _finish(
                    water_mask=water_mask,
                    detections=dets,
                    evidence_dropped=dropped,
                    segment_estimates=seg_est,
                    drift=drift_info,
                )

        if fused is None:
            seg_block = self._segment_depth_block(seg_est)
            if seg_block is not None:
                rec["depth"] = seg_block
                self._segment_flags(rec, seg_est)
                rec["level"] = schema_rec.level_block(seg_block["estimate_cm"], scale=self.scale)
                schema_rec.validate(rec, scale=self.scale, tables=self.tables)
                return _finish(
                    water_mask=water_mask,
                    detections=dets,
                    evidence_dropped=dropped,
                    segment_estimates=seg_est,
                    drift=drift_info,
                )
            self._segment_flags(rec, seg_est)
            rec["abstain"] = {
                "reason": "no_reference_object",
                "detail": "flooded scene without a usable person/vehicle or vertical reference",
            }
            schema_rec.validate(rec, scale=self.scale, tables=self.tables)
            return _finish(
                water_mask=water_mask,
                detections=dets,
                evidence_dropped=dropped,
                segment_estimates=seg_est,
                drift=drift_info,
            )

        est = fused["estimate_cm"]
        lo, hi = calib.apply(self.calibration, est, *fused["interval_cm"])
        cal = self.calibration
        rec["depth"] = {
            "estimate_cm": round(est, 2),
            "interval_cm": [round(min(lo, est), 2), round(max(hi, est), 2)],
            "interval_nominal_coverage": fused["nominal_coverage"],
            "kind": "estimate",
            "method": "object_fusion",
            "n_evidence": len(evidence),
            "calibrated": bool(cal and cal["source"] == "cm_check"),
            "calibration": None if cal is None else {k: cal[k] for k in ("method", "alpha", "n", "source")},
            "fusion": {"mode": fused["mode"], "spread_cm": round(fused["spread_cm"], 2)},
        }
        self._fuse_with_segments(rec, fused, evidence, seg_est)
        self._segment_flags(rec, seg_est)
        rec["level"] = schema_rec.level_block(rec["depth"]["estimate_cm"], scale=self.scale)
        schema_rec.validate(rec, scale=self.scale, tables=self.tables)
        return _finish(
            water_mask=water_mask,
            detections=dets,
            evidence_dropped=dropped,
            segment_estimates=seg_est,
            drift=drift_info,
        )


Analyzer = FloodAnalyzer


def summary_line(rec: dict[str, Any]) -> str:
    nm = rec["source"].get("name") or "?"
    if rec["abstain"]:
        return f"{nm}: ABSTAIN ({rec['abstain']['reason']})"
    if rec["depth"] is None:
        sc = rec["flood"].get("score")
        sc_txt = "-" if sc is None else f"{sc:.2f}"
        return f"{nm}: not flooded (score {sc_txt}) -> {rec['level']['name']}"
    d = rec["depth"]
    cal = "calibrated" if d["calibrated"] else "estimate, uncalibrated"
    flags = f" flags={','.join(rec['quality']['flags'])}" if rec["quality"]["flags"] else ""
    method = d.get("method")
    if method == "scene_distilled":
        ref = d.get("reference") or {}
        if ref.get("gauge"):
            basis = f"scene, depth at {ref['severity_point']}; gauge {ref['gauge']['level_cm']:.0f} cm"
        else:
            basis = "scene, level at the gauge" if ref else "scene"
    elif method == "static_segment":
        basis = f"{d['n_evidence']} vertical reference{'s' if d['n_evidence'] != 1 else ''}"
    elif method == "fused":
        basis = f"{d['n_evidence']} sources (object + vertical reference)"
    else:
        basis = f"{d['n_evidence']} object{'s' if d['n_evidence'] != 1 else ''}"
    return (
        f"{nm}: FLOODED ~{d['estimate_cm']:.0f} cm [{d['interval_cm'][0]:.0f}-{d['interval_cm'][1]:.0f}] "
        f"{rec['level']['name']} ({cal}; {basis}){flags}"
    )
