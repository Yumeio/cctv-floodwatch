"""Centralized quality & acceptance gate thresholds across all FloodWatch modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateThresholds:
    detector_map50: float = 0.55
    presence_f1: float = 0.85
    presence_specificity: float = 0.90
    water_iou_general: float = 0.70
    water_iou_cctv: float = 0.75
    g2_within1: float = 0.85
    g2_undercall2_max: float = 0.10
    g2_recall_b4: float = 0.60
    cctv_mae_cm: float = 3.0
    cctv_coverage_lo: float = 0.75
    cctv_coverage_hi: float = 0.85
    temporal_flicker_reduction: float = 0.50
    temporal_peak_error_cm: float = 10.0
    event_latency_max_s: float = 30.0


GATES = GateThresholds()


def detector_gates(test_metrics: dict) -> dict[str, bool]:
    return {"mAP50_ge_0.55": float(test_metrics["mAP50"]) >= GATES.detector_map50}


def presence_gates(test_metrics: dict) -> dict[str, bool]:
    return {"macro_f1_ge_0.85": float(test_metrics["macro_f1"]) >= GATES.presence_f1}


def water_gates(overall_metrics: dict, *, cctv: bool = False) -> dict[str, bool]:
    target = GATES.water_iou_cctv if cctv else GATES.water_iou_general
    key = f"water_iou_ge_{target:.2f}"
    return {key: float(overall_metrics["water_iou"]) >= target}


def submergence_g2_gates(band_summary: dict) -> dict[str, bool]:
    b4 = (band_summary.get("recall") or {}).get("B4 (>85 cm)") or {}
    return {
        "within1>=0.85": float(band_summary["within1"]) >= GATES.g2_within1,
        "under_call2<=0.10": float(band_summary["under_call2"]) <= GATES.g2_undercall2_max,
        "recall_B4>=0.60": float(b4.get("recall") or 0.0) >= GATES.g2_recall_b4,
    }


def cctv_calibration_gates(oof_metrics: dict) -> dict[str, bool]:
    mae = oof_metrics.get("mae_cm")
    cov = oof_metrics.get("coverage")
    return {
        "oof_mae<=3.0": mae is not None and float(mae) <= GATES.cctv_mae_cm,
        "oof_coverage_in_0.75_0.85": (
            cov is not None and GATES.cctv_coverage_lo <= float(cov) <= GATES.cctv_coverage_hi
        ),
    }
