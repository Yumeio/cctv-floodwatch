"""Trigger policy (T1/T2/T3) and Zero-FN false-positive safety guard for Slow-Path VLM."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from floodwatch.vlm.config import SafetyConfig, TriggerConfig


@dataclass(frozen=True)
class TriggerDecision:
    should_run: bool
    tasks: tuple[str, ...]
    reasons: tuple[str, ...]


def has_strong_flood_evidence(record: dict[str, Any], safety: SafetyConfig) -> bool:
    """Return True if Fast-Path has confident physical object depth evidence blocking FP override."""
    for ev in record.get("evidence") or []:
        if not isinstance(ev, dict):
            continue
        conf = float(ev.get("conf") or 0.0)
        cm = ev.get("estimate_cm")
        if cm is None:
            cm = ev.get("depth_cm")
        if cm is not None and float(cm) >= safety.fp_block_if_evidence_cm_ge and conf >= safety.fp_block_if_evidence_conf_ge:
            return True
    return False


def can_override_false_positive(
    record: dict[str, Any],
    verify_data: dict[str, Any],
    safety: SafetyConfig | None = None,
) -> tuple[bool, str]:
    """Decide whether a VLM verification result may safely override a Fast-Path positive as FP."""
    cfg = safety or SafetyConfig()
    if bool(verify_data.get("is_real_flood", True)):
        return False, "vlm_confirmed_flood"

    conf = float(verify_data.get("confidence") or 0.0)
    if conf < cfg.fp_override_min_confidence:
        return False, f"vlm_confidence_below_threshold:{conf:.2f}"

    cause = str(verify_data.get("fp_cause") or "none")
    if cause == "none":
        return False, "vlm_missing_fp_cause"

    if has_strong_flood_evidence(record, cfg):
        return False, "blocked_by_strong_fast_evidence"

    presence = (record.get("flood") or {}).get("presence_score")
    if presence is not None and float(presence) >= cfg.fp_block_if_presence_ge:
        return False, f"blocked_by_high_fast_presence:{float(presence):.3f}"

    return True, f"false_positive_rejected:{cause}"


class SlowPathTriggerPolicy:
    """Decides which 1-5% of Fast-Path frames warrant an async Slow-Path VLM call."""

    def __init__(self, cfg: TriggerConfig | None = None):
        self.cfg = cfg or TriggerConfig()
        self._last_verify_s: dict[str, float] = {}
        self._last_incident_s: dict[str, float] = {}

    def reset(self, camera_id: str | None = None) -> None:
        if camera_id is None:
            self._last_verify_s.clear()
            self._last_incident_s.clear()
        else:
            self._last_verify_s.pop(camera_id, None)
            self._last_incident_s.pop(camera_id, None)

    def evaluate(
        self,
        record: dict[str, Any],
        *,
        camera_id: str | None = None,
        event_type: str | None = None,
        now_s: float | None = None,
        respect_cooldown: bool = True,
    ) -> TriggerDecision:
        """Evaluate T1 (FP Guard), T2 (ABSTAIN Fallback), and T3 (Incident Report)."""
        cam = camera_id or str((record.get("source") or {}).get("name") or "default")
        ts = time.monotonic() if now_s is None else float(now_s)

        quality = record.get("quality") or {}
        if quality.get("hard_reject"):
            return TriggerDecision(False, (), ())

        fl = record.get("flood") or {}
        is_flooded = fl.get("is_flooded")
        presence = fl.get("presence_score")
        water_frac = float(fl.get("water_fraction") or 0.0)
        flags = set(quality.get("flags") or [])
        abstain_reason = (record.get("abstain") or {}).get("reason")
        level_id = int((record.get("level") or {}).get("id") or 0)

        tasks: list[str] = []
        reasons: list[str] = []

        # T1: False-positive guard on flooded records with uncertainty/conflict/abstain
        t1_reasons: list[str] = []
        if is_flooded is True:
            conflict_hits = sorted(flags.intersection(self.cfg.conflict_flags))
            if conflict_hits:
                t1_reasons.append(f"conflict:{','.join(conflict_hits)}")
            if abstain_reason == "no_reference_object":
                t1_reasons.append("flooded_without_reference_object")
            if presence is not None and self.cfg.fp_presence_lo <= float(presence) <= self.cfg.fp_presence_hi:
                t1_reasons.append(f"borderline_presence:{float(presence):.2f}")

        # T2: Open-vocab FloodKG landmark fallback for ABSTAIN frames with meaningful water area
        want_fallback = (
            is_flooded is True
            and abstain_reason == "no_reference_object"
            and water_frac >= self.cfg.abstain_min_water_fraction
        )

        # T3: Operator incident alert on temporal event onset/escalation/peak
        want_incident = False
        t3_reason = ""
        if is_flooded is True:
            if event_type in {"onset", "escalated", "peak"}:
                want_incident = True
                t3_reason = f"event:{event_type}"
            elif event_type is None and level_id >= self.cfg.incident_min_level_id:
                want_incident = True
                t3_reason = f"high_level:b{level_id}"

        verify_ready = (not respect_cooldown) or (
            (ts - self._last_verify_s.get(cam, -1e9)) >= self.cfg.cooldown_s
        )
        incident_ready = (not respect_cooldown) or (
            (ts - self._last_incident_s.get(cam, -1e9)) >= self.cfg.incident_cooldown_s
        )

        if (t1_reasons or want_fallback) and verify_ready:
            tasks.append("verify_fp")
            reasons.extend(t1_reasons or ["abstain_preverify"])
            if want_fallback:
                tasks.append("abstain_fallback")
                reasons.append(f"abstain_water:{water_frac:.2f}")
            self._last_verify_s[cam] = ts

        if want_incident and incident_ready:
            tasks.append("incident_report")
            reasons.append(t3_reason)
            self._last_incident_s[cam] = ts

        return TriggerDecision(bool(tasks), tuple(tasks), tuple(reasons))
