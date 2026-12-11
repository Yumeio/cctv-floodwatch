"""Structured JSON schemas (for llama-server GBNF / json_schema) and edge-tuned prompts."""

from __future__ import annotations

import json
import re
from typing import Any

from floodwatch.vlm.config import LandmarkTable

FP_CAUSES = [
    "none",
    "painted_surface",
    "wet_reflection",
    "shadow",
    "sky_or_river",
    "camera_artifact",
]

PASSABILITY_ENUM = [
    "passable_all",
    "avoid_motorbike",
    "avoid_sedan",
    "impassable",
]

HAZARD_ENUM = [
    "stalled_vehicle",
    "stranded_person",
    "fast_current",
    "debris",
    "low_visibility",
    "electrical_risk",
]

CROP_ISSUE_ENUM = [
    "none",
    "crop_too_tight",
    "blur",
    "ambiguous",
    "rider_on_vehicle",
    "label_wrong",
    "background_only",
]

SUBMERGE_BAND_ENUM = ["B0", "B1", "B2", "B3", "B4", "unknown"]

OBJECT_CLASS_ENUM = [
    "person",
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck",
    "other",
]

VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "water_evidence": {"type": "string", "maxLength": 90},
        "fp_cause": {"type": "string", "enum": FP_CAUSES},
        "is_real_flood": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": ["water_evidence", "fp_cause", "is_real_flood", "confidence"],
}


def build_abstain_fallback_schema(landmarks: LandmarkTable) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reason": {"type": "string", "maxLength": 90},
            "is_real_flood": {"type": "boolean"},
            "landmark": {"type": "string", "enum": landmarks.landmark_ids},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["reason", "is_real_flood", "landmark", "confidence"],
    }


INCIDENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "passability": {"type": "string", "enum": PASSABILITY_ENUM},
        "hazards": {
            "type": "array",
            "items": {"type": "string", "enum": HAZARD_ENUM},
            "maxItems": 4,
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "alert_vi": {"type": "string", "maxLength": 180},
    },
    "required": ["passability", "hazards", "confidence", "alert_vi"],
}

AUDIT_CROP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "crop_ok": {"type": "boolean"},
        "waterline_visible": {"type": "string", "enum": ["yes", "partial", "no"]},
        "issue": {"type": "string", "enum": CROP_ISSUE_ENUM},
        "is_rider": {"type": "boolean"},
        "observed_class": {"type": "string", "enum": OBJECT_CLASS_ENUM},
        "estimated_band": {"type": "string", "enum": SUBMERGE_BAND_ENUM},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "note": {"type": "string", "maxLength": 100},
    },
    "required": [
        "crop_ok",
        "waterline_visible",
        "issue",
        "is_rider",
        "observed_class",
        "estimated_band",
        "confidence",
        "note",
    ],
}

MINE_RARE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "has_flood": {"type": "boolean"},
        "has_motorcycle": {"type": "boolean"},
        "has_truck": {"type": "boolean"},
        "is_severe_b4": {"type": "boolean"},
        "fp_cause": {"type": "string", "enum": FP_CAUSES},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "note": {"type": "string", "maxLength": 100},
    },
    "required": [
        "has_flood",
        "has_motorcycle",
        "has_truck",
        "is_severe_b4",
        "fp_cause",
        "confidence",
        "note",
    ],
}


VERIFY_SYSTEM_PROMPT = (
    "You are an independent, skeptical street surface inspector. "
    "First describe ONLY what is physically on the ground/road surface (dry asphalt, painted wall/stairs, "
    "damp rain sheen, shadows, or actual pooled liquid floodwater). "
    "A bright blue painted wall, mural, stairs, tarp, or damp dark asphalt with reflections is NOT a flood. "
    "Only set is_real_flood=true if liquid water visibly covers and pools on the street ground. "
    "Return ONLY valid JSON."
)


def build_verify_prompt(record: dict[str, Any]) -> str:
    """Build an un-anchored observation-first verification prompt for edge 2B-4B VLMs."""
    src = (record.get("source") or {}).get("name") or "street"
    return (
        f"Look closely at the ground and lower walls in this street photo ({src}).\n"
        "Step 1 (water_evidence, <= 12 words): Describe whether the road ground is dry, damp, painted, or flooded.\n"
        "Step 2 (fp_cause): If NOT flooded, pick why it might look blue/wet "
        "(painted_surface, wet_reflection, shadow, sky_or_river, camera_artifact); if truly flooded, set 'none'.\n"
        "Step 3 (is_real_flood): true ONLY if real liquid floodwater pools on the road; false otherwise.\n"
        "Step 4 (confidence): how sure you are of your true/false answer in [0.5, 1.0] "
        "(use 0.90-1.0 when clearly dry OR clearly flooded; 0.5 when unsure)."
    )


FALLBACK_SYSTEM_PROMPT = (
    "You are an urban flood depth inspector using physical street landmarks (FloodKG). "
    "NEVER invent raw centimetre numbers; choose ONLY the best-matching submerged landmark enum "
    "from the provided list, or 'no_usable_landmark' if no submerged landmark is clearly visible. "
    "Return ONLY valid JSON matching the schema."
)


def build_abstain_fallback_prompt(record: dict[str, Any], landmarks: LandmarkTable) -> str:
    fl = record.get("flood") or {}
    return (
        "The fast model detected floodwater without a standard reference object inside the water "
        f"(water_fraction={fl.get('water_fraction')}).\n"
        "Choose the single most reliable submerged physical landmark from this list:\n"
        f"{landmarks.prompt_glossary()}\n\n"
        "Rules:\n"
        "- If the image is NOT really flooded, set is_real_flood=false and landmark='no_usable_landmark'.\n"
        "- If people/vehicles are standing on a DRY sidewalk, ignore them and pick a landmark actually IN the water.\n"
        "- If uncertain, prefer 'no_usable_landmark' over guessing."
    )


INCIDENT_SYSTEM_PROMPT = (
    "You are an urban CCTV flood control-center assistant in Vietnam. "
    "Assess road passability, secondary safety hazards, and write a concise Vietnamese alert (1-2 sentences). "
    "Return ONLY valid JSON matching the schema."
)


def build_incident_prompt(record: dict[str, Any], event_type: str = "onset") -> str:
    depth = record.get("depth") or {}
    level = record.get("level") or {}
    src = record.get("source") or {}
    return (
        f"Camera: {src.get('name') or 'unknown'} | Event: {event_type}\n"
        f"Fast-path estimate: depth={depth.get('estimate_cm')} cm "
        f"(interval={depth.get('interval_cm')}), level={level.get('name')} ({level.get('label_vi')}).\n"
        "Inspect the scene and report:\n"
        "- passability: passable_all, avoid_motorbike, avoid_sedan, or impassable\n"
        "- hazards: only hazards clearly visible in the image (empty list if none)\n"
        "- alert_vi: 1-2 short factual Vietnamese sentences for CCTV operators."
    )


AUDIT_SYSTEM_PROMPT = (
    "You are a dataset quality auditor for flood submergence crops. "
    "The left half shows the full scene with the red target box; the right half shows the crop. "
    "Inspect crop framing, waterline visibility, object class, whether a person is riding a vehicle, "
    "and approximate submergence band: "
    "B0 (~0cm dry), B1 (~1-10cm ankle/bottom tyre), B2 (~10-42cm calf/half-wheel), "
    "B3 (~42-85cm knee-waist/wheel-to-window), B4 (>85cm chest+/above window). "
    "Return ONLY valid JSON matching the schema."
)


def build_audit_crop_prompt(object_type: str, label_band: str | None = None) -> str:
    return (
        f"Current dataset annotation: object_type={object_type}, current_band={label_band or 'unknown'}.\n"
        "Check if the crop cleanly shows the object and its waterline contact.\n"
        "Set issue='crop_too_tight' if the bottom/waterline is cut off; 'rider_on_vehicle' if a person "
        "is seated on a bike/motorbike; 'label_wrong' if the annotated band or class clearly disagrees "
        "with the image; 'none' if clean."
    )


MINE_SYSTEM_PROMPT = (
    "You are a dataset curator mining hard negatives and rare urban flood classes from street CCTV images. "
    "Distinguish motorcycle from bicycle, truck/bus from car, real flood from wet pavement/blue painted walls, "
    "and flag severe B4 flooding (>85 cm: water above waist of standing adults or reaching car windows/roofs). "
    "Return ONLY valid JSON matching the schema."
)


def build_mine_rare_prompt(fast_summary: str = "") -> str:
    extra = f"\nFast-path hint: {fast_summary}" if fast_summary else ""
    return (
        "Inspect this street image for dataset curation:"
        f"{extra}\n"
        "- has_flood: true only if standing/flowing floodwater is clearly on the road.\n"
        "- has_motorcycle: true if a motorbike/scooter (not bicycle) is clearly visible.\n"
        "- has_truck: true if a truck/lorry/box-truck (not ordinary car/SUV) is clearly visible.\n"
        "- is_severe_b4: true only if floodwater clearly exceeds ~85 cm.\n"
        "- fp_cause: if has_flood is false, identify what might fool a flood detector (or 'none')."
    )


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from model output, tolerating markdown fences."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("empty VLM response")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    m = _FENCE_RE.search(text)
    if m:
        parsed = json.loads(m.group(1))
        if isinstance(parsed, dict):
            return parsed

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"could not parse JSON object from VLM output: {text[:160]!r}")
