"""Configuration loaders and FloodKG landmark table for Local Edge VLM."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from floodwatch.config.paths import get_paths, resolve_asset
from floodwatch.domain.scale import DepthScale


@dataclass(frozen=True)
class VlmEndpointConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "local-edge"
    online_model: str = "qwen3-vl-2b-instruct"
    offline_model: str = "qwen3-vl-4b-instruct"
    timeout_s: float = 12.0
    temperature: float = 0.0
    max_tokens: int = 256
    max_consecutive_errors: int = 3
    circuit_cooldown_s: float = 30.0


@dataclass(frozen=True)
class SomConfig:
    max_edge_px: int = 512
    jpeg_quality: int = 85
    draw_water_contour: bool = True
    draw_boxes: bool = True


@dataclass(frozen=True)
class TriggerConfig:
    cooldown_s: float = 4.0
    incident_cooldown_s: float = 30.0
    fp_presence_lo: float = 0.25
    fp_presence_hi: float = 0.85
    abstain_min_water_fraction: float = 0.12
    conflict_flags: tuple[str, ...] = (
        "presence_water_conflict",
        "scene_object_conflict",
        "segment_depth_disagreement",
    )
    incident_min_level_id: int = 2


@dataclass(frozen=True)
class SafetyConfig:
    fp_override_min_confidence: float = 0.80
    fp_block_if_presence_ge: float = 0.95
    fp_block_if_evidence_cm_ge: float = 15.0
    fp_block_if_evidence_conf_ge: float = 0.60
    landmark_min_confidence: float = 0.65


@dataclass(frozen=True)
class VlmConfig:
    endpoint: VlmEndpointConfig = field(default_factory=VlmEndpointConfig)
    som: SomConfig = field(default_factory=SomConfig)
    triggers: TriggerConfig = field(default_factory=TriggerConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    queue_maxsize: int = 2

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VlmConfig:
        ep_raw = dict(raw.get("endpoint") or {})
        env_url = os.environ.get("FLOODWATCH_VLM_URL")
        env_key = os.environ.get("FLOODWATCH_VLM_API_KEY")
        env_model = os.environ.get("FLOODWATCH_VLM_MODEL")
        if env_url:
            ep_raw["base_url"] = env_url
        if env_key:
            ep_raw["api_key"] = env_key
        if env_model:
            ep_raw["online_model"] = env_model
            ep_raw["offline_model"] = env_model

        ep = VlmEndpointConfig(
            base_url=str(ep_raw.get("base_url", "http://127.0.0.1:8080/v1")).rstrip("/"),
            api_key=str(ep_raw.get("api_key", "local-edge")),
            online_model=str(ep_raw.get("online_model", "qwen3-vl-2b-instruct")),
            offline_model=str(ep_raw.get("offline_model", "qwen3-vl-4b-instruct")),
            timeout_s=float(ep_raw.get("timeout_s", 12.0)),
            temperature=float(ep_raw.get("temperature", 0.0)),
            max_tokens=int(ep_raw.get("max_tokens", 256)),
            max_consecutive_errors=int(ep_raw.get("max_consecutive_errors", 3)),
            circuit_cooldown_s=float(ep_raw.get("circuit_cooldown_s", 30.0)),
        )

        som_raw = dict(raw.get("som") or {})
        som = SomConfig(
            max_edge_px=int(som_raw.get("max_edge_px", 512)),
            jpeg_quality=int(som_raw.get("jpeg_quality", 85)),
            draw_water_contour=bool(som_raw.get("draw_water_contour", True)),
            draw_boxes=bool(som_raw.get("draw_boxes", True)),
        )

        trig_raw = dict(raw.get("triggers") or {})
        trig = TriggerConfig(
            cooldown_s=float(trig_raw.get("cooldown_s", 4.0)),
            incident_cooldown_s=float(trig_raw.get("incident_cooldown_s", 30.0)),
            fp_presence_lo=float(trig_raw.get("fp_presence_lo", 0.25)),
            fp_presence_hi=float(trig_raw.get("fp_presence_hi", 0.85)),
            abstain_min_water_fraction=float(trig_raw.get("abstain_min_water_fraction", 0.12)),
            conflict_flags=tuple(
                str(x)
                for x in (
                    trig_raw.get("conflict_flags")
                    or (
                        "presence_water_conflict",
                        "scene_object_conflict",
                        "segment_depth_disagreement",
                    )
                )
            ),
            incident_min_level_id=int(trig_raw.get("incident_min_level_id", 2)),
        )

        safe_raw = dict(raw.get("safety") or {})
        safe = SafetyConfig(
            fp_override_min_confidence=float(safe_raw.get("fp_override_min_confidence", 0.80)),
            fp_block_if_presence_ge=float(safe_raw.get("fp_block_if_presence_ge", 0.95)),
            fp_block_if_evidence_cm_ge=float(safe_raw.get("fp_block_if_evidence_cm_ge", 15.0)),
            fp_block_if_evidence_conf_ge=float(safe_raw.get("fp_block_if_evidence_conf_ge", 0.60)),
            landmark_min_confidence=float(safe_raw.get("landmark_min_confidence", 0.65)),
        )

        worker_raw = dict(raw.get("worker") or {})
        return cls(
            endpoint=ep,
            som=som,
            triggers=trig,
            safety=safe,
            queue_maxsize=max(1, int(worker_raw.get("queue_maxsize", 2))),
        )

    @classmethod
    def from_json(cls, path: str | Path | None = None) -> VlmConfig:
        p = resolve_asset(path or "configs/vlm.json", get_paths())
        if not p.is_file():
            return cls.from_dict({})
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class LandmarkPrior:
    name: str
    depth_cm: float | None
    interval_cm: tuple[float, float] | None
    description: str


class LandmarkTable:
    """Deterministic FloodKG landmark -> depth interval & b0-b4 resolver."""

    def __init__(self, landmarks: dict[str, LandmarkPrior], provenance: str = "proposed"):
        self.landmarks = dict(landmarks)
        self.provenance = provenance

    @classmethod
    def from_json(cls, path: str | Path | None = None) -> LandmarkTable:
        p = resolve_asset(path or "configs/vlm_landmarks.json", get_paths())
        raw = json.loads(p.read_text(encoding="utf-8"))
        out: dict[str, LandmarkPrior] = {}
        for name, item in (raw.get("landmarks") or {}).items():
            iv = item.get("interval_cm")
            out[name] = LandmarkPrior(
                name=name,
                depth_cm=None if item.get("depth_cm") is None else float(item["depth_cm"]),
                interval_cm=None if iv is None else (float(iv[0]), float(iv[1])),
                description=str(item.get("description") or ""),
            )
        return cls(out, provenance=str(raw.get("provenance") or "proposed"))

    @property
    def landmark_ids(self) -> list[str]:
        return list(self.landmarks.keys())

    def prompt_glossary(self) -> str:
        return "\n".join(f"- {k}: {v.description}" for k, v in self.landmarks.items())

    def resolve(
        self,
        landmark_id: str,
        *,
        confidence: float,
        min_confidence: float = 0.65,
        scale: DepthScale | None = None,
    ) -> dict[str, Any]:
        """Convert a VLM-selected landmark enum into a deterministic estimate or ABSTAIN."""
        prior = self.landmarks.get(landmark_id)
        if prior is None or prior.depth_cm is None or prior.interval_cm is None or confidence < min_confidence:
            return {
                "resolved": False,
                "landmark": landmark_id if prior is not None else "no_usable_landmark",
                "confidence": round(float(confidence), 4),
                "depth": None,
                "level": None,
                "abstain_reason": "no_reference_object",
            }
        ds = scale or DepthScale.from_json()
        return {
            "resolved": True,
            "landmark": prior.name,
            "confidence": round(float(confidence), 4),
            "depth": {
                "kind": "estimate",
                "method": "vlm_landmark_fallback",
                "estimate_cm": round(prior.depth_cm, 1),
                "interval_cm": [round(prior.interval_cm[0], 1), round(prior.interval_cm[1], 1)],
                "calibrated": False,
                "provenance": self.provenance,
            },
            "level": ds.level_block(prior.depth_cm),
            "abstain_reason": None,
        }
