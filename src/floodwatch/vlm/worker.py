"""Synchronous Slow-Path service and non-blocking async worker (preserves 97.5 FPS Fast-Path)."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.core.time import now_iso
from floodwatch.domain.scale import DepthScale
from floodwatch.vlm.client import OpenAIVlmClient, VlmClientError
from floodwatch.vlm.config import LandmarkTable, VlmConfig
from floodwatch.vlm.schemas import (
    FALLBACK_SYSTEM_PROMPT,
    INCIDENT_SCHEMA,
    INCIDENT_SYSTEM_PROMPT,
    VERIFY_SCHEMA,
    VERIFY_SYSTEM_PROMPT,
    build_abstain_fallback_prompt,
    build_abstain_fallback_schema,
    build_incident_prompt,
    build_verify_prompt,
)
from floodwatch.vlm.som import prepare_som_image, resize_max_edge
from floodwatch.vlm.triggers import (
    SlowPathTriggerPolicy,
    TriggerDecision,
    can_override_false_positive,
)


class SlowPathService:
    """Executes VLM Slow-Path tasks (verify_fp, abstain_fallback, incident_report) on one frame."""

    def __init__(
        self,
        client: OpenAIVlmClient | None = None,
        cfg: VlmConfig | None = None,
        landmarks: LandmarkTable | None = None,
        scale: DepthScale | None = None,
    ):
        self.cfg = cfg or VlmConfig.from_json()
        self.client = client or OpenAIVlmClient(self.cfg.endpoint)
        self.landmarks = landmarks or LandmarkTable.from_json()
        self.scale = scale or DepthScale.from_json()
        self._fallback_schema = build_abstain_fallback_schema(self.landmarks)

    def process_frame(
        self,
        image: Image.Image,
        record: dict[str, Any],
        *,
        tasks: Sequence[str] = ("verify_fp",),
        reasons: Sequence[str] = (),
        water_mask: np.ndarray | None = None,
        detections: Sequence[dict[str, Any]] | None = None,
        event_type: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Run requested Slow-Path tasks and return a sidecar event dict (never mutates Schema 1.0)."""
        t0 = time.perf_counter()
        # Use a clean un-annotated RGB image for independent FP verification (prevents cyan-contour anchoring).
        clean_img, _ = resize_max_edge(image, max_edge_px=self.cfg.som.max_edge_px)
        som = prepare_som_image(
            image,
            water_mask=water_mask,
            detections=detections,
            max_edge_px=self.cfg.som.max_edge_px,
            draw_water_contour=self.cfg.som.draw_water_contour,
            draw_boxes=self.cfg.som.draw_boxes,
        )
        use_model = model or self.cfg.endpoint.online_model
        jq = self.cfg.som.jpeg_quality

        verify_out: dict[str, Any] | None = None
        override_out: dict[str, Any] = {"rejected_fp": False, "reason": "not_checked"}
        fallback_out: dict[str, Any] | None = None
        incident_out: dict[str, Any] | None = None
        calls: list[dict[str, Any]] = []

        if "verify_fp" in tasks:
            resp = self.client.chat_json(
                [clean_img],
                system_prompt=VERIFY_SYSTEM_PROMPT,
                user_prompt=build_verify_prompt(record),
                schema_name="floodwatch_verify_fp",
                schema=VERIFY_SCHEMA,
                model=use_model,
                jpeg_quality=jq,
            )
            verify_out = dict(resp.data)
            calls.append({"task": "verify_fp", "latency_ms": resp.latency_ms, "model": resp.model})
            rejected, reason = can_override_false_positive(record, verify_out, self.cfg.safety)
            override_out = {"rejected_fp": rejected, "reason": reason}

        if "abstain_fallback" in tasks and not override_out["rejected_fp"]:
            resp = self.client.chat_json(
                [som],
                system_prompt=FALLBACK_SYSTEM_PROMPT,
                user_prompt=build_abstain_fallback_prompt(record, self.landmarks),
                schema_name="floodwatch_abstain_fallback",
                schema=self._fallback_schema,
                model=use_model,
                jpeg_quality=jq,
            )
            calls.append({"task": "abstain_fallback", "latency_ms": resp.latency_ms, "model": resp.model})
            raw_fb = dict(resp.data)
            if not bool(raw_fb.get("is_real_flood", True)):
                fallback_out = {
                    "resolved": False,
                    "landmark": "no_usable_landmark",
                    "confidence": float(raw_fb.get("confidence") or 0.0),
                    "depth": None,
                    "level": None,
                    "abstain_reason": "vlm_judged_dry",
                    "reason": str(raw_fb.get("reason") or ""),
                }
            else:
                resolved = self.landmarks.resolve(
                    str(raw_fb.get("landmark") or "no_usable_landmark"),
                    confidence=float(raw_fb.get("confidence") or 0.0),
                    min_confidence=self.cfg.safety.landmark_min_confidence,
                    scale=self.scale,
                )
                resolved["reason"] = str(raw_fb.get("reason") or "")
                fallback_out = resolved

        if "incident_report" in tasks and not override_out["rejected_fp"]:
            resp = self.client.chat_json(
                [som],
                system_prompt=INCIDENT_SYSTEM_PROMPT,
                user_prompt=build_incident_prompt(record, event_type=event_type or "alert"),
                schema_name="floodwatch_incident_report",
                schema=INCIDENT_SCHEMA,
                model=use_model,
                jpeg_quality=jq,
            )
            calls.append({"task": "incident_report", "latency_ms": resp.latency_ms, "model": resp.model})
            incident_out = dict(resp.data)
            if isinstance(incident_out.get("hazards"), list):
                incident_out["hazards"] = list(dict.fromkeys(str(h) for h in incident_out["hazards"]))

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "timestamp": now_iso(),
            "source": dict(record.get("source") or {}),
            "fast_summary": {
                "is_flooded": (record.get("flood") or {}).get("is_flooded"),
                "presence_score": (record.get("flood") or {}).get("presence_score"),
                "water_fraction": (record.get("flood") or {}).get("water_fraction"),
                "depth_cm": (record.get("depth") or {}).get("estimate_cm"),
                "level": (record.get("level") or {}).get("name"),
                "abstain": (record.get("abstain") or {}).get("reason"),
            },
            "tasks": list(tasks),
            "trigger_reasons": list(reasons),
            "verify": verify_out,
            "override": override_out,
            "fallback": fallback_out,
            "incident": incident_out,
            "calls": calls,
            "total_latency_ms": total_ms,
        }


@dataclass
class _WorkItem:
    image: Image.Image
    record: dict[str, Any]
    decision: TriggerDecision
    water_mask: np.ndarray | None
    detections: list[dict[str, Any]] | None
    event_type: str | None


class AsyncSlowPathWorker:
    """Non-blocking background worker with latest-frame-wins bounded queue."""

    def __init__(
        self,
        service: SlowPathService | None = None,
        policy: SlowPathTriggerPolicy | None = None,
        *,
        out_jsonl: str | Path | None = None,
        on_result: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.service = service or SlowPathService()
        self.policy = policy or SlowPathTriggerPolicy(self.service.cfg.triggers)
        self.out_jsonl = Path(out_jsonl) if out_jsonl is not None else None
        self.on_result = on_result

        self._queue: queue.Queue[_WorkItem | None] = queue.Queue(maxsize=self.service.cfg.queue_maxsize)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._results: list[dict[str, Any]] = []
        self._stats: dict[str, int] = {
            "evaluated": 0,
            "triggered": 0,
            "dropped_queue_full": 0,
            "completed": 0,
            "errors": 0,
            "fp_rejected": 0,
            "abstain_resolved": 0,
            "incidents_emitted": 0,
        }
        self._thread = threading.Thread(target=self._run, name="floodwatch-vlm-worker", daemon=True)
        self._thread.start()

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    @property
    def results(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._results)

    def maybe_submit(
        self,
        image: Image.Image,
        record: dict[str, Any],
        *,
        water_mask: np.ndarray | None = None,
        detections: Sequence[dict[str, Any]] | None = None,
        camera_id: str | None = None,
        event_type: str | None = None,
        now_s: float | None = None,
    ) -> TriggerDecision:
        """Evaluate triggers and enqueue asynchronously; NEVER blocks the Fast-Path loop."""
        decision = self.policy.evaluate(
            record,
            camera_id=camera_id,
            event_type=event_type,
            now_s=now_s,
        )
        with self._lock:
            self._stats["evaluated"] += 1
        if not decision.should_run or self._stop.is_set():
            return decision

        item = _WorkItem(
            image=image.copy(),
            record=json.loads(json.dumps(record)),
            decision=decision,
            water_mask=None if water_mask is None else np.array(water_mask, copy=True),
            detections=None if detections is None else [dict(d) for d in detections],
            event_type=event_type,
        )
        with self._lock:
            self._stats["triggered"] += 1
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            # Drop oldest item so the VLM always inspects the freshest flood state.
            try:
                self._queue.get_nowait()
                self._queue.task_done()
                with self._lock:
                    self._stats["dropped_queue_full"] += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                with self._lock:
                    self._stats["dropped_queue_full"] += 1
        return decision

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.out_jsonl is not None:
            self.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with open(self.out_jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if self.on_result is not None:
            self.on_result(payload)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            try:
                out = self.service.process_frame(
                    item.image,
                    item.record,
                    tasks=item.decision.tasks,
                    reasons=item.decision.reasons,
                    water_mask=item.water_mask,
                    detections=item.detections,
                    event_type=item.event_type,
                )
                with self._lock:
                    self._stats["completed"] += 1
                    if (out.get("override") or {}).get("rejected_fp"):
                        self._stats["fp_rejected"] += 1
                    if (out.get("fallback") or {}).get("resolved"):
                        self._stats["abstain_resolved"] += 1
                    if out.get("incident") is not None:
                        self._stats["incidents_emitted"] += 1
                    self._results.append(out)
                self._emit(out)
            except VlmClientError as exc:
                with self._lock:
                    self._stats["errors"] += 1
                self._emit(
                    {
                        "timestamp": now_iso(),
                        "source": dict(item.record.get("source") or {}),
                        "tasks": list(item.decision.tasks),
                        "error": str(exc),
                    }
                )
            except Exception as exc:
                with self._lock:
                    self._stats["errors"] += 1
                self._emit(
                    {
                        "timestamp": now_iso(),
                        "source": dict(item.record.get("source") or {}),
                        "tasks": list(item.decision.tasks),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            finally:
                self._queue.task_done()

    def close(self, *, drain: bool = True, timeout_s: float = 15.0) -> None:
        self._stop.set()
        if not drain:
            while True:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout_s)

    def __enter__(self) -> AsyncSlowPathWorker:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close(drain=True)
