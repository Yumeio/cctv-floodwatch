"""Unit tests for Local Edge VLM Slow-Path, FloodKG fallback, Data Engine, and CLI."""

from __future__ import annotations

import csv
import http.server
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from floodwatch.cli import main as cli_main
from floodwatch.vlm.benchmark import run_hybrid_benchmark
from floodwatch.vlm.client import OpenAIVlmClient, VlmClientError
from floodwatch.vlm.config import LandmarkTable, SafetyConfig, VlmConfig, VlmEndpointConfig
from floodwatch.vlm.data_engine import audit_crops, is_locked_test_path, mine_dataset
from floodwatch.vlm.schemas import VERIFY_SCHEMA, parse_json_payload
from floodwatch.vlm.som import (
    CYAN_CONTOUR_RGB,
    compose_audit_pair,
    image_to_data_url,
    prepare_som_image,
)
from floodwatch.vlm.triggers import SlowPathTriggerPolicy, can_override_false_positive
from floodwatch.vlm.worker import AsyncSlowPathWorker, SlowPathService


class _StubVlmServer:
    """In-process OpenAI-compatible HTTP stub mimicking llama-server."""

    def __init__(self, responder):
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self.reject_json_schema_once = False
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    body = json.dumps({"data": [{"id": "qwen3-vl-2b-instruct"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.requests.append(payload)
                if parent.reject_json_schema_once and "response_format" in payload:
                    parent.reject_json_schema_once = False
                    self.send_response(400)
                    self.end_headers()
                    return
                content = parent.responder(payload)
                if isinstance(content, dict):
                    content = json.dumps(content, ensure_ascii=False)
                resp = {
                    "model": payload.get("model", "stub"),
                    "choices": [{"message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 32},
                }
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


def _dummy_img(w: int = 800, h: int = 600, color: tuple[int, int, int] = (40, 80, 120)) -> Image.Image:
    return Image.new("RGB", (w, h), color)


def _sample_abstain_record(name: str = "blue_wall.jpg", water_frac: float = 0.20, presence: float = 0.87) -> dict[str, Any]:
    return {
        "schema": "1.0",
        "source": {"type": "image", "name": name, "frame": None, "t_sec": None},
        "quality": {"flags": [], "hard_reject": False, "null_reason": None},
        "flood": {
            "is_flooded": True,
            "score": 0.99,
            "presence_score": presence,
            "water_fraction": water_frac,
            "rule": "logistic_v1",
        },
        "level": None,
        "depth": None,
        "evidence": [],
        "abstain": {"reason": "no_reference_object"},
        "model_versions": {},
    }


def test_config_and_floodkg_landmarks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLOODWATCH_VLM_URL", "http://127.0.0.1:9999/v1")
    cfg = VlmConfig.from_json()
    assert cfg.endpoint.base_url == "http://127.0.0.1:9999/v1"
    assert cfg.som.max_edge_px == 512

    table = LandmarkTable.from_json()
    assert "curb_overtopped" in table.landmark_ids
    ok = table.resolve("curb_overtopped", confidence=0.85)
    assert ok["resolved"] is True
    assert ok["depth"]["kind"] == "estimate"
    assert ok["depth"]["calibrated"] is False
    assert ok["depth"]["method"] == "vlm_landmark_fallback"
    assert ok["level"]["name"] == "b2"

    low_conf = table.resolve("curb_overtopped", confidence=0.40, min_confidence=0.65)
    assert low_conf["resolved"] is False
    assert low_conf["abstain_reason"] == "no_reference_object"

    none_lm = table.resolve("no_usable_landmark", confidence=0.99)
    assert none_lm["resolved"] is False


def test_som_renderer_and_json_parser() -> None:
    img = _dummy_img(1024, 512)
    mask = np.zeros((256, 512), dtype=np.uint8)
    mask[100:220, 100:400] = 1
    dets = [{"box": [200, 100, 420, 460], "class": "car", "conf": 0.9}]

    som = prepare_som_image(img, water_mask=mask, detections=dets, max_edge_px=512)
    assert max(som.size) == 512
    arr = np.asarray(som)
    # Cyan contour pixels should be drawn on the mask boundary
    cyan_hits = int(np.all(arr == np.array(CYAN_CONTOUR_RGB, dtype=np.uint8), axis=-1).sum())
    assert cyan_hits > 20

    pair = compose_audit_pair(img, _dummy_img(120, 160), box=[100, 100, 300, 400], panel_size=256)
    assert pair.width > 256
    url = image_to_data_url(som)
    assert url.startswith("data:image/jpeg;base64,")

    assert parse_json_payload('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_payload('Result: {"ok": true} done') == {"ok": True}


def test_triggers_and_zero_fn_safety_rule() -> None:
    policy = SlowPathTriggerPolicy()
    abstain_rec = _sample_abstain_record()
    d1 = policy.evaluate(abstain_rec, camera_id="cam1", now_s=10.0)
    assert d1.should_run is True
    assert "verify_fp" in d1.tasks
    assert "abstain_fallback" in d1.tasks

    # Cooldown prevents rapid re-firing within 4s
    d2 = policy.evaluate(abstain_rec, camera_id="cam1", now_s=11.0)
    assert d2.should_run is False

    # After cooldown expires, triggers again
    d3 = policy.evaluate(abstain_rec, camera_id="cam1", now_s=16.0)
    assert d3.should_run is True

    # Zero-FN Safety Rule: reject painted wall when no physical object evidence exists
    rejected, reason = can_override_false_positive(
        abstain_rec,
        {"is_real_flood": False, "fp_cause": "painted_surface", "confidence": 0.92},
        SafetyConfig(),
    )
    assert rejected is True
    assert "painted_surface" in reason

    # Zero-FN Safety Rule: block override when Fast-Path has confident deep object evidence
    deep_rec = dict(abstain_rec)
    deep_rec["abstain"] = None
    deep_rec["evidence"] = [{"group": "car", "conf": 0.85, "estimate_cm": 42.0}]
    rejected2, reason2 = can_override_false_positive(
        deep_rec,
        {"is_real_flood": False, "fp_cause": "wet_reflection", "confidence": 0.95},
        SafetyConfig(),
    )
    assert rejected2 is False
    assert reason2 == "blocked_by_strong_fast_evidence"

    # Zero-FN Safety Rule: block override when Fast-Path presence is >= 0.95
    high_pres_rec = _sample_abstain_record(presence=0.995)
    rejected3, reason3 = can_override_false_positive(
        high_pres_rec,
        {"is_real_flood": False, "fp_cause": "wet_reflection", "confidence": 0.95},
        SafetyConfig(),
    )
    assert rejected3 is False
    assert reason3.startswith("blocked_by_high_fast_presence:")


def test_client_fallback_circuit_breaker_and_async_worker(tmp_path: Path) -> None:
    def responder(payload: dict[str, Any]) -> dict[str, Any]:
        schema_name = (payload.get("response_format") or {}).get("json_schema", {}).get("name", "")
        if schema_name == "floodwatch_abstain_fallback":
            return {"is_real_flood": True, "landmark": "curb_overtopped", "reason": "water over curb", "confidence": 0.88}
        if schema_name == "floodwatch_incident_report":
            return {
                "passability": "avoid_motorbike",
                "hazards": ["stalled_vehicle"],
                "alert_vi": "Đường ngập qua vỉa hè, có xe chết máy, hạn chế xe máy đi qua.",
                "confidence": 0.86,
            }
        # verify_fp
        return {
            "is_real_flood": True,
            "fp_cause": "none",
            "water_evidence": "standing muddy water covering curb",
            "confidence": 0.91,
        }

    srv = _StubVlmServer(responder)
    try:
        ep = VlmEndpointConfig(base_url=srv.base_url, max_consecutive_errors=2, circuit_cooldown_s=60.0)
        client = OpenAIVlmClient(ep)
        ping = client.ping()
        assert ping["ok"] is True
        assert "qwen3-vl-2b-instruct" in ping["models"]

        # Graceful fallback when server rejects json_schema with HTTP 400
        srv.reject_json_schema_once = True
        resp = client.chat_json(
            [_dummy_img(128, 128)],
            system_prompt="sys",
            user_prompt="usr",
            schema_name="verify",
            schema=VERIFY_SCHEMA,
        )
        assert resp.data["is_real_flood"] is True

        # AsyncSlowPathWorker end-to-end
        cfg = VlmConfig(endpoint=ep)
        svc = SlowPathService(client, cfg, LandmarkTable.from_json())
        out_jsonl = tmp_path / "vlm_events.jsonl"
        with AsyncSlowPathWorker(svc, out_jsonl=out_jsonl) as worker:
            rec = _sample_abstain_record(name="cam_flood.jpg", water_frac=0.35)
            dec = worker.maybe_submit(_dummy_img(320, 240), rec, event_type="onset", now_s=100.0)
            assert dec.should_run is True

        assert out_jsonl.is_file()
        lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1
        assert lines[0]["fallback"]["resolved"] is True
        assert lines[0]["fallback"]["depth"]["estimate_cm"] == 22.0
        assert lines[0]["incident"]["passability"] == "avoid_motorbike"
        assert worker.stats["completed"] == 1
        assert worker.stats["abstain_resolved"] == 1
        assert worker.stats["incidents_emitted"] == 1

        # CLI ping & verify smoke against stub server
        rc_ping = cli_main.main(["vlm", "ping", "--base-url", srv.base_url])
        assert rc_ping == 0
        img_file = tmp_path / "one.jpg"
        _dummy_img(256, 256).save(img_file)
        rc_ver = cli_main.main(["vlm", "verify", str(img_file), "--base-url", srv.base_url])
        assert rc_ver == 0
    finally:
        srv.close()

    # Circuit breaker opens after server is closed
    broken_client = OpenAIVlmClient(
        VlmEndpointConfig(base_url=srv.base_url, timeout_s=1.0, max_consecutive_errors=2, circuit_cooldown_s=60.0)
    )
    for _ in range(2):
        with pytest.raises(VlmClientError):
            broken_client.chat_json(
                [_dummy_img(64, 64)],
                system_prompt="s",
                user_prompt="u",
                schema_name="v",
                schema=VERIFY_SCHEMA,
            )
    assert broken_client.circuit_open is True


def test_offline_data_engine_d1_guard_resume_and_benchmark(tmp_path: Path) -> None:
    assert is_locked_test_path("data/raw/AlleyFloodNet/flood_test_/non_flooded/a.jpg") is True
    assert is_locked_test_path("data/processed/severity_cls/images/test/00/c.jpg") is True
    assert is_locked_test_path("data/processed/severity_cls/images/train/00/c.jpg") is False

    # Prepare synthetic train & locked-test crops
    train_crop = tmp_path / "train" / "crop1.jpg"
    test_crop = tmp_path / "test" / "crop2.jpg"
    train_crop.parent.mkdir(parents=True)
    test_crop.parent.mkdir(parents=True)
    _dummy_img(100, 100).save(train_crop)
    _dummy_img(100, 100).save(test_crop)

    csv_path = tmp_path / "crops.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["review_id", "crop_path", "object_type", "true_level"])
        w.writeheader()
        w.writerow({"review_id": "R1", "crop_path": str(train_crop), "object_type": "car", "true_level": "4"})
        w.writerow({"review_id": "R2", "crop_path": str(test_crop), "object_type": "car", "true_level": "4"})

    def responder(payload: dict[str, Any]) -> dict[str, Any]:
        schema_name = (payload.get("response_format") or {}).get("json_schema", {}).get("name", "")
        if schema_name == "floodwatch_audit_crop":
            return {
                "crop_ok": False,
                "waterline_visible": "no",
                "issue": "crop_too_tight",
                "is_rider": False,
                "observed_class": "car",
                "estimated_band": "B2",
                "confidence": 0.88,
                "note": "bottom wheel cropped out",
            }
        if schema_name == "floodwatch_mine_dataset":
            return {
                "has_flood": False,
                "has_motorcycle": True,
                "has_truck": False,
                "is_severe_b4": False,
                "fp_cause": "painted_surface",
                "confidence": 0.91,
                "note": "blue wall with parked scooter",
            }
        # verify_fp for hybrid benchmark: reject blue wall, keep real flood
        user_text = payload["messages"][1]["content"][-1]["text"]
        if "blue_wall.jpg" in user_text:
            return {
                "is_real_flood": False,
                "fp_cause": "painted_surface",
                "water_evidence": "painted blue wall",
                "confidence": 0.94,
            }
        return {
            "is_real_flood": True,
            "fp_cause": "none",
            "water_evidence": "flooded road",
            "confidence": 0.93,
        }

    srv = _StubVlmServer(responder)
    try:
        cfg = VlmConfig(endpoint=VlmEndpointConfig(base_url=srv.base_url))
        client = OpenAIVlmClient(cfg.endpoint)

        out_jsonl = tmp_path / "audit.jsonl"
        rev_csv = tmp_path / "review.csv"
        s1 = audit_crops(csv_path, out_jsonl, review_csv=rev_csv, client=client, cfg=cfg)
        assert s1["processed"] == 1
        assert s1["skipped_d1_locked_test"] == 1
        assert rev_csv.is_file()

        # Resume should skip already-processed R1
        s2 = audit_crops(csv_path, out_jsonl, review_csv=rev_csv, client=client, cfg=cfg)
        assert s2["processed"] == 0
        assert s2["skipped_done"] == 1

        # Mine hard-neg + rare classes
        mine_dir = tmp_path / "mine_out"
        ms = mine_dataset(train_crop.parent, mine_dir, mode="both", client=client, cfg=cfg)
        assert ms["counts"]["hard_negatives"] == 1
        assert ms["counts"]["rare_motorcycle"] == 1

        # Hybrid benchmark using precomputed Fast-Path records
        pos_img = tmp_path / "real_flood.jpg"
        neg_img = tmp_path / "blue_wall.jpg"
        _dummy_img(128, 128).save(pos_img)
        _dummy_img(128, 128).save(neg_img)
        fast_by_name = {
            "real_flood.jpg": _sample_abstain_record(name="real_flood.jpg", water_frac=0.45, presence=0.95),
            "blue_wall.jpg": _sample_abstain_record(name="blue_wall.jpg", water_frac=0.20, presence=0.87),
        }
        report = run_hybrid_benchmark(
            [("pos", pos_img), ("neg", neg_img)],
            fast_records_by_name=fast_by_name,
            service=SlowPathService(client, cfg, LandmarkTable.from_json()),
            cfg=cfg,
            out_json=tmp_path / "hybrid_bench.json",
        )
        assert report["fast_only"]["specificity"] == 0.0
        assert report["hybrid_vlm"]["specificity"] == 1.0
        assert report["hybrid_vlm"]["recall"] == 1.0
        assert report["slow_path_stats"]["fp_rejected"] == 1
    finally:
        srv.close()
