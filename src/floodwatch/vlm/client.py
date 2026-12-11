"""Zero-dependency OpenAI-compatible HTTP client for Local Edge VLMs (llama-server / Ollama)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from floodwatch.vlm.config import VlmEndpointConfig
from floodwatch.vlm.schemas import parse_json_payload
from floodwatch.vlm.som import image_to_data_url


class VlmClientError(RuntimeError):
    """Raised when the VLM endpoint fails or the circuit breaker is open."""


@dataclass(frozen=True)
class VlmResponse:
    data: dict[str, Any]
    raw_text: str
    model: str
    latency_ms: float
    usage: dict[str, Any] = field(default_factory=dict)


class OpenAIVlmClient:
    """Lightweight OpenAI-compatible multimodal client with JSON Schema + circuit breaker."""

    def __init__(self, cfg: VlmEndpointConfig | None = None):
        self.cfg = cfg or VlmEndpointConfig()
        self._consecutive_errors = 0
        self._circuit_open_until = 0.0

    @property
    def circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_open_until

    def _record_success(self) -> None:
        self._consecutive_errors = 0
        self._circuit_open_until = 0.0

    def _record_error(self) -> None:
        self._consecutive_errors += 1
        if self._consecutive_errors >= self.cfg.max_consecutive_errors:
            self._circuit_open_until = time.monotonic() + self.cfg.circuit_cooldown_s

    def _request_json(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        if host in {"127.0.0.1", "localhost", "::1"}:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            resp_ctx = opener.open(req, timeout=timeout_s or self.cfg.timeout_s)
        else:
            resp_ctx = urllib.request.urlopen(req, timeout=timeout_s or self.cfg.timeout_s)
        with resp_ctx as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}

    def ping(self, *, timeout_s: float = 3.0) -> dict[str, Any]:
        """Probe ``/models`` (or ``/health`` fallback) on the local VLM server."""
        t0 = time.perf_counter()
        models_url = f"{self.cfg.base_url}/models"
        try:
            body = self._request_json("GET", models_url, timeout_s=timeout_s)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            models = [str(m.get("id") or m.get("name") or "") for m in (body.get("data") or [])]
            return {
                "ok": True,
                "base_url": self.cfg.base_url,
                "latency_ms": round(latency_ms, 2),
                "models": [m for m in models if m],
            }
        except Exception as exc:
            # llama-server also exposes /health at server root (without /v1)
            root_url = self.cfg.base_url[:-3] if self.cfg.base_url.endswith("/v1") else self.cfg.base_url
            try:
                body = self._request_json("GET", f"{root_url}/health", timeout_s=timeout_s)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "ok": body.get("status", "ok") == "ok",
                    "base_url": self.cfg.base_url,
                    "latency_ms": round(latency_ms, 2),
                    "health": body,
                    "models": [],
                }
            except Exception:
                return {
                    "ok": False,
                    "base_url": self.cfg.base_url,
                    "error": f"{type(exc).__name__}: {exc}",
                    "models": [],
                }

    def chat_json(
        self,
        images: Sequence[Image.Image],
        *,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: dict[str, Any],
        model: str | None = None,
        max_tokens: int | None = None,
        jpeg_quality: int = 85,
    ) -> VlmResponse:
        """Send 1+ images + prompts and return a validated JSON object."""
        if self.circuit_open:
            raise VlmClientError("VLM circuit breaker is open; skipping call to protect fast-path")

        use_model = model or self.cfg.online_model
        user_content: list[dict[str, Any]] = []
        for img in images:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_to_data_url(img, jpeg_quality=jpeg_quality)},
                }
            )
        user_content.append({"type": "text", "text": user_prompt})

        base_payload: dict[str, Any] = {
            "model": use_model,
            "temperature": self.cfg.temperature,
            "max_tokens": int(max_tokens or self.cfg.max_tokens),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        strict_payload = {
            **base_payload,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }

        url = f"{self.cfg.base_url}/chat/completions"
        t0 = time.perf_counter()
        try:
            try:
                body = self._request_json("POST", url, strict_payload)
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 422):
                    # Graceful fallback for servers that do not accept json_schema response_format.
                    body = self._request_json("POST", url, base_payload)
                else:
                    raise
            latency_ms = (time.perf_counter() - t0) * 1000.0
            choices = body.get("choices") or []
            if not choices:
                raise VlmClientError(f"missing choices in VLM response: {body}")
            raw_text = str((choices[0].get("message") or {}).get("content") or "")
            parsed = parse_json_payload(raw_text)
            self._record_success()
            return VlmResponse(
                data=parsed,
                raw_text=raw_text,
                model=str(body.get("model") or use_model),
                latency_ms=round(latency_ms, 2),
                usage=dict(body.get("usage") or {}),
            )
        except Exception as exc:
            self._record_error()
            if isinstance(exc, VlmClientError):
                raise
            raise VlmClientError(f"VLM request failed ({type(exc).__name__}: {exc})") from exc
