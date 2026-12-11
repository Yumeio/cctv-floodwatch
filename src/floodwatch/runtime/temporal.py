"""Phase P5 / C2 / P3 temporal smoothing, level hysteresis, and flood event detection."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.domain.scale import DepthScale
from floodwatch.schema import record as schema_rec


@dataclass(frozen=True)
class TemporalConfig:
    window_size: int = 5
    max_rate_cm_per_s: float = 2.0
    hysteresis_cm: float = 1.5
    onset_persistence: int = 3
    end_persistence: int = 3
    scene_cut_threshold: float = 0.35
    max_gap_s: float = 30.0
    moving_camera: bool = False


def frame_luma_hist(image: Image.Image, bins: int = 32) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    hist, _ = np.histogram(gray, bins=bins, range=(0, 256))
    total = float(hist.sum())
    return (hist / total) if total > 0.0 else hist.astype(np.float64)


def hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * float(np.abs(a - b).sum())


class TemporalDepthFilter:
    """Sliding-window median + physical cm/s rate clamp with automatic cut/gap reset."""

    def __init__(self, cfg: TemporalConfig | None = None):
        self.cfg = cfg or TemporalConfig()
        self._window: deque[float] = deque(maxlen=max(1, int(self.cfg.window_size)))
        self._last_smoothed: float | None = None
        self._last_t: float | None = None
        self._last_hist: np.ndarray | None = None

    def reset(self) -> None:
        self._window.clear()
        self._last_smoothed = None

    def step(
        self,
        raw_cm: float | None,
        t_sec: float | None,
        *,
        image: Image.Image | None = None,
    ) -> tuple[float | None, bool]:
        """Return ``(smoothed_cm, reset_triggered)``."""
        reset = False
        if self._last_t is not None and t_sec is not None and (t_sec - self._last_t) > self.cfg.max_gap_s:
            self.reset()
            reset = True

        if image is not None:
            h = frame_luma_hist(image)
            if self._last_hist is not None and hist_distance(self._last_hist, h) >= self.cfg.scene_cut_threshold:
                self.reset()
                reset = True
            self._last_hist = h

        if raw_cm is None:
            if t_sec is not None:
                self._last_t = float(t_sec)
            return None, reset

        val = max(0.0, float(raw_cm))
        if (
            not self.cfg.moving_camera
            and self._last_smoothed is not None
            and self._last_t is not None
            and t_sec is not None
            and t_sec > self._last_t
        ):
            max_delta = self.cfg.max_rate_cm_per_s * (t_sec - self._last_t)
            val = float(np.clip(val, self._last_smoothed - max_delta, self._last_smoothed + max_delta))

        self._window.append(val)
        smoothed = float(np.median(np.asarray(self._window, dtype=np.float64)))
        self._last_smoothed = smoothed
        if t_sec is not None:
            self._last_t = float(t_sec)
        return round(smoothed, 2), reset


class LevelHysteresis:
    """Prevents b0..b4 flickering when depth hovers near a level threshold."""

    def __init__(self, margin_cm: float = 1.5, scale: DepthScale | None = None):
        self.margin_cm = float(margin_cm)
        self.scale = scale or DepthScale.from_json()
        self._active: int | None = None

    def update(self, depth_cm: float | None, is_flooded: bool | None) -> int:
        if is_flooded is False or (depth_cm is not None and depth_cm <= 0.0):
            self._active = 0
            return 0
        if depth_cm is None:
            return 0 if self._active is None else self._active

        raw_lvl = self.scale.level_of_cm(depth_cm)
        if self._active is None:
            self._active = raw_lvl
            return raw_lvl

        edges = self.scale.upper_edges_cm
        cur = self._active
        if raw_lvl > cur:
            # Step up once depth clearly clears the active upper boundary + hysteresis (or > 0 for b0->b1).
            edge = edges[cur] if cur < len(edges) else edges[-1]
            req = 0.0 if cur == 0 else (edge + self.margin_cm)
            if depth_cm > req:
                cur = raw_lvl
        elif raw_lvl < cur:
            lower_edge = edges[cur - 1]
            if depth_cm <= max(0.0, lower_edge - self.margin_cm):
                cur = raw_lvl
        self._active = cur
        return cur


@dataclass
class FloodEvent:
    event_id: int
    start_t: float
    end_t: float
    duration_s: float
    peak_cm: float | None
    peak_t: float | None
    peak_level: str
    frame_count: int
    trend: str


@dataclass
class VideoSummary:
    total_frames: int
    flooded_frames: int
    abstained_frames: int
    max_depth_cm: float | None
    max_depth_t: float | None
    max_level: str
    level_transitions_raw: int
    level_transitions_smoothed: int
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FloodEventDetector:
    """Persistence-based flood episode tracker + trend classifier."""

    def __init__(self, cfg: TemporalConfig | None = None, scale: DepthScale | None = None):
        self.cfg = cfg or TemporalConfig()
        self.scale = scale or DepthScale.from_json()
        self._active = False
        self._run_on = 0
        self._run_off = 0
        self._pending: list[tuple[float, float | None, int | None]] = []
        self._cur_frames = 0
        self._cur_depths: list[tuple[float, float]] = []
        self._cur_levels: list[int] = []
        self._start_t = 0.0
        self._last_flood_t = 0.0
        self.events: list[FloodEvent] = []

    @staticmethod
    def classify_trend(depths: list[tuple[float, float]], min_delta_cm: float = 2.0) -> str:
        if len(depths) < 2:
            return "steady"
        half = max(1, len(depths) // 2)
        early = float(np.mean([d for _, d in depths[:half]]))
        late = float(np.mean([d for _, d in depths[half:]]))
        delta = late - early
        if delta > min_delta_cm:
            return "rising"
        if delta < -min_delta_cm:
            return "receding"
        return "steady"

    def step(
        self,
        t_sec: float,
        is_flooded: bool | None,
        depth_cm: float | None,
        level_id: int | None,
    ) -> dict[str, Any]:
        if is_flooded:
            self._run_on += 1
            self._run_off = 0
            self._last_flood_t = float(t_sec)
            if not self._active:
                self._pending.append((float(t_sec), depth_cm, level_id))
                if self._run_on >= self.cfg.onset_persistence:
                    self._active = True
                    window = self._pending[-self.cfg.onset_persistence :]
                    self._start_t = window[0][0]
                    self._cur_frames = len(window)
                    self._cur_depths = [(ts, float(d)) for ts, d, _ in window if d is not None]
                    self._cur_levels = [int(lv) for _, _, lv in window if lv is not None]
                    self._pending.clear()
            else:
                self._cur_frames += 1
                if depth_cm is not None:
                    self._cur_depths.append((float(t_sec), float(depth_cm)))
                if level_id is not None:
                    self._cur_levels.append(int(level_id))
        else:
            self._run_off += 1
            self._run_on = 0
            self._pending.clear()
            if self._active and self._run_off >= self.cfg.end_persistence:
                self._close_event(self._last_flood_t)

        trend = self.classify_trend(self._cur_depths) if self._active else "dry"
        return {
            "active_event_id": (len(self.events) + 1) if self._active else None,
            "trend": trend,
        }

    def _close_event(self, end_t: float) -> None:
        if not self._active:
            return
        peak_cm: float | None = None
        peak_t: float | None = None
        if self._cur_depths:
            peak_t, peak_cm = max(self._cur_depths, key=lambda pair: pair[1])
            peak_cm = round(peak_cm, 2)
            peak_t = round(peak_t, 3)
        max_lvl_id = max(self._cur_levels) if self._cur_levels else (self.scale.level_of_cm(peak_cm) if peak_cm is not None else 1)
        self.events.append(
            FloodEvent(
                event_id=len(self.events) + 1,
                start_t=round(self._start_t, 3),
                end_t=round(end_t, 3),
                duration_s=round(max(0.0, end_t - self._start_t), 3),
                peak_cm=peak_cm,
                peak_t=peak_t,
                peak_level=self.scale.names[max_lvl_id],
                frame_count=self._cur_frames,
                trend=self.classify_trend(self._cur_depths),
            )
        )
        self._active = False
        self._cur_frames = 0
        self._cur_depths = []
        self._cur_levels = []

    def finalize(self, last_t: float) -> list[FloodEvent]:
        if self._active:
            self._close_event(last_t)
        return list(self.events)


class TemporalProcessor:
    """Applies temporal depth smoothing, hysteresis, and event tracking over a video/stream."""

    def __init__(self, cfg: TemporalConfig | None = None, scale: DepthScale | None = None):
        self.cfg = cfg or TemporalConfig()
        self.scale = scale or DepthScale.from_json()
        self.depth_filter = TemporalDepthFilter(self.cfg)
        self.hysteresis = LevelHysteresis(self.cfg.hysteresis_cm, scale=self.scale)
        self.detector = FloodEventDetector(self.cfg, scale=self.scale)
        self.total_frames = 0
        self.flooded_frames = 0
        self.abstained_frames = 0
        self._raw_levels: list[int] = []
        self._smooth_levels: list[int] = []
        self._max_cm: float | None = None
        self._max_t: float | None = None
        self._max_lvl_id = 0
        self._last_t = 0.0

    def process(self, record: dict[str, Any], image: Image.Image | None = None) -> dict[str, Any]:
        """Update ``record`` in-place with smoothed depth/level & ``temporal`` block, validated against Schema 1.0."""
        self.total_frames += 1
        t_sec = float(record["source"].get("t_sec") or 0.0)
        self._last_t = t_sec
        is_flooded = record["flood"].get("is_flooded")
        if is_flooded:
            self.flooded_frames += 1
        if record["abstain"] is not None:
            self.abstained_frames += 1

        raw_cm = record["depth"]["estimate_cm"] if record.get("depth") else None
        raw_lvl_id = record["level"]["id"] if record.get("level") else None
        if raw_lvl_id is not None:
            self._raw_levels.append(int(raw_lvl_id))

        smoothed_cm, reset = self.depth_filter.step(raw_cm, t_sec, image=image)
        if reset:
            self.hysteresis = LevelHysteresis(self.cfg.hysteresis_cm, scale=self.scale)

        if record.get("depth") is not None and smoothed_cm is not None:
            d = record["depth"]
            lo, hi = float(d["interval_cm"][0]), float(d["interval_cm"][1])
            d["estimate_cm"] = smoothed_cm
            d["interval_cm"] = [round(min(lo, smoothed_cm), 2), round(max(hi, smoothed_cm), 2)]
            record["level"] = schema_rec.level_block(smoothed_cm, scale=self.scale)
            if self._max_cm is None or smoothed_cm > self._max_cm:
                self._max_cm = smoothed_cm
                self._max_t = round(t_sec, 3)

        display_lvl_id = self.hysteresis.update(smoothed_cm, is_flooded)
        self._smooth_levels.append(display_lvl_id)
        if display_lvl_id > self._max_lvl_id:
            self._max_lvl_id = display_lvl_id

        ev_state = self.detector.step(t_sec, is_flooded, smoothed_cm, display_lvl_id)
        record["temporal"] = {
            "raw_cm": raw_cm,
            "smoothed_cm": smoothed_cm,
            "raw_level": self.scale.names[raw_lvl_id] if raw_lvl_id is not None else None,
            "display_level": self.scale.names[display_lvl_id],
            "reset": reset,
            **ev_state,
        }
        schema_rec.validate(record, scale=self.scale)
        return record

    def summary(self) -> VideoSummary:
        events = self.detector.finalize(self._last_t)

        def _transitions(seq: list[int]) -> int:
            return sum(1 for a, b in zip(seq, seq[1:]) if a != b)

        return VideoSummary(
            total_frames=self.total_frames,
            flooded_frames=self.flooded_frames,
            abstained_frames=self.abstained_frames,
            max_depth_cm=self._max_cm,
            max_depth_t=self._max_t,
            max_level=self.scale.names[self._max_lvl_id],
            level_transitions_raw=_transitions(self._raw_levels),
            level_transitions_smoothed=_transitions(self._smooth_levels),
            events=[asdict(e) for e in events],
        )
