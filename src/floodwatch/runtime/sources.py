"""Frame sources for images, folders, videos (with mid-GOP retry), and live RTSP/HTTP streams."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Protocol, runtime_checkable

from PIL import Image

from floodwatch.config.paths import IMAGE_EXTS, VIDEO_EXTS
from floodwatch.core.time import format_ts as _fmt_ts
from floodwatch.core.time import parse_ts as _parse_ts


@dataclass
class Frame:
    image: Image.Image
    timestamp: str
    source: str
    index: int
    frame_index: int | None = None
    t_sec: float | None = None


@runtime_checkable
class FrameSource(Protocol):
    def __iter__(self) -> Iterator[Frame]: ...


class ImageSource:
    def __init__(self, path: str | Path, timestamp: str | None = None):
        self.path = Path(path)
        self.timestamp = timestamp

    def __iter__(self) -> Iterator[Frame]:
        if not self.path.is_file():
            raise FileNotFoundError(f"image not found: {self.path}")
        with Image.open(self.path) as im:
            yield Frame(im.convert("RGB"), self.timestamp or _fmt_ts(_parse_ts(None)), str(self.path), 0, 0, None)


class FolderSource:
    def __init__(self, path: str | Path, start_timestamp: str | None = None, step_s: float = 1.0):
        self.path = Path(path)
        self.start_timestamp = start_timestamp
        self.step_s = float(step_s)

    def _files(self) -> list[Path]:
        if not self.path.is_dir():
            raise NotADirectoryError(f"folder not found: {self.path}")
        return sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    def __iter__(self) -> Iterator[Frame]:
        start = _parse_ts(self.start_timestamp)
        for i, path in enumerate(self._files()):
            with Image.open(path) as im:
                yield Frame(
                    im.convert("RGB"),
                    _fmt_ts(start + timedelta(seconds=i * self.step_s)),
                    str(path),
                    i,
                    i,
                    round(i * self.step_s, 3),
                )


class VideoSource:
    """Decode a video file, retrying mid-GOP / transient read errors without shifting indices."""

    max_consecutive_failures = 30

    def __init__(
        self,
        path: str | Path,
        start_timestamp: str | None = None,
        sample_fps: float | None = 1.0,
        frame_interval_s: float | None = None,
    ):
        self.path = Path(path)
        self.start_timestamp = start_timestamp
        self.sample_fps = sample_fps
        self.frame_interval_s = float(frame_interval_s) if frame_interval_s is not None else None
        self.fps: float | None = None
        self.step: int = 1
        self.total_frames: int | None = None
        self.failed_reads: int = 0

    def __iter__(self) -> Iterator[Frame]:
        import cv2

        if not self.path.is_file():
            raise FileNotFoundError(f"video not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {self.path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 0:
                fps = 25.0
            step = 1
            if self.sample_fps is not None and self.sample_fps > 0:
                step = max(1, int(round(fps / float(self.sample_fps))))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.fps = fps
            self.step = step
            self.total_frames = total if total > 0 else None
            start = _parse_ts(self.start_timestamp)
            frame_index = 0
            emitted = 0
            failures = 0
            self.failed_reads = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    failures += 1
                    self.failed_reads += 1
                    if failures >= self.max_consecutive_failures:
                        break
                    continue
                failures = 0
                if frame_index % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    real_sec = (
                        frame_index * self.frame_interval_s
                        if self.frame_interval_s is not None and self.frame_interval_s > 0.0
                        else (frame_index / fps)
                    )
                    t_sec = round(real_sec, 3)
                    ts = start + timedelta(seconds=real_sec)
                    yield Frame(Image.fromarray(rgb), _fmt_ts(ts), str(self.path), emitted, frame_index, t_sec)
                    emitted += 1
                frame_index += 1
        finally:
            cap.release()


class RtspSource:
    """Live RTSP / HTTP stream source with automatic reconnect & exponential backoff."""

    def __init__(
        self,
        url: str,
        *,
        sample_fps: float = 1.0,
        max_frames: int | None = None,
        max_seconds: float | None = None,
        max_reconnects: int = 5,
        backoff_s: float = 1.0,
    ):
        self.url = url
        self.sample_fps = float(sample_fps)
        self.max_frames = max_frames
        self.max_seconds = max_seconds
        self.max_reconnects = int(max_reconnects)
        self.backoff_s = float(backoff_s)

    def __iter__(self) -> Iterator[Frame]:
        import cv2

        t0 = time.monotonic()
        last_sample = -1e9
        min_interval = 1.0 / max(self.sample_fps, 1e-3)
        emitted = 0
        reconnects = 0
        cap = cv2.VideoCapture(self.url)
        try:
            while True:
                if self.max_frames is not None and emitted >= self.max_frames:
                    break
                elapsed = time.monotonic() - t0
                if self.max_seconds is not None and elapsed >= self.max_seconds:
                    break
                if not cap.isOpened():
                    if reconnects >= self.max_reconnects:
                        raise RuntimeError(f"cannot open stream after {reconnects} retries: {self.url}")
                    time.sleep(min(self.backoff_s * (2**reconnects), 16.0))
                    reconnects += 1
                    cap.release()
                    cap = cv2.VideoCapture(self.url)
                    continue
                ok, bgr = cap.read()
                if not ok:
                    if reconnects >= self.max_reconnects:
                        break
                    time.sleep(min(self.backoff_s * (2**reconnects), 16.0))
                    reconnects += 1
                    cap.release()
                    cap = cv2.VideoCapture(self.url)
                    continue
                reconnects = 0
                now = time.monotonic()
                if (now - last_sample) < min_interval:
                    continue
                last_sample = now
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t_sec = round(now - t0, 3)
                yield Frame(Image.fromarray(rgb), _fmt_ts(_parse_ts(None)), self.url, emitted, emitted, t_sec)
                emitted += 1
        finally:
            cap.release()


def is_stream_url(target: str | Path) -> bool:
    s = str(target).strip().lower()
    return s.startswith(("rtsp://", "rtsps://", "http://", "https://"))


def open_source(
    path: str | Path,
    start_timestamp: str | None = None,
    sample_fps: float | None = 1.0,
    step_s: float = 1.0,
) -> FrameSource:
    if is_stream_url(path):
        return RtspSource(str(path), sample_fps=float(sample_fps or 1.0))
    p = Path(path)
    if p.is_dir():
        return FolderSource(p, start_timestamp=start_timestamp, step_s=step_s)
    if p.suffix.lower() in VIDEO_EXTS:
        return VideoSource(p, start_timestamp=start_timestamp, sample_fps=sample_fps)
    return ImageSource(p, timestamp=start_timestamp)
