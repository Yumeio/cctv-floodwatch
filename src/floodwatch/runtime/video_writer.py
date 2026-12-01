"""MP4 annotation writer preserving source duration and FPS."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class AnnotatedVideoWriter:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        width, height = int(size[0]), int(size[1])
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.path), fourcc, float(fps), (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"cannot open video writer: {self.path}")
        self.fps = float(fps)
        self.size = (width, height)

    def write(self, frame_bgr: np.ndarray, repeat: int = 1) -> None:
        for _ in range(max(1, int(repeat))):
            self.writer.write(frame_bgr)

    def close(self) -> None:
        self.writer.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class HoldVideoWriter:
    """Holds each analysed frame until the next sampled frame to preserve original timing."""

    def __init__(self, path: str | Path, fps: float, total_frames: int | None = None, step: int = 1):
        self.path = Path(path)
        self.fps = float(fps)
        self.total_frames = total_frames
        self.step = max(1, int(step))
        self._writer: AnnotatedVideoWriter | None = None
        self._pending: np.ndarray | None = None
        self._pending_index = 0

    def push(self, frame_bgr: np.ndarray, frame_index: int) -> None:
        if self._writer is None:
            self._writer = AnnotatedVideoWriter(self.path, self.fps, (frame_bgr.shape[1], frame_bgr.shape[0]))
        if self._pending is not None:
            self._writer.write(self._pending, max(1, int(frame_index) - self._pending_index))
        self._pending, self._pending_index = frame_bgr, int(frame_index)

    def close(self) -> None:
        if self._writer is None:
            return
        if self._pending is not None:
            remaining = self.step if self.total_frames is None else int(self.total_frames) - self._pending_index
            self._writer.write(self._pending, max(1, remaining))
        self._writer.close()
