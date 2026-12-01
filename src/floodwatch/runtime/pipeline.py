"""High-level runtime orchestration for image folders, videos, and live streams."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from floodwatch.core.io import write_json
from floodwatch.runtime.analyzer import FloodAnalyzer, summary_line
from floodwatch.runtime.overlay import annotate, save_annotated_image
from floodwatch.runtime.sources import RtspSource, VideoSource
from floodwatch.runtime.temporal import TemporalConfig, TemporalProcessor
from floodwatch.runtime.video_writer import HoldVideoWriter


def run_images(
    analyzer: FloodAnalyzer,
    files: list[Path],
    out_dir: Path,
    *,
    annotate_output: bool = True,
    quiet: bool = True,
) -> int:
    """Analyse still images into ``results.jsonl`` (+ ``annotated/*.jpg``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_fail = 0
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for path in files:
            try:
                with Image.open(path) as im:
                    im.load()
                    res = analyzer.analyze(im, name=path.name)
                    frame_bgr = annotate(im, res.record, res.water_mask) if annotate_output else None
            except Exception as exc:
                n_fail += 1
                print(f"{path.name}: FAILED ({type(exc).__name__}: {exc})", file=sys.stderr)
                continue
            fh.write(json.dumps(res.record, ensure_ascii=False) + "\n")
            if frame_bgr is not None:
                save_annotated_image(out_dir / "annotated" / f"{path.stem}_annotated.jpg", frame_bgr)
            if not quiet:
                print(summary_line(res.record))
    return 1 if n_fail == len(files) else 0


_UNSET = object()


def run_video(
    analyzer: FloodAnalyzer,
    path: Path,
    out_dir: Path,
    *,
    sample_fps: float = 1.0,
    annotate_output: bool = True,
    quiet: bool = True,
    temporal_cfg: TemporalConfig | None | object = _UNSET,
) -> int:
    """Analyse a video with optional Phase P5 temporal smoothing & event summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    source = VideoSource(path, sample_fps=sample_fps)
    t_cfg = TemporalConfig() if temporal_cfg is _UNSET else temporal_cfg
    temporal = TemporalProcessor(t_cfg, scale=analyzer.scale) if isinstance(t_cfg, TemporalConfig) else None
    writer: HoldVideoWriter | None = None

    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        try:
            for frame in source:
                fps = source.fps or 25.0
                res = analyzer.analyze(
                    frame.image,
                    name=path.name,
                    frame=frame.frame_index,
                    t_sec=frame.t_sec,
                    source_type="video",
                )
                rec = res.record
                if temporal is not None:
                    rec = temporal.process(rec, image=frame.image)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if annotate_output:
                    if writer is None:
                        writer = HoldVideoWriter(
                            out_dir / f"{path.stem}_annotated.mp4",
                            fps,
                            source.total_frames,
                            source.step,
                        )
                    writer.push(annotate(frame.image, rec, res.water_mask), int(frame.frame_index or 0))
                if not quiet:
                    print(f"t={float(frame.t_sec or 0.0):7.2f}s {summary_line(rec)}")
        finally:
            if writer is not None:
                writer.close()

    if temporal is not None:
        write_json(out_dir / "summary.json", temporal.summary().to_dict())
    return 0


def run_stream(
    analyzer: FloodAnalyzer,
    url: str,
    out_dir: Path,
    *,
    sample_fps: float = 1.0,
    max_frames: int | None = None,
    max_seconds: float | None = None,
    quiet: bool = True,
    temporal_cfg: TemporalConfig | None | object = _UNSET,
) -> dict[str, Any]:
    """Analyse a live RTSP/HTTP stream with reconnect and temporal event tracking."""
    out_dir.mkdir(parents=True, exist_ok=True)
    source = RtspSource(url, sample_fps=sample_fps, max_frames=max_frames, max_seconds=max_seconds)
    t_cfg = TemporalConfig() if temporal_cfg is _UNSET else temporal_cfg
    temporal = TemporalProcessor(t_cfg, scale=analyzer.scale) if isinstance(t_cfg, TemporalConfig) else None

    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fh:
        for frame in source:
            res = analyzer.analyze(
                frame.image,
                name=url,
                frame=frame.frame_index,
                t_sec=frame.t_sec,
                source_type="stream",
            )
            rec = res.record
            if temporal is not None:
                rec = temporal.process(rec, image=frame.image)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if not quiet:
                print(f"t={float(frame.t_sec or 0.0):7.2f}s {summary_line(rec)}")

    summary = temporal.summary().to_dict() if temporal is not None else {}
    if summary:
        write_json(out_dir / "summary.json", summary)
    return summary
