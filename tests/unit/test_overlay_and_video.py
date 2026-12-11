"""Unit tests for responsive overlay rendering and media sources/writers."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from floodwatch.runtime.overlay import annotate, banner_lines, point_label
from floodwatch.runtime.sources import FolderSource, ImageSource, VideoSource
from floodwatch.runtime.video_writer import HoldVideoWriter
from floodwatch.schema.record import empty_record, level_block


def test_responsive_overlay_narrow_image_and_temporal_banner():
    # Narrow 300px image (like vd14 / vd22) must render without error and wrap banner cleanly.
    im = Image.fromarray(np.full((180, 300, 3), 90, dtype=np.uint8))
    mask = np.zeros((180, 300), dtype=np.uint8)
    mask[120:, :] = 1
    rec = empty_record("video", "narrow.mp4", frame=10, t_sec=10.0)
    rec["flood"].update(is_flooded=True, score=0.95, presence_score=0.95, water_fraction=0.33, rule="presence")
    rec["depth"] = {
        "estimate_cm": 22.0,
        "interval_cm": [12.0, 35.0],
        "interval_nominal_coverage": 0.8,
        "kind": "estimate",
        "method": "object_fusion",
        "n_evidence": 1,
        "calibrated": False,
        "calibration": None,
    }
    rec["level"] = level_block(22.0)
    rec["evidence"] = [
        {"group": "person", "cls": "person", "box": [240.0, 40.0, 295.0, 150.0], "conf": 0.9, "interval_cm": [12.0, 22.0, 35.0], "weight": 1.0, "table_provenance": "hypothesis", "source": "detector"}
    ]
    rec["temporal"] = {"display_level": "b2", "trend": "rising", "active_event_id": 1}
    lines = banner_lines(rec)
    assert any("temporal: b2 (rising) | event #1" in ln for ln in lines)

    canvas = annotate(im, rec, mask)
    assert canvas.shape == (180, 300, 3)
    assert point_label({"depth_cm": 0.0, "relation": "="}) == "dry"
    assert point_label({"depth_cm": 12.0, "relation": ">="}) == ">=12 cm"


def test_sources_and_hold_video_writer(tmp_path):
    img_path = tmp_path / "a.jpg"
    Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8)).save(img_path)
    frames = list(ImageSource(img_path))
    assert len(frames) == 1
    assert len(list(FolderSource(tmp_path))) == 1

    vid_path = tmp_path / "clip.mp4"
    writer = HoldVideoWriter(vid_path, fps=10.0, total_frames=10, step=5)
    bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    writer.push(bgr, 0)
    writer.push(bgr + 50, 5)
    writer.close()
    assert vid_path.is_file()

    cap = cv2.VideoCapture(str(vid_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n_frames == 10

    sampled = list(VideoSource(vid_path, sample_fps=2.0))
    assert len(sampled) == 2
