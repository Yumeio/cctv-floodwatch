"""End-to-end integration tests with mock models for image folders and videos with temporal smoothing."""

from __future__ import annotations

import json

import cv2
import numpy as np
from PIL import Image

from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.pipeline import run_images, run_video
from floodwatch.runtime.temporal import TemporalConfig
from floodwatch.schema.record import validate


def _dummy_analyzer() -> FloodAnalyzer:
    def scene(_im):
        mask = np.zeros((120, 160), dtype=np.uint8)
        mask[70:, :] = 1
        return {"presence": 0.95, "water_fraction": float(mask.mean()), "water_mask": mask}

    def detector(_im):
        return [{"cls": "person", "conf": 0.9, "box": [40.0, 20.0, 90.0, 105.0], "source": "detector"}]

    def head(crops, groups, **_kw):
        edges = np.linspace(0.0, 1.0, 20)
        mids = 0.5 * (edges[:-1] + edges[1:])
        probs = np.exp(-((mids - 0.20) ** 2) / 0.005)
        probs = probs / probs.sum()
        return np.tile(probs, (len(crops), 1))

    return FloodAnalyzer(scene=scene, detector=detector, head=head)


def test_end_to_end_images_and_video_temporal(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(99)
    for name in ("01.jpg", "02.jpg"):
        arr = rng.integers(50, 200, size=(120, 160, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_dir / name)

    analyzer = _dummy_analyzer()
    out_img = tmp_path / "out_img"
    rc = run_images(analyzer, sorted(img_dir.glob("*.jpg")), out_img, annotate_output=True, quiet=True)
    assert rc == 0
    recs = [json.loads(line) for line in (out_img / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 2
    for r in recs:
        validate(r)
        assert r["depth"] is not None
    assert (out_img / "annotated" / "01_annotated.jpg").is_file()

    vid_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 120))
    for _i in range(25):
        frame = rng.integers(40, 210, size=(120, 160, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    out_vid = tmp_path / "out_vid"
    rc_v = run_video(
        analyzer,
        vid_path,
        out_vid,
        sample_fps=1.0,
        annotate_output=True,
        quiet=True,
        temporal_cfg=TemporalConfig(window_size=3, onset_persistence=2, end_persistence=2),
    )
    assert rc_v == 0
    v_recs = [json.loads(line) for line in (out_vid / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(v_recs) == 5
    for r in v_recs:
        validate(r)
        assert "temporal" in r
    summary = json.loads((out_vid / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_frames"] == 5
    assert len(summary["events"]) == 1
    assert (out_vid / "clip_annotated.mp4").is_file()
