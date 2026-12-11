"""V-FloodNet WaterDataset manifest builder (train pairs + unlabeled test video scenes)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import IMAGE_EXTS, get_paths, relpath
from floodwatch.core.io import write_csv, write_json

COLUMNS = ["split", "clip", "frame", "path", "mask_path"]


def _index_by_stem(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        return {}
    return {
        p.relative_to(root).with_suffix("").as_posix(): p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }


def build(raw_dir: Path | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    paths = get_paths()
    raw = Path(raw_dir) if raw_dir is not None else DATASET_SPECS["vfloodnet"].path
    out = Path(out_dir) if out_dir is not None else (paths.processed / "vfloodnet")
    out.mkdir(parents=True, exist_ok=True)

    images = _index_by_stem(raw / "train_images" / "JPEGImages")
    masks = _index_by_stem(raw / "train_images" / "Annotations")
    rows: list[dict[str, Any]] = []
    for stem in sorted(set(images) & set(masks)):
        clip = stem.split("/", 1)[0] if "/" in stem else "train_images"
        rows.append(
            {
                "split": "train",
                "clip": clip,
                "frame": Path(stem).name,
                "path": relpath(images[stem], paths.root),
                "mask_path": relpath(masks[stem], paths.root),
            }
        )

    tv_root = raw / "test_videos"
    if tv_root.is_dir():
        for scene_dir in sorted(p for p in tv_root.iterdir() if p.is_dir()):
            for frame in sorted(p for p in scene_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                rows.append(
                    {
                        "split": "test",
                        "clip": scene_dir.name,
                        "frame": frame.relative_to(scene_dir).with_suffix("").as_posix(),
                        "path": relpath(frame, paths.root),
                        "mask_path": "",
                    }
                )

    write_csv(out / "manifest.csv", COLUMNS, rows)
    summary = {
        "train_pairs": len([r for r in rows if r["split"] == "train"]),
        "test_frames": len([r for r in rows if r["split"] == "test"]),
    }
    write_json(out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build V-FloodNet manifest.")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    build(Path(args.raw) if args.raw else None, Path(args.out) if args.out else None)
    return 0
