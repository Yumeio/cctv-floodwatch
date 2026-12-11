"""floodX experiment AVI clip manifest builder."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import get_paths, relpath
from floodwatch.core.io import write_csv, write_json

CLIP_RE = re.compile(r"^(?P<camera>[a-z]\d+_cam\d+)_instar_(?P<session>\d{6}[A-Z])$")
MANIFEST_COLUMNS = ["clip", "camera", "session", "path", "duration_s", "fps", "width", "height", "bytes"]


def build(raw_dir: Path | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    paths = get_paths()
    raw = Path(raw_dir) if raw_dir is not None else DATASET_SPECS["floodx"].path
    out = Path(out_dir) if out_dir is not None else (paths.processed / "floodx")
    out.mkdir(parents=True, exist_ok=True)

    index_path = raw / "_clip_index.json"
    clip_index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {}
    rows: list[dict[str, Any]] = []
    if raw.is_dir():
        for clip_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
            m = CLIP_RE.match(clip_dir.name)
            if not m:
                continue
            meta = clip_index.get(clip_dir.name, {})
            fps_val = meta.get("fps") or 26.0
            for avi in sorted(clip_dir.glob("*.avi")):
                rows.append(
                    {
                        "clip": clip_dir.name,
                        "camera": m.group("camera"),
                        "session": m.group("session"),
                        "path": relpath(avi, paths.root),
                        "duration_s": meta.get("duration_s", ""),
                        "fps": fps_val,
                        "width": meta.get("width", 1280),
                        "height": meta.get("height", 720),
                        "bytes": avi.stat().st_size,
                    }
                )
    write_csv(out / "manifest.csv", MANIFEST_COLUMNS, rows)
    summary = {"avis": len(rows), "clips": len({r["clip"] for r in rows})}
    write_json(out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build floodX clip manifest.")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    build(Path(args.raw) if args.raw else None, Path(args.out) if args.out else None)
    return 0
