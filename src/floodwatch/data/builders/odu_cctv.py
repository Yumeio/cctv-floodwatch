"""ODU 2026 CCTV sequence builder (blocked 60/40 calib/test split with sensor depths in cm)."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import get_paths, relpath
from floodwatch.core.io import write_csv, write_json

CSV_NAME = "flooded_pixel_ratio_correlation.csv"
IMAGE_DIR = "image"
COLUMNS = ["path", "timestamp", "sensor_1_cm", "sensor_2_cm", "flooded_ratio_dataset", "split"]


def frame_number(path: Path) -> int:
    stem = Path(path).stem
    if "_" not in stem:
        raise ValueError(f"cannot parse frame number from {path.name!r}")
    return int(stem.rsplit("_", 1)[-1])


def blocked_split(n: int, calib_fraction: float = 0.6) -> tuple[int, int]:
    n_calib = math.floor(n * calib_fraction + 1e-9)
    return n_calib, n - n_calib


def build(raw_dir: Path | None = None, out_dir: Path | None = None, calib_fraction: float = 0.6) -> dict[str, Any]:
    paths = get_paths()
    raw = Path(raw_dir) if raw_dir is not None else DATASET_SPECS["odu_cctv"].path
    out = Path(out_dir) if out_dir is not None else (paths.processed / "odu_cctv")
    out.mkdir(parents=True, exist_ok=True)

    images = {frame_number(p): p for p in sorted((raw / IMAGE_DIR).glob("*.png"))}
    rows: list[dict[str, Any]] = []
    with open(raw / CSV_NAME, encoding="utf-8-sig", newline="") as fh:
        for rec in csv.DictReader(fh):
            num = int(rec["number"])
            if num not in images:
                continue
            rows.append(
                {
                    "path": relpath(images[num], paths.root),
                    "timestamp": rec["Time"].strip(),
                    "sensor_1_cm": round(float(rec["Sensor_1_SG"]) * 100.0, 4),
                    "sensor_2_cm": round(float(rec["Sensor_2_SG"]) * 100.0, 4),
                    "flooded_ratio_dataset": round(float(rec["flooded_ratio"]), 6),
                }
            )
    n_calib, _ = blocked_split(len(rows), calib_fraction)
    for i, r in enumerate(rows):
        r["split"] = "calib" if i < n_calib else "test"
    write_csv(out / "manifest.csv", COLUMNS, rows)
    summary = {"rows": len(rows), "calib": n_calib, "test": len(rows) - n_calib}
    write_json(out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build ODU 2026 CCTV manifest.")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--calib-fraction", type=float, default=0.6)
    args = ap.parse_args(argv)
    build(Path(args.raw) if args.raw else None, Path(args.out) if args.out else None, args.calib_fraction)
    return 0
