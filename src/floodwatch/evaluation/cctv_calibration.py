"""CLI wrapper for fitting and cross-validating scene calibrations (delegates math to calibration/scene.py)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from floodwatch.calibration.scene import fit_scene_calibration
from floodwatch.core.io import write_json

DEFAULT_DEPTH_COLUMNS = ("depth_cm", "sensor_1_cm", "truth_cm", "level_cm")


def _resolve_depth_col(fieldnames: list[str] | None, explicit: str | None) -> str:
    cols = list(fieldnames or [])
    if explicit:
        if cols and explicit not in cols:
            raise ValueError(f"depth column {explicit!r} not found in CSV headers {cols}")
        return explicit
    for cand in DEFAULT_DEPTH_COLUMNS:
        if cand in cols:
            return cand
    raise ValueError(f"no depth column found in {cols}; pass --depth-col explicitly (expected one of {DEFAULT_DEPTH_COLUMNS})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit CCTV power-law scene calibration + blocked CV (camera-agnostic).")
    ap.add_argument("--frames", required=True, help="CSV with water_fraction and truth depth column")
    ap.add_argument("--out", required=True, help="Output calibration JSON")
    ap.add_argument("--camera", default="custom_camera", help="Camera/site identifier")
    ap.add_argument("--date", default="", help="Calibration capture date (YYYY-MM-DD)")
    ap.add_argument("--water-model", default="water_presence_v1", help="Water segmenter model name used to produce water_fraction")
    ap.add_argument("--wf-col", default="water_fraction", help="CSV column for water fraction")
    ap.add_argument("--depth-col", default=None, help="CSV column for ground-truth depth cm (auto-detects depth_cm/sensor_1_cm/truth_cm)")
    ap.add_argument("--threshold-cm", type=float, default=None, help="Two-regime split threshold cm (default: auto median depth)")
    ap.add_argument("--source", default="cm_check", choices=["cm_check", "marks", "synthetic_testbed"])
    ap.add_argument("--scope", default=None, help="Optional human-readable validity scope description")
    ap.add_argument("--n-folds", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.2)
    args = ap.parse_args(argv)

    with open(args.frames, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        depth_col = _resolve_depth_col(list(reader.fieldnames or []), args.depth_col)
        rows = [r for r in reader if r.get(args.wf_col) and r.get(depth_col)]

    fractions = [float(r[args.wf_col]) for r in rows]
    depths = [float(r[depth_col]) for r in rows]
    scope = args.scope or (
        f"camera {args.camera}"
        + (f", {args.date}" if args.date else "")
        + f", {min(depths):.1f}-{max(depths):.1f} cm, model {args.water_model}, valid only for this camera"
        if depths
        else f"site-specific CCTV calibration ({args.camera})"
    )
    cal = fit_scene_calibration(
        fractions,
        depths,
        camera=args.camera,
        date=args.date,
        water_model=args.water_model,
        scope=scope,
        source=args.source,
        threshold_cm=args.threshold_cm,
        alpha=args.alpha,
        n_folds=args.n_folds,
    )
    write_json(Path(args.out), cal)
    print(json.dumps({"gate": cal["gate"], "a": cal["a"], "b": cal["b"], "threshold_cm": cal["threshold_cm"]}, indent=2))
    return 0 if cal["gate"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
