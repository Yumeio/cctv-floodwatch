"""CLI wrapper for fitting and cross-validating scene calibrations (delegates math to calibration/scene.py)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from floodwatch.calibration.scene import fit_scene_calibration
from floodwatch.core.io import write_json


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit CCTV power-law scene calibration + 8-block CV.")
    ap.add_argument("--frames", required=True, help="CSV with water_fraction and sensor_1_cm")
    ap.add_argument("--out", required=True, help="Output calibration JSON")
    ap.add_argument("--camera", default="ODU-1")
    ap.add_argument("--date", default="")
    ap.add_argument("--water-model", default="odu_deeplabv3plus_rebuilt_trt_fp16")
    ap.add_argument("--n-folds", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.2)
    args = ap.parse_args(argv)

    with open(args.frames, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("water_fraction") and r.get("sensor_1_cm")]

    fractions = [float(r["water_fraction"]) for r in rows]
    depths = [float(r["sensor_1_cm"]) for r in rows]
    cal = fit_scene_calibration(
        fractions,
        depths,
        camera=args.camera,
        date=args.date,
        water_model=args.water_model,
        alpha=args.alpha,
        n_folds=args.n_folds,
    )
    write_json(Path(args.out), cal)
    print(json.dumps({"gate": cal["gate"], "a": cal["a"], "b": cal["b"]}, indent=2))
    return 0 if cal["gate"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
