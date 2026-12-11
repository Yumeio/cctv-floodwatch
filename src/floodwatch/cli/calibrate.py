"""``floodwatch calibrate`` subcommands: conformal, scene, adapt, marks, infer-height."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from floodwatch.core.io import write_json

USAGE = """usage: floodwatch calibrate <command> [options]

commands:
  conformal     fit split-conformal CQR calibration from (lo_cm, hi_cm, truth_cm) CSV
  scene         fit site-specific power-law scene calibration + 8-block CV
  adapt         few-shot site adaptation (SAM2.1 pseudo-masks + fast decoder fine-tune + curve_fit)
  marks         fit marks-based power-law calibration from vertical-reference measurements
  infer-height  infer segment height from a reference object (single-view ratio)
"""


def _cmd_conformal(argv: list[str]) -> int:
    from floodwatch.calibration.conformal import fit_from_csv, save
    from floodwatch.schema.record import CALIBRATION_SOURCES

    ap = argparse.ArgumentParser(prog="floodwatch calibrate conformal")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=sorted(CALIBRATION_SOURCES), required=True)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--mode", choices=["scaled", "additive"], default="scaled")
    args = ap.parse_args(argv)
    cal = fit_from_csv(args.pairs, source=args.source, alpha=args.alpha, mode=args.mode)
    save(cal, args.out)
    print(json.dumps(cal, indent=2))
    return 0


def _cmd_scene(argv: list[str]) -> int:
    from floodwatch.evaluation.cctv_calibration import main as scene_main

    return scene_main(argv)


def _cmd_adapt(argv: list[str]) -> int:
    from floodwatch.calibration.site_adapt import main as adapt_main

    return adapt_main(argv)


def _cmd_marks(argv: list[str]) -> int:
    from floodwatch.calibration.vertical_ref import powerlaw_calibration

    ap = argparse.ArgumentParser(prog="floodwatch calibrate marks")
    ap.add_argument("--csv", required=True, help="CSV with water_fraction and depth_cm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="marks")
    args = ap.parse_args(argv)
    with open(args.csv, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    cal = powerlaw_calibration(
        [float(r["water_fraction"]) for r in rows],
        [float(r["depth_cm"]) for r in rows],
        source=args.source,
    )
    write_json(Path(args.out), cal)
    print(json.dumps(cal, indent=2))
    return 0


def _cmd_infer_height(argv: list[str]) -> int:
    from floodwatch.calibration.single_view import DEFAULT_HEIGHT_CM, infer_height

    ap = argparse.ArgumentParser(prog="floodwatch calibrate infer-height")
    ap.add_argument("--class", dest="cls", default="person", choices=sorted(DEFAULT_HEIGHT_CM))
    ap.add_argument("--ref-height-cm", type=float, default=None)
    ap.add_argument("--segment-px", type=float, required=True)
    ap.add_argument("--ref-px", type=float, required=True)
    args = ap.parse_args(argv)
    h_ref = args.ref_height_cm if args.ref_height_cm is not None else DEFAULT_HEIGHT_CM[args.cls]
    h = infer_height(h_ref, args.segment_px, args.ref_px)
    print(json.dumps({"height_cm": round(h, 2), "reference_class": args.cls, "reference_height_cm": h_ref}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(argv or [])
    if not argv or argv[0] in {"-h", "--help"}:
        print(USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    handlers = {
        "conformal": _cmd_conformal,
        "scene": _cmd_scene,
        "adapt": _cmd_adapt,
        "marks": _cmd_marks,
        "infer-height": _cmd_infer_height,
    }
    fn = handlers.get(cmd)
    if fn is None:
        print(f"unknown calibrate command: {cmd}\n\n{USAGE}", file=sys.stderr)
        return 2
    return fn(rest)
