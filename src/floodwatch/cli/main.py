"""``floodwatch`` top-level CLI dispatcher."""

from __future__ import annotations

import sys

from floodwatch.cli import analyze, audit, calibrate, data, evaluate, training, vlm

USAGE = """usage: floodwatch <command> [options]

commands:
  analyze       image, folder, video, or RTSP stream -> Schema 1.0 JSONL + annotated output
  calibrate     conformal CQR, scene power-law, static-ref map, marks, single-view, hybrid
  data          dataset audit and builders (presence, detector, water, submergence, cctv)
  train         detector, presence, water (SegFormer / YOLO), submergence (v1)
  eval          detector, presence, water, submergence, flood-rule, cctv, cctv-suite
  audit         golden-set smoke test, latency benchmark, and camera onboarding config advisor
  vlm           local edge VLM Slow-Path verifier, benchmark, and offline data engine
"""

GROUPS = {
    "analyze": analyze.main,
    "calibrate": calibrate.main,
    "data": data.main,
    "train": training.main,
    "eval": evaluate.main,
    "audit": audit.main,
    "vlm": vlm.main,
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(USAGE)
        return 0
    command, rest = argv[0], argv[1:]
    handler = GROUPS.get(command)
    if handler is None:
        print(f"unknown command: {command}\n\n{USAGE}", file=sys.stderr)
        return 2
    rc = handler(rest)
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
