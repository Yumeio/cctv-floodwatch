"""``floodwatch train`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch train <command> [options]

commands:
  detector      unified v1 YOLO11 reference-object detector (6-class or 13-class)
  water         v1 multi-task SegFormer water segmentation + flood presence
  submergence   v1 SubmergenceNet (timm backbone + RGB/RGBM + geometry, interval-censored NLL)
"""

COMMANDS = {
    "detector": "floodwatch.training.detector",
    "water": "floodwatch.training.water",
    "submergence": "floodwatch.training.submergence",
}


def main(argv: list[str] | None = None) -> int:
    return run_group("training", USAGE, COMMANDS, argv or [])
