"""``floodwatch train`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch train <command> [options]

commands:
  detector      YOLO object detector (6-class v2 YOLO11m or legacy det_a)
  presence      YOLO presence classifier
  water         water segmentation (SegFormer-B2 multi-task v2 or YOLO-sem v1)
  submergence   submergence head (ConvNeXt v2 or YOLO-cls v1, interval-censored NLL)
"""

COMMANDS = {
    "detector": "floodwatch.training.detector",
    "presence": "floodwatch.training.presence",
    "water": "floodwatch.training.water",
    "submergence": "floodwatch.training.submergence",
}


def main(argv: list[str] | None = None) -> int:
    return run_group("training", USAGE, COMMANDS, argv or [])
