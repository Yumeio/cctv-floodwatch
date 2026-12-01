"""``floodwatch data`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch data <command>

commands:
  audit                 registry inventory, decode check, pHash dedupe, and verify
  build presence        AlleyFloodNet train/val/test split
  build detector        FloodDET object-detector dataset (5-class v1 or 6-class v2)
  build water           UrbanFlood + negatives water segmentation dataset
  build submergence     FloodDET crops + STURM rows with f-interval labels
  build odu_cctv        ODU 2026 CCTV frames with sensor depths
  build floodx          floodX AVI clip manifest
  build vfloodnet       V-FloodNet water masks + test video frame manifest
"""

COMMANDS = {"audit": "floodwatch.data.audit"}
BUILDERS = {
    "presence": "floodwatch.data.builders.presence",
    "detector": "floodwatch.data.builders.detector",
    "flooddet": "floodwatch.data.builders.detector",
    "water": "floodwatch.data.builders.water",
    "submergence": "floodwatch.data.builders.submergence",
    "severity": "floodwatch.data.builders.submergence",
    "odu_cctv": "floodwatch.data.builders.odu_cctv",
    "floodx": "floodwatch.data.builders.floodx",
    "vfloodnet": "floodwatch.data.builders.vfloodnet",
}


def main(argv: list[str] | None = None) -> int:
    return run_group("data", USAGE, COMMANDS, argv or [], nested={"build": BUILDERS})
