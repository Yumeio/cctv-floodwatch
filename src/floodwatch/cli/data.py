"""``floodwatch data`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch data <command>

commands:
  audit                 registry inventory, decode check, pHash dedupe, and verify
  gates                 run automated Data Quality Gates (D1-D5) on processed datasets
  package               pack processed datasets into uncompressed .tar + sha256sums for Colab (D6)
  build presence        AlleyFloodNet train/val/test split
  build detector        FloodDET object-detector dataset (6-class v2 or 13-class v2.1)
  build water           UrbanFlood + V-FloodNet + zero-leakage negatives water_seg dataset
  build submergence     FloodDET + STURM crops with real teacher RGBM masks & 5D geometry
  build odu_cctv        ODU 2026 CCTV frames with sensor depths
  build floodx          floodX AVI clip manifest
  build vfloodnet       V-FloodNet water masks + test video frame manifest
"""

COMMANDS = {
    "audit": "floodwatch.data.audit",
    "gates": "floodwatch.data.quality_gates",
    "package": "floodwatch.data.quality_gates",
}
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
    args = list(argv or [])
    if args and args[0] == "package":
        from floodwatch.data import quality_gates

        return quality_gates.main(["package", *args[1:]])
    return run_group("data", USAGE, COMMANDS, args, nested={"build": BUILDERS})
