"""``floodwatch eval`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch eval <command> [options]

commands:
  detector      detector val/test metrics and gate
  presence      presence test metrics + bootstrap CI
  water         water IoU per source
  submergence   submergence interval metrics + Gate G2
  flood-rule    fit/evaluate two-signal flood decision rule
  cctv          CCTV sequence depth/flood evaluation
  cctv-suite    unified gate scorecard across all modules
"""

COMMANDS = {
    "detector": "floodwatch.evaluation.detector",
    "presence": "floodwatch.evaluation.presence",
    "water": "floodwatch.evaluation.water",
    "submergence": "floodwatch.evaluation.submergence",
    "flood-rule": "floodwatch.evaluation.flood_rule",
    "cctv": "floodwatch.evaluation.cctv",
    "cctv-suite": "floodwatch.evaluation.suite",
}


def main(argv: list[str] | None = None) -> int:
    return run_group("eval", USAGE, COMMANDS, argv or [])
