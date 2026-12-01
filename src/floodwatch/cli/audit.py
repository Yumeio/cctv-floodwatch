"""``floodwatch audit`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch audit <command> [options]

commands:
  smoke         run shipped models on real test images and validate Schema 3.0
"""

COMMANDS = {"smoke": "floodwatch.audit.smoke"}


def main(argv: list[str] | None = None) -> int:
    return run_group("audit", USAGE, COMMANDS, argv or [])
