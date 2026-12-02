"""``floodwatch audit`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch audit <command> [options]

commands:
  smoke         run shipped models on real test images and validate Schema 3.0
  bench         benchmark v1 vs v2 across PyTorch/ONNX and CPU/CUDA
"""

COMMANDS = {
    "smoke": "floodwatch.audit.smoke",
    "bench": "floodwatch.audit.benchmark",
}


def main(argv: list[str] | None = None) -> int:
    return run_group("audit", USAGE, COMMANDS, argv or [])
