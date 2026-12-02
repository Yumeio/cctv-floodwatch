"""``floodwatch audit`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch audit <command> [options]

commands:
  smoke         run shipped v2 models on real test images and validate Schema 3.0
  bench         benchmark v2 across PyTorch/ONNX/TRT and CPU/CUDA (with optional annotated output)
"""

COMMANDS = {
    "smoke": "floodwatch.audit.smoke",
    "bench": "floodwatch.audit.benchmark",
}


def main(argv: list[str] | None = None) -> int:
    return run_group("audit", USAGE, COMMANDS, argv or [])
