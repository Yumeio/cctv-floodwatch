"""``floodwatch audit`` subcommands."""

from __future__ import annotations

from floodwatch.cli._dispatch import run_group

USAGE = """usage: floodwatch audit <command> [options]

commands:
  smoke         run shipped v1 models on real test images and validate Schema 1.0
  bench         benchmark v1 across PyTorch/ONNX/TRT and CPU/CUDA (with optional annotated output)
  camera        audit a new/rotated camera from real video/frames, score config (0-100), and emit optimal JSON configs
"""

COMMANDS = {
    "smoke": "floodwatch.audit.smoke",
    "bench": "floodwatch.audit.benchmark",
    "camera": "floodwatch.audit.camera",
}


def main(argv: list[str] | None = None) -> int:
    return run_group("audit", USAGE, COMMANDS, argv or [])
