"""Shared single-file ONNX export helper for PyTorch models."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import torch


def export_single_file_onnx(
    model: torch.nn.Module,
    inputs: torch.Tensor | tuple[torch.Tensor, ...],
    out_path: str | Path,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    opset: int = 17,
) -> Path:
    """Export ``model`` into a self-contained ``.onnx`` file without ``.onnx.data`` sidecars."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": opset,
    }
    if dynamic_axes is not None:
        kwargs["dynamic_axes"] = dynamic_axes
    # PyTorch >= 2.9 defaults to dynamo=True which emits external .onnx.data sidecars
    # that package_models() does not copy; legacy TorchScript export keeps weights inline.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model.eval().cpu(), inputs, str(target), **kwargs)
    return target
