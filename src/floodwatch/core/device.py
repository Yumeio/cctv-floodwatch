"""Device string / torch.device parsing helpers shared across PyTorch, ONNX, and TensorRT."""

from __future__ import annotations

from typing import Any


def device_index(device: Any) -> int:
    """Return integer CUDA device index from an int, ``torch.device``, or string like ``'cuda:0'``."""
    if isinstance(device, int):
        return device
    if not isinstance(device, str):
        index = getattr(device, "index", None)
        if index is not None:
            return int(index)
    text = str(device)
    if text.startswith("cuda:"):
        return int(text.split(":", 1)[1])
    try:
        return int(text)
    except ValueError:
        return 0


def is_cpu_device(device: Any) -> bool:
    """Return True when ``device`` explicitly selects CPU execution."""
    if isinstance(device, str):
        return device.strip().lower() == "cpu"
    return getattr(device, "type", None) == "cpu"
