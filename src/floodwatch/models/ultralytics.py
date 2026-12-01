"""Helpers around Ultralytics result objects."""

from __future__ import annotations

from typing import Any


def class_index(names: Any, wanted: str) -> int | None:
    if isinstance(names, dict):
        for index, name in names.items():
            if name == wanted:
                return int(index)
        return None
    for index, name in enumerate(names):
        if name == wanted:
            return index
    return None


def class_name(names: Any, index: int) -> str:
    return names[index] if isinstance(names, dict) else names[index]


def predict_kwargs(device: str | None = None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"verbose": False}
    if device:
        kwargs["device"] = device
    return kwargs


def summarize_detection_val(vm: Any, images: int | None = None, include_min: bool = True) -> dict[str, Any]:
    """Convert an Ultralytics detection validator result into pipeline metrics."""
    names = vm.names if isinstance(vm.names, dict) else {i: n for i, n in enumerate(vm.names)}
    per_class = {}
    for index, class_id in enumerate(vm.box.ap_class_index):
        per_class[names[int(class_id)]] = {
            "precision": float(vm.box.p[index]),
            "recall": float(vm.box.r[index]),
            "ap50": float(vm.box.ap50[index]),
            "ap": float(vm.box.ap[index]),
        }
    b4 = [value["recall"] for key, value in per_class.items() if key.endswith("_b4")]
    summary: dict[str, Any] = {
        "images": int(images if images is not None else (getattr(vm, "seen", 0) or 0)),
        "mAP50": float(vm.box.map50),
        "mAP50_95": float(vm.box.map),
        "precision_macro": float(vm.box.mp),
        "recall_macro": float(vm.box.mr),
        "per_class": per_class,
        "b4_recall_macro": float(sum(b4) / len(b4)) if b4 else None,
        "b4_recall_min": float(min(b4)) if b4 else None,
        "flood_recall": per_class.get("flood", {}).get("recall"),
        "conf": 0.001,
        "iou": 0.6,
    }
    if not include_min:
        summary.pop("b4_recall_min", None)
    return summary
