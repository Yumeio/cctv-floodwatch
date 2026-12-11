"""Evaluate object detector against FloodDET / detector dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from floodwatch.config.gates import detector_gates
from floodwatch.config.paths import get_paths
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso
from floodwatch.models.ultralytics import summarize_detection_val


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate YOLO object detector.")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--dataset", default="detector")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    paths = get_paths()
    weights = Path(args.weights) if args.weights else (paths.models / ("detector.pt" if (paths.models / "detector.pt").is_file() else "det_a.pt"))

    from ultralytics import YOLO

    model = YOLO(str(weights))
    model_names = set(model.names.values() if isinstance(model.names, dict) else model.names)
    data = paths.processed / args.dataset / "dataset.yaml"
    if not data.is_file() and args.dataset == "detector" and (paths.processed / "det_a" / "dataset.yaml").is_file():
        if {"motorcycle", "truck"} & model_names:
            raise SystemExit(
                "v1 6-class detector cannot be evaluated on 5-class 'det_a/dataset.yaml' (class IDs differ); "
                "run `floodwatch data build detector` first."
            )
        data = paths.processed / "det_a" / "dataset.yaml"

    vm = model.val(data=str(data), split=args.split, imgsz=args.imgsz, batch=args.batch, conf=0.001, iou=0.6, verbose=False)
    metrics = summarize_detection_val(vm)
    result = {"generated_at": now_iso(), "weights": str(weights), "split": args.split, "metrics": metrics, "gates": detector_gates(metrics)}
    if args.out:
        write_json(Path(args.out), result)
    print(json.dumps(result, indent=2))
    return 0
