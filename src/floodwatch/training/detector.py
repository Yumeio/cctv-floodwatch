"""Train YOLO object detector (6-class unified YOLO11m for v2 Colab, or legacy 5-class det_a)."""

from __future__ import annotations

import argparse
import json

from floodwatch.config.gates import detector_gates
from floodwatch.config.models import pretrained_detector_weights
from floodwatch.config.paths import SEED, get_paths
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso
from floodwatch.models.ultralytics import summarize_detection_val
from floodwatch.training.common import best_weights, run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train FloodWatch object detector.")
    ap.add_argument("--dataset", default="detector", help="processed dataset folder (detector or det_a)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="false", choices=["false", "ram", "disk"], help="Ultralytics dataset cache mode")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--model", default="yolo11m.pt", help="base YOLO weights (e.g. yolo11m.pt or pretrained/yolo26n.pt)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args(argv)

    paths = get_paths()
    data = paths.processed / args.dataset / "dataset.yaml"
    if not data.is_file() and args.dataset == "detector" and (paths.processed / "det_a" / "dataset.yaml").is_file():
        data = paths.processed / "det_a" / "dataset.yaml"
    rdir = run_dir(args.run)

    from ultralytics import YOLO

    if args.resume:
        model = YOLO(str(rdir / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        base = args.model
        if base == "legacy" and pretrained_detector_weights().is_file():
            base = str(pretrained_detector_weights())
        model = YOLO(base)
        cache_val: bool | str = False if args.cache == "false" else args.cache
        model.train(
            data=str(data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            patience=args.patience,
            project=str(paths.runs),
            name=args.run,
            exist_ok=True,
            amp=True,
            cache=cache_val,
            optimizer="auto",
            cos_lr=True,
            close_mosaic=10,
            plots=True,
            verbose=True,
            seed=SEED,
            device=args.device,
        )

    best = best_weights(rdir, yolo=True)
    m = YOLO(str(best))
    metrics = {"run": args.run, "dataset": args.dataset, "generated_at": now_iso(), "config": vars(args), "best_weights": str(best), "splits": {}}
    for split in ("val", "test"):
        vm = m.val(data=str(data), split=split, imgsz=args.imgsz, batch=args.batch, conf=0.001, iou=0.6, plots=True, project=str(rdir), name=f"eval_{split}", exist_ok=True, verbose=False)
        metrics["splits"][split] = summarize_detection_val(vm)
        write_json(rdir / f"test_metrics_{split}.json", metrics["splits"][split])
    gates = detector_gates(metrics["splits"]["test"])
    metrics["gates"] = gates
    metrics["gate_pass"] = all(gates.values())
    if args.export_onnx:
        onnx_path = m.export(format="onnx", imgsz=args.imgsz, simplify=True)
        metrics["onnx"] = str(onnx_path)
    write_json(rdir / "metrics.json", metrics)
    print(json.dumps({"gates": gates, "mAP50": metrics["splits"]["test"]["mAP50"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
