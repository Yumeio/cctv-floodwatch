"""Train unified v1 YOLO11 reference-object detector (6-class or 13-class)."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from floodwatch.config.gates import detector_gates
from floodwatch.config.paths import IMAGE_EXTS, SEED, get_paths
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso
from floodwatch.models.ultralytics import summarize_detection_val
from floodwatch.training.common import best_weights, run_dir


def _build_rare_oversampled_yaml(data_dir: Path, run_out: Path, *, max_repeat: int = 5, target_min: int = 400) -> Path:
    """Create a run-local YOLO yaml oversampling train images that contain rare classes."""
    img_dir = data_dir / "images" / "train"
    lbl_dir = data_dir / "labels" / "train"
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    cls_counts: collections.Counter[int] = collections.Counter()
    img_classes: dict[Path, set[int]] = {}
    for img_p in imgs:
        lp = lbl_dir / f"{img_p.stem}.txt"
        cids: set[int] = set()
        if lp.is_file():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if parts and parts[0].isdigit():
                    cid = int(parts[0])
                    cls_counts[cid] += 1
                    cids.add(cid)
        img_classes[img_p] = cids

    lines: list[str] = []
    for img_p in imgs:
        cids = img_classes[img_p]
        rep = 1
        for cid in cids:
            if cls_counts[cid] < target_min:
                rep = max(rep, min(max_repeat, max(1, round(target_min / max(cls_counts[cid], 1)))))
        for _ in range(rep):
            lines.append(str(img_p).replace("\\", "/"))

    train_txt = run_out / "train_balanced.txt"
    train_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    src_yaml_lines = (data_dir / "dataset.yaml").read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    for ln in src_yaml_lines:
        if ln.startswith("train:"):
            out_lines.append(f"train: {str(train_txt).replace(chr(92), '/')}")
        else:
            out_lines.append(ln)
    out_yaml = run_out / "dataset_balanced.yaml"
    out_yaml.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return out_yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train FloodWatch v1 object detector.")
    ap.add_argument("--dataset", default="detector", help="processed dataset folder (detector or detector_v21)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="false", choices=["false", "ram", "disk"], help="Ultralytics dataset cache mode")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--model", default="yolo11m.pt", help="base YOLO11 weights (e.g. yolo11n.pt, yolo11s.pt, yolo11m.pt)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--init-weights", default=None, help="optional existing checkpoint to warm-start fine-tuning")
    ap.add_argument("--rare-oversample", action="store_true", help="oversample train images containing rare classes")
    ap.add_argument("--lr0", type=float, default=None, help="optional initial learning rate override")
    ap.add_argument("--copy-paste", type=float, default=0.0, help="YOLO copy_paste augmentation probability")
    args = ap.parse_args(argv)

    paths = get_paths()
    data_dir = paths.processed / args.dataset
    data = data_dir / "dataset.yaml"
    rdir = run_dir(args.run)
    if args.rare_oversample and not args.resume:
        data = _build_rare_oversampled_yaml(data_dir, rdir)

    from ultralytics import YOLO

    if args.resume:
        model = YOLO(str(rdir / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(args.init_weights or args.model)
        cache_val: bool | str = False if args.cache == "false" else args.cache
        train_kwargs = dict(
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
            optimizer="AdamW" if args.lr0 is not None else "auto",
            cos_lr=True,
            warmup_epochs=1.0 if args.init_weights else 3.0,
            close_mosaic=min(10, max(2, args.epochs // 3)) if args.init_weights else 10,
            copy_paste=float(args.copy_paste),
            plots=True,
            verbose=True,
            seed=SEED,
            device=args.device,
        )
        if args.lr0 is not None:
            train_kwargs["lr0"] = float(args.lr0)
        model.train(**train_kwargs)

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
