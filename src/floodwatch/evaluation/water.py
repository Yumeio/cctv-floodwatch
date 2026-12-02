"""Direct per-source and overall water-IoU evaluation."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.config.gates import water_gates
from floodwatch.config.paths import get_paths, resolve_asset
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso


def load_rows(split: str, dataset: str = "water_seg") -> list[dict[str, str]]:
    path = get_paths().processed / dataset / "manifest.csv"
    with open(path, encoding="utf-8", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


def accumulate_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[int, int, int, int]:
    p = np.asarray(pred_mask) > 0
    g = np.asarray(gt_mask) > 0
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    tn = int(np.logical_and(~p, ~g).sum())
    return tp, fp, fn, tn


def summarize_iou(counts_by_source: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, arr in counts_by_source.items():
        tp, fp, fn, tn = (int(v) for v in arr)
        w_iou = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[key] = {
            "water_iou": float(w_iou),
            "water_precision": float(prec),
            "water_recall": float(rec),
            "water_f1": float(f1),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    return out


def _evaluate_predictor(
    predict_mask_fn: Any,
    split: str,
    dataset: str = "water_seg",
) -> dict[str, Any]:
    paths = get_paths()
    rows = [r for r in load_rows(split, dataset) if r.get("mask")]
    agg: dict[str, np.ndarray] = collections.defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for r in rows:
        img_path = resolve_asset(r["image"], paths)
        gt = np.asarray(Image.open(resolve_asset(r["mask"], paths)).convert("L")) > 0
        pred = predict_mask_fn(img_path, gt.shape)
        counts = np.array(accumulate_iou(pred, gt), dtype=np.int64)
        agg[r["source"]] += counts
        agg["__all__"] += counts
    summary = summarize_iou(agg)
    overall = summary.pop("__all__", {})
    return {
        "split": split,
        "images": len(rows),
        "generated_at": now_iso(),
        "overall": overall,
        "by_source": summary,
        "gates": water_gates(overall) if overall else {},
    }


def evaluate_yolo(model: Any, split: str, imgsz: int = 640, dataset: str = "water_seg") -> dict[str, Any]:
    def _predict(img_path: Path, gt_shape: tuple[int, int]) -> np.ndarray:
        res = model.predict(str(img_path), imgsz=imgsz, verbose=False)[0]
        sm = getattr(res, "semantic_mask", None)
        if sm is None:
            return np.zeros(gt_shape, dtype=bool)
        arr = sm.data.cpu().numpy() if hasattr(sm.data, "cpu") else np.asarray(sm.data)
        arr = arr.argmax(0) if arr.ndim == 3 else arr
        pred = arr == 1
        if pred.shape != gt_shape:
            pred = (
                np.asarray(
                    Image.fromarray(pred.astype(np.uint8) * 255).resize(
                        (gt_shape[1], gt_shape[0]), Image.Resampling.NEAREST
                    )
                )
                > 0
            )
        return pred

    return _evaluate_predictor(_predict, split, dataset)


def evaluate_segformer(stage: Any, split: str, dataset: str = "water_seg") -> dict[str, Any]:
    def _predict(img_path: Path, gt_shape: tuple[int, int]) -> np.ndarray:
        with Image.open(img_path) as im:
            pred = np.asarray(stage(im.convert("RGB"))["water_mask"]) > 0
        if pred.shape != gt_shape:
            pred = (
                np.asarray(
                    Image.fromarray(pred.astype(np.uint8) * 255).resize(
                        (gt_shape[1], gt_shape[0]), Image.Resampling.NEAREST
                    )
                )
                > 0
            )
        return pred

    return _evaluate_predictor(_predict, split, dataset)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate water segmentation IoU.")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--dataset", default="water_seg")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    paths = get_paths()
    if args.weights:
        weights = Path(args.weights)
    elif (paths.models / "water_presence.pt").is_file() and not (paths.models / "water.pt").is_file():
        weights = paths.models / "water_presence.pt"
    else:
        weights = paths.models / "water.pt"

    from floodwatch.models.water_seg import is_segformer_checkpoint

    if is_segformer_checkpoint(weights):
        from floodwatch.runtime.stages import MultiTaskWaterPresenceStage, resolve_device

        stage = MultiTaskWaterPresenceStage(weights, resolve_device(args.device))
        res = evaluate_segformer(stage, args.split, args.dataset)
    else:
        from ultralytics import YOLO

        res = evaluate_yolo(YOLO(str(weights)), args.split, args.imgsz, args.dataset)
    if args.out:
        write_json(Path(args.out), res)
    print(json.dumps(res, indent=2))
    return 0
