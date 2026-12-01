"""FloodDET object-detector dataset builder (5-class v1 or unified 6-class v2 with COCO pseudo-labels)."""

from __future__ import annotations

import argparse
import collections
import shutil
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.models import pretrained_detector_weights
from floodwatch.config.paths import IMAGE_EXTS, get_paths, relpath
from floodwatch.core.geometry import iou_xyxy
from floodwatch.core.io import link_or_copy, write_json
from floodwatch.data.coco import SPLITS, clip_bbox, load_coco, parse_category
from floodwatch.data.manifests import load_exclusions

V1_NAMES = ["person", "bicycle", "car", "bus", "flood"]
V2_NAMES = ["person", "bicycle", "motorcycle", "car", "bus", "truck"]


def _yolo_line(cid: int, bbox: list[float], width: int, height: int) -> str | None:
    x, y, bw, bh = clip_bbox(bbox, width, height)
    if bw < 2.0 or bh < 2.0:
        return None
    cx, cy = (x + 0.5 * bw) / width, (y + 0.5 * bh) / height
    return f"{cid} {cx:.6f} {cy:.6f} {bw / width:.6f} {bh / height:.6f}"


def _resolve_coco_model(coco_weights: str | Path | None = None) -> Any:
    from ultralytics import YOLO

    if coco_weights is not None:
        return YOLO(str(coco_weights))
    legacy = pretrained_detector_weights()
    return YOLO(str(legacy) if legacy.is_file() else "yolo11m.pt")


def _yolo_lines_to_xyxy(lines: list[str], width: int, height: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    for ln in lines:
        parts = ln.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        x1, y1 = (cx - 0.5 * bw) * width, (cy - 0.5 * bh) * height
        x2, y2 = (cx + 0.5 * bw) * width, (cy + 0.5 * bh) * height
        boxes.append([x1, y1, x2, y2])
    return boxes


def _pseudo_label_batch(
    coco_model: Any,
    items: list[tuple[Path, int, int, list[list[float]]]],
    class_map: dict[str, int],
    *,
    conf: float = 0.45,
    iou_skip: float = 0.55,
) -> list[list[str]]:
    if coco_model is None or not items:
        return [[] for _ in items]
    preds = coco_model.predict(
        [str(p) for p, _, _, _ in items],
        imgsz=640,
        batch=min(32, len(items)),
        verbose=False,
        conf=conf,
    )
    out: list[list[str]] = []
    for (_, width, height, existing_boxes), res in zip(items, preds):
        lines: list[str] = []
        for cls_id, box in zip(res.boxes.cls.cpu().numpy(), res.boxes.xyxy.cpu().numpy()):
            name = res.names[int(cls_id)]
            if name not in class_map:
                continue
            xyxy = [float(v) for v in box]
            if any(iou_xyxy(xyxy, eb) >= iou_skip for eb in existing_boxes):
                continue
            x1, y1, x2, y2 = xyxy
            line = _yolo_line(class_map[name], [x1, y1, x2 - x1, y2 - y1], width, height)
            if line is not None:
                lines.append(line)
                existing_boxes.append(xyxy)
        out.append(lines)
    return out


def add_coco_pseudo_labels(
    out_dir: Path | None = None,
    *,
    coco_weights: str | Path | None = None,
    conf: float = 0.45,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Append deduplicated COCO pseudo-labels (``motorcycle``, ``truck``) to ``train``/``val`` labels."""
    from PIL import Image

    paths = get_paths()
    out = Path(out_dir) if out_dir is not None else (paths.processed / "detector")
    names = list(V2_NAMES)
    name_to_id = {n: i for i, n in enumerate(names)}
    extra_map = {c: name_to_id[c] for c in ("motorcycle", "truck")}
    coco_model = _resolve_coco_model(coco_weights)

    added: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        img_dir = out / "images" / split
        lbl_dir = out / "labels" / split
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        cnt = collections.Counter()
        for s0 in range(0, len(imgs), batch_size):
            chunk = imgs[s0 : s0 + batch_size]
            batch_items: list[tuple[Path, int, int, list[list[float]]]] = []
            existing_lines_list: list[list[str]] = []
            lbl_paths: list[Path] = []
            for p in chunk:
                with Image.open(p) as im:
                    w, h = im.size
                lp = lbl_dir / f"{p.stem}.txt"
                raw_lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()] if lp.is_file() else []
                keep_lines = [ln for ln in raw_lines if int(ln.split()[0]) not in extra_map.values()]
                existing_lines_list.append(keep_lines)
                lbl_paths.append(lp)
                batch_items.append((p, w, h, _yolo_lines_to_xyxy(keep_lines, w, h)))
            extras = _pseudo_label_batch(coco_model, batch_items, extra_map, conf=conf)
            for lp, base_lines, extra_lines in zip(lbl_paths, existing_lines_list, extras):
                merged = base_lines + extra_lines
                lp.write_text("\n".join(merged) + ("\n" if merged else ""), encoding="utf-8")
                for ln in extra_lines:
                    cnt[names[int(ln.split()[0])]] += 1
        added[split] = dict(cnt)
        print(f"[detector] pseudo-labeled {split}: {added[split]}", flush=True)
    return added


def build(
    out_dir: Path | None = None,
    *,
    unified_6class: bool = True,
    pseudo_label_missing: bool = False,
    pseudo_conf: float = 0.45,
    coco_weights: str | Path | None = None,
) -> dict[str, Any]:
    paths = get_paths()
    paths.ensure_dirs()
    src_root = DATASET_SPECS["flooddet"].path
    names = list(V2_NAMES if unified_6class else V1_NAMES)
    name_to_id = {n: i for i, n in enumerate(names)}
    default_name = "detector" if unified_6class else "det_a"
    out = Path(out_dir) if out_dir is not None else (paths.processed / default_name)

    for sub in ("images", "labels"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    exclusions = load_exclusions("flooddet")
    stats: dict[str, Any] = {}
    for split in SPLITS:
        data = load_coco(split, root=src_root)
        cats = {c["id"]: parse_category(c) for c in data["categories"]}
        anns_by_img: dict[int, list[dict]] = collections.defaultdict(list)
        for ann in data["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)
        excluded = set(exclusions.get(split, []))
        cnt = collections.Counter()
        n_imgs = 0
        for image in data["images"]:
            src = src_root / split / image["file_name"]
            if relpath(src, paths.root) in excluded or not src.is_file():
                continue
            lines: list[str] = []
            for ann in anns_by_img[image["id"]]:
                obj = cats[ann["category_id"]]["object_type"]
                if obj not in name_to_id:
                    continue
                line = _yolo_line(name_to_id[obj], ann["bbox"], image["width"], image["height"])
                if line is not None:
                    lines.append(line)
                    cnt[obj] += 1
            link_or_copy(src, out / "images" / split / image["file_name"])
            (out / "labels" / split / f"{Path(image['file_name']).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            n_imgs += 1
        stats[split] = {"images": n_imgs, "per_class": dict(cnt)}

    if pseudo_label_missing and unified_6class:
        added = add_coco_pseudo_labels(out, coco_weights=coco_weights, conf=pseudo_conf)
        for split, extra_cnt in added.items():
            stats[split]["per_class"].update(extra_cnt)

    yaml_text = (
        f"# FloodWatch detector dataset\npath: {out.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    )
    (out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    summary = {"dataset": default_name, "classes": names, "stats": stats, "dir": str(out)}
    write_json(out / "stats.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build YOLO object-detector dataset from FloodDET.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--legacy-5class", action="store_true", help="keep legacy 5-class det_a schema")
    ap.add_argument("--pseudo-label-coco", action="store_true", help="add motorcycle/truck pseudo-labels via COCO weights")
    ap.add_argument("--coco-model", default=None, help="optional COCO YOLO weights for pseudo-labeling (defaults to yolo11m.pt)")
    ap.add_argument("--pseudo-conf", type=float, default=0.45)
    ap.add_argument("--append-pseudo-only", action="store_true", help="only append/refresh COCO pseudo-labels on existing processed detector dir")
    args = ap.parse_args(argv)
    if args.append_pseudo_only:
        add_coco_pseudo_labels(Path(args.out) if args.out else None, coco_weights=args.coco_model, conf=args.pseudo_conf)
        return 0
    build(
        Path(args.out) if args.out else None,
        unified_6class=not args.legacy_5class,
        pseudo_label_missing=args.pseudo_label_coco,
        pseudo_conf=args.pseudo_conf,
        coco_weights=args.coco_model,
    )
    return 0
