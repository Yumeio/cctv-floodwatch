"""FloodDET object-detector dataset builder (5-class v1 or unified 6-class v2 with COCO pseudo-labels)."""

from __future__ import annotations

import argparse
import collections
import shutil
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.models import pretrained_detector_weights
from floodwatch.config.paths import get_paths, relpath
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


def _pseudo_label_extra(
    coco_model: Any,
    img_path: Path,
    width: int,
    height: int,
    class_map: dict[str, int],
    conf: float = 0.45,
) -> list[str]:
    if coco_model is None:
        return []
    res = coco_model.predict(str(img_path), imgsz=640, verbose=False, conf=conf)[0]
    lines: list[str] = []
    for cls_id, box in zip(res.boxes.cls.cpu().numpy(), res.boxes.xyxy.cpu().numpy()):
        name = res.names[int(cls_id)]
        if name not in class_map:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        line = _yolo_line(class_map[name], [x1, y1, x2 - x1, y2 - y1], width, height)
        if line is not None:
            lines.append(line)
    return lines


def build(
    out_dir: Path | None = None,
    *,
    unified_6class: bool = True,
    pseudo_label_missing: bool = False,
    pseudo_conf: float = 0.45,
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

    coco_model = None
    extra_map = {c: name_to_id[c] for c in ("motorcycle", "truck") if c in name_to_id}
    if pseudo_label_missing and extra_map and pretrained_detector_weights().is_file():
        from ultralytics import YOLO

        coco_model = YOLO(str(pretrained_detector_weights()))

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
            if coco_model is not None and split in ("train", "val"):
                extra_lines = _pseudo_label_extra(coco_model, src, image["width"], image["height"], extra_map, conf=pseudo_conf)
                lines.extend(extra_lines)
                for ln in extra_lines:
                    cnt[names[int(ln.split()[0])]] += 1
            link_or_copy(src, out / "images" / split / image["file_name"])
            (out / "labels" / split / f"{Path(image['file_name']).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            n_imgs += 1
        stats[split] = {"images": n_imgs, "per_class": dict(cnt)}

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
    args = ap.parse_args(argv)
    build(Path(args.out) if args.out else None, unified_6class=not args.legacy_5class, pseudo_label_missing=args.pseudo_label_coco)
    return 0
