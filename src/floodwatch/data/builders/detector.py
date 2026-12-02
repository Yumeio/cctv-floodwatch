"""FloodDET + multi-source YOLO object-detector dataset builder (v2 6-class & v2.1 13-class).

Upgrades over v1/v2.0:
- Supports both 6-class ``v2`` and 13-class ``v2.1`` taxonomy (8 dynamic reference classes + 5 static
  vertical-reference street classes: ``traffic_cone, bollard, fire_hydrant, trash_bin, sign_post``).
- Conflict-aware pseudo-labeling: never drops a pseudo box on top of an existing FloodDET ground-truth
  box (IoU guard), supports stronger COCO teacher (e.g. ``yolo11x.pt``) + optional Open-Vocab teacher
  (``YOLO-World``) for non-COCO classes.
- Supports merging external curated YOLO datasets (e.g. VisDrone, BDD100K, VN Traffic, CVAT-audited sets)
  with automatic class-name remapping and optional synthetic waterline-occlusion augmentation.
"""

from __future__ import annotations

import argparse
import collections
import random
import shutil
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.models import pretrained_detector_weights
from floodwatch.config.paths import IMAGE_EXTS, SEED, get_paths, relpath
from floodwatch.core.geometry import iou_xyxy
from floodwatch.core.io import link_or_copy, sha256_file, write_json
from floodwatch.data.coco import SPLITS, clip_bbox, load_coco, parse_category
from floodwatch.data.manifests import load_exclusions
from floodwatch.data.waterline_aug import augment_yolo_sample

V1_NAMES = ["person", "bicycle", "car", "bus", "flood"]
V2_NAMES = ["person", "bicycle", "motorcycle", "car", "bus", "truck"]
V21_DYNAMIC_NAMES = ["person", "bicycle", "motorcycle", "car", "van_pickup", "bus", "truck", "tricycle"]
V21_STATIC_NAMES = ["traffic_cone", "bollard", "fire_hydrant", "trash_bin", "sign_post"]
V21_NAMES = V21_DYNAMIC_NAMES + V21_STATIC_NAMES

# Canonical alias map for remapping external datasets (COCO, VisDrone, BDD100K, OpenImages, Roboflow).
EXTERNAL_CLASS_ALIASES: dict[str, str] = {
    "pedestrian": "person",
    "people": "person",
    "rider": "person",
    "bike": "bicycle",
    "motorbike": "motorcycle",
    "motor": "motorcycle",
    "scooter": "motorcycle",
    "sedan": "car",
    "suv": "car",
    "taxi": "car",
    "van": "van_pickup",
    "pickup": "van_pickup",
    "pickup_truck": "van_pickup",
    "minivan": "van_pickup",
    "awning-tricycle": "tricycle",
    "tricyle": "tricycle",
    "tuk_tuk": "tricycle",
    "cone": "traffic_cone",
    "safety_cone": "traffic_cone",
    "fire hydrant": "fire_hydrant",
    "hydrant": "fire_hydrant",
    "garbage_bin": "trash_bin",
    "dustbin": "trash_bin",
    "stop sign": "sign_post",
    "traffic_sign": "sign_post",
    "road_sign": "sign_post",
}

# Text prompts for open-vocabulary teacher (YOLO-World) mapped to canonical class names.
OPEN_VOCAB_PROMPTS: dict[str, str] = {
    "van_pickup": "van or pickup truck",
    "tricycle": "tricycle or tuk-tuk or cargo trike",
    "traffic_cone": "orange traffic cone",
    "bollard": "street bollard post",
    "fire_hydrant": "fire hydrant",
    "trash_bin": "street trash bin",
    "sign_post": "road sign post",
}


def _yolo_line(cid: int, bbox: list[float], width: int, height: int) -> str | None:
    x, y, bw, bh = clip_bbox(bbox, width, height)
    if bw < 2.0 or bh < 2.0:
        return None
    cx, cy = (x + 0.5 * bw) / width, (y + 0.5 * bh) / height
    return f"{cid} {cx:.6f} {cy:.6f} {bw / width:.6f} {bh / height:.6f}"


def _xywh_to_xyxy(bbox: list[float], width: int, height: int) -> list[float]:
    x, y, bw, bh = clip_bbox(bbox, width, height)
    return [x, y, x + bw, y + bh]


def _canonical_class(raw_name: str, name_to_id: dict[str, int]) -> str | None:
    key = raw_name.strip().lower()
    if key in name_to_id:
        return key
    mapped = EXTERNAL_CLASS_ALIASES.get(key)
    if mapped and mapped in name_to_id:
        return mapped
    return None


def _pseudo_label_extra(
    teacher_model: Any,
    img_path: Path,
    width: int,
    height: int,
    class_map: dict[str, int],
    *,
    existing_xyxy: list[list[float]] | None = None,
    conf: float = 0.45,
    conflict_iou: float = 0.55,
    prompt_to_canonical: dict[str, str] | None = None,
) -> tuple[list[str], list[list[float]]]:
    """Run teacher model to pseudo-label missing classes without overwriting existing GT boxes."""
    if teacher_model is None or not class_map:
        return [], []
    res = teacher_model.predict(str(img_path), imgsz=640, verbose=False, conf=conf)[0]
    lines: list[str] = []
    added_boxes: list[list[float]] = []
    occupied = list(existing_xyxy or [])
    for cls_id, box in zip(res.boxes.cls.cpu().numpy(), res.boxes.xyxy.cpu().numpy()):
        raw_name = str(res.names[int(cls_id)])
        canon = (prompt_to_canonical or {}).get(raw_name) or _canonical_class(raw_name, class_map)
        if canon is None or canon not in class_map:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        cand_xyxy = [x1, y1, x2, y2]
        if any(iou_xyxy(cand_xyxy, occ) >= conflict_iou for occ in occupied):
            continue
        line = _yolo_line(class_map[canon], [x1, y1, x2 - x1, y2 - y1], width, height)
        if line is not None:
            lines.append(line)
            occupied.append(cand_xyxy)
            added_boxes.append(cand_xyxy)
    return lines, added_boxes


def _load_external_yaml_names(ds_dir: Path) -> dict[int, str]:
    yaml_path = ds_dir / "dataset.yaml"
    if not yaml_path.is_file():
        yaml_path = ds_dir / "data.yaml"
    if not yaml_path.is_file():
        return {}
    names: dict[int, str] = {}
    in_names = False
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("names:"):
            rest = stripped[len("names:") :].strip()
            if rest.startswith("[") and rest.endswith("]"):
                items = [x.strip().strip("'\"") for x in rest[1:-1].split(",") if x.strip()]
                return {i: item for i, item in enumerate(items)}
            in_names = True
            continue
        if in_names:
            if ":" in stripped and not stripped.startswith("-"):
                k_str, v_str = stripped.split(":", 1)
                if k_str.strip().isdigit():
                    names[int(k_str.strip())] = v_str.strip().strip("'\"")
                    continue
            elif stripped.startswith("-"):
                names[len(names)] = stripped[1:].strip().strip("'\"")
                continue
            in_names = False
    return names


def _merge_external_yolo_dir(
    ext_dir: Path,
    out: Path,
    names: list[str],
    name_to_id: dict[str, int],
    *,
    waterline_aug_prob: float = 0.0,
    max_per_split: int = 0,
    rng: random.Random,
) -> dict[str, dict[str, Any]]:
    """Merge an external YOLO-format dataset (images/{split}, labels/{split}) with class remapping."""
    ext_names = _load_external_yaml_names(ext_dir)
    if not ext_names:
        return {}
    id_remap: dict[int, int] = {}
    for old_id, raw_name in ext_names.items():
        canon = _canonical_class(raw_name, name_to_id)
        if canon is not None:
            id_remap[old_id] = name_to_id[canon]
    if not id_remap:
        return {}

    tag = ext_dir.name
    merged_stats: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        img_d = ext_dir / "images" / split
        lbl_d = ext_dir / "labels" / split
        if not img_d.is_dir() or not lbl_d.is_dir():
            continue
        img_files = [p for p in sorted(img_d.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if max_per_split > 0 and len(img_files) > max_per_split:
            rng.shuffle(img_files)
            img_files = sorted(img_files[:max_per_split])

        cnt: collections.Counter[str] = collections.Counter()
        n_imgs = 0
        n_aug = 0
        for img_p in img_files:
            lbl_p = lbl_d / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                continue
            remapped: list[str] = []
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                old_cid = int(parts[0])
                if old_cid not in id_remap:
                    continue
                new_cid = id_remap[old_cid]
                remapped.append(f"{new_cid} {' '.join(parts[1:5])}")
            if not remapped:
                continue

            stem = f"ext_{tag}_{img_p.stem}"
            dst_img = out / "images" / split / f"{stem}{img_p.suffix.lower()}"
            dst_lbl = out / "labels" / split / f"{stem}.txt"
            link_or_copy(img_p, dst_img)
            dst_lbl.write_text("\n".join(remapped) + "\n", encoding="utf-8")
            for ln in remapped:
                cnt[names[int(ln.split()[0])]] += 1
            n_imgs += 1

            # Optional synthetic waterline occlusion copy (train split only).
            if split == "train" and waterline_aug_prob > 0.0 and rng.random() < waterline_aug_prob:
                aug_im, aug_lines = augment_yolo_sample(img_p, remapped, rng=rng)
                if aug_lines:
                    aug_stem = f"ext_{tag}_{img_p.stem}_wlocc"
                    aug_im.save(out / "images" / split / f"{aug_stem}.jpg", quality=92)
                    (out / "labels" / split / f"{aug_stem}.txt").write_text(
                        "\n".join(aug_lines) + "\n", encoding="utf-8"
                    )
                    for ln in aug_lines:
                        cnt[names[int(ln.split()[0])]] += 1
                    n_imgs += 1
                    n_aug += 1
        merged_stats[split] = {"images": n_imgs, "waterline_augmented": n_aug, "per_class": dict(cnt)}
    return merged_stats


def _resolve_teacher_model(teacher_arg: str | None) -> Any:
    from ultralytics import YOLO

    if teacher_arg:
        return YOLO(teacher_arg)
    if pretrained_detector_weights().is_file():
        return YOLO(str(pretrained_detector_weights()))
    return None


def _resolve_open_vocab_model(ov_arg: str | None, prompts: list[str]) -> Any:
    if not ov_arg or not prompts:
        return None
    from ultralytics import YOLOWorld

    model = YOLOWorld(ov_arg)
    model.set_classes(prompts)
    return model


def build(
    out_dir: Path | None = None,
    *,
    unified_6class: bool = True,
    extended_13class: bool = False,
    pseudo_label_missing: bool = True,
    pseudo_conf: float = 0.45,
    pseudo_splits: tuple[str, ...] = ("train", "val"),
    teacher_model_name: str | None = None,
    open_vocab_model_name: str | None = None,
    extra_yolo_dirs: tuple[Path, ...] = (),
    waterline_aug_prob: float = 0.40,
    max_external_per_split: int = 0,
) -> dict[str, Any]:
    paths = get_paths()
    paths.ensure_dirs()
    src_root = DATASET_SPECS["flooddet"].path
    if extended_13class:
        names = list(V21_NAMES)
        default_name = "detector_v21"
    elif unified_6class:
        names = list(V2_NAMES)
        default_name = "detector"
    else:
        names = list(V1_NAMES)
        default_name = "det_a"
    name_to_id = {n: i for i, n in enumerate(names)}
    out = Path(out_dir) if out_dir is not None else (paths.processed / default_name)

    for sub in ("images", "labels"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    coco_extra_classes = [c for c in ("motorcycle", "truck", "fire_hydrant", "sign_post") if c in name_to_id]
    coco_extra_map = {c: name_to_id[c] for c in coco_extra_classes}
    coco_model = _resolve_teacher_model(teacher_model_name) if (pseudo_label_missing and coco_extra_map) else None

    ov_targets = {c: name_to_id[c] for c in OPEN_VOCAB_PROMPTS if c in name_to_id}
    ov_prompts = [OPEN_VOCAB_PROMPTS[c] for c in ov_targets]
    prompt_to_canon = {OPEN_VOCAB_PROMPTS[c]: c for c in ov_targets}
    ov_model = _resolve_open_vocab_model(open_vocab_model_name, ov_prompts) if (pseudo_label_missing and ov_targets) else None

    exclusions = load_exclusions("flooddet")
    stats: dict[str, Any] = {}
    pseudo_split_set = set(pseudo_splits)
    # Process test -> val -> train so exact SHA-256 duplicates never leak across splits (Gate D1).
    seen_sha: set[str] = set()
    for split in ("test", "val", "train"):
        data = load_coco(split, root=src_root)
        cats = {c["id"]: parse_category(c) for c in data["categories"]}
        anns_by_img: dict[int, list[dict]] = collections.defaultdict(list)
        for ann in data["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)
        excluded = set(exclusions.get(split, []))
        cnt: collections.Counter[str] = collections.Counter()
        pseudo_cnt: collections.Counter[str] = collections.Counter()
        n_imgs = 0
        for image in data["images"]:
            src = src_root / split / image["file_name"]
            if relpath(src, paths.root) in excluded or not src.is_file():
                continue
            digest = sha256_file(src)
            if digest in seen_sha:
                continue
            seen_sha.add(digest)
            lines: list[str] = []
            gt_xyxy: list[list[float]] = []
            for ann in anns_by_img[image["id"]]:
                obj = cats[ann["category_id"]]["object_type"]
                if obj not in name_to_id:
                    continue
                line = _yolo_line(name_to_id[obj], ann["bbox"], image["width"], image["height"])
                if line is not None:
                    lines.append(line)
                    gt_xyxy.append(_xywh_to_xyxy(ann["bbox"], image["width"], image["height"]))
                    cnt[obj] += 1

            if split in pseudo_split_set:
                if coco_model is not None:
                    extra_lines, added = _pseudo_label_extra(
                        coco_model,
                        src,
                        image["width"],
                        image["height"],
                        coco_extra_map,
                        existing_xyxy=gt_xyxy,
                        conf=pseudo_conf,
                    )
                    lines.extend(extra_lines)
                    gt_xyxy.extend(added)
                    for ln in extra_lines:
                        cname = names[int(ln.split()[0])]
                        cnt[cname] += 1
                        pseudo_cnt[cname] += 1
                if ov_model is not None:
                    ov_lines, added_ov = _pseudo_label_extra(
                        ov_model,
                        src,
                        image["width"],
                        image["height"],
                        ov_targets,
                        existing_xyxy=gt_xyxy,
                        conf=max(pseudo_conf - 0.10, 0.25),
                        prompt_to_canonical=prompt_to_canon,
                    )
                    lines.extend(ov_lines)
                    gt_xyxy.extend(added_ov)
                    for ln in ov_lines:
                        cname = names[int(ln.split()[0])]
                        cnt[cname] += 1
                        pseudo_cnt[cname] += 1

            link_or_copy(src, out / "images" / split / image["file_name"])
            (out / "labels" / split / f"{Path(image['file_name']).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            n_imgs += 1
        stats[split] = {
            "images": n_imgs,
            "per_class": dict(cnt),
            "pseudo_per_class": dict(pseudo_cnt),
        }

    rng = random.Random(SEED)
    external_stats: dict[str, Any] = {}
    for ext_dir in extra_yolo_dirs:
        if ext_dir.is_dir():
            external_stats[ext_dir.name] = _merge_external_yolo_dir(
                ext_dir,
                out,
                names,
                name_to_id,
                waterline_aug_prob=waterline_aug_prob,
                max_per_split=max_external_per_split,
                rng=rng,
            )

    yaml_text = (
        f"# FloodWatch detector dataset ({default_name})\npath: {out.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    )
    (out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    summary = {
        "dataset": default_name,
        "classes": names,
        "dynamic_classes": [c for c in names if c in V21_DYNAMIC_NAMES],
        "static_classes": [c for c in names if c in V21_STATIC_NAMES],
        "stats": stats,
        "external": external_stats,
        "dir": str(out),
    }
    write_json(out / "stats.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build YOLO object-detector dataset (6-class v2 or 13-class v2.1).")
    ap.add_argument("--out", default=None)
    ap.add_argument("--legacy-5class", action="store_true", help="keep legacy 5-class det_a schema")
    ap.add_argument("--extended-13class", action="store_true", help="use v2.1 13-class taxonomy (8 dynamic + 5 static)")
    ap.add_argument("--pseudo-label-coco", dest="pseudo_label_coco", action="store_true", default=True)
    ap.add_argument("--no-pseudo-label-coco", dest="pseudo_label_coco", action="store_false")
    ap.add_argument("--teacher-model", default=None, help="COCO teacher weights (e.g. yolo11x.pt)")
    ap.add_argument("--open-vocab-model", default=None, help="optional YOLO-World weights for non-COCO classes")
    ap.add_argument("--pseudo-conf", type=float, default=0.45)
    ap.add_argument("--pseudo-splits", default="train,val", help="comma-separated splits to pseudo-label")
    ap.add_argument("--extra-yolo-dir", action="append", default=[], help="external YOLO dataset dir to merge (repeatable)")
    ap.add_argument("--waterline-aug-prob", type=float, default=0.40, help="synthetic bottom-water occlusion prob on external train images")
    ap.add_argument("--max-external-per-split", type=int, default=0, help="cap images per split from each external dir (0=unlimited)")
    args = ap.parse_args(argv)
    build(
        Path(args.out) if args.out else None,
        unified_6class=not args.legacy_5class,
        extended_13class=args.extended_13class,
        pseudo_label_missing=args.pseudo_label_coco,
        pseudo_conf=args.pseudo_conf,
        pseudo_splits=tuple(s.strip() for s in args.pseudo_splits.split(",") if s.strip()),
        teacher_model_name=args.teacher_model,
        open_vocab_model_name=args.open_vocab_model,
        extra_yolo_dirs=tuple(Path(p) for p in args.extra_yolo_dir),
        waterline_aug_prob=args.waterline_aug_prob,
        max_external_per_split=args.max_external_per_split,
    )
    return 0
