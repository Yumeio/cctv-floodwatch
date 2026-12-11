"""FloodDET + multi-source YOLO object-detector dataset builder (v1 6-class & 13-class).

Combines:
- 6-class and 13-class ``v1`` taxonomy (8 dynamic + 5 static vertical-ref street classes).
- Strict SHA-256 cross-split deduplication (``test > val > train`` priority, Gate D1).
- Fast batched, conflict-aware COCO pseudo-labeling (``add_coco_pseudo_labels``) plus optional
  open-vocabulary YOLO-World teacher for non-COCO classes.
- External YOLO dataset merging (VisDrone / BDD100K / VN Traffic) with class-name remapping and
  synthetic bottom-waterline occlusion augmentation.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import IMAGE_EXTS, SEED, get_paths, relpath
from floodwatch.core.geometry import iou_xyxy
from floodwatch.core.io import link_or_copy, sha256_file, write_json
from floodwatch.data.coco import SPLITS, clip_bbox, load_coco, parse_category
from floodwatch.data.manifests import load_exclusions, load_phash_groups
from floodwatch.data.waterline_aug import augment_yolo_sample

V2_NAMES = ["person", "bicycle", "motorcycle", "car", "bus", "truck"]
V21_DYNAMIC_NAMES = ["person", "bicycle", "motorcycle", "car", "van_pickup", "bus", "truck", "tricycle"]
V21_STATIC_NAMES = ["traffic_cone", "bollard", "fire_hydrant", "trash_bin", "sign_post"]
V21_NAMES = V21_DYNAMIC_NAMES + V21_STATIC_NAMES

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


def _canonical_class(raw_name: str, name_to_id: dict[str, int]) -> str | None:
    key = raw_name.strip().lower()
    if key in name_to_id:
        return key
    mapped = EXTERNAL_CLASS_ALIASES.get(key)
    if mapped and mapped in name_to_id:
        return mapped
    return None


def _resolve_coco_model(coco_weights: str | Path | None = None) -> Any:
    from ultralytics import YOLO

    return YOLO(str(coco_weights) if coco_weights is not None else "yolo11m.pt")


def _resolve_open_vocab_model(ov_arg: str | None, prompts: list[str]) -> Any:
    if not ov_arg or not prompts:
        return None
    from ultralytics import YOLOWorld

    model = YOLOWorld(ov_arg)
    model.set_classes(prompts)
    return model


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
    teacher_model: Any,
    items: list[tuple[Path, int, int, list[list[float]]]],
    class_map: dict[str, int],
    *,
    conf: float = 0.45,
    iou_skip: float = 0.55,
    prompt_to_canonical: dict[str, str] | None = None,
) -> list[list[str]]:
    if teacher_model is None or not items or not class_map:
        return [[] for _ in items]
    preds = teacher_model.predict(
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
            raw_name = str(res.names[int(cls_id)])
            canon = (prompt_to_canonical or {}).get(raw_name) or _canonical_class(raw_name, class_map)
            if canon is None or canon not in class_map:
                continue
            xyxy = [float(v) for v in box]
            if any(iou_xyxy(xyxy, eb) >= iou_skip for eb in existing_boxes):
                continue
            x1, y1, x2, y2 = xyxy
            line = _yolo_line(class_map[canon], [x1, y1, x2 - x1, y2 - y1], width, height)
            if line is not None:
                lines.append(line)
                existing_boxes.append(xyxy)
        out.append(lines)
    return out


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


def add_coco_pseudo_labels(
    out_dir: Path | None = None,
    *,
    coco_weights: str | Path | None = None,
    open_vocab_weights: str | None = None,
    conf: float = 0.45,
    batch_size: int = 32,
    splits: tuple[str, ...] = ("train", "val"),
    names: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Append deduplicated batched COCO (and optional open-vocab) pseudo-labels to processed splits."""
    from PIL import Image

    paths = get_paths()
    out = Path(out_dir) if out_dir is not None else (paths.processed / "detector")
    if names is None:
        parsed = _load_external_yaml_names(out)
        names = [parsed[k] for k in sorted(parsed)] if parsed else list(V2_NAMES)
    name_to_id = {n: i for i, n in enumerate(names)}
    extra_map = {c: name_to_id[c] for c in ("motorcycle", "truck", "fire_hydrant", "sign_post") if c in name_to_id}
    coco_model = _resolve_coco_model(coco_weights) if extra_map else None

    ov_targets = {c: name_to_id[c] for c in OPEN_VOCAB_PROMPTS if c in name_to_id}
    ov_prompts = [OPEN_VOCAB_PROMPTS[c] for c in ov_targets]
    prompt_to_canon = {OPEN_VOCAB_PROMPTS[c]: c for c in ov_targets}
    ov_model = _resolve_open_vocab_model(open_vocab_weights, ov_prompts) if ov_targets else None

    pseudo_cids = set(extra_map.values()) | (set(ov_targets.values()) if ov_model is not None else set())
    added: dict[str, dict[str, int]] = {}
    for split in splits:
        img_dir = out / "images" / split
        lbl_dir = out / "labels" / split
        if not img_dir.is_dir():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        cnt: collections.Counter[str] = collections.Counter()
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
                is_external_gt = p.stem.startswith(("ext_", "synth_"))
                keep_lines = raw_lines if is_external_gt else [ln for ln in raw_lines if int(ln.split()[0]) not in pseudo_cids]
                existing_lines_list.append(keep_lines)
                lbl_paths.append(lp)
                batch_items.append((p, w, h, _yolo_lines_to_xyxy(keep_lines, w, h)))
            extras = _pseudo_label_batch(coco_model, batch_items, extra_map, conf=conf)
            ov_extras = (
                _pseudo_label_batch(
                    ov_model,
                    batch_items,
                    ov_targets,
                    conf=max(conf - 0.10, 0.25),
                    prompt_to_canonical=prompt_to_canon,
                )
                if ov_model is not None
                else [[] for _ in batch_items]
            )
            for lp, base_lines, extra_lines, ov_lines in zip(lbl_paths, existing_lines_list, extras, ov_extras):
                new_lines = extra_lines + ov_lines
                merged = base_lines + new_lines
                lp.write_text("\n".join(merged) + ("\n" if merged else ""), encoding="utf-8")
                for ln in new_lines:
                    cnt[names[int(ln.split()[0])]] += 1
        added[split] = dict(cnt)
        print(f"[detector] pseudo-labeled {split}: {added[split]}", flush=True)
    return added


def _merge_external_yolo_dir(
    ext_dir: Path,
    out: Path,
    names: list[str],
    name_to_id: dict[str, int],
    *,
    waterline_aug_prob: float = 0.0,
    max_per_split: int = 0,
    rng: random.Random,
    seen_sha: set[str] | None = None,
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
    for split in ("test", "val", "train"):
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
            if seen_sha is not None:
                dig = sha256_file(img_p)
                if dig in seen_sha:
                    continue
                seen_sha.add(dig)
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


def _merge_synth_dir(
    synth_dir: Path,
    out: Path,
    names: list[str],
    name_to_id: dict[str, int],
    *,
    seen_sha: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Merge ``synth/v1`` Blender flood scenes with exact visible bboxes into YOLO splits."""
    lbl_dir = synth_dir / "labels"
    if not lbl_dir.is_dir():
        return {}
    by_split: dict[str, dict[str, Any]] = {
        sp: {"images": 0, "per_class": collections.Counter()} for sp in ("test", "val", "train")
    }
    for jp in sorted(lbl_dir.glob("*.json")):
        try:
            rec = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        split = str(rec.get("split") or "")
        if split not in by_split:
            continue
        img_rel = rec.get("image")
        if not img_rel:
            continue
        src_img = synth_dir / str(img_rel)
        if not src_img.is_file():
            continue
        if seen_sha is not None:
            dig = sha256_file(src_img)
            if dig in seen_sha:
                continue
            seen_sha.add(dig)
        res_wh = rec.get("resolution") or [1280, 720]
        width, height = int(res_wh[0]), int(res_wh[1])
        lines: list[str] = []
        for obj in rec.get("objects") or []:
            vis = obj.get("visible_bbox_px")
            if not vis or len(vis) != 4 or int(obj.get("visible_pixels") or 0) <= 0:
                continue
            canon = _canonical_class(str(obj.get("cls") or ""), name_to_id)
            if canon is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in vis)
            line = _yolo_line(name_to_id[canon], [x1, y1, x2 - x1, y2 - y1], width, height)
            if line is not None:
                lines.append(line)
                by_split[split]["per_class"][canon] += 1
        if not lines and (rec.get("water") or {}).get("present", True):
            continue
        stem = f"synth_{rec.get('id') or jp.stem}"
        dst_img = out / "images" / split / f"{stem}{src_img.suffix.lower()}"
        dst_lbl = out / "labels" / split / f"{stem}.txt"
        link_or_copy(src_img, dst_img)
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        by_split[split]["images"] += 1
    return {
        sp: {"images": info["images"], "per_class": dict(info["per_class"])}
        for sp, info in by_split.items()
        if info["images"] > 0
    }


def build(
    out_dir: Path | None = None,
    *,
    extended_13class: bool = False,
    pseudo_label_missing: bool = True,
    pseudo_conf: float = 0.45,
    pseudo_splits: tuple[str, ...] = ("train", "val"),
    teacher_model_name: str | Path | None = None,
    coco_weights: str | Path | None = None,
    open_vocab_model_name: str | None = None,
    extra_yolo_dirs: tuple[Path, ...] = (),
    waterline_aug_prob: float = 0.40,
    max_external_per_split: int = 0,
    include_synth: bool = False,
    synth_dir: Path | None = None,
) -> dict[str, Any]:
    paths = get_paths()
    paths.ensure_dirs()
    src_root = DATASET_SPECS["flooddet"].path
    if extended_13class:
        names = list(V21_NAMES)
        default_name = "detector_v21"
    else:
        names = list(V2_NAMES)
        default_name = "detector"
    name_to_id = {n: i for i, n in enumerate(names)}
    out = Path(out_dir) if out_dir is not None else (paths.processed / default_name)

    for sub in ("images", "labels"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    exclusions = load_exclusions("flooddet")
    phash_groups = {str(k).replace("\\", "/"): int(v) for k, v in load_phash_groups().items() if int(v) >= 0}
    stats: dict[str, Any] = {}
    # Process test -> val -> train so SHA-256 & pHash duplicates never leak across splits (Gate D1).
    seen_sha: set[str] = set()
    blocked_phash: set[int] = set()
    for split in ("test", "val", "train"):
        data = load_coco(split, root=src_root)
        cats = {c["id"]: parse_category(c) for c in data["categories"]}
        anns_by_img: dict[int, list[dict]] = collections.defaultdict(list)
        for ann in data["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)
        excluded = set(exclusions.get(split, []))
        cnt: collections.Counter[str] = collections.Counter()
        n_imgs = 0
        split_phash: set[int] = set()
        for image in data["images"]:
            src = src_root / split / image["file_name"]
            src_rel = relpath(src, paths.root)
            if src_rel in excluded or not src.is_file():
                continue
            digest = sha256_file(src)
            if digest in seen_sha:
                continue
            gid = phash_groups.get(src_rel, -1)
            if gid >= 0 and gid in blocked_phash:
                continue
            seen_sha.add(digest)
            if gid >= 0:
                split_phash.add(gid)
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
        blocked_phash.update(split_phash)
        stats[split] = {"images": n_imgs, "per_class": dict(cnt), "pseudo_per_class": {}}

    if pseudo_label_missing:
        teacher_w = teacher_model_name or coco_weights
        added = add_coco_pseudo_labels(
            out,
            coco_weights=teacher_w,
            open_vocab_weights=open_vocab_model_name,
            conf=pseudo_conf,
            splits=pseudo_splits,
            names=names,
        )
        for split, extra_cnt in added.items():
            stats[split]["pseudo_per_class"] = dict(extra_cnt)
            for cname, val in extra_cnt.items():
                stats[split]["per_class"][cname] = stats[split]["per_class"].get(cname, 0) + val

    rng = random.Random(SEED)
    external_stats: dict[str, Any] = {}
    for ext_dir in extra_yolo_dirs:
        if ext_dir.is_dir():
            ext_info = _merge_external_yolo_dir(
                ext_dir,
                out,
                names,
                name_to_id,
                waterline_aug_prob=waterline_aug_prob,
                max_per_split=max_external_per_split,
                rng=rng,
                seen_sha=seen_sha,
            )
            external_stats[ext_dir.name] = ext_info
            for sp, info in ext_info.items():
                if sp in stats:
                    stats[sp]["images"] += int(info.get("images", 0))
                    for cname, val in (info.get("per_class") or {}).items():
                        stats[sp]["per_class"][cname] = stats[sp]["per_class"].get(cname, 0) + val
    if include_synth:
        s_dir = Path(synth_dir) if synth_dir is not None else (paths.data / "synth" / "v1")
        if s_dir.is_dir():
            sy_info = _merge_synth_dir(s_dir, out, names, name_to_id, seen_sha=seen_sha)
            external_stats["synth"] = sy_info
            for sp, info in sy_info.items():
                if sp in stats:
                    stats[sp]["images"] += int(info.get("images", 0))
                    for cname, val in (info.get("per_class") or {}).items():
                        stats[sp]["per_class"][cname] = stats[sp]["per_class"].get(cname, 0) + val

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
    ap = argparse.ArgumentParser(description="Build YOLO object-detector dataset (6-class or 13-class v1).")
    ap.add_argument("--out", default=None)
    ap.add_argument("--extended-13class", action="store_true", help="use v1 13-class taxonomy (8 dynamic + 5 static)")
    ap.add_argument("--pseudo-label-coco", dest="pseudo_label_coco", action="store_true", default=True)
    ap.add_argument("--no-pseudo-label-coco", dest="pseudo_label_coco", action="store_false")
    ap.add_argument("--teacher-model", default=None, help="COCO teacher weights (e.g. yolo11x.pt)")
    ap.add_argument("--coco-model", default=None, help="alias for --teacher-model")
    ap.add_argument("--open-vocab-model", default=None, help="optional YOLO-World weights for non-COCO classes")
    ap.add_argument("--pseudo-conf", type=float, default=0.45)
    ap.add_argument("--pseudo-splits", default="train,val", help="comma-separated splits to pseudo-label")
    ap.add_argument("--append-pseudo-only", action="store_true", help="only append/refresh pseudo-labels on existing processed dir")
    ap.add_argument("--extra-yolo-dir", action="append", default=[], help="external YOLO dataset dir to merge (repeatable)")
    ap.add_argument("--include-synth", action="store_true", help="merge synth/v1 scenes with exact visible boxes")
    ap.add_argument("--synth-dir", default=None, help="override synth/v1 directory")
    ap.add_argument("--waterline-aug-prob", type=float, default=0.40, help="synthetic bottom-water occlusion prob on external train images")
    ap.add_argument("--max-external-per-split", type=int, default=0, help="cap images per split from each external dir (0=unlimited)")
    args = ap.parse_args(argv)
    teacher_w = args.teacher_model or args.coco_model
    splits = tuple(s.strip() for s in args.pseudo_splits.split(",") if s.strip())
    if args.append_pseudo_only:
        add_coco_pseudo_labels(
            Path(args.out) if args.out else None,
            coco_weights=teacher_w,
            open_vocab_weights=args.open_vocab_model,
            conf=args.pseudo_conf,
            splits=splits,
        )
        return 0
    build(
        Path(args.out) if args.out else None,
        extended_13class=args.extended_13class,
        pseudo_label_missing=args.pseudo_label_coco,
        pseudo_conf=args.pseudo_conf,
        pseudo_splits=splits,
        teacher_model_name=teacher_w,
        open_vocab_model_name=args.open_vocab_model,
        extra_yolo_dirs=tuple(Path(p) for p in args.extra_yolo_dir),
        waterline_aug_prob=args.waterline_aug_prob,
        max_external_per_split=args.max_external_per_split,
        include_synth=args.include_synth,
        synth_dir=Path(args.synth_dir) if args.synth_dir else None,
    )
    return 0
