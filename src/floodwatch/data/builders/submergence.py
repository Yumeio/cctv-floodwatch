"""Submergence head crop manifest builder (FloodDET + STURM with real pixel RGBM masks & 5D geometry).

Upgrades for v2.1:
- Optional ``--water-teacher`` (Model 1 ``water_presence.pt`` or ``.onnx``) generates pixel-accurate
  water masks for BOTH FloodDET scenes and STURM car crops, eliminating the rectangular FloodDET
  bbox mask and empty STURM mask mismatch under 4-channel ``RGBM`` training.
- Adds 5D geometry features: ``[aspect_ratio, rel_height, water_contact, bottom_y_norm, box_water_ratio]``.
- Supports ``--extra-manifest`` to merge audited motorcycle/truck/B4 crop manifests cleanly.
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import get_paths, relpath
from floodwatch.core.io import link_or_copy, write_csv, write_json
from floodwatch.core.time import now_iso
from floodwatch.data.coco import SPLITS, clip_bbox, load_coco, parse_category
from floodwatch.data.manifests import load_exclusions
from floodwatch.domain.tables import ObjectTables
from floodwatch.runtime.evidence import box_water_contact

CONTEXT = 0.35
CROP_SIZE = 256
COLUMNS = [
    "row_id",
    "source",
    "split",
    "crop_path",
    "mask_path",
    "object_class",
    "group",
    "scheme",
    "level_native",
    "f_lo",
    "f_hi",
    "f_exact",
    "depth_cm",
    "h_cm",
    "weight",
    "image_id",
    "aspect_ratio",
    "rel_height",
    "water_contact",
    "bottom_y_norm",
    "box_water_ratio",
    "note",
]
DEFAULT_WEIGHT = {"flooddet": 1.0, "sturm": 0.3, "extra": 1.0}


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:120]


def _audit(configs_dir: Path) -> tuple[dict[tuple[str, str], int], set[tuple[str, str]]]:
    corrected: dict[tuple[str, str], int] = {}
    unsure: set[tuple[str, str]] = set()
    for name, target in (("corrected_labels.csv", "corrected"), ("unsure_items.csv", "unsure")):
        path = configs_dir / "label_audit" / name
        if not path.is_file():
            continue
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["source_image"], Path(row["crop_path"]).stem.rsplit("_", 1)[-1])
                if target == "corrected" and row.get("corrected_level", "").strip() != "":
                    corrected[key] = int(row["corrected_level"])
                elif target == "unsure":
                    unsure.add(key)
    return corrected, unsure


def rasterize_flood_mask(flood_anns: list[dict[str, Any]], width: int, height: int) -> Image.Image | None:
    """Rasterize COCO 'flood' segmentation polygons (or bboxes) into a binary L mask."""
    if not flood_anns:
        return None
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    drawn = False
    for ann in flood_anns:
        ann_drawn = False
        segs = ann.get("segmentation") or []
        if isinstance(segs, list) and segs:
            for seg in segs:
                if isinstance(seg, list) and len(seg) >= 6:
                    pts = [(float(seg[k]), float(seg[k + 1])) for k in range(0, len(seg) - 1, 2)]
                    draw.polygon(pts, fill=255)
                    ann_drawn = True
                    drawn = True
        if not ann_drawn and ann.get("bbox"):
            bx, by, bw, bh = (float(v) for v in ann["bbox"])
            draw.rectangle([bx, by, bx + bw, by + bh], fill=255)
            drawn = True
    return mask if drawn else None


def _box_water_ratio(bbox_xyxy: list[float], mask_arr: np.ndarray | None) -> float:
    if mask_arr is None or mask_arr.ndim != 2 or mask_arr.size == 0:
        return 0.0
    mh, mw = mask_arr.shape
    x0 = max(0, min(mw - 1, int(round(bbox_xyxy[0]))))
    y0 = max(0, min(mh - 1, int(round(bbox_xyxy[1]))))
    x1 = max(x0 + 1, min(mw, int(round(bbox_xyxy[2]))))
    y1 = max(y0 + 1, min(mh, int(round(bbox_xyxy[3]))))
    patch = mask_arr[y0:y1, x0:x1]
    return float((patch > 0).mean()) if patch.size else 0.0


def _load_water_teacher(weights: Path | None, device: str | None = None):
    """Load Model 1 water_presence teacher (.engine, .onnx, or .pt) for generating real pixel masks."""
    if weights is None:
        return None
    wpath = Path(weights)
    if not wpath.is_file():
        raise FileNotFoundError(f"water teacher not found: {wpath}")
    suf = wpath.suffix.lower()
    if suf == ".engine":
        from floodwatch.runtime.onnx_stages import OnnxWaterPresenceStage
        from floodwatch.runtime.trt_stages import TrtEngineSession

        sess = TrtEngineSession(wpath, device=device or "cuda:0")
        return OnnxWaterPresenceStage(wpath, device=device or "cuda:0", session=sess, backend_label="tensorrt_fp16")
    if suf == ".onnx":
        from floodwatch.runtime.onnx_stages import OnnxWaterPresenceStage

        return OnnxWaterPresenceStage(wpath, device=device or "cuda:0")
    from floodwatch.runtime.stages import MultiTaskWaterPresenceStage, resolve_device

    return MultiTaskWaterPresenceStage(wpath, resolve_device(device))


def _predict_teacher_mask(
    teacher: Any,
    image_or_path: Image.Image | Path,
    width: int,
    height: int,
) -> Image.Image | None:
    if teacher is None:
        return None
    if isinstance(image_or_path, Image.Image):
        out = teacher(image_or_path)
    else:
        with Image.open(image_or_path) as im:
            out = teacher(im.convert("RGB"))
    m = out.get("water_mask")
    if m is None:
        return None
    arr = (np.asarray(m) > 0).astype(np.uint8) * 255
    mask_im = Image.fromarray(arr, mode="L")
    if mask_im.size != (width, height):
        mask_im = mask_im.resize((width, height), Image.Resampling.NEAREST)
    return mask_im


def make_crop(
    src: Path,
    bbox: list[float],
    width: int,
    height: int,
    dst: Path,
    size: int = CROP_SIZE,
    *,
    flood_mask: Image.Image | None = None,
    mask_dst: Path | None = None,
    level: int = 0,
    min_box_px: float = 2.0,
    src_image: Image.Image | None = None,
) -> dict[str, Any] | None:
    x, y, bw, bh = clip_bbox(bbox, width, height)
    if bw < min_box_px or bh < min_box_px:
        return None
    side = max(max(bw, bh) * (1.0 + 2.0 * CONTEXT), 32.0)
    cx, cy = x + bw / 2.0, y + bh / 2.0
    x1 = max(0.0, min(cx - side / 2.0, width - side))
    y1 = max(0.0, min(cy - side / 2.0, height - side))
    x2 = min(float(width), x1 + side)
    y2 = min(float(height), y1 + side)
    cbox = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
    if src_image is not None:
        crop = src_image.crop(cbox).resize((size, size), Image.Resampling.BILINEAR)
    else:
        with Image.open(src) as image:
            crop = image.convert("RGB").crop(cbox).resize((size, size), Image.Resampling.BILINEAR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dst, quality=92)

    mask_saved = False
    box_xyxy = [x, y, x + bw, y + bh]
    if flood_mask is not None:
        m_np = np.asarray(flood_mask)
        wc = box_water_contact(box_xyxy, m_np)
        wc_val = 0.0 if wc is None else round(float(wc), 4)
        bwr_val = round(_box_water_ratio(box_xyxy, m_np), 4)
        if mask_dst is not None:
            m_crop = flood_mask.crop(cbox).resize((size, size), Image.Resampling.NEAREST)
            mask_dst.parent.mkdir(parents=True, exist_ok=True)
            m_crop.save(mask_dst, compress_level=1)
            mask_saved = True
    elif int(level) == 0:
        wc_val = 0.0
        bwr_val = 0.0
        if mask_dst is not None:
            mask_dst.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (size, size), 0).save(mask_dst, compress_level=1)
            mask_saved = True
    else:
        wc_val = 0.75
        bwr_val = 0.35

    return {
        "aspect_ratio": round(bw / bh, 4),
        "rel_height": round(bh / max(float(height), 1.0), 4),
        "water_contact": wc_val,
        "bottom_y_norm": round((y + bh) / max(float(height), 1.0), 4),
        "box_water_ratio": bwr_val,
        "mask_saved": mask_saved,
    }


def build(
    out_dir: Path | None = None,
    *,
    sources: tuple[str, ...] = ("flooddet", "sturm"),
    workers: int = 8,
    water_teacher_path: Path | None = None,
    device: str | None = None,
    min_box_px: float = 2.0,
    extra_manifests: tuple[Path, ...] = (),
) -> dict[str, Any]:
    paths = get_paths()
    paths.ensure_dirs()
    tbl = ObjectTables.from_json(paths.configs / "object_tables.json")
    out = Path(out_dir) if out_dir is not None else (paths.processed / "submergence")
    out.mkdir(parents=True, exist_ok=True)
    crops_root = out / "crops"
    masks_root = out / "masks"
    for sub in (crops_root, masks_root):
        if sub.exists():
            shutil.rmtree(sub)

    teacher = _load_water_teacher(water_teacher_path, device=device)
    rows: list[dict[str, Any]] = []

    if "flooddet" in sources:
        fd_root = DATASET_SPECS["flooddet"].path
        corrected, unsure = _audit(paths.configs)
        exclusions = load_exclusions("flooddet")
        img_tasks = []
        for split in SPLITS:
            coco = load_coco(split, root=fd_root)
            cats = {c["id"]: parse_category(c) for c in coco["categories"]}
            imgs = {im["id"]: im for im in coco["images"]}
            excl = set(exclusions.get(split, []))
            flood_by_img: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
            obj_by_img: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
            for ann in coco["annotations"]:
                info = cats[ann["category_id"]]
                if info["object_type"] == "flood":
                    flood_by_img[ann["image_id"]].append(ann)
                else:
                    obj_by_img[ann["image_id"]].append((ann, info))
            for iid, objs in obj_by_img.items():
                im = imgs[iid]
                src = fd_root / split / im["file_name"]
                src_rel = relpath(src, paths.root)
                if src_rel in excl or not src.is_file():
                    continue
                items = []
                for ann, info in objs:
                    key = (src_rel, str(ann["id"]))
                    if key in unsure:
                        continue
                    level = corrected.get(key, info["level"])
                    stem = f"{_safe(info['object_type'])}_{_safe(Path(im['file_name']).stem)}_{ann['id']}"
                    dst = crops_root / split / f"{level:02d}" / f"{stem}.jpg"
                    mdst = masks_root / split / f"{level:02d}" / f"{stem}.png"
                    items.append((dst, mdst, ann["bbox"], info["object_type"], level, ann["id"]))
                if items:
                    img_tasks.append((split, src_rel, src, im["width"], im["height"], flood_by_img.get(iid, []), items))

        def _save_crops(split, src_rel, src, rgb_im, w, h, fmask, items):
            out_rows: list[dict[str, Any]] = []
            for dst, mdst, bbox, obj, lvl, ann_id in items:
                try:
                    geo = make_crop(
                        src,
                        bbox,
                        w,
                        h,
                        dst,
                        flood_mask=fmask,
                        mask_dst=mdst,
                        level=lvl,
                        min_box_px=min_box_px if split == "train" else 2.0,
                        src_image=rgb_im,
                    )
                except Exception:
                    continue
                if geo is None:
                    continue
                grp = tbl.group_of(obj)
                lo, hi = tbl.level_interval("flooddet_fraction_hypothesis", lvl)
                out_rows.append(
                    {
                        "source": "flooddet",
                        "split": split,
                        "crop_path": relpath(dst, paths.root),
                        "mask_path": relpath(mdst, paths.root) if geo["mask_saved"] else "",
                        "object_class": obj,
                        "group": grp,
                        "scheme": "flooddet_fraction_hypothesis",
                        "level_native": lvl,
                        "f_lo": lo,
                        "f_hi": hi,
                        "f_exact": "",
                        "depth_cm": "",
                        "h_cm": tbl.height_prior(grp)[0],
                        "weight": DEFAULT_WEIGHT["flooddet"],
                        "image_id": src_rel,
                        "aspect_ratio": geo["aspect_ratio"],
                        "rel_height": geo["rel_height"],
                        "water_contact": geo["water_contact"],
                        "bottom_y_norm": geo["bottom_y_norm"],
                        "box_water_ratio": geo["box_water_ratio"],
                        "note": f"ann{ann_id}",
                    }
                )
            return out_rows

        def _work_img_no_teacher(task):
            split, src_rel, src, w, h, f_anns, items = task
            with Image.open(src) as im:
                rgb_im = im.convert("RGB")
            fmask = rasterize_flood_mask(f_anns, w, h)
            return _save_crops(split, src_rel, src, rgb_im, w, h, fmask, items)

        if teacher is not None:
            # Overlap GPU teacher inference on main thread with parallel CPU crop/mask saving.
            pending = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, (split, src_rel, src, w, h, _f_anns, items) in enumerate(img_tasks, 1):
                    try:
                        with Image.open(src) as im:
                            rgb_im = im.convert("RGB")
                        fmask = _predict_teacher_mask(teacher, rgb_im, w, h)
                    except Exception:
                        continue
                    pending.append(pool.submit(_save_crops, split, src_rel, src, rgb_im, w, h, fmask, items))
                    if len(pending) >= workers * 4:
                        rows.extend(pending.pop(0).result())
                    if idx % 2000 == 0:
                        print(f"[submergence] flooddet {idx}/{len(img_tasks)} scenes...", flush=True)
                for fut in pending:
                    rows.extend(fut.result())
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for chunk in pool.map(_work_img_no_teacher, img_tasks):
                    rows.extend(chunk)

    if "sturm" in sources:
        st_root = DATASET_SPECS["sturm"].path
        images_dir = st_root / "flooded_cars" / "upscaled_images"
        for split in ("train", "val", "test"):
            txt = st_root / f"{split}.txt"
            if not txt.is_file():
                continue
            for line in txt.read_text(encoding="utf-8").splitlines():
                rel = line.strip().replace("\\", "/")
                if not rel:
                    continue
                lvl = int(rel.split("/")[0].replace("Level", ""))
                p = images_dir / rel
                if not p.is_file():
                    continue
                lo, hi = tbl.level_interval("sturm_car_proposed", lvl)
                cdst = crops_root / split / f"sturm_{lvl:02d}" / f"{_safe(p.stem)}{p.suffix.lower()}"
                link_or_copy(p, cdst)
                mask_rel = ""
                wc_val = 0.0 if lvl == 0 else round(min(0.95, 0.3 + 0.2 * lvl), 3)
                bwr_val = 0.0 if lvl == 0 else round(min(0.85, 0.15 + 0.18 * lvl), 3)
                mdst = masks_root / split / f"sturm_{lvl:02d}" / f"{_safe(p.stem)}.png"
                if lvl == 0:
                    mdst.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("L", (CROP_SIZE, CROP_SIZE), 0).save(mdst, compress_level=1)
                    mask_rel = relpath(mdst, paths.root)
                elif teacher is not None:
                    with Image.open(p) as im:
                        rgb_im = im.convert("RGB")
                        sw, sh = rgb_im.size
                    tmask = _predict_teacher_mask(teacher, rgb_im, sw, sh)
                    if tmask is not None:
                        mdst.parent.mkdir(parents=True, exist_ok=True)
                        tmask.resize((CROP_SIZE, CROP_SIZE), Image.Resampling.NEAREST).save(mdst, compress_level=1)
                        mask_rel = relpath(mdst, paths.root)
                        m_np = np.asarray(tmask)
                        wc_est = box_water_contact([0.0, 0.0, float(sw), float(sh)], m_np)
                        if wc_est is not None:
                            wc_val = round(float(wc_est), 4)
                        bwr_val = round(float((m_np > 0).mean()), 4)
                rows.append(
                    {
                        "source": "sturm",
                        "split": split,
                        "crop_path": relpath(cdst, paths.root),
                        "mask_path": mask_rel,
                        "object_class": "car",
                        "group": "car",
                        "scheme": "sturm_car_proposed",
                        "level_native": lvl,
                        "f_lo": lo,
                        "f_hi": hi,
                        "f_exact": "",
                        "depth_cm": "",
                        "h_cm": tbl.height_prior("car")[0],
                        "weight": DEFAULT_WEIGHT["sturm"],
                        "image_id": rel,
                        "aspect_ratio": 1.4,
                        "rel_height": 0.35,
                        "water_contact": wc_val,
                        "bottom_y_norm": 0.85,
                        "box_water_ratio": bwr_val,
                        "note": "teacher_mask" if (teacher is not None and lvl > 0 and mask_rel) else "",
                    }
                )

    for ext_csv in extra_manifests:
        if not ext_csv.is_file():
            continue
        with open(ext_csv, encoding="utf-8", newline="") as fh:
            for erow in csv.DictReader(fh):
                filled = {col: erow.get(col, "") for col in COLUMNS}
                if not filled["source"]:
                    filled["source"] = "extra"
                if not filled["weight"]:
                    filled["weight"] = DEFAULT_WEIGHT["extra"]
                if not filled["bottom_y_norm"]:
                    filled["bottom_y_norm"] = 0.75
                if not filled["box_water_ratio"]:
                    filled["box_water_ratio"] = filled["water_contact"] or 0.35
                rows.append(filled)

    for i, r in enumerate(rows):
        r["row_id"] = i
    write_csv(out / "manifest.csv", COLUMNS, rows)
    with_mask = sum(1 for r in rows if r.get("mask_path"))
    summary = {
        "generated_at": now_iso(),
        "rows": len(rows),
        "with_mask": with_mask,
        "mask_coverage": round(with_mask / max(len(rows), 1), 4),
        "teacher_used": str(water_teacher_path) if water_teacher_path else None,
        "by_source_split": {
            f"{k[0]}/{k[1]}": v
            for k, v in sorted(collections.Counter((r["source"], r["split"]) for r in rows).items())
        },
        "by_group": dict(collections.Counter(r["group"] for r in rows)),
    }
    write_json(out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build submergence crop manifest (FloodDET + STURM + RGBM masks).")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sources", default="flooddet,sturm")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--water-teacher", default=None, help="Model 1 water_presence (.pt/.onnx) for real pixel RGBM masks")
    ap.add_argument("--device", default=None)
    ap.add_argument("--min-box-px", type=float, default=16.0, help="minimum box width/height on train split")
    ap.add_argument("--extra-manifest", action="append", default=[], help="extra curated crop manifest CSV (repeatable)")
    args = ap.parse_args(argv)
    build(
        Path(args.out) if args.out else None,
        sources=tuple(s.strip() for s in args.sources.split(",") if s.strip()),
        workers=args.workers,
        water_teacher_path=Path(args.water_teacher) if args.water_teacher else None,
        device=args.device,
        min_box_px=args.min_box_px,
        extra_manifests=tuple(Path(p) for p in args.extra_manifest),
    )
    return 0
