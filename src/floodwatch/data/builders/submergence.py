"""Submergence head crop manifest builder (FloodDET + STURM with f-interval labels and box geometry)."""

from __future__ import annotations

import argparse
import collections
import csv
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import get_paths, relpath
from floodwatch.core.io import write_csv, write_json
from floodwatch.core.time import now_iso
from floodwatch.data.coco import SPLITS, clip_bbox, load_coco, parse_category
from floodwatch.data.manifests import load_exclusions
from floodwatch.domain.tables import ObjectTables

CONTEXT = 0.35
CROP_SIZE = 256
COLUMNS = [
    "row_id",
    "source",
    "split",
    "crop_path",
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
    "note",
]
DEFAULT_WEIGHT = {"flooddet": 1.0, "sturm": 0.3}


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


def make_crop(src: Path, bbox: list[float], width: int, height: int, dst: Path, size: int = CROP_SIZE) -> dict[str, Any] | None:
    x, y, bw, bh = clip_bbox(bbox, width, height)
    if bw < 2.0 or bh < 2.0:
        return None
    side = max(max(bw, bh) * (1.0 + 2.0 * CONTEXT), 32.0)
    cx, cy = x + bw / 2.0, y + bh / 2.0
    x1 = max(0.0, min(cx - side / 2.0, width - side))
    y1 = max(0.0, min(cy - side / 2.0, height - side))
    x2, y2 = min(float(width), x1 + side), min(float(height), y1 + side)
    with Image.open(src) as image:
        crop = image.convert("RGB").crop((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
        crop = crop.resize((size, size), Image.Resampling.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dst, quality=92, optimize=True)
    return {"aspect_ratio": round(bw / bh, 4), "rel_height": round(bh / max(float(height), 1.0), 4)}


def build(
    out_dir: Path | None = None,
    *,
    sources: tuple[str, ...] = ("flooddet", "sturm"),
    workers: int = 8,
) -> dict[str, Any]:
    paths = get_paths()
    paths.ensure_dirs()
    tbl = ObjectTables.from_json(paths.configs / "object_tables.json")
    out = Path(out_dir) if out_dir is not None else (paths.processed / "submergence")
    out.mkdir(parents=True, exist_ok=True)
    crops_root = out / "crops"
    if crops_root.exists():
        shutil.rmtree(crops_root)

    rows: list[dict[str, Any]] = []
    if "flooddet" in sources:
        fd_root = DATASET_SPECS["flooddet"].path
        corrected, unsure = _audit(paths.configs)
        exclusions = load_exclusions("flooddet")
        tasks = []
        for split in SPLITS:
            coco = load_coco(split, root=fd_root)
            cats = {c["id"]: parse_category(c) for c in coco["categories"]}
            imgs = {im["id"]: im for im in coco["images"]}
            excl = set(exclusions.get(split, []))
            for ann in coco["annotations"]:
                info = cats[ann["category_id"]]
                if info["object_type"] == "flood":
                    continue
                im = imgs[ann["image_id"]]
                src = fd_root / split / im["file_name"]
                src_rel = relpath(src, paths.root)
                if src_rel in excl:
                    continue
                key = (src_rel, str(ann["id"]))
                if key in unsure:
                    continue
                level = corrected.get(key, info["level"])
                dst = crops_root / split / f"{level:02d}" / f"{_safe(info['object_type'])}_{_safe(Path(im['file_name']).stem)}_{ann['id']}.jpg"
                tasks.append((split, src_rel, src, dst, im["width"], im["height"], ann["bbox"], info["object_type"], level, ann["id"]))

        def _work(t):
            split, src_rel, src, dst, w, h, bbox, obj, lvl, ann_id = t
            try:
                geo = make_crop(src, bbox, w, h, dst)
            except Exception:
                return None
            if geo is None:
                return None
            grp = tbl.group_of(obj)
            lo, hi = tbl.level_interval("flooddet_fraction_hypothesis", lvl)
            return {
                "source": "flooddet",
                "split": split,
                "crop_path": relpath(dst, paths.root),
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
                "note": f"ann{ann_id}",
            }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(_work, tasks):
                if item is not None:
                    rows.append(item)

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
                rows.append(
                    {
                        "source": "sturm",
                        "split": split,
                        "crop_path": relpath(p, paths.root),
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
                        "note": "",
                    }
                )

    for i, r in enumerate(rows):
        r["row_id"] = i
    write_csv(out / "manifest.csv", COLUMNS, rows)
    summary = {
        "generated_at": now_iso(),
        "rows": len(rows),
        "by_source_split": {
            f"{k[0]}/{k[1]}": v
            for k, v in sorted(collections.Counter((r["source"], r["split"]) for r in rows).items())
        },
        "by_group": dict(collections.Counter(r["group"] for r in rows)),
    }
    write_json(out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build submergence crop manifest (FloodDET + STURM).")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sources", default="flooddet,sturm")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    build(Path(args.out) if args.out else None, sources=tuple(args.sources.split(",")), workers=args.workers)
    return 0
