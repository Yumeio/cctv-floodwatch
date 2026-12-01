"""Water segmentation dataset builder (UrbanFlood + AlleyFloodNet negatives, scene-aware split)."""

from __future__ import annotations

import argparse
import collections
import hashlib
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import IMAGE_EXTS, SEED, get_paths, relpath
from floodwatch.core.io import link_or_copy, write_csv, write_json
from floodwatch.core.time import now_iso
from floodwatch.data.manifests import load_duplicates, load_phash_groups
from floodwatch.data.masks import fraction_bin, water_fraction

SOURCES = {"deepflood": "Deepflood", "sazara": "Sazara", "webcoos": "WebCOOS"}


def urban_key(stem: str) -> str:
    s = stem.lower()
    for prefix in ("image_", "label_", "mask_"):
        if s.startswith(prefix):
            return s[len(prefix) :]
    return s


def _group_of(path: Path, groups: dict[str, int], root: Path) -> int:
    rp = relpath(path, root)
    g = groups.get(rp)
    if g is None or g < 0:
        return -int(hashlib.sha1(rp.encode("utf-8")).hexdigest()[:12], 16) - 1
    return g


def build(out_dir: Path | None = None) -> dict[str, Any]:
    paths = get_paths()
    paths.ensure_dirs()
    urban = DATASET_SPECS["urbanflood"].path
    alley = DATASET_SPECS["alleyfloodnet"].path
    out = Path(out_dir) if out_dir is not None else (paths.processed / "water_seg")
    if out.exists():
        shutil.rmtree(out)

    dups = load_duplicates()
    exclusions = dups.get("exclusions", {}).get("urbanflood", {})
    groups = load_phash_groups()
    excl_all = set(exclusions.get("deepflood", [])) | set(exclusions.get("sazara", [])) | set(exclusions.get("webcoos", []))

    pos: list[dict[str, Any]] = []
    for source, dirname in SOURCES.items():
        img_d, mask_d = urban / dirname / "image", urban / dirname / "mask"
        if not img_d.is_dir() or not mask_d.is_dir():
            continue
        imgs = {urban_key(p.stem): p for p in img_d.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        masks = {urban_key(p.stem): p for p in mask_d.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        for key in sorted(set(imgs) & set(masks)):
            if relpath(imgs[key], paths.root) in excl_all:
                continue
            frac, _ = water_fraction(masks[key])
            pos.append({"source": source, "image": imgs[key], "mask": masks[key], "key": key, "frac": frac, "bin": fraction_bin(frac)})

    deep = [r for r in pos if r["source"] == "deepflood"]
    test_pos = [r for r in pos if r["source"] in ("sazara", "webcoos")]

    rng = random.Random(SEED)
    by_g: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in deep:
        by_g[_group_of(r["image"], groups, paths.root)].append(r)
    train_pos: list[dict[str, Any]] = []
    val_pos: list[dict[str, Any]] = []
    g_list = list(by_g.values())
    rng.shuffle(g_list)
    target_val = int(round(0.2 * len(deep)))
    for grp in g_list:
        (val_pos if len(val_pos) < target_val else train_pos).extend(grp)

    neg_excl = dups.get("exclusions", {}).get("alleyfloodnet", {})
    neg: list[dict[str, Any]] = []
    for split in ("train", "test"):
        nd = alley / f"flood_{split}_" / "non_flooded"
        if not nd.is_dir():
            continue
        for p in sorted(nd.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS and relpath(p, paths.root) not in set(neg_excl.get(split, [])):
                neg.append({"source": "negative", "image": p, "mask": None, "key": p.stem, "source_split": split})

    neg_by_g: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in neg:
        neg_by_g[_group_of(r["image"], groups, paths.root)].append(r)
    neg_groups = list(neg_by_g.values())
    rng.shuffle(neg_groups)
    train_neg: list[dict[str, Any]] = []
    val_neg: list[dict[str, Any]] = []
    test_neg: list[dict[str, Any]] = []
    n_tr, n_va = int(round(0.70 * len(neg))), int(round(0.10 * len(neg)))
    for grp in neg_groups:
        if len(train_neg) < n_tr:
            train_neg.extend(grp)
        elif len(val_neg) < n_va:
            val_neg.extend(grp)
        else:
            test_neg.extend(grp)

    manifest_rows: list[dict[str, Any]] = []
    for split, pos_r, neg_r in (("train", train_pos, train_neg), ("val", val_pos, val_neg), ("test", test_pos, test_neg)):
        for r in sorted(pos_r + neg_r, key=lambda x: (x["source"], x["key"])):
            stem = f"{r['source']}_{r['key']}" if r["source"] != "negative" else f"neg_{r.get('source_split', 'x')}_{r['image'].stem}"
            dst_img = out / "images" / split / f"{stem}{r['image'].suffix.lower()}"
            dst_mask = out / "masks" / split / f"{stem}.png"
            dst_mask.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(r["image"], dst_img)
            with Image.open(r["image"]) as im:
                w, h = im.size
            if r["source"] == "negative":
                arr = np.zeros((h, w), dtype=np.uint8)
                frac = 0.0
            else:
                with Image.open(r["mask"]) as m_im:
                    m_res = m_im.convert("L")
                    if m_res.size != (w, h):
                        m_res = m_res.resize((w, h), Image.Resampling.NEAREST)
                    arr = (np.asarray(m_res) > 0).astype(np.uint8)
                frac = float(arr.mean())
            Image.fromarray(arr).save(dst_mask)
            manifest_rows.append(
                {
                    "split": split,
                    "image": relpath(dst_img, paths.root),
                    "mask": relpath(dst_mask, paths.root),
                    "source": r["source"],
                    "source_image": relpath(r["image"], paths.root),
                    "source_mask": relpath(r["mask"], paths.root) if r.get("mask") else "",
                    "water_fraction": round(frac, 6),
                    "water_bin": fraction_bin(frac),
                    "label": "water" if frac > 0.0 else "background",
                    "width": w,
                    "height": h,
                }
            )

    fields = ["split", "image", "mask", "source", "source_image", "source_mask", "water_fraction", "water_bin", "label", "width", "height"]
    write_csv(out / "manifest.csv", fields, manifest_rows)
    (out / "dataset.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nmasks_dir: masks\nnc: 2\nnames:\n  0: background\n  1: water\n",
        encoding="utf-8",
    )
    summary = {
        "generated_at": now_iso(),
        "total": len(manifest_rows),
        "splits": {s: len([r for r in manifest_rows if r["split"] == s]) for s in ("train", "val", "test")},
    }
    write_json(out / "stats.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build water_seg binary water segmentation dataset.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    build(Path(args.out) if args.out else None)
    return 0
