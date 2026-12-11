"""Water segmentation + presence dataset builder (zero-leakage, multi-source v1).

Fixes and upgrades over v1:
- Strictly isolates ``AlleyFloodNet/flood_test_`` to ``test`` (never leaks into train/val).
- Fixes FloodDET hard-negative path (``Annotations/{split}.json`` instead of ``_annotations.coco.json``).
- Integrates ``V-FloodNet`` real pixel water masks with pHash clustering and ``has_presence`` control
  (``flooding_pixabay`` supervises both mask + presence; ``ADE20K_water`` & ``river_segs`` supervise
  pixel water segmentation only so normal rivers/lakes never pollute street-flood presence).
- Optionally ingests FloodDET flooded presence-only frames and external hard-negative / mask folders
  (e.g. BDD100K rainy/night wet roads, ACDC, FloodNet).
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import IMAGE_EXTS, SEED, get_paths, relpath
from floodwatch.core.io import link_or_copy, sha256_file, write_csv, write_json
from floodwatch.core.time import now_iso
from floodwatch.data.audit import cluster_phashes, compute_phash
from floodwatch.data.manifests import load_duplicates, load_exclusions, load_phash_groups
from floodwatch.data.masks import fraction_bin, water_fraction

SOURCES = {"deepflood": "Deepflood", "sazara": "Sazara", "webcoos": "WebCOOS"}
VFLOODNET_PRESENCE_SUBDIRS = {"flooding_pixabay"}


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


def _split_by_groups(
    items: list[dict[str, Any]],
    groups: dict[str, int],
    root: Path,
    rng: random.Random,
    ratios: tuple[float, float],
    *,
    compute_local_phash: bool = False,
    phash_threshold: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split items into ``(train, val, test)`` keeping near-duplicate pHash groups together."""
    if not items:
        return [], [], []
    local_groups = dict(groups)
    if compute_local_phash:
        missing = [r for r in items if relpath(r["image"], root) not in local_groups]
        if missing:
            try:
                hashes: list[int] = []
                valid_paths: list[str] = []
                for r in missing:
                    try:
                        with Image.open(r["image"]) as im:
                            h = compute_phash(im)
                        if h is not None:
                            hashes.append(h)
                            valid_paths.append(relpath(r["image"], root))
                    except Exception:
                        continue
                if hashes:
                    base_gid = max(local_groups.values(), default=0) + 1_000_000
                    for offset, cluster in enumerate(cluster_phashes(hashes, threshold=phash_threshold)):
                        for idx in cluster:
                            local_groups[valid_paths[idx]] = base_gid + offset
            except ImportError:
                pass

    by_g: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in items:
        by_g[_group_of(r["image"], local_groups, root)].append(r)
    g_list = list(by_g.values())
    rng.shuffle(g_list)
    tr: list[dict[str, Any]] = []
    va: list[dict[str, Any]] = []
    te: list[dict[str, Any]] = []
    n_tr = int(round(ratios[0] * len(items)))
    n_va = int(round(ratios[1] * len(items)))
    for grp in g_list:
        if len(tr) < n_tr:
            tr.extend(grp)
        elif len(va) < n_va:
            va.extend(grp)
        else:
            te.extend(grp)
    return tr, va, te


def _split_alley_zero_leakage(
    alley_dir: Path,
    cls_dir: str,
    source_name: str,
    dups_excl: dict[str, list[str]],
    groups: dict[str, int],
    root: Path,
    rng: random.Random,
    val_ratio: float = 0.20,
    *,
    has_presence: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split ``AlleyFloodNet`` strictly preserving official ``flood_test_`` as hold-out test."""

    def _collect(split: str) -> list[dict[str, Any]]:
        d = alley_dir / f"flood_{split}_" / cls_dir
        if not d.is_dir():
            return []
        excl_s = set(dups_excl.get(split, []))
        out: list[dict[str, Any]] = []
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS and relpath(p, root) not in excl_s:
                out.append(
                    {
                        "source": source_name,
                        "image": p,
                        "mask": None,
                        "key": p.stem,
                        "source_split": split,
                        "has_presence": has_presence,
                    }
                )
        return out

    train_pool = _collect("train")
    test_items = _collect("test")
    tr, va, extra_tr = _split_by_groups(train_pool, groups, root, rng, (1.0 - val_ratio, val_ratio))
    tr.extend(extra_tr)
    return tr, va, test_items


def _flooddet_ann_path(fd_root: Path, split: str) -> Path | None:
    cand_a = fd_root / "Annotations" / f"{split}.json"
    if cand_a.is_file():
        return cand_a
    cand_b = fd_root / split / "_annotations.coco.json"
    if cand_b.is_file():
        return cand_b
    return None


def _collect_flooddet_items(
    paths: Any,
    rng: random.Random,
    *,
    include_hard_negatives: bool = True,
    include_positives: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Collect FloodDET dry hard negatives (L00, no flood) and flooded presence-only positives (level>=2)."""
    hard_neg: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    pos_only: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    fd_spec = DATASET_SPECS.get("flooddet")
    if fd_spec is None or not fd_spec.path.is_dir():
        return hard_neg, pos_only

    from floodwatch.data.coco import SPLITS, load_coco, parse_category

    neg_caps = {"train": 400, "val": 80, "test": 80}
    pos_caps = {"train": 800, "val": 160, "test": 0}
    for sp in SPLITS:
        ann_file = _flooddet_ann_path(fd_spec.path, sp)
        if ann_file is None:
            continue
        coco = load_coco(sp, root=fd_spec.path) if ann_file.parent.name == "Annotations" else _load_json(ann_file)
        cats = {c["id"]: parse_category(c) for c in coco["categories"]}
        has_flood: set[int] = set()
        levels_by_img: dict[int, list[int]] = collections.defaultdict(list)
        for ann in coco["annotations"]:
            info = cats[ann["category_id"]]
            if info["object_type"] == "flood":
                has_flood.add(ann["image_id"])
            elif info["level"] is not None:
                levels_by_img[ann["image_id"]].append(int(info["level"]))

        neg_cands: list[dict[str, Any]] = []
        pos_cands: list[dict[str, Any]] = []
        for im in coco["images"]:
            iid = im["id"]
            lvs = levels_by_img.get(iid) or []
            img_p = fd_spec.path / sp / im["file_name"]
            if not img_p.is_file():
                continue
            if include_hard_negatives and iid not in has_flood and lvs and all(lv == 0 for lv in lvs):
                neg_cands.append(
                    {
                        "source": "hard_negative",
                        "image": img_p,
                        "mask": None,
                        "key": f"fdl0_{img_p.stem}",
                        "source_split": sp,
                        "has_presence": True,
                    }
                )
            elif include_positives and pos_caps[sp] > 0 and iid in has_flood and any(lv >= 2 for lv in lvs):
                pos_cands.append(
                    {
                        "source": "flooddet_flooded",
                        "image": img_p,
                        "mask": None,
                        "key": f"fdpos_{img_p.stem}",
                        "source_split": sp,
                        "has_presence": True,
                    }
                )
        rng.shuffle(neg_cands)
        rng.shuffle(pos_cands)
        hard_neg[sp].extend(neg_cands[: neg_caps[sp]])
        pos_only[sp].extend(pos_cands[: pos_caps[sp]])
    return hard_neg, pos_only


def _load_json(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def _collect_hard_negatives(paths: Any, rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    """Collect dry street/splash/night hard negatives (zero flood masks) from STURM Level0 and FloodX."""
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # 1. STURM Level0 dry/splash vehicle scenes.
    st_spec = DATASET_SPECS.get("sturm")
    if st_spec is not None and st_spec.path.is_dir():
        img_dir = st_spec.path / "flooded_cars" / "upscaled_images"
        st_excl = load_exclusions("sturm")
        caps = {"train": 150, "val": 35, "test": 35}
        for sp in ("train", "val", "test"):
            txt = st_spec.path / f"{sp}.txt"
            if not txt.is_file():
                continue
            excl = set(st_excl.get(sp, []))
            cands = []
            for line in txt.read_text(encoding="utf-8").splitlines():
                rel = line.strip().replace("\\", "/")
                if rel.startswith("Level0/"):
                    p = img_dir / rel
                    if p.is_file() and relpath(p, paths.root) not in excl:
                        cands.append(
                            {
                                "source": "hard_negative",
                                "image": p,
                                "mask": None,
                                "key": f"sturm0_{p.stem}",
                                "source_split": sp,
                                "has_presence": True,
                            }
                        )
            rng.shuffle(cands)
            by_split[sp].extend(cands[: caps[sp]])

    # 2. FloodX pre-onset dry CCTV night frames.
    neg_csv = paths.processed / "negative_frames" / "manifest.csv"
    if neg_csv.is_file():
        fx_cands: list[dict[str, Any]] = []
        with open(neg_csv, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("label") != "pre_onset":
                    continue
                img_p = paths.root / row["image"]
                if not img_p.is_file():
                    img_p = paths.data / str(row["image"]).removeprefix("data/")
                if img_p.is_file():
                    fx_cands.append(
                        {
                            "source": "hard_negative",
                            "image": img_p,
                            "mask": None,
                            "key": f"fx0_{img_p.stem}",
                            "source_split": "fx",
                            "has_presence": True,
                        }
                    )
        rng.shuffle(fx_cands)
        fx_cands = fx_cands[:120]
        n_tr = int(round(0.70 * len(fx_cands)))
        n_va = int(round(0.15 * len(fx_cands)))
        by_split["train"].extend(fx_cands[:n_tr])
        by_split["val"].extend(fx_cands[n_tr : n_tr + n_va])
        by_split["test"].extend(fx_cands[n_tr + n_va :])

    return by_split


def _collect_vfloodnet(
    groups: dict[str, int],
    root: Path,
    rng: random.Random,
) -> dict[str, list[dict[str, Any]]]:
    """Collect V-FloodNet real water masks grouped by subdir with pHash-aware split.

    ``flooding_pixabay`` supervises both mask + presence (and contributes to urban flood test).
    ``ADE20K_water`` and ``river_segs`` supervise pixel water segmentation only (``has_presence=False``)
    and stay in ``train``/``val`` so test IoU remains strictly urban flood imagery.
    """
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    vf_spec = DATASET_SPECS.get("vfloodnet")
    if vf_spec is None or not vf_spec.path.is_dir():
        return by_split

    img_root = vf_spec.path / "train_images" / "JPEGImages"
    mask_root = vf_spec.path / "train_images" / "Annotations"
    if not img_root.is_dir() or not mask_root.is_dir():
        return by_split

    def _index(base: Path) -> dict[str, Path]:
        return {
            p.relative_to(base).with_suffix("").as_posix(): p
            for p in sorted(base.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        }

    imgs = _index(img_root)
    masks = _index(mask_root)
    by_sub: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for stem in sorted(set(imgs) & set(masks)):
        sub = stem.split("/", 1)[0] if "/" in stem else "general"
        has_pres = sub in VFLOODNET_PRESENCE_SUBDIRS
        safe_key = stem.replace("/", "_")
        by_sub[sub].append(
            {
                "source": f"vfloodnet_{sub}",
                "image": imgs[stem],
                "mask": masks[stem],
                "key": safe_key,
                "source_split": sub,
                "has_presence": has_pres,
            }
        )

    for sub, items in sorted(by_sub.items()):
        if sub in VFLOODNET_PRESENCE_SUBDIRS:
            tr, va, te = _split_by_groups(items, groups, root, rng, (0.75, 0.12), compute_local_phash=True)
        else:
            tr, va, extra = _split_by_groups(items, groups, root, rng, (0.85, 0.15), compute_local_phash=True)
            tr.extend(extra)
            te = []
        by_split["train"].extend(tr)
        by_split["val"].extend(va)
        by_split["test"].extend(te)
    return by_split


def _collect_extra_hard_negatives(
    extra_dir: Path | None,
    groups: dict[str, int],
    root: Path,
    rng: random.Random,
) -> dict[str, list[dict[str, Any]]]:
    """Ingest optional external dry/rainy/night hard-negative folder (e.g. BDD100K/ACDC)."""
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    if extra_dir is None or not extra_dir.is_dir():
        return by_split
    items = [
        {
            "source": "hard_negative",
            "image": p,
            "mask": None,
            "key": f"extneg_{p.parent.name}_{p.stem}",
            "source_split": "ext",
            "has_presence": True,
        }
        for p in sorted(extra_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    tr, va, te = _split_by_groups(items, groups, root, rng, (0.75, 0.12), compute_local_phash=True)
    by_split["train"].extend(tr)
    by_split["val"].extend(va)
    by_split["test"].extend(te)
    return by_split


def _collect_extra_positives(
    extra_dir: Path | None,
    groups: dict[str, int],
    root: Path,
    rng: random.Random,
) -> dict[str, list[dict[str, Any]]]:
    """Ingest optional external positive folder containing ``images/`` and ``masks/``."""
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    if extra_dir is None or not extra_dir.is_dir():
        return by_split
    img_d = extra_dir / "images"
    mask_d = extra_dir / "masks"
    if not img_d.is_dir() or not mask_d.is_dir():
        return by_split
    imgs = {urban_key(p.stem): p for p in sorted(img_d.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    masks = {urban_key(p.stem): p for p in sorted(mask_d.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    items = [
        {
            "source": "extra_water",
            "image": imgs[k],
            "mask": masks[k],
            "key": k,
            "source_split": "ext",
            "has_presence": True,
        }
        for k in sorted(set(imgs) & set(masks))
    ]
    tr, va, te = _split_by_groups(items, groups, root, rng, (0.75, 0.12), compute_local_phash=True)
    by_split["train"].extend(tr)
    by_split["val"].extend(va)
    by_split["test"].extend(te)
    return by_split


def _collect_synth_items(paths: Any, synth_dir: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Collect ``synth/v1`` water segmentation + wet-road hard-negative samples."""
    import json

    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    s_root = Path(synth_dir) if synth_dir is not None else (paths.data / "synth" / "v1")
    lbl_dir = s_root / "labels"
    if not lbl_dir.is_dir():
        return by_split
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
        src_img = s_root / str(img_rel)
        if not src_img.is_file():
            continue
        water_info = rec.get("water") or {}
        is_present = bool(water_info.get("present", True))
        mask_rel = rec.get("mask")
        mask_p = (s_root / str(mask_rel)) if (mask_rel and (s_root / str(mask_rel)).is_file()) else None
        scene_id = str(rec.get("id") or jp.stem)
        if not is_present:
            by_split[split].append(
                {
                    "source": "hard_negative",
                    "image": src_img,
                    "mask": None,
                    "key": f"synthneg_{scene_id}",
                    "source_split": split,
                    "has_presence": True,
                }
            )
        elif mask_p is not None:
            by_split[split].append(
                {
                    "source": "synth_water",
                    "image": src_img,
                    "mask": mask_p,
                    "mask_mode": "synth_id1",
                    "key": scene_id,
                    "source_split": split,
                    "has_presence": True,
                }
            )
    return by_split


def _build_cross_source_phash_map(
    splits_map: dict[str, list[dict[str, Any]]],
    root: Path,
    *,
    threshold: int = 6,
) -> dict[str, int]:
    """Compute live pHash cluster IDs across all images in ``splits_map``."""
    unique_paths: dict[str, Path] = {}
    for sp in ("test", "val", "train"):
        for r in splits_map[sp]:
            rp = relpath(r["image"], root)
            unique_paths.setdefault(rp, r["image"])

    try:
        import imagehash  # noqa: F401
    except ImportError:
        return {}

    def _hash_one(item: tuple[str, Path]) -> tuple[str, int | None]:
        rp, p = item
        try:
            with Image.open(p) as im:
                return rp, compute_phash(im)
        except Exception:
            return rp, None

    rps: list[str] = []
    hashes: list[int] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for rp, h in pool.map(_hash_one, sorted(unique_paths.items())):
            if h is not None:
                rps.append(rp)
                hashes.append(h)

    live: dict[str, int] = {}
    for gid, cluster in enumerate(cluster_phashes(hashes, threshold=threshold)):
        for idx in cluster:
            live[rps[idx]] = gid
    return live


def build(
    out_dir: Path | None = None,
    *,
    include_alley_flooded: bool = True,
    include_hard_negatives: bool = True,
    include_vfloodnet: bool = True,
    include_flooddet_positives: bool = True,
    include_synth: bool = False,
    synth_dir: Path | None = None,
    extra_hard_neg_dir: Path | None = None,
    extra_pos_dir: Path | None = None,
) -> dict[str, Any]:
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
            pos.append(
                {
                    "source": source,
                    "image": imgs[key],
                    "mask": masks[key],
                    "key": key,
                    "frac": frac,
                    "bin": fraction_bin(frac),
                    "has_presence": True,
                }
            )

    deep = [r for r in pos if r["source"] == "deepflood"]
    test_pos = [r for r in pos if r["source"] in ("sazara", "webcoos")]

    rng = random.Random(SEED)
    train_pos, val_pos, extra_deep = _split_by_groups(deep, groups, paths.root, rng, (0.80, 0.20))
    train_pos.extend(extra_deep)

    alley_excl = dups.get("exclusions", {}).get("alleyfloodnet", {})
    train_neg, val_neg, test_neg = _split_alley_zero_leakage(
        alley, "non_flooded", "negative", alley_excl, groups, paths.root, rng, val_ratio=0.15
    )
    train_af: list[dict[str, Any]] = []
    val_af: list[dict[str, Any]] = []
    test_af: list[dict[str, Any]] = []
    if include_alley_flooded:
        train_af, val_af, test_af = _split_alley_zero_leakage(
            alley, "flooded", "alley_flooded", alley_excl, groups, paths.root, rng, val_ratio=0.20
        )

    fd_neg, fd_pos = _collect_flooddet_items(
        paths,
        rng,
        include_hard_negatives=include_hard_negatives,
        include_positives=include_flooddet_positives,
    )
    other_neg = _collect_hard_negatives(paths, rng) if include_hard_negatives else {"train": [], "val": [], "test": []}
    vf = _collect_vfloodnet(groups, paths.root, rng) if include_vfloodnet else {"train": [], "val": [], "test": []}
    sy = _collect_synth_items(paths, synth_dir) if include_synth else {"train": [], "val": [], "test": []}
    ext_neg = _collect_extra_hard_negatives(extra_hard_neg_dir, groups, paths.root, rng)
    ext_pos = _collect_extra_positives(extra_pos_dir, groups, paths.root, rng)

    splits_map: dict[str, list[dict[str, Any]]] = {
        "train": train_pos + vf["train"] + sy["train"] + ext_pos["train"] + train_af + fd_pos["train"] + train_neg + fd_neg["train"] + other_neg["train"] + ext_neg["train"],
        "val": val_pos + vf["val"] + sy["val"] + ext_pos["val"] + val_af + fd_pos["val"] + val_neg + fd_neg["val"] + other_neg["val"] + ext_neg["val"],
        "test": test_pos + vf["test"] + sy["test"] + ext_pos["test"] + test_af + test_neg + fd_neg["test"] + other_neg["test"] + ext_neg["test"],
    }

    # Gate D1 guard: enforce strict zero SHA-256 & cross-source pHash overlap (test > val > train priority).
    pre_groups = {str(k).replace("\\", "/"): int(v) for k, v in groups.items() if int(v) >= 0}
    live_groups = _build_cross_source_phash_map(splits_map, paths.root)
    seen_sha: set[str] = set()
    blocked_pre_gids: set[int] = set()
    blocked_live_gids: set[int] = set()
    for sp in ("test", "val", "train"):
        deduped: list[dict[str, Any]] = []
        sp_pre: set[int] = set()
        sp_live: set[int] = set()
        for r in splits_map[sp]:
            digest = sha256_file(r["image"])
            if digest in seen_sha:
                continue
            rp = relpath(r["image"], paths.root)
            pgid = pre_groups.get(rp, -1)
            lgid = live_groups.get(rp, -1)
            if (pgid >= 0 and pgid in blocked_pre_gids) or (lgid >= 0 and lgid in blocked_live_gids):
                continue
            seen_sha.add(digest)
            if pgid >= 0:
                sp_pre.add(pgid)
            if lgid >= 0:
                sp_live.add(lgid)
            deduped.append(r)
        blocked_pre_gids.update(sp_pre)
        blocked_live_gids.update(sp_live)
        splits_map[sp] = deduped

    manifest_rows: list[dict[str, Any]] = []
    seen_stems: dict[str, set[str]] = collections.defaultdict(set)
    for split in ("train", "val", "test"):
        for r in sorted(splits_map[split], key=lambda x: (x["source"], x["key"])):
            src = r["source"]
            if src in ("negative", "hard_negative"):
                stem = f"{src}_{r.get('source_split', 'x')}_{r['key']}"
            elif src in ("alley_flooded", "flooddet_flooded"):
                stem = f"{src}_{r.get('source_split', 'x')}_{r['key']}"
            else:
                stem = f"{src}_{r['key']}"
            if stem in seen_stems[split]:
                stem = f"{stem}_{hashlib.sha1(str(r['image']).encode('utf-8')).hexdigest()[:6]}"
            seen_stems[split].add(stem)

            dst_img = out / "images" / split / f"{stem}{r['image'].suffix.lower()}"
            link_or_copy(r["image"], dst_img)
            with Image.open(r["image"]) as im:
                w, h = im.size

            has_pres = 1 if r.get("has_presence", True) else 0
            if src in ("alley_flooded", "flooddet_flooded"):
                mask_rel = ""
                frac_val: float | str = ""
                w_bin = ""
                label = "flooded"
            else:
                dst_mask = out / "masks" / split / f"{stem}.png"
                dst_mask.parent.mkdir(parents=True, exist_ok=True)
                if src in ("negative", "hard_negative"):
                    arr = np.zeros((h, w), dtype=np.uint8)
                    frac = 0.0
                elif r.get("mask_mode") == "synth_id1":
                    with Image.open(r["mask"]) as m_im:
                        if m_im.size != (w, h):
                            m_im = m_im.resize((w, h), Image.Resampling.NEAREST)
                        raw_m = np.asarray(m_im)
                        plane = raw_m[:, :, 0] if raw_m.ndim == 3 else raw_m
                        arr = (plane == 1).astype(np.uint8)
                    frac = float(arr.mean())
                else:
                    with Image.open(r["mask"]) as m_im:
                        m_res = m_im.convert("L")
                        if m_res.size != (w, h):
                            m_res = m_res.resize((w, h), Image.Resampling.NEAREST)
                        arr = (np.asarray(m_res) > 0).astype(np.uint8)
                    frac = float(arr.mean())
                Image.fromarray(arr).save(dst_mask)
                mask_rel = relpath(dst_mask, paths.root)
                frac_val = round(frac, 6)
                w_bin = fraction_bin(frac)
                label = "water" if frac > 0.0 else "background"

            manifest_rows.append(
                {
                    "split": split,
                    "image": relpath(dst_img, paths.root),
                    "mask": mask_rel,
                    "source": src,
                    "source_image": relpath(r["image"], paths.root),
                    "source_mask": relpath(r["mask"], paths.root) if r.get("mask") else "",
                    "water_fraction": frac_val,
                    "water_bin": w_bin,
                    "label": label,
                    "has_presence": has_pres,
                    "width": w,
                    "height": h,
                }
            )

    fields = [
        "split",
        "image",
        "mask",
        "source",
        "source_image",
        "source_mask",
        "water_fraction",
        "water_bin",
        "label",
        "has_presence",
        "width",
        "height",
    ]
    write_csv(out / "manifest.csv", fields, manifest_rows)
    (out / "dataset.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nmasks_dir: masks\nnc: 2\nnames:\n  0: background\n  1: water\n",
        encoding="utf-8",
    )

    split_stats: dict[str, Any] = {}
    for s in ("train", "val", "test"):
        s_rows = [r for r in manifest_rows if r["split"] == s]
        pos_n = sum(1 for r in s_rows if r["label"] in ("water", "flooded"))
        neg_n = sum(1 for r in s_rows if r["label"] == "background")
        split_stats[s] = {
            "total": len(s_rows),
            "positive": pos_n,
            "negative": neg_n,
            "with_mask": sum(1 for r in s_rows if r["mask"]),
            "with_presence": sum(1 for r in s_rows if int(r["has_presence"]) == 1),
            "by_source": dict(collections.Counter(r["source"] for r in s_rows)),
        }
    summary = {
        "generated_at": now_iso(),
        "total": len(manifest_rows),
        "splits": split_stats,
    }
    write_json(out / "stats.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build water_seg v1 multi-task dataset (zero-leakage).")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-hard-negatives", dest="hard_neg", action="store_false", default=True)
    ap.add_argument("--no-vfloodnet", dest="vfloodnet", action="store_false", default=True)
    ap.add_argument("--no-flooddet-positives", dest="fd_pos", action="store_false", default=True)
    ap.add_argument("--include-synth", action="store_true", help="include synth/v1 water masks & wet-road hard negatives")
    ap.add_argument("--synth-dir", default=None, help="override synth/v1 directory")
    ap.add_argument("--extra-hard-neg-dir", default=None, help="optional folder of dry rainy/night road images (e.g. BDD100K/ACDC)")
    ap.add_argument("--extra-pos-dir", default=None, help="optional folder with images/ & masks/ pairs")
    args = ap.parse_args(argv)
    build(
        Path(args.out) if args.out else None,
        include_hard_negatives=args.hard_neg,
        include_vfloodnet=args.vfloodnet,
        include_flooddet_positives=args.fd_pos,
        include_synth=args.include_synth,
        synth_dir=Path(args.synth_dir) if args.synth_dir else None,
        extra_hard_neg_dir=Path(args.extra_hard_neg_dir) if args.extra_hard_neg_dir else None,
        extra_pos_dir=Path(args.extra_pos_dir) if args.extra_pos_dir else None,
    )
    return 0
