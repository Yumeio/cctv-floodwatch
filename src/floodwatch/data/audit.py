"""Unified dataset audit: registry inventory, PIL/OpenCV decode check, pHash DSU dedupe, and verify."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import IMAGE_EXTS, get_paths, relpath, resolve_asset
from floodwatch.core.io import read_jsonl, sha256_file, walk_files, write_json
from floodwatch.core.time import now_iso


class DSU:
    """Disjoint-set union for pHash duplicate clustering."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def compute_phash(image: Image.Image, *, min_std: float = 1.0) -> int | None:
    """Compute 64-bit perceptual hash, returning ``None`` for flat/degenerate images."""
    import imagehash

    rgb = image.convert("RGB")
    if float(np.asarray(rgb.convert("L"), dtype=np.float32).std()) < min_std:
        return None
    return int(str(imagehash.phash(rgb)), 16)


def cluster_phashes(hashes: list[int], threshold: int = 6) -> list[list[int]]:
    """Cluster 64-bit integer perceptual hashes within Hamming distance <= ``threshold``."""
    n = len(hashes)
    if n <= 1 or threshold < 0:
        return []
    dsu = DSU(n)
    if threshold <= 7:
        # Pigeonhole principle over 8 byte bands: Hamming <= 7 implies >= 1 identical 8-bit band.
        buckets: list[dict[int, list[int]]] = [collections.defaultdict(list) for _ in range(8)]
        for idx, h in enumerate(hashes):
            for b in range(8):
                buckets[b][(h >> (8 * b)) & 0xFF].append(idx)
        for i, hi in enumerate(hashes):
            cands: set[int] = set()
            for b in range(8):
                for j in buckets[b][(hi >> (8 * b)) & 0xFF]:
                    if j > i:
                        cands.add(j)
            ri = dsu.find(i)
            for j in cands:
                if dsu.find(j) != ri and (hi ^ hashes[j]).bit_count() <= threshold:
                    dsu.union(ri, j)
                    ri = dsu.find(i)
    else:
        for i in range(n):
            hi = hashes[i]
            for j in range(i + 1, n):
                if (hi ^ hashes[j]).bit_count() <= threshold:
                    dsu.union(i, j)
    groups: dict[int, list[int]] = collections.defaultdict(list)
    for idx in range(n):
        groups[dsu.find(idx)].append(idx)
    return [g for g in groups.values() if len(g) > 1]


def _sturm_split_lookup(paths: Any) -> dict[str, str]:
    st_spec = DATASET_SPECS.get("sturm")
    if st_spec is None or not st_spec.path.is_dir():
        return {}
    img_dir = st_spec.path / "flooded_cars" / "upscaled_images"
    lookup: dict[str, str] = {}
    for sp in ("test", "val", "train"):
        txt = st_spec.path / f"{sp}.txt"
        if not txt.is_file():
            continue
        for line in txt.read_text(encoding="utf-8").splitlines():
            rel = line.strip().replace("\\", "/")
            if rel:
                p = img_dir / rel
                lookup[relpath(p, paths.root)] = sp
    return lookup


def _infer_split(ds_id: str, rel_p: str, sturm_splits: dict[str, str]) -> str:
    norm = rel_p.replace("\\", "/")
    low = norm.lower()
    if ds_id == "alleyfloodnet":
        if "flood_test_" in low:
            return "test"
        if "flood_train_" in low:
            return "train"
    elif ds_id == "urbanflood":
        if "/sazara/" in low:
            return "sazara"
        if "/webcoos/" in low:
            return "webcoos"
        if "/deepflood/" in low:
            return "deepflood"
    elif ds_id == "sturm":
        return sturm_splits.get(norm, "unlisted")
    elif ds_id == "vfloodnet":
        if "/test_videos/" in low:
            return "test"
        if "/train_images/" in low:
            return "train"
    for sp in ("test", "val", "train"):
        if f"/{sp}/" in low:
            return sp
    return "train"


def _split_priority(ds_id: str, split: str) -> int:
    if ds_id == "urbanflood":
        return {"sazara": 0, "webcoos": 0, "deepflood": 2}.get(split, 3)
    return {"test": 0, "val": 1, "train": 3, "unlisted": 4}.get(split, 3)


def build_registry(*, do_hash: bool = False) -> dict[str, Any]:
    """Scan raw datasets under ``FLOODWATCH_DATA/raw`` and emit ``data/registry.json`` + manifests."""
    paths = get_paths()
    paths.ensure_dirs()
    datasets_out: dict[str, Any] = {}
    for ds_id, spec in DATASET_SPECS.items():
        root = spec.path
        exists = root.is_dir()
        files = sorted(walk_files(root, IMAGE_EXTS)) if exists else []
        recs = [
            {
                "path": relpath(p, paths.root),
                "size": p.stat().st_size,
                "mtime": int(p.stat().st_mtime),
                **({"sha256": sha256_file(p)} if do_hash else {}),
            }
            for p in files
        ]
        mpath = paths.manifests / f"{ds_id}.jsonl"
        with open(mpath, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        datasets_out[ds_id] = {
            "name": spec.name,
            "exists": exists,
            "path": str(root),
            "files": len(recs),
            "bytes": sum(r["size"] for r in recs),
            "expected": dict(spec.expected),
            "manifest": relpath(mpath, paths.root),
        }
    reg = {"generated_at": now_iso(), "datasets": datasets_out}
    write_json(paths.data / "registry.json", reg)
    return reg


def check_decode(dataset_id: str, workers: int = 8) -> dict[str, Any]:
    """Decode every image in a dataset manifest with Pillow to catch corrupt files."""
    paths = get_paths()
    rows = read_jsonl(paths.manifests / f"{dataset_id}.jsonl")

    def _probe(rec: dict[str, Any]) -> dict[str, Any] | None:
        p = resolve_asset(rec["path"], paths)
        try:
            with Image.open(p) as im:
                im.verify()
            return None
        except Exception as exc:
            return {"path": rec["path"], "error": repr(exc)[:200]}

    errors: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for err in pool.map(_probe, rows):
            if err is not None:
                errors.append(err)
    return {"dataset": dataset_id, "checked": len(rows), "errors": errors}


def run_dedupe(
    dataset_ids: tuple[str, ...] = ("alleyfloodnet", "urbanflood", "flooddet", "sturm"),
    threshold: int = 6,
) -> dict[str, Any]:
    """Compute pHash clusters across datasets and emit split-aware ``phash_groups.json`` + ``duplicates.json``."""
    paths = get_paths()
    sturm_splits = _sturm_split_lookup(paths)
    recs: list[dict[str, Any]] = []
    for ds_id in dataset_ids:
        mpath = paths.manifests / f"{ds_id}.jsonl"
        if mpath.is_file():
            for r in read_jsonl(mpath):
                norm_p = str(r["path"]).replace("\\", "/")
                if ds_id == "urbanflood" and "/mask/" in norm_p.lower():
                    continue
                recs.append({"dataset": ds_id, "split": _infer_split(ds_id, norm_p, sturm_splits), **r, "path": norm_p})

    hashes: list[int] = []
    valid_recs: list[dict[str, Any]] = []
    degenerate = 0
    for r in recs:
        p = resolve_asset(r["path"], paths)
        try:
            with Image.open(p) as im:
                h = compute_phash(im)
            if h is None:
                degenerate += 1
                continue
            hashes.append(h)
            valid_recs.append(r)
        except Exception:
            continue

    clusters = cluster_phashes(hashes, threshold=threshold)
    group_map: dict[str, int] = {}
    exclusions: dict[str, dict[str, list[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    cross_clusters = 0

    for gid, members in enumerate(clusters):
        if len({valid_recs[idx]["dataset"] for idx in members}) > 1:
            cross_clusters += 1
        ordered = sorted(
            members,
            key=lambda idx: (_split_priority(valid_recs[idx]["dataset"], valid_recs[idx]["split"]), valid_recs[idx]["path"]),
        )
        keeper_idx = ordered[0]
        keeper = valid_recs[keeper_idx]
        keeper_prio = _split_priority(keeper["dataset"], keeper["split"])
        for idx in members:
            rec = valid_recs[idx]
            group_map[rec["path"]] = gid
            if idx == keeper_idx:
                continue
            prio = _split_priority(rec["dataset"], rec["split"])
            # Exclude lower-priority splits (test > val > train > unlisted), and dedupe eval duplicates.
            if prio > keeper_prio or prio <= 1 or rec["dataset"] == "sturm":
                exclusions[rec["dataset"]][rec["split"]].append(rec["path"])

    excl_clean = {
        ds: {sp: sorted(set(ps)) for sp, ps in sorted(sp_map.items())}
        for ds, sp_map in sorted(exclusions.items())
    }
    excl_counts = {
        ds: {sp: len(ps) for sp, ps in sp_map.items()}
        for ds, sp_map in excl_clean.items()
    }
    write_json(paths.data / "phash_groups.json", group_map)
    dup_out = {
        "schema_version": "1.1",
        "generated_at": now_iso(),
        "algorithm": f"imagehash.phash 64-bit, hash_size=8, Hamming <= {threshold}",
        "threshold": threshold,
        "images_hashed": len(valid_recs),
        "degenerate_images": degenerate,
        "clusters": len(clusters),
        "cross_dataset_clusters": cross_clusters,
        "exclusion_counts": excl_counts,
        "exclusions": excl_clean,
    }
    write_json(paths.data / "duplicates.json", dup_out)
    return dup_out


def verify_processed() -> dict[str, Any]:
    """Verify processed dataset manifests and YOLO directories exist and are non-empty."""
    paths = get_paths()
    checks: dict[str, Any] = {}
    for name in (
        "presence",
        "water_seg",
        "submergence",
        "severity_cm",
        "detector",
        "detector_v21",
        "det_a",
        "odu_cctv",
        "floodx",
        "vfloodnet",
    ):
        d = paths.processed / name
        if not d.is_dir():
            continue
        m = d / "manifest.csv"
        yaml_f = d / "dataset.yaml"
        if m.is_file():
            with open(m, encoding="utf-8", newline="") as fh:
                n = sum(1 for _ in csv.DictReader(fh))
            checks[name] = {"ok": n > 0, "rows": n}
        elif yaml_f.is_file():
            img_counts = {
                sp: len([p for p in (d / "images" / sp).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
                if (d / "images" / sp).is_dir()
                else 0
                for sp in ("train", "val", "test")
            }
            checks[name] = {"ok": sum(img_counts.values()) > 0, "yaml": str(yaml_f), "images": img_counts}
    return {"generated_at": now_iso(), "processed": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FloodWatch dataset audit (registry / decode / dedupe / verify)")
    ap.add_argument("action", nargs="?", default="all", choices=["all", "registry", "decode", "dedupe", "verify"])
    ap.add_argument("--hash", action="store_true")
    ap.add_argument("--dataset", default="alleyfloodnet")
    ap.add_argument("--threshold", type=int, default=6)
    args = ap.parse_args(argv)

    out: dict[str, Any] = {}
    if args.action in ("all", "registry"):
        out["registry"] = build_registry(do_hash=args.hash)
    if args.action == "decode":
        out["decode"] = check_decode(args.dataset)
    if args.action == "dedupe":
        out["dedupe"] = run_dedupe(threshold=args.threshold)
    if args.action in ("all", "verify"):
        out["verify"] = verify_processed()
    print(json.dumps(out, indent=2))
    return 0
