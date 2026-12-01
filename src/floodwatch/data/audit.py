"""Unified dataset audit: registry inventory, PIL/OpenCV decode check, pHash DSU dedupe, and verify."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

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


def cluster_phashes(hashes: list[int], threshold: int = 6) -> list[list[int]]:
    """Cluster 64-bit integer perceptual hashes within Hamming distance <= ``threshold``."""
    n = len(hashes)
    dsu = DSU(n)
    for i in range(n):
        hi = hashes[i]
        for j in range(i + 1, n):
            if (hi ^ hashes[j]).bit_count() <= threshold:
                dsu.union(i, j)
    groups: dict[int, list[int]] = collections.defaultdict(list)
    for idx in range(n):
        groups[dsu.find(idx)].append(idx)
    return [g for g in groups.values() if len(g) > 1]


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


def run_dedupe(dataset_ids: tuple[str, ...] = ("alleyfloodnet", "urbanflood", "flooddet"), threshold: int = 6) -> dict[str, Any]:
    """Compute pHash clusters across image datasets and save ``phash_groups.json`` + ``duplicates.json``."""
    import imagehash

    paths = get_paths()
    recs: list[dict[str, Any]] = []
    for ds_id in dataset_ids:
        mpath = paths.manifests / f"{ds_id}.jsonl"
        if mpath.is_file():
            for r in read_jsonl(mpath):
                recs.append({"dataset": ds_id, **r})

    hashes: list[int] = []
    valid_recs: list[dict[str, Any]] = []
    for r in recs:
        p = resolve_asset(r["path"], paths)
        try:
            with Image.open(p) as im:
                h = int(str(imagehash.phash(im.convert("RGB"))), 16)
            hashes.append(h)
            valid_recs.append(r)
        except Exception:
            continue

    clusters = cluster_phashes(hashes, threshold=threshold)
    group_map: dict[str, int] = {}
    for gid, members in enumerate(clusters):
        for idx in members:
            group_map[valid_recs[idx]["path"]] = gid
    write_json(paths.data / "phash_groups.json", group_map)
    dup_out = {"generated_at": now_iso(), "threshold": threshold, "clusters": len(clusters), "exclusions": {}}
    write_json(paths.data / "duplicates.json", dup_out)
    return dup_out


def verify_processed() -> dict[str, Any]:
    """Verify processed dataset manifests exist and have non-empty rows."""
    paths = get_paths()
    checks: dict[str, Any] = {}
    for name in ("presence", "water_seg", "submergence", "severity_cm", "detector", "det_a"):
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
            checks[name] = {"ok": True, "yaml": str(yaml_f)}
    return {"generated_at": now_iso(), "processed": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FloodWatch dataset audit (registry / decode / dedupe / verify)")
    ap.add_argument("action", nargs="?", default="all", choices=["all", "registry", "decode", "dedupe", "verify"])
    ap.add_argument("--hash", action="store_true")
    ap.add_argument("--dataset", default="alleyfloodnet")
    args = ap.parse_args(argv)

    out: dict[str, Any] = {}
    if args.action in ("all", "registry"):
        out["registry"] = build_registry(do_hash=args.hash)
    if args.action == "decode":
        out["decode"] = check_decode(args.dataset)
    if args.action == "dedupe":
        out["dedupe"] = run_dedupe()
    if args.action in ("all", "verify"):
        out["verify"] = verify_processed()
    print(json.dumps(out, indent=2))
    return 0
