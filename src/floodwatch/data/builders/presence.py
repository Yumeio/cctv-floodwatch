"""AlleyFloodNet presence classification dataset builder."""

from __future__ import annotations

import argparse
import collections
import hashlib
import random
import shutil
from pathlib import Path
from typing import Any

from floodwatch.config.datasets import DATASET_SPECS
from floodwatch.config.paths import IMAGE_EXTS, SEED, get_paths, relpath
from floodwatch.core.io import link_or_copy, write_csv, write_json
from floodwatch.core.time import now_iso
from floodwatch.data.manifests import load_exclusions, load_phash_groups

LABELS = ("flooded", "non_flooded")


def _group_id(rel: str, groups: dict[str, int]) -> int:
    gid = groups.get(rel)
    if gid is None or gid < 0:
        return -int(hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12], 16) - 1
    return gid


def build(out_dir: Path | None = None, val_frac: float = 0.2) -> dict[str, Any]:
    paths = get_paths()
    paths.ensure_dirs()
    src = DATASET_SPECS["alleyfloodnet"].path
    out = Path(out_dir) if out_dir is not None else (paths.processed / "presence")
    if out.exists():
        shutil.rmtree(out)

    exclusions = load_exclusions("alleyfloodnet")
    groups = load_phash_groups()

    def _collect(split: str) -> list[dict[str, Any]]:
        excl = set(exclusions.get(split, []))
        rows: list[dict[str, Any]] = []
        for label in LABELS:
            folder = src / f"flood_{split}_" / label
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() not in IMAGE_EXTS:
                    continue
                rp = relpath(p, paths.root)
                if rp in excl:
                    continue
                rows.append({"path": p, "label": label, "source_split": split, "rel": rp, "group": _group_id(rp, groups)})
        return rows

    train_pool = _collect("train")
    test_rows = _collect("test")

    by_group: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in train_pool:
        by_group[r["group"]].append(r)
    group_items = [
        {"gid": gid, "members": m, "n": len(m), "label": collections.Counter(x["label"] for x in m).most_common(1)[0][0]}
        for gid, m in by_group.items()
    ]
    rng = random.Random(SEED)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for label in LABELS:
        gl = [g for g in group_items if g["label"] == label]
        rng.shuffle(gl)
        target = int(round(val_frac * sum(g["n"] for g in gl)))
        vcount = 0
        for g in gl:
            if vcount < target or not any(x["label"] == label for x in val_rows):
                val_rows.extend(g["members"])
                vcount += g["n"]
            else:
                train_rows.extend(g["members"])

    manifest: list[dict[str, Any]] = []
    for split, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        for label in LABELS:
            (out / split / label).mkdir(parents=True, exist_ok=True)
        for r in rows:
            dst = out / split / r["label"] / r["path"].name
            link_or_copy(r["path"], dst)
            manifest.append({"split": split, "label": r["label"], "path": relpath(dst, paths.root), "source": r["rel"]})

    write_csv(out / "manifest.csv", ["split", "label", "path", "source"], manifest)
    summary = {
        "generated_at": now_iso(),
        "splits": {s: len([r for r in manifest if r["split"] == s]) for s in ("train", "val", "test")},
    }
    write_json(out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build AlleyFloodNet presence classification dataset.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args(argv)
    build(Path(args.out) if args.out else None, val_frac=args.val_frac)
    return 0
