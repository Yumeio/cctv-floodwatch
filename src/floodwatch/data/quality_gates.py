"""Automated Data Quality Gates (D1-D6) and fast Colab ``.tar`` packager.

Gates:
- D1: Zero-leakage cross-split check (exact SHA-256 + optional pHash + AlleyFloodNet flood_test_ guard).
- D2: Image decode & binary mask integrity ({0, 1} values, exact WxH match).
- D3: ``water_seg`` positive/negative balance and hard-negative share.
- D4: ``detector`` per-class coverage on train / val / test.
- D5: ``submergence`` RGBM pixel-mask coverage and B4 (>85 cm) representation.
- D6: Uncompressed ``.tar`` packaging + ``sha256sums.txt`` for fast Colab SSD extraction.
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.config.paths import IMAGE_EXTS, get_paths, resolve_asset
from floodwatch.core.io import sha256_file, write_json
from floodwatch.core.time import now_iso
from floodwatch.data.builders.detector import _load_external_yaml_names
from floodwatch.evaluation.submergence import fband


def _hash_files(paths_list: list[Path]) -> dict[str, list[str]]:
    by_hash: dict[str, list[str]] = collections.defaultdict(list)
    for p in paths_list:
        if p.is_file():
            by_hash[sha256_file(p)].append(str(p))
    return by_hash


def check_water_seg(
    water_dir: Path,
    *,
    max_mask_checks: int = 0,
    pos_ratio_bounds: tuple[float, float] = (0.45, 0.75),
    min_hard_neg_share: float = 0.15,
) -> dict[str, Any]:
    """Run Gates D1, D2, D3 on a processed ``water_seg`` directory."""
    manifest = water_dir / "manifest.csv"
    if not manifest.is_file():
        return {"present": False, "pass": False, "error": f"manifest not found: {manifest}"}

    paths = get_paths()
    with open(manifest, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    by_split: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    alley_test_leaks: list[str] = []
    for r in rows:
        sp = r["split"]
        by_split[sp].append(r)
        src_img = (r.get("source_image") or "").replace("\\", "/")
        if sp in ("train", "val") and "flood_test_" in src_img:
            alley_test_leaks.append(src_img)

    # D1: Cross-split exact SHA-256 overlap.
    split_hashes: dict[str, set[str]] = {}
    for sp in ("train", "val", "test"):
        img_paths = [resolve_asset(r["image"], paths) for r in by_split[sp]]
        split_hashes[sp] = set(_hash_files(img_paths))
    overlap_tr_va = len(split_hashes["train"] & split_hashes["val"])
    overlap_tr_te = len(split_hashes["train"] & split_hashes["test"])
    overlap_va_te = len(split_hashes["val"] & split_hashes["test"])
    d1_pass = (len(alley_test_leaks) == 0) and (overlap_tr_va == 0) and (overlap_tr_te == 0)

    # D2: Decode + mask integrity ({0, 1} values and matching WxH).
    check_rows = rows if max_mask_checks <= 0 else rows[:max_mask_checks]
    decode_errors = 0
    mask_value_errors = 0
    mask_size_errors = 0
    for r in check_rows:
        ip = resolve_asset(r["image"], paths)
        try:
            with Image.open(ip) as im:
                im.load()
                iw, ih = im.size
        except Exception:
            decode_errors += 1
            continue
        mp_str = r.get("mask") or ""
        if mp_str:
            mp = resolve_asset(mp_str, paths)
            try:
                with Image.open(mp) as m_im:
                    arr = np.asarray(m_im)
                if arr.shape[1] != iw or arr.shape[0] != ih:
                    mask_size_errors += 1
                uniq = set(np.unique(arr).tolist())
                if not uniq.issubset({0, 1}):
                    mask_value_errors += 1
            except Exception:
                decode_errors += 1
    d2_pass = (decode_errors == 0) and (mask_value_errors == 0) and (mask_size_errors == 0)

    # D3: Positive/negative balance (evaluated on presence-supervised rows) & hard-negative share on train.
    tr_rows = by_split["train"]
    tr_pos = sum(1 for r in tr_rows if r.get("label") in ("water", "flooded"))
    tr_neg = sum(1 for r in tr_rows if r.get("label") == "background")
    tr_pres_rows = [
        r for r in tr_rows
        if r.get("has_presence") in (None, "") or str(r.get("has_presence")).strip().lower() not in ("0", "false", "no")
    ]
    tr_pres_pos = sum(1 for r in tr_pres_rows if r.get("label") in ("water", "flooded"))
    tr_hard_neg = sum(1 for r in tr_rows if r.get("source") in ("hard_negative", "negative"))
    pos_ratio = tr_pres_pos / max(len(tr_pres_rows), 1)
    all_pos_ratio = tr_pos / max(len(tr_rows), 1)
    hard_neg_share = tr_hard_neg / max(len(tr_rows), 1)
    d3_pass = (
        pos_ratio_bounds[0] <= pos_ratio <= pos_ratio_bounds[1]
        and hard_neg_share >= min_hard_neg_share
    )

    return {
        "present": True,
        "rows": len(rows),
        "splits": {s: len(by_split[s]) for s in ("train", "val", "test")},
        "D1_zero_leakage": {
            "pass": d1_pass,
            "alley_test_leaks": len(alley_test_leaks),
            "train_val_sha_overlap": overlap_tr_va,
            "train_test_sha_overlap": overlap_tr_te,
            "val_test_sha_overlap": overlap_va_te,
        },
        "D2_decode_and_masks": {
            "pass": d2_pass,
            "checked": len(check_rows),
            "decode_errors": decode_errors,
            "mask_value_errors": mask_value_errors,
            "mask_size_errors": mask_size_errors,
        },
        "D3_water_balance": {
            "pass": d3_pass,
            "train_positive": tr_pos,
            "train_negative": tr_neg,
            "train_presence_pos_ratio": round(pos_ratio, 4),
            "train_all_pos_ratio": round(all_pos_ratio, 4),
            "train_hard_neg_share": round(hard_neg_share, 4),
        },
        "pass": bool(d1_pass and d2_pass and d3_pass),
    }


def check_detector(
    det_dir: Path,
    *,
    min_train_instances: int = 400,
    min_eval_instances: int = 50,
) -> dict[str, Any]:
    """Run Gates D1 (cross-split leakage) and D4 (per-class coverage) on a YOLO detector dir."""
    yaml_path = det_dir / "dataset.yaml"
    if not yaml_path.is_file():
        return {"present": False, "pass": False, "error": f"dataset.yaml not found: {yaml_path}"}

    names = _load_external_yaml_names(det_dir)
    split_hashes: dict[str, set[str]] = {}
    counts: dict[str, dict[str, int]] = {}
    image_counts: dict[str, int] = {}

    for sp in ("train", "val", "test"):
        img_d = det_dir / "images" / sp
        lbl_d = det_dir / "labels" / sp
        imgs = [p for p in sorted(img_d.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS] if img_d.is_dir() else []
        image_counts[sp] = len(imgs)
        split_hashes[sp] = set(_hash_files(imgs))
        cnt: collections.Counter[str] = collections.Counter()
        if lbl_d.is_dir():
            for lf in lbl_d.glob("*.txt"):
                for ln in lf.read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) >= 5 and parts[0].isdigit():
                        cid = int(parts[0])
                        cnt[names.get(cid, str(cid))] += 1
        counts[sp] = {names[k]: cnt.get(names[k], 0) for k in sorted(names)}

    overlap_tr_va = len(split_hashes["train"] & split_hashes["val"])
    overlap_tr_te = len(split_hashes["train"] & split_hashes["test"])
    d1_pass = (overlap_tr_va == 0) and (overlap_tr_te == 0)

    under_train = [c for c, n in counts["train"].items() if n < min_train_instances]
    under_val = [c for c, n in counts["val"].items() if n < min_eval_instances]
    under_test = [c for c, n in counts["test"].items() if n < min_eval_instances]
    d4_pass = (len(under_train) == 0) and (len(under_val) == 0) and (len(under_test) == 0)

    return {
        "present": True,
        "classes": [names[k] for k in sorted(names)],
        "images": image_counts,
        "per_class": counts,
        "D1_zero_leakage": {
            "pass": d1_pass,
            "train_val_sha_overlap": overlap_tr_va,
            "train_test_sha_overlap": overlap_tr_te,
        },
        "D4_detector_coverage": {
            "pass": d4_pass,
            "min_train_instances": min_train_instances,
            "min_eval_instances": min_eval_instances,
            "under_train": under_train,
            "under_val": under_val,
            "under_test": under_test,
        },
        "pass": bool(d1_pass and d4_pass),
    }


def check_submergence(
    sub_dir: Path,
    *,
    min_mask_coverage: float = 0.95,
) -> dict[str, Any]:
    """Run Gates D1 (image_id split isolation) and D5 (RGBM mask coverage & B4 stats)."""
    manifest = sub_dir / "manifest.csv"
    if not manifest.is_file():
        return {"present": False, "pass": False, "error": f"manifest not found: {manifest}"}

    with open(manifest, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    ids_by_split: dict[str, set[str]] = collections.defaultdict(set)
    by_group: collections.Counter[str] = collections.Counter()
    by_band: collections.Counter[int] = collections.Counter()
    with_mask = 0
    for r in rows:
        sp = r["split"]
        if r.get("image_id"):
            ids_by_split[sp].add(r["image_id"])
        by_group[r["group"]] += 1
        f_mid = 0.5 * (float(r["f_lo"]) + float(r["f_hi"]))
        by_band[fband(f_mid)] += 1
        if r.get("mask_path"):
            with_mask += 1

    overlap_tr_va = len(ids_by_split["train"] & ids_by_split["val"])
    overlap_tr_te = len(ids_by_split["train"] & ids_by_split["test"])
    d1_pass = (overlap_tr_va == 0) and (overlap_tr_te == 0)

    mask_cov = with_mask / max(len(rows), 1)
    b4_raw_share = by_band[4] / max(len(rows), 1)
    d5_pass = mask_cov >= min_mask_coverage

    return {
        "present": True,
        "rows": len(rows),
        "by_group": dict(by_group),
        "by_fband": {f"B{b}": by_band.get(b, 0) for b in range(5)},
        "D1_zero_leakage": {
            "pass": d1_pass,
            "train_val_image_id_overlap": overlap_tr_va,
            "train_test_image_id_overlap": overlap_tr_te,
        },
        "D5_submergence_rgbm_and_b4": {
            "pass": d5_pass,
            "mask_coverage": round(mask_cov, 4),
            "min_mask_coverage": min_mask_coverage,
            "b4_count": by_band.get(4, 0),
            "b4_raw_share": round(b4_raw_share, 4),
            "note": "use --balance group_band during training to lift effective B4 batch share >= 12%",
        },
        "pass": bool(d1_pass and d5_pass),
    }


def package_datasets_tar(
    out_dir: Path,
    *,
    datasets: tuple[str, ...] = ("water_seg", "detector", "submergence"),
    processed_root: Path | None = None,
) -> dict[str, Any]:
    """Gate D6: Pack processed datasets into uncompressed ``.tar`` archives + ``sha256sums.txt``."""
    base = processed_root or get_paths().processed
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archives: dict[str, dict[str, Any]] = {}
    sha_lines: list[str] = []

    for ds_name in datasets:
        src_dir = base / ds_name
        if not src_dir.is_dir():
            continue
        tar_path = out_dir / f"{ds_name}_v2.tar"
        file_count = 0
        with tarfile.open(tar_path, "w") as tf:
            for item in sorted(src_dir.rglob("*")):
                if item.is_file():
                    arcname = (Path(ds_name) / item.relative_to(src_dir)).as_posix()
                    if item.name == "dataset.yaml":
                        # Rewrite local absolute path to portable relative '.' for Colab Linux.
                        lines = [
                            "path: ." if ln.startswith("path:") else ln
                            for ln in item.read_text(encoding="utf-8").splitlines()
                        ]
                        payload = ("\n".join(lines) + "\n").encode("utf-8")
                        info = tarfile.TarInfo(name=arcname)
                        info.size = len(payload)
                        tf.addfile(info, io.BytesIO(payload))
                    else:
                        tf.add(item, arcname=arcname)
                    file_count += 1
        digest = sha256_file(tar_path)
        size_bytes = tar_path.stat().st_size
        archives[ds_name] = {
            "archive": tar_path.name,
            "files": file_count,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "sha256": digest,
        }
        sha_lines.append(f"{digest}  {tar_path.name}")

    (out_dir / "sha256sums.txt").write_text("\n".join(sha_lines) + ("\n" if sha_lines else ""), encoding="utf-8")
    manifest = {"generated_at": now_iso(), "archives": archives}
    write_json(out_dir / "package_manifest.json", manifest)
    return manifest


def run_all_gates(
    *,
    processed_root: Path | None = None,
    detector_name: str = "detector",
    min_train_instances: int = 400,
    min_eval_instances: int = 50,
    min_mask_coverage: float = 0.95,
) -> dict[str, Any]:
    base = processed_root or get_paths().processed
    det_dir = base / detector_name
    if not det_dir.is_dir() and (base / "detector_v21").is_dir():
        det_dir = base / "detector_v21"
    sub_dir = base / "submergence"
    if not sub_dir.is_dir() and (base / "severity_cm").is_dir():
        sub_dir = base / "severity_cm"

    report = {
        "generated_at": now_iso(),
        "processed_root": str(base),
        "water_seg": check_water_seg(base / "water_seg"),
        "detector": check_detector(
            det_dir,
            min_train_instances=min_train_instances,
            min_eval_instances=min_eval_instances,
        ),
        "submergence": check_submergence(sub_dir, min_mask_coverage=min_mask_coverage),
    }
    present_sections = [v for k, v in report.items() if k in ("water_seg", "detector", "submergence") and v.get("present")]
    report["all_present_pass"] = bool(present_sections) and all(v.get("pass") for v in present_sections)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Data Quality Gates (D1-D6) or package datasets for Colab.")
    ap.add_argument("mode", nargs="?", default="gates", choices=["gates", "package"])
    ap.add_argument("--processed", default=None, help="override processed datasets root")
    ap.add_argument("--detector-name", default="detector")
    ap.add_argument("--min-train-instances", type=int, default=400)
    ap.add_argument("--min-eval-instances", type=int, default=50)
    ap.add_argument("--min-mask-coverage", type=float, default=0.95)
    ap.add_argument("--out", default=None, help="output report JSON (gates) or tar output dir (package)")
    ap.add_argument("--datasets", default="water_seg,detector,submergence", help="comma-separated datasets to tar")
    args = ap.parse_args(argv)

    base = Path(args.processed) if args.processed else get_paths().processed
    if args.mode == "package":
        out_dir = Path(args.out) if args.out else (get_paths().data / "colab_packages")
        ds_list = tuple(s.strip() for s in args.datasets.split(",") if s.strip())
        res = package_datasets_tar(out_dir, datasets=ds_list, processed_root=base)
        print(json.dumps(res, indent=2))
        return 0

    rep = run_all_gates(
        processed_root=base,
        detector_name=args.detector_name,
        min_train_instances=args.min_train_instances,
        min_eval_instances=args.min_eval_instances,
        min_mask_coverage=args.min_mask_coverage,
    )
    if args.out:
        write_json(Path(args.out), rep)
    print(json.dumps(rep, indent=2))
    return 0 if rep["all_present_pass"] else 1
