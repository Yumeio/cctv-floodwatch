"""Offline Local Edge VLM Data Engine: crop auditing, hard-negative & rare-class mining."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PIL import Image

from floodwatch.config.paths import IMAGE_EXTS, get_paths, resolve_asset
from floodwatch.core.io import read_jsonl, walk_files, write_json
from floodwatch.core.time import now_iso
from floodwatch.vlm.client import OpenAIVlmClient
from floodwatch.vlm.config import VlmConfig
from floodwatch.vlm.schemas import (
    AUDIT_CROP_SCHEMA,
    AUDIT_SYSTEM_PROMPT,
    MINE_RARE_SCHEMA,
    MINE_SYSTEM_PROMPT,
    build_audit_crop_prompt,
    build_mine_rare_prompt,
)
from floodwatch.vlm.som import compose_audit_pair, resize_max_edge

_LOCKED_TEST_TOKENS = ("flood_test_", "/test/", "\\test\\")


def is_locked_test_path(path: str | Path) -> bool:
    """Enforce Data Gate D1 (Zero-Leakage): detect locked test splits by path."""
    norm = Path(path).as_posix().lower()
    return any(tok in norm for tok in ("flood_test_", "/test/")) or norm.startswith("test/")


def _load_done_keys(jsonl_path: Path, key_field: str) -> set[str]:
    if not jsonl_path.is_file():
        return set()
    done: set[str] = set()
    for row in read_jsonl(jsonl_path):
        key = row.get(key_field)
        if key is not None:
            done.add(str(key))
    return done


def _iter_crop_rows(source_path: Path) -> list[dict[str, Any]]:
    if source_path.suffix.lower() == ".csv":
        with open(source_path, encoding="utf-8", newline="") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    return list(read_jsonl(source_path))


def _band_from_row(row: dict[str, Any]) -> str | None:
    if row.get("band"):
        return str(row["band"])
    lvl = row.get("true_level")
    if lvl is not None and str(lvl).strip() != "":
        try:
            n = int(float(lvl))
            if n <= 0:
                return "B0"
            if n <= 2:
                return "B1"
            if n <= 4:
                return "B2"
            if n <= 6:
                return "B3"
            return "B4"
        except ValueError:
            pass
    f_lo = row.get("f_lo")
    f_hi = row.get("f_hi")
    if f_lo is not None and f_hi is not None:
        mid = 0.5 * (float(f_lo) + float(f_hi))
        if mid <= 0.0059:
            return "B0"
        if mid <= 0.0588:
            return "B1"
        if mid <= 0.25:
            return "B2"
        if mid <= 0.50:
            return "B3"
        return "B4"
    return None


def audit_crops(
    source_manifest: str | Path,
    out_jsonl: str | Path,
    *,
    review_csv: str | Path | None = None,
    client: OpenAIVlmClient | None = None,
    cfg: VlmConfig | None = None,
    model: str | None = None,
    max_items: int | None = None,
    allow_test_eval: bool = False,
    panel_size: int = 256,
) -> dict[str, Any]:
    """Audit dataset crops with an offline local VLM, supporting checkpoint resume & D1 guard."""
    paths = get_paths()
    vlm_cfg = cfg or VlmConfig.from_json()
    vlm_client = client or OpenAIVlmClient(vlm_cfg.endpoint)
    use_model = model or vlm_cfg.endpoint.offline_model

    src_path = resolve_asset(source_manifest, paths)
    rows = _iter_crop_rows(src_path)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done_keys(out_path, "item_key")

    processed = 0
    skipped_done = 0
    skipped_d1 = 0
    errors = 0
    flagged_rows: list[dict[str, Any]] = []

    with open(out_path, "a", encoding="utf-8") as fh:
        for idx, row in enumerate(rows):
            crop_rel = str(row.get("crop_path") or row.get("image") or row.get("path") or "")
            if not crop_rel:
                continue
            item_key = str(row.get("review_id") or row.get("crop_id") or crop_rel or idx)
            if item_key in done:
                skipped_done += 1
                continue
            if not allow_test_eval and (
                is_locked_test_path(crop_rel)
                or (row.get("source_image") and is_locked_test_path(str(row["source_image"])))
            ):
                skipped_d1 += 1
                continue
            if max_items is not None and processed >= max_items:
                break

            crop_file = resolve_asset(crop_rel, paths)
            if not crop_file.is_file():
                errors += 1
                continue

            src_img = None
            src_rel = row.get("source_image") or row.get("image_id")
            if src_rel:
                sf = resolve_asset(str(src_rel), paths)
                if sf.is_file():
                    with Image.open(sf) as im_s:
                        src_img = im_s.convert("RGB")

            with Image.open(crop_file) as im_c:
                crop_img = im_c.convert("RGB")

            pair = compose_audit_pair(src_img, crop_img, box=row.get("box"), panel_size=panel_size)
            obj_type = str(
                row.get("object_type") or row.get("object_class") or row.get("group") or row.get("class") or "unknown"
            )
            cur_band = _band_from_row(row)

            try:
                resp = vlm_client.chat_json(
                    [pair],
                    system_prompt=AUDIT_SYSTEM_PROMPT,
                    user_prompt=build_audit_crop_prompt(obj_type, cur_band),
                    schema_name="floodwatch_audit_crop",
                    schema=AUDIT_CROP_SCHEMA,
                    model=use_model,
                    jpeg_quality=vlm_cfg.som.jpeg_quality,
                )
                audit_data = dict(resp.data)
                needs_review = (
                    (not bool(audit_data.get("crop_ok", True)))
                    or str(audit_data.get("issue", "none")) != "none"
                    or float(audit_data.get("confidence", 0.0)) < 0.75
                    or (
                        cur_band is not None
                        and str(audit_data.get("estimated_band", "unknown")) not in ("unknown", cur_band)
                    )
                )
                rec = {
                    "item_key": item_key,
                    "crop_path": crop_rel,
                    "source_image": src_rel,
                    "object_type": obj_type,
                    "current_band": cur_band,
                    "needs_review": needs_review,
                    "vlm": audit_data,
                    "model": resp.model,
                    "latency_ms": resp.latency_ms,
                    "timestamp": now_iso(),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done.add(item_key)
                processed += 1
                if needs_review:
                    flagged_rows.append(rec)
            except Exception as exc:
                errors += 1
                fh.write(
                    json.dumps(
                        {
                            "item_key": item_key,
                            "crop_path": crop_rel,
                            "error": f"{type(exc).__name__}: {exc}",
                            "timestamp": now_iso(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fh.flush()

    if review_csv is not None:
        rev_path = Path(review_csv)
        rev_path.parent.mkdir(parents=True, exist_ok=True)
        # Re-read full jsonl so resumed runs also appear in review CSV.
        all_flagged = [r for r in read_jsonl(out_path) if r.get("needs_review")]
        fields = [
            "item_key",
            "crop_path",
            "object_type",
            "current_band",
            "estimated_band",
            "issue",
            "crop_ok",
            "waterline_visible",
            "is_rider",
            "observed_class",
            "confidence",
            "note",
        ]
        with open(rev_path, "w", encoding="utf-8", newline="") as cfh:
            writer = csv.DictWriter(cfh, fieldnames=fields)
            writer.writeheader()
            for r in all_flagged:
                v = r.get("vlm") or {}
                writer.writerow(
                    {
                        "item_key": r.get("item_key"),
                        "crop_path": r.get("crop_path"),
                        "object_type": r.get("object_type"),
                        "current_band": r.get("current_band"),
                        "estimated_band": v.get("estimated_band"),
                        "issue": v.get("issue"),
                        "crop_ok": v.get("crop_ok"),
                        "waterline_visible": v.get("waterline_visible"),
                        "is_rider": v.get("is_rider"),
                        "observed_class": v.get("observed_class"),
                        "confidence": v.get("confidence"),
                        "note": v.get("note"),
                    }
                )

    summary = {
        "generated_at": now_iso(),
        "source": str(src_path),
        "out_jsonl": str(out_path),
        "review_csv": None if review_csv is None else str(review_csv),
        "processed": processed,
        "skipped_done": skipped_done,
        "skipped_d1_locked_test": skipped_d1,
        "errors": errors,
        "flagged_this_run": len(flagged_rows),
    }
    write_json(out_path.with_suffix(".summary.json"), summary)
    return summary


def _collect_image_paths(source: Path) -> list[Path]:
    if source.is_dir():
        return sorted(walk_files(source, IMAGE_EXTS))
    if source.suffix.lower() == ".jsonl":
        paths = get_paths()
        out: list[Path] = []
        for row in read_jsonl(source):
            p = row.get("path") or row.get("image")
            if p:
                rp = resolve_asset(str(p), paths)
                if rp.is_file():
                    out.append(rp)
        return out
    if source.is_file() and source.suffix.lower() in IMAGE_EXTS:
        return [source]
    raise FileNotFoundError(f"Unsupported mining input: {source}")


def mine_dataset(
    input_source: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "both",
    analyzer: Any | None = None,
    client: OpenAIVlmClient | None = None,
    cfg: VlmConfig | None = None,
    model: str | None = None,
    max_items: int | None = None,
    min_water_frac: float = 0.03,
    min_presence: float = 0.30,
    allow_test_eval: bool = False,
) -> dict[str, Any]:
    """Mine hard negatives (painted surfaces/wet reflections) and rare classes (motorcycle/truck/B4)."""
    if mode not in {"hard_neg", "rare", "both"}:
        raise ValueError(f"mode must be hard_neg|rare|both, got {mode!r}")

    vlm_cfg = cfg or VlmConfig.from_json()
    vlm_client = client or OpenAIVlmClient(vlm_cfg.endpoint)
    use_model = model or vlm_cfg.endpoint.offline_model

    src_path = resolve_asset(input_source, get_paths())
    images = _collect_image_paths(src_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_jsonl = out / "mined_all.jsonl"
    hn_jsonl = out / "hard_negative_candidates.jsonl"
    rare_jsonl = out / "rare_candidates.jsonl"
    done = _load_done_keys(all_jsonl, "path")

    counts = {
        "processed": 0,
        "skipped_done": 0,
        "skipped_d1_locked_test": 0,
        "skipped_fast_prefilter": 0,
        "hard_negatives": 0,
        "rare_motorcycle": 0,
        "rare_truck": 0,
        "rare_b4": 0,
        "errors": 0,
    }

    with (
        open(all_jsonl, "a", encoding="utf-8") as fh_all,
        open(hn_jsonl, "a", encoding="utf-8") as fh_hn,
        open(rare_jsonl, "a", encoding="utf-8") as fh_rare,
    ):
        for img_path in images:
            key = img_path.as_posix()
            if key in done:
                counts["skipped_done"] += 1
                continue
            if not allow_test_eval and is_locked_test_path(img_path):
                counts["skipped_d1_locked_test"] += 1
                continue
            if max_items is not None and counts["processed"] >= max_items:
                break

            with Image.open(img_path) as im:
                rgb = im.convert("RGB")

            fast_hint = ""
            if analyzer is not None:
                res = analyzer.analyze(rgb, name=img_path.name)
                fl = res.record.get("flood") or {}
                wf = float(fl.get("water_fraction") or 0.0)
                pr = float(fl.get("presence_score") or 0.0)
                fast_hint = f"is_flooded={fl.get('is_flooded')}, presence={pr:.2f}, water_fraction={wf:.3f}"
                if mode == "hard_neg" and wf < min_water_frac and pr < min_presence:
                    counts["skipped_fast_prefilter"] += 1
                    continue

            resized, _ = resize_max_edge(rgb, max_edge_px=vlm_cfg.som.max_edge_px)
            try:
                resp = vlm_client.chat_json(
                    [resized],
                    system_prompt=MINE_SYSTEM_PROMPT,
                    user_prompt=build_mine_rare_prompt(fast_hint),
                    schema_name="floodwatch_mine_dataset",
                    schema=MINE_RARE_SCHEMA,
                    model=use_model,
                    jpeg_quality=vlm_cfg.som.jpeg_quality,
                )
                d = dict(resp.data)
                rec = {
                    "path": key,
                    "name": img_path.name,
                    "fast_hint": fast_hint or None,
                    "vlm": d,
                    "model": resp.model,
                    "latency_ms": resp.latency_ms,
                    "timestamp": now_iso(),
                }
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                fh_all.write(line)
                fh_all.flush()
                done.add(key)
                counts["processed"] += 1

                is_hn = (not bool(d.get("has_flood", False))) and str(d.get("fp_cause", "none")) != "none"
                if mode in {"hard_neg", "both"} and is_hn:
                    fh_hn.write(line)
                    fh_hn.flush()
                    counts["hard_negatives"] += 1

                is_moto = bool(d.get("has_motorcycle", False))
                is_truck = bool(d.get("has_truck", False))
                is_b4 = bool(d.get("is_severe_b4", False))
                if mode in {"rare", "both"} and (is_moto or is_truck or is_b4):
                    fh_rare.write(line)
                    fh_rare.flush()
                    if is_moto:
                        counts["rare_motorcycle"] += 1
                    if is_truck:
                        counts["rare_truck"] += 1
                    if is_b4:
                        counts["rare_b4"] += 1
            except Exception as exc:
                counts["errors"] += 1
                fh_all.write(
                    json.dumps(
                        {
                            "path": key,
                            "error": f"{type(exc).__name__}: {exc}",
                            "timestamp": now_iso(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fh_all.flush()

    summary = {
        "generated_at": now_iso(),
        "source": str(src_path),
        "mode": mode,
        "out_dir": str(out),
        "counts": counts,
    }
    write_json(out / "summary.json", summary)
    return summary


def iter_jsonl_safe(path: Path) -> Iterable[dict[str, Any]]:
    return read_jsonl(path) if path.is_file() else []
