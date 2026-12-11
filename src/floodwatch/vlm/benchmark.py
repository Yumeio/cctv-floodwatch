"""Benchmark Fast-Path v1 vs Hybrid (Fast-Path + Local Edge VLM Slow-Path)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.audit.benchmark import select_batch_50
from floodwatch.config.paths import IMAGE_EXTS, get_paths
from floodwatch.core.io import read_jsonl, write_json
from floodwatch.core.time import now_iso
from floodwatch.vlm.client import OpenAIVlmClient
from floodwatch.vlm.config import LandmarkTable, VlmConfig
from floodwatch.vlm.triggers import SlowPathTriggerPolicy
from floodwatch.vlm.worker import SlowPathService


def _binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec_pos = tp / (tp + fp) if (tp + fp) else 0.0
    rec_pos = tp / (tp + fn) if (tp + fn) else 0.0
    f1_pos = (2 * prec_pos * rec_pos / (prec_pos + rec_pos)) if (prec_pos + rec_pos) else 0.0

    prec_neg = tn / (tn + fn) if (tn + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1_neg = (2 * prec_neg * spec / (prec_neg + spec)) if (prec_neg + spec) else 0.0

    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec_pos, 4),
        "recall": round(rec_pos, 4),
        "specificity": round(spec, 4),
        "macro_f1": round(0.5 * (f1_pos + f1_neg), 4),
    }


def select_eval_items(dataset: str, raw: Path) -> list[tuple[str, Path]]:
    if dataset == "batch50":
        return select_batch_50(raw)
    if dataset == "alleyfloodnet":
        root = raw / "AlleyFloodNet/flood_test_"
        pos = [("pos", p) for p in sorted((root / "flooded").glob("*")) if p.suffix.lower() in IMAGE_EXTS]
        neg = [("neg", p) for p in sorted((root / "non_flooded").glob("*")) if p.suffix.lower() in IMAGE_EXTS]
        return pos + neg
    custom = Path(dataset)
    if custom.is_dir():
        pos = [("pos", p) for p in sorted((custom / "flooded").glob("*")) if p.suffix.lower() in IMAGE_EXTS]
        neg = [("neg", p) for p in sorted((custom / "non_flooded").glob("*")) if p.suffix.lower() in IMAGE_EXTS]
        return pos + neg
    raise ValueError(f"Unknown dataset selector: {dataset!r}")


def run_hybrid_benchmark(
    items: list[tuple[str, Path]],
    *,
    analyzer: Any | None = None,
    fast_records_by_name: dict[str, dict[str, Any]] | None = None,
    service: SlowPathService | None = None,
    cfg: VlmConfig | None = None,
    out_json: str | Path | None = None,
    max_items: int | None = None,
) -> dict[str, Any]:
    """Compare Fast-Path alone vs Fast-Path + Local Edge VLM Slow-Path on labeled images."""
    if analyzer is None and fast_records_by_name is None:
        raise ValueError("Provide either a Fast-Path analyzer or precomputed fast_records_by_name")

    vlm_cfg = cfg or VlmConfig.from_json()
    svc = service or SlowPathService(OpenAIVlmClient(vlm_cfg.endpoint), vlm_cfg, LandmarkTable.from_json())
    policy = SlowPathTriggerPolicy(vlm_cfg.triggers)

    subset = items[:max_items] if max_items is not None else items
    y_true: list[int] = []
    y_fast: list[int] = []
    y_hybrid: list[int] = []

    vlm_latencies: list[float] = []
    triggered_n = 0
    fp_rejected_n = 0
    abstain_total = 0
    abstain_resolved = 0
    details: list[dict[str, Any]] = []

    for label, path in subset:
        truth = 1 if label == "pos" else 0
        with Image.open(path) as im:
            rgb = im.convert("RGB")

        water_mask: np.ndarray | None = None
        detections: list[dict[str, Any]] | None = None
        if analyzer is not None:
            res = analyzer.analyze(rgb, name=path.name)
            rec = res.record
            water_mask = res.water_mask
            detections = res.detections
        else:
            assert fast_records_by_name is not None
            rec = fast_records_by_name.get(path.name) or fast_records_by_name.get(path.as_posix())
            if rec is None:
                continue

        fast_pred = 1 if (rec.get("flood") or {}).get("is_flooded") is True else 0
        hybrid_pred = fast_pred
        if (rec.get("abstain") or {}).get("reason") == "no_reference_object":
            abstain_total += 1

        decision = policy.evaluate(rec, camera_id=path.name, respect_cooldown=False)
        vlm_out: dict[str, Any] | None = None
        if decision.should_run:
            triggered_n += 1
            tasks = tuple(t for t in decision.tasks if t in {"verify_fp", "abstain_fallback"})
            if tasks:
                vlm_out = svc.process_frame(
                    rgb,
                    rec,
                    tasks=tasks,
                    reasons=decision.reasons,
                    water_mask=water_mask,
                    detections=detections,
                )
                vlm_latencies.append(float(vlm_out["total_latency_ms"]))
                if (vlm_out.get("override") or {}).get("rejected_fp"):
                    hybrid_pred = 0
                    fp_rejected_n += 1
                if (vlm_out.get("fallback") or {}).get("resolved"):
                    abstain_resolved += 1

        y_true.append(truth)
        y_fast.append(fast_pred)
        y_hybrid.append(hybrid_pred)
        details.append(
            {
                "name": path.name,
                "truth": label,
                "fast_pred": fast_pred,
                "hybrid_pred": hybrid_pred,
                "triggered": decision.should_run,
                "trigger_reasons": list(decision.reasons),
                "vlm": vlm_out,
            }
        )

    fast_m = _binary_metrics(y_true, y_fast)
    hyb_m = _binary_metrics(y_true, y_hybrid)
    n_eval = len(y_true)
    report = {
        "generated_at": now_iso(),
        "n_evaluated": n_eval,
        "fast_only": fast_m,
        "hybrid_vlm": hyb_m,
        "delta": {
            "accuracy": round(hyb_m["accuracy"] - fast_m["accuracy"], 4),
            "specificity": round(hyb_m["specificity"] - fast_m["specificity"], 4),
            "recall": round(hyb_m["recall"] - fast_m["recall"], 4),
            "macro_f1": round(hyb_m["macro_f1"] - fast_m["macro_f1"], 4),
        },
        "slow_path_stats": {
            "triggered": triggered_n,
            "trigger_rate": round(triggered_n / n_eval, 4) if n_eval else 0.0,
            "fp_rejected": fp_rejected_n,
            "abstain_total": abstain_total,
            "abstain_resolved": abstain_resolved,
            "vlm_mean_latency_ms": round(float(np.mean(vlm_latencies)), 2) if vlm_latencies else 0.0,
            "vlm_p95_latency_ms": round(float(np.percentile(vlm_latencies, 95)), 2) if vlm_latencies else 0.0,
        },
        "items": details,
    }
    if out_json is not None:
        write_json(Path(out_json), report)
    return report


def load_fast_records_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for rec in read_jsonl(Path(path)):
        name = (rec.get("source") or {}).get("name")
        if name:
            by_name[str(name)] = rec
    return by_name


def default_raw_dir() -> Path:
    return get_paths().raw
