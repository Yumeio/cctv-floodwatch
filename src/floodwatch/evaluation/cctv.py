"""CCTV sequence evaluation: flood detection rate, abstain rate, gauge depth error, and 80% coverage."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.config.paths import get_paths, resolve_asset
from floodwatch.core.io import write_csv, write_json
from floodwatch.core.stats import mae, pearson, rmse, spearman
from floodwatch.core.time import now_iso


@dataclass
class Observation:
    index: int
    path: str
    split: str
    timestamp: str | None
    sensor_1_cm: float | None
    sensor_2_cm: float | None
    is_flooded: bool | None
    presence_score: float | None
    water_fraction: float | None
    flood_rule: str | None
    estimate_cm: float | None
    interval_lo: float | None
    interval_hi: float | None
    depth_method: str | None
    calibrated: bool | None
    abstain_reason: str | None
    flags: tuple[str, ...]
    n_evidence: int


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def observation_from(
    index: int,
    row: dict[str, Any],
    record: dict[str, Any],
    *,
    depth_col: str | None = None,
) -> Observation:
    fl = record["flood"]
    dp = record.get("depth")
    ab = record.get("abstain")
    gauge = ((dp or {}).get("reference") or {}).get("gauge")
    est = gauge["level_cm"] if gauge else (dp["estimate_cm"] if dp else None)
    iv = gauge["interval_cm"] if gauge else (dp["interval_cm"] if dp else None)
    cal = gauge["calibrated"] if gauge else (dp["calibrated"] if dp else None)
    truth_val = (
        row.get(depth_col)
        if depth_col is not None
        else (
            row.get("sensor_1_cm")
            if row.get("sensor_1_cm") not in (None, "")
            else (row.get("depth_cm") if row.get("depth_cm") not in (None, "") else row.get("truth_cm"))
        )
    )
    return Observation(
        index=index,
        path=row.get("path") or (record["source"].get("name") or ""),
        split=row.get("split") or "all",
        timestamp=row.get("timestamp"),
        sensor_1_cm=_as_float(truth_val),
        sensor_2_cm=_as_float(row.get("sensor_2_cm")),
        is_flooded=fl.get("is_flooded"),
        presence_score=_as_float(fl.get("presence_score")),
        water_fraction=_as_float(fl.get("water_fraction")),
        flood_rule=fl.get("rule"),
        estimate_cm=_as_float(est),
        interval_lo=_as_float(iv[0]) if iv else None,
        interval_hi=_as_float(iv[1]) if iv else None,
        depth_method=dp.get("method") if dp else None,
        calibrated=cal,
        abstain_reason=ab.get("reason") if ab else None,
        flags=tuple(record["quality"].get("flags") or ()),
        n_evidence=int(dp["n_evidence"]) if dp else 0,
    )


def analyze_sequence(
    rows: Sequence[dict[str, Any]],
    analyze_fn: Callable[[Image.Image, str], Any],
    *,
    root: Path | None = None,
    depth_col: str | None = None,
) -> list[Observation]:
    paths = get_paths(root) if root is not None else get_paths()
    obs: list[Observation] = []
    for idx, row in enumerate(rows):
        p = resolve_asset(row["path"], paths)
        with Image.open(p) as im:
            res = analyze_fn(im.convert("RGB"), Path(row["path"]).name)
        rec = res.record if hasattr(res, "record") else res
        obs.append(observation_from(idx, row, rec, depth_col=depth_col))
    return obs


def summarize(observations: Sequence[Observation], *, dataset: str = "odu_cctv") -> dict[str, Any]:
    n = len(observations)
    flooded_rate = float(np.mean([bool(o.is_flooded) for o in observations])) if n else None
    abstain_counts = dict(collections.Counter(o.abstain_reason for o in observations if o.abstain_reason))
    with_truth = [o for o in observations if o.estimate_cm is not None and o.sensor_1_cm is not None]
    depth_metrics: dict[str, Any] = {"n": len(with_truth)}
    if with_truth:
        pred = [float(o.estimate_cm) for o in with_truth]
        truth = [float(o.sensor_1_cm) for o in with_truth]
        cov = [
            float(o.interval_lo) <= float(o.sensor_1_cm) <= float(o.interval_hi)
            for o in with_truth
            if o.interval_lo is not None and o.interval_hi is not None
        ]
        depth_metrics.update(
            mae_cm=round(mae(pred, truth), 3),
            rmse_cm=round(rmse(pred, truth), 3),
            bias_cm=round(float(np.mean(np.array(pred) - np.array(truth))), 3),
            coverage_80=round(float(np.mean(cov)), 3) if cov else None,
            pearson=pearson(pred, truth),
            spearman=spearman(pred, truth),
        )
    return {
        "generated_at": now_iso(),
        "dataset": dataset,
        "frames": n,
        "flooded_rate": flooded_rate,
        "abstain": abstain_counts,
        "depth_vs_sensor1": depth_metrics,
    }


def write_frames_csv(path: str | Path, observations: Sequence[Observation]) -> None:
    fields = [
        "index", "path", "split", "timestamp", "sensor_1_cm", "sensor_2_cm",
        "is_flooded", "presence_score", "water_fraction", "flood_rule",
        "estimate_cm", "interval_lo", "interval_hi", "depth_method", "calibrated", "abstain_reason",
    ]
    rows = [{k: getattr(o, k) for k in fields} for o in observations]
    write_csv(Path(path), fields, rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate CCTV sequence against ground-truth depths.")
    ap.add_argument("--dataset", default="odu_cctv")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--scene-config", default=None, help="Optional scene config JSON (omit for general object-fusion eval)")
    ap.add_argument("--depth-col", default=None, help="CSV truth depth column (auto-detects sensor_1_cm/depth_cm/truth_cm)")
    ap.add_argument("--runtime", choices=["pytorch", "onnx", "trt"], default="pytorch")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)

    paths = get_paths()
    manifest = Path(args.manifest) if args.manifest else (paths.processed / args.dataset / "manifest.csv")
    with open(manifest, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    from floodwatch.runtime.analyzer import FloodAnalyzer
    from floodwatch.runtime.fusion import load_config
    from floodwatch.runtime.stages import load_stages

    cfg = dict(load_config())
    sc_cfg = None
    if args.scene_config:
        sc_p = resolve_asset(args.scene_config, paths)
        sc_cfg = json.loads(sc_p.read_text(encoding="utf-8"))
        sc_cfg.setdefault("_base_dir", str(sc_p.parent))
    stages = load_stages(device=args.device, cfg=cfg, scene_config=sc_cfg, paths=paths, runtime_backend=args.runtime)
    analyzer = FloodAnalyzer(
        stages.scene,
        stages.detector,
        stages.head,
        fusion_cfg=cfg,
        versions=stages.versions,
        scene_calibration=stages.scene_calibration,
        prefer_scene=stages.prefer_scene,
        references=stages.references,
        threshold_map=stages.threshold_map,
        use_hybrid=stages.use_hybrid,
        fallback_on_scene_ood=stages.fallback_on_scene_ood,
        drift_guard=stages.drift_guard,
    )
    obs = analyze_sequence(rows, lambda im, nm: analyzer.analyze(im, name=nm), root=paths.root, depth_col=args.depth_col)
    summary = summarize(obs, dataset=args.dataset)
    out_dir = Path(args.out_dir) if args.out_dir else (paths.runs / f"eval_{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_frames_csv(out_dir / "frames.csv", obs)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0
