"""Golden-set smoke test: run shipped models through ``FloodAnalyzer`` and verify Schema 3.0."""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path
from typing import Any

from floodwatch.config.paths import get_paths, resolve_asset
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso


def select_images(limit: int, manifest: Path | None = None) -> list[dict[str, str]]:
    paths = get_paths()
    mpath = manifest or (paths.processed / "presence" / "manifest.csv")
    with open(mpath, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    flooded = [r for r in rows if r["label"] == "flooded"]
    non = [r for r in rows if r["label"] == "non_flooded"]
    half = max(1, limit // 2)
    return (flooded[:half] + non[: limit - half])[:limit]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "flooded": sum(1 for r in records if r["flood"]["is_flooded"]),
        "not_flooded": sum(1 for r in records if r["flood"]["is_flooded"] is False),
        "with_depth": sum(1 for r in records if r["depth"] is not None),
        "abstain": dict(collections.Counter(r["abstain"]["reason"] for r in records if r["abstain"])),
    }


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="Golden-set Schema 3.0 smoke test.")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--device", default=None)
    ap.add_argument("--runtime", choices=["pytorch", "onnx", "trt"], default="pytorch")
    ap.add_argument("--models-dir", default=None, help="override v2 models directory")
    ap.add_argument("--head", default=None)
    ap.add_argument("--out", default=str(paths.reports / "smoke_test.json"))
    args = ap.parse_args(argv)

    rows = select_images(args.limit)
    if not rows:
        print("no test images found; run `floodwatch data build presence`", file=sys.stderr)
        return 2

    import numpy as np
    from PIL import Image

    from floodwatch.models.registry import ModelNotFoundError
    from floodwatch.runtime import flood_rule
    from floodwatch.runtime.analyzer import FloodAnalyzer
    from floodwatch.runtime.fusion import load_config
    from floodwatch.runtime.stages import build_registry, load_stages

    cfg = dict(load_config())
    reg = build_registry(args.models_dir, paths=paths)
    try:
        stages = load_stages(
            head=args.head,
            device=args.device,
            cfg=cfg,
            registry=reg,
            paths=paths,
            runtime_backend=args.runtime,
        )
    except ModelNotFoundError as exc:
        print(f"cannot start: {exc}", file=sys.stderr)
        return 2
    rule = flood_rule.load_rule(flood_rule.default_rule_path(stages.versions, paths.configs))
    analyzer = FloodAnalyzer(
        stages.scene,
        stages.detector,
        stages.head,
        fusion_cfg=cfg,
        rule=rule,
        versions=stages.versions,
    )

    records, failures, timings = [], [], []
    for r in rows:
        p = resolve_asset(r["path"], paths)
        try:
            with Image.open(p) as im:
                res = analyzer.analyze(im, name=p.name)
                records.append(res.record)
                timings.append(res.timings)
        except Exception as exc:
            failures.append({"image": str(p), "error": repr(exc)[:400]})

    total_ms = [t["total_ms"] for t in timings if "total_ms" in t]
    mean_ms = float(np.mean(total_ms)) if total_ms else 0.0
    result = {
        "generated_at": now_iso(),
        "limit": args.limit,
        "runtime": args.runtime,
        "images": len(rows),
        "passed": len(records),
        "failed": len(failures),
        "latency": {
            "mean_ms": round(mean_ms, 2),
            "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        },
        "summary": summarize(records),
        "failures": failures,
    }
    write_json(Path(args.out), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if not failures else 1
