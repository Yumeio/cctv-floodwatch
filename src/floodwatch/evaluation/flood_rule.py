"""Evaluate and optionally fit the image-level flood decision rule."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.config.paths import get_paths
from floodwatch.core.stats import binary_prf, bootstrap_ci
from floodwatch.runtime import flood_rule as fr


def evaluate_rows(rows: list[dict[str, Any]], rule: dict[str, Any]) -> dict[str, Any]:
    y = [int(r["label"]) for r in rows]
    pred = [int(bool(fr.decide(rule, float(r["presence"]), float(r["water_fraction"]))["is_flooded"])) for r in rows]
    return binary_prf(y, pred)


def boot_f1(y: list[int], pred: list[int], n: int = 1000, seed: int = 20261105) -> list[float]:
    ya, pa = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    lo, hi = bootstrap_ci(lambda idx: binary_prf(ya[idx], pa[idx])["f1"], n_items=len(ya), n_boot=n, seed=seed)
    return [lo, hi]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit/evaluate flood_rule on presence val/test.")
    ap.add_argument("--cache", default=None, help="CSV with split,label,presence,water_fraction")
    ap.add_argument("--min-recall", type=float, default=0.90)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--out-config", default=None)
    args = ap.parse_args(argv)

    paths = get_paths()
    cache = Path(args.cache) if args.cache else (paths.runs / "flood_rule" / "scores.csv")
    if not cache.is_file():
        raise SystemExit(f"scores cache not found: {cache}")

    with open(cache, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"] = int(r["label"])
        r["presence"] = float(r["presence"])
        r["water_fraction"] = float(r["water_fraction"])
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]

    Xv = np.array([fr.features(r["presence"], r["water_fraction"]) for r in val])
    yv = np.array([r["label"] for r in val])
    coef, bias = fr.fit_logistic(Xv, yv)
    sv = 1.0 / (1.0 + np.exp(-(Xv @ coef + bias)))
    thr = fr.best_threshold(sv, yv, args.min_recall)
    t_pres = fr.best_threshold(np.array([r["presence"] for r in val]), yv, args.min_recall)
    t_wat = fr.best_threshold(np.array([r["water_fraction"] for r in val]), yv, args.min_recall)

    simple = {"kind": "presence", "threshold": float(t_pres), "min_water_confirm": 0.005, "water_override_threshold": 0.12, "fallback": {"water": {"threshold": float(t_wat)}}}
    logistic = {"kind": "logistic", "coef": [float(c) for c in coef], "bias": float(bias), "threshold": float(thr), "min_water_confirm": 0.005, "fallback": {"presence": {"threshold": float(t_pres)}, "water": {"threshold": float(t_wat)}}}

    use_log = evaluate_rows(val, logistic)["f1"] - evaluate_rows(val, simple)["f1"] >= args.margin
    chosen = logistic if use_log else simple
    if args.out_config:
        Path(args.out_config).write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    out = {"val": evaluate_rows(val, chosen), "test": evaluate_rows(test, chosen), "rule": chosen}
    print(json.dumps(out, indent=2))
    return 0
