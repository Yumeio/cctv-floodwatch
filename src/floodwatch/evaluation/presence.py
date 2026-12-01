"""Evaluate presence classifier with per-class P/R/F1, bootstrap CI, and gate check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.config.gates import presence_gates
from floodwatch.config.paths import IMAGE_EXTS, get_paths
from floodwatch.core.io import write_json
from floodwatch.core.stats import binary_prf, bootstrap_ci
from floodwatch.core.time import now_iso

LABELS = ("non_flooded", "flooded")


def metrics_from(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    yt = [1 if y == "flooded" else 0 for y in y_true]
    yp = [1 if y == "flooded" else 0 for y in y_pred]
    prf = binary_prf(yt, yp)
    inv_prf = binary_prf([1 - v for v in yt], [1 - v for v in yp])
    macro_f1 = 0.5 * (prf["f1"] + inv_prf["f1"])
    return {
        "accuracy": prf["accuracy"],
        "macro_f1": float(macro_f1),
        "per_class": {"flooded": prf, "non_flooded": inv_prf},
        "n": prf["n"],
    }


def bootstrap_f1(y_true: list[str], y_pred: list[str], n: int = 1000, seed: int = 20261028) -> list[float]:
    yt = np.array([1 if y == "flooded" else 0 for y in y_true], dtype=int)
    yp = np.array([1 if y == "flooded" else 0 for y in y_pred], dtype=int)

    def _stat(idx: np.ndarray) -> float:
        a = binary_prf(yt[idx], yp[idx])["f1"]
        b = binary_prf(1 - yt[idx], 1 - yp[idx])["f1"]
        return 0.5 * (a + b)

    lo, hi = bootstrap_ci(_stat, n_items=len(yt), n_boot=n, seed=seed)
    return [lo, hi]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate presence classifier.")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    paths = get_paths()
    weights = Path(args.weights) if args.weights else (paths.models / "presence.pt")
    test_dir = paths.processed / "presence" / "test"

    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = model.names
    y_true: list[str] = []
    y_pred: list[str] = []
    for label in LABELS:
        for p in sorted((test_dir / label).iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            r = model.predict(str(p), imgsz=args.imgsz, verbose=False)[0]
            prob = r.probs.data.cpu().numpy()
            pred_idx = int(prob.argmax())
            pred = names[pred_idx] if isinstance(names, dict) else names[pred_idx]
            y_true.append(label)
            y_pred.append(pred)

    m = metrics_from(y_true, y_pred)
    m["macro_f1_ci95"] = bootstrap_f1(y_true, y_pred)
    m["gates"] = presence_gates(m)
    m["generated_at"] = now_iso()
    if args.out:
        write_json(Path(args.out), m)
    print(json.dumps(m, indent=2))
    return 0
