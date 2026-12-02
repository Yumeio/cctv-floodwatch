"""Image-level flood decision rule with two-signal contradiction guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.config.paths import get_paths

EPS = 1e-4


def _logit(p: float) -> float:
    p = min(max(float(p), EPS), 1.0 - EPS)
    return float(np.log(p / (1.0 - p)))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def features(presence: float, water_fraction: float) -> np.ndarray:
    return np.array([_logit(presence), float(water_fraction)], dtype=np.float64)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50) -> tuple[np.ndarray, float]:
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mu, sd = X_arr.mean(0), X_arr.std(0) + 1e-9
    Z = np.c_[(X_arr - mu) / sd, np.ones(len(X_arr))]
    w = np.zeros(Z.shape[1], dtype=np.float64)
    reg = np.eye(Z.shape[1], dtype=np.float64) * l2
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = _sigmoid(Z @ w)
        g = Z.T @ (p - y_arr) + reg @ w
        H = (Z * (p * (1.0 - p))[:, None]).T @ Z + reg + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    coef = w[:-1] / sd
    bias = float(w[-1] - np.sum(w[:-1] * mu / sd))
    return coef, bias


def best_threshold(scores: np.ndarray, y: np.ndarray, min_recall: float = 0.90) -> float:
    sc, yt = np.asarray(scores, dtype=np.float64), np.asarray(y, dtype=int)
    best = 0.5
    cands = np.unique(np.r_[0.0, sc, 1.0])
    ok = [t for t in cands if t > 0.0 and (sc[yt == 1] >= t).mean() >= min_recall]
    if ok:
        def _f1(t: float) -> float:
            pred = sc >= t
            tp = int((pred & (yt == 1)).sum())
            fp = int((pred & (yt == 0)).sum())
            fn = int(((~pred) & (yt == 1)).sum())
            return 2.0 * tp / max(2 * tp + fp + fn, 1)

        best = float(max(ok, key=lambda t: (round(_f1(t), 6), t)))
    return best


def default_rule_path(versions: dict[str, Any] | None = None, configs_dir: Path | None = None) -> Path:
    cfg_dir = configs_dir or get_paths().configs
    if versions and "water_presence" in versions:
        v2_rule = cfg_dir / "flood_rule_v2.json"
        if v2_rule.is_file():
            return v2_rule
    return cfg_dir / "flood_rule.json"


def load_rule(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else (get_paths().configs / "flood_rule.json")
    return json.loads(target.read_text(encoding="utf-8"))


def decide(rule: dict[str, Any], presence: float | None, water_fraction: float | None) -> dict[str, Any]:
    """Return ``{is_flooded, score, rule, conflict}``."""
    kind = rule["kind"]
    if presence is None and water_fraction is None:
        return {"is_flooded": None, "score": None, "rule": f"{kind}:no_input", "conflict": False}

    min_water_confirm = rule.get("min_water_confirm")
    if kind == "logistic":
        if presence is not None and water_fraction is not None:
            z = float(np.dot(rule["coef"], features(presence, water_fraction)) + rule["bias"])
            s = float(_sigmoid(z))
            flooded = bool(s >= rule["threshold"])
            if flooded and min_water_confirm is not None and float(water_fraction) < float(min_water_confirm):
                return {
                    "is_flooded": False,
                    "score": float(min(s, 0.49)),
                    "rule": "presence_unconfirmed_dry",
                    "conflict": True,
                }
            return {"is_flooded": flooded, "score": s, "rule": "logistic", "conflict": False}
        if presence is not None:
            return {
                "is_flooded": bool(presence >= rule["fallback"]["presence"]["threshold"]),
                "score": float(min(max(presence, 0.0), 1.0)),
                "rule": "fallback_presence",
                "conflict": False,
            }
        return {
            "is_flooded": bool(water_fraction >= rule["fallback"]["water"]["threshold"]),
            "score": float(min(max(float(water_fraction), 0.0), 1.0)),
            "rule": "fallback_water",
            "conflict": False,
        }

    if kind == "presence":
        if presence is not None:
            flooded = bool(presence >= rule["threshold"])
            if (
                flooded
                and water_fraction is not None
                and min_water_confirm is not None
                and float(water_fraction) < float(min_water_confirm)
            ):
                return {
                    "is_flooded": False,
                    "score": float(min(float(presence), 0.49)),
                    "rule": "presence_unconfirmed_dry",
                    "conflict": True,
                }
            return {"is_flooded": flooded, "score": float(presence), "rule": "presence", "conflict": False}
        wthr = (rule.get("fallback") or {}).get("water")
        if water_fraction is not None and wthr:
            return {
                "is_flooded": bool(water_fraction >= wthr["threshold"]),
                "score": float(min(max(float(water_fraction), 0.0), 1.0)),
                "rule": "fallback_water",
                "conflict": False,
            }
        return {"is_flooded": None, "score": None, "rule": "presence:no_input", "conflict": False}

    raise ValueError(f"unknown rule kind {kind!r}")
