"""Interval-aware metrics & Gate G2 evaluation for the submergence head."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

from floodwatch.config.gates import submergence_g2_gates
from floodwatch.config.paths import get_paths
from floodwatch.core.io import write_json
from floodwatch.core.stats import qwk, spearman
from floodwatch.core.time import now_iso
from floodwatch.datasets.submergence import SubmergenceDataset, load_manifest, manifest_path
from floodwatch.domain.tables import f_bin_edges, num_bins
from floodwatch.models.submergence import SubmergenceNet, expected_fraction, fraction_quantiles

FBAND_EDGES = (0.0059, 0.0588, 0.25, 0.5)
FBAND_NAMES = ("B0 (~0 cm)", "B1 (~1-10 cm)", "B2 (~10-42 cm)", "B3 (~42-85 cm)", "B4 (>85 cm)")
LEVEL_TO_FBAND = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4, 9: 4, 10: 4}


def interval_nll_np(
    probs: np.ndarray,
    f_lo: np.ndarray,
    f_hi: np.ndarray,
    edges: np.ndarray | None = None,
    min_width: float = 0.02,
) -> np.ndarray:
    edges = f_bin_edges() if edges is None else np.asarray(edges, dtype=np.float64)
    lo_b, hi_b = edges[:-1], edges[1:]
    lo, hi = np.asarray(f_lo, dtype=np.float64).copy(), np.asarray(f_hi, dtype=np.float64).copy()
    narrow = (hi - lo) < min_width
    mid = 0.5 * (lo + hi)
    lo[narrow] = np.clip(mid[narrow] - 0.5 * min_width, 0.0, 1.0)
    hi[narrow] = np.clip(mid[narrow] + 0.5 * min_width, 0.0, 1.0)
    ov = np.clip(np.minimum(hi[:, None], hi_b[None]) - np.maximum(lo[:, None], lo_b[None]), 0.0, None)
    denom = np.maximum(np.minimum((hi_b - lo_b)[None], (hi - lo)[:, None]), 1e-9)
    ov = np.clip(ov / denom, 0.0, 1.0)
    return -np.log(np.clip((probs * ov).sum(1), 1e-12, None))


def interval_metrics(probs, f_lo, f_hi, edges=None) -> dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    lo, hi = np.asarray(f_lo, dtype=np.float64), np.asarray(f_hi, dtype=np.float64)
    if len(p) == 0:
        return {"n": 0}
    ef = expected_fraction(p, edges)
    q = fraction_quantiles(p, (0.1, 0.5, 0.9), edges)
    dist = np.maximum(lo - ef, 0.0) + np.maximum(ef - hi, 0.0)
    sp = spearman(ef, 0.5 * (lo + hi))
    return {
        "n": int(len(p)),
        "nll": float(interval_nll_np(p, lo, hi, edges).mean()),
        "f_mae": float(dist.mean()),
        "cover80": float(((q[:, 0] <= hi) & (q[:, 2] >= lo)).mean()),
        "median_inside": float(((q[:, 1] >= lo) & (q[:, 1] <= hi)).mean()),
        "spearman": float("nan") if sp is None else float(sp),
        "mean_interval_width_80": float((q[:, 2] - q[:, 0]).mean()),
    }


def metrics_by(probs, rows: list[dict[str, Any]], keys=("source", "group"), edges=None) -> dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    f_lo = np.array([float(r["f_lo"]) for r in rows], dtype=np.float64)
    f_hi = np.array([float(r["f_hi"]) for r in rows], dtype=np.float64)
    out: dict[str, Any] = {"all": interval_metrics(p, f_lo, f_hi, edges)}
    for key in keys:
        buckets: dict[str, list[int]] = collections.defaultdict(list)
        for i, r in enumerate(rows):
            buckets[str(r[key])].append(i)
        for name, idx in sorted(buckets.items()):
            out[f"{key}={name}"] = interval_metrics(p[idx], f_lo[idx], f_hi[idx], edges)
    src_grp: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        src_grp[(str(r["source"]), str(r["group"]))].append(i)
    for (s, g), idx in sorted(src_grp.items()):
        out[f"{s}/{g}"] = interval_metrics(p[idx], f_lo[idx], f_hi[idx], edges)
    return out


def fband(f: float) -> int:
    return int(sum(f > e for e in FBAND_EDGES))


def band_metrics(true_b, pred_b) -> dict[str, Any]:
    t, p = np.asarray(true_b, dtype=int), np.asarray(pred_b, dtype=int)
    out: dict[str, Any] = {
        "n": int(len(t)),
        "exact": float((t == p).mean()) if len(t) else 0.0,
        "within1": float((np.abs(t - p) <= 1).mean()) if len(t) else 0.0,
        "under_call2": float(((t - p) >= 2).mean()) if len(t) else 0.0,
        "qwk": qwk(t, p, num_classes=5),
        "recall": {},
    }
    for b in range(5):
        m = t == b
        out["recall"][FBAND_NAMES[b]] = {"n": int(m.sum()), "recall": float((p[m] == b).mean()) if m.any() else None}
    recs = [v["recall"] for v in out["recall"].values() if v["recall"] is not None]
    out["macro_recall"] = float(np.mean(recs)) if recs else None
    return out


def g2_gates(head: dict[str, Any]) -> dict[str, bool]:
    return submergence_g2_gates(head)


def eval_rows(
    model: SubmergenceNet,
    rows: list[dict[str, Any]],
    device: Any,
    batch: int = 64,
    workers: int = 2,
    *,
    channels: str = "rgb",
    use_geom: bool = False,
    geom_dim: int = 3,
) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader

    from floodwatch.training.common import amp_dtype

    if not rows:
        return np.zeros((0, num_bins()))
    dev = torch.device(device)
    dl = DataLoader(
        SubmergenceDataset(rows, train=False, channels=channels, geom_dim=geom_dim),
        batch_size=batch,
        shuffle=False,
        num_workers=workers,
        pin_memory=(dev.type == "cuda"),
    )
    model.eval()
    probs_l, idx_l = [], []
    dtype = amp_dtype(dev)
    with torch.no_grad():
        for x, g, *_rest, idx, geom in dl:
            geom_in = geom.to(dev, non_blocking=True) if use_geom else None
            with torch.amp.autocast(dev.type, dtype=dtype, enabled=(dev.type == "cuda")):
                logits = model(x.to(dev, non_blocking=True), g.to(dev, non_blocking=True), geom=geom_in)
            probs_l.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            idx_l.append(idx.numpy())
    probs = np.concatenate(probs_l)
    order = np.concatenate(idx_l)
    out = np.zeros_like(probs)
    out[order] = probs
    return out


def load_head(ckpt: Path, device: Any) -> tuple[SubmergenceNet, dict[str, Any]]:
    import torch

    from floodwatch.domain.tables import ObjectTables

    ck = torch.load(Path(ckpt), map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    tbl = ObjectTables.from_json()
    ckpt_groups = tuple(cfg["groups"]) if cfg.get("groups") else tbl.groups
    net = SubmergenceNet(
        num_bins_=int(cfg["num_bins"]) if cfg.get("num_bins") else tbl.num_bins,
        num_groups=int(cfg.get("num_groups", len(ckpt_groups))),
        in_channels=int(cfg.get("in_channels", 3)),
        use_geom=bool(cfg.get("use_geom", False)),
        geom_dim=int(cfg.get("geom_dim", 3)),
        backbone_name=str(cfg.get("backbone_name", "convnext_atto")),
        pretrained_backbone=False,
    ).to(device)
    net.load_state_dict(ck["model"], strict=True)
    return net.eval(), cfg


def main(argv: list[str] | None = None) -> int:
    import torch

    ap = argparse.ArgumentParser(description="Evaluate submergence head on FloodDET test (Gate G2).")
    ap.add_argument("--head", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    paths = get_paths()
    head_path = Path(args.head) if args.head else (paths.models / "submergence.pt")
    data_dir = args.data_dir or str(manifest_path().parent)
    rows = load_manifest(data_dir, sources=["flooddet"], splits=["test"])
    if not rows:
        raise SystemExit("no FloodDET test rows; run `floodwatch data build submergence`")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, cfg = load_head(head_path, dev)
    probs = eval_rows(
        net,
        rows,
        dev,
        args.batch,
        args.workers,
        channels=str(cfg.get("channels", "rgb")),
        use_geom=bool(cfg.get("use_geom", False)),
        geom_dim=int(cfg.get("geom_dim", 3)),
    )
    med = fraction_quantiles(probs, (0.5,))[:, 0]
    pred_b = np.array([fband(f) for f in med])
    true_b = np.array([LEVEL_TO_FBAND[int(r["level_native"])] for r in rows])
    head = band_metrics(true_b, pred_b)
    result = {
        "generated_at": now_iso(),
        "head": str(head_path),
        "n": len(rows),
        "intervals": metrics_by(probs, rows, keys=("group",)),
        "bands": head,
        "gates_g2": g2_gates(head),
    }
    if args.out:
        write_json(Path(args.out), result)
    print(json.dumps({"bands": {k: head[k] for k in ("n", "exact", "within1", "under_call2", "qwk")}, "gates_g2": result["gates_g2"]}, indent=2))
    return 0
