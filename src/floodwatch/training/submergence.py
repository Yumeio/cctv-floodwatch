"""Train v2 SubmergenceNet (timm backbone + RGB/RGBM + geometry + under-call penalty)."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from floodwatch.config.paths import SEED
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso
from floodwatch.datasets.submergence import (
    SOURCES,
    SubmergenceDataset,
    load_manifest,
    manifest_path,
    preload_submergence_cache,
)
from floodwatch.domain.tables import ObjectTables
from floodwatch.evaluation.submergence import (
    LEVEL_TO_FBAND,
    band_metrics,
    eval_rows,
    fband,
    g2_gates,
    metrics_by,
)
from floodwatch.models.submergence import (
    SubmergenceNet,
    export_submergence_onnx,
    fraction_quantiles,
    interval_nll,
)
from floodwatch.training.common import amp_dtype, run_dir, set_seed
from floodwatch.training.common import device as get_device


def parse_spec(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in spec.split(","):
        if part.strip():
            name, _, val = part.partition(":")
            if name.strip() not in SOURCES:
                raise SystemExit(f"unknown source {name!r}; choose from {SOURCES}")
            out[name.strip()] = float(val) if val else 1.0
    return out


def cap_rows(rows: list[dict], n: int, seed: int = SEED) -> list[dict]:
    if not n or len(rows) <= n:
        return rows
    rng = np.random.default_rng(seed)
    return [rows[i] for i in sorted(rng.choice(len(rows), n, replace=False))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train v2 SubmergenceNet.")
    ap.add_argument("--run", default="submergence_v2")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--train", default="flooddet:1,sturm:0.3")
    ap.add_argument(
        "--backbone",
        default="convnext_tiny",
        help="any timm backbone (e.g. convnext_atto, convnext_tiny, repvit_m0_9, mobilenetv4_conv_small.e2400_r224_in1k)",
    )
    ap.add_argument("--channels", default="rgb", choices=["rgb", "rgbm"])
    ap.add_argument("--use-geom", action="store_true")
    ap.add_argument("--geom-dim", type=int, default=3, choices=[3, 5])
    ap.add_argument("--mask-dropout", type=float, default=0.20)
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ordinal", type=float, default=0.2)
    ap.add_argument("--undercall-weight", type=float, default=0.35, help="extra penalty for under-calling deep water")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache-ram", action="store_true", help="preload RGB crops into RAM and augment on GPU")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--balance", default="level", choices=["none", "level", "group_band"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    dev = get_device(args.device)
    rdir = run_dir(args.run)
    data_dir = args.data_dir or str(manifest_path().parent)
    weights = parse_spec(args.train)
    train_sources = tuple(weights)
    tbl = ObjectTables.from_json()
    edges_np = tbl.edges
    edges = torch.tensor(edges_np, dtype=torch.float32, device=dev)

    def _rows(split: str, srcs: tuple[str, ...]) -> list[dict]:
        out = []
        for s in srcs:
            out.extend(cap_rows(load_manifest(data_dir, sources=[s], splits=[split]), args.max_rows))
        return out

    tr, va = _rows("train", train_sources), _rows("val", train_sources)
    if not tr:
        raise SystemExit("no training rows; run `floodwatch data build submergence`")

    sampler = None
    if args.balance == "level":
        for s in train_sources:
            lv = [int(r["level_native"]) for r in tr if r["source"] == s and r.get("level_native", "") != ""]
            if not lv:
                continue
            freq = np.bincount(lv, minlength=max(lv) + 1).astype(float)
            raw = {k: (freq[k] ** -0.5 if freq[k] > 0 else 0.0) for k in range(len(freq))}
            mean_w = float(np.mean([raw[x] for x in lv]))
            for r in tr:
                if r["source"] == s and r.get("level_native", "") != "":
                    r["weight"] = str(weights[s] * raw[int(r["level_native"])] / mean_w)
        weights = {}
    elif args.balance == "group_band":
        # Oversample rare (group, fband) buckets (e.g. twowheel, large, and deep B4 >85cm).
        keys = [(r["group"], fband(0.5 * (float(r["f_lo"]) + float(r["f_hi"])))) for r in tr]
        counts: dict[tuple[str, int], int] = {}
        for k in keys:
            counts[k] = counts.get(k, 0) + 1
        sample_w = [
            float(weights.get(r["source"], float(r.get("weight") or 1.0))) * (counts[k] ** -0.65)
            for r, k in zip(tr, keys)
        ]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(tr), replacement=True)

    in_channels = 4 if args.channels == "rgbm" else 3
    use_ram_cache = bool(args.cache_ram and args.channels == "rgb" and sampler is None)
    tr_cache = va_cache = gpu_train_tf = gpu_eval_tf = None
    dl_tr = None
    if use_ram_cache:
        from torchvision.transforms import v2

        t_load = time.time()
        load_workers = max(4, args.workers)
        tr_cache = preload_submergence_cache(tr, weights=weights, size=224, workers=load_workers, geom_dim=args.geom_dim)
        va_cache = preload_submergence_cache(va, size=224, workers=load_workers, geom_dim=args.geom_dim) if va else None
        gpu_train_tf = v2.Compose(
            [
                v2.RandomHorizontalFlip(0.5),
                v2.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.25, hue=0.04),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        gpu_eval_tf = v2.Compose(
            [
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        print(f"[submergence] cached train={len(tr)} val={len(va)} crops in RAM ({time.time() - t_load:.1f}s)", flush=True)
    else:
        dl_tr = DataLoader(
            SubmergenceDataset(
                tr,
                train=True,
                weights=weights,
                channels=args.channels,
                mask_dropout=args.mask_dropout,
                geom_dim=args.geom_dim,
            ),
            batch_size=args.batch,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=(dev.type == "cuda"),
            persistent_workers=(args.workers > 0),
            prefetch_factor=4 if args.workers > 0 else None,
            drop_last=True,
        )
    model = SubmergenceNet(
        num_bins_=tbl.num_bins,
        num_groups=tbl.num_groups,
        in_channels=in_channels,
        use_geom=args.use_geom,
        geom_dim=args.geom_dim,
        backbone_name=args.backbone,
        pretrained_backbone=True,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    dtype = amp_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dtype == torch.float16))

    def _train_step(
        x: torch.Tensor,
        g: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        w: torch.Tensor,
        geom_in: torch.Tensor | None,
    ) -> float:
        with torch.amp.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
            logits = model(x, g, geom=geom_in)
        loss = interval_nll(
            logits.float(),
            lo,
            hi,
            edges,
            weight=w,
            ordinal_weight=args.ordinal,
            undercall_weight=args.undercall_weight,
        )
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return float(loss.detach())

    def _val_score() -> tuple[float, dict]:
        if va_cache is not None and gpu_eval_tf is not None:
            model.eval()
            probs_l: list[np.ndarray] = []
            with torch.no_grad():
                n_va = len(va)
                for s0 in range(0, n_va, args.batch):
                    s1 = min(n_va, s0 + args.batch)
                    xv = gpu_eval_tf(va_cache["imgs"][s0:s1].to(dev, non_blocking=True))
                    gv = va_cache["groups"][s0:s1].to(dev, non_blocking=True)
                    geom_v = va_cache["geom"][s0:s1].to(dev, non_blocking=True) if args.use_geom else None
                    with torch.amp.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                        logits = model(xv, gv, geom=geom_v)
                    probs_l.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            probs = np.concatenate(probs_l) if probs_l else np.zeros((0, tbl.num_bins))
        else:
            probs = eval_rows(
                model,
                va,
                dev,
                args.batch,
                args.workers,
                channels=args.channels,
                use_geom=args.use_geom,
                geom_dim=args.geom_dim,
            )
        m = metrics_by(probs, va, keys=("source",)) if va else {}
        per_src = [m[f"source={s}"]["nll"] for s in train_sources if f"source={s}" in m and m[f"source={s}"]["n"]]
        return (float(np.mean(per_src)) if per_src else float("inf")), m

    history, best_nll, bad = [], float("inf"), 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        if tr_cache is not None and gpu_train_tf is not None:
            n_tr = len(tr)
            perm = torch.randperm(n_tr)
            n_full = (n_tr // args.batch) * args.batch
            for s0 in range(0, n_full, args.batch):
                idx = perm[s0 : s0 + args.batch]
                xb_u8 = tr_cache["imgs"][idx].to(dev, non_blocking=True)
                # Apply random augmentation per 32-item sub-batch so ColorJitter diversity stays high on GPU.
                xb = torch.cat([gpu_train_tf(xb_u8[k : k + 32]) for k in range(0, xb_u8.shape[0], 32)], dim=0)
                g = tr_cache["groups"][idx].to(dev, non_blocking=True)
                lo = tr_cache["f_lo"][idx].to(dev, non_blocking=True)
                hi = tr_cache["f_hi"][idx].to(dev, non_blocking=True)
                w = tr_cache["weight"][idx].to(dev, non_blocking=True)
                geom_in = tr_cache["geom"][idx].to(dev, non_blocking=True) if args.use_geom else None
                tot += _train_step(xb, g, lo, hi, w, geom_in)
                nb += 1
        else:
            assert dl_tr is not None
            for x, g, lo, hi, w, _s, _i, geom in dl_tr:
                x = x.to(dev, non_blocking=True)
                g = g.to(dev, non_blocking=True)
                lo = lo.to(dev, non_blocking=True)
                hi = hi.to(dev, non_blocking=True)
                w = w.to(dev, non_blocking=True)
                geom_in = geom.to(dev, non_blocking=True) if args.use_geom else None
                tot += _train_step(x, g, lo, hi, w, geom_in)
                nb += 1
        sched.step()
        score, _ = _val_score()
        history.append({"epoch": epoch, "train_loss": tot / max(1, nb), "val_nll": score, "seconds": round(time.time() - t0)})
        print(f"[submergence] epoch {epoch}/{args.epochs} loss={tot/max(1,nb):.4f} val_nll={score:.4f}", flush=True)
        if score < best_nll:
            best_nll, bad = score, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_nll": score,
                    "args": vars(args),
                    "config": {
                        "num_bins": tbl.num_bins,
                        "num_groups": tbl.num_groups,
                        "groups": list(tbl.groups),
                        "edges": edges_np.tolist(),
                        "in_channels": in_channels,
                        "channels": args.channels,
                        "use_geom": bool(args.use_geom),
                        "geom_dim": int(args.geom_dim),
                        "backbone_name": args.backbone,
                        "eval_resize": True,
                        "train": weights or args.train,
                        "seed": args.seed,
                    },
                },
                rdir / "best.pt",
            )
        else:
            bad += 1
            if bad >= args.patience:
                break

    tr_cache = va_cache = None
    ck = torch.load(rdir / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    result = {"generated_at": now_iso(), "args": vars(args), "best_epoch": ck["epoch"], "best_val_nll": ck["val_nll"], "history": history, "val": {}, "test": {}}
    fd_test_rows: list[dict] = []
    fd_test_probs: np.ndarray | None = None
    for split in ("val", "test"):
        for s in SOURCES:
            rows = cap_rows(load_manifest(data_dir, sources=[s], splits=[split]), args.max_rows)
            if not rows:
                continue
            probs = eval_rows(
                model,
                rows,
                dev,
                args.batch,
                args.workers,
                channels=args.channels,
                use_geom=args.use_geom,
                geom_dim=args.geom_dim,
            )
            result[split][s] = metrics_by(probs, rows, keys=("group",))
            if split == "test" and s == "flooddet":
                fd_test_rows, fd_test_probs = rows, probs
    if fd_test_rows and fd_test_probs is not None:
        med = fraction_quantiles(fd_test_probs, (0.5,))[:, 0]
        pred_b = np.array([fband(f) for f in med])
        true_b = np.array([LEVEL_TO_FBAND[int(r["level_native"])] for r in fd_test_rows])
        head_bands = band_metrics(true_b, pred_b)
        result["bands"] = head_bands
        result["gates_g2"] = g2_gates(head_bands)
    if args.export_onnx:
        onnx_p = export_submergence_onnx(model, rdir / "submergence.onnx")
        result["onnx"] = str(onnx_p)
    write_json(rdir / "metrics.json", result)
    print(f"[submergence] wrote {rdir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
