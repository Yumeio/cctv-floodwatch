"""Train v2 multi-task SegFormer water segmentation + flood presence model."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from floodwatch.config.gates import water_gates
from floodwatch.config.paths import SEED, get_paths
from floodwatch.core.io import write_json
from floodwatch.core.stats import binary_prf
from floodwatch.core.time import now_iso
from floodwatch.datasets.water_seg import WaterPresenceDataset, load_water_manifest
from floodwatch.models.water_seg import (
    DEFAULT_SEGFORMER_ID,
    WaterPresenceNet,
    export_water_presence_onnx,
    water_presence_loss,
)
from floodwatch.training.common import amp_dtype, run_dir, set_seed
from floodwatch.training.common import device as get_device


def _eval_multitask(model: WaterPresenceNet, loader: DataLoader, dev: torch.device) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    y_true_p: list[int] = []
    y_pred_p: list[int] = []
    with torch.no_grad():
        for x, mask_t, pres_t, has_mask, has_presence, _src in loader:
            x = x.to(dev, non_blocking=True)
            with torch.amp.autocast(dev.type, dtype=amp_dtype(dev), enabled=dev.type == "cuda"):
                wl, pl = model(x)
            pred_m = (torch.sigmoid(wl[:, 0]) >= 0.5).cpu().numpy()
            gt_m = (mask_t[:, 0].numpy() > 0.5)
            hm = has_mask.numpy().astype(bool)
            if hm.any():
                pm, gm = pred_m[hm], gt_m[hm]
                tp += int(np.logical_and(pm, gm).sum())
                fp += int(np.logical_and(pm, ~gm).sum())
                fn += int(np.logical_and(~pm, gm).sum())
                tn += int(np.logical_and(~pm, ~gm).sum())
            hp = has_presence.numpy().astype(bool)
            if hp.any():
                pp = (torch.sigmoid(pl) >= 0.5).cpu().numpy().astype(int)[hp]
                y_pred_p.extend(pp.tolist())
                y_true_p.extend(pres_t.numpy().astype(int)[hp].tolist())
    water_iou = tp / max(tp + fp + fn, 1)
    prf = binary_prf(y_true_p, y_pred_p) if y_true_p else {}
    return {
        "water_iou": float(water_iou),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "presence": prf,
    }


def _train_segformer(args) -> int:
    set_seed(args.seed)
    dev = get_device(args.device)
    rdir = run_dir(args.run)
    data_dir = get_paths().processed / args.dataset
    tr_rows = load_water_manifest(data_dir, split="train")
    va_rows = load_water_manifest(data_dir, split="val")
    te_rows = load_water_manifest(data_dir, split="test")
    if not tr_rows:
        raise SystemExit(f"no training rows in {data_dir}; run `floodwatch data build water`")

    size = (args.imgsz, args.imgsz)
    arch_to_id = {
        "segformer_b0": "nvidia/mit-b0",
        "segformer_b1": "nvidia/mit-b1",
        "segformer_b2": DEFAULT_SEGFORMER_ID,
    }
    pretrained_id = args.pretrained_id or arch_to_id.get(args.arch, DEFAULT_SEGFORMER_ID)
    dl_tr = DataLoader(WaterPresenceDataset(tr_rows, size=size, train=True), batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    dl_va = DataLoader(WaterPresenceDataset(va_rows, size=size, train=False), batch_size=args.batch, shuffle=False, num_workers=args.workers)
    dl_te = DataLoader(WaterPresenceDataset(te_rows, size=size, train=False), batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = WaterPresenceNet(pretrained_id=pretrained_id, pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    dtype = amp_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dtype == torch.float16))

    best_iou = -1.0
    bad = 0
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        nb = 0
        for x, mask_t, pres_t, has_mask, has_presence, _src in dl_tr:
            x = x.to(dev, non_blocking=True)
            mask_t = mask_t.to(dev, non_blocking=True)
            pres_t = pres_t.to(dev, non_blocking=True)
            has_mask = has_mask.to(dev, non_blocking=True)
            has_presence = has_presence.to(dev, non_blocking=True)
            with torch.amp.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                wl, pl = model(x)
                loss, _ = water_presence_loss(
                    wl.float(),
                    pl.float(),
                    mask_t,
                    pres_t,
                    has_mask=has_mask,
                    has_presence=has_presence,
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.detach())
            nb += 1
        sched.step()
        val_m = _eval_multitask(model, dl_va, dev)
        score = val_m["water_iou"]
        history.append({"epoch": epoch, "train_loss": tot_loss / max(1, nb), "val_iou": score, "seconds": round(time.time() - t0)})
        print(f"[water-v2] epoch {epoch}/{args.epochs} loss={tot_loss/max(1,nb):.4f} val_iou={score:.4f}", flush=True)
        if score > best_iou:
            best_iou = score
            bad = 0
            sf_cfg = None
            enc_model = getattr(model.encoder, "model", None)
            if enc_model is not None and hasattr(enc_model, "config"):
                sf_cfg = enc_model.config.to_dict()
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_iou": score,
                    "config": {
                        "arch": args.arch,
                        "pretrained_id": pretrained_id,
                        "segformer_config": sf_cfg,
                        "input_size": list(size),
                        "model_name": f"{args.run}_{args.arch}",
                    },
                },
                rdir / "best.pt",
            )
        else:
            bad += 1
            if bad >= args.patience:
                break

    ck = torch.load(rdir / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    test_m = _eval_multitask(model, dl_te, dev)
    result = {
        "run": args.run,
        "generated_at": now_iso(),
        "best_epoch": ck["epoch"],
        "val_iou": ck["val_iou"],
        "test": test_m,
        "gates": water_gates(test_m),
        "history": history,
    }
    if args.export_onnx:
        onnx_p = export_water_presence_onnx(
            model,
            rdir / "water_presence.onnx",
            input_size=size,
            static_batch=bool(args.static_onnx),
        )
        result["onnx"] = str(onnx_p)
    write_json(rdir / "metrics.json", result)
    print(json.dumps({"val_iou": result["val_iou"], "test_iou": test_m["water_iou"], "gates": result["gates"]}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train v2 multi-task SegFormer water segmentation + presence.")
    ap.add_argument("--arch", choices=["segformer_b0", "segformer_b1", "segformer_b2"], default="segformer_b2")
    ap.add_argument("--run", default="water_presence_v2")
    ap.add_argument("--dataset", default="water_seg")
    ap.add_argument("--pretrained-id", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--static-onnx", action="store_true", help="export static batch=1 ONNX for TensorRT/NPU")
    args = ap.parse_args(argv)
    return _train_segformer(args)


if __name__ == "__main__":
    raise SystemExit(main())
