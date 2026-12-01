"""Train standalone YOLO-cls flood presence classifier."""

from __future__ import annotations

import argparse
import json

from floodwatch.config.models import pretrained_cls_weights
from floodwatch.config.paths import SEED, get_paths
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso
from floodwatch.training.common import best_weights, run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train YOLO flood presence classifier.")
    ap.add_argument("--run", default="presence")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--model", default=str(pretrained_cls_weights()))
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    paths = get_paths()
    data = paths.processed / "presence"
    rdir = run_dir(args.run)

    from ultralytics import YOLO

    if args.resume:
        model = YOLO(str(rdir / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=str(data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            patience=args.patience,
            project=str(paths.runs),
            name=args.run,
            exist_ok=True,
            amp=True,
            optimizer="auto",
            cos_lr=True,
            plots=True,
            seed=SEED,
            device=args.device,
            dropout=0.1,
        )

    best = best_weights(rdir, yolo=True)
    model = YOLO(str(best))
    out = {"run": args.run, "generated_at": now_iso(), "config": vars(args), "best_weights": str(best)}
    for split in ("val", "test"):
        m = model.val(data=str(data), split=split, imgsz=args.imgsz, batch=args.batch, plots=True, project=str(rdir), name=f"eval_{split}", exist_ok=True, verbose=False)
        out[split] = {"top1": float(m.top1), "top5": float(m.top5), "fitness": float(m.fitness)}
    write_json(rdir / "metrics.json", out)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
