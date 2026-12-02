"""Latency, FPS, early-exit, and accuracy benchmark for FloodWatch v2 across PyTorch, ONNX, and TensorRT."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from floodwatch.config.paths import get_paths
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso
from floodwatch.models.registry import ModelRegistry
from floodwatch.runtime import flood_rule
from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.fusion import load_config
from floodwatch.runtime.overlay import annotate, save_annotated_image
from floodwatch.runtime.stages import build_registry, load_stages


def select_batch_50(raw: Path) -> list[tuple[str, Path]]:
    pos = [
        raw / "FloodDET/test/Flood_1479.jpg",
        raw / "FloodDET/test/Flood_6934.jpg",
        raw / "FloodDET/test/Flood_488.jpg",
        raw / "FloodDET/test/Flood_643.jpg",
    ]
    fd_more = [x for x in sorted((raw / "FloodDET/test").glob("Flood_*.jpg")) if x not in pos][:11]
    pos.extend(fd_more)
    saz = [raw / "UrbanFloodImageDataset/Sazara/image/image_11.jpg"]
    saz.extend([x for x in sorted((raw / "UrbanFloodImageDataset/Sazara/image").glob("*.jpg")) if x not in saz][:4])
    pos.extend(saz)
    pos.extend(sorted((raw / "AlleyFloodNet/flood_test_/flooded").glob("*.jpg"))[:5])

    neg = sorted((raw / "AlleyFloodNet/flood_test_/non_flooded").glob("*.jpg"))[:20]
    neg.extend(sorted((raw / "STURM-FloodDepth/flooded_cars/upscaled_images/Level0").glob("*.jpg"))[:5])
    return [("pos", x) for x in pos[:25] if x.is_file()] + [("neg", x) for x in neg[:25] if x.is_file()]


def _sync_cuda(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def run_profile(
    label: str,
    models_root: Path,
    runtime_backend: str,
    device: str,
    images: list[tuple[str, Image.Image, str]],
    *,
    warmup: int = 3,
    out_jsonl: Path | None = None,
    annotate_dir: Path | None = None,
    early_exit: bool | None = None,
) -> dict[str, Any]:
    paths = get_paths()
    cfg = load_config()
    reg = ModelRegistry(root=models_root)
    t_load0 = time.perf_counter()
    stages = load_stages(device=device, cfg=cfg, registry=reg, paths=paths, runtime_backend=runtime_backend)
    rule = flood_rule.load_rule(flood_rule.default_rule_path(stages.versions, paths.configs))
    analyzer = FloodAnalyzer(
        stages.scene,
        stages.detector,
        stages.head,
        fusion_cfg=cfg,
        rule=rule,
        versions=stages.versions,
        early_exit=early_exit,
    )
    _sync_cuda(device)
    load_s = time.perf_counter() - t_load0

    for _, im, nm in images[: max(0, warmup)]:
        analyzer.analyze(im, name=nm)
    _sync_cuda(device)

    lat_total: list[float] = []
    lat_scene: list[float] = []
    lat_det: list[float] = []
    lat_head: list[float] = []
    pos_ok = pos_tot = neg_ok = neg_tot = with_depth = early_exits = 0
    recs: list[dict[str, Any]] = []

    if annotate_dir is not None:
        annotate_dir.mkdir(parents=True, exist_ok=True)

    t_run0 = time.perf_counter()
    for idx, (gt, im, nm) in enumerate(images, 1):
        t0 = time.perf_counter()
        res = analyzer.analyze(im, name=nm)
        _sync_cuda(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lat_total.append(dt_ms)
        lat_scene.append(float(res.timings.get("scene_ms", 0.0)))
        lat_det.append(float(res.timings.get("detector_ms", 0.0)))
        lat_head.append(float(res.timings.get("head_ms", 0.0)))
        early_exits += int(res.early_exit)

        if annotate_dir is not None:
            vis = annotate(im, res.record, res.water_mask)
            save_annotated_image(annotate_dir / f"{idx:02d}_{gt}_{Path(nm).stem}_annotated.jpg", vis)

        rec = dict(res.record)
        rec["ground_truth"] = gt
        recs.append(rec)
        flooded = bool(rec["flood"]["is_flooded"])
        if gt == "pos":
            pos_tot += 1
            pos_ok += int(flooded)
            with_depth += int(rec.get("depth") is not None)
        else:
            neg_tot += 1
            neg_ok += int(not flooded)
    wall_s = time.perf_counter() - t_run0

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(out_jsonl, "w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    mean_ms = float(np.mean(lat_total))
    return {
        "profile": label,
        "models_root": str(models_root),
        "runtime_backend": runtime_backend,
        "device": device,
        "images": len(images),
        "load_s": round(load_s, 3),
        "wall_s": round(wall_s, 3),
        "fps": round(len(images) / max(wall_s, 1e-9), 2),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(lat_total, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_total, 95)), 2),
        "scene_ms": round(float(np.mean(lat_scene)), 2),
        "detector_ms": round(float(np.mean(lat_det)), 2),
        "head_ms": round(float(np.mean(lat_head)), 2),
        "early_exits": early_exits,
        "early_exit_rate": round(early_exits / max(len(images), 1), 4),
        "pos_ok": pos_ok,
        "pos_total": pos_tot,
        "neg_ok": neg_ok,
        "neg_total": neg_tot,
        "with_depth": with_depth,
        "accuracy": round((pos_ok + neg_ok) / max(pos_tot + neg_tot, 1), 4),
    }


def format_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Profile | Device | FPS | Mean (ms) | P50 (ms) | P95 (ms) | Scene | Det | Head | EarlyExit | Acc | POS | NEG |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['profile']} | {r['device']} | {r['fps']:.2f} | {r['mean_ms']:.1f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} "
            f"| {r['scene_ms']:.1f} | {r['detector_ms']:.1f} | {r['head_ms']:.1f} "
            f"| {r['early_exits']}/{r['images']} "
            f"| {r['accuracy']:.2%} | {r['pos_ok']}/{r['pos_total']} | {r['neg_ok']}/{r['neg_total']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import torch

    ap = argparse.ArgumentParser(description="Benchmark FloodWatch v2 speed, early-exit, & accuracy across PyTorch/ONNX/TRT.")
    ap.add_argument("--models-dir", default=None, help="override v2 models directory")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-dir", default=None, help="optional directory to dump per-profile JSONL predictions")
    ap.add_argument("--annotate-dir", default=None, help="optional directory to save annotated benchmark JPEGs")
    ap.add_argument("--no-early-exit", action="store_true", help="disable dry-frame early-exit gating")
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args(argv)

    paths = get_paths()
    pairs = select_batch_50(paths.raw)
    if not pairs:
        raise SystemExit(f"no benchmark images found under {paths.raw}")

    loaded: list[tuple[str, Image.Image, str]] = []
    for gt, fp in pairs:
        with Image.open(fp) as im:
            loaded.append((gt, im.convert("RGB"), fp.name))

    v2_root = build_registry(args.models_dir, paths=paths).root
    configs: list[tuple[str, Path, str, str]] = []
    if (v2_root / "water_presence.pt").is_file():
        configs.append(("v2_pytorch_cpu", v2_root, "pytorch", "cpu"))
    if (v2_root / "water_presence.onnx").is_file():
        configs.append(("v2_onnx_cpu", v2_root, "onnx", "cpu"))

    if not args.cpu_only and torch.cuda.is_available():
        if (v2_root / "water_presence.pt").is_file():
            configs.append(("v2_pytorch_cuda", v2_root, "pytorch", "cuda:0"))
        if (v2_root / "water_presence.onnx").is_file():
            configs.append(("v2_onnx_cuda", v2_root, "onnx", "cuda:0"))
        if (v2_root / "water_presence_fp16.engine").is_file() or (v2_root / "water_presence.onnx").is_file():
            try:
                import tensorrt  # noqa: F401

                configs.append(("v2_trt_fp16", v2_root, "trt", "cuda:0"))
            except ImportError:
                pass

    results = []
    ee_override = False if args.no_early_exit else None
    for label, root, rt, dev in configs:
        out_jsonl = (Path(args.out_dir) / f"{label}.jsonl") if args.out_dir else None
        ann_dir = (Path(args.annotate_dir) / label) if args.annotate_dir else None
        results.append(
            run_profile(
                label,
                root,
                rt,
                dev,
                loaded,
                warmup=args.warmup,
                out_jsonl=out_jsonl,
                annotate_dir=ann_dir,
                early_exit=ee_override,
            )
        )

    payload = {
        "generated_at": now_iso(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "early_exit": not args.no_early_exit,
        "results": results,
    }
    if args.out:
        write_json(Path(args.out), payload)
    print(format_table(results))
    return 0
