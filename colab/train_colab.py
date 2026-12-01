"""End-to-end Colab training & export orchestrator for FloodWatch v2 (Edge default + Standard).

Runs on Google Colab T4/L4/A100:
1. Builds datasets on local SSD (``FLOODWATCH_DATA``)
2. Trains Stage 1: Multi-task SegFormer Water + Presence (``segformer_b0`` Edge / ``segformer_b2`` Standard)
3. Trains Stage 2: Unified 6-class YOLO11 Detector (``yolo11n`` Edge / ``yolo11m`` Standard)
4. Trains Stage 3: SubmergenceNet v2 (``convnext_atto`` Edge / ``convnext_tiny`` Standard + geometry)
5. Packages weights + ONNX exports to ``--out-models`` and generates ``manifest.json`` with SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from floodwatch.core.io import sha256_file, write_json
from floodwatch.core.time import now_iso

PROFILES: dict[str, dict[str, object]] = {
    "edge": {
        "water_arch": "segformer_b0",
        "water_imgsz": 384,
        "water_batch": 16,
        "detector_model": "yolo11n.pt",
        "det_imgsz": 512,
        "det_batch": 32,
        "sub_backbone": "convnext_atto",
        "sub_batch": 64,
        "channels": "rgb",
    },
    "standard": {
        "water_arch": "segformer_b2",
        "water_imgsz": 512,
        "water_batch": 8,
        "detector_model": "yolo11m.pt",
        "det_imgsz": 640,
        "det_batch": 16,
        "sub_backbone": "convnext_tiny",
        "sub_batch": 32,
        "channels": "rgb",
    },
}


def resolve_profile_args(args: argparse.Namespace) -> dict[str, object]:
    """Merge selected profile defaults with any explicit CLI overrides."""
    base = dict(PROFILES[args.profile])
    overrides = {
        "water_arch": args.water_arch,
        "water_imgsz": args.water_imgsz,
        "water_batch": args.water_batch,
        "detector_model": args.detector_model,
        "det_imgsz": args.det_imgsz,
        "det_batch": args.det_batch,
        "sub_backbone": args.sub_backbone,
        "sub_batch": args.sub_batch,
        "channels": args.channels,
    }
    for key, val in overrides.items():
        if val is not None:
            base[key] = val
    return base


def _run(cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def _copy_if_file(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    shutil.copy2(src, dst)
    return True


def package_models(runs_dir: Path, out_models: Path, *, profile: str = "edge") -> None:
    out_models.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}

    wp = runs_dir / "water_presence_v2" / "best.pt"
    if wp.is_file():
        dst = out_models / "water_presence.pt"
        shutil.copy2(wp, dst)
        entry = {
            "file": dst.name,
            "kind": "segformer_multitask",
            "profile": profile,
            "role": f"v2 ({profile}) multi-task SegFormer water segmentation + presence",
            "sha256": sha256_file(dst),
        }
        wp_onnx = runs_dir / "water_presence_v2" / "water_presence.onnx"
        if _copy_if_file(wp_onnx, out_models / "water_presence.onnx"):
            entry["onnx"] = "water_presence.onnx"
        entries["water_presence"] = entry

    det = runs_dir / "detector_v2" / "weights" / "best.pt"
    if det.is_file():
        dst = out_models / "detector.pt"
        shutil.copy2(det, dst)
        entry = {
            "file": dst.name,
            "kind": "yolo_det",
            "profile": profile,
            "role": f"v2 ({profile}) unified 6-class YOLO11 detector (person/bicycle/motorcycle/car/bus/truck)",
            "sha256": sha256_file(dst),
        }
        det_onnx = runs_dir / "detector_v2" / "weights" / "best.onnx"
        if _copy_if_file(det_onnx, out_models / "detector.onnx"):
            entry["onnx"] = "detector.onnx"
        entries["detector"] = entry

    sub = runs_dir / "submergence_v2" / "best.pt"
    if sub.is_file():
        dst = out_models / "submergence.pt"
        shutil.copy2(sub, dst)
        entry = {
            "file": dst.name,
            "kind": "torch_submergence",
            "profile": profile,
            "role": f"v2 ({profile}) SubmergenceNet (RGB/RGBM + geometry)",
            "sha256": sha256_file(dst),
        }
        sub_onnx = runs_dir / "submergence_v2" / "submergence.onnx"
        if _copy_if_file(sub_onnx, out_models / "submergence.onnx"):
            entry["onnx"] = "submergence.onnx"
        entries["submergence"] = entry

    write_json(
        out_models / "manifest.json",
        {"version": 2, "profile": profile, "generated_at": now_iso(), "models": entries},
    )
    print(f"[colab] packaged {len(entries)} model(s) ({profile}) -> {out_models / 'manifest.json'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FloodWatch Colab v2 training orchestrator (Edge default).")
    ap.add_argument("--profile", default="edge", choices=["edge", "standard"], help="edge (Jetson/camera) or standard")
    ap.add_argument("--stage", default="all", choices=["all", "data", "water", "detector", "submergence", "package"])
    ap.add_argument("--data-dir", default="/content/floodwatch_data")
    ap.add_argument("--runs-dir", default="/content/drive/MyDrive/floodwatch/runs")
    ap.add_argument("--out-models", default="/content/drive/MyDrive/floodwatch/models_v2")
    ap.add_argument("--water-arch", default=None, choices=["segformer_b0", "segformer_b1", "segformer_b2"])
    ap.add_argument("--water-imgsz", type=int, default=None)
    ap.add_argument("--water-batch", type=int, default=None)
    ap.add_argument("--detector-model", default=None, help="e.g. yolo11n.pt (edge), yolo11s.pt, yolo11m.pt")
    ap.add_argument("--det-imgsz", type=int, default=None)
    ap.add_argument("--det-batch", type=int, default=None)
    ap.add_argument(
        "--sub-backbone",
        default=None,
        choices=["convnext_atto", "convnext_femto", "convnext_tiny", "convnext_small", "mobilenetv3_large_100", "yolo_cls"],
    )
    ap.add_argument("--sub-batch", type=int, default=None)
    ap.add_argument("--channels", default=None, choices=["rgb", "rgbm"])
    ap.add_argument("--epochs-water", type=int, default=30)
    ap.add_argument("--epochs-det", type=int, default=50)
    ap.add_argument("--epochs-sub", type=int, default=15)
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (defaults to min(4, cpu_count))")
    ap.add_argument("--pseudo-label-coco", action="store_true", help="add motorcycle/truck COCO pseudo-labels when building detector")
    ap.add_argument("--coco-model", default=None, help="COCO YOLO weights for detector pseudo-labeling (default yolo11m.pt)")
    ap.add_argument("--det-cache", default="false", choices=["false", "ram", "disk"], help="YOLO detector dataset cache")
    ap.add_argument("--sub-cache-ram", action="store_true", help="preload submergence RGB crops into RAM for GPU aug")
    ap.add_argument("--sub-lr", type=float, default=None, help="override submergence learning rate")
    ap.add_argument("--sub-undercall-weight", type=float, default=0.35, help="under-call penalty for deep water")
    ap.add_argument("--no-onnx", action="store_true", help="skip ONNX exports")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = resolve_profile_args(args)
    export_onnx = not args.no_onnx

    env = dict(os.environ)
    env["FLOODWATCH_DATA"] = args.data_dir
    env["FLOODWATCH_RUNS"] = args.runs_dir
    py = sys.executable
    workers = str(args.workers if args.workers is not None else min(4, max(2, os.cpu_count() or 2)))

    print(f"[colab] profile={args.profile} workers={workers} config={cfg}", flush=True)

    if args.stage in ("all", "data"):
        _run([py, "-m", "floodwatch", "data", "build", "water"], env)
        det_build = [py, "-m", "floodwatch", "data", "build", "detector"]
        if args.pseudo_label_coco:
            det_build.append("--pseudo-label-coco")
            if args.coco_model:
                det_build.extend(["--coco-model", args.coco_model])
        _run(det_build, env)
        _run([py, "-m", "floodwatch", "data", "build", "submergence"], env)

    if args.stage in ("all", "water"):
        cmd = [
            py, "-m", "floodwatch", "train", "water",
            "--arch", str(cfg["water_arch"]),
            "--imgsz", str(cfg["water_imgsz"]),
            "--batch", str(cfg["water_batch"]),
            "--workers", workers,
            "--run", "water_presence_v2",
            "--epochs", str(args.epochs_water),
        ]
        if export_onnx:
            cmd.append("--export-onnx")
        _run(cmd, env)

    if args.stage in ("all", "detector"):
        cmd = [
            py, "-m", "floodwatch", "train", "detector",
            "--dataset", "detector",
            "--model", str(cfg["detector_model"]),
            "--imgsz", str(cfg["det_imgsz"]),
            "--batch", str(cfg["det_batch"]),
            "--workers", workers,
            "--cache", str(args.det_cache),
            "--run", "detector_v2",
            "--epochs", str(args.epochs_det),
        ]
        if export_onnx:
            cmd.append("--export-onnx")
        _run(cmd, env)

    if args.stage in ("all", "submergence"):
        cmd = [
            py, "-m", "floodwatch", "train", "submergence",
            "--backbone", str(cfg["sub_backbone"]),
            "--channels", str(cfg["channels"]),
            "--batch", str(cfg["sub_batch"]),
            "--workers", workers,
            "--use-geom",
            "--balance", "level",
            "--undercall-weight", str(args.sub_undercall_weight),
            "--run", "submergence_v2",
            "--epochs", str(args.epochs_sub),
        ]
        if args.sub_lr is not None:
            cmd.extend(["--lr", str(args.sub_lr)])
        if args.sub_cache_ram:
            cmd.append("--cache-ram")
        if export_onnx:
            cmd.append("--export-onnx")
        _run(cmd, env)

    if args.stage in ("all", "package"):
        package_models(Path(args.runs_dir), Path(args.out_models), profile=args.profile)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
