"""End-to-end Colab training & export orchestrator for FloodWatch v1 (Edge default + Standard).

Runs on Google Colab T4/L4/A100:
1. Builds datasets on local SSD (``FLOODWATCH_DATA``)
2. Trains Stage 1: Multi-task SegFormer Water + Presence (``segformer_b0`` Edge / ``segformer_b2`` Standard)
3. Trains Stage 2: Unified 6-class / 13-class YOLO11 Detector (``yolo11n`` Edge / ``yolo11m`` Standard)
4. Trains Stage 3: SubmergenceNet v1 (``convnext_atto`` Edge / ``convnext_tiny`` Standard + geometry)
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
        "channels": "rgbm",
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
        "channels": "rgbm",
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


def _pick_first_file(candidates: list[Path]) -> Path | None:
    return next((p for p in candidates if p.is_file()), None)


def package_models(
    runs_dir: Path,
    out_models: Path,
    *,
    profile: str = "edge",
    extended_13class: bool = False,
) -> None:
    out_models.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}

    wp = _pick_first_file([runs_dir / "water_presence_v1" / "best.pt", runs_dir / "water_presence_v2" / "best.pt"])
    if wp is not None:
        dst = out_models / "water_presence.pt"
        shutil.copy2(wp, dst)
        entry = {
            "file": dst.name,
            "kind": "segformer_multitask",
            "profile": profile,
            "role": f"v1 ({profile}) multi-task SegFormer water segmentation + presence",
            "sha256": sha256_file(dst),
        }
        wp_onnx = wp.parent / "water_presence.onnx"
        if _copy_if_file(wp_onnx, out_models / "water_presence.onnx"):
            entry["onnx"] = "water_presence.onnx"
        entries["water_presence"] = entry

    det = _pick_first_file([runs_dir / "detector_v1" / "weights" / "best.pt", runs_dir / "detector_v2" / "weights" / "best.pt"])
    if det is not None:
        dst = out_models / "detector.pt"
        shutil.copy2(det, dst)
        det_role = (
            f"v1 ({profile}) unified 13-class YOLO11 detector (8 dynamic + 5 static vertical-ref classes)"
            if extended_13class
            else f"v1 ({profile}) unified 6-class YOLO11 detector (person/bicycle/motorcycle/car/bus/truck)"
        )
        entry = {
            "file": dst.name,
            "kind": "yolo_det",
            "profile": profile,
            "role": det_role,
            "sha256": sha256_file(dst),
        }
        det_onnx = det.parent / "best.onnx"
        if _copy_if_file(det_onnx, out_models / "detector.onnx"):
            entry["onnx"] = "detector.onnx"
        entries["detector"] = entry

    sub = _pick_first_file([runs_dir / "submergence_v1" / "best.pt", runs_dir / "submergence_v2" / "best.pt"])
    if sub is not None:
        dst = out_models / "submergence.pt"
        shutil.copy2(sub, dst)
        entry = {
            "file": dst.name,
            "kind": "torch_submergence",
            "profile": profile,
            "role": f"v1 ({profile}) SubmergenceNet (RGB/RGBM + geometry)",
            "sha256": sha256_file(dst),
        }
        sub_onnx = sub.parent / "submergence.onnx"
        if _copy_if_file(sub_onnx, out_models / "submergence.onnx"):
            entry["onnx"] = "submergence.onnx"
        entries["submergence"] = entry

    write_json(
        out_models / "manifest.json",
        {"version": 1, "profile": profile, "generated_at": now_iso(), "models": entries},
    )
    print(f"[colab] packaged {len(entries)} model(s) ({profile}) -> {out_models / 'manifest.json'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FloodWatch Colab v1 staged training orchestrator (Edge default).")
    ap.add_argument("--profile", default="edge", choices=["edge", "standard"], help="edge (Jetson/camera) or standard")
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "data", "gates", "water", "detector", "submergence", "package"],
    )
    ap.add_argument("--data-dir", default="/content/floodwatch_data")
    ap.add_argument("--runs-dir", default="/content/drive/MyDrive/floodwatch/runs")
    ap.add_argument("--out-models", default="/content/drive/MyDrive/floodwatch/models_v1")
    ap.add_argument("--water-arch", default=None, choices=["segformer_b0", "segformer_b1", "segformer_b2"])
    ap.add_argument("--water-imgsz", type=int, default=None)
    ap.add_argument("--water-batch", type=int, default=None)
    ap.add_argument("--detector-model", default=None, help="e.g. yolo11n.pt (edge), yolo11s.pt, yolo11m.pt")
    ap.add_argument("--det-imgsz", type=int, default=None)
    ap.add_argument("--det-batch", type=int, default=None)
    ap.add_argument("--extended-13class", action="store_true", help="build/train 13-class v1 detector (8 dynamic + 5 static)")
    ap.add_argument("--teacher-det", default=None, help="COCO teacher weights for detector pseudo-labeling (e.g. yolo11x.pt)")
    ap.add_argument("--open-vocab-det", default=None, help="optional YOLO-World weights for non-COCO classes")
    ap.add_argument("--extra-hard-neg-dir", default=None, help="optional dry rainy/night hard-negatives folder for water_seg")
    ap.add_argument("--extra-pos-dir", default=None, help="optional folder with images/ & masks/ shallow/reflective water pairs")
    ap.add_argument("--extra-yolo-dir", action="append", default=[], help="optional external YOLO dataset dir(s) for detector")
    ap.add_argument("--street-focus", action="store_true", help="upweight street-flood & extra_water samples over ADE20K/river")
    ap.add_argument(
        "--detach-seg-for-presence",
        action="store_true",
        help="v1: stop presence_head gradients from suppressing pixel segmentation features on shallow water",
    )
    ap.add_argument(
        "--reflective-prob",
        type=float,
        default=0.35,
        help="v1: synthetic sky-reflective shallow water augmentation probability for water_seg training",
    )
    ap.add_argument("--water-init-weights", default=None, help="optional checkpoint to warm-start water_presence training")
    ap.add_argument("--rare-oversample", action="store_true", help="oversample rare classes when training YOLO11 detector")
    ap.add_argument("--det-copy-paste", type=float, default=0.0, help="YOLO copy_paste augmentation probability")
    ap.add_argument(
        "--sub-backbone",
        default=None,
        help="e.g. convnext_atto, convnext_tiny, repvit_m0_9, mobilenetv4_conv_small.e2400_r224_in1k",
    )
    ap.add_argument("--sub-batch", type=int, default=None)
    ap.add_argument("--channels", default=None, choices=["rgb", "rgbm"])
    ap.add_argument("--geom-dim", type=int, default=5, choices=[3, 5])
    ap.add_argument("--sub-balance", default="group_band", choices=["none", "level", "group_band"])
    ap.add_argument("--water-teacher", default=None, help="override Model 1 weights used to generate RGBM masks for submergence")
    ap.add_argument("--epochs-water", type=int, default=30)
    ap.add_argument("--epochs-det", type=int, default=50)
    ap.add_argument("--epochs-sub", type=int, default=15)
    ap.add_argument("--static-onnx", action="store_true", help="export static batch=1 ONNX for water_presence")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (defaults to min(4, cpu_count))")
    ap.add_argument("--pseudo-label-coco", action="store_true", default=True, help="add COCO pseudo-labels when building detector")
    ap.add_argument("--no-pseudo-label-coco", dest="pseudo_label_coco", action="store_false")
    ap.add_argument("--coco-model", default=None, help="alias for --teacher-det (COCO YOLO weights)")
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

    det_dataset = "detector_v21" if args.extended_13class else "detector"

    if args.stage in ("all", "data"):
        w_build = [py, "-m", "floodwatch", "data", "build", "water"]
        if args.extra_hard_neg_dir:
            w_build.extend(["--extra-hard-neg-dir", args.extra_hard_neg_dir])
        if args.extra_pos_dir:
            w_build.extend(["--extra-pos-dir", args.extra_pos_dir])
        _run(w_build, env)

        d_build = [py, "-m", "floodwatch", "data", "build", "detector"]
        if args.pseudo_label_coco:
            d_build.append("--pseudo-label-coco")
        else:
            d_build.append("--no-pseudo-label-coco")
        if args.extended_13class:
            d_build.append("--extended-13class")
        teacher_w = args.teacher_det or args.coco_model
        if teacher_w:
            d_build.extend(["--teacher-model", teacher_w])
        if args.open_vocab_det:
            d_build.extend(["--open-vocab-model", args.open_vocab_det])
        for ext_d in args.extra_yolo_dir:
            d_build.extend(["--extra-yolo-dir", ext_d])
        _run(d_build, env)

        if args.stage == "data":
            s_build = [py, "-m", "floodwatch", "data", "build", "submergence"]
            if args.water_teacher:
                s_build.extend(["--water-teacher", args.water_teacher])
            _run(s_build, env)

    if args.stage in ("all", "water"):
        cmd = [
            py, "-m", "floodwatch", "train", "water",
            "--arch", str(cfg["water_arch"]),
            "--imgsz", str(cfg["water_imgsz"]),
            "--batch", str(cfg["water_batch"]),
            "--workers", workers,
            "--run", "water_presence_v1",
            "--epochs", str(args.epochs_water),
            "--reflective-prob", str(args.reflective_prob),
        ]
        if args.street_focus:
            cmd.append("--street-focus")
        if args.detach_seg_for_presence:
            cmd.append("--detach-seg-for-presence")
        if args.water_init_weights:
            cmd.extend(["--init-weights", args.water_init_weights])
        if export_onnx:
            cmd.append("--export-onnx")
        if args.static_onnx:
            cmd.append("--static-onnx")
        _run(cmd, env)

    if args.stage in ("all", "detector"):
        cmd = [
            py, "-m", "floodwatch", "train", "detector",
            "--dataset", det_dataset,
            "--model", str(cfg["detector_model"]),
            "--imgsz", str(cfg["det_imgsz"]),
            "--batch", str(cfg["det_batch"]),
            "--workers", workers,
            "--cache", str(args.det_cache),
            "--run", "detector_v1",
            "--epochs", str(args.epochs_det),
        ]
        if args.rare_oversample:
            cmd.append("--rare-oversample")
        if args.det_copy_paste > 0.0:
            cmd.extend(["--copy-paste", str(args.det_copy_paste)])
        if export_onnx:
            cmd.append("--export-onnx")
        _run(cmd, env)

    if args.stage in ("all", "submergence"):
        # Staged dependency: build submergence RGBM crops using trained Model 1 water teacher when available.
        teacher_p = Path(args.water_teacher) if args.water_teacher else (Path(args.runs_dir) / "water_presence_v1" / "best.pt")
        if args.stage == "all":
            s_build = [py, "-m", "floodwatch", "data", "build", "submergence"]
            if teacher_p.is_file():
                s_build.extend(["--water-teacher", str(teacher_p)])
            _run(s_build, env)
        cmd = [
            py, "-m", "floodwatch", "train", "submergence",
            "--backbone", str(cfg["sub_backbone"]),
            "--channels", str(cfg["channels"]),
            "--batch", str(cfg["sub_batch"]),
            "--workers", workers,
            "--use-geom",
            "--geom-dim", str(args.geom_dim),
            "--balance", str(args.sub_balance),
            "--undercall-weight", str(args.sub_undercall_weight),
            "--run", "submergence_v1",
            "--epochs", str(args.epochs_sub),
        ]
        if args.sub_lr is not None:
            cmd.extend(["--lr", str(args.sub_lr)])
        if args.sub_cache_ram:
            cmd.append("--cache-ram")
        if export_onnx:
            cmd.append("--export-onnx")
        _run(cmd, env)

    if args.stage == "gates":
        _run([py, "-m", "floodwatch", "data", "gates", "--detector-name", det_dataset], env)

    if args.stage in ("all", "package"):
        package_models(
            Path(args.runs_dir),
            Path(args.out_models),
            profile=args.profile,
            extended_13class=bool(args.extended_13class),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
