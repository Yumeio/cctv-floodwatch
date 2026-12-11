"""``floodwatch analyze``: image, folder, video, or live stream -> Schema 1.0."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from floodwatch.config.paths import IMAGE_EXTS, VIDEO_EXTS, get_paths, resolve_asset


def build_parser() -> argparse.ArgumentParser:
    paths = get_paths()
    p = argparse.ArgumentParser(
        prog="floodwatch analyze",
        description="Is it flooded? How many cm? Which level (b0-b4)? Schema 1.0.",
    )
    p.add_argument("source", help="image file, folder of images, video file, or rtsp:// URL")
    p.add_argument("--out-dir", default=str(paths.root / "out" / "analyze"), help="output directory")
    p.add_argument("--no-annotate", action="store_true", help="skip annotated JPEGs / MP4")
    p.add_argument("--head", default=None, help="override submergence head checkpoint (.pt)")
    p.add_argument("--calibration", default=None, help="conformal calibration JSON")
    p.add_argument("--scene-config", default=None, help="scene config JSON (e.g. configs/scene/odu_1.json)")
    p.add_argument("--flood-rule", default=None, help="flood rule JSON")
    p.add_argument("--fusion", default=None, help="fusion config JSON")
    p.add_argument("--image-level", choices=["weighted", "deepest"], default=None)
    p.add_argument("--sample-fps", type=float, default=1.0, help="video/stream sampling FPS")
    p.add_argument(
        "--frame-interval-s",
        type=float,
        default=None,
        help="real seconds per source frame for timelapse videos (fixes temporal rate clamp)",
    )
    p.add_argument("--no-temporal", action="store_true", help="disable temporal smoothing & event detection on video")
    p.add_argument("--moving-camera", action="store_true", help="disable physical cm/s rate clamp (dashcam/handheld)")
    p.add_argument("--max-rate-cm-s", type=float, default=2.0)
    p.add_argument("--hysteresis-cm", type=float, default=1.5)
    p.add_argument("--max-frames", type=int, default=None, help="stream only: stop after N frames")
    p.add_argument("--max-seconds", type=float, default=None, help="stream only: stop after N seconds")
    p.add_argument("--device", default=None, help="cpu, cuda:0 ...")
    p.add_argument("--models-dir", default=None, help="override v1 models directory containing manifest.json")
    p.add_argument("--runtime", choices=["pytorch", "onnx", "trt"], default="pytorch", help="inference runtime backend")
    p.add_argument("--vlm", action="store_true", help="enable async Local Edge VLM Slow-Path sidecar (vlm_events.jsonl)")
    p.add_argument("--vlm-config", default=None, help="override VLM config JSON (default: configs/vlm.json)")
    p.add_argument("--quiet", action="store_true")
    return p


def collect(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(source)


def _build_analyzer(args):
    from floodwatch.calibration import conformal
    from floodwatch.runtime import flood_rule
    from floodwatch.runtime.analyzer import FloodAnalyzer
    from floodwatch.runtime.fusion import load_config
    from floodwatch.runtime.stages import build_registry, load_stages

    paths = get_paths()
    cfg = dict(load_config(args.fusion))
    if args.image_level:
        cfg["image_level"] = args.image_level
    scene_config = None
    if args.scene_config:
        sc_path = resolve_asset(args.scene_config, paths)
        try:
            scene_config = json.loads(sc_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{sc_path}: invalid scene config JSON: {exc}") from exc
        scene_config.setdefault("_base_dir", str(sc_path.parent))

    reg = build_registry(args.models_dir, paths=paths)
    stages = load_stages(
        head=args.head,
        device=args.device,
        cfg=cfg,
        registry=reg,
        scene_config=scene_config,
        paths=paths,
        runtime_backend=args.runtime,
    )
    rule_path = args.flood_rule or flood_rule.default_rule_path(stages.versions, paths.configs)
    rule = flood_rule.load_rule(rule_path)
    cal = conformal.load(args.calibration) if args.calibration else None
    versions = {
        **stages.versions,
        "flood_rule": rule.get("fitted_on"),
        "calibration": None if cal is None else {k: cal[k] for k in ("method", "alpha", "n", "source")},
    }
    return FloodAnalyzer(
        stages.scene,
        stages.detector,
        stages.head,
        fusion_cfg=cfg,
        rule=rule,
        calibration=cal,
        versions=versions,
        scene_calibration=stages.scene_calibration,
        prefer_scene=stages.prefer_scene,
        references=stages.references,
        threshold_map=stages.threshold_map,
        use_hybrid=stages.use_hybrid,
        fallback_on_scene_ood=stages.fallback_on_scene_ood,
        drift_guard=stages.drift_guard,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from floodwatch.models.registry import ModelNotFoundError
    from floodwatch.runtime.pipeline import run_images, run_stream, run_video
    from floodwatch.runtime.sources import is_stream_url
    from floodwatch.runtime.temporal import TemporalConfig

    is_stream = is_stream_url(args.source)
    src = Path(args.source)
    is_video = (not is_stream) and src.suffix.lower() in VIDEO_EXTS
    files: list[Path] = []
    if not is_stream:
        try:
            files = [src] if is_video and src.is_file() else collect(src)
        except FileNotFoundError:
            print(f"not found: {src}", file=sys.stderr)
            return 2
        if not files:
            print(f"no images in {src}", file=sys.stderr)
            return 2

    try:
        analyzer = _build_analyzer(args)
    except (ModelNotFoundError, FileNotFoundError, ValueError) as exc:
        print(f"cannot start: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_cfg = (
        None
        if args.no_temporal
        else TemporalConfig(
            max_rate_cm_per_s=args.max_rate_cm_s,
            hysteresis_cm=args.hysteresis_cm,
            moving_camera=args.moving_camera,
        )
    )
    vlm_worker = None
    if args.vlm:
        from floodwatch.vlm import (
            AsyncSlowPathWorker,
            LandmarkTable,
            OpenAIVlmClient,
            SlowPathService,
            VlmConfig,
        )

        vlm_cfg = VlmConfig.from_json(args.vlm_config)
        svc = SlowPathService(OpenAIVlmClient(vlm_cfg.endpoint), vlm_cfg, LandmarkTable.from_json())
        vlm_worker = AsyncSlowPathWorker(svc, out_jsonl=out / "vlm_events.jsonl")

    t_start = time.perf_counter()
    try:
        if is_stream:
            run_stream(
                analyzer,
                args.source,
                out,
                sample_fps=args.sample_fps,
                max_frames=args.max_frames,
                max_seconds=args.max_seconds,
                quiet=args.quiet,
                temporal_cfg=t_cfg,
                vlm_worker=vlm_worker,
            )
            code = 0
        elif is_video:
            code = run_video(
                analyzer,
                src,
                out,
                sample_fps=args.sample_fps,
                frame_interval_s=args.frame_interval_s,
                annotate_output=not args.no_annotate,
                quiet=args.quiet,
                temporal_cfg=t_cfg,
                vlm_worker=vlm_worker,
            )
        else:
            code = run_images(
                analyzer,
                files,
                out,
                annotate_output=not args.no_annotate,
                quiet=args.quiet,
                vlm_worker=vlm_worker,
            )
    finally:
        if vlm_worker is not None:
            vlm_worker.close(drain=True)
    dt = time.perf_counter() - t_start
    if not args.quiet:
        extra = f" | vlm={vlm_worker.stats}" if vlm_worker is not None else ""
        print(f"-> {out / 'results.jsonl'} ({dt:.2f}s){extra}")
    return code
