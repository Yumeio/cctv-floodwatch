"""``floodwatch vlm`` CLI: Local Edge VLM ping, verify, bench, audit-crops, mine-hard-neg, mine-rare."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from floodwatch.config.paths import get_paths
from floodwatch.vlm.benchmark import (
    default_raw_dir,
    load_fast_records_jsonl,
    run_hybrid_benchmark,
    select_eval_items,
)
from floodwatch.vlm.client import OpenAIVlmClient
from floodwatch.vlm.config import LandmarkTable, VlmConfig
from floodwatch.vlm.data_engine import audit_crops, mine_dataset
from floodwatch.vlm.worker import SlowPathService


def _make_cfg(args: argparse.Namespace) -> VlmConfig:
    cfg = VlmConfig.from_json(getattr(args, "vlm_config", None))
    ep = cfg.endpoint
    base_url = getattr(args, "base_url", None) or ep.base_url
    model = getattr(args, "model", None)
    if base_url != ep.base_url or model:
        from dataclasses import replace

        ep = replace(
            ep,
            base_url=str(base_url).rstrip("/"),
            online_model=model or ep.online_model,
            offline_model=model or ep.offline_model,
        )
        cfg = replace(cfg, endpoint=ep)
    return cfg


def _load_optional_analyzer(args: argparse.Namespace):
    if not getattr(args, "with_fast", False) and not getattr(args, "models_dir", None):
        return None
    from floodwatch.runtime import flood_rule
    from floodwatch.runtime.analyzer import FloodAnalyzer
    from floodwatch.runtime.fusion import load_config
    from floodwatch.runtime.stages import build_registry, load_stages

    paths = get_paths()
    fcfg = load_config()
    reg = build_registry(getattr(args, "models_dir", None), paths=paths)
    stages = load_stages(
        device=getattr(args, "device", None),
        cfg=fcfg,
        registry=reg,
        paths=paths,
        runtime_backend=getattr(args, "runtime", "pytorch"),
    )
    rule = flood_rule.load_rule(flood_rule.default_rule_path(stages.versions, paths.configs))
    return FloodAnalyzer(
        stages.scene,
        stages.detector,
        stages.head,
        fusion_cfg=fcfg,
        rule=rule,
        versions=stages.versions,
    )


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--vlm-config", default=None, help="path to VLM config JSON (default: configs/vlm.json)")
    p.add_argument("--base-url", default=None, help="override OpenAI-compatible VLM URL (e.g. http://127.0.0.1:8080/v1)")
    p.add_argument("--model", default=None, help="override VLM model name")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="floodwatch vlm",
        description="Local Edge VLM Slow-Path & Offline Data Engine tools.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ping = sub.add_parser("ping", help="check local llama-server / Ollama endpoint connectivity")
    _add_common(p_ping)

    p_ver = sub.add_parser("verify", help="run Slow-Path VLM verify/fallback/incident on a single image")
    p_ver.add_argument("image", help="path to an image file")
    p_ver.add_argument(
        "--tasks",
        default="verify_fp,abstain_fallback,incident_report",
        help="comma-separated tasks: verify_fp,abstain_fallback,incident_report",
    )
    p_ver.add_argument("--with-fast", action="store_true", help="run Fast-Path v1 analyzer first for SoM mask/boxes")
    p_ver.add_argument("--models-dir", default=None)
    p_ver.add_argument("--runtime", choices=["pytorch", "onnx", "trt"], default="pytorch")
    p_ver.add_argument("--device", default=None)
    _add_common(p_ver)

    p_bench = sub.add_parser("bench", help="benchmark Fast-Path vs Hybrid (Fast + VLM Slow-Path)")
    p_bench.add_argument("--dataset", default="batch50", help="batch50 | alleyfloodnet | path/to/folder")
    p_bench.add_argument("--fast-results", default=None, help="precomputed Fast-Path results.jsonl (avoids loading GPU models)")
    p_bench.add_argument("--models-dir", default=None, help="models dir for live Fast-Path execution")
    p_bench.add_argument("--runtime", choices=["pytorch", "onnx", "trt"], default="trt")
    p_bench.add_argument("--device", default=None)
    p_bench.add_argument("--max-items", type=int, default=None)
    p_bench.add_argument("--out", default="out/vlm_benchmark.json")
    _add_common(p_bench)

    p_aud = sub.add_parser("audit-crops", help="offline VLM crop & label quality auditor (resume + D1 guard)")
    p_aud.add_argument("source", help="CSV or JSONL crop manifest (e.g. configs/label_audit/corrected_labels.csv)")
    p_aud.add_argument("--out-jsonl", default="out/vlm_audit/crops_audit.jsonl")
    p_aud.add_argument("--review-csv", default="out/vlm_audit/crops_review.csv")
    p_aud.add_argument("--max-items", type=int, default=None)
    p_aud.add_argument("--allow-test-eval", action="store_true", help="allow locked test paths for agreement evaluation only")
    _add_common(p_aud)

    for cmd_name, help_text in (
        ("mine-hard-neg", "offline hard-negative miner (painted surfaces, wet reflections, shadows)"),
        ("mine-rare", "offline rare-class (motorcycle, truck) & B4 (>85cm) miner"),
    ):
        pm = sub.add_parser(cmd_name, help=help_text)
        pm.add_argument("source", help="folder of images or JSONL manifest")
        pm.add_argument("--out-dir", default=f"out/vlm_{cmd_name.replace('-', '_')}")
        pm.add_argument("--with-fast", action="store_true", help="pre-filter candidates with Fast-Path v1")
        pm.add_argument("--models-dir", default=None)
        pm.add_argument("--runtime", choices=["pytorch", "onnx", "trt"], default="trt")
        pm.add_argument("--device", default=None)
        pm.add_argument("--max-items", type=int, default=None)
        pm.add_argument("--allow-test-eval", action="store_true")
        _add_common(pm)

    return p


def main(argv: list[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    cfg = _make_cfg(args)
    client = OpenAIVlmClient(cfg.endpoint)

    if args.cmd == "ping":
        res = client.ping()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.cmd == "verify":
        img_path = Path(args.image)
        if not img_path.is_file():
            print(f"not found: {img_path}", file=sys.stderr)
            return 2
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")

        analyzer = _load_optional_analyzer(args)
        water_mask = None
        detections = None
        if analyzer is not None:
            fast = analyzer.analyze(rgb, name=img_path.name)
            rec = fast.record
            water_mask = fast.water_mask
            detections = fast.detections
        else:
            rec = {
                "source": {"type": "image", "name": img_path.name},
                "quality": {"flags": [], "hard_reject": False},
                "flood": {"is_flooded": True, "presence_score": None, "water_fraction": None},
                "abstain": {"reason": "no_reference_object"},
                "depth": None,
                "level": None,
                "evidence": [],
            }

        svc = SlowPathService(client, cfg, LandmarkTable.from_json())
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        out = svc.process_frame(rgb, rec, tasks=tasks, water_mask=water_mask, detections=detections)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "bench":
        items = select_eval_items(args.dataset, default_raw_dir())
        fast_by_name = load_fast_records_jsonl(args.fast_results) if args.fast_results else None
        analyzer = None
        if fast_by_name is None:
            args.with_fast = True
            analyzer = _load_optional_analyzer(args)
        svc = SlowPathService(client, cfg, LandmarkTable.from_json())
        report = run_hybrid_benchmark(
            items,
            analyzer=analyzer,
            fast_records_by_name=fast_by_name,
            service=svc,
            cfg=cfg,
            out_json=args.out,
            max_items=args.max_items,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "items"}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "audit-crops":
        summary = audit_crops(
            args.source,
            args.out_jsonl,
            review_csv=args.review_csv,
            client=client,
            cfg=cfg,
            model=args.model,
            max_items=args.max_items,
            allow_test_eval=args.allow_test_eval,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.cmd in {"mine-hard-neg", "mine-rare"}:
        analyzer = _load_optional_analyzer(args)
        mode = "hard_neg" if args.cmd == "mine-hard-neg" else "rare"
        summary = mine_dataset(
            args.source,
            args.out_dir,
            mode=mode,
            analyzer=analyzer,
            client=client,
            cfg=cfg,
            model=args.model,
            max_items=args.max_items,
            allow_test_eval=args.allow_test_eval,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    return 2
