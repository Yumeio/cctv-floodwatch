"""Unified CCTV & platform gate scorecard (`floodwatch eval cctv-suite`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from floodwatch.config.gates import cctv_calibration_gates
from floodwatch.config.paths import get_paths
from floodwatch.core.io import write_json
from floodwatch.core.time import now_iso


def build_suite_scorecard(
    *,
    odu_calibration_path: Path | None = None,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Collect available gate statuses across calibration, submergence, water, presence, and detector."""
    paths = get_paths()
    cal_path = odu_calibration_path or (paths.configs / "calibration" / "odu_1.json")
    r_dir = runs_dir or paths.runs

    gates: list[dict[str, Any]] = []
    if cal_path.is_file():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        oof = (cal.get("metrics") or {}).get("oof") or {}
        checks = cctv_calibration_gates(oof)
        gates.append(
            {
                "gate": "ODU-1 Scene Calibration (3A)",
                "pass": all(checks.values()),
                "detail": f"MAE={oof.get('mae_cm')} cm, cov80={oof.get('coverage')}",
            }
        )

    for label, rel_json, key in (
        ("Detector", "detector_v2/metrics.json", "gate_pass"),
        ("Water Segmentation", "water_presence_v2/metrics.json", "gates"),
        ("Submergence G2", "submergence_v2/metrics.json", "gates_g2"),
    ):
        p = r_dir / rel_json
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            val = data.get(key)
            passed = bool(val) if isinstance(val, bool) else (all(val.values()) if isinstance(val, dict) else None)
            gates.append({"gate": label, "pass": passed, "source": str(p)})

    return {"generated_at": now_iso(), "gates": gates}


def format_scorecard_markdown(scorecard: dict[str, Any]) -> str:
    lines = [
        "# FloodWatch Gate Scorecard",
        "",
        f"Generated: {scorecard['generated_at']}",
        "",
        "| Gate | Status | Detail |",
        "|---|---|---|",
    ]
    for g in scorecard.get("gates", []):
        st = "PASS" if g.get("pass") is True else ("FAIL" if g.get("pass") is False else "PENDING")
        detail = g.get("detail") or g.get("source") or ""
        lines.append(f"| {g['gate']} | {st} | {detail} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run unified CCTV gate scorecard.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    card = build_suite_scorecard()
    if args.out:
        out = Path(args.out)
        write_json(out, card)
        out.with_suffix(".md").write_text(format_scorecard_markdown(card), encoding="utf-8")
    print(format_scorecard_markdown(card))
    return 0
