#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$(cygpath -w "$SCRIPT_DIR/src" 2>/dev/null || echo "$SCRIPT_DIR/src")"

if [[ -n "${FLOODWATCH_PYTHON:-}" ]]; then
  PYTHON="$FLOODWATCH_PYTHON"
elif [[ -x "$SCRIPT_DIR/.venv/Scripts/python.exe" ]] && "$SCRIPT_DIR/.venv/Scripts/python.exe" -c "import PIL, cv2, torch" >/dev/null 2>&1; then
  PYTHON="$SCRIPT_DIR/.venv/Scripts/python.exe"
elif /d/flood/.venv/Scripts/python.exe -c "import PIL, cv2, torch" >/dev/null 2>&1; then
  PYTHON="/d/flood/.venv/Scripts/python.exe"
elif /c/Users/Tuand/.venv/Scripts/python.exe -c "import PIL, cv2, torch" >/dev/null 2>&1; then
  PYTHON="/c/Users/Tuand/.venv/Scripts/python.exe"
else
  PYTHON="python"
fi

"$PYTHON" - <<'EOF'
import json, os, re, time, cv2
from pathlib import Path
from PIL import Image
from floodwatch.config.paths import get_paths
from floodwatch.core.io import write_json
from floodwatch.runtime import flood_rule
from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.fusion import load_config
from floodwatch.runtime.overlay import annotate
from floodwatch.runtime.pipeline import run_video
from floodwatch.runtime.stages import build_registry, load_stages
from floodwatch.runtime.temporal import TemporalConfig, TemporalProcessor

p = get_paths()
mode = os.environ.get('FLOODWATCH_MODE', 'hybrid').lower()
rt = os.environ.get('FLOODWATCH_RUNTIME', 'trt' if mode in ('hybrid', 'v2') else 'pytorch').lower()
models_dir = os.environ.get('FLOODWATCH_MODELS')
if not models_dir and mode == 'v2':
    models_dir = str(p.models / 'models_v2_edge')

cfg = load_config()
reg = build_registry(models_dir, hybrid=(mode == 'hybrid'), paths=p)
video_arg = os.environ.get('FLOODWATCH_VIDEO', '').strip()
sc_path = os.environ.get('FLOODWATCH_SCENE', '').strip()
sc_cfg = json.loads(Path(sc_path).read_text(encoding='utf-8')) if sc_path else (None if video_arg else json.loads((p.configs / 'scene/odu_1.json').read_text(encoding='utf-8')))

try:
    stages = load_stages(device=None, cfg=cfg, registry=reg, scene_config=sc_cfg, paths=p, runtime_backend=rt)
except Exception as exc:
    print(f'Fallback to pytorch runtime ({exc})')
    rt = 'pytorch'
    stages = load_stages(device=None, cfg=cfg, registry=reg, scene_config=sc_cfg, paths=p, runtime_backend='pytorch')

rule = flood_rule.load_rule(flood_rule.default_rule_path(stages.versions, p.configs))
an = FloodAnalyzer(
    stages.scene,
    stages.detector,
    stages.head,
    fusion_cfg=cfg,
    rule=rule,
    versions=stages.versions,
    scene_calibration=stages.scene_calibration,
    prefer_scene=stages.prefer_scene,
    references=stages.references,
    threshold_map=stages.threshold_map,
)

if video_arg:
    out_dir = Path(os.environ.get('FLOODWATCH_OUT', 'out/demo_video'))
    fps = float(os.environ.get('FLOODWATCH_SAMPLE_FPS', '2.0'))
    t0 = time.perf_counter()
    code = run_video(an, Path(video_arg), out_dir, sample_fps=fps, annotate_output=True, quiet=False)
    print(f'Video done ({mode}/{rt}): code={code} time={time.perf_counter() - t0:.2f}s out={out_dir}')
    raise SystemExit(code)

def frame_num(path: Path) -> int:
    m = re.search(r'(\d+)$', path.stem)
    return int(m.group(1)) if m else 0

frames = sorted((p.raw / 'ODU_FloodDepth_2026/image').glob('*.png'), key=frame_num)
out_dir = Path(os.environ.get('FLOODWATCH_OUT', 'out/demo_odu'))
out_dir.mkdir(parents=True, exist_ok=True)
temporal = TemporalProcessor(TemporalConfig(), scale=an.scale)

writer = None
t0 = time.perf_counter()
recs = []
with open(out_dir / 'results.jsonl', 'w', encoding='utf-8') as fh:
    for idx, fpath in enumerate(frames):
        with Image.open(fpath) as im:
            im.load()
            res = an.analyze(im, name=fpath.name, frame=idx, t_sec=idx * 0.1, source_type='video')
            rec = temporal.process(res.record, image=im)
            vis = annotate(im, rec, res.water_mask)
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
        recs.append(rec)
        if writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / 'odu_1_annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (w, h))
        writer.write(vis)
if writer is not None:
    writer.release()

dt = time.perf_counter() - t0
summary = temporal.summary().to_dict()
write_json(out_dir / 'summary.json', summary)

depths = [r['depth']['estimate_cm'] for r in recs if r.get('depth')]
n_fl = sum(1 for r in recs if r['flood']['is_flooded'])
print(f'ODU-1 done ({mode}/{rt}): frames={len(recs)} time={dt:.2f}s ({len(recs)/dt:.2f} FPS) flooded={n_fl}/{len(recs)}')
print(f'depth min={min(depths):.2f}cm max={max(depths):.2f}cm method={recs[0]["depth"]["method"] if recs[0].get("depth") else None}')
print(f'events={len(summary.get("events", []))} out={out_dir}')
EOF
