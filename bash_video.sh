#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$(cygpath -w "$SCRIPT_DIR/src" 2>/dev/null || echo "$SCRIPT_DIR/src")"

if [[ -n "${FLOODWATCH_PYTHON:-}" ]]; then
  PYTHON="$FLOODWATCH_PYTHON"
elif /d/flood/.venv/Scripts/python.exe -c "import PIL, cv2, torch" >/dev/null 2>&1; then
  PYTHON="/d/flood/.venv/Scripts/python.exe"
elif /c/Users/Tuand/.venv/Scripts/python.exe -c "import PIL, cv2, torch" >/dev/null 2>&1; then
  PYTHON="/c/Users/Tuand/.venv/Scripts/python.exe"
else
  PYTHON="python"
fi

"$PYTHON" - <<'EOF'
import json, re, time, cv2
from pathlib import Path
from PIL import Image
from floodwatch.config.paths import get_paths
from floodwatch.core.io import write_json
from floodwatch.models.registry import ModelRegistry
from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.fusion import load_config
from floodwatch.runtime.overlay import annotate
from floodwatch.runtime.stages import load_stages
from floodwatch.runtime.temporal import TemporalConfig, TemporalProcessor

p = get_paths()
sc_cfg = json.loads((p.configs / 'scene/odu_1.json').read_text(encoding='utf-8'))
cfg = load_config()
reg = ModelRegistry(root=p.models)
stages = load_stages(device=None, cfg=cfg, registry=reg, scene_config=sc_cfg, paths=p)
an = FloodAnalyzer(
    stages.scene,
    stages.detector,
    stages.head,
    fusion_cfg=cfg,
    versions=stages.versions,
    scene_calibration=stages.scene_calibration,
    prefer_scene=stages.prefer_scene,
    references=stages.references,
    threshold_map=stages.threshold_map,
)

def frame_num(path: Path) -> int:
    m = re.search(r'(\d+)$', path.stem)
    return int(m.group(1)) if m else 0

frames = sorted((p.raw / 'ODU_FloodDepth_2026/image').glob('*.png'), key=frame_num)
out_dir = Path('out/demo_odu')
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
print(f'ODU-1 done: frames={len(recs)} time={dt:.1f}s ({len(recs)/dt:.1f} FPS) flooded={n_fl}/{len(recs)}')
print(f'depth min={min(depths):.2f}cm max={max(depths):.2f}cm method={recs[0]["depth"]["method"] if recs[0].get("depth") else None}')
print(f'backend={stages.versions.get("scene_segmenter", {}).get("backend")} events={len(summary.get("events", []))}')
EOF