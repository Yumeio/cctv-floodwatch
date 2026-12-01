#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$(cygpath -w "$SCRIPT_DIR/src" 2>/dev/null || echo "$SCRIPT_DIR/src")"

if [[ -n "${FLOODWATCH_PYTHON:-}" ]]; then
  PYTHON="$FLOODWATCH_PYTHON"
elif /d/flood/.venv/Scripts/python.exe -c "import PIL, torch" >/dev/null 2>&1; then
  PYTHON="/d/flood/.venv/Scripts/python.exe"
elif /c/Users/Tuand/.venv/Scripts/python.exe -c "import PIL, torch" >/dev/null 2>&1; then
  PYTHON="/c/Users/Tuand/.venv/Scripts/python.exe"
else
  PYTHON="python"
fi

"$PYTHON" - <<'EOF'
import json
from pathlib import Path
from PIL import Image
from floodwatch.config.paths import get_paths
from floodwatch.models.registry import ModelRegistry
from floodwatch.runtime.analyzer import FloodAnalyzer
from floodwatch.runtime.fusion import load_config
from floodwatch.runtime.overlay import annotate, save_annotated_image
from floodwatch.runtime.stages import load_stages

p = get_paths()
raw = p.raw
out_dir = Path('out/batch_50_images')
(out_dir / 'annotated').mkdir(parents=True, exist_ok=True)

pos = [
    raw / 'FloodDET/test/Flood_1479.jpg',
    raw / 'FloodDET/test/Flood_6934.jpg',
    raw / 'FloodDET/test/Flood_488.jpg',
    raw / 'FloodDET/test/Flood_643.jpg',
]
fd_more = [x for x in sorted((raw / 'FloodDET/test').glob('Flood_*.jpg')) if x not in pos][:11]
pos.extend(fd_more)
saz = [raw / 'UrbanFloodImageDataset/Sazara/image/image_11.jpg']
saz.extend([x for x in sorted((raw / 'UrbanFloodImageDataset/Sazara/image').glob('*.jpg')) if x not in saz][:4])
pos.extend(saz)
pos.extend(sorted((raw / 'AlleyFloodNet/flood_test_/flooded').glob('*.jpg'))[:5])

neg = sorted((raw / 'AlleyFloodNet/flood_test_/non_flooded').glob('*.jpg'))[:20]
neg.extend(sorted((raw / 'STURM-FloodDepth/flooded_cars/upscaled_images/Level0').glob('*.jpg'))[:5])

items = [('pos', x) for x in pos[:25]] + [('neg', x) for x in neg[:25]]
print(f'Total selected: {len(items)} (pos={sum(1 for t,_ in items if t=="pos")}, neg={sum(1 for t,_ in items if t=="neg")})')

cfg = load_config()
reg = ModelRegistry(root=p.models)
stages = load_stages(device=None, cfg=cfg, registry=reg, paths=p)
an = FloodAnalyzer(stages.scene, stages.detector, stages.head, fusion_cfg=cfg, versions=stages.versions)

pos_pred, neg_pred = [0, 0], [0, 0]
with open(out_dir / 'results.jsonl', 'w', encoding='utf-8') as fh:
    for idx, (gt, path) in enumerate(items, 1):
        with Image.open(path) as im:
            im.load()
            res = an.analyze(im, name=path.name)
            frame_bgr = annotate(im, res.record, res.water_mask)
        rec = dict(res.record)
        rec['ground_truth'] = gt
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
        save_annotated_image(out_dir / 'annotated' / f'{idx:02d}_{gt}_{path.stem}_annotated.jpg', frame_bgr)
        flooded = bool(rec['flood']['is_flooded'])
        if gt == 'pos':
            pos_pred[0 if flooded else 1] += 1
        else:
            neg_pred[1 if not flooded else 0] += 1

print(f'POS (25): predicted flooded={pos_pred[0]}, dry={pos_pred[1]}')
print(f'NEG (25): predicted flooded={neg_pred[0]}, dry={neg_pred[1]}')
EOF