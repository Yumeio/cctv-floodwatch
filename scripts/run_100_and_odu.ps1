#Requires -Version 5.1
<#
.SYNOPSIS
    Chạy suy luận FloodWatch (Schema 1.0) cho ~100 ảnh ví dụ (50 ngập + 50 không ngập)
    và chuỗi video ODU-1 bằng CLI `python -m floodwatch analyze`.
#>

param(
    [string]$Runtime = "trt",              # pytorch | onnx | trt
    [string]$Device = "cuda:0",            # cuda:0 | cpu
    [string]$ModelsDir = "models\v21_edge",
    [string]$DataRoot = "D:\cctv-floodwatch-data",
    [int]$NumFlooded = 50,
    [int]$NumNonFlooded = 50
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

# 1) Chuẩn bị thư mục ~100 ảnh ví dụ (50 flooded + 50 non_flooded) từ tập test
$Sample100Dir = Join-Path $RepoRoot "out\sample_100_input"
if (Test-Path $Sample100Dir) {
    Remove-Item -Recurse -Force $Sample100Dir
}
New-Item -ItemType Directory -Path $Sample100Dir | Out-Null

$FloodedSrc = Join-Path $DataRoot "processed\presence\test\flooded"
$NonFloodedSrc = Join-Path $DataRoot "processed\presence\test\non_flooded"

Get-ChildItem $FloodedSrc -File | Select-Object -First $NumFlooded | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $Sample100Dir ("pos_" + $_.Name))
}
Get-ChildItem $NonFloodedSrc -File | Select-Object -First $NumNonFlooded | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $Sample100Dir ("neg_" + $_.Name))
}

$Count100 = (Get-ChildItem $Sample100Dir -File).Count
Write-Host "=== [1/2] Chay $Count100 anh vi du ($Runtime / $Device) ===" -ForegroundColor Cyan

& $Python -m floodwatch analyze $Sample100Dir `
    --models-dir $ModelsDir `
    --runtime $Runtime `
    --device $Device `
    --out-dir "out\batch_100_images"

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 2) Tạo video MP4 từ 239 frame ODU-1 (nếu chưa có) và chạy analyze với scene-config ODU-1
$OduManifest = Join-Path $DataRoot "processed\odu_cctv\manifest.csv"
$OduVideo = Join-Path $RepoRoot "out\odu_1_input.mp4"

if (-not (Test-Path $OduVideo)) {
    Write-Host "=== Dang ghep video ODU-1 tu $OduManifest ===" -ForegroundColor Yellow
    & $Python -c @"
import csv, cv2
from pathlib import Path

repo = Path(r'$RepoRoot')
data_root = Path(r'$DataRoot')
manifest = Path(r'$OduManifest')
out_mp4 = Path(r'$OduVideo')
out_mp4.parent.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(manifest.open(encoding='utf-8')))
writer = None
for r in rows:
    p = Path(r['path'])
    if not p.is_absolute():
        # manifest dung 'data/raw/...' -> map sang DataRoot/raw/...
        rel = str(p).replace('\\', '/')
        if rel.startswith('data/'):
            rel = rel[5:]
        p = data_root / rel
    img = cv2.imread(str(p))
    if img is None:
        continue
    if writer is None:
        h, w = img.shape[:2]
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (w, h))
    writer.write(img)
if writer is not None:
    writer.release()
print(f'Wrote {len(rows)} frames -> {out_mp4}')
"@
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "=== [2/2] Chay video ODU-1 voi scene-config configs\scene\odu_1.json ===" -ForegroundColor Cyan

& $Python -m floodwatch analyze $OduVideo `
    --models-dir $ModelsDir `
    --scene-config "configs\scene\odu_1.json" `
    --sample-fps 10.0 `
    --frame-interval-s 5.0 `
    --runtime $Runtime `
    --device $Device `
    --out-dir "out\demo_odu_run"

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Hoan tat!" -ForegroundColor Green
Write-Host " - Ket qua 100 anh: out\batch_100_images\results.jsonl & out\batch_100_images\annotated\"
Write-Host " - Ket qua ODU-1:   out\demo_odu_run\results.jsonl, summary.json & odu_1_input_annotated.mp4"
