# FloodWatch v2 — Google Colab Training Guide (Edge Default + Standard)

Tài liệu hướng dẫn huấn luyện bộ 3 model v2 trên Google Colab (`T4` / `L4` / `A100`) và đóng gói (kèm ONNX) để triển khai xuống thiết bị Edge (**Jetson Orin Nano / Jetson Nano**) hoặc **RTX 3050 FP16**.

## 1. Hai profile kiến trúc v2

| Stage | Profile **`edge` (mặc định — cho camera / Jetson Nano)** | Profile **`standard` (server / GPU ≥ 8 GB)** | Vai trò trong pipeline v2 |
|---|---|---|---|
| **1. Water + Presence** | `SegFormer-B0` (`nvidia/mit-b0`, `384×384`) | `SegFormer-B2` (`nvidia/mit-b2`, `512×512`) | Multi-task: phân vùng nước + phân loại ngập chung 1 backbone, không cần mạng khi load nhờ lưu `segformer_config` trong `.pt`. |
| **2. Object Detector** | `YOLO11n` (6 lớp, `512×512`) | `YOLO11m` (6 lớp, `640×640`) | 1 detector hợp nhất (`person, bicycle, motorcycle, car, bus, truck`), bỏ `aux_detector`. |
| **3. Submergence Head** | `ConvNeXt-Atto` + Box Geometry (`4` kênh `RGBM`, `224×224`) | `ConvNeXt-Tiny` + Box Geometry (`4` kênh `RGBM`, `224×224`) | Giữ nguyên mép nước (`Resize`), kèm mask nước crop + `[aspect_ratio, rel_height, water_contact]` + phạt under-call. |

> **Lưu ý về Hybrid local:** Trong lúc chờ train lại bộ v2.1 trên Colab, có thể chạy ngay cấu hình kết hợp **Hybrid** (`--hybrid`, file `models/manifest_hybrid.json`): ghép `presence.pt` + `water.pt` + `det_a+coco` của v1 với `submergence` ConvNeXt-Atto của v2 (hỗ trợ TRT FP16).

## 2. Chạy nhanh trên Google Colab

```python
from google.colab import drive
drive.mount("/content/drive")

!git clone <repo-url> /content/cctv-floodwatch
%cd /content/cctv-floodwatch
!pip install -e ".[all,colab]"

# Giải nén raw datasets vào SSD cục bộ /content/floodwatch_data/raw để I/O cực nhanh:
!mkdir -p /content/floodwatch_data/raw
!cp -r /content/drive/MyDrive/floodwatch/raw/* /content/floodwatch_data/raw/

# 1) Train bản Edge v2 mặc định (SegFormer-B0 + YOLO11n + ConvNeXt-Atto + ONNX):
!python colab/train_colab.py \
  --profile edge \
  --stage all \
  --data-dir /content/floodwatch_data \
  --runs-dir /content/drive/MyDrive/floodwatch/runs \
  --out-models /content/drive/MyDrive/floodwatch/models_v2_edge

# (Tuỳ chọn) Muốn train bản Standard nặng hơn:
# !python colab/train_colab.py --profile standard --stage all ...
```

## 3. Đem về máy local hoặc Jetson Nano / Orin Nano

Thư mục `models_v2_edge/` sau khi đóng gói chứa cả `.pt` lẫn 3 file `.onnx` (`water_presence.onnx`, `detector.onnx`, `submergence.onnx`).

```powershell
# Chạy trực tiếp bằng PyTorch trên máy local / Orin:
$env:FLOODWATCH_MODELS = "D:\flood\models_v2_edge"
python -m floodwatch analyze path\to\video.mp4 --device cuda
```

Trên **Jetson Nano / Orin Nano**, dùng `trtexec` ngay trên thiết bị đích để biên dịch `.onnx` sang **TensorRT FP16**:

```bash
trtexec --onnx=water_presence.onnx --saveEngine=water_presence_fp16.engine --fp16
trtexec --onnx=detector.onnx --saveEngine=detector_fp16.engine --fp16
trtexec --onnx=submergence.onnx --saveEngine=submergence_fp16.engine --fp16 --minShapes=crops:1x4x224x224,groups:1,geom:1x3 --optShapes=crops:4x4x224x224,groups:4,geom:4x3 --maxShapes=crops:12x4x224x224,groups:12,geom:12x3
```
