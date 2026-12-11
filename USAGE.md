# Hướng dẫn sử dụng toàn diện FloodWatch (`USAGE.md`)

**FloodWatch** là nền tảng giám sát ngập lụt từ ảnh, video và luồng CCTV theo **Schema 1.0**, trả lời 3 câu hỏi trên mỗi khung hình:
1. **Có ngập không?** (`flood.is_flooded`, `flood.presence_score`, `flood.water_fraction`)
2. **Ngập sâu bao nhiêu cm?** (`depth.estimate_cm`, khoảng tin cậy 80% `depth.interval_cm`, `kind: "estimate"`)
3. **Mức cảnh báo nào?** (`level`: `b0–b4` theo [configs/levels.json](configs/levels.json))

Dự án cung cấp **2 lớp thực thi song song**:
- **Python Platform (`src/floodwatch/`)**: đầy đủ CLI (`analyze`, `calibrate`, `data`, `train`, `eval`, `audit`) và Python API hỗ trợ PyTorch / ONNX Runtime / TensorRT FP16.
- **Native C++20 / CUDA / TensorRT 10 Edge Engine (`engine/`)**: runtime hiệu năng cao không phụ thuộc OpenCV/PyTorch lúc chạy, dùng **Single-Slab `DeviceArena`** (1 lần cấp phát GPU duy nhất), **7 CUDA Kernels**, **Dual CUDA Graphs (`Graph A` / `Graph B`)**, **C ABI** (`c_api.h`), **C++20 API** (`flood_engine.hpp`), Python binding **`_floodwatch_engine`** (`nanobind`), và binary độc lập **`floodwatch_edge`**.

---

## Mục lục
1. [Yêu cầu & Cài đặt môi trường](#1-yêu-cầu--cài-đặt-môi-trường)
2. [Đường dẫn, Biến môi trường & Model Registry](#2-đường-dẫn-biến-môi-trường--model-registry)
3. [Python CLI — Suy luận (`floodwatch analyze`)](#3-python-cli--suy-luận-floodwatch-analyze)
4. [Python CLI — Hiệu chuẩn độ sâu (`floodwatch calibrate`)](#4-python-cli--hiệu-chuẩn-độ-sâu-floodwatch-calibrate)
5. [Python CLI — Dữ liệu & Data Quality Gates (`floodwatch data`)](#5-python-cli--dữ-liệu--data-quality-gates-floodwatch-data)
6. [Python CLI — Huấn luyện & Colab (`floodwatch train`)](#6-python-cli--huấn-luyện--colab-floodwatch-train)
7. [Python CLI — Đánh giá & Benchmark (`floodwatch eval` / `audit`)](#7-python-cli--đánh-giá--benchmark-floodwatch-eval--audit)
8. [Python API (`FloodAnalyzer` & `_floodwatch_engine`)](#8-python-api-floodanalyzer--_floodwatch_engine)
9. [C++20 / CUDA / TensorRT 10 Engine (`engine/`)](#9-c20--cuda--tensorrt-10-engine-engine)
10. [Kiểm thử, Parity & Xử lý lỗi thường gặp](#10-kiểm-thử-parity--xử-lý-lỗi-thường-gặp)

---

## 1. Yêu cầu & Cài đặt môi trường

### 1.1. Môi trường Python ([pyproject.toml](pyproject.toml))
Yêu cầu **Python >= 3.10**. Khuyến nghị dùng `uv` hoặc `venv`:

```powershell
uv venv .venv
.\.venv\Scripts\Activate.ps1

# Tối thiểu (chỉ core numpy + Pillow)
uv pip install -e .

# Đầy đủ cho suy luận & xử lý dữ liệu (torch, torchvision, ultralytics, opencv-python, imagehash, pycocotools)
uv pip install -e ".[all]"

# Thêm runtime tăng tốc GPU (onnxruntime-gpu + tensorrt-cu12)
uv pip install -e ".[all,trt]"

# Thêm gói training (timm, transformers, onnx) và kiểm thử (pytest, ruff)
uv pip install -e ".[all,trt,colab,dev]"
```

Kiểm tra CLI Python:
```powershell
python -m floodwatch --help
```

### 1.2. Yêu cầu bổ sung cho Native C++20 / CUDA Engine ([CMakeLists.txt](CMakeLists.txt))
- **CMake >= 3.24** và trình biên dịch hỗ trợ **C++20** (MSVC trên Windows hoặc GCC/Clang trên Linux).
- **NVIDIA CUDA Toolkit** (hỗ trợ C++17 device code; `CMAKE_CUDA_ARCHITECTURES` mặc định `86` cho RTX 30xx Ampere).
- **`nanobind`** trong môi trường Python để build module `_floodwatch_engine`: `uv pip install nanobind`.
- **TensorRT 10 runtime library** (`nvinfer_10.dll` trên Windows / `libnvinfer.so.10` trên Linux) — tự tìm thấy trong `.venv/Lib/site-packages/tensorrt_libs` khi cài extra `[trt]`, hoặc chỉ định qua `TENSORRT_LIB_DIR`. *(Header TensorRT 10.16 và `stb_image` đã được đóng gói sẵn trong `engine/third_party/`).*
- **FFmpeg** trong `PATH` (chỉ cần nếu chạy `floodwatch_edge --video <file|rtsp://...>`).

---

## 2. Đường dẫn, Biến môi trường & Model Registry

### 2.1. Biến môi trường ([paths.py](src/floodwatch/config/paths.py))

| Biến môi trường | Mặc định | Mô tả |
|---|---|---|
| `FLOODWATCH_ROOT` | Thư mục gốc repo | Gốc tìm kiếm tương đối |
| `FLOODWATCH_DATA` | `<root>/data` (hoặc `D:/cctv-floodwatch-data` nếu tồn tại) | Chứa `raw/`, `processed/`, `manifests/` |
| `FLOODWATCH_MODELS` | `<root>/models` | Thư mục model mặc định |
| `FLOODWATCH_CONFIGS` | `<root>/configs` | Chứa các JSON cấu hình (chi tiết xem [CONFIG.md](CONFIG.md)) |
| `FLOODWATCH_RUNS` | `<root>/runs` | Lưu checkpoint và log huấn luyện/đánh giá |
| `FLOODWATCH_REPORTS` | `<root>/reports` | Lưu báo cáo smoke test (`smoke_test.json`, ...) |
| `TENSORRT_LIB_DIR` | *(tuỳ chọn)* | Thư mục chứa `nvinfer_10.dll` / `libnvinfer.so.10` cho C++ `TrtBackend` |

### 2.2. Thứ tự tự động tìm bộ model
- **Trong Python (`build_registry()` tại [stages.py](src/floodwatch/runtime/stages.py)):**
  1. Nếu truyền `--models-dir <dir>` $\rightarrow$ đọc `<dir>/manifest.json`.
  2. Nếu `<FLOODWATCH_MODELS>/water_presence.pt` tồn tại $\rightarrow$ dùng `<FLOODWATCH_MODELS>/manifest.json`.
  3. Ngược lại tự động tìm theo thứ tự `models/v21_edge/manifest.json` $\rightarrow$ `models/models_v2_edge/manifest.json`.
- **Trong C++ (`TrtBackend` tại [trt_backend.cpp](engine/backends/trt_backend.cpp)):**
  C++ Engine nạp trực tiếp **3 file TensorRT FP16** có tên cố định bên trong `models_dir`:
  - `water_presence_fp16.engine`
  - `detector_fp16.engine`
  - `submergence_fp16.engine`

---

## 3. Python CLI — Suy luận (`floodwatch analyze`)

Lệnh phân tích 1 ảnh, cả thư mục ảnh, file video (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`), hoặc luồng `rtsp://` / `http://`:

```powershell
# 1. Phân tích 1 ảnh bằng TensorRT FP16
python -m floodwatch analyze path\to\image.jpg --runtime trt --device cuda:0

# 2. Phân tích thư mục ảnh, chỉ định rõ thư mục model v1 Edge
python -m floodwatch analyze path\to\folder --models-dir models\v21_edge --runtime trt --out-dir out\batch_run

# 3. Phân tích file video (mặc định sample 1 FPS, bật làm mượt + phát hiện sự kiện)
python -m floodwatch analyze path\to\video.mp4 --sample-fps 1.0 --runtime trt --out-dir out\video_run

# 4. Phân tích video camera gắn trên xe (tắt giới hạn tốc độ biến thiên cm/s)
python -m floodwatch analyze dashcam.mp4 --moving-camera --sample-fps 2.0 --runtime onnx --device cuda:0

# 5. Phân tích luồng RTSP trực tiếp (dừng sau 60s hoặc 120 frame)
python -m floodwatch analyze "rtsp://camera/stream" --sample-fps 1 --max-seconds 60 --runtime trt

# 6. Phân tích video camera cố định đã hiệu chuẩn cảnh (ví dụ ODU-1)
python -m floodwatch analyze path\to\odu_video.mp4 --scene-config configs\scene\odu_1.json --runtime trt
```

### Toàn bộ cờ của `floodwatch analyze` ([analyze.py](src/floodwatch/cli/analyze.py))

| Cờ | Mặc định | Mô tả |
|---|---|---|
| `source` | *(bắt buộc)* | File ảnh, thư mục ảnh, file video, hoặc URL `rtsp://` |
| `--out-dir` | `out/analyze` | Thư mục xuất kết quả |
| `--runtime` | `pytorch` | Backend: `pytorch`, `onnx`, hoặc `trt` (tự build `_fp16.engine` từ `.onnx` nếu chưa có) |
| `--device` | Auto | `cpu`, `cuda:0`, ... |
| `--models-dir` | Auto (`v21_edge`) | Thư mục chứa `manifest.json` |
| `--no-annotate` | `False` | Không lưu ảnh/video vẽ overlay |
| `--head` | `None` | Ghi đè file `submergence.pt` |
| `--calibration` | `None` | File hiệu chuẩn Conformal CQR (JSON) |
| `--scene-config` | `None` | File cấu hình camera cố định (ví dụ `configs/scene/odu_1.json`) |
| `--flood-rule` | `configs/flood_rule.json` | Ghi đè file quy tắc quyết định ngập |
| `--fusion` | `configs/fusion.json` | Ghi đè file cấu hình hợp nhất & lọc C5 |
| `--image-level` | `None` (`weighted`) | `weighted` (trung bình có trọng số CDF) hoặc `deepest` (vật sâu nhất) |
| `--sample-fps` | `1.0` | Tần suất trích frame mỗi giây cho video/stream |
| `--no-temporal` | `False` | Tắt `TemporalDepthFilter` + `LevelHysteresis` + `FloodEventDetector` |
| `--moving-camera` | `False` | Tắt rate clamp cm/s (cho dashcam/handheld) |
| `--max-rate-cm-s` | `2.0` | Tốc độ thay đổi độ sâu tối đa giữa 2 frame (cm/s) |
| `--hysteresis-cm` | `1.5` | Độ trễ chống nhảy mức `b0–b4` |
| `--max-frames` | `None` | (Chỉ stream) Dừng sau `N` frame |
| `--max-seconds` | `None` | (Chỉ stream) Dừng sau `N` giây |
| `--quiet` | `False` | Không in từng dòng tóm tắt ra stdout |

### Kết quả xuất ra (Schema 1.0)
- `results.jsonl`: mỗi dòng là 1 JSON Schema 1.0 ([schema_v1.md](docs/schema_v1.md)) đã qua `validate()`.
- `annotated/<tên>_annotated.jpg` (ảnh/thư mục) hoặc `<video>_annotated.mp4` (video).
- `summary.json` (video/stream khi bật temporal): tổng hợp `total_frames`, `flooded_frames`, `abstained_frames`, `max_depth_cm`, `max_level`, `events` (`onset/peak/recede/trend`).

---

## 4. Python CLI — Hiệu chuẩn độ sâu (`floodwatch calibrate`)

Định nghĩa tại [calibrate.py](src/floodwatch/cli/calibrate.py):

```powershell
# 1. Split-conformal CQR từ CSV có cột (lo_cm, hi_cm, truth_cm)
python -m floodwatch calibrate conformal --pairs pairs.csv --source cm_check --alpha 0.2 --mode scaled --out configs\calibration\cqr.json

# 2. Power-law (depth_cm = a * water_fraction^b) + 8-fold blocked CV cho camera CCTV cố định
python -m floodwatch calibrate scene --frames frames.csv --camera ODU-1 --date 2021-08-16 --n-folds 8 --alpha 0.2 --out configs\calibration\odu_1.json

# 3. Power-law từ cột đo tĩnh (CSV có cột water_fraction, depth_cm)
python -m floodwatch calibrate marks --csv marks.csv --source marks --out configs\calibration\marks.json

# 4. Suy luận chiều cao thực (cm) của vật thể tĩnh từ tỷ lệ pixel (single-view)
python -m floodwatch calibrate infer-height --class person --segment-px 120 --ref-px 240
```

*Lưu ý Schema 1.0:* `depth.calibrated` chỉ bằng `true` khi nguồn hiệu chuẩn là `cm_check`.

---

## 5. Python CLI — Dữ liệu & Data Quality Gates (`floodwatch data`)

Định nghĩa tại [data.py](src/floodwatch/cli/data.py), [audit.py](src/floodwatch/data/audit.py) và [quality_gates.py](src/floodwatch/data/quality_gates.py):

```powershell
# Audit dữ liệu thô & verify tập đã xử lý
python -m floodwatch data audit all --hash
python -m floodwatch data audit decode --dataset alleyfloodnet
python -m floodwatch data audit dedupe
python -m floodwatch data audit verify

# Chạy Data Quality Gates D1-D5
python -m floodwatch data gates --out out\data_gates.json
python -m floodwatch data gates --detector-name detector --min-train-instances 100 --min-eval-instances 10 --out out\data_gates.json

# Đóng gói tar không nén + sha256sums.txt (Gate D6 cho Colab)
python -m floodwatch data package --datasets water_seg,detector,submergence --out D:\cctv-floodwatch-data\colab_packages
```

### Build các tập dữ liệu chuẩn hóa (`floodwatch data build`)

```powershell
python -m floodwatch data build presence
python -m floodwatch data build water --extra-hard-neg-dir path\to\dry_rain_imgs
python -m floodwatch data build detector
python -m floodwatch data build detector --extended-13class --teacher-model yolo11x.pt --waterline-aug-prob 0.4
python -m floodwatch data build submergence --water-teacher models\v21_edge\water_presence.pt
python -m floodwatch data build odu_cctv
python -m floodwatch data build floodx
python -m floodwatch data build vfloodnet
```

---

## 6. Python CLI — Huấn luyện & Colab (`floodwatch train`)

### 6.1. Huấn luyện từng giai đoạn trên máy cục bộ

```powershell
# Stage 1: Multi-task SegFormer (segformer_b0 / segformer_b1 / segformer_b2)
python -m floodwatch train water --arch segformer_b0 --imgsz 384 --batch 16 --epochs 30 --street-focus --export-onnx --run water_presence_v1

# Stage 2: Unified YOLO11 detector (có rare-oversample cho lớp ít mẫu)
python -m floodwatch train detector --dataset detector --model yolo11n.pt --imgsz 512 --batch 32 --epochs 50 --rare-oversample --copy-paste 0.2 --export-onnx --run detector_v1

# Stage 3: SubmergenceNet (RGBM 4 kênh + 5D geometry + under-call penalty)
python -m floodwatch train submergence --backbone convnext_atto --channels rgbm --use-geom --geom-dim 5 --balance group_band --undercall-weight 0.65 --export-onnx --run submergence_v1
```

### 6.2. Huấn luyện toàn bộ pipeline trên Google Colab ([train_colab.py](colab/train_colab.py))

```bash
# Profile edge (mặc định): SegFormer-B0 + YOLO11n + ConvNeXt-Atto
python colab/train_colab.py \
  --profile edge \
  --stage all \
  --data-dir /content/floodwatch_data \
  --runs-dir /content/drive/MyDrive/floodwatch/runs \
  --out-models /content/drive/MyDrive/floodwatch/models_v1_edge

# Profile standard: SegFormer-B2 + YOLO11m + ConvNeXt-Tiny
python colab/train_colab.py --profile standard --stage all ...
```

---

## 7. Python CLI — Đánh giá & Benchmark (`floodwatch eval` / `audit`)

Chi tiết giải thích từng chỉ số và bảng kết quả `v1.0` xem tại [docs/evaluation/README.md](docs/evaluation/README.md).

```powershell
python -m floodwatch eval water --weights models\v21_edge\water_presence.pt --split test --out out\water_eval_test.json
python -m floodwatch eval presence --weights models\v21_edge\water_presence.pt --out out\presence_eval_test.json
python -m floodwatch eval detector --weights models\v21_edge\detector.pt --split test --imgsz 512 --out out\detector_eval_test.json
python -m floodwatch eval submergence --head models\v21_edge\submergence.pt --out out\submergence_eval_test.json
python -m floodwatch eval flood-rule --min-recall 0.90 --out-config configs\flood_rule.json
python -m floodwatch eval cctv --dataset odu_cctv --scene-config configs\scene\odu_1.json
python -m floodwatch eval cctv-suite --out out\scorecard.json

# Smoke test 20 ảnh test & kiểm tra Schema 1.0
python -m floodwatch audit smoke --models-dir models\v21_edge --runtime trt --limit 20

# Benchmark 50 ảnh đa backend (PyTorch / ONNX / TensorRT FP16)
python -m floodwatch audit bench --models-dir models\v21_edge --out out\benchmark_v21.json --annotate-dir out\v21_bench_annotated
```

---

## 8. Python API (`FloodAnalyzer` & `_floodwatch_engine`)

### 8.1. Dùng `FloodAnalyzer` chuẩn Python (hỗ trợ PyTorch / ONNX / TRT + Scene Config)

```python
from PIL import Image
from floodwatch.config.paths import get_paths
from floodwatch.runtime import flood_rule
from floodwatch.runtime.analyzer import FloodAnalyzer, summary_line
from floodwatch.runtime.fusion import load_config
from floodwatch.runtime.stages import build_registry, load_stages

paths = get_paths()
cfg = dict(load_config())
reg = build_registry("models/v21_edge", paths=paths)
stages = load_stages(device="cuda:0", cfg=cfg, registry=reg, paths=paths, runtime_backend="trt")
rule = flood_rule.load_rule(flood_rule.default_rule_path(stages.versions, paths.configs))

analyzer = FloodAnalyzer(stages.scene, stages.detector, stages.head, fusion_cfg=cfg, rule=rule, versions=stages.versions)

with Image.open("path/to/image.jpg") as im:
    res = analyzer.analyze(im, name="image.jpg")

print(summary_line(res.record))
print(res.record["flood"], res.record["depth"], res.record["level"])
```

### 8.2. Gọi trực tiếp C++20 Dual CUDA Graphs Engine từ Python (`_floodwatch_engine`)
Sau khi biên dịch CMake (mục 9), module `_floodwatch_engine` ([py_module.cpp](engine/bindings/py_module.cpp)) tự động được cài vào `.venv`:

```python
import cv2
import _floodwatch_engine as fw

eng = fw.FloodEngine(
    models_dir="models/v21_edge",
    trt_lib_dir="",             # rỗng = tự tìm nvinfer_10.dll / libnvinfer.so.10
    device_id=0,
    enable_early_exit=True,
    enable_cuda_graphs=True,    # Bật Dual CUDA Graphs (Graph A / Graph B)
    enable_temporal=True,       # Bật TemporalTracker (median 5 + rate clamp + hysteresis)
    max_w=3840,
    max_h=2160,
)

print(f"TRT={eng.trt_version}, DualGraphs={eng.cuda_graphs_active}, Mallocs={eng.arena_malloc_count}")

bgr = cv2.imread("path/to/frame.jpg")  # HWC uint8 contiguous
res = eng.process_frame(bgr, is_bgr=True, t_sec=1.0)
print(
    f"flooded={res['is_flooded']} early_exit={res['early_exit']} "
    f"cm={res['estimate_cm']:.2f} (smoothed={res['smoothed_cm']:.2f}) "
    f"level={res['level_name']} display={res['display_level_name']} "
    f"time={res['total_ms']:.2f}ms (A={res['graph_a_ms']:.2f}ms, B={res['graph_b_ms']:.2f}ms)"
)

eng.reset_temporal()  # Reset trạng thái khi chuyển cảnh / đổi stream
```

Ngoài `FloodEngine`, `_floodwatch_engine` còn export `DeviceArena` và 7 hàm kernel rời (`quality_gate`, `preprocess_wp`, `water_post`, `preprocess_det`, `yolo_decode_nms`, `roi_rgbm_geom`, `depth_fusion`) phục vụ kiểm thử đối chiếu parity từng bước.

---

## 9. C++20 / CUDA / TensorRT 10 Engine (`engine/`)

Thư mục `engine/` là bản triển khai hiệu năng cao bằng **C++20 + CUDA 17 + TensorRT 10** được thiết kế cho triển khai edge với độ trễ cực thấp và **zero-allocation** trong vòng lặp suy luận.

### 9.1. Kiến trúc bên trong `engine/`

```text
engine/
  include/floodwatch/
    types.hpp          # Hằng số kiến trúc, POD structs (FrameView, FloodResult, ...) & build_cdf_basis_cpu()
    device_arena.hpp   # Single-slab GPU DeviceArena + pinned host staging buffer
    kernels.hpp        # Khai báo 7 CUDA kernels
    trt_backend.hpp    # Trình nạp TensorRT 10 dynamic (.engine FP16) gắn thẳng con trỏ DeviceArena
    flood_engine.hpp   # FloodEngine (Dual CUDA Graphs) & TemporalTracker
    c_api.h            # C ABI ổn định (fw_engine_*, fw_arena_*, fw_<kernel>)
  kernels/cuda/
    quality_gate.cu    # Tile 1-pass: brightness mean/var, Laplacian var, dark_fraction, edge_density
    preprocess.cu      # BGR/RGB -> bilinear 384x384 ImageNet (WP) & letterbox 512x512 (Det), FP16 half2 / FP32 float4
    water_post.cu      # Sigmoid + binary mask + warp-reduce water_fraction + logistic flood_rule + early_exit
    yolo_decode_nms.cu # Warp-ballot decode (5376 anchors, 6 classes) + GPU NMS + dedupe + contain + top-12
    roi_rgbm_geom.cu   # Batched 224x224 RGBM 4-kênh (bicubic/bilinear) + 5D geom (water_contact, box_water_ratio)
    depth_fusion.cu    # Shared-mem CDF basis + C5 filter + rider mark + warp quantile inversion + b0-b4
  backends/
    trt_backend.cpp    # Nạp nvinfer_10.dll / libnvinfer.so.10 và 3 engine FP16
  runtime/
    device_arena.cpp   # Cấp phát 1 slab GPU + 1 slab host pinned, tính & upload CDF basis (z_max=250 & 435)
    flood_engine.cpp   # Điều phối Graph A / Graph B & TemporalTracker
    c_api.cpp          # Triển khai C ABI (fw_version = "0.4.0-phase4-cuda-trt10")
  bindings/
    py_module.cpp      # Extension nanobind _floodwatch_engine
  apps/
    floodwatch_edge.cpp # Binary CLI độc lập (stb_image + FFmpeg pipe)
    bench_kernels.cpp   # Microbenchmark 7 CUDA kernels (Gate < 1.500 ms)
```

**Luồng thực thi Dual CUDA Graphs trên 1 khung hình:**
1. Host điền `FrameParams` (`width`, `height`, thông số letterbox YOLO) và copy `frame` vào `h_frame_staging`.
2. **Graph A** (luôn chạy): `H2D` frame + `quality_gate_fused` + `preprocess_wp` + `TRT(water_presence)` + `water_post_reduce` + `D2H(QualityStats, WaterPostOut)`.
3. **Ngắt nhánh ngay trên Host sau Graph A:**
   - Nếu `quality.hard_reject` $\rightarrow$ trả về `ABSTAIN(quality_rejected)`.
   - Nếu `water.early_exit_flag` (ảnh khô) $\rightarrow$ dừng ngay, không chạy Graph B, trả về `NOT FLOODED (b0)`.
4. **Graph B** (chỉ chạy khi khung hình ngập): `preprocess_det` + `TRT(detector)` + `yolo_decode_nms_fused` + `roi_rgbm_geom` + `TRT(submergence, batch=12)` + `analytical_depth_fusion` + `D2H(DepthEstimate, BBox[12])`.
5. Nếu `enable_temporal = true` $\rightarrow$ `TemporalTracker` cập nhật sliding median 5 frame, rate clamp `2.0 cm/s`, và `LevelHysteresis`.

> [!IMPORTANT]
> Các tham số mô hình trong [types.hpp](engine/include/floodwatch/types.hpp) hiện cố định theo bộ **`models/v21_edge`**: `water_presence` (`384×384`), `detector` (`512×512`, `6` lớp, `5376` anchors), `submergence` (`224×224`, `19` bins, `4` nhóm, `geom_dim=5`, `max_objects=12`).

### 9.2. Biên dịch bằng CMake ([CMakeLists.txt](CMakeLists.txt))

```powershell
# Cấu hình (mặc định CUDA arch 86 = Ampere RTX 30xx; đổi sang 75 cho T4, 87 cho Jetson Orin, 89 cho Ada/RTX 40xx)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
# Hoặc chỉ định kiến trúc GPU cụ thể:
# cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86

# Biên dịch toàn bộ targets (floodwatch_core, _floodwatch_engine, floodwatch_edge, bench_kernels)
cmake --build build --config Release
```

Sản phẩm sau khi build nằm tại `build/Release/` (trên Windows):
- `build/Release/floodwatch_edge.exe`
- `build/Release/bench_kernels.exe`
- `build/Release/_floodwatch_engine.cp313-win_amd64.pyd` (được post-build tự động copy vào `.venv\Lib\site-packages\`).

### 9.3. Chuẩn bị 3 file TensorRT `.engine` cho C++ Engine
`TrtBackend` chỉ đọc các file `.engine` đã biên dịch sẵn (`water_presence_fp16.engine`, `detector_fp16.engine`, `submergence_fp16.engine`). Có 2 cách tạo:
- **Cách 1 (khuyến nghị, tự động bằng Python):** chạy bất kỳ lệnh Python nào có `--runtime trt` trên máy đích:
  ```powershell
  python -m floodwatch audit smoke --models-dir models\v21_edge --runtime trt --limit 1
  ```
- **Cách 2 (dùng `trtexec` trên Jetson / Linux / Windows):**
  ```bash
  trtexec --onnx=water_presence.onnx --saveEngine=water_presence_fp16.engine --fp16
  trtexec --onnx=detector.onnx --saveEngine=detector_fp16.engine --fp16
  trtexec --onnx=submergence.onnx --saveEngine=submergence_fp16.engine --fp16 \
    --minShapes=crops:1x4x224x224,groups:1,geom:1x5 \
    --optShapes=crops:4x4x224x224,groups:4,geom:4x5 \
    --maxShapes=crops:12x4x224x224,groups:12,geom:12x5
  ```
  *(Lưu ý: bộ `v21_edge` dùng `geom_dim=5`, nên shape của `geom` là `Bx5`).*

### 9.4. Chạy CLI C++ độc lập `floodwatch_edge` ([floodwatch_edge.cpp](engine/apps/floodwatch_edge.cpp))

```powershell
# 1. Phân tích 1 ảnh hoặc thư mục ảnh (.jpg/.jpeg/.png) với Dual CUDA Graphs + Early-Exit
.\build\Release\floodwatch_edge.exe --models-dir models\v21_edge --input path\to\images --warmup 3

# 2. Chỉ định thư mục chứa nvinfer_10.dll nếu không dùng .venv mặc định
.\build\Release\floodwatch_edge.exe --models-dir models\v21_edge --trt-lib-dir C:\TensorRT\lib --input image.jpg

# 3. Chạy video hoặc RTSP stream qua FFmpeg raw RGB24 pipe (kèm Temporal Smoothing)
.\build\Release\floodwatch_edge.exe --models-dir models\v21_edge --video path\to\video.mp4 --width 1280 --height 720 --temporal
.\build\Release\floodwatch_edge.exe --models-dir models\v21_edge --video "rtsp://camera/stream" --width 1280 --height 720 --temporal

# 4. Chỉ đo FPS (tắt in từng dòng JSONL ra stdout), hoặc tắt CUDA Graphs / Early-Exit để so sánh
.\build\Release\floodwatch_edge.exe --models-dir models\v21_edge --input path\to\images --quiet
.\build\Release\floodwatch_edge.exe --models-dir models\v21_edge --input path\to\images --no-early-exit --no-graphs
```

Mỗi dòng JSON xuất ra `stdout` gồm:
`{"name", "is_flooded", "early_exit", "abstained", "presence", "water_fraction", "score", "has_depth", "estimate_cm", "smoothed_cm", "interval_cm", "level", "display_level", "n_evidence", "graph_a_ms", "graph_b_ms", "total_ms"}`.

### 9.5. Chạy Microbenchmark 7 CUDA Kernels (`bench_kernels`)

```powershell
# Cú pháp: bench_kernels.exe [frame_width] [frame_height] [iters]
.\build\Release\bench_kernels.exe 1280 720 300
```
Đo `mean / p50 / p95 / min (us)` cho cả 7 kernel (`quality_gate_fused`, `preprocess_wp`, `water_post_reduce`, `preprocess_det`, `yolo_decode_nms_fused`, `roi_rgbm_geom`, `analytical_depth_fusion`) và kiểm tra cổng tổng thời gian `< 1.500 ms` cho cả FP16 `half2` lẫn FP32 `float4`.

### 9.6. Nhúng vào code C++20 của bạn ([flood_engine.hpp](engine/include/floodwatch/flood_engine.hpp))

Link với target `floodwatch_core` và `CUDA::cudart_static` trong CMake:

```cpp
#include "floodwatch/flood_engine.hpp"
#include <cstdio>

int main() {
    floodwatch::EngineConfig cfg{};
    cfg.models_dir = "models/v21_edge";
    cfg.device_id = 0;
    cfg.enable_early_exit = true;
    cfg.enable_cuda_graphs = true;
    cfg.enable_temporal = true;
    cfg.max_frame_width = 1920;
    cfg.max_frame_height = 1080;

    floodwatch::FloodEngine engine(cfg);

    // Con trỏ ảnh HWC uint8 trên CPU (is_bgr = 1 nếu đọc từ OpenCV cv::Mat)
    const uint8_t* bgr_ptr = /* ... */;
    floodwatch::FrameView fv{bgr_ptr, 1280, 720, 3, 1280 * 3, /*is_bgr=*/1};

    const floodwatch::FloodResult r = engine.process_frame(fv, /*t_sec=*/0.0);
    if (!r.abstained && r.is_flooded && r.has_depth) {
        std::printf("FLOODED ~%.1f cm [%.1f - %.1f] level b%d (%.2f ms)\n",
                    r.estimate_cm, r.depth.p10_cm, r.depth.p90_cm, r.display_level_id, r.total_ms);
    }
    return 0;
}
```

### 9.7. Nhúng vào C / Rust / Go / FFI qua C ABI ([c_api.h](engine/include/floodwatch/c_api.h))

```c
#include "floodwatch/c_api.h"
#include <stdio.h>

int run_c_example(const uint8_t* rgb_data, int32_t w, int32_t h) {
    fw_engine_options_t opts = {
        .models_dir = "models/v21_edge",
        .trt_lib_dir = "",
        .device_id = 0,
        .enable_early_exit = 1,
        .enable_temporal = 1,
        .enable_cuda_graphs = 1,
        .max_frame_width = 1920,
        .max_frame_height = 1080
    };
    fw_engine_t* eng = fw_engine_create(&opts);
    if (!eng) return 1;

    fw_frame_view_t fv = { rgb_data, w, h, 3, w * 3, 0 };
    fw_flood_result_t res;
    if (fw_engine_process_frame(eng, &fv, 0.0, &res) == 0) {
        printf("flooded=%d cm=%.2f level=b%d total_ms=%.2f\n",
               res.is_flooded, res.estimate_cm, res.display_level_id, res.total_ms);
    }
    fw_engine_reset_temporal(eng);
    fw_engine_destroy(eng);
    return 0;
}
```

Ngoài API end-to-end (`fw_engine_*`), `c_api.h` còn export `fw_version()`, `fw_arena_create/destroy`, và 7 hàm kernel rời (`fw_quality_gate`, `fw_preprocess_wp`, `fw_water_post`, `fw_preprocess_det`, `fw_yolo_decode_nms`, `fw_roi_rgbm_geom`, `fw_depth_fusion`).

---

## 10. Kiểm thử, Parity & Xử lý lỗi thường gặp

### 10.1. Chạy Lint, Unit Tests & Parity Tests

```powershell
# Kiểm tra lint
python -m ruff check src tests colab

# Unit & integration tests (không yêu cầu checkpoint/GPU nặng)
python -m pytest -m "not needs_models"

# Smoke test với checkpoint thật
python -m pytest -m needs_models -v

# Parity tests: đối chiếu từng CUDA kernel & Dual CUDA Graph engine với Python/NumPy
python -m pytest tests\parity\test_kernel_parity.py -v
python -m pytest tests\parity\test_engine_e2e_parity.py -v -s
```

### 10.2. Xử lý lỗi thường gặp

| Thông báo lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `Failed to load nvinfer_10.dll` / `libnvinfer.so.10` | C++ `TrtBackend` không tìm thấy thư viện TensorRT 10 | Cài `uv pip install -e ".[trt]"`, hoặc truyền `--trt-lib-dir <dir>` / set `$env:TENSORRT_LIB_DIR` trỏ tới thư mục chứa DLL TensorRT 10. |
| `Cannot open TensorRT engine file: .../water_presence_fp16.engine` | Chưa có 3 file `*_fp16.engine` trong `--models-dir` | Chạy `python -m floodwatch audit smoke --models-dir models\v21_edge --runtime trt --limit 1` hoặc build bằng `trtexec` (xem mục 9.3). |
| `TensorRT failed to deserialize engine` | File `.engine` được build trên GPU kiến trúc khác hoặc phiên bản TensorRT khác | Xóa các file `*_fp16.engine` cũ và build lại trên chính GPU/TensorRT đang chạy. |
| `required checkpoint(s) not found` (`ModelNotFoundError`) | Sai `FLOODWATCH_MODELS` hoặc thiếu file khai báo trong `manifest.json` | Kiểm tra `$env:FLOODWATCH_MODELS` hoặc truyền đúng `--models-dir models\v21_edge`. |
| `cuda_graphs_active == False` trong C++ | Đang chạy `--no-graphs` hoặc kích thước đầu vào vượt `max_frame_width × max_frame_height` | Tăng `max_frame_width` / `max_frame_height` trong `EngineConfig` (mặc định `3840×2160`). |
