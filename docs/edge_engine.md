# FloodWatch — C++20 + CUDA + TensorRT 10 Edge Engine

Tài liệu kỹ thuật cho **Online Edge Plane** (`engine/`): engine suy luận thuần **C++20 + CUDA + TensorRT 10** không phụ thuộc PyTorch, PIL hay Ultralytics khi chạy thực tế, sử dụng kiến trúc **Single-Slab DeviceArena**, **Dual CUDA Graphs**, và các **CUDA Kernel Operators** tối ưu kiểu LLM Inference Engine.

---

## 1. Kiến trúc tổng quan

```text
Host Frame (HWC uint8 RGB/BGR)
  └─► H2D Async (Pinned Staging -> DeviceArena::d_frame_in)
        │
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Graph A (Dry / Gate Path)                                           │
  │   quality_gate ──► preprocess_wp ──► TRT(water_presence) ──► water_post
  └─────────────────────────────────────────────────────────────────────┘
        │
        ├─ quality.hard_reject == 1 ──────────────────► ABSTAIN (quality_rejected)
        ├─ early_exit_flag == 1 (dry frame) ──────────► NOT FLOODED (level = b0)
        │
        ▼ (wet / uncertain frame)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Graph B (Wet Full Path)                                             │
  │   preprocess_det ──► TRT(detector) ──► yolo_decode_nms              │
  │     ──► roi_rgbm_geom ──► TRT(submergence) ──► depth_fusion         │
  └─────────────────────────────────────────────────────────────────────┘
        │
        ▼
  TemporalTracker (optional: median filter + rate clamp + hysteresis) ──► FloodResult
```

### Nguyên tắc thiết kế cốt lõi
1. **Zero-Allocation Hot Loop**: `DeviceArena` cấp phát đúng **1 slab GPU** (`cudaMalloc`) và **1 slab pinned host** (`cudaHostAlloc`) lúc khởi tạo; `0` lần cấp phát/giải phóng bộ nhớ GPU trong suốt vòng lặp xử lý frame.
2. **Vectorized & Warp-Primitive CUDA Kernels**:
   - Đọc/ghi 128-bit (`uchar4`, `float4`) và `half2` coalesced theo warp.
   - Reductions dùng warp-shuffle (`__shfl_down_sync`) và stream compaction dùng `__ballot_sync` + `__popc`.
   - Fuse chuyển đổi màu (BGR/RGB), resize/letterbox, chuẩn hóa ImageNet, chuyển layout HWC → NCHW và cast FP16/FP32 ghi thẳng vào input binding buffer của TensorRT.
3. **Dual CUDA Graphs**:
   - `Graph A` và `Graph B` được capture một lần duy nhất lúc khởi tạo `FloodEngine`.
   - Tham số kích thước ảnh (`FrameParams`) cập nhật qua buffer device cố định `d_frame_params`, cho phép xử lý nhiều độ phân giải khác nhau mà không cần recapture CUDA Graph.

---

## 2. Cấu trúc thư mục `engine/`

| Thành phần | Đường dẫn | Vai trò |
|---|---|---|
| Types & CDF CPU helper | [types.hpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/include/floodwatch/types.hpp) | POD structs (`FrameView`, `FrameParams`, `QualityStats`, `WaterPostOut`, `BBox`, `DepthEstimate`, `FloodResult`, `ObjectTableConst`) và `build_cdf_basis_cpu`. |
| Single-Slab Memory Arena | [device_arena.hpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/include/floodwatch/device_arena.hpp), [device_arena.cpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/runtime/device_arena.cpp) | Quản lý 1 slab GPU căn lề 256-byte + pinned host staging + upload bảng CDF basis. |
| CUDA Kernels | [kernels.hpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/include/floodwatch/kernels.hpp) | Khai báo launcher cho 7 kernel CUDA. |
| Quality Gate | [quality_gate.cu](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/kernels/cuda/quality_gate.cu) | 1-pass shared-memory tile (`32x8` + halo), `uchar4` load, 15-bit fixed-point grayscale, tích lũy integer gốc, warp-shuffle reduction tính `brightness_mean`, `brightness_var`, `laplacian_var`, `dark_fraction`, `edge_density`. |
| Preprocess (WP & Det) | [preprocess.cu](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/kernels/cuda/preprocess.cu) | `preprocess_wp` (PIL-exact anti-aliased bilinear 384×384 + ImageNet norm) và `preprocess_det` (letterbox 512×512 + pad `114/255`), xuất `float4` (FP32) hoặc `half2` (FP16). |
| Water Post & Flood Rule | [water_post.cu](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/kernels/cuda/water_post.cu) | Vectorized `float4` sigmoid + `uchar4` mask + warp-reduce `water_fraction` + logistic `flood_rule` + `early_exit_flag`. |
| YOLO Decode & NMS | [yolo_decode_nms.cu](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/kernels/cuda/yolo_decode_nms.cu) | `__ballot_sync` + `__popc` confidence compaction, bitonic sort trong shared memory, per-class NMS/dedupe, `suppress_contained_vehicles`, chọn top-12 và ghi `d_groups`. |
| Batched ROI RGBM + Geom | [roi_rgbm_geom.cu](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/kernels/cuda/roi_rgbm_geom.cu) | Multi-CTA (`grid=(max_slots, 4)`) tính `water_contact` & `box_water_ratio` (5D geom) + bicubic RGB + `ImageOps.fit` mask xuất `[N, 4, 224, 224]`. |
| Analytical Depth Fusion | [depth_fusion.cu](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/kernels/cuda/depth_fusion.cu) | Single-CTA 256 threads nạp `d_cdf_basis` vào `__shared__`, lọc C5, gắn cờ `is_rider`, tổng hợp `cdf_mix[256]`, nghịch đảo `[p10, p50, p90]` bằng 1 warp (`__ballot_sync`), ánh xạ `b0–b4`. |
| TensorRT 10 Backend | [trt_backend.hpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/include/floodwatch/trt_backend.hpp), [trt_backend.cpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/backends/trt_backend.cpp) | Dynamic load `nvinfer_10.dll` / `libnvinfer.so.10`, nạp 3 `.engine` từ `models/v21_edge/`, bind trực tiếp vào `DeviceArena`. |
| Dual-Graph Orchestrator | [flood_engine.hpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/include/floodwatch/flood_engine.hpp), [flood_engine.cpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/runtime/flood_engine.cpp) | Capture & launch `Graph A` / `Graph B`, `TemporalTracker` (median window + rate clamp + hysteresis). |
| C ABI & Python Binding | [c_api.h](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/include/floodwatch/c_api.h), [c_api.cpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/runtime/c_api.cpp), [py_module.cpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/bindings/py_module.cpp) | `extern "C"` API và module Python `_floodwatch_engine` qua `nanobind`. |
| Standalone Apps | [bench_kernels.cpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/apps/bench_kernels.cpp), [floodwatch_edge.cpp](file:///c:/Users/Tuand/OneDrive/Desktop/cctv/cctv-floodwatch/engine/apps/floodwatch_edge.cpp) | Microbenchmark `cudaEvent_t` và CLI edge độc lập (ảnh/thư mục/video/RTSP qua FFmpeg). |

---

## 3. Hướng dẫn Build (Windows / MSVC + CUDA + TensorRT 10)

### Yêu cầu
- CUDA Toolkit (`>= 12.x`, đã kiểm thử với CUDA 12.9)
- CMake (`>= 3.24`) + Visual Studio 2022 (MSVC C++20)
- Python `.venv` đã cài `nanobind` và `tensorrt` (`nvinfer_10.dll` nằm trong `.venv/Lib/site-packages/tensorrt_libs`)

### Lệnh Build
```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release --parallel
```

Sau khi build xong:
- Module Python `_floodwatch_engine` tự động được copy vào `.venv/Lib/site-packages/`.
- Hai binary C++ nằm tại `build/Release/bench_kernels.exe` và `build/Release/floodwatch_edge.exe`.

---

## 4. Hướng dẫn sử dụng

### 4.1. Chạy Standalone C++ CLI (`floodwatch_edge.exe`)
```powershell
# Suy luận 1 ảnh hoặc cả thư mục ảnh (xuất JSONL)
.\build\Release\floodwatch_edge.exe --models-dir models/v21_edge --input path\to\image_or_dir

# Chạy stream video / RTSP qua FFmpeg raw pipe với temporal smoothing
.\build\Release\floodwatch_edge.exe --models-dir models/v21_edge --video rtsp://... --width 1280 --height 720 --temporal
```

### 4.2. Chạy Microbenchmark CUDA Kernels (`bench_kernels.exe`)
```powershell
.\build\Release\bench_kernels.exe 1280 720 300
```

### 4.3. Gọi từ Python (`_floodwatch_engine`)
```python
import numpy as np
import _floodwatch_engine as fw

engine = fw.FloodEngine(
    models_dir="models/v21_edge",
    enable_early_exit=True,
    enable_cuda_graphs=True,
    enable_temporal=False,
)
frame_rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
res = engine.process_frame(frame_rgb, is_bgr=False, t_sec=0.0)
print(res["is_flooded"], res["level_name"], res["estimate_cm"], res["total_ms"])
```

---

## 5. Kết quả Kiểm thử & Hiệu năng (RTX 3050 Laptop GPU, SM 8.6)

### 5.1. Microbenchmark Kernels (`1280x720`, 300 iterations)
- `quality_gate`: `223.4 µs`
- `preprocess_wp`: `95.1 µs` (FP16 `half2`) / `126.0 µs` (FP32 `float4`)
- `water_post`: `96.0 µs`
- `preprocess_det`: `48.9 µs` (FP16 `half2`) / `70.1 µs` (FP32 `float4`)
- `yolo_decode_nms`: `80.3 µs`
- `roi_rgbm_geom` (`N=12`): `203.3 µs` (FP16) / `259.9 µs` (FP32)
- `depth_fusion`: `161.2 µs`
- **Tổng thời gian 7 kernels**: **`0.908 ms` (FP16)** / **`1.017 ms` (FP32)** (đạt gate `< 1.500 ms`).

### 5.2. End-to-End 50-Image Benchmark (`models/v21_edge`)
- **C++20 Dual-Graph TRT10 (`FloodEngine`)**: **96.78 FPS** (`10.32 ms/frame` mean, `13.66 ms` P50), Accuracy **96.00%** (`POS 25/25`, `NEG 23/25`), Early-Exit `21/50`.
- **Python TensorRT FP16 (Golden Reference)**: **9.95 FPS** (`100.46 ms/frame`), Accuracy **96.00%**.
- **Parity**: `50/50 (100.0%)` khớp `is_flooded`, `48/50 (96.0%)` khớp cấp độ `b0–b4`, `depth_mae = 1.47 cm`.

### 5.3. Parity & Unit Tests
```powershell
.venv\Scripts\python.exe -m pytest tests/parity/test_kernel_parity.py -v
.venv\Scripts\python.exe -m pytest tests/parity/test_engine_e2e_parity.py -v
.venv\Scripts\ruff.exe check src tests
```
