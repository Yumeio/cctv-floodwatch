# Báo cáo So sánh Hiệu năng & Benchmark FloodWatch (`BENCHMARK.md`)

Tài liệu này tổng hợp và so sánh trực tiếp hiệu năng **tốc độ (FPS / độ trễ)**, **bộ nhớ**, **độ tương đương (parity)** và **chất lượng mô hình** qua các backend (`PyTorch CPU/CUDA`, `ONNX CPU/CUDA`, `Python TensorRT FP16`, **`C++20 Dual CUDA Graphs + TensorRT 10`**) và các phiên bản pipeline (`legacy 4-model` $\rightarrow$ `Hybrid` $\rightarrow$ `v1-rc` $\rightarrow$ **`v1.0 Edge`**).

---

## 1. Môi trường & Dữ liệu đo chuẩn

- **Phần cứng đo thực tế:** `NVIDIA GeForce RTX 3050 Laptop GPU` (Kiến trúc Ampere `SM 8.6`), Windows, Python `3.13.5`, TensorRT `10`.
- **Tập chuẩn `Batch-50`** (`select_batch_50()` trong [benchmark.py](src/floodwatch/audit/benchmark.py)): **50 ảnh thực tế** gồm **25 ảnh ngập** (`15` FloodDET + `5` Sazara + `5` AlleyFloodNet) và **25 ảnh không ngập** (`20` AlleyFloodNet non-flooded + `5` STURM Level0).
- **Chuỗi video CCTV `ODU-1`:** `239` khung hình (`512×384`), chạy end-to-end với `TemporalDepthFilter` + `LevelHysteresis` + `FloodEventDetector`.
- **Microbenchmark CUDA Kernels:** ảnh `1280×720` RGB, `30` vòng warmup + `300` vòng đo (`N = 12` bounding boxes).

---

## 2. So sánh tổng hợp theo Backend Runtime (`v1.0 Edge` — Batch-50)

Số liệu Python trích từ [out/benchmark_v21.json](out/benchmark_v21.json) (chạy độc lập từng profile với `early_exit=True`); số liệu **C++20 Dual-Graph TRT10** đo trực tiếp qua [test_engine_e2e_parity.py](tests/parity/test_engine_e2e_parity.py) trên cùng tập 50 ảnh và cùng thư mục `models/v21_edge/`:

| Runtime / Engine | Thiết bị | FPS $\uparrow$ | Wall 50 ảnh (ms) | Mean (ms) | P50 (ms) | P95 (ms) | Early-Exit | Accuracy (POS / NEG) | Tăng tốc vs PyTorch CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_cpu` (Python) | `cpu` | 5.14 | 9,723.0 | 194.44 | 192.58 | 309.49 | 21/50 (42%) | 96.00% (`25/25`, `23/25`) | `1.00×` |
| `onnx_cpu` (Python) | `cpu` | 6.54 | 7,641.0 | 152.82 | 145.11 | 260.92 | 21/50 (42%) | 96.00% (`25/25`, `23/25`) | `1.27×` |
| `pytorch_cuda` (Python) | `cuda:0` | 20.66 | 2,420.0 | 48.39 | 40.20 | 98.80 | 21/50 (42%) | 96.00% (`25/25`, `23/25`) | `4.02×` |
| `onnx_cuda` (Python) | `cuda:0` | 23.78 | 2,103.0 | 42.06 | 34.96 | 112.86 | 21/50 (42%) | 96.00% (`25/25`, `23/25`) | `4.63×` |
| `trt_fp16` (Python standalone) | `cuda:0` | 33.45 | 1,495.0 | 29.89 | 25.56 | 66.84 | 21/50 (42%) | 96.00% (`25/25`, `23/25`) | `6.51×` |
| **`C++20 Dual-Graph TRT10`** (`FloodEngine`) | **`cuda:0`** | **97.54** | **512.6** | **10.24** | **13.31** | **14.79** | **21/50 (42%)** | **96.00% (`25/25`, `23/25`)** | **`18.98×`** |

### Nhận xét kỹ thuật
1. **`C++20 Dual-Graph TRT10` vượt trội tuyệt đối về cả thông lượng lẫn độ ổn định đuôi (P95):**
   - Nhanh gấp **2.92×** so với `Python trt_fp16` chạy độc lập (`97.54 FPS` vs `33.45 FPS`) và gấp **18.98×** so với `PyTorch CPU`.
   - Độ trễ **P95 giảm 4.52×** (từ `66.84 ms` xuống chỉ **`14.79 ms`**) vì toàn bộ tiền/hậu xử lý chạy thẳng trên GPU qua 7 CUDA kernels trong 1 slab bộ nhớ cố định (`DeviceArena`) và được gom vào **2 CUDA Graphs** (`Graph A = 4.74 ms`, `Graph B = 5.11 ms` trung bình), triệt tiêu overhead gọi Python/PIL/NumPy/OpenCV từng ảnh.
2. **Độ tương đương (Parity) giữa C++ Engine và Python TensorRT FP16** (đo trong [test_engine_e2e_parity.py](tests/parity/test_engine_e2e_parity.py)):
   - **Quyết định có/không ngập (`flood_match`):** `50/50` (**100.0%** trùng khớp).
   - **Cấp độ ngập `b0–b4` (`level_match`):** `48/50` (**96.0%** trùng khớp).
   - **Sai số độ sâu (`depth_mae` trên `23` ảnh có depth):** `1.47 cm`.
   - **Parity từng CUDA kernel rời** ([test_kernel_parity.py](tests/parity/test_kernel_parity.py)): **`22/22` test passed** (`2.94 s`).
3. *Lưu ý minh bạch về phép đo cùng tiến trình:* Khi chạy `Python trt_fp16` ngay sau `C++ FloodEngine` trong cùng tiến trình pytest của `test_engine_e2e_parity.py`, Python TRT bị tụt xuống `7.41 FPS` (`134.93 ms`) do 2 TensorRT runtime context cùng giữ GPU trong một process; vì vậy con số đại diện chính xác cho Python `trt_fp16` là phép đo độc lập **`33.45 FPS` (`29.89 ms`)** trong [out/benchmark_v21.json](out/benchmark_v21.json).

---

## 3. Phân rã độ trễ từng giai đoạn (Python Stage Breakdown)

Số liệu trung bình mỗi ảnh (ms) từ [out/benchmark_v21.json](out/benchmark_v21.json) (`early_exit = 21/50`):

| Profile | Thời gian load (s) | Tổng Mean (ms) | Stage 1: `water_presence` (ms) | Stage 2: `detector` (ms) | Stage 3: `submergence` (ms) | Phần còn lại (I/O, fusion, rule) |
|---|---:|---:|---:|---:|---:|---:|
| `pytorch_cpu` | 4.719 | 194.44 | 131.87 | 28.99 | 16.93 | 16.65 |
| `onnx_cpu` | 0.425 | 152.82 | 92.54 | 20.18 | 21.88 | 18.22 |
| `pytorch_cuda` | 1.027 | 48.39 | 17.40 | 10.72 | 6.97 | 13.30 |
| `onnx_cuda` | 0.391 | 42.06 | 16.12 | 6.62 | 8.16 | 11.16 |
| `trt_fp16` | 0.437 | 29.89 | 10.74 | 4.75 | 3.91 | 10.49 |

> **Điểm nghẽn ở Python:** Trên `trt_fp16`, tổng thời gian 3 model GPU chỉ mất `19.40 ms` (`10.74 + 4.75 + 3.91`), nhưng chi phí host-side (resize PIL, chuyển tensor CPU$\leftrightarrow$GPU, lọc bằng chứng NumPy, analytical CDF) chiếm tới **`10.49 ms` (~35% tổng latency)**. Đây chính là phần mà **C++20 `DeviceArena` + 7 CUDA Kernels + Dual CUDA Graphs** cắt giảm gần như về 0.

---

## 4. Microbenchmark 7 CUDA Kernels (`bench_kernels.exe` — 1280×720 RGB)

Đo trực tiếp bằng `.\build\Release\bench_kernels.exe 1280 720 300` trên **NVIDIA GeForce RTX 3050 Laptop GPU (SM 8.6)**:
- **Single-Slab Memory Footprint:** `29.81 MB` device slab (`1 cudaMalloc`), `7.91 MB` pinned host slab (`1 cudaHostAlloc`), `0` cấp phát động trong vòng lặp.

| CUDA Kernel | Chức năng | Mean (µs) | P50 (µs) | P95 (µs) | Min (µs) |
|---|---|---:|---:|---:|---:|
| `quality_gate_fused` | Thống kê độ sáng, phương sai, Laplacian blur, biên | 150.5 | 149.5 | 167.8 | 139.3 |
| `preprocess_wp` **(FP16 `half2`)** | Resize bilinear `384×384` + ImageNet norm | **85.3** | 81.9 | 94.2 | 77.8 |
| `preprocess_wp` (FP32 `float4`) | Resize bilinear `384×384` + ImageNet norm | 107.6 | 106.5 | 113.7 | 99.3 |
| `water_post_reduce` | Sigmoid + binary mask + warp-reduce `water_fraction` + `flood_rule` | 57.2 | 34.8 | 123.9 | 20.4 |
| `preprocess_det` **(FP16 `half2`)** | Letterbox `512×512` + `/255.0` | **44.7** | 32.8 | 82.9 | 29.7 |
| `preprocess_det` (FP32 `float4`) | Letterbox `512×512` + `/255.0` | 52.6 | 44.8 | 95.2 | 41.0 |
| `yolo_decode_nms_fused` | Warp-ballot decode + GPU NMS + dedupe + contain + top-12 | 59.9 | 51.2 | 98.3 | 30.7 |
| `roi_rgbm_geom` **(N=12, FP16)** | Crop `224×224` RGBM 4 kênh + 5D geometry | **205.8** | 214.0 | 233.5 | 159.7 |
| `roi_rgbm_geom` (N=12, FP32) | Crop `224×224` RGBM 4 kênh + 5D geometry | 252.0 | 255.0 | 277.5 | 210.9 |
| `analytical_depth_fusion` | Shared-mem 256-pt CDF + C5 filter + rider mark + `b0–b4` | 176.2 | 185.3 | 188.4 | 118.6 |
| **Tổng 7 Kernels (FP16 `half2` IO)** | **Gate `< 1.500 ms`** | **0.780 ms** | — | — | **PASS** |
| **Tổng 7 Kernels (FP32 `float4` IO)** | **Gate `< 1.500 ms`** | **0.856 ms** | — | — | **PASS** |

---

## 5. So sánh qua các thế hệ Pipeline (`legacy` vs `Hybrid` vs `v1-rc` vs `v1.0`)

### 5.1. Tốc độ & Độ chính xác trên Batch-50 ([out/benchmark.json](out/benchmark.json), [out/benchmark_v21.json](out/benchmark_v21.json))

| Thế hệ & Cấu hình | Models / Ghi chú | FPS $\uparrow$ | Mean (ms) | Acc | POS / NEG |
|---|---|---:|---:|---:|---:|
| `legacy_pytorch_cpu` (baseline) | 4 model rời cũ (`presence`, `water`, `det_a`, `submergence` RGB) | 6.67 | 149.82 | 94.00% | `25/25`, `22/25` |
| `legacy_pytorch_cuda` (baseline) | 4 model rời cũ trên CUDA | 12.16 | 82.21 | 94.00% | `25/25`, `22/25` |
| `hybrid_trt_fp16` | legacy scene + `det_a` + `coco` + ConvNeXt-Atto TRT | 12.13 | 82.43 | 94.00% | `25/25`, `22/25` |
| `v1_rc_trt_fp16` (`models_v2_edge`) | SegFormer-B0 + YOLO11n + ConvNeXt-Atto RGB (chưa early-exit) | 28.06 | 35.64 | 96.00% | `25/25`, `23/25` |
| `v1_trt_fp16` (`models/v21_edge`, Python) | Fine-tuned WP + Detector + RGBM/5D Submergence + Early-Exit | 33.45 | 29.89 | 96.00% | `25/25`, `23/25` |
| **`v1 C++20 Dual-Graph TRT10`** | **`models/v21_edge` + CUDA kernels + Dual CUDA Graphs** | **97.54** | **10.24** | **96.00%** | **`25/25`, `23/25`** |

### 5.2. Video CCTV `ODU-1` (`239` frames — [out/result.log](out/result.log))

| Chế độ | Thời gian chạy | FPS $\uparrow$ | Khung ngập | Độ sâu min / max | Số sự kiện |
|---|---:|---:|---:|---|---|
| `hybrid/trt` (`legacy/trt`) | 15.29 s | 15.64 | `239/239` | `0.00 / 7.89 cm` (`scene_distilled`) | `1` |
| **`v1/trt`** | **11.27 s** | **21.20** | `239/239` | `0.00 / 7.89 cm` (`scene_distilled`) | `1` (`1.36×` nhanh hơn) |

---

## 6. So sánh tiến hóa chất lượng Model qua các lần huấn luyện (`v1.0`)

### 6.1. Detector (`YOLO11n`, `512×512`, Test `1,245` ảnh)
| Phiên bản | Thiết lập chính | `mAP@50` | `mAP@50-95` | `person` AP50 | `bicycle` AP50 | `car` AP50 | `bus` AP50 | `truck` AP50 | `motorcycle` AP50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `detector_v2` (initial) | Resume ban đầu (`models/v21/detector_v2_initial_metrics.json`) | 0.6427 | 0.4508 | 0.8678 | 0.7853 | 0.7394 | 0.6965 | 0.3433 | 0.4236 |
| `detector_v2` (Colab 50ep) | Cosine LR, `patience=30` (`models/v21/detector_v2/metrics.json`) | **0.7451** | **0.5894** | 0.9016 | **0.9206** | **0.8442** | **0.7998** | **0.6174** | 0.3870 |
| **`detector_v21_fix` (Local)** | Fine-tune `rare_oversample` + `copy_paste=0.2` ([metrics.json](runs/detector_v21_fix/metrics.json)) | 0.7342 | 0.5795 | **0.9030** | 0.9184 | 0.8433 | 0.7843 | 0.5215 | **0.4345** *(Val: 0.6502)* |

### 6.2. SubmergenceNet (`ConvNeXt-Atto`, RGBM + 5D Geom, FloodDET Test `3,954` crops)
| Phiên bản | Hyperparameters chính | `f_MAE` $\downarrow$ | `Cover80` | `Exact` | `Within-1` | `Under-call >= 2` $\downarrow$ | `Recall B4 (>85cm)` | Gate G2 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `submergence_v2` (initial) | `batch=128`, `lr=2e-4`, `balance=group_band`, `undercall=0.35` | — | — | **70.79%** | 92.89% | 2.05% | 38.46% | **FAIL** (`B4 < 60%`) |
| **`submergence_v2` (Shipped)** | `batch=64`, `lr=1.5e-4`, `balance=level`, `undercall=0.65` | **0.0282** | **88.95%** | 70.33% | **93.68%** | **1.26%** | **64.10%** | **PASS** |

---

## 7. Tái lập các Benchmark

```powershell
# 1. Benchmark Python đa backend (PyTorch / ONNX / TensorRT FP16)
python -m floodwatch audit bench --models-dir models\v21_edge --out out\benchmark_v21.json

# 2. Microbenchmark 7 CUDA Kernels (Gate < 1.500 ms)
.\build\Release\bench_kernels.exe 1280 720 300

# 3. Benchmark & Parity C++20 Dual-Graph TRT10 vs Python TRT10 trên Batch-50
python -m pytest tests\parity\test_engine_e2e_parity.py -v -s

# 4. Chạy trực tiếp CLI C++ độc lập đo throughput thuần trên thư mục ảnh
.\build\Release\floodwatch_edge.exe --models-dir models\v21_edge --input path\to\images --warmup 3 --quiet
```
