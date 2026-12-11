# Tài liệu Cấu hình Hệ thống FloodWatch (`CONFIG.md`)

Tài liệu này mô tả chi tiết toàn bộ các file cấu hình JSON/CSV trong thư mục [configs/](configs/), cấu trúc `manifest.json` của model, biến môi trường đường dẫn, các hằng số ngưỡng đạt chuẩn (**Gates**), và tham số xử lý theo thời gian (**Temporal**).

---

## 1. Biến môi trường & Cơ chế phân giải đường dẫn

Định nghĩa tại [paths.py](src/floodwatch/config/paths.py). Tất cả đường dẫn mặc định có thể ghi đè qua biến môi trường:

| Biến môi trường | Giá trị mặc định | Vai trò |
|---|---|---|
| `FLOODWATCH_ROOT` | Thư mục gốc repo (`cctv-floodwatch`) | Gốc phân giải đường dẫn tương đối |
| `FLOODWATCH_DATA` | `<root>/data` (nếu không tồn tại sẽ fallback sang `D:/cctv-floodwatch-data` nếu có) | Chứa `raw/`, `processed/`, `manifests/` |
| `FLOODWATCH_MODELS` | `<root>/models` | Gốc chứa checkpoint, ONNX, TensorRT `.engine`, `manifest.json` |
| `FLOODWATCH_CONFIGS` | `<root>/configs` | Gốc chứa các file cấu hình JSON |
| `FLOODWATCH_RUNS` | `<root>/runs` | Gốc lưu log và checkpoint huấn luyện |
| `FLOODWATCH_REPORTS` | `<root>/reports` | Gốc lưu báo cáo kiểm thử (`smoke_test.json`, ...) |

Hàm `resolve_asset(rel_or_abs)` sẽ kiểm tra theo thứ tự: đường dẫn tuyệt đối $\rightarrow$ `<ROOT>/<path>` $\rightarrow$ ánh xạ tiền tố `models/`, `configs/`, `data/`, `runs/`, `reports/` sang biến môi trường tương ứng.

### Sơ đồ các file trong `configs/`

```text
configs/
  levels.json                  # Thang 5 mức ngập b0-b4 theo cm
  object_tables.json           # 19 bins f, nhóm vật thể, priors chiều cao, label schemes
  fusion.json                  # Early-exit, trọng số fusion, bộ lọc bằng chứng C5, detector classes
  flood_rule.json              # Quy tắc quyết định ngập 2 tín hiệu + contradiction guards
  calibration/
    odu_1.json                 # Hiệu chuẩn power-law + two-regime cho camera ODU-1
    odu_1_threshold_map.npz    # Bản đồ ngưỡng ướt/khô theo pixel của ODU-1
  scene/
    odu_1.json                 # Cấu hình chạy riêng cho camera ODU-1
    odu_1_references.json      # Điểm mốc tĩnh trên mặt đường ODU-1
    example_marks.json         # Mẫu cấu hình camera có thước/cọc đo tĩnh
    example_marks_references.json
  cm_check/
    labels_template.csv        # Mẫu CSV gán nhãn độ sâu cm đối chứng thực tế
  label_audit/
    corrected_labels.csv       # Nhãn đã hiệu đính sau audit
    unsure_items.csv           # Danh sách mẫu cần kiểm tra lại
    summary.json               # Thống kê kết quả label audit (330 mẫu)
```

---

## 2. Thang cấp độ ngập (`configs/levels.json`)

File [configs/levels.json](configs/levels.json) được nạp bởi `DepthScale.from_json()` ([scale.py](src/floodwatch/domain/scale.py)) để quy đổi `depth.estimate_cm` thành `level` (`b0–b4`). Có thể chỉnh ngưỡng trực tiếp tại đây **mà không cần huấn luyện lại model**.

```json
{
  "version": 1,
  "note": "Level is derived from centimetres; change thresholds here, no retraining needed.",
  "upper_edges_cm": [0.0, 10.0, 42.5, 85.0],
  "names": ["b0", "b1", "b2", "b3", "b4"],
  "labels_vi": ["Không ngập", "Nhẹ", "Vừa", "Nặng", "Rất nặng"]
}
```

| Trường | Kiểu | Quy tắc ánh xạ (`level_of_cm`) |
|---|---|---|
| `upper_edges_cm` | `float[4]` | Biên trên từng mức: `b0` (`<= 0.0`), `b1` (`(0.0, 10.0]`), `b2` (`(10.0, 42.5]`), `b3` (`(42.5, 85.0]`), `b4` (`> 85.0`) |
| `names` | `string[5]` | Mã cấp độ chuẩn trong Schema 1.0 (`len(names) == len(upper_edges_cm) + 1`) |
| `labels_vi` | `string[5]` | Nhãn tiếng Việt tương ứng dùng cho hiển thị/báo cáo |

---

## 3. Bảng vật thể, Chiều cao chuẩn & Bins (`configs/object_tables.json`)

File [configs/object_tables.json](configs/object_tables.json) được nạp động bởi `ObjectTables.from_json()` ([tables.py](src/floodwatch/domain/tables.py)). Khi thêm hoặc đổi thứ tự nhóm vật thể, hệ thống đọc trực tiếp từ file JSON này (và kiểm tra khớp với metadata trong checkpoint `SubmergenceNet`).

### 3.1. Các mốc chia bin tỷ lệ ngập (`f_bin_edges`)
Gồm **20 biên** tăng nghiêm ngặt từ `0.0` đến `1.0`, tạo thành **19 bins** cho biến tỷ lệ ngập $f = \frac{\text{chiều cao ngập}}{\text{chiều cao vật thể}}$:
```text
[0.0, 0.0059, 0.03, 0.0588, 0.09, 0.125, 0.1875, 0.25, 0.3125, 0.375,
 0.4375, 0.5, 0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375, 1.0]
```

### 3.2. Nhóm vật thể động (`groups`) & Phân phối chiều cao (`height_prior_cm`)
Dùng làm phân phối tiên nghiệm $H \sim \text{TruncNormal}(\mu, \sigma; [\mu - 3\sigma, \mu + 3\sigma])$ trong [depth_cdf.py](src/floodwatch/models/depth_cdf.py):

| Nhóm (`group`) | Các lớp detector (`classes`) | `mean` (cm) | `sd` (cm) | Ý nghĩa thực tế |
|---|---|---:|---:|---|
| `person` | `["person"]` | `168.0` | `9.0` | Chiều cao người trưởng thành |
| `car` | `["car", "van_pickup"]` | `150.0` | `15.0` | Chiều cao nóc xe sedan/SUV/bán tải |
| `large` | `["bus", "truck"]` | `300.0` | `45.0` | Xe buýt thành phố / xe tải thùng |
| `twowheel` | `["bicycle", "motorcycle", "tricycle"]` | `105.0` | `12.0` | Chiều cao ghi-đông xe hai/ba bánh |

### 3.3. Vật thể tĩnh thẳng đứng (`static_vertical_priors`)
Dùng cho nhánh `vertical_ref` / `static_segment` (khi detector nhận diện được vật thể cố định có vạch nước):

| Lớp | `height_cm` | `sd_cm` |
|---|---:|---:|
| `traffic_cone` | `70.0` | `8.0` |
| `bollard` | `85.0` | `12.0` |
| `fire_hydrant` | `75.0` | `10.0` |
| `trash_bin` | `90.0` | `12.0` |
| `sign_post` | `210.0` | `20.0` |

### 3.4. Ánh xạ nhãn đa bộ dữ liệu (`schemes`)
Quy đổi nhãn gốc của các bộ dữ liệu về khoảng $[f_{\text{lo}}, f_{\text{hi}}]$:
- `flooddet_fraction_hypothesis`: FloodDET mức `0..10` $\rightarrow$ `f` từ `[0.0, 0.0059]` đến `[0.875, 1.0]`.
- `sturm_car_proposed`: STURM mức `0..4` cho ô tô (`0`: không ngập `[0, 0.0059]`, `1`: dưới nửa lốp `[0.02, 0.207]`, `2`: nửa đến hết lốp `[0.207, 0.42]`, `3`: trên lốp tới cửa kính `[0.42, 0.667]`, `4`: ngập qua cửa kính `[0.667, 1.0]`).
- `synthetic_exact`: dữ liệu mô phỏng có `f` chính xác, mở rộng thành $[f - 0.02, f + 0.02]$ (`tolerance = 0.02`).
- `deepflood_person_published`: bảng đối chiếu tham khảo Chaudhary et al. 2020 (chỉ phục vụ tham khảo và unit test).

---

## 4. Cấu hình Hợp nhất, Lọc bằng chứng C5 & Early-Exit (`configs/fusion.json`)

File [configs/fusion.json](configs/fusion.json) điều khiển toàn bộ luồng suy luận trong `FloodAnalyzer` ([analyzer.py](src/floodwatch/runtime/analyzer.py)), `fuse()` ([fusion.py](src/floodwatch/runtime/fusion.py)) và `filter_evidence()` ([evidence.py](src/floodwatch/runtime/evidence.py)). Có thể ghi đè đường dẫn file bằng cờ `--fusion` trong `floodwatch analyze`.

### 4.1. Tổng hợp phân phối & chế độ đầu ra
| Khóa | Giá trị hiện tại | Ý nghĩa |
|---|---|---|
| `version` | `1` | Phiên bản schema config fusion |
| `quantile_levels` | `[0.05, 0.10, ..., 0.95]` (19 mức) | Các mức phân vị tính từ CDF của mỗi vật thể |
| `nominal_coverage` | `0.8` | Độ bao phủ danh nghĩa của `depth.interval_cm` (`[p10, p90]`) |
| `image_level` | `"weighted"` | `"weighted"` (hợp nhất hỗn hợp trọng số tất cả vật thể) hoặc `"deepest"` (chọn vật thể ngập sâu nhất thỏa `deepest_weight_floor`) |
| `deepest_weight_floor` | `0.5` | Ngưỡng trọng số tối thiểu (so với trọng số lớn nhất) khi dùng chế độ `"deepest"` |

### 4.2. Dry-Frame Early-Exit (`early_exit`)
| Khóa | Giá trị | Ý nghĩa |
|---|---|---|
| `enabled` | `true` | Bật/tắt bỏ qua Stage 2 & Stage 3 trên khung hình khô |
| `max_water_fraction` | `0.001` | Thoát sớm nếu tỷ lệ pixel nước `< 0.1%` |
| `max_presence_score` | `0.05` | ...và xác suất ngập `< 0.05` (trả về `is_flooded=false, depth=null, level=b0`) |

### 4.3. Trọng số hợp nhất (`weights`)
Công thức trọng số thô của từng vật thể $i$ trong `evidence_weights()`:
$$w_i = \text{conf}_i^{\text{conf\_power}} \cdot \min\!\left(\frac{h_{\text{box}, i}}{H_{\text{img}}}, 1\right)^{\text{size\_power}} \cdot \text{group\_trust}[g_i] \cdot s_i \cdot r_i$$

| Khóa | Giá trị | Ý nghĩa |
|---|---|---|
| `conf_power` | `1.0` | Số mũ của độ tự tin detector `conf` |
| `size_power` | `0.5` | Số mũ của chiều cao tương đối box so với ảnh |
| `sharpness_weight` | `true` | Bật nhân hệ số sắc nét $s_i = \frac{1}{1 + (w_{80} / \text{ref})^2}$ để ưu tiên vật thể có khoảng `[p10, p90]` hẹp |
| `sharpness_ref_cm` | `45.0` | Ngưỡng bề rộng chuẩn (cm) cho trọng số sắc nét |
| `sharpness_ref_rel` | `0.35` | Ngưỡng bề rộng tương đối (dùng khi `sharpness_ref_cm` là `null`) |
| `rider_downweight` | `0.15` | Hệ số nhân $r_i$ giảm trọng số cho `person` đang ngồi trên `bicycle`/`motorcycle` |
| `group_trust` | `{"person": 1.0, "car": 1.0, "large": 0.15, "twowheel": 1.0}` | Độ tin cậy theo nhóm (giảm trọng số `large` do chiều cao gầm xe buýt/tải dao động lớn) |

### 4.4. Bộ lọc bằng chứng C5 (`evidence`) & Tham số Detector/Head

| Khóa | Giá trị | Ý nghĩa |
|---|---|---|
| `evidence.max_rel_width_80` | `0.62` | Loại bỏ vật thể quá mơ hồ khi `(p90 - p10) / h_mean > 0.62` |
| `evidence.truncation_margin_px` | `2.0` | Loại bỏ box bị cắt chạm mép ảnh trong khoảng `<= 2 px` |
| `evidence.water_contact_min` | `0.05` | Tỷ lệ pixel nước tối thiểu tại dải chân/đáy box (`box_water_contact`) |
| `evidence.min_mask_fraction_for_contact` | `0.06` | Chỉ áp dụng kiểm tra tiếp xúc đáy box khi `water_fraction >= 0.06` |
| `evidence.dedupe_iou` | `0.55` | Ngưỡng IoU khử box trùng cùng lớp |
| `evidence.vehicle_containment_ratio` | `0.70` | Loại bỏ box con nằm lọt $\ge 70\%$ trong box xe lớn hơn (như đầu xe tải bị nhận nhầm là `car`) |
| `evidence.vehicle_cross_class_iou` | `0.60` | Ngưỡng IoU khử trùng chéo giữa các lớp xe |
| `evidence.rider_overlap_ratio` | `0.30` | Ngưỡng giao nhau tối thiểu giữa `person` và xe hai bánh để gắn cờ `is_rider` |
| `max_objects` | `12` | Số lượng đối tượng tối đa đưa vào `SubmergenceNet` mỗi ảnh |
| `min_box_height_px` / `min_box_width_px` | `40` / `20` | Kích thước pixel tối thiểu của box tham chiếu |
| `head_context` | `0.35` | Phần trăm mở rộng vùng đệm xung quanh box khi crop cho `SubmergenceNet` |
| `head_size` | `256` | Tham số kích thước cấu hình cho head crop |
| `detector.conf` | `0.25` | Ngưỡng confidence tối thiểu của YOLO detector lúc suy luận |
| `detector.dedupe_iou` | `0.5` | Ngưỡng IoU lọc trùng sau detector |
| `detector.detector_classes` | 13 lớp (`person`..`sign_post`) | Danh sách lớp cho phép; runtime tự giao với `model.names` của checkpoint (ví dụ 6 lớp với `v21_edge`) |
| `conflict_cm` | `30.0` | Ngưỡng chênh lệch cm giữa các bằng chứng để gắn cờ mâu thuẫn |

---

## 5. Quy tắc quyết định ngập 2 tín hiệu (`configs/flood_rule.json`)

File [configs/flood_rule.json](configs/flood_rule.json) được nạp bởi `flood_rule.load_rule()` ([flood_rule.py](src/floodwatch/runtime/flood_rule.py)) hoặc fit lại bằng `floodwatch eval flood-rule`. Có thể ghi đè qua `--flood-rule`.

```json
{
  "kind": "logistic",
  "coef": [0.50159006, 4.14589687],
  "bias": 3.628953448042001,
  "threshold": 0.36756172977629736,
  "min_water_confirm": 0.002,
  "water_override_threshold": 0.04,
  "water_override_contact_min": 0.15,
  "fallback": {
    "presence": { "threshold": 0.05 },
    "water": { "threshold": 0.02 }
  }
}
```

**Cơ chế hoạt động:**
1. Tính vector đặc trưng `x = [logit(presence), water_fraction]`, sau đó tính xác suất $s = \sigma(\text{coef} \cdot x + \text{bias})$.
2. Ảnh được coi là ngập khi $s \ge \text{threshold}$ (`0.3676`).
3. **Contradiction Guard 1 (`min_water_confirm`)**: Nếu model presence báo ngập nhưng `water_fraction < 0.002`, quy tắc ép về `is_flooded = false` với `rule = "presence_unconfirmed_dry"` và `conflict = true` (chống báo giả trên đường khô).
4. **Fallback**: Nếu thiếu 1 trong 2 tín hiệu, dùng ngưỡng `fallback.presence.threshold` (`0.05`) hoặc `fallback.water.threshold` (`0.02`).
5. **Water Override (`analyzer.py`)**: Khi `water_override_threshold` (`0.04`) và `water_override_contact_min` (`0.15`) thỏa mãn (có vùng nước rõ và vật thể tiếp xúc nước), hệ thống hỗ trợ khôi phục ca ngập khi nhánh `presence` bị bỏ sót (ví dụ ban đêm).

---

## 6. Cấu hình Model Manifest (`models/*/manifest.json`)

File manifest khai báo các model thành phần để `ModelRegistry` ([registry.py](src/floodwatch/models/registry.py)) nạp và kiểm tra SHA-256. Ví dụ cấu hình đang dùng tại `models/v21_edge/manifest.json`:

```json
{
  "version": 1,
  "subversion": "1.0-edge",
  "profile": "edge",
  "models": {
    "water_presence": {
      "file": "water_presence.pt",
      "kind": "segformer_multitask",
      "profile": "edge",
      "onnx": "water_presence.onnx",
      "engine": "water_presence_fp16.engine"
    },
    "detector": {
      "file": "detector.pt",
      "kind": "yolo_det",
      "profile": "edge",
      "onnx": "detector.onnx",
      "engine": "detector_fp16.engine"
    },
    "submergence": {
      "file": "submergence.pt",
      "kind": "torch_submergence",
      "profile": "edge",
      "onnx": "submergence.onnx",
      "engine": "submergence_fp16.engine"
    }
  }
}
```

- `file`: bắt buộc cho `--runtime pytorch` (và làm điểm neo kiểm tra tồn tại trong `registry.require()`).
- `onnx`: dùng cho `--runtime onnx` (hoặc tự build sang `.engine` nếu thiếu file `.engine`).
- `engine`: dùng cho `--runtime trt` (TensorRT FP16).

---

## 7. Cấu hình Camera cố định (`configs/scene/` & `configs/calibration/`)

Kích hoạt khi chạy `floodwatch analyze ... --scene-config configs/scene/odu_1.json`.

### 7.1. Scene Config (`configs/scene/odu_1.json`, `example_marks.json`)
- `name`: tên camera/cảnh (`"ODU-1"`).
- `calibration`: đường dẫn tới file hiệu chuẩn scene power-law (tùy chọn).
- `references`: đường dẫn tới file điểm mốc & đoạn thẳng tĩnh (`odu_1_references.json`).
- `prefer_scene`: `true` ưu tiên nhánh `scene_distilled` (cho camera cố định đã hiệu chuẩn), `false` ưu tiên hợp nhất đối tượng/vertical segment.
- `engine` / `onnx` / `backend`: thông tin segmenter chuyên biệt của site (nếu có).

### 7.2. References Config ([odu_1_references.json](configs/scene/odu_1_references.json), [example_marks_references.json](configs/scene/example_marks_references.json))
Được kiểm định hợp lệ bởi `load_references()` ([static_ref.py](src/floodwatch/calibration/static_ref.py)):
- `datum`: *(bắt buộc)* mô tả gốc mốc cao độ (ví dụ gốc cảm biến áp suất hoặc chân cột).
- `frame_size`: `[width, height]`.
- `threshold_map`: đường dẫn tới file `.npz` chứa mảng ngưỡng ướt/khô theo pixel (`index`, `lo`, `hi`, `valid`, `err`, `meta`) để suy ra mực nước tại thước đo (`gauge`).
- `points[]`: danh sách điểm tĩnh trên mặt đường:
  - `name` (duy nhất), `xy: [x, y]`, `ground_cm`, `tol_cm` (`>= 0`), `bound` (`"value"` | `"upper"` | `"lower"`), `severity` (`bool` — điểm `severity: true` không được có `bound: "upper"`).
  - Độ sâu tại điểm = `max(0, level_cm - ground_cm)`. Nếu tất cả điểm `severity` đều khô nhưng điểm khác ướt $\rightarrow$ `road_state = "water_not_on_road"`.
- `segments[]`: danh sách đoạn thẳng đứng tĩnh (cột biển báo, vạch sơn...):
  - `name` (duy nhất), `point` (tham chiếu tên point) hoặc `base_xy: [x, y]`, `top_xy: [x, y]`, `height_cm` (`> 0`), `height_sd_cm`, `mode` (`"sides"` hoặc `"center"`), `min_segment_px`, `object_half_width_px`, `base_elevation_cm`, `base_elevation_tol_cm`.

### 7.3. File hiệu chuẩn Scene & Conformal (`configs/calibration/`)
- **Scene Power-Law ([configs/calibration/odu_1.json](configs/calibration/odu_1.json), [scene.py](src/floodwatch/calibration/scene.py))**:
  - Công thức: $\text{depth\_cm} = a \cdot \text{water\_fraction}^b$ (`a = 32.711`, `b = 0.39456`).
  - Khoảng tin cậy 2 chế độ (`interval_rule: "two_regime"`): nửa bề rộng `half_width_below_cm` (`1.8 cm`) khi `< threshold_cm` (`10.0 cm`) và `half_width_above_cm` (`1.0 cm`) khi `>= threshold_cm`.
  - Domain Guard: `water_fraction_range: [0.01465, 0.34798]` và `depth_range_cm: [5.8, 20.6]`; nếu vượt miền sẽ gắn `abstain_reason = "out_of_domain"`.
- **Conformal CQR ([conformal.py](src/floodwatch/calibration/conformal.py))**: dùng qua `--calibration`, gồm `method` (`"cqr-scaled"` hoặc `"cqr-additive"`), `alpha` (`0.2`), `q`, `n`, `min_width_cm` (`2.0`), `source` (`"cm_check"` mới đặt `calibrated: true`).

---

## 8. Ngưỡng đạt chuẩn (`gates.py`) & Cấu hình chuỗi thời gian (`TemporalConfig`)

### 8.1. Ngưỡng Acceptance Gates ([gates.py](src/floodwatch/config/gates.py))

| Hằng số trong `GateThresholds` | Giá trị | Áp dụng cho |
|---|---:|---|
| `detector_map50` | `0.55` | `eval detector` (`mAP50 >= 0.55`) |
| `presence_f1` | `0.85` | `eval presence` (`macro_f1 >= 0.85`) |
| `presence_specificity` | `0.90` | Mục tiêu độ đặc hiệu lớp khô |
| `water_iou_general` | `0.70` | `eval water` trên dữ liệu tổng quát |
| `water_iou_cctv` | `0.75` | `eval water` trên CCTV |
| `g2_within1` | `0.85` | `eval submergence` Gate G2 (`within1 >= 0.85`) |
| `g2_undercall2_max` | `0.10` | `eval submergence` Gate G2 (`under_call2 <= 0.10`) |
| `g2_recall_b4` | `0.60` | `eval submergence` Gate G2 (`recall_B4 >= 0.60`) |
| `cctv_mae_cm` | `3.0` | Hiệu chuẩn CCTV (`oof_mae <= 3.0 cm`) |
| `cctv_coverage_lo` / `hi` | `0.75` / `0.85` | Hiệu chuẩn CCTV (`0.75 <= coverage <= 0.85`) |
| `temporal_flicker_reduction` | `0.50` | Đánh giá temporal (`flicker_reduction >= 0.50`) |
| `temporal_peak_error_cm` | `10.0` | Đánh giá temporal (`peak_error <= 10.0 cm`) |
| `event_latency_max_s` | `30.0` | Đánh giá event (`max_latency <= 30.0 s`) |

### 8.2. Tham số chuỗi thời gian (`TemporalConfig` — [temporal.py](src/floodwatch/runtime/temporal.py))

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `window_size` | `5` | Số frame lấy trung vị trượt (`TemporalDepthFilter`) |
| `max_rate_cm_per_s` | `2.0` | Giới hạn tốc độ tăng/giảm mực nước vật lý (cm/giây); chỉnh qua `--max-rate-cm-s` |
| `hysteresis_cm` | `1.5` | Độ trễ chống nhảy mức `b0–b4` (`LevelHysteresis`); chỉnh qua `--hysteresis-cm` |
| `onset_persistence` | `3` | Số frame ngập liên tiếp để xác nhận mở `FloodEvent` |
| `end_persistence` | `3` | Số frame khô liên tiếp để đóng `FloodEvent` |
| `scene_cut_threshold` | `0.35` | Ngưỡng sai khác histogram độ sáng để reset bộ lọc khi chuyển cảnh |
| `max_gap_s` | `30.0` | Khoảng thời gian mất tín hiệu tối đa (giây) trước khi reset bộ lọc |
| `moving_camera` | `False` | Tắt rate clamp khi camera di chuyển; bật qua `--moving-camera` |

---

## 9. Mẫu gán nhãn đối chứng & Label Audit

- [configs/cm_check/labels_template.csv](configs/cm_check/labels_template.csv): Mẫu CSV chuẩn gồm 20 cột (`image_id`, `scene_id`, `source`, `source_url`, `capture_date`, `time_of_day`, `weather`, `water_type`, `flow`, `slope`, `has_objects`, `reference_type`, `reference_grade`, `reference_cm`, `method`, `depth_cm`, `depth_uncertainty_cm`, `reference_location`, `rater`, `note`) dùng để thu thập dữ liệu kiểm chứng thực tế `cm_check`.
- [configs/label_audit/summary.json](configs/label_audit/summary.json): Kết quả rà soát 330 mẫu (`label_noise = 0.0424`, `crop_issue_rate = 0.215`, `intra_rater_kappa_label = 1.0`), đi kèm [corrected_labels.csv](configs/label_audit/corrected_labels.csv) và [unsure_items.csv](configs/label_audit/unsure_items.csv).
