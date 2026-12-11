# Đánh giá Hệ thống & Các Mô hình FloodWatch (`v1.0 Edge`)

Tài liệu này tổng hợp **toàn bộ kiến trúc mô hình đang sử dụng**, **hệ thống tiêu chí đánh giá (metrics & acceptance gates)** kèm giải thích trực quan, **cơ chế bảo chứng độ tin cậy số liệu**, **hệ thống công thức toán học**, **kết quả đo đạc thực tế**, và **ví dụ minh họa bằng ảnh thật** trên pipeline `FloodWatch v1.0`.

---

## 1. Các mô hình đang sử dụng (`models/v21_edge/`)

Pipeline suy luận hiện tại (`v1.0`) chạy theo kiến trúc **3 giai đoạn cốt lõi** (hỗ trợ PyTorch, ONNX Runtime và TensorRT FP16) kết hợp với **quy tắc quyết định ngập**, **bộ lọc bằng chứng C5**, **nhánh hiệu chuẩn camera cố định (CCTV)** và **bộ làm mượt theo thời gian**:

| Giai đoạn | Tên thành phần | Kiến trúc & Phiên bản đang dùng | Đầu vào | Đầu ra | Vai trò trong hệ thống |
|---|---|---|---|---|---|
| **1. `water_presence`** | `WaterPresenceNet` ([water_seg.py](../../src/floodwatch/models/water_seg.py)) | **SegFormer-B0** (`nvidia/mit-b0`, multi-task, fine-tuned `--street-focus`) | Ảnh RGB `384×384` | `water_logits` (mask nước) + `presence_logit` (xác suất ngập toàn ảnh) | Phân vùng bề mặt nước và chấm điểm ngập toàn cảnh trên cùng 1 backbone để tránh mâu thuẫn. |
| **2. `detector`** | `ObjectDetector` ([stages.py](../../src/floodwatch/runtime/stages.py)) | **YOLO11n** (`512×512`, 6 lớp: `person`, `bicycle`, `motorcycle`, `car`, `bus`, `truck`, fine-tuned rare-oversample) | Ảnh RGB `512×512` | Bounding boxes `[x1, y1, x2, y2]`, lớp, `conf` | Tìm các vật thể chuẩn trên đường làm "thước đo" ước lượng mực nước (bỏ qua nếu khung hình khô nhờ *Early-Exit*). |
| **3. `submergence`** | `SubmergenceNet` + Analytical CDF ([submergence.py](../../src/floodwatch/models/submergence.py), [depth_cdf.py](../../src/floodwatch/models/depth_cdf.py)) | **ConvNeXt-Atto** (`224×224`, **RGBM 4 kênh** + group embedding + **5D geometry MLP**) | Crop RGB + Water Mask (4 kênh) + nhóm vật thể + 5 đặc trưng hình học | Phân phối xác suất trên **19 bins** tỷ lệ ngập $f \in [0, 1]$ $\rightarrow$ CDF độ sâu (cm) | Ước lượng tỷ lệ bị ngập của từng vật thể, sau đó nhân tích chập giải tích với phân phối chiều cao chuẩn $H$ để ra `cm` và khoảng `[p10, p90]`. |
| **Quyết định & Lọc** | `flood_rule` + `C5 filter` ([flood_rule.py](../../src/floodwatch/runtime/flood_rule.py), [evidence.py](../../src/floodwatch/runtime/evidence.py)) | Logistic rule 2 tín hiệu + bộ lọc vật lý C5 | `presence`, `water_fraction`, `boxes`, `mask` | `is_flooded`, `evidence` hợp lệ, `abstain` | Chống báo giả đường ướt/khô, loại bỏ vật đứng trên vỉa hè khô, giảm trọng số người ngồi trên xe đạp/xe máy. |
| **Nhánh CCTV cố định** | `odu_water` + `scene_powerlaw` ([scene.py](../../src/floodwatch/calibration/scene.py)) | **ResNet50-DeepLabV3+** (`odu_water_fp16.engine`) + $d = a \cdot w_f^b$ | `water_fraction` của camera `ODU-1` | `estimate_cm` + khoảng conformal 2 chế độ | Dùng riêng cho camera cố định đã hiệu chuẩn với cảm biến áp suất thực tế (`cm_check`). |
| **Thời gian (Video/RTSP)** | `TemporalDepthFilter` + `LevelHysteresis` ([temporal.py](../../src/floodwatch/runtime/temporal.py)) | Sliding median 5 frame + giới hạn tốc độ `2.0 cm/s` + trễ chuyển mức `1.5 cm` | Chuỗi dự đoán từng frame | `smoothed_cm`, `display_level`, `events` | Khử nhiễu nhảy mức (`b0–b4` flicker) và phát hiện sự kiện ngập (bắt đầu/đỉnh/rút). |

> [!NOTE]
> Trong hồ sơ *Standard Profile* (GPU $\ge$ 8 GB), hệ thống hỗ trợ nâng cấp lên **SegFormer-B2** (`512×512`) và **YOLO11m** (`640×640`). Các kết quả đánh giá trong tài liệu này tập trung vào cấu hình **Edge (`v1.0`)** đang triển khai thực tế tại `models/v21_edge/manifest.json`.

---

## 2. Chú thích toàn bộ tiêu chí đánh giá (Evaluation Criteria)

Tất cả ngưỡng đạt chuẩn (**Gates**) được định nghĩa tập trung trong [gates.py](../../src/floodwatch/config/gates.py) và [quality_gates.py](../../src/floodwatch/data/quality_gates.py).

### 2.1. Cổng chất lượng dữ liệu (`D1–D6`)
Trước khi huấn luyện hay đánh giá model, tập dữ liệu phải vượt qua các kiểm tra tự động:
- **D1 (`Zero-Leakage`)**: Kiểm tra trùng lặp chéo giữa `train / val / test` bằng mã băm **SHA-256** (ảnh), `image_id` (crop) và khóa cứng tập test `AlleyFloodNet/flood_test_`. *Mục đích:* Đảm bảo điểm số đánh giá không bị ảo do rò rỉ dữ liệu.
- **D2 (`Decode & Mask Integrity`)**: Giải mã 100% ảnh, kiểm tra mask phân vùng chỉ chứa giá trị nhị phân `{0, 1}` và khớp kích thước `W×H` với ảnh gốc.
- **D3 (`Water Balance`)**: Tỷ lệ mẫu dương tính trên các dòng có nhãn `presence` nằm trong `[0.45, 0.75]` và tỷ lệ mẫu âm khó (`hard_negative` + `negative`: đường ướt trời mưa, bóng râm, phản chiếu) đạt `>= 15%`.
- **D4 (`Detector Coverage`)**: Đếm số lượng bounding box từng lớp trên cả 3 tập `train / val / test` để phát hiện lớp hiếm bị thiếu dữ liệu (như `motorcycle`, `truck`).
- **D5 (`Submergence RGBM & B4`)**: Tỷ lệ crop có kèm mask nước (`RGBM`) phải đạt `>= 95%` và đảm bảo đủ số mẫu ngập rất nặng `B4 (>85 cm)`.
- **D6 (`Packaged Tar + SHA-256`)**: Đóng gói `.tar` kèm checksum để đồng bộ huấn luyện tái lập trên Colab/local.

### 2.2. Tiêu chí Giai đoạn 1 — Phân vùng nước & Nhận diện ngập (`water_presence` + `flood_rule`)
- **`Water IoU` (Intersection over Union)**: $\text{IoU} = \frac{TP}{TP + FP + FN}$ tính trên từng pixel nước.
  - *Chú thích:* Đo độ khớp diện tích vùng ngập dự đoán so với nhãn thật. Ngưỡng đạt (Gate): **`>= 0.70`** (chung) và **`>= 0.75`** (CCTV).
  - *Lưu ý kỹ thuật:* Hệ thống tách riêng **Street Water IoU** (loại bỏ nguồn sông/hồ `ADE20K_water`, `river_segs` và ảnh ven biển `webcoos`) để phản ánh đúng năng lực trên đường phố đô thị.
- **`Water Precision / Recall / F1`**: Độ chính xác pixel (tránh nhận nhầm nền khô/tường xanh là nước) và độ phủ pixel (tránh bỏ sót vùng nước loang).
- **`Presence Macro-F1` & `95% Bootstrap CI`**: Trung bình F1 của cả 2 lớp `flooded` và `non_flooded`, kèm khoảng tin cậy bootstrap 95% (1.000 lần lấy mẫu lại).
  - *Chú thích:* Quan trọng hơn Accuracy vì cân bằng cả khả năng bắt đúng ngập lẫn không báo giả khi trời chỉ mưa ướt đường. Gate: **`Macro-F1 >= 0.85`**.
- **`Specificity` (Độ đặc hiệu)**: $\frac{TN}{TN + FP}$ — tỷ lệ ảnh **không ngập** được dự đoán đúng là không ngập. Gate mục tiêu: **`>= 0.90`**.

### 2.3. Tiêu chí Giai đoạn 2 — Phát hiện vật thể tham chiếu (`detector`)
Đánh giá theo chuẩn Ultralytics với ngưỡng `conf = 0.001`, `IoU_NMS = 0.6` trên tập `test`:
- **`mAP@50` (`mAP50`)**: Mean Average Precision tại ngưỡng giao nhau `IoU >= 0.50` trên tất cả các lớp.
  - *Chú thích:* Cho biết model có phát hiện đúng vị trí và phân loại đúng vật thể làm mốc đo (người, xe đạp, ô tô, xe buýt, xe tải, xe máy) hay không. Gate: **`mAP50 >= 0.55`**.
- **`mAP@50-95`**: Trung bình AP qua 10 ngưỡng IoU từ `0.50` đến `0.95` (bước `0.05`).
  - *Chú thích:* Đo độ khít sát của bounding box — đặc biệt quan trọng vì chiều cao/rộng box ảnh hưởng trực tiếp tới 5 đặc trưng hình học (`geom_dim=5`) đưa vào `SubmergenceNet`.
- **`Box Precision` & `Box Recall`**: Tỷ lệ box dự đoán đúng / tổng số box dự đoán (`Precision`) và tỷ lệ vật thể thật được tìm thấy (`Recall`).

### 2.4. Tiêu chí Giai đoạn 3 — Ước lượng độ ngập `SubmergenceNet` (Gate G2)
Vì các bộ dữ liệu gốc gán nhãn theo mức rời rạc (FloodDET `0–10`, STURM `0–4`), mỗi nhãn được quy đổi về **khoảng tỷ lệ ngập** $[f_{\text{lo}}, f_{\text{hi}}] \subseteq [0, 1]$ trên **19 bins** (`f_bin_edges` trong [object_tables.json](../../configs/object_tables.json)):
- **5 dải phân loại đánh giá của Submerge (`B0–B4`)** ([evaluation/submergence.py](../../src/floodwatch/evaluation/submergence.py)): xác định từ trung vị dự đoán $f_{0.50}$ theo 4 mốc biên `FBAND_EDGES = (0.0059, 0.0588, 0.25, 0.5)`:
  - `B0 (~0 cm)`: $f \le 0.0059$ | `B1 (~1–10 cm)`: $(0.0059, 0.0588]$ | `B2 (~10–42 cm)`: $(0.0588, 0.25]$ | `B3 (~42–85 cm)`: $(0.25, 0.50]$ | `B4 (>85 cm)`: $f > 0.50$.
- **5 cấp cảnh báo đầu ra cuối cùng (`b0–b4`)** ([levels.json](../../configs/levels.json), [scale.py](../../src/floodwatch/domain/scale.py)): ánh xạ từ độ sâu hợp nhất `depth.estimate_cm` theo `upper_edges_cm = [0.0, 10.0, 42.5, 85.0]`: `b0` ($\le 0.0\text{ cm}$), `b1` ($(0.0, 10.0]\text{ cm}$), `b2` ($(10.0, 42.5]\text{ cm}$), `b3` ($(42.5, 85.0]\text{ cm}$), `b4` ($> 85.0\text{ cm}$).

**Các chỉ số đánh giá & Gate G2:**
- **`Interval NLL` (Negative Log-Likelihood theo khoảng)**: Đo chất lượng toàn bộ phân phối xác suất 19 bins; càng nhỏ càng tốt (model đặt xác suất đúng vào dải bị ngập và không quá tự tin sai lệch).
- **`f_MAE`**: Sai số khoảng cách trung bình từ giá trị kỳ vọng $\mathbb{E}[f]$ tới khoảng nhãn thật $[f_{\text{lo}}, f_{\text{hi}}]$ (bằng `0` nếu $\mathbb{E}[f]$ nằm trong khoảng nhãn).
  - *Chú thích:* Ví dụ `f_MAE = 0.028` với người cao `168 cm` tương đương sai số khoảng `~4.7 cm`.
- **`Cover80` (Empirical 80% Coverage)**: Tỷ lệ mẫu mà khoảng dự đoán `[p10, p90]` giao hoặc bao phủ khoảng nhãn thật $[f_{\text{lo}}, f_{\text{hi}}]$. Lý tưởng đạt `>= 0.80`.
- **`Median Inside`**: Tỷ lệ mẫu có trung vị `p50` nằm gọn bên trong khoảng nhãn thật $[f_{\text{lo}}, f_{\text{hi}}]$.
- **`Spearman ρ`**: Tương quan hạng giữa $\mathbb{E}[f]$ dự đoán và tâm khoảng nhãn thật — kiểm tra model có xếp hạng đúng thứ tự nông $\rightarrow$ sâu hay không.
- **`Exact`, `Within-1` & `Macro Recall`**: Tỷ lệ dự đoán đúng chính xác dải `B0–B4` (`Exact`), sai lệch tối đa $\pm 1$ dải (`Within-1`), và trung bình Recall trên cả 5 dải (`Macro Recall`). Gate G2: **`Within-1 >= 0.85`**.
- **`Under-call >= 2`**: Tỷ lệ dự đoán **thấp hơn từ 2 mức trở lên** so với thực tế (ví dụ ngập `B3/B4` nguy hiểm nhưng lại báo `B0/B1`).
  - *Chú thích:* Đây là **chỉ số an toàn quan trọng nhất** để tránh bỏ sót ngập sâu gây nguy hiểm. Gate G2: **`Under-call >= 2 <= 0.10`**.
- **`QWK` (Quadratic Weighted Kappa)**: Hệ số đồng thuận có trọng số bậc hai giữa dải dự đoán và dải thật trên 5 lớp thứ tự (`0..4`). Phạt nặng các lỗi lệch nhiều bậc.
- **`Recall B4 (>85 cm)`**: Tỷ lệ nhận diện đúng các trường hợp ngập đặc biệt nghiêm trọng (`>85 cm`). Gate G2: **`Recall B4 >= 0.60`**.

### 2.5. Tiêu chí Hiệu chuẩn Camera cố định (CCTV) & Chuỗi thời gian
- **`MAE / RMSE / Bias (cm)`**: Sai số tuyệt đối trung bình (`MAE`), căn bậc hai trung bình bình phương lỗi (`RMSE` — nhạy với ngoại lai), và độ chệch hệ thống (`Bias = pred - truth`). Gate CCTV: **`OOF MAE <= 3.0 cm`**.
- **`8-fold Blocked CV`**: Kiểm định chéo theo 8 khối thời gian liên tiếp (không chia ngẫu nhiên) để tránh rò rỉ tương quan giữa các frame liền kề trong video.
- **`OOF Coverage (80%)`**: Tỷ lệ độ sâu cảm biến thật (`Sensor_1_SG`) nằm trong khoảng dự đoán `[lo, hi]` trên tập out-of-fold. Gate CCTV: **`0.75 <= Coverage <= 0.85`**.
- **`Abstain Rate`**: Tỷ lệ frame hệ thống chủ động từ chối đưa ra con số cm (`ABSTAIN`) do ảnh hỏng (`quality_rejected`), không có vật tham chiếu hợp lệ (`no_reference_object`), hoặc vượt miền hiệu chuẩn (`out_of_domain`).
- **`Flicker Reduction` & `Peak Error`**: Mức giảm số lần nhảy qua lại giữa các cấp `b0–b4` sau bộ lọc trễ (`>= 50%`) và sai số tại đỉnh lũ (`<= 10 cm`).
- **`Event Recall / Max Latency / False Events`**: Đánh giá phát hiện sự kiện ngập theo chuỗi thời gian (bắt đủ 100% sự kiện, độ trễ `<= 30s`, `0` báo động giả khi khô).

### 2.6. Tiêu chí Hiệu năng suy luận (`audit bench`)
- **`FPS` & `Mean / P50 / P95 Latency (ms)`**: Thông lượng khung hình/giây và độ trễ trung bình, trung vị (`P50`), phân vị 95 (`P95` — phản ánh độ trễ xấu nhất khi nhiều vật thể).
- **`Early-Exit Rate`**: Tỷ lệ frame khô (`water_fraction < 0.001` và `presence < 0.05`) thoát sớm ngay sau Stage 1, bỏ qua `detector` và `submergence` để tiết kiệm GPU/CPU.

### 2.7. Cơ chế bảo chứng & xác thực độ tin cậy số liệu
Để đảm bảo các con số đánh giá và dự đoán đầu ra phản ánh đúng thực tế (không ảo do rò rỉ dữ liệu hay đoán mò khi thiếu căn cứ), hệ thống áp dụng 4 lớp kiểm soát:

1. **Chống rò rỉ & kiểm tra chất lượng dữ liệu (`D1–D6` + Label Audit):**
   - **D1 (`Zero-Leakage`):** Kiểm tra trùng lặp chéo `train / val / test` bằng SHA-256 ảnh, `image_id` crop, gom cụm `pHash` (khoảng cách Hamming `<= 6` trong [audit.py](../../src/floodwatch/data/audit.py)) và khóa cứng ảnh `flood_test_`.
   - **Label Audit thủ công** ([configs/label_audit/summary.json](../../configs/label_audit/summary.json)): Đã rà soát `330` mẫu (`label_noise = 4.24%`, `crop_issue_rate = 21.52%`, `intra_rater_kappa_label = 1.0`).
   - **Kiểm chứng chéo miền độc lập:** Đánh giá chéo trên tập `STURM` (`n=340` xe hơi) cho mô hình huấn luyện trên `FloodDET` để xác minh khả năng tổng quát hóa.
2. **Bộ lọc bằng chứng vật lý `C5` khi suy luận ([evidence.py](../../src/floodwatch/runtime/evidence.py)):**
   - Khử box trùng (`dedupe_iou = 0.55`), loại box con nằm lọt $\ge 70\%$ trong xe lớn (`suppress_contained_vehicles`), giảm trọng số người ngồi trên xe 2 bánh (`rider_downweight = 0.15`), loại box chạm mép ảnh (`<= 2 px`) hoặc quá nhỏ (`< 40×20 px`).
   - Loại box quá mơ hồ (`(p90 - p10) / h_mean > 0.62`) và kiểm tra dải tiếp xúc nước đáy box (`box_water_contact >= 0.05` khi `water_fraction >= 0.06`) để không lấy người đứng trên vỉa hè khô làm thước đo.
3. **Hợp đồng minh bạch & tự từ chối (`Schema 1.0` — [record.py](../../src/floodwatch/schema/record.py)):**
   - Hệ thống luôn ép `depth.kind = "estimate"` (cấm gắn `"measured"` từ pipeline ảnh) và chỉ bật `depth.calibrated = true` khi có file hiệu chuẩn thực địa `source == "cm_check"` ([labels_template.csv](../../configs/cm_check/labels_template.csv)). Khi chưa hiệu chuẩn thực địa, các bảng chiều cao chuẩn mang `table_provenance` dạng `"proposed"` / `"hypothesis"` ([object_tables.json](../../configs/object_tables.json)).
   - Chủ động trả `ABSTAIN` (`depth = null`) với lý do tường minh (`no_reference_object`, `quality_rejected`, `out_of_domain`) thay vì đoán bừa; đồng thời gắn cờ `quality.flags` khi các nhánh mâu thuẫn (`presence_water_conflict`, `scene_object_conflict`, `segment_depth_disagreement`).
4. **Kiểm định chuỗi thời gian & Conformal Calibration:**
   - Camera cố định sử dụng **8-fold Blocked CV** (chia theo khối thời gian liên tiếp, không chia ngẫu nhiên) và kiểm tra ngoại suy xuôi (`forward_split`).
   - Áp dụng **Split-Conformal CQR** ([conformal.py](../../src/floodwatch/calibration/conformal.py)) trên dữ liệu `cm_check` để bảo đảm bao phủ thực nghiệm đúng mức danh nghĩa `80%`.

### 2.8. Hệ thống công thức toán học (Submergence, Analytical CDF, Fusion & Calibration)

1. **Hàm mất mát huấn luyện `interval_nll` ([models/submergence.py](../../src/floodwatch/models/submergence.py)):**
   Với 19 bins có biên $[l_k, r_k]$ ($k = 1,\dots,19$) và khoảng nhãn $[f_{\text{lo}}, f_{\text{hi}}]$ (nới tối thiểu `min_width = 0.02` nếu quá hẹp), trọng số giao nhau của bin $k$ là:
   $$w_k = \min\!\left(1,\; \frac{\max(0,\; \min(f_{\text{hi}}, r_k) - \max(f_{\text{lo}}, l_k))}{\max(\min(r_k - l_k,\; f_{\text{hi}} - f_{\text{lo}}),\; 10^{-9})}\right)$$
   Với xác suất dự đoán $p_k = \text{softmax}(\text{logits})_k$, tâm bin $m_k = \frac{l_k + r_k}{2}$ và kỳ vọng $\mathbb{E}[f] = \sum_{k=1}^{19} p_k m_k$:
   $$\mathcal{L} = -\log\!\left(\sum_{k=1}^{19} p_k w_k\right) + \lambda_{\text{ord}}\Big(\max(0, f_{\text{lo}} - \mathbb{E}[f]) + \max(0, \mathbb{E}[f] - f_{\text{hi}})\Big) + \lambda_{\text{under}}\max(0, f_{\text{lo}} - \mathbb{E}[f])$$

2. **Công thức chỉ số đánh giá `f_MAE` và `QWK` ([evaluation/submergence.py](../../src/floodwatch/evaluation/submergence.py), [stats.py](../../src/floodwatch/core/stats.py)):**
   $$f_{\text{MAE}} = \frac{1}{N}\sum_{i=1}^N \Big(\max(0, f_{\text{lo},i} - \mathbb{E}[f_i]) + \max(0, \mathbb{E}[f_i] - f_{\text{hi},i})\Big), \qquad \kappa_{\text{QWK}} = 1 - \frac{\sum_{i,j} W_{ij} O_{ij}}{\sum_{i,j} W_{ij} E_{ij}},\; W_{ij} = \frac{(i-j)^2}{(C-1)^2}$$
   (với $C = 5$ dải $B_0 \dots B_4$, $O_{ij}$ là ma trận nhầm lẫn quan sát và $E_{ij}$ là ma trận kỳ vọng độc lập).

3. **Biến đổi giải tích từ tỷ lệ $f$ sang độ sâu $Z = f \cdot H$ ([depth_cdf.py](../../src/floodwatch/models/depth_cdf.py)):**
   Trong mỗi bin $k$, $U_k \sim \text{Uniform}(e_k, e_{k+1})$ và chiều cao vật thể $H \sim \text{TruncNormal}(\mu, \sigma;\; [h_{\text{lo}}, h_{\text{hi}}])$ với $h_{\text{lo}} = \max(10^{-6}, \mu - 3\sigma)$, $h_{\text{hi}} = \mu + 3\sigma$. Trên lưới 256 điểm $z_j \in [0, z_{\max}]$ ($z_{\max} \ge 250\text{ cm}$), ma trận cơ sở CDF được tính tất định bằng **cầu phương Gauss–Legendre 8 điểm**:
   $$M_{k,j} = P(U_k \cdot H \le z_j) = \frac{1}{e_{k+1} - e_k}\int_{e_k}^{e_{k+1}} F_H\!\left(\frac{z_j}{f}\right) df \quad \Longrightarrow \quad F_Z(z_j) = (p \cdot M)_j = \sum_{k=1}^{19} p_k M_{k,j}$$

4. **Hợp nhất đa vật thể (`weighted mixture fusion` — [fusion.py](../../src/floodwatch/runtime/fusion.py)):**
   Trọng số thô của vật thể thứ $i$ (thuộc nhóm $g_i$ trong ảnh chiều cao $H_{\text{img}}$):
   $$w_i = \text{conf}_i^{\alpha} \cdot \min\!\left(\frac{h_{\text{box},i}}{H_{\text{img}}}, 1\right)^{\beta} \cdot \text{group\_trust}[g_i] \cdot s_i \cdot r_i$$
   với $\alpha = 1.0$, $\beta = 0.5$, hệ số sắc nét $s_i = \frac{1}{1 + (w_{80,i} / 45.0)^2}$ ($w_{80,i} = q_{0.90,i} - q_{0.10,i}$), và $r_i = 0.15$ nếu `is_rider` (ngược lại $1.0$). Chuẩn hóa $\tilde{w}_i = \frac{w_i}{\sum_m w_m}$, CDF hợp nhất là $F_{\text{mix}}(z) = \sum_i \tilde{w}_i F_{Z_i}(z)$; nghịch đảo $F_{\text{mix}}^{-1}$ tại $(0.10, 0.50, 0.90)$ cho ra `[lo, estimate_cm, hi]` kèm độ phân tán $\sigma_{\text{spread}} = \sqrt{\sum_i \tilde{w}_i (m_i - \sum_k \tilde{w}_k m_k)^2}$.

5. **Hiệu chuẩn Conformal CQR & Camera cố định ([conformal.py](../../src/floodwatch/calibration/conformal.py), [scene.py](../../src/floodwatch/calibration/scene.py)):**
   - **Split-Conformal CQR** ($\alpha = 0.2$): tính điểm bất tương thích $s_i = \frac{\max(\text{lo}_i - y_i,\; y_i - \text{hi}_i)}{\text{scale}_i}$ với $\text{scale}_i = \max(\text{hi}_i - \text{lo}_i, w_{\min})$ (`scaled`) hoặc $1$ (`additive`); lấy phân vị $q = s_{(\lceil (n+1)(1-\alpha) \rceil)}$ để nới khoảng thành $[\max(0, \text{lo} - q \cdot \text{scale}),\; \text{hi} + q \cdot \text{scale}]$.
   - **Scene Power-Law (`ODU-1`):** $\hat{d} = a \cdot w_f^b$ (`a = 32.711`, `b = 0.39456`), khoảng tin cậy 2 chế độ $\hat{d} \pm h_{\text{regime}}$ (`1.8 cm` khi $\hat{d} < 10\text{ cm}$, `1.0 cm` khi $\hat{d} \ge 10\text{ cm}$).

---

## 3. Tổng hợp kết quả đánh giá hiện tại (`v1.0`)

### 3.1. Bảng Gate Scorecard tổng thể
Tổng hợp từ `models/v21/scorecard.md`, `runs/detector_v21_fix/metrics.json`, `runs/water_presence_v21_fix/metrics.json`, `models/v21/submergence_v2/metrics.json` và [odu_1.json](../../configs/calibration/odu_1.json):

| Hạng mục / Gate | Chỉ số chính | Kết quả đo | Ngưỡng yêu cầu | Trạng thái |
|---|---|---|---|---|
| **Data Gates (`D1–D5`)** | Zero-leakage, decode, balance, RGBM | D1/D2/D3/D5 đạt; D4 thiếu mẫu `motorcycle`/`truck` | Không rò rỉ; đủ lớp | **PASS (Colab)** / **PARTIAL (D4 strict)** |
| **Stage 1: Water Seg (`384×384`)** | Test `water_iou` (`n=659`) | **0.7858** (Street: 0.7858) | `>= 0.70` | **PASS** |
| **Stage 1: Presence (AlleyFloodNet)** | `macro_f1` (`n=233`, kèm `flood_rule`) | **0.9478** (CI95: `[0.919, 0.974]`) | `>= 0.85` | **PASS** |
| **Stage 2: Detector (YOLO11n)** | Test `mAP50` (`1,245` ảnh) | **0.7342** (`mAP50-95`: 0.5795) | `>= 0.55` | **PASS** |
| **Stage 3: Submergence (Gate G2)** | `within1` / `under_call2` / `recall_B4` | **0.9368** / **0.0126** / **0.6410** | `>=0.85` / `<=0.10` / `>=0.60` | **PASS** |
| **Branch A: CCTV `ODU-1` (3A)** | 8-fold CV `MAE` / `Coverage 80%` | **0.779 cm** / **0.812** | `<=3.0 cm` / `[0.75, 0.85]` | **PASS** |
| **End-to-End Runtime (TRT FP16)** | FPS / Mean latency / Batch-50 Acc | **33.45 FPS** / **29.89 ms** / **96.0%** | Thực thi thời gian thực | **PASS** |

---

### 3.2. Chi tiết Stage 1: `WaterPresenceNet` (SegFormer-B0 `384×384`)

**1) Đánh giá theo quy trình chuẩn hóa `384×384` (`runs/water_presence_v21_fix/metrics.json`):**
- **Val (`n=977`):** `val_iou = 0.8508`, `val_street_iou = 0.8862` (tốt nhất tại epoch 10).
- **Test (`n=659`):** `water_iou = 0.7858`, nhánh `presence` nội bộ đạt **Precision 0.9745**, **Recall 0.9745**, **F1 0.9745**, **Specificity 0.9518**, **Accuracy 0.9666** (`TP=420, FP=11, FN=11, TN=217`).

**2) Đánh giá theo độ phân giải gốc & từng nguồn dữ liệu (`runs/water_presence_v21_fix/water_eval_test.json`, `n=535` ảnh có mask):**

| Nguồn dữ liệu | Đặc trưng miền ảnh | Water IoU | Precision | Recall | Water F1 | Ghi chú phân tích |
|---|---|---:|---:|---:|---:|---|
| `sazara` | Ngập đường phố đô thị | **0.8908** | 0.9750 | 0.9116 | 0.9422 | Rất sắc nét trên đường ngập đô thị. |
| `vfloodnet_flooding_pixabay` | Ngập đường phố thực tế | **0.8155** | 0.9065 | 0.8904 | 0.8984 | Giữ biên nước và bóng phản chiếu tốt. |
| `hard_negative` / `negative` | Đường ướt/khô (không có nước ngập) | — | — | — | — | Tỷ lệ pixel FP chỉ **1.05%** (`hard_negative`) và **0.73%** (`negative`). |
| `webcoos` | Camera ven biển / sóng vỗ | 0.1491 | 0.3917 | 0.1940 | 0.2595 | Ngoài miền đường phố; ảnh phân giải lớn kéo tổng IoU gộp xuống `0.6386`. |

**3) Đánh giá quyết định có/không ngập (`AlleyFloodNet test`, `n=233`, dùng [flood_rule.json](../../configs/flood_rule.json) — `runs/water_presence_v21_fix/presence_eval_test.json`):**
- **Accuracy:** `94.85%` | **Macro-F1:** `0.9478` (`[0.9192, 0.9740]`).
- **Lớp `flooded`:** Recall **100.0%** (`124/124`, không bỏ sót ca ngập nào), Precision `91.18%`, F1 `95.38%`.
- **Lớp `non_flooded`:** Precision **100.0%**, Specificity/Recall `88.99%` (`97/109`, còn `12` ca nhầm trên ảnh âm khó).

---

### 3.3. Chi tiết Stage 2: `ObjectDetector` (YOLO11n `512×512`)

Kết quả trên tập `test` (`1,245` ảnh, `runs/detector_v21_fix/metrics.json`):

| Lớp vật thể | Số mẫu `train` / `test` | Precision | Recall | AP@50 | AP@50-95 | Đánh giá |
|---|---:|---:|---:|---:|---:|---|
| `person` | 13,218 / 2,357 | 0.9394 | 0.7800 | **0.9030** | 0.6868 | Rất mạnh, là mốc đo phổ biến và ổn định nhất. |
| `bicycle` | 617 / 170 | 0.9274 | 0.8462 | **0.9184** | 0.6961 | Độ chính xác và độ phủ cao. |
| `car` | 6,989 / 1,370 | 0.9133 | 0.7142 | **0.8433** | 0.6489 | Ổn định trên cả xe ngập nông lẫn xe ngập nửa thân. |
| `bus` | 461 / 79 | 0.9146 | 0.6781 | **0.7843** | 0.6829 | AP50-95 cao, ít nhầm với background. |
| `truck` | 262 / 35 | 0.4945 | 0.4286 | 0.5215 | 0.4144 | Thiếu dữ liệu (`D4`), hay bị nhầm sang `car` (`29%`). |
| `motorcycle` | 142 / 13 | 0.4826 | 0.4615 | 0.4345 | 0.3477 | Tập test chỉ có 13 mẫu, dễ nhầm với `bicycle` (`15%`). |
| **Toàn bộ (Macro)** | **21,689 / 4,024** | **0.7787** | **0.6514** | **0.7342** | **0.5795** | **Đạt Gate (`mAP50 >= 0.55`)**. |

<p align="center">
  <img src="images/detector_pr_curve.png" width="48%" alt="Detector Precision-Recall Curve" />
  <img src="images/detector_confusion_matrix.png" width="48%" alt="Detector Normalized Confusion Matrix" />
</p>
<p align="center">
  <img src="images/detector_training_results.png" width="96%" alt="Detector v21 Fine-Tuning Curves" />
</p>

> *Chú thích biểu đồ:* Đường cong PR (trái) cho thấy `bicycle` (`0.918`), `person` (`0.903`), `car` (`0.843`) có diện tích dưới đường cong lớn; Ma trận nhầm lẫn chuẩn hóa (phải) chỉ rõ điểm nghẽn hiện tại nằm ở `29%` xe tải (`truck`) bị nhận thành `car` và `15%` xe máy (`motorcycle`) bị nhận thành `bicycle`.

---

### 3.4. Chi tiết Stage 3: `SubmergenceNet` (ConvNeXt-Atto RGBM + 5D Geom)

Kết quả đánh giá trên tập **FloodDET Test (`n=3,954` crops)** và kiểm tra chéo miền **STURM Test (`n=340` crops xe hơi)** (`models/v21/submergence_v2/metrics.json`):

| Tập / Nhóm đối tượng | Số mẫu (`n`) | Interval NLL $\downarrow$ | `f_MAE` $\downarrow$ | `Cover80` | `Median Inside` | `Spearman ρ` $\uparrow$ | Độ rộng TB `[p10,p90]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FloodDET — Tất cả** | **3,954** | **0.7894** | **0.0282** | **88.95%** | **61.05%** | **0.7685** | 0.1361 |
| — `person` | 2,345 | 0.7078 | 0.0247 | 90.41% | 66.40% | 0.7787 | 0.1216 |
| — `car` | 1,360 | 0.8413 | 0.0326 | 87.87% | 55.51% | 0.7461 | 0.1518 |
| — `twowheel` | 170 | 1.3582 | 0.0356 | 90.00% | 42.94% | 0.7685 | 0.2166 |
| — `large` (`bus`/`truck`) | 79 | 1.0923 | 0.0405 | 62.03% | 36.71% | 0.5239 | 0.1244 |
| **STURM (Cross-dataset `car`)** | **340** | **0.8912** | **0.0364** | **89.41%** | **55.29%** | **0.8258** | 0.2182 |

**Kết quả phân dải mức ngập `B0–B4` (Gate G2):**
- **Exact accuracy:** `70.33%` | **Within-1 accuracy:** `93.68%` (Gate $\ge 85\%$) | **Under-call $\ge$ 2 bậc:** `1.26%` (Gate $\le 10\%$) | **QWK:** `0.7452`.
- **Recall theo từng dải:** `B0 (~0 cm): 61.82%` (`n=1,553`) | `B1 (~1–10 cm): 62.14%` (`n=309`) | `B2 (~10–42 cm): 78.12%` (`n=1,682`) | `B3 (~42–85 cm): 78.17%` (`n=371`) | **`B4 (>85 cm): 64.10%`** (`n=39`, đạt Gate $\ge 60\%$).

> [!TIP]
> Nhóm `large` (`bus`/`truck`) có độ tin cậy thấp nhất (`Cover80 = 62.0%`, `Spearman = 0.524`) do độ cao gầm và hình dạng xe tải/buýt biến thiên lớn (`sd = 45 cm`). Vì vậy trong cấu hình [configs/fusion.json](../../configs/fusion.json), hệ thống chủ động đặt **`group_trust["large"] = 0.15`** để tránh xe tải kéo lệch ước lượng của người/ô tô đứng cạnh.

---

### 3.5. Hiệu năng suy luận đa nền tảng (`audit bench` — 50 ảnh, RTX 3050 Laptop GPU)

Kết quả đo chuẩn từ `out/benchmark_v21.json` (25 ảnh ngập + 25 ảnh không ngập, bật **Dry-Frame Early-Exit**):

| Profile | Thiết bị | FPS $\uparrow$ | Mean (ms) | P50 (ms) | P95 (ms) | Scene (ms) | Det (ms) | Head (ms) | Early-Exit | Acc (POS / NEG) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pytorch_cpu` | `cpu` | 5.14 | 194.4 | 192.6 | 309.5 | 131.9 | 29.0 | 16.9 | 21/50 (42%) | 96.0% (`25/25`, `23/25`) |
| `onnx_cpu` | `cpu` | 6.54 | 152.8 | 145.1 | 260.9 | 92.5 | 20.2 | 21.9 | 21/50 (42%) | 96.0% (`25/25`, `23/25`) |
| `pytorch_cuda` | `cuda:0` | 20.66 | 48.4 | 40.2 | 98.8 | 17.4 | 10.7 | 7.0 | 21/50 (42%) | 96.0% (`25/25`, `23/25`) |
| `onnx_cuda` | `cuda:0` | 23.78 | 42.1 | 35.0 | 112.9 | 16.1 | 6.6 | 8.2 | 21/50 (42%) | 96.0% (`25/25`, `23/25`) |
| **`trt_fp16`** | **`cuda:0`** | **33.45** | **29.9** | **25.6** | **66.8** | **10.7** | **4.8** | **3.9** | **21/50 (42%)** | **96.0% (`25/25`, `23/25`)** |

*So sánh với pipeline `legacy` 4-model (`out/benchmark.json`):* `v1.0 TensorRT FP16` tăng tốc **~2.76×** (từ `12.13 FPS / 82.4 ms` lên `33.45 FPS / 29.9 ms`) đồng thời nâng độ chính xác từ `94.0%` lên `96.0%` nhờ gộp SegFormer multi-task và *Early-Exit* bỏ qua stage 2–3 trên `42%` số frame khô.

---

### 3.6. Hiệu chuẩn Camera cố định (`ODU-1`) & Đánh giá chuỗi thời gian

Trên bộ dữ liệu camera giao thông **ODU-1** (`n = 239` khung hình, ngày 2021-08-16, độ sâu cảm biến `5.8–20.6 cm`, [odu_1.json](../../configs/calibration/odu_1.json)):
- **8-fold Blocked CV (OOF):** `MAE = 0.779 cm` (CI95: `[0.710, 0.854]`), `RMSE = 2.06 cm`, `Bias = -0.045 cm`, `R² = 0.959`, **`Coverage 80% = 0.812`** (độ rộng khoảng TB `2.54 cm`).
- **Kiểm tra ngoại suy xuôi (`forward_split`, 60% đầu $\rightarrow$ 40% cuối):** `MAE = 0.876 cm`, `Coverage = 0.854`, `R² = 0.791`.
- **Dải yếu nhất (`5–8 cm` nông):** `MAE = 0.985 cm`, `Coverage = 0.911`.
- **Tóm tắt chuỗi video `ODU-1` (`out/demo_odu_v2/summary.json`):** `239/239` frame phát hiện ngập, đỉnh `7.89 cm` (`b1`), `1` sự kiện ngập kéo dài `23.8 s` xu hướng `receding`, chỉ `1` lần chuyển trạng thái mức (không bị nhấp nháy `b0 <-> b1`).

---

## 4. Ví dụ thực tế bằng ảnh (Real-World Visual Examples)

Tất cả ảnh dưới đây là kết quả chạy trực tiếp từ mô hình **`v1.0 TensorRT FP16`** (`models/v21_edge`) và chuỗi video **`ODU-1`**.

### 4.1. Hợp nhất đa đối tượng & Độ tin cậy nhóm (`Flood_1479`)
![Hợp nhất đa đối tượng Flood_1479](images/ex_multi_object_fusion_b3.jpg)
- **Kết quả:** `FLOODED ~49 cm [14–65] level b3 (Nặng)` | `presence = 1.00`, `water_fraction = 0.40`.
- **Phân tích:** Detector tìm thấy cả `person` (`53 cm [15–66]`) lẫn `truck` (`29 cm [7–51]`). Do xe tải gầm cao có sai số lớn hơn (`group_trust = 0.15`), bộ hợp nhất giải tích ưu tiên trọng số của người đứng cạnh để cho ra kết quả `48.78 cm` sát thực tế ngập ngang hông.

### 4.2. Ngập sâu qua ô tô có thước đo vật lý đối chứng (`Flood_1041`)
![Ngập sâu xe hơi tại hầm chui Flood_1041](images/ex_car_deep_underpass_b3.jpg)
- **Kết quả:** `FLOODED ~66 cm [50–79] level b3 (Nặng)` | `presence = 1.00`, `water_fraction = 0.45`.
- **Phân tích:** SegFormer tách sạch vùng nước trong hầm chui; chỉ còn phần mui và kính chắn gió của xe hơi nhô lên mặt nước, `SubmergenceNet` suy ra `car ~66 cm [50–79]`, khớp với mức ngập gần kính xe (~65–75 cm).

### 4.3. Ngập nông có bóng phản chiếu mặt nước (`Flood_1042`)
![Ngập nông có bóng phản chiếu Flood_1042](images/ex_car_shallow_reflection_b1.jpg)
- **Kết quả:** `FLOODED ~4 cm [1–15] level b1 (Nhẹ)` | `presence = 1.00`, `water_fraction = 0.47`.
- **Phân tích:** Dù mặt nước phẳng lặng phản chiếu rõ thân xe và cây cối, mask phân vùng vẫn bao phủ chính xác mặt nước và phần lốp dưới của chiếc minivan, giúp ước lượng đúng mức ngập nông `~4 cm`.

### 4.4. Người đi xe đạp & Cơ chế giảm trọng số người ngồi trên xe (`image_11`)
![Người đi xe đạp trong vùng ngập image_11](images/ex_cyclist_rider_downweight_b2.jpg)
- **Kết quả:** `FLOODED ~37 cm [15–49] level b2 (Vừa)` | `presence = 1.00`, `water_fraction = 0.64`.
- **Phân tích:** Cả `person` (`34 cm [14–67]`) và `bicycle` (`38 cm [15–48]`) đều được phát hiện. Do `detect_riders` nhận diện người đang ngồi trên xe đạp, trọng số của `person` được hạ xuống (`rider_downweight = 0.15`) để chiếc xe đạp (chạm mặt đường) làm điểm neo chính với khoảng tin cậy hẹp hơn.

### 4.5. Cảnh đông người & Bộ lọc bằng chứng C5 (`Flood_488`)
![Cảnh đông người và lọc bằng chứng Flood_488](images/ex_crowd_evidence_dropped_b2.jpg)
- **Kết quả:** `FLOODED ~14 cm [2–23] level b2 (Vừa)` | `flags: evidence_dropped:3`.
- **Phân tích:** Trong ảnh có nhiều người, xe đạp và ô tô phía sau, bộ lọc C5 đã loại bỏ **3 box không đủ tin cậy** (box bị cắt mép, quá nhỏ hoặc khoảng bất định quá rộng `rel_width_80 > 0.62`), chỉ giữ lại các đối tượng sạch để hợp nhất thành `13.52 cm`.

### 4.6. Từ chối dự đoán độ sâu an toàn — `ABSTAIN` (`image_1`)
![Từ chối dự đoán khi người đứng trên vỉa hè khô image_1](images/ex_abstain_dry_sidewalk.jpg)
- **Kết quả:** `ABSTAIN: no_reference_object` | `presence = 1.00`, `water_fraction = 0.30` | `flags: evidence_dropped:1`.
- **Phân tích:** Nước ngập ngập sâu hai bên đường, nhưng người duy nhất trong ảnh lại đang đi bộ **trên vỉa hè khô**. Kiểm tra tiếp xúc đáy box (`box_water_contact < 0.05`) phát hiện chân người không chạm vùng nước, nên hệ thống chủ động **loại bỏ bằng chứng này và trả về `ABSTAIN`** thay vì báo sai độ sâu `0 cm`.

### 4.7. Kháng báo giả trên đường mưa ướt — `Hard Negative` & `Early-Exit` (`230415135444359_w`)
![Ảnh âm tính khó đường mưa ướt](images/ex_hard_neg_wet_pavement_b0.jpg)
- **Kết quả:** `NOT FLOODED -> level b0` | `presence = 0.00`, `water_fraction = 0.00`, `flood score = 0.39` | `flags: presence_water_conflict`.
- **Phân tích:** Hai người cầm ô đi trên vỉa hè/mặt đường bóng ướt trời mưa là ca âm tính dễ gây nhầm lẫn. Stage 1 cho `presence = 0.00` và `water = 0.00`, kích hoạt **Dry-Frame Early-Exit** bỏ qua Detector & Submergence để giữ tốc độ cao và báo đúng `b0`.

### 4.8. Trường hợp lỗi thực tế — `Failure Case` (`442136_460425_0108`)
![Trường hợp lỗi nhận nhầm tường xanh lam thành nước](images/ex_failure_blue_wall_fp.jpg)
- **Kết quả:** `ABSTAIN: no_reference_object` | `presence = 0.87`, `water_fraction = 0.20`, `flood score = 1.00` *(Nhãn thật: `non_flooded`)*.
- **Phân tích lỗi:** Một bức tường và bậc thang sơn màu xanh dương sáng trong ngõ khô bị SegFormer-B0 nhận nhầm thành mặt nước (`water = 0.20`), kéo `flood_rule` sang dương tính giả. Nhờ không có vật thể tham chiếu trong vùng mask nên hệ thống dừng ở `ABSTAIN`, nhưng đây là điểm cần bổ sung thêm dữ liệu âm tính dạng vật thể sơn xanh dương vào tập `hard_negative`.

### 4.9. Chuỗi CCTV hiệu chuẩn `ODU-1`: Đỉnh ngập & Nước rút (`Temporal + Hysteresis`)
<p align="center">
  <img src="images/ex_cctv_odu1_peak.jpg" width="48%" alt="ODU-1 Peak Frame" />
  <img src="images/ex_cctv_odu1_receding.jpg" width="48%" alt="ODU-1 Receding Hysteresis Frame" />
</p>

- **Ảnh trái (Frame 14 — `t=1.4s`, đỉnh ngập):** `FLOODED road ~8 cm [6–10] level b1 (gauge 21 cm) | temporal: b1 (steady) | event #1`. Các điểm tham chiếu tĩnh trên mặt đường hiển thị độ sâu cục bộ (`1 cm`, `7 cm`, `8 cm`, `14 cm`).
- **Ảnh phải (Frame 150 — `t=15.0s`, nước rút):** `FLOODED road ~1 cm [0–1] level b1 (gauge 11 cm) | temporal: b1 (receding) | event #1`. Dù độ sâu tức thời (`raw_cm = 0.0`) đã chạm ngưỡng `b0`, bộ lọc trễ **LevelHysteresis** (`margin = 1.5 cm`) và làm mượt theo thời gian vẫn giữ ổn định mức `b1 (receding)` để tránh nhấp nháy cảnh báo cho đến khi nước rút hẳn (`t=23.8s`).

---

## 5. Tái lập các lệnh đánh giá (CLI)

Toàn bộ kết quả trên có thể chạy kiểm tra lại bằng CLI của `floodwatch`:

```powershell
# 1. Kiểm tra cổng chất lượng dữ liệu D1-D5
python -m floodwatch data gates --out out/data_gates.json

# 2. Đánh giá từng mô hình thành phần
python -m floodwatch eval water --weights models/v21_edge/water_presence.pt --split test --out out/water_eval_test.json
python -m floodwatch eval presence --weights models/v21_edge/water_presence.pt --out out/presence_eval_test.json
python -m floodwatch eval detector --weights models/v21_edge/detector.pt --split test --out out/detector_eval_test.json
python -m floodwatch eval submergence --head models/v21_edge/submergence.pt --out out/submergence_eval_test.json

# 3. Đánh giá chuỗi CCTV & Tổng hợp Gate Scorecard
python -m floodwatch eval cctv --dataset odu_cctv --scene-config configs/scene/odu_1.json
python -m floodwatch eval cctv-suite --out out/scorecard.json

# 4. Benchmark tốc độ & độ chính xác đa backend (PyTorch / ONNX / TensorRT FP16)
python -m floodwatch audit bench --models-dir models/v21_edge --out out/benchmark_v21.json
```
