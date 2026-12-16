# 01 — Product Requirements Document (PRD) & Scope

> **Trạng thái:** `M4 Complete — Edge TensorRT FP16/INT8 & 4-Stream Batched NVDEC Simulation + 15-Min Live Soak PASSED (M5 Pending)`  
> **Mục tiêu cốt lõi:** Xây dựng hệ thống **Edge-Cloud Multi-Camera Multi-Target Tracking (MTMC)** kết hợp **cải tiến lõi thuật toán Tracking** và **tối ưu suy luận Edge (`TensorRT FP16/INT8`)** cho bài toán **Smart City / ITS / Building Security**, đồng thời chứng minh định lượng bằng `TrackEval` (`HOTA`, `IDF1`, `MOTA`, `IDSW`) và benchmark hệ thống (`FPS`, `VRAM`, `Bandwidth`).

---

## 1. Tầm nhìn & 4 nút thắt thực tế của Smart City Video Analytics

Trong triển khai camera đô thị, khu công nghiệp, hoặc trung tâm thương mại quy mô lớn (hàng trăm tới hàng nghìn luồng RTSP, tương tự hệ sinh thái **Vinhomes Smart City / VinBigData Vizone / NVIDIA Metropolis**), bài toán không nằm ở việc chạy được `YOLO` trên 1 video clip đơn lẻ, mà nằm ở **4 nút thắt kỹ thuật cốt lõi**:

1. **Nghẽn băng thông & chi phí Server trung tâm khi đẩy video thô:**  
   Một camera 1080p H.264 tiêu thụ khoảng `4–8 Mbps` (`500–1,000 KB/s`). Đẩy 100 camera về trung tâm đòi hỏi `400–800 Mbps` băng thông liên tục và nhiều GPU server chỉ để giải mã video (decode) + chạy detection lặp đi lặp lại.
2. **Tracker mặc định vỡ track & tráo ID khi gặp điều kiện thực tế:**  
   `ByteTrack` gốc dùng IoU thuần và Kalman Filter tuyến tính với ma trận nhiễu cố định. Khi gặp **vật thể nhỏ/xa** (`VisDrone`), **camera tụt FPS (`10–15 FPS`)** (giao thông VN), **che khuất đông người** (`Wildtrack`, `MMPTrack`), hoặc **chuyển động đổi hướng**, IoU giữa hai frame liên tiếp rơi về `0` → đứt track, sinh hàng loạt ID rác và **ID Switches (`IDSW`)**.
3. **Chi phí Re-ID quá nặng nếu chạy mọi frame tại Edge:**  
   Các tracker có Re-ID mặc định (`DeepSORT`, `StrongSORT`, `BoT-SORT`) chạy mạng trích xuất đặc trưng cho *mọi bounding box ở mọi frame*. Trên thiết bị Edge hạn chế tài nguyên (như Jetson Orin Nano 8GB hoặc GPU 8GB chạy đa luồng), điều này gây nghẽn cổ chai, đồng thời cập nhật vector đặc trưng từ các frame bị mờ/che khuất còn làm **giảm** độ chính xác Re-ID xuyên camera.
4. **Tỷ lệ báo động giả cao (High False Alarm Rate) & thiếu liên kết đa camera:**  
   Phát hiện dựa trên từng frame rời rạc dễ báo giả do bóng cây, mưa, lóa đèn pha hoặc rung camera. Khi thiếu **Global ID xuyên camera**, hệ thống không thể truy vết hành trình đối tượng đi qua nhiều góc máy hay chống cảnh báo trùng lặp.

**`edge-mtmc-tracker`** giải quyết trọn vẹn cả 4 nút thắt bằng kiến trúc **Edge-Cloud Hybrid** tách biệt rõ: **Edge Node** làm Detection + Improved SCT + **Lazy Quality-Aware Re-ID**, chỉ gửi metadata siêu nhẹ (`~8.3 KB/s/cam`, `<= 10 KB/s/cam`); **Central Server** giải bài toán **Spatio-Temporal Cross-Camera MTMC** và **Track-based Anti-False-Alarm Rules**.

---

## 2. Đối tượng sử dụng (User Personas)

| Persona | Nhu cầu cốt lõi | Cách tương tác với hệ thống |
|---|---|---|
| **Smart City / Security Operator** | Xem vị trí đối tượng xuyên camera trên bản đồ 2D, nhận cảnh báo ít báo giả (đỗ xe sai, xâm nhập, lảng vảng, vật thể bỏ quên), tìm kiếm nhanh theo đối tượng | Giao diện **2D Tactical Map + `Rerun.io` Replay**, bảng cảnh báo & truy vấn lịch sử Global ID |
| **CV / Tracking Researcher** | Tái lập thí nghiệm, thực hiện **Ablation Study** từng module cải tiến (`C-BIoU`, `NSA Kalman`, `Lazy Re-ID`, `ST Graph`, `k-Reciprocal`) trên dataset có GT chuẩn | CLI benchmark (`eval/`), file config YAML tái lập, báo cáo `TrackEval` & MTMC evaluator (`HOTA`, `IDF1`, `MOTA`, `IDSW`) |
| **Edge / MLOps AI Engineer** | Tối ưu model sang `ONNX`/`TensorRT 10.8+ FP16/INT8`, kiểm soát VRAM `< 6.5 GiB` khi chạy đa luồng trên **Native WSL2 Batched Worker**, theo dõi latency và thông lượng | `ops/docker-compose.yml` (CPU infra: `MediaMTX`, `NATS`, `Qdrant`, `Central`), `ops/export_trt.py`, metrics (`FPS`, `VRAM`, `e2e_latency_ms`, `bytes_per_sec`) |

---

## 3. Phạm vi hai nhánh Domain Benchmark (`v1` ưu tiên Track A)

Để chứng minh thuật toán không bị overfit vào một loại góc máy hay một loại đối tượng, dự án định nghĩa **Track A** là nhánh chính cho `v1` và **Track B** là nhánh mở rộng tùy chọn:

| Nhánh | Bài toán đại diện | Dataset có Global GT (MTMC) | Dataset Single-Cam (SCT) | Ứng dụng Smart City mục tiêu |
|---|---|---|---|---|
| **Track A — Smart Traffic & ITS *(Primary v1)*** | Theo dõi phương tiện xuyên ngã tư, nội khu đô thị, bãi xe | **`Synthehicle`** *(M3 đã benchmark `Town01-N-day` & `Town01-O-day`)*, **`CityFlow`** (`AI City Challenge`) | **`VisDrone-MOT`** (góc cao, vật thể nhỏ), `UA-DETRAC` | Đếm xe đa làn, phát hiện đỗ xe sai quy định, truy vết xe xuyên cổng–hầm |
| **Track B — Building & Retail Security *(Optional v1)*** | Theo dõi người đi bộ xuyên sảnh, hành lang, TTTM | **`Wildtrack`** *(400 frame @ 2 FPS chồng lấn)*, **`MMPTrack`** *(NDA)*, `AI City People` | **`MOT17`**, `MOT20`, `DanceTrack` | Truy vết người lạc/đối tượng nghi vấn xuyên camera, phát hiện xâm nhập, lảng vảng, vật thể bỏ quên |

*(Ghi chú phạm vi: Các bài toán chuyên biệt hóa giao thông VN như **LPR Temporal Voting**, fine-tuning xe máy/người lái và **VN Traffic Proxy Metrics** được tách sang **Project 2 `smart-traffic-vn`** để không chồng lấn với `edge-mtmc-tracker`.)*

---

## 4. Goals, Non-Goals & Anti-Goals

### Goals (Phải đạt)
- **G1 — Cải tiến định lượng Single-Camera Tracking:** Cài đặt `C-BIoU` + `NSA Kalman` + tham số Scale/FPS-invariant; đạt cải thiện rõ rệt về `IDF1` và giảm `IDSW` so với `BaseDetector + ByteTrack` gốc trên `VisDrone-MOT` và/hoặc `MOT17`.
- **G2 — Cải tiến Cross-Camera MTMC & Tiết kiệm Re-ID:** Cài đặt **Lazy Quality-Aware Keyframe Re-ID** (`512-dim float16`) + **Spatio-Temporal Camera Graph** + **`Qdrant`** (Online) / **$k$-Reciprocal Re-ranking + Constrained `HAC`** (Offline); chứng minh giảm `> 75%` số lần gọi model Re-ID so với *Every-frame Re-ID* mà vẫn giữ hoặc tăng `MTMC IDF1 / HOTA`.
- **G3 — Tiết kiệm băng thông ~99% (Edge-Cloud Split):** Node Edge chỉ gửi payload JSON/binary metadata + vector `512-dim float16` qua `NATS JetStream`, đạt mức truyền tải `<= 10 KB/s` mỗi camera (so với `4–8 Mbps` RTSP thô).
- **G4 — Tối ưu Runtime trên phần cứng thực tế (`RTX 5060 8 GiB`):** Xuất `ONNX` (`onnxslim`) và `TensorRT 10.8+ FP16` via Python `trt.Builder` (tùy chọn `INT8` PTQ mixed-precision); chạy đồng thời **4 luồng camera trên 1 Native WSL2 Multi-Stream Batched GPU Worker** kết hợp Docker CPU infra với Peak VRAM `< 6.5 GiB` (`< 6,656 MiB`).
- **G5 — Lớp ứng dụng Smart City chống báo động giả:** Xây dựng State Machine xác nhận sự kiện theo `global_id` (lọc nhiễu ngắn hạn, đỗ xe sai có kiểm tra tốc độ dòng xe xung quanh, xâm nhập/lảng vảng, vật thể bỏ quên với dual-rate background model).

### Non-Goals (Không làm trong phạm vi v1)
- Không tự huấn luyện model Re-ID từ đầu hay fine-tune domain giao thông VN trong repo này (dùng pretrained weights sạch rò rỉ dữ liệu như `VeRi-776` / `VehicleID` / `MSMT17`; domain VN tách sang **Project 2 `smart-traffic-vn`**).
- Không triển khai nhận diện khuôn mặt sinh trắc học (*Face Recognition*) để đảm bảo Privacy-by-Design và phù hợp camera góc cao.
- Không build giao diện quản trị người dùng đa tenant phức tạp (chỉ tập trung 2D Map / `Rerun.io` Replay + Alerts + Metrics).
- Không đưa Rust `edge-rs`, `$0` Cloudflare stack hay Tier-2 `gemini-decision-1` vào đường găng `v1 (M1–M5)` (đây là mở rộng `v2 / Post-M5`).

### Anti-Goals (Tuyệt đối tránh)
- **Không dùng số liệu ước lượng hoặc bịa đặt:** Mọi bảng `HOTA`, `IDF1`, `FPS`, `VRAM` trong `STATUS.md` chỉ điền sau khi chạy script đo thực tế.
- **Không biến project thành script gọi sẵn `model.track()` của Ultralytics:** Toàn bộ lõi SCT (`C-BIoU`, `NSA Kalman`, `Lazy Re-ID`) và MTMC Associator phải được thiết kế module hóa sau `BaseDetector` (tách khỏi `AGPL-3.0`), có unit test và ablation test độc lập.
- **Không dùng dataset bị thu hồi (`DukeMTMC`) và không dùng `CityFlow-ReID` weights để chấm `CityFlow` (tránh data leakage).**

---

## 5. Chỉ tiêu nghiệm thu định lượng (Acceptance KPIs)

| Hạng mục | Chỉ số đo | Mục tiêu thiết kế (Target) | Ghi chú đo lường & Go/No-Go |
|---|---|---|---|
| **Single-Cam SCT** | `Δ IDF1` & `Δ IDSW` vs `ByteTrack` gốc | `IDF1` tăng `>= +2.0%` và `IDSW` giảm `>= 20%` trên `VisDrone-MOT` / `MOT17` | Đo bằng `TrackEval` cùng một bộ detections *(nếu `< +2.0%`, phân tích lỗi detector/tuning trước khi qua M3)* |
| **Multi-Cam MTMC** | `MTMC IDF1` / `HOTA` | Cải thiện `>= +4.0% IDF1` khi bật `Quality Pooling + ST Graph + Re-ranking` so với Cosine Naive | Đo bằng `eval/mtmc_metrics.py` (thuần NumPy/SciPy + `TrackEval` shim) trên `Synthehicle` *(đã đo `M-Base → E5` ở M3)* / `CityFlow` / `Wildtrack` |
| **Lazy Re-ID Efficiency** | Tỷ lệ giảm suy luận Re-ID | Giảm `>= 80%` số crop phải chạy qua mạng Re-ID so với *Every-frame* | Đếm trực tiếp số forward pass |
| **Edge Throughput** | FPS & Multi-stream VRAM (`RTX 5060 8 GiB`) | `>= 25 FPS/luồng` (khi chạy 4 luồng batched TRT `FP16`), Peak VRAM `< 6.5 GiB` (`< 6,656 MiB`) | Đo `nvidia-smi` + telemetry worker *(M4 15-min soak `M4_soak_15m.json`: **`29.50 FPS/luồng`**, **`1,481.56 MiB`** PASS)* |
| **Network Bandwidth** | Băng thông truyền lên Central | `<= 10 KB/s` mỗi camera (tiết kiệm `~99%` so với RTSP 1080p) | Đo kích thước payload `NATS JetStream` / giây *(M3 `8.40 KB/s`; M4 15-min soak: **`8.30 KB/s/cam`** PASS)* |
| **Central Latency** | Độ trễ ghép Global ID | `P95 <= 50 ms` từ khi nhận metadata đến khi xuất Global ID | Đo timestamp end-to-end trong Central Server *(M3 Online Qdrant `P95 = 6.03/6.25 ms`; M4 15-min soak: **`18.00 ms`** PASS)* |
| **Rule Anti-False-Alarm** | Tỷ lệ giảm cảnh báo giả | Giảm `>= 70%` false alarm so với baseline kích hoạt theo từng frame | Đo trên tập clip nhiễu/tắc đường tổng hợp |

---

## 6. Lộ trình Milestone (`M0–M5`, 10–11 tuần + `v2` Optional)

- **M0 (Done):** Hoàn tất bộ tài liệu nghiên cứu, kiến trúc, công thức toán học và hợp đồng dữ liệu (`docs/01..11`, `ADR-001..005`) và đồng bộ hóa ngăn xếp `v1`.
- **M1 (Tuần 1–2 — Done):** Dựng môi trường `uv` (`Python 3.12`) trên WSL2 tương thích `RTX 5060 (sm_120)`; tải & chuẩn hóa `VisDrone-MOT` (`Synthehicle` lùi sang M3); dựng Baseline `B0` (`TrackEval`) **và 2-cam Walking Skeleton** (`MediaMTX → Native Batched Worker → NATS → FastAPI`).
- **M2 (Tuần 3–4 — Done):** Triển khai cải tiến lõi SCT (`C-BIoU` đã vá cascade, scale-proportional `NSA Kalman`, `Scale/FPS-invariant`, `CMC`, `MOD Motion Gate`), tích hợp `create_tracker()` cho `EdgeWorker` và `eval/`, full Unit Tests và đo Ablation `B0_internal / E1–E2+CMC` trên `VisDrone2019-MOT-val` (`IDSW -74.8%` `238 → 60`, `AssA +2.94%`; Go/No-Go Diagnostic `IDF1` ghi nhận tại `STATUS.md` & `LESSONS.md`).
- **M3 (Tuần 5–7 — Done):** Chuẩn hóa `Synthehicle` (`Town01-N-day`, `Town01-O-day`), triển khai `LazyQualityGate` (`OnnxReIDEmbedder`/`TorchReIDEmbedder` `ResNet34-VeRi776`, `512-dim f16`) + `Central MTMC Engine` (`QualityWeightedPooler`, `SpatioTemporalGraph`, `QdrantVectorGallery`, `OnlineMTMCAssociator`, `OfflineMTMCAssociator` $k$-Reciprocal + Constrained `HAC`), nối thông `Edge ↔ NATS ↔ Qdrant ↔ Central`, hoàn tất MTMC evaluator (NumPy/SciPy + `TrackEval`) và đo Ablation `M-Base → E5` (`-95.86%` Re-ID, `8.40 KB/s/cam`, `Qdrant` Online `P95 = 6.03 ms` / `6.25 ms` `gallery>=100`, `MTMC IDF1 35.50% → 39.36%` / `Town01-N +8.35` điểm (IDF1 chuẩn, tính lại `2026-12-16`); Go/No-Go Diagnostic ghi tại `STATUS.md` & `LESSONS.md`).
- **M4 (Tuần 8–9 — Done):** Tối ưu `ONNX (onnxslim)` / Python `trt.Builder` `FP16`/`INT8`/`INT8-mixed` (`TRT 10.16.1.11` trên `RTX 5060 sm_120`), dựng `TrtDetector` + `TrtReIDEmbedder` + `FFmpegNVDEC*Source` (`6`-slot pinned ring buffer + depth-2 burst queue), chạy **1 Native WSL2 4-Stream Batched Worker + Docker CPU Infra (`MediaMTX`, `NATS`, `Qdrant`, `central-mtmc`)**, pass `4/4` `tests/integration` (`0` skipped), và vượt tất cả 7 cổng trong bài soak live 15 phút (`M4_soak_15m.json`, `git_sha="aeb9382"`: **`29.50 FPS/luồng`**, Peak VRAM **`1,481.56 MiB`**, Wire **`8.30 KB/s/cam`**, Central Keyframe **`P95 = 18.00 ms`**, `rss_stable=true`, `tracks_stable=true`; `INT8`/`INT8-mixed` bị `CV_MODEL_004` từ chối & fallback về `FP16`).
- **M5 (Tuần 10–11):** Hoàn thiện 4 `Smart City Rule Engine` (Anti-False-Alarm), `FastAPI + 2D Map / Rerun.io`, chạy toàn bộ regression tests và cập nhật `STATUS.md`.
- **v2 (Post-M5, Optional):** Mở rộng Rust `edge-rs` / `PyO3`, `Axum`, `$0` Cloudflare Workers/D1/R2, `go2rtc` và Tier-2 `gemini-decision-1`.
