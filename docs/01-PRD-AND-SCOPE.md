# 01 — Product Requirements Document (PRD) & Scope

> **Trạng thái:** `M0 — Specification Approved for Implementation`  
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

**`edge-mtmc-tracker`** giải quyết trọn vẹn cả 4 nút thắt bằng kiến trúc **Edge-Cloud Hybrid** tách biệt rõ: **Edge Node** làm Detection + Improved SCT + **Lazy Quality-Aware Re-ID**, chỉ gửi metadata siêu nhẹ (`~2–5 KB/s/cam`); **Central Server** giải bài toán **Spatio-Temporal Cross-Camera MTMC** và **Track-based Anti-False-Alarm Rules**.

---

## 2. Đối tượng sử dụng (User Personas)

| Persona | Nhu cầu cốt lõi | Cách tương tác với hệ thống |
|---|---|---|
| **Smart City / Security Operator** | Xem vị trí đối tượng xuyên camera trên bản đồ 2D, nhận cảnh báo ít báo giả (đỗ xe sai, xâm nhập, lảng vảng, vật thể bỏ quên), tìm kiếm nhanh theo đối tượng/biển số | Giao diện **2D Tactical Map + Multi-Cam Live View**, bảng cảnh báo & truy vấn lịch sử Global ID |
| **CV / Tracking Researcher** | Tái lập thí nghiệm, thực hiện **Ablation Study** từng module cải tiến (`C-BIoU`, `NSA Kalman`, `Lazy Re-ID`, `ST Graph`, `k-Reciprocal`) trên dataset có GT chuẩn | CLI benchmark (`eval/`), file config YAML tái lập, báo cáo `TrackEval` (`HOTA`, `IDF1`, `MOTA`, `IDSW`) |
| **Edge / MLOps AI Engineer** | Tối ưu model sang `ONNX`/`TensorRT FP16/INT8`, kiểm soát VRAM `< 6.5 GB` khi mô phỏng đa luồng, theo dõi latency và thông lượng | Docker Compose Edge-Cloud, `ops/` scripts, Prometheus metrics (`FPS`, `VRAM`, `e2e_latency_ms`, `bytes_per_sec`) |

---

## 3. Phạm vi hai nhánh Domain Benchmark (Dual-Domain Proof)

Để chứng minh thuật toán không bị overfit vào một loại góc máy hay một loại đối tượng, dự án định nghĩa **2 nhánh benchmark chính** (có thể chạy độc lập hoặc song song):

| Nhánh | Bài toán đại diện | Dataset có Global GT (MTMC) | Dataset Single-Cam (SCT & Transfer) | Ứng dụng Smart City mục tiêu |
|---|---|---|---|---|
| **Track A — Smart Traffic & ITS** | Theo dõi phương tiện xuyên ngã tư, nội khu đô thị, bãi xe | **`CityFlow`** (`AI City Challenge`), **`Synthehicle`** | **`VisDrone-MOT`** (proxy mật độ xe máy/ô tô góc cao & vật thể nhỏ tại VN), `UA-DETRAC` | Đếm xe đa làn, phát hiện đỗ xe sai quy định, LPR Temporal Voting, truy vết xe xuyên cổng–hầm |
| **Track B — Building & Retail Security** | Theo dõi người đi bộ xuyên sảnh, hành lang, TTTM | **`Wildtrack`**, **`MMPTrack`**, `AI City People` | **`MOT17`**, `MOT20`, `DanceTrack` | Truy vết người lạc/đối tượng nghi vấn xuyên camera, phát hiện xâm nhập, lảng vảng, vật thể bỏ quên |

---

## 4. Goals, Non-Goals & Anti-Goals

### Goals (Phải đạt)
- **G1 — Cải tiến định lượng Single-Camera Tracking:** Cài đặt `C-BIoU` + `NSA Kalman` + tham số Scale/FPS-invariant; đạt cải thiện rõ rệt về `IDF1` và giảm `IDSW` so với `YOLO11 + ByteTrack` gốc trên `VisDrone-MOT` và/hoặc `MOT17`.
- **G2 — Cải tiến Cross-Camera MTMC & Tiết kiệm Re-ID:** Cài đặt **Lazy Quality-Aware Keyframe Re-ID** + **Spatio-Temporal Camera Graph** + **$k$-Reciprocal Re-ranking / HAC**; chứng minh giảm `> 75%` số lần gọi model Re-ID so với *Every-frame Re-ID* mà vẫn giữ hoặc tăng `MTMC IDF1 / HOTA`.
- **G3 — Tiết kiệm băng thông > 99% (Edge-Cloud Split):** Node Edge chỉ gửi payload JSON/binary metadata + vector `float16`, đạt mức truyền tải `< 10 KB/s` mỗi camera (so với `4–8 Mbps` RTSP thô).
- **G4 — Tối ưu Runtime trên phần cứng thực tế (`RTX 5060 8GB`):** Xuất `ONNX` và `TensorRT FP16` (kèm thử nghiệm `INT8` PTQ); chạy đồng thời tối thiểu **4 luồng Edge Container** mô phỏng real-time trên 1 GPU 8GB với Peak VRAM `< 6.5 GiB`.
- **G5 — Lớp ứng dụng Smart City chống báo động giả:** Xây dựng State Machine xác nhận sự kiện theo `track_id` (lọc nhiễu ngắn hạn, đỗ xe sai, xâm nhập/lảng vảng, vật thể bỏ quên với MOD).
- **G6 — Khả năng chuyển giao sang bài toán không có GT (Camera VN):** Thiết lập bộ **Proxy Metrics** (đếm tay đối chiếu, `Unique ID Ratio`, `Track Fragmentation Rate`) và kiểm chứng trên video giao thông góc cao/mật độ xe máy.

### Non-Goals (Không làm trong phạm vi v1)
- Không tự huấn luyện model Re-ID từ đầu trên tập dữ liệu quy mô triệu ảnh (tận dụng pretrained weights chuẩn từ `Torchreid` / `FastReID` và chỉ fine-tune nhẹ nếu cần).
- Không triển khai nhận diện khuôn mặt sinh trắc học (*Face Recognition*) để đảm bảo Privacy-by-Design và phù hợp camera góc cao.
- Không build giao diện quản trị người dùng đa tenant phức tạp (chỉ tập trung Dashboard 2D Map + Live Streams + Alerts + Metrics).

### Anti-Goals (Tuyệt đối tránh)
- **Không dùng số liệu ước lượng hoặc bịa đặt:** Mọi bảng `HOTA`, `IDF1`, `FPS`, `VRAM` trong `STATUS.md` chỉ điền sau khi chạy script đo thực tế.
- **Không biến project thành script gọi sẵn `model.track()` của Ultralytics:** Toàn bộ lõi SCT (`C-BIoU`, `NSA Kalman`, `Lazy Re-ID`) và MTMC Associator phải được thiết kế module hóa, có unit test và ablation test độc lập.
- **Không dùng dataset bị thu hồi (`DukeMTMC`).**

---

## 5. Chỉ tiêu nghiệm thu định lượng (Acceptance KPIs)

| Hạng mục | Chỉ số đo | Mục tiêu thiết kế (Target) | Ghi chú đo lường |
|---|---|---|---|
| **Single-Cam SCT** | `Δ IDF1` & `Δ IDSW` vs `ByteTrack` gốc | `IDF1` tăng `≥ +2.0%` và `IDSW` giảm `≥ 20%` trên `VisDrone-MOT` / `MOT17` | Đo bằng `TrackEval` cùng một bộ detections |
| **Multi-Cam MTMC** | `MTMC IDF1` / `HOTA` | Cải thiện `≥ +4.0% IDF1` khi bật `Quality Pooling + ST Graph + Re-ranking` so với Cosine Naive | Đo trên `Wildtrack` / `Synthehicle` / `CityFlow` |
| **Lazy Re-ID Efficiency** | Tỷ lệ giảm suy luận Re-ID | Giảm `≥ 80%` số crop phải chạy qua mạng Re-ID so với *Every-frame* | Đếm trực tiếp số forward pass |
| **Edge Throughput** | FPS & Multi-stream VRAM (`RTX 5060 8GB`) | `≥ 25 FPS/luồng` (khi chạy 4 luồng TensorRT FP16 song song), Peak VRAM `< 6.5 GiB` | Đo `nvidia-smi` + telemetry container |
| **Network Bandwidth** | Băng thông truyền lên Central | `≤ 10 KB/s` mỗi camera (tiết kiệm `> 99%` so với RTSP 1080p) | Đo kích thước payload Redis Streams / giây |
| **Central Latency** | Độ trễ ghép Global ID | `P95 ≤ 50 ms` từ khi nhận metadata đến khi xuất Global ID | Đo timestamp end-to-end trong Central Server |

---

## 6. Lộ trình Milestone (`M0–M5`)

- **M0 (Done):** Hoàn tất bộ tài liệu nghiên cứu, kiến trúc, công thức toán học và hợp đồng dữ liệu (`docs/01..08`, `ADR-001..003`).
- **M1 (Tuần 1–2):** Tải & chuẩn hóa dataset (`VisDrone-MOT`, `Wildtrack` / `Synthehicle`), dựng pipeline `YOLO11 + Vanilla ByteTrack + TrackEval` để có Baseline `B0`.
- **M2 (Tuần 3–4):** Triển khai cải tiến lõi SCT (`C-BIoU`, `NSA Kalman`, `Scale/FPS-invariant`, `CMC`, `MOD Motion Gate`) và đo Ablation `E1–E2`.
- **M3 (Tuần 5–6):** Triển khai `Lazy Quality-Aware Re-ID` + `Central MTMC Aggregator` (`ST Graph`, `FAISS`, `k-Reciprocal` / `HAC`) và đo Ablation `E3–E5`.
- **M4 (Tuần 7):** Tối ưu `ONNX / TensorRT FP16 & INT8` trên `RTX 5060`, đóng gói Docker Compose đa luồng Edge-Cloud, đo trade-off benchmark.
- **M5 (Tuần 8):** Hoàn thiện `Smart City Rule Engine` (Anti-False-Alarm), `FastAPI + 2D Map UI`, chạy toàn bộ regression tests và cập nhật `STATUS.md`.
