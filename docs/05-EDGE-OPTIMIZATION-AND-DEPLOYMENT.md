# 05 — Edge Optimization, Quantization & Deployment

> **Tài liệu liên quan:** [02 — Architecture](./02-ARCHITECTURE.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md) · [ADR-003](./adr/ADR-003-rtx5060-blackwell-and-edge-runtime.md)

---

## 1. Phần cứng phát triển & Mục tiêu Edge Deployment

### 1.1. Máy phát triển & mô phỏng cục bộ (Đã xác nhận)

| Thành phần | Thông số thực tế | Lưu ý tương thích & Giới hạn |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, kiến trúc **Blackwell `sm_120`**) | Yêu cầu **CUDA `12.8+`** (hoặc `13.x`), **PyTorch `2.7+/cu128+`**, **TensorRT `10.x`** có nhân `sm_120`. Các wheel cũ biên dịch cho `sm_89`/`sm_90` sẽ gặp lỗi `no kernel image is available for execution on the device` |
| **CPU** | `Intel(R) Core(TM) i7-10700` (8 nhân / 16 luồng) | Đủ chạy 4 container Edge mô phỏng song song (decode video + SCT + Redis pub) |
| **RAM** | `23 GiB` tổng (~`16 GiB` khả dụng) | Giữ tổng footprint tất cả container `< 14 GiB` để tránh swap trên WSL2 |

### 1.2. Ma trận thiết bị Edge mục tiêu ngoài thực địa

| Thiết bị Edge | Runtime khuyến nghị | Độ chính xác | Năng lực dự kiến |
|---|---|---|---|
| **NVIDIA Jetson Orin Nano 8GB** | TensorRT `FP16`/`INT8` + DeepStream (`NVDEC`) | `FP16` / `INT8` | 4–6 luồng 1080p @ 10–15 FPS |
| **NVIDIA Jetson Orin NX 16GB / L4 Server** | TensorRT `FP16`/`INT8` + DeepStream | `FP16` / `INT8` | 8–16 luồng 1080p @ 15 FPS |
| **Intel Mini PC / NUC (iGPU)** | OpenVINO `INT8` / ONNX Runtime | `INT8` | 2–4 luồng @ 10–15 FPS |
| **ARM SBC (Orange Pi 5 / RK3588)** | RKNN Toolkit 2 (`INT8`) | `INT8` | 2–3 luồng @ 10 FPS |

---

## 2. Model Zoo & Dự toán tài nguyên trên `RTX 5060 (8 GiB)`

Để chạy đồng thời **4 luồng Edge Node** trên 1 GPU `8,151 MiB` (giữ trần sử dụng VRAM an toàn `< 6.5 GiB` để trừ chi phí CUDA context & OS display trên WSL2), hệ thống chọn các model nhẹ có tỷ lệ Accuracy/Latency tối ưu:

| Vai trò | Nhánh Traffic (Track A) | Nhánh Person (Track B) | Input Size | Tham số | Precision mục tiêu |
|---|---|---|---|---|---|
| **Detector** | `YOLO11n` / `YOLO11s` | `YOLO11n` / `YOLO11s` | `640×640` (hoặc `960×960` cho `VisDrone` vật thể nhỏ) | `2.6M` / `9.4M` | **TensorRT `FP16`** (thử nghiệm `INT8`) |
| **Re-ID Embedder** | `ResNet18-IBN` / `MobileNetV3-ReID` | `OSNet-x0_25` / `OSNet-AIN-x1_0` | `256×256` (xe) / `256×128` (người) | `0.6M – 11M` | **TensorRT `FP16`** |
| **SCT Core** | `C-BIoU` + `NSA Kalman` | `C-BIoU` + `NSA Kalman` | Vector bbox | Thuần NumPy/CPU | `FP64`/`FP32` CPU (`< 1 ms/frame`) |

### Chiến lược dùng chung Engine khi mô phỏng đa luồng
- Nếu chạy **4 container Edge độc lập** trên 1 GPU 8GB: mỗi TensorRT context tốn ~`350–600 MiB` VRAM CUDA context. `4 × 600 MiB ≈ 2.4 GiB` + trọng số FP16 + frame buffers = khoảng `3.2–4.2 GiB` tổng VRAM (nằm gọn dưới ngưỡng `6.5 GiB`).
- Nếu cần scale lên **8–12 luồng trên 1 GPU**, chuyển sang mô hình **Shared Inference Worker (Multi-Stream Batched Edge Node)**: 1 tiến trình TensorRT nhận batch `B=4..8` frame từ nhiều camera để loại bỏ trùng lặp CUDA context.

---

## 3. Quy trình Export & Lượng tử hóa (PyTorch → ONNX → TensorRT)

```mermaid
flowchart LR
    PT["PyTorch Checkpoint (.pt / .pth)"] -->|"opset=17, dynamic batch"| ONNX["ONNX Graph (.onnx)"]
    ONNX -->|"onnxsim simplify"| SIM["Simplified ONNX"]
    SIM -->|"trtexec --fp16"| FP16["TensorRT FP16 Engine (.engine)"]
    SIM -->|"trtexec --int8 + Calib Cache (500 imgs)"| INT8["TensorRT INT8 Engine (.engine)"]
    FP16 -->|"bench_edge.py + TrackEval"| EVAL["Compare HOTA / IDF1 / FPS / VRAM"]
    INT8 -->|"bench_edge.py + TrackEval"| EVAL
```

### Quy tắc kỹ thuật khi Export & Quantize

1. **Dynamic Batch Axes cho Re-ID:**  
   Vì số lượng keyframe vượt qua `Lazy Quality Gate` ở mỗi frame thay đổi từ `0` đến `N` (thường `1–8` crops), model Re-ID bắt buộc export với `dynamic_axes={"images": {0: "batch"}}` và build TensorRT Optimization Profile:
   `minShapes=images:1x3x256x128`, `optShapes=images:4x3x256x128`, `maxShapes=images:16x3x256x128`.
2. **Bảo vệ lớp đầu ra khi chạy `INT8` PTQ (Mixed-Precision Fallback):**  
   Với bài toán vật thể nhỏ (`VisDrone-MOT`), lượng tử hóa toàn bộ sang `INT8` thường làm tụt mạnh `Recall` ở nhánh P3/detect head. Do đó:
   - Dùng bộ dữ liệu hiệu chuẩn (`calibration set`) **500 ảnh đại diện đúng domain** (ngày, đêm, vật thể xa/gần).
   - Giữ các lớp đầu ra regression/head ở `FP16` (`--precisionConstraints=obey` / `--layerPrecisions` cho Detect Head) nếu `Δ HOTA > 1.5%`.
3. **Không dùng chung Engine giữa `RTX 5060` và `Jetson`:**  
   File `.engine` của TensorRT gắn chặt với kiến trúc SM (`sm_120` trên RTX 5060 khác `sm_87` trên Jetson Orin). Trong repo chỉ lưu script `ops/export_trt.py` để build `.engine` tại máy đích, còn file trung gian chuẩn trao đổi là `.onnx`.

---

## 4. Tối ưu Băng thông & Suy luận thông minh tại Edge

### 4.1. Tiết kiệm băng thông > 99% (Tính toán định lượng)

So sánh băng thông cho **1 camera 1080p @ 15 FPS**:
- **Stream RTSP H.264 thô:** ~`4 Mbps` = `500 KB/s` (`43.2 GB/ngày/camera`).
- **Edge-MTMC Metadata Stream:**
  - `15 frames/s` × trung bình `8 objects/frame` → gom batch `5 Hz` (`200 ms/tin`) ≈ `~1.8 KB/s` cho `tracklet.update`.
  - `Lazy Re-ID` (`~0.5–1.5` keyframe/giây toàn cảnh, vector `256-dim` `float16` = `512 bytes` ≈ `684 bytes` Base64) ≈ `~1.0–1.5 KB/s` cho `tracklet.keyframe`.
  - **Tổng băng thông Edge → Central:** **`~2.5 – 4.0 KB/s`** (`~20–32 Kbps`) → **tiết kiệm ~99.2% – 99.5% băng thông** so với video thô.

### 4.2. MOD Motion Gating & Frame-Skipping thích nghi

- **MOD Motion Gating:** Ở camera tĩnh ban đêm hoặc hành lang vắng, `MOG2` kiểm tra mức thay đổi nền trong `< 1 ms` CPU. Khi không có chuyển động và không có track đang hoạt động, Detector nghỉ hoàn toàn → giảm tải GPU trung bình 40–70% vào khung giờ thấp điểm.
- **Frame-Skipping + `C-BIoU`:** Với luồng 30 FPS gốc, Edge Node lấy mẫu đều `15 FPS` (bỏ 1 frame), dựa vào `C-BIoU` để nối mạch quỹ đạo mượt mà mà nhân đôi được số camera tối đa trên một GPU.

---

## 5. Kiến trúc Docker Compose Mô phỏng Edge-Cloud trên 1 máy

Để kiểm chứng hệ thống phân tán ngay trên máy phát triển (`RTX 5060 + 16-thread CPU`), `ops/docker-compose.yml` dựng cụm dịch vụ hoàn chỉnh:

| Service | Vai trò | Giới hạn tài nguyên mô phỏng | Port / Endpoint |
|---|---|---|---|
| `redis` | Message Bus (`Redis Streams`) | `512 MB` RAM | `6379` |
| `edge-cam-1 .. edge-cam-4` | 4 Edge Node đọc video `Wildtrack`/`CityFlow`, chạy TensorRT/ONNX + SCT + Lazy Re-ID | `--gpus all`, giới hạn CPU `2 cores` & RAM `2 GB` mỗi node | Metrics `:9101..9104` |
| `central-mtmc` | Central Aggregator (FAISS + ST Graph + Rule Engine + FastAPI) | CPU-only (`4 cores`, `2 GB` RAM) để chứng minh Central rất nhẹ | `:8000` (REST/WS) |
| `prometheus` & `grafana` | Thu thập & hiển thị FPS, VRAM, Re-ID skip ratio, payload bytes, latency | `1 GB` RAM | `:9090`, `:3000` |
| `ui` | 2D Tactical Map & Multi-Cam Live Monitor | Static / Nginx | `:5173` |
