# 05 — Edge Optimization, Quantization & Deployment

> **Tài liệu liên quan:** [02 — Architecture](./02-ARCHITECTURE.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md) · [ADR-003](./adr/ADR-003-rtx5060-blackwell-and-edge-runtime.md)

---

## 1. Phần cứng phát triển & Mục tiêu Edge Deployment

### 1.1. Máy phát triển & mô phỏng cục bộ (Đã xác nhận)

| Thành phần | Thông số thực tế | Lưu ý tương thích & Giới hạn |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, kiến trúc **Blackwell `sm_120`**, driver `610.62`) | Yêu cầu **CUDA `12.8+`** (hoặc `13.x`), **PyTorch `2.7+/cu128+`**, **TensorRT `10.8+`** có nhân `sm_120`. Lưu ý: máy WSL2 hiện **không có `nvcc`/`trtexec`/`gstreamer`/`sudo`** nên build engine qua **Python `tensorrt` API (`trt.Builder`)** |
| **CPU** | `Intel(R) Core(TM) i7-10700` (8 nhân / 16 luồng) | Đủ chạy **1 Native WSL2 Batched GPU Worker** (4 luồng camera) + Docker CPU infra (`MediaMTX`, `NATS`, `Qdrant`, `Central`) |
| **RAM / Python** | `23 GiB` tổng (~`16 GiB` khả dụng) / **`Python 3.12.16` (ghim qua `uv`)** | Host mặc định `3.14.4` nhưng phải ghim `Python 3.12` để ổn định wheel CUDA/TRT/`TrackEval`; giữ tổng footprint `< 14 GiB` |

### 1.2. Ma trận thiết bị Edge mục tiêu ngoài thực địa

| Thiết bị Edge | Runtime khuyến nghị | Độ chính xác | Năng lực dự kiến |
|---|---|---|---|
| **NVIDIA Jetson Orin Nano 8GB** | TensorRT `FP16`/`INT8` + DeepStream (`NVDEC`) | `FP16` / `INT8` | 4–6 luồng 1080p @ 10–15 FPS |
| **NVIDIA Jetson Orin NX 16GB / L4 Server** | TensorRT `FP16`/`INT8` + DeepStream | `FP16` / `INT8` | 8–16 luồng 1080p @ 15 FPS |
| **Intel Mini PC / NUC (iGPU)** | OpenVINO `INT8` / ONNX Runtime | `INT8` | 2–4 luồng @ 10–15 FPS |
| **ARM SBC (Orange Pi 5 / RK3588)** | RKNN Toolkit 2 (`INT8`) | `INT8` | 2–3 luồng @ 10 FPS |

---

## 2. Model Zoo & Dự toán tài nguyên trên `RTX 5060 (8 GiB)`

Để chạy đồng thời **4 luồng camera** trên 1 GPU `8,151 MiB` (giữ trần sử dụng VRAM an toàn `< 6.5 GiB` / `< 6,656 MiB` vì Windows WDDM + WSL2 đã chiếm sẵn `0.6–1.5 GiB`, để lại `~6.5–7.4 GiB` khả dụng), hệ thống chọn các model nhẹ có tỷ lệ Accuracy/Latency tối ưu:

| Vai trò | Nhánh Traffic (Track A) | Nhánh Person (Track B) | Input Size | Tham số | Precision mục tiêu |
|---|---|---|---|---|---|
| **Detector (`BaseDetector`)** | `YOLO11n/s` *(R&D)* / `RT-DETR` · `DEIMv2-Nano` *(Apache-2.0)* | `YOLO11n/s` *(R&D)* / `RT-DETR` *(Apache-2.0)* | `640×640` (hoặc `960×960` cho `VisDrone` vật thể nhỏ) | `2.6M – 11M` | **TensorRT `10.8+ FP16`** (thử nghiệm `INT8`) |
| **Re-ID Embedder** | `ResNet18-IBN` / `MobileNetV3-ReID` (`512-dim`) | `OSNet-x0_25` / `OSNet-AIN-x1_0` (`512-dim`) | `256×256` (xe) / `256×128` (người) | `0.6M – 11M` | **Standalone TRT `FP16`** |
| **SCT Core** | `C-BIoU` + `NSA Kalman` | `C-BIoU` + `NSA Kalman` | Vector bbox | Thuần NumPy/CPU | `FP64`/`FP32` CPU (`< 1 ms/frame`) |

### Chiến lược 1 Shared Batched Context ngay từ Ngày 1 (Thay 4 Process rời)
- **Vì sao không chạy 4 process/container riêng trên RTX 5060 WSL2:** Mỗi tiến trình Python + PyTorch/Kornia + Detector TRT + Re-ID TRT + NVDEC DPB (`100–250 MiB/stream`) tiêu tốn thực tế **`0.8–1.5 GiB` VRAM**, khiến 4 tiến trình độc lập dễ chạm ngưỡng OOM trên WSL2 (và Docker WSL2 chỉ có `runc`, không chạy được `--gpus all`).
- **Kiến trúc chuẩn (`M1–M5`):** Chạy **1 tiến trình Native WSL2 Single-Process Multi-Stream Batched GPU Worker** duy nhất, dùng chung **1 CUDA/TensorRT Context** với batch `B=4` cho Detector và dynamic batch `1..32` cho Re-ID — tiết kiệm >50% VRAM và RAM hệ thống.

---

## 3. Quy trình Export & Lượng tử hóa (PyTorch → ONNX → Python `trt.Builder`)

```mermaid
flowchart LR
    PT["PyTorch Checkpoint (.pt / .pth)"] -->|"opset=17, dynamic batch"| ONNX["ONNX Graph (.onnx)"]
    ONNX -->|"onnxslim (hoac TRT native folding)"| SIM["Simplified ONNX"]
    SIM -->|"Python trt.Builder FP16 (ops/export_trt.py)"| FP16["TensorRT FP16 Engine (.engine)"]
    SIM -->|"Python trt.Builder INT8 + 500-img Calib"| INT8["TensorRT INT8 Engine (.engine)"]
    FP16 -->|"bench_edge.py + TrackEval"| EVAL["Compare HOTA / IDF1 / FPS / VRAM"]
    INT8 -->|"bench_edge.py + TrackEval"| EVAL
```

### Quy tắc kỹ thuật khi Export & Quantize

1. **Dynamic Batch Axes cho Re-ID (`1..32`):**  
   Vì số lượng keyframe vượt qua `Lazy Quality Gate` ở mỗi batch thay đổi động, model Re-ID bắt buộc export với `dynamic_axes={"images": {0: "batch"}}` và build Optimization Profile khớp với `docs/11`:
   `minShapes=images:1x3x256x256`, `optShapes=images:8x3x256x256`, `maxShapes=images:32x3x256x256` (khớp `ops/export_trt.py` cho `ResNet34-VeRi776`). *(Bỏ `onnxsim` vì không còn bảo trì trên Python 3.12+; dùng `onnxslim` hoặc graph folding tích hợp sẵn của TRT `10.8+`.)*
2. **Dùng Python `tensorrt` API (`ops/export_trt.py`) thay `trtexec` CLI:**  
   Vì máy WSL2 không cài CUDA Toolkit system-wide (`trtexec` vắng mặt), toàn bộ engine `.engine` được biên dịch trực tiếp qua Python `tensorrt.Builder` + wheel `nvidia-cudnn-cu12`/`nvidia-cuda-nvrtc-cu12` do `uv` quản lý.
3. **Bảo vệ lớp đầu ra khi chạy `INT8` PTQ (Mixed-Precision Fallback):**  
   Với bài toán vật thể nhỏ (`VisDrone-MOT`), dùng calibration set **500 ảnh đại diện** và ép giữ Detect Head ở `FP16` nếu `Δ HOTA > 1.5%`.
4. **Không dùng chung Engine giữa `RTX 5060` và `Jetson`:**  
   File `.engine` gắn chặt kiến trúc SM (`sm_120` khác `sm_87`). Chỉ lưu script `ops/export_trt.py` trong Git; `.onnx` là artifact trao đổi chuẩn.

---

## 4. Tối ưu Băng thông & Suy luận thông minh tại Edge

### 4.1. Tiết kiệm băng thông > 99% (Tính toán định lượng)

So sánh băng thông cho **1 camera 1080p @ 15 FPS**:
- **Stream RTSP H.264 thô:** ~`4 Mbps` = `500 KB/s` (`43.2 GB/ngày/camera`).
- **Edge-MTMC Metadata Stream:**
  - `15 frames/s` × trung bình `8 objects/frame` → gom batch `5 Hz` (`200 ms/tin`) ≈ `~1.8 KB/s` cho `tracklet.update`.
  - `Lazy Re-ID` (`~0.5–1.5` keyframe/giây toàn cảnh, vector **`512-dim` `float16` = `1,024 bytes` ≈ `1,368 bytes` Base64**) ≈ `~1.4–2.5 KB/s` cho `mtmc.keyframes`.
  - **Tổng băng thông Edge → Central:** **`~8.3 KB/s/cam`** đo thực tế ở M4 soak (`~66 Kbps`, mức tiết kiệm **`~98.3%`** so với RTSP thô `500 KB/s`, đạt ngưỡng `<= 10 KB/s/cam`).

### 4.2. MOD Motion Gating & Frame-Skipping thích nghi

- **MOD Motion Gating:** Ở camera tĩnh ban đêm hoặc hành lang vắng, `MOG2` kiểm tra mức thay đổi nền trong `< 1 ms` CPU. Khi không có chuyển động và không có track đang hoạt động, Detector nghỉ hoàn toàn → giảm tải GPU trung bình 40–70% vào khung giờ thấp điểm.
- **Frame-Skipping + `C-BIoU`:** Với luồng 30 FPS gốc, Edge Node lấy mẫu đều `15 FPS` (bỏ 1 frame), dựa vào `C-BIoU` để nối mạch quỹ đạo mượt mà mà nhân đôi được số camera tối đa trên một GPU.

---

## 5. Hạ tầng CPU Docker Compose + Native WSL2 GPU Worker

Do Docker WSL2 hiện chỉ có runtime `runc` (không hỗ trợ `--gpus all`), `ops/docker-compose.yml` **chỉ chạy các dịch vụ CPU** nhẹ, còn **Edge GPU Worker** chạy trực tiếp native trên WSL2 qua `.venv` (`uv` Python 3.12) nối tới `MediaMTX` và `NATS` qua `localhost`:

| Service / Process | Môi trường chạy | Vai trò & Giới hạn tài nguyên | Port / Endpoint |
|---|---|---|---|
| `edge-worker` *(Native WSL2)* | `.venv` Python 3.12 (`RTX 5060`) | **1 Single-Process 4-Stream Batched Worker** (`FFmpeg NVDEC`/`PyNvVideoCodec` + `CV-CUDA`/`Kornia` + TRT `FP16` + SCT + Lazy Re-ID) | Metrics `:9101` |
| `mediamtx` | Docker CPU (`bluenviron/mediamtx`) | VMS Media Plane phát/relay 4 luồng RTSP giả lập hoặc camera thật (`~100 MB` RAM) | `:8554` (RTSP), `:8889` (WebRTC) |
| `nats` | Docker CPU (`nats:2-alpine`, JetStream) | Message Bus Apache-2.0 (`mtmc.updates`, `mtmc.keyframes`, `mtmc.lifecycle`) (`~128 MB` RAM) | `:4222`, `:8222` |
| `qdrant` | Docker CPU (`qdrant/qdrant`) | Filter-aware HNSW Vector Gallery (`512-dim` cosine + metadata `cam_id/ts_ms`) (`~512 MB` RAM) | `:6333`, `:6334` |
| `central-mtmc` | Docker CPU (`4 cores`, `2 GB` RAM) | Central Aggregator (ST Graph + Hungarian + Rule Engine + `FastAPI` + `SQLite/DuckDB`) | `:8000` (REST/WS) |
| `prometheus` *(Optional)* | Docker CPU (`512 MB` RAM) | Bật theo profile `observability` khi chạy Soak Test `M4` (tắt mặc định để tiết kiệm RAM) | `:9090` |
| `ui` | Static / Vite / `Rerun.io` | 2D Tactical Map & Multi-Cam Replay Viewer | `:5173` |
