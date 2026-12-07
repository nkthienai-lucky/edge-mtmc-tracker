# 10 — Kiến trúc Polyglot (Rust / Go / Python), GPU Zero-Copy (`kornia-rs`) & Triển khai `\$0/tháng`

> **Tài liệu liên quan:** [02 — Architecture](./02-ARCHITECTURE.md) · [05 — Edge Optimization](./05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md) · [ADR-004](./adr/ADR-004-vms-backbone-vs-standalone-cv-repos.md) · [ADR-005](./adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md)

Tài liệu này thiết kế kiến trúc **hiệu năng cực đại & chi phí vận hành `\$0/tháng`**: kết hợp **Go (`MediaMTX`)** cho tầng VMS/Media Plane, **Rust (`kornia-rs` + `kornia-tensorrt` / `ort` + `C-BIoU`/`NSA Kalman`)** cho luồng nóng suy luận GPU Zero-Copy không GIL, **Python (`kornia` + `Ultralytics` + `TrackEval`)** cho nghiên cứu/train/export, và **Cloud Free Tier (`Cloudflare + HiveMQ + Upstash + Grafana + Modal`)** để triển khai thực tế với `\$0/tháng`.

---

## 1. Phân vai Ngôn ngữ (Polyglot Role Matrix)

Không viết toàn bộ hệ thống bằng một ngôn ngữ duy nhất. Mỗi ngôn ngữ đảm nhận đúng phần việc nó mạnh nhất:

| Ngôn ngữ / Stack | Vai trò trong hệ thống | Thư viện / Công cụ cốt lõi | Lý do kỹ thuật |
|---|---|---|---|
| **Go** | **Media Plane & Lightweight Relay** | `MediaMTX` (RTSP/WebRTC/HLS server), Go sidecar (nếu cần) | Footprint idle ~`10 MB` RAM, goroutine xử lý hàng chục luồng RTSP/WebRTC đồng thời cực ổn định |
| **Rust** | **Edge Hot Path (Zero-Copy GPU + SCT + MQTT)** | `kornia-rs` (`kornia-io`, `kornia-tensor`, `kornia-tensorrt`), `ort`, `cudarc`, `rumqttc` (`rustls`) | **Không có Python GIL, không GC pause**, an toàn bộ nhớ khi thao tác pointer GPU, binary nhỏ gọn cho Edge |
| **Python** | **Research, Training, Export & Benchmark** | `PyTorch`, `kornia` (GPU batch augmentation/geom), `Ultralytics`, `TrackEval`, `FastAPI` (prototype) | Hệ sinh thái training, fine-tune `YOLO11`, export `ONNX/TensorRT`, và chấm `TrackEval` nhanh nhất |
| **TypeScript** *(Tùy chọn `\$0` Cloud)* | **Cloud Control Plane & Alert API** | Cloudflare Workers + D1 + R2 + Vectorize + Pages | Đã chứng minh CPU `< 5 ms`, cold start `0 ms`, `\$0/tháng` trên hệ sinh thái Cloudflare |

---

## 2. Kiến trúc GPU Zero-Copy 3 Tầng (`kornia-rs`, `NVDEC`, `DLPack`, `iceoryx2` / `Zenoh`)

### 2.1. Vì sao pipeline OpenCV thông thường bị nghẽn?

Pipeline Python truyền thống cho 1 frame 1080p (`~6.2 MB` RGB `uint8`) thực hiện ít nhất **4 lần sao chép dư thừa** qua bus PCIe và CPU RAM:
1. `NVDEC` / `FFmpeg` giải mã xong lại đẩy ảnh từ VRAM xuống CPU RAM (`cv::Mat` / `numpy.ndarray`).
2. OpenCV CPU resize, letterbox, chuyển `BGR -> RGB`, `HWC -> CHW`, chuẩn hóa `float32` (`~24.9 MB`).
3. `cudaMemcpy` đẩy ngược `24.9 MB` qua PCIe lên GPU cho TensorRT YOLO.
4. Nếu kích hoạt Re-ID, kéo ảnh về CPU crop từng đối tượng bằng OpenCV rồi lại đẩy ngược crop lên GPU cho `OSNet`.

**Mục tiêu Zero-Copy:** Giữ dữ liệu pixel nằm chết trong **GPU VRAM** từ lúc giải mã (`NVDEC`) cho tới khi ra vector Re-ID, chỉ đưa tọa độ bounding box (`vài trăm bytes`) và vector `float16` (`512 bytes`) ra ngoài.

### 2.2. Sơ đồ Luồng GPU Zero-Copy 3 Tầng

```mermaid
flowchart TB
    subgraph T1["Tier 1: Intra-Process GPU Zero-Copy (Chay muot tren ca WSL2 & Jetson)"]
        RTSP["MediaMTX RTSP Stream"] --> NVDEC["NVDEC Hardware Decode (VRAM NV12 Surface)"]
        NVDEC -->|"CUdeviceptr (0 CPU copy)"| KORNIA["kornia-rs CUDA / Fused Kernel (NV12->RGB, Letterbox, Norm, CHW)"]
        KORNIA -->|"DLPack / Device Ptr"| TRT_YOLO["TensorRT Engine (YOLO11 FP16/INT8 - Stream A)"]
        TRT_YOLO -->|"Device-to-Host: Chi lay boxes (<1 KB)"| SCT["Rust SCT Core (C-BIoU + NSA Kalman + Lazy Quality Gate)"]
        SCT -->|"Chi khi Gate PASS: toa do crop"| GPU_CROP["GPU ROI Align / Crop Kernel (tren VRAM khung hinh goc)"]
        KORNIA -.->|"Giu frame tren GPU den het frame cycle"| GPU_CROP
        GPU_CROP -->|"Device Ptr (Stream B)"| TRT_REID["TensorRT Engine (OSNet / ResNet18-IBN FP16)"]
        TRT_REID -->|"float16 L2-norm vector (512 B)"| PUB["Rust MQTT Publisher (rumqttc + rustls)"]
    end

    subgraph T2["Tier 2: Inter-Process GPU Zero-Copy (Linux Bare-Metal / Jetson)"]
        SHM["iceoryx2 / Eclipse Zenoh SHM"]
        IPC["64-byte cudaIpcMemHandle_t + CUDA Event + DLPack (kDLCUDA)"]
        GPU_CROP -.->|"Xuat handle thay vi copy pixel"| SHM
        SHM -.->|"Map truc tiep VRAM"| OTHER_AI["Other AI Process (VD: LPR OCR / PPE)"]
        IPC -.-> SHM
    end

    subgraph T3["Tier 3: Edge-to-Cloud Zero-Video"]
        MQTT["HiveMQ Cloud / Redis Streams (~2-5 KB/s/cam)"]
        PUB --> MQTT
    end
```

### 2.3. Chi tiết từng tầng Zero-Copy

1. **Tier 1 — Intra-Process GPU Zero-Copy (Lõi mặc định, chạy được ngay trên `RTX 5060 WSL2`):**
   - **Decode (`NVDEC`):** FFmpeg `cuda` hwaccel (đã xác nhận hỗ trợ trên máy: `ffmpeg -hwaccels` có `cuda`) hoặc GStreamer `nvv4l2decoder` xuất thẳng frame dạng `NV12` trong VRAM (`CUdeviceptr`).
   - **Fused GPU Preprocessing (`kornia-rs` CUDA / `cudarc` / `CV-CUDA`):** Thực hiện 4 phép toán (`NV12 → RGB`, `Resize/Letterbox`, `HWC → CHW`, `/ 255.0` → `float16`) trong **1 CUDA kernel gộp duy nhất** thay vì 4 kernel rời, giảm tối đa băng thông đọc/ghi VRAM.
   - **Zero-Copy Tensor Handoff (`DLPack` / Device Pointer):** Giao tensor đầu ra trực tiếp bằng địa chỉ VRAM cho `kornia-tensorrt` (hoặc `ort` CUDA EP với `IoBinding`) qua **async CUDA Stream**, đồng bộ đúng 1 lần khi lấy mảng kết quả bounding box nhỏ (`< 1 KB`) về CPU cho `C-BIoU + NSA Kalman`.
   - **GPU-Resident Lazy Re-ID Crop:** Frame RGB trên VRAM được giữ lại qua hết chu kỳ frame; chỉ khi `Lazy Quality Gate` trả về `PASS`, kernel GPU mới crop + resize trực tiếp từ VRAM đó sang tensor input của TensorRT Re-ID.
2. **Tier 2 — Inter-Process GPU Zero-Copy (`iceoryx2` / `Zenoh` + `CUDA IPC`):**
   - Khi chạy nhiều AI service khác nhau trên cùng 1 máy chủ Linux/Jetson (ví dụ Service 1 chạy MTMC, Service 2 chạy đọc biển số LPR hoặc kiểm tra mũ bảo hộ PPE), Service giải mã đặt khung hình vào VRAM và chỉ truyền **handle `cudaIpcMemHandle_t` (`64 bytes`) + CUDA Event + metadata `DLPack` (`kDLCUDA`)** qua kênh shared memory **`iceoryx2`** (cùng host siêu tốc, lock-free) hoặc **`Eclipse Zenoh`** (tự chuyển sang mạng nếu consumer nằm ở máy khác).
   - *Lưu ý quan trọng trên WSL2:* Cơ chế `CUDA IPC` (`cudaIpcOpenMemHandle`) có hạn chế trên kernel ảo hóa WDDM/WSL2 so với Linux bare-metal hoặc Jetson. Vì vậy, trên máy dev `RTX 5060 WSL2` ưu tiên chạy **Tier 1 (Intra-Process Multi-Stream Zero-Copy)**; khi triển khai ra AI Box Linux/Jetson thật mới bật thêm Tier 2.
3. **Giải thích thuật ngữ ("kornia" & "kiri Zero copy"):**
   - **`kornia` (Python) & `kornia-rs` (Rust):** [github.com/kornia/kornia](https://github.com/kornia/kornia) (Python PyTorch differentiable CV, hỗ trợ DLPack/GPU) và [github.com/kornia/kornia-rs](https://github.com/kornia/kornia-rs) (thư viện CV viết bằng Rust dùng `kornia-tensor`, `kornia-io`, `kornia-tensorrt` cho phép zero-copy slicing, borrowing và truyền tensor qua `DLPack` / `__cuda_array_interface__` không tốn CPU copy).
   - **Làm rõ từ khóa "kiri":** Trong hệ sinh thái Rust/GPU không có thư viện CV zero-copy tên `kiri` (`libracoder/kiri` là container runtime bằng Rust). Khả năng cao từ khóa này chỉ đến **`kornia-rs`** (Rust zero-copy CV), **`iceoryx2` / `Zenoh`** (zero-copy IPC), hoặc **`riri`** (GPU kernel UB checker). Tài liệu này chuẩn hóa tên gọi chính xác để tránh nhầm lẫn khi tìm crate và viết code.

---

## 3. Kiến trúc Triển khai `\$0/tháng` (Verified Free-Tier Stack 2026)

Để chạy hệ thống hoàn chỉnh có **Public Dashboard, Auth, DB lưu lịch sử vi phạm, Tìm kiếm Re-ID vector, Alert Realtime & Observability** mà tổng chi phí cloud bằng **`\$0/tháng`**, kết hợp **Compute nặng tại Edge cục bộ (`RTX 5060`)** với **Control Plane & Storage trên Cloud Free Tier**:

```mermaid
flowchart LR
    subgraph LOCAL["Local Edge / Home Lab ($0 - RTX 5060 + i7-10700)"]
        CAM["RTSP / Video Datasets"] --> MTX["MediaMTX (Go VMS)"]
        MTX --> EDGE["Rust / Python Zero-Copy Edge Worker (TRT FP16)"]
        EDGE -->|"Local Web UI / Debug"| CFD["cloudflared Tunnel (Free)"]
    end

    subgraph CLOUD["$0/month Cloud Control Plane & Observability"]
        HIVE["HiveMQ Cloud Free (MQTT TLS - 100 conns, 10GB/mo)"]
        CF_W["Cloudflare Workers + Central MTMC/Rules ($0)"]
        D1["Cloudflare D1 (5GB, 100k writes/day)"]
        R2["Cloudflare R2 (10GB, $0 egress - Evidence Crops)"]
        VEC["Cloudflare Vectorize (Global Re-ID Gallery)"]
        PAGES["Cloudflare Pages (2D Map & Alert UI)"]
        GRAF["Grafana Cloud Free (Metrics + Logs)"]
        MOD["Modal.com ($30/mo Free Credit - Fine-tune YOLO/ReID)"]
    end

    EDGE -->|"MQTT TLS (~3 KB/s/cam)"| HIVE
    HIVE -->|"Webhook / Bridge"| CF_W
    EDGE -->|"Upload chi 1 anh bang chung khi CONFIRMED"| R2
    CF_W --> D1
    CF_W --> VEC
    CF_W --> PAGES
    CFD -.->|"Expose live WebRTC preview (optional)"| PAGES
    EDGE -->|"OTLP Metrics (10s batch)"| GRAF
    MOD -.->|"Export .onnx weights"| EDGE
```

### Bảng Ngân sách & Giới hạn Free Tier (`\$0/tháng`)

| Thành phần | Dịch vụ dùng | Hạn mức Free Tier | Cách giữ mức dùng thực tế dưới 10% trần (`Quota Guard`) |
|---|---|---|---|
| **Edge Compute & Storage Video** | Máy local (`RTX 5060` + `MediaMTX`) | Phần cứng sẵn có (`\$0`) | Chạy `YOLO11 + TensorRT FP16 + NVDEC` native trên WSL2; `MediaMTX` lưu vòng lặp video cục bộ |
| **Secure Tunnel** | `cloudflared` (đã cài tại `~/.local/bin/cloudflared`) | Miễn phí không giới hạn tunnel | Chỉ mở tunnel cho WebRTC/preview khi Operator bật chế độ xem live |
| **MQTT Broker** | **HiveMQ Cloud Free** | 100 thiết bị, `10 GB`/tháng traffic | Chỉ gửi JSON + vector `float16` khi có chuyển động (`MOD Gate`) và keyframe qua `Lazy Gate` (`< 500 MB/tháng` cho 4 cam) |
| **Hot State / Cache** | **Upstash Redis Free** | `500k` commands/tháng | Chỉ cache active Global ID hoặc bridge state; không ghi từng frame |
| **Serverless API & UI** | **Cloudflare Workers + Pages** | `100k` req/ngày, Pages bandwidth vô hạn | Frontend `2D Tactical Map` tĩnh trên Pages; Worker chỉ xử lý truy vấn & webhook alert |
| **SQL Database** | **Cloudflare D1** | `5 GB`, `5M` reads/ngày, `100k` writes/ngày | **Cấm ghi từng frame vào D1!** Chỉ ghi khi `tracklet.closed` hoặc `alert.CONFIRMED` (`< 2,000` writes/ngày) |
| **Vector Search** | **Cloudflare Vectorize** | Free tier index | Lưu embedding của các Global Track cần truy vết dài hạn; active sliding window giữ trên RAM |
| **Evidence Snapshot** | **Cloudflare R2** | `10 GB`, **`\$0` egress** | Chỉ upload 1 ảnh crop `WebP/JPEG` (~30 KB) khi sự kiện đạt trạng thái `CONFIRMED` (`< 100 MB/tháng`) |
| **Observability** | **Grafana Cloud Free** | `10k` metric series, `50 GB` logs | Gửi batch metrics mỗi `15s` và áp dụng `Rate-Limited Error Log` (`1` log/`10s`/lỗi) |
| **GPU Burst Training** | **Modal.com Starter** | `\$30/tháng` credit miễn phí | Chỉ bật GPU L4/A10G khi fine-tune YOLO/Re-ID trên dataset lớn, tự scale về `0` khi xong |

---

## 4. Lộ trình chuyển đổi An toàn: Python trước → Rust Zero-Copy sau

Không nên viết ngay toàn bộ bằng Rust TensorRT ở tuần đầu vì rất khó debug thuật toán Tracking và chấm `TrackEval`. Dự án chia làm **2 giai đoạn kỹ thuật rõ ràng**:

1. **Giai đoạn A (`M1 → M4` — Python + `kornia` GPU + TensorRT + `TrackEval`):**
   - Dùng Python để chứng minh toán học `C-BIoU`, `NSA Kalman`, `Lazy Quality Re-ID`, `Spatio-Temporal Graph`, hoàn thiện bảng Ablation `B0 → E5` trên `TrackEval`, và tối ưu engine TensorRT `FP16`/`INT8` trên `RTX 5060`.
   - Tại Python đã có thể dùng `kornia` / PyTorch CUDA tensor + `torchvision`/`DALI` / `NVDEC` để giữ tensor trên GPU trước khi viết Rust.
2. **Giai đoạn B (`M5+` — `edge-rs` Rust Hot Path với `kornia-rs` + `kornia-tensorrt`/`ort` + `rumqttc`):**
   - Giữ nguyên Central Server & Eval bằng Python/Workers, viết lại **Edge Node Hot Path** thành 1 binary Rust duy nhất (`crates/edge-rs`):
     - `NVDEC` / `kornia-io` → `kornia-rs` CUDA kernel → `kornia-tensorrt` / `ort` → Rust native `C-BIoU + NSA Kalman + Lazy Quality Gate` → `rumqttc` (`rustls`).
   - Dùng chính bộ unit test & Golden Test Vectors từ Python để kiểm chứng đầu ra tracking của Rust khớp 100% với bản Python nhưng **FPS tăng mạnh, không GC pause, và RAM giảm sâu**.

### Khung Benchmark đối chiếu (`Python CPU vs Python GPU vs Rust Zero-Copy`)

> *Lưu ý: Chỉ điền số liệu thật vào [STATUS.md](../STATUS.md) sau khi chạy `eval/bench_edge.py`.*

| Pipeline Variant | Decode → Preprocess | Inference + Tracking | Latency / Frame (ms) | Max Streams (`RTX 5060 < 6.5 GiB`) | Peak RAM (MB) |
|---|---|---|---|---|---|
| Python `OpenCV CPU` + PyTorch `FP32` | CPU `Mat` + `cudaMemcpy` | PyTorch + Python SCT | *TBD* | *TBD* | *TBD* |
| Python `NVDEC` + `kornia` GPU + TRT `FP16` | GPU VRAM + DLPack | TRT `FP16` + Python SCT | *TBD* | *TBD* | *TBD* |
| **Rust `edge-rs` (`kornia-rs` + TRT `FP16` Zero-Copy)** | **GPU VRAM Fused Kernel** | **TRT `FP16` + Rust SCT** | *TBD* | *TBD* | *TBD* |
