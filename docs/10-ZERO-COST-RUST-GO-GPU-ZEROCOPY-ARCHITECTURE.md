# 10 — v2 Extensions: Polyglot (Rust / Go / Python), GPU Zero-Copy (`kornia-rs`) & `$0/tháng`

> **Tài liệu liên quan:** [02 — Architecture](./02-ARCHITECTURE.md) · [05 — Edge Optimization](./05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md) · [11 — Final Tech Stack Matrix](./11-FINAL-TECH-STACK-DECISION-MATRIX.md) · [ADR-004](./adr/ADR-004-vms-backbone-vs-standalone-cv-repos.md) · [ADR-005](./adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md)  
> **Phạm vi pha (`v2 / Post-M5`):** Tài liệu này mô tả **kiến trúc mở rộng `v2 (Post-M5)`**. Toàn bộ ngăn xếp triển khai chính thức cho `v1 (M1–M5)` chạy trên **Python 3.12 (`uv`) + 1 Native WSL2 Batched Worker (`FFmpeg NVDEC` / `PyNvVideoCodec`, `CV-CUDA`/`Kornia`, `TensorRT 10.8+ FP16`) + `MediaMTX` + `NATS JetStream` + `Qdrant` + `FastAPI`**.

Tài liệu này thiết kế kiến trúc **hiệu năng cực đại & chi phí vận hành `$0/tháng`** cho pha mở rộng `v2`: kết hợp **Go (`MediaMTX` / `go2rtc`)** cho tầng VMS/Media Plane, **Rust (`pykeio/ort` v2 hoặc native `TensorRT 10.8+` + `kornia-rs` ghim chặt version / `PyO3` SCT)** cho luồng nóng không GIL, **Python (`CV-CUDA` / `kornia v0.9.x` + `RT-DETR`/`YOLO` + `TrackEval`)** cho nghiên cứu/train/export, và **Cloud Free Tier (`Cloudflare Workers Static Assets + EMQX Serverless / NATS + Upstash + Qdrant + Rerun.io + Grafana + Modal`)** để triển khai thực tế với `$0/tháng`.

---

## 1. Phân vai Ngôn ngữ (Polyglot Role Matrix)

Không viết toàn bộ hệ thống bằng một ngôn ngữ duy nhất. Mỗi ngôn ngữ đảm nhận đúng phần việc nó mạnh nhất:

| Ngôn ngữ / Stack | Vai trò trong hệ thống | Thư viện / Công cụ cốt lõi | Lý do kỹ thuật |
|---|---|---|---|
| **Go** | **Media Plane & Lightweight Relay** | `MediaMTX` (RTSP/WebRTC/HLS), `go2rtc` (MSE-over-WS qua Tunnel) | Footprint idle ~`10–50 MB` RAM, xử lý hàng chục luồng RTSP/WebRTC/MSE đồng thời cực ổn định |
| **Rust** | **Edge Hot Path & High-Throughput API** | `pykeio/ort` v2 (TRT/CUDA EP), `kornia-rs` (`v0.2.x` pinned R&D), `rumqttc`/`async-nats` (`rustls`), `axum`, `usearch` | **Không có Python GIL, không GC pause**, tail latency P99 cực thấp; *(tránh `kornia-tensorrt`/`usls` ở prod do churn cao)* |
| **Python** | **Research, GPU Pre/Post, Training & Eval** | `PyTorch`, `CV-CUDA` (VarShape GPU crop), `kornia v0.9.x`, `OpenCV` (CPU/calib), `supervision`/`trackers`, `TrackEval`, `FastAPI` | Hệ sinh thái training, fine-tune, export `ONNX/TensorRT`, và chấm `TrackEval` nhanh nhất |
| **TypeScript** *(Tùy chọn `$0` Cloud)* | **Cloud Control Plane & Alert UI** | **Cloudflare Workers (Static Assets)** + D1 + R2 + Vectorize | Đã chứng minh CPU `< 5 ms`, cold start `0 ms`, `$0/tháng` *(thay CF Pages đã vào maintenance mode)* |

---

## 2. Kiến trúc GPU Zero-Copy 3 Tầng (`kornia-rs`, `NVDEC`, `DLPack`, `iceoryx2` / `Zenoh`)

### 2.1. Vì sao pipeline OpenCV thông thường bị nghẽn?

Pipeline Python truyền thống cho 1 frame 1080p (`~6.2 MB` RGB `uint8`) thực hiện ít nhất **4 lần sao chép dư thừa** qua bus PCIe và CPU RAM:
1. `NVDEC` / `FFmpeg` giải mã xong lại đẩy ảnh từ VRAM xuống CPU RAM (`cv::Mat` / `numpy.ndarray`).
2. OpenCV CPU resize, letterbox, chuyển `BGR -> RGB`, `HWC -> CHW`, chuẩn hóa `float32` (`~24.9 MB`).
3. `cudaMemcpy` đẩy ngược `24.9 MB` qua PCIe lên GPU cho TensorRT YOLO.
4. Nếu kích hoạt Re-ID, kéo ảnh về CPU crop từng đối tượng bằng OpenCV rồi lại đẩy ngược crop lên GPU cho `OSNet`.

**Mục tiêu Zero-Copy:** Giữ dữ liệu pixel nằm chết trong **GPU VRAM** từ lúc giải mã (`NVDEC`) cho tới khi ra vector Re-ID, chỉ đưa tọa độ bounding box (`vài trăm bytes`) và vector `512-dim float16` (`1,024 bytes`) ra ngoài.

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
        TRT_REID -->|"512-dim f16 L2-norm vector (1,024 B)"| PUB["Rust Publisher (async-nats / rumqttc + rustls)"]
    end

    subgraph T2["Tier 2: Inter-Process GPU Zero-Copy (Linux Bare-Metal / Jetson)"]
        SHM["iceoryx2 / Eclipse Zenoh SHM"]
        IPC["64-byte cudaIpcMemHandle_t + CUDA Event + DLPack (kDLCUDA)"]
        GPU_CROP -.->|"Xuat handle thay vi copy pixel"| SHM
        SHM -.->|"Map truc tiep VRAM"| OTHER_AI["Other AI Process (VD: LPR OCR / PPE)"]
        IPC -.-> SHM
    end

    subgraph T3["Tier 3: Edge-to-Cloud Zero-Video"]
        MQTT["NATS JetStream (async-nats) / EMQX Serverless (rumqttc) (~3.2-5.5 KB/s/cam)"]
        PUB --> MQTT
    end
```

### 2.3. Chi tiết từng tầng Zero-Copy

1. **Tier 1 — Intra-Process GPU Zero-Copy (Lõi mặc định, chạy được ngay trên `RTX 5060 WSL2`):**
   - **Decode (`NVDEC`):** Trên bare-metal Linux/Jetson (có quyền cài system `-dev` libs) dùng `GStreamer nvv4l2decoder`/`nvcodec` (`GstCudaMemory`) hoặc `libavcodec` C-FFI (`AVCUDAFramesContext`). Trên **WSL2 dev hiện tại** (thiếu `libavcodec-dev`, `gstreamer-dev`, `sudo`), `v1` dùng `FFmpeg NVDEC` / `PyNvVideoCodec` trong Python, còn nếu nhúng Rust chỉ nên bọc SCT hot-path qua **`PyO3`** thay vì viết lại FFI video engine.
   - **Fused GPU Preprocessing (`CV-CUDA` / `kornia-rs` CUDA / `cudarc`):** Trên `v1`, `CV-CUDA` xử lý tốt cả `Resize/Norm` lẫn **VarShape batched ROI crop** cho Lazy Re-ID trên GPU. Với `kornia-rs`, crate này có CUDA preprocessor nhưng chưa có batched VarShape crop sẵn (cần custom CUDA kernel nếu chạy full Rust pipeline).
   - **Zero-Copy Tensor Handoff (`DLPack` / Device Pointer):** Giao tensor đầu ra trực tiếp bằng địa chỉ VRAM cho **`pykeio/ort` v2 (`IoBinding` + TRT/CUDA EP)** hoặc **native `TensorRT 10.8+`** qua **async CUDA Stream** (bắt buộc đồng bộ CUDA Event rõ ràng giữa decode/preprocess/ORT stream), đồng bộ 1 lần khi lấy mảng kết quả bounding box nhỏ (`< 1 KB`) về CPU cho `C-BIoU + NSA Kalman`. *(Không phụ thuộc `kornia-tensorrt` ~6 sao ở production.)*
   - **GPU-Resident Lazy Re-ID Crop:** Frame RGB trên VRAM được giữ lại qua hết chu kỳ frame; chỉ khi `Lazy Quality Gate` trả về `PASS`, kernel GPU mới crop + resize trực tiếp từ VRAM đó sang tensor input của TensorRT Re-ID.
2. **Tier 2 — Inter-Process GPU Zero-Copy (`iceoryx2` / `Zenoh` + `CUDA IPC`):**
   - Khi chạy nhiều AI service khác nhau trên cùng 1 máy chủ Linux/Jetson (ví dụ Service 1 chạy MTMC, Service 2 chạy đọc biển số LPR hoặc kiểm tra mũ bảo hộ PPE), Service giải mã đặt khung hình vào VRAM và chỉ truyền **handle `cudaIpcMemHandle_t` (`64 bytes`) + CUDA Event + metadata `DLPack` (`kDLCUDA`)** qua kênh shared memory **`iceoryx2`** (cùng host siêu tốc, lock-free) hoặc **`Eclipse Zenoh`** (tự chuyển sang mạng nếu consumer nằm ở máy khác).
   - *Lưu ý quan trọng trên WSL2:* Cơ chế `CUDA IPC` (`cudaIpcOpenMemHandle`) có hạn chế trên kernel ảo hóa WDDM/WSL2 so với Linux bare-metal hoặc Jetson. Vì vậy, trên máy dev `RTX 5060 WSL2` ưu tiên chạy **Tier 1 (Intra-Process Multi-Stream Zero-Copy)**; khi triển khai ra AI Box Linux/Jetson thật mới bật thêm Tier 2.
3. **Giải thích thuật ngữ ("kornia" & "kiri Zero copy"):**
   - **`kornia` (Python) & `kornia-rs` (Rust):** [github.com/kornia/kornia](https://github.com/kornia/kornia) (Python PyTorch differentiable CV, hỗ trợ DLPack/GPU) và [github.com/kornia/kornia-rs](https://github.com/kornia/kornia-rs) (thư viện CV viết bằng Rust dùng `kornia-tensor`, `kornia-io`, `cudarc` cho phép zero-copy slicing, borrowing và truyền tensor qua `DLPack` / `__cuda_array_interface__`; *loại bỏ `kornia-tensorrt` do quá non*).
   - **Làm rõ từ khóa "kiri":** Trong hệ sinh thái Rust/GPU không có thư viện CV zero-copy tên `kiri` (`libracoder/kiri` là container runtime bằng Rust). Khả năng cao từ khóa này chỉ đến **`kornia-rs`** (Rust zero-copy CV), **`iceoryx2` / `Zenoh`** (zero-copy IPC), hoặc **`riri`** (GPU kernel UB checker). Tài liệu này chuẩn hóa tên gọi chính xác để tránh nhầm lẫn khi tìm crate và viết code.

---

## 3. Kiến trúc Triển khai `$0/tháng` (Verified Free-Tier Stack 2026 — `v2`)

Để chạy hệ thống hoàn chỉnh có **Public Dashboard, Auth, DB lưu lịch sử vi phạm, Tìm kiếm Re-ID vector, Alert Realtime, Replay 3D/2D & Observability** mà tổng chi phí cloud bằng **`$0/tháng`** *(lưu ý: nếu bật Tier-2 `gemini-decision-1` ở `v2`, Free Tier `$0` chỉ được dùng cho dataset public/demo; camera riêng tư buộc phải tắt hoặc chuyển Paid Tier `$0.10/1M` tokens theo `PRIVACY_MODE=strict`)*, kết hợp **Compute nặng tại Edge cục bộ (`RTX 5060`)** với **Control Plane & Storage trên Cloud Free Tier** *(đã loại bỏ `HiveMQ Cloud Free` do ngừng hoạt động ngày `31/12/2026`)*:

```mermaid
flowchart LR
    subgraph LOCAL["Local Edge / Home Lab ($0 - RTX 5060 + i7-10700)"]
        CAM["RTSP / Video Datasets"] --> MTX["MediaMTX + go2rtc (MSE/WS)"]
        MTX --> EDGE["Edge GPU Worker (CV-CUDA/Kornia + ORT/TRT FP16)"]
        EDGE --> QDR["Qdrant / USearch (Local Gallery)"]
        EDGE -->|"Live Web UI / MSE-WS"| CFD["cloudflared Tunnel + Realtime TURN (1TB/mo free)"]
    end

    subgraph CLOUD["$0/month Cloud Control Plane & Observability"]
        EMQX["EMQX Cloud Serverless Free (Spend Limit=0) / NATS"]
        CF_W["Cloudflare Workers (API + Static Assets UI, $0)"]
        D1["Cloudflare D1 (5GB, 100k writes/day)"]
        R2["Cloudflare R2 (10GB, $0 egress - Crops + Rerun .rrd)"]
        VEC["Cloudflare Vectorize (Long-term Global Re-ID)"]
        GRAF["Grafana Cloud Free (10k metrics / 50GB logs)"]
        MOD["Modal.com ($30/mo Free Credit - Fine-tune YOLO/ReID)"]
    end

    EDGE -->|"MQTT TLS / NATS (~3 KB/s/cam)"| EMQX
    EMQX -->|"Webhook / Bridge"| CF_W
    EDGE -->|"Upload 1 crop + .rrd replay khi CONFIRMED"| R2
    CF_W --> D1
    CF_W --> VEC
    CFD -.->|"Expose MSE-WS / WebRTC preview"| CF_W
    EDGE -->|"OTLP Metrics (15s batch)"| GRAF
    MOD -.->|"Export .onnx weights"| EDGE
```

### Bảng Ngân sách & Giới hạn Free Tier (`$0/tháng`)

| Thành phần | Dịch vụ dùng | Hạn mức Free Tier | Cách giữ mức dùng thực tế dưới 10% trần (`Quota Guard`) |
|---|---|---|---|
| **Edge Compute & Storage Video** | Máy local (`RTX 5060` + `MediaMTX` / `go2rtc`) | Phần cứng sẵn có (`$0`) | Chạy `ORT/TRT FP16 + NVDEC` native trên WSL2; `MediaMTX` lưu vòng lặp video cục bộ |
| **Secure Tunnel & Live Media** | `cloudflared` + **Cloudflare Realtime TURN** / `go2rtc` MSE | Tunnel vô hạn; **TURN `1,000 GB/tháng`** miễn phí | Tunnel không proxy UDP WebRTC thô → dùng `go2rtc` MSE-over-WebSocket hoặc ghép `Realtime TURN` |
| **MQTT / Edge-Cloud Bus** | **EMQX Cloud Serverless Free** *(thay HiveMQ)* hoặc **`NATS` Leaf Nodes** | EMQX: `1M` session-min/mo, `1 GB/mo`, **`Spend Limit = 0`**; NATS self-host: vô hạn | Chỉ gửi JSON + vector `512-dim float16` khi có chuyển động (`MOD Gate`) & `Lazy Gate` (`< 800 MB/tháng` cho 4 cam) |
| **Hot State / Vector Gallery** | **Upstash Redis Free** + **Qdrant** local (`Docker`) / **USearch** | Upstash: `500k` cmds/tháng; Qdrant local: vô hạn | Không dùng Qdrant Cloud free làm DB chính nếu ngại chính sách xóa sau 4 tuần không hoạt động |
| **Serverless API & UI** | **Cloudflare Workers (Static Assets)** | `100k` req/ngày, Static bandwidth vô hạn | Frontend `2D Map + Rerun Web Viewer` tĩnh trên Workers Static Assets (thay CF Pages) |
| **SQL Database** | **Cloudflare D1** | `5 GB`, `5M` reads/ngày, `100k` writes/ngày | **Cấm ghi từng frame vào D1!** Chỉ ghi khi `tracklet.closed` hoặc `alert.CONFIRMED` (`< 2,000` writes/ngày) |
| **Vector Search** | **Cloudflare Vectorize** | Free tier index | Lưu embedding của các Global Track cần truy vết dài hạn; active sliding window giữ ở Qdrant/USearch local |
| **Evidence & Debug Replay** | **Cloudflare R2** + **`Rerun.io` (`.rrd`)** | `10 GB`, **`$0` egress** | Chỉ upload 1 ảnh crop (~30 KB) & file `.rrd` replay ngắn khi sự kiện `CONFIRMED` (`< 100 MB/tháng`) |
| **Observability** | **Grafana Cloud Free** | `10k` metric series, `50 GB` logs | Gửi batch metrics mỗi `15s` và áp dụng `Rate-Limited Error Log` (`1` log/`10s`/lỗi) |
| **GPU Burst Training** | **Modal.com Starter** | `$30/tháng` credit miễn phí | Chỉ bật GPU L4/A10G khi fine-tune YOLO/RT-DETR/Re-ID, tự scale về `0` khi xong |

---

## 4. Lộ trình chuyển đổi An toàn: Python trước → Rust Zero-Copy sau

Không nên viết ngay toàn bộ bằng Rust TensorRT ở tuần đầu vì rất khó debug thuật toán Tracking và chấm `TrackEval`. Dự án chia làm **2 giai đoạn kỹ thuật rõ ràng**:

1. **Giai đoạn A (`M1 → M4` — Python + `kornia` GPU + TensorRT + `TrackEval`):**
   - Dùng Python để chứng minh toán học `C-BIoU`, `NSA Kalman`, `Lazy Quality Re-ID`, `Spatio-Temporal Graph`, hoàn thiện bảng Ablation `B0 → E5` trên `TrackEval`, và tối ưu engine TensorRT `FP16`/`INT8` trên `RTX 5060`.
   - Tại Python đã có thể dùng `kornia` / PyTorch CUDA tensor + `torchvision`/`DALI` / `NVDEC` để giữ tensor trên GPU trước khi viết Rust.
2. **Giai đoạn B (`v2 / Post-M5` — `PyO3` Rust SCT hoặc `edge-rs` trên Linux bare-metal/Jetson):**
   - Trên WSL2 (thiếu `libavcodec-dev`/`gstreamer-dev`/`sudo`), lựa chọn ít rủi ro nhất là giữ video/TRT trên Python (`CV-CUDA` + `TRT 10.8+`) và chỉ tách `C-BIoU + NSA Kalman` sang Rust qua **`PyO3`** nếu cần loại bỏ GIL/bảo trì 1 lõi duy nhất. Chỉ triển khai full `crates/edge-rs` (`GStreamer nvcodec` → `kornia-rs` → `pykeio/ort`) khi chạy trên Linux bare-metal hoặc Jetson có đủ SDK hệ thống.
   - Dùng bộ Golden Test Vectors để kiểm chứng đầu ra tracking của Rust khớp 100% với bản Python.

### Khung Benchmark đối chiếu (`Python CPU vs Python GPU vs v2 Rust`)

> *Lưu ý: Chỉ điền số liệu thật vào [STATUS.md](../STATUS.md) sau khi chạy `eval/bench_edge.py`.*

| Pipeline Variant | Decode → Preprocess | Inference + Tracking | Latency / Frame (ms) | VRAM-only stream ceiling (`RTX 5060 < 6.5 GiB`) | Peak RAM (MB) |
|---|---|---|---|---|---|
| Python `OpenCV CPU` + PyTorch `FP32` *(Baseline)* | CPU `Mat` + `cudaMemcpy` | PyTorch + Python SCT | *TBD* | *TBD* | *TBD* |
| **Python `FFmpeg NVDEC` + `CV-CUDA`/`Kornia` + TRT `FP16` *(v1 Target)*** | GPU VRAM + DLPack | TRT `FP16` + Python SCT | *TBD* | *TBD* | *TBD* |
| Rust `edge-rs` (`kornia-rs` + TRT `FP16` / `PyO3` SCT) *(v2 Optional)* | GPU VRAM Fused Kernel | TRT `FP16` + Rust SCT | *TBD* | *TBD* | *TBD* |
