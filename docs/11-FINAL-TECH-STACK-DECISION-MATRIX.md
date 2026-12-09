# 11 — Chốt Kiến trúc & Ma trận Công nghệ (Traditional vs Modern — GitHub Verified 2025–2026)

> **Tài liệu liên quan:** [02 — Architecture](./02-ARCHITECTURE.md) · [10 — Polyglot & Zero-Copy](./10-ZERO-COST-RUST-GO-GPU-ZEROCOPY-ARCHITECTURE.md) · [ADR-004](./adr/ADR-004-vms-backbone-vs-standalone-cv-repos.md) · [ADR-005](./adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md)

Tài liệu này **chốt dứt điểm ngăn xếp công nghệ (Tech Stack)** cho toàn bộ dự án `edge-mtmc-tracker` dựa trên khảo sát thực tế cuối 2025–2026 (số sao GitHub, giấy phép thương mại, độ ổn định, hỗ trợ `RTX 5060 Blackwell sm_120` & `Jetson Orin`, và hạn mức miễn phí `$0/tháng`).

> **Phân pha triển khai dứt khoát (`v1` vs `v2`):**
> - **`v1 (M1–M5 — Đã hoàn tất)`:** `Python 3.12 (uv)` + `MediaMTX` + **1 Native WSL2 Batched Worker** (`FFmpeg NVDEC`/`PyNvVideoCodec`, `CV-CUDA`/`Kornia v0.9.x`, `ORT`/`TensorRT 10.8+ FP16`, `BaseDetector`) + **`NATS JetStream`** + **`Qdrant`** + `SQLite/DuckDB` + **`FastAPI`** + 2D Map / `Rerun.io` `.rrd`.
> - **`v2 Phase A (M6 — Đã hoàn tất)`:** Rust `PyO3 0.28` SCT Core (`crates/sct-rs`, `edge_mtmc_sct_rs`), `EdgeCropBuffer` + `EdgeCropServer` lazy JPEG, Tier-2 `DecisionVerifier` (`gemini-decision-1` + `openai_compat`, `PRIVACY_MODE=strict`) + `apply_retroactive_merge` + `global_id.merged`, same-origin `go2rtc` Live Cameras UI, và `ops/run_live_demo.sh`.
> - **`v2 Phase B (M7 — Đã hoàn tất & deploy live)`:** `$0/tháng` Cloudflare Control Plane (`cloud/worker/`: Workers Static Assets + D1 `edge-mtmc-db` + Vectorize `edge-mtmc-reid` + R2/D1 fallback, live tại `https://edge-mtmc-cloud.khackho01125.workers.dev`), `CloudSyncBridge` HMAC-SHA256 raw bytes, `GrafanaOtlpExporter` Protobuf-JSON `/v1/metrics`, và `cloudflared` Tunnel (`ops/{deploy_cloudflare,run_cloud_tunnel}.sh`, Compose `--profile cloud`). *(Các mở rộng bare-metal tùy chọn như `iceoryx2`/`Zenoh` `CUDA IPC`, `EMQX`, `Modal`, `Axum` giữ interface ngoài phạm vi WSL2.)*

---

## 1. Kiến trúc Chốt Cuối (Final Locked-In Architecture)

Nguyên tắc vàng khi chọn giữa **Công nghệ Truyền thống** và **Công nghệ Hiện đại**:
- Dùng **Truyền thống** ở những chỗ cần độ bền vững, thuật toán kinh điển đã kiểm chứng (`OpenCV` cho Homography/Calibration/HUD, `FFmpeg` cho prep offline, `TensorRT 10.8+` / `ONNX Runtime` cho suy luận chuẩn).
- Dùng **Hiện đại đã chín (Production-Mature Modern)** ở những chỗ giải quyết trực tiếp nút thắt hiệu năng/vận hành (`MediaMTX`/`go2rtc`, `CV-CUDA`/`Kornia v0.9.x`, `roboflow/supervision` + `trackers`, `NATS`/`Valkey`, `Qdrant`/`USearch`, `Rerun.io`, `Axum`).
- **Tránh công nghệ quá non (`< 1k` sao, pre-1.0 churn cao)** trong đường nóng production (như `kornia-tensorrt` ~6 sao hay `usls` ~500 sao) hoặc các dự án **đóng cửa / đổi license (`HiveMQ Free` ngừng 31/12/2026, `Redis 8` AGPLv3, `Ultralytics`/`BoxMOT` AGPL-3.0)**.

```mermaid
flowchart LR
    subgraph MEDIA["Media Plane (Go VMS - Khong tu viet)"]
        CAM["RTSP / Dataset Videos"] --> MTX["MediaMTX (~20.9k MIT) + go2rtc MSE/WS"]
    end

    subgraph EDGE["Edge GPU Worker (RTX 5060 Native WSL2 / Jetson)"]
        NVDEC["FFmpeg NVDEC / PyNvVideoCodec (v1 WSL2) | GStreamer (v2 Jetson)"] --> PRE["CV-CUDA (~2.7k) / Kornia v0.9 (~12k) + OpenCV CPU (~92k)"]
        PRE --> DET["ORT (pykeio/ort ~2.6k) / TensorRT 10.8+ (YOLO / RT-DETR / DEIMv2-Nano)"]
        DET --> SCT["Clean-Room C-BIoU + NSA Kalman + Lazy Quality Gate + supervision/trackers"]
        SCT -->|"Chi khi Gate PASS (VarShape GPU crop)"| REID["Standalone TRT FP16 Re-ID (OSNet-AIN / ResNet-IBN / CLIP-ReID visual)"]
    end

    subgraph BUS["Messaging & Zero-Copy Bus"]
        NATS["NATS JetStream + Leaf Nodes (~21.4k Apache-2.0) / Valkey (BSD-3) / EMQX Serverless ($0)"]
    end

    subgraph CENTRAL["Central MTMC & Vector Gallery"]
        API["FastAPI (~105k MIT) -> Axum Rust (~28.2k MIT/Apache-2.0)"]
        VEC["Qdrant (~35.8k Apache-2.0 Filter-Aware HNSW) / USearch (~4.4k Embedded)"]
        RULES["Track-based Anti-False-Alarm Rules"]
        API <--> VEC
        API --> RULES
    end

    subgraph CLOUD["$0/month UI, Replay & Observability"]
        CF["Cloudflare Workers Static Assets + D1 + R2 ($0 egress) + Tunnel + Realtime TURN"]
        RERUN["Rerun.io (~11.9k) .rrd Replay on R2"]
        GRAF["Grafana Cloud Free (10k metrics / 50GB logs)"]
    end

    MTX -->|"RTSP"| NVDEC
    REID -->|"~2-5 KB/s JSON + f16"| NATS
    NATS --> API
    RULES --> CF
    MTX -.->|"WebRTC/TURN or go2rtc MSE"| CF
    API -.-> RERUN
    EDGE --> GRAF
```

---

## 2. Trả lời trực diện: OpenCV vs Kornia vs CV-CUDA vs `kornia-rs`

| Thư viện | Repo & Sao | License | Trạng thái 2025–2026 | Dùng cho việc gì trong dự án này? | Không dùng cho việc gì? |
|---|---|---|---|---|---|
| **`OpenCV`** (`opencv-python`) | `opencv/opencv` (~91.9k) / `opencv-python` (~5.4k) | Apache-2.0 / MIT | **Production-Stable** (`4.12.x` / `5.1.0`) | **Bắt buộc giữ cho CPU:** Calibration, Homography `3×3`, Sparse Optical Flow `CMC`, `MOG2` nền, vẽ HUD/overlay offline, đọc/cắt ảnh chuẩn bị dataset | **Không** dùng làm pipeline pre-process GPU (wheel PyPI chỉ chạy CPU; build `cv::cuda` trên WSL2 `sm_120` & Jetson rất giòn) |
| **`Kornia`** (Python) | `kornia/kornia` (~12.0k) | Apache-2.0 | **Production-Stable** (`v0.9.x`) | **Rất tốt ở pha Python (`M1–M4`):** Zero-copy `torch.Tensor`, `torch.compile` tối ưu CUDA kernels cho resize/normalize/geometric warp và tính toán hình học trên GPU | **Không** chạy được nếu loại bỏ PyTorch runtime khỏi Edge node nhỏ |
| **`NVIDIA CV-CUDA`** | `CVCUDA/CV-CUDA` (~2.7k) | Apache-2.0 | **Production-Stable** (`v0.18–0.19`) | **Tốt nhất cho MTMC GPU Re-ID Crop:** Hỗ trợ **VarShape batched ops** (crop hàng loạt bounding box kích thước khác nhau cho Re-ID ngay trên VRAM) + **DLPack** zero-copy | Không có bộ giải mã video (ghép với GStreamer `nvcodec`/NVDEC hoặc DALI) |
| **`kornia-rs`** (Rust + PyO3) | `kornia/kornia-rs` (~760) | Apache-2.0 | **Emerging** (`v0.2.0`, *API churn cao* — bản `0.1.15` từng bị yank vì breaking change) | **Pha R&D Rust (`M5+`):** Fused NV12→CHW CUDA kernel + DLPack trong binary Rust không GIL (bắt buộc ghim chặt version `Cargo.lock`) | **Không** dùng ở `M1–M4` và không dùng kèm `kornia-tensorrt` (~6 sao, quá non) |
| **`NVIDIA DALI`** | `NVIDIA/DALI` (~5.8k) | Apache-2.0 | **Production-Stable** (`v2.4.0`) | Chỉ dùng cho **training / batch eval offline** trên tập video lớn | Không hợp RTSP live động (rớt mạng, số box mỗi frame biến thiên) |

---

## 3. Ma trận Quyết định Chi tiết theo 8 Tầng Công nghệ

### 3.1. Media Plane & Video Ingest

| Công nghệ | Repo & Sao | License | Đánh giá 2025–2026 | Quyết định |
|---|---|---|---|---|
| **`MediaMTX`** | `bluenviron/mediamtx` (~20.9k) | MIT | Binary Go đơn giản, kéo RTSP bền bỉ (*persistent pull*), WebRTC/WHEP, hỗ trợ Origin/Replica & Prometheus | **CHỌN (Primary VMS Media Plane)** |
| **`go2rtc`** | `AlexxIT/go2rtc` (~14.8k) | MIT | Binary Go siêu nhẹ (~50–100 MB), hỗ trợ **MSE over WebSocket** + snapshot JPEG | **ĐÃ TÍCH HỢP (`M6`):** Same-origin `/go2rtc` proxy trong `central/api.py` + `ops/go2rtc.yaml` |
| **`GStreamer`** | `gstreamer` (GitLab) | LGPL-2.1+ | `nvcodec` trên dGPU / `nvv4l2decoder` trên Jetson Orin *(cần package hệ thống / `sudo`, chưa cài sẵn trên WSL2)* | **CHỌN cho Linux Bare-Metal / Jetson (`v2`)**; trên WSL2 `v1` dùng **`FFmpeg NVDEC` / `PyNvVideoCodec`** (pip-installable) |
| **`FFmpeg / PyAV`** | `FFmpeg/FFmpeg` (~69k) / `PyAV` (~3.4k) | LGPL/GPL | PyPI `av` chỉ có CPU; dùng rất tốt cho CLI chuẩn bị dataset | **CHỌN cho Offline / Dataset Prep**, không phụ thuộc PyAV NVDEC |
| **`DeepStream 8.0` / `Savant 0.6.x`** | NGC / `insight-platform/Savant` (~870) | NVIDIA EULA / Apache-2.0 | **Lưu ý:** DeepStream `7.1` lỗi trên RTX 5060 `sm_120`; chỉ `8.0` hỗ trợ Blackwell | **ĐỂ DÀNH cho Production Linux/Jetson** quy mô rất lớn (không bắt buộc ở `M1–M4`) |

### 3.2. Object Detector (Cân bằng Độ chính xác & Rủi ro Bản quyền)

| Model | Repo & Sao | License & Bẫy pháp lý | TensorRT FP16/INT8 & VisDrone | Quyết định |
|---|---|---|---|---|
| **`Ultralytics YOLO11 / YOLO26`** | `ultralytics/ultralytics` (~64k+) | **AGPL-3.0** *(cần mua Enterprise License nếu đóng gói thương mại đóng nguồn)* | FP16 ổn định nhất; YOLO26 (đầu 2026) có mode NMS-free và mAP vật thể nhỏ cao nhất | **CHỌN cho Benchmark / Open-Source R&D** (bọc sau `BaseDetector` ONNX/TRT) |
| **`RT-DETR` (`v2/v4`)** | `lyuwenyu/RT-DETR` (~19.2k) | **Apache-2.0** (An toàn thương mại 100%) | FP16 ổn định; không cần NMS nên rất hợp đám đông dày | **CHỌN làm lựa chọn Thương mại số 1** (cùng `BaseDetector`) |
| **`DEIMv2` (`Nano/Pico`)** | `Intellindust-AI-Lab/DEIMv2` (~2.1k) | **HGNetv2 (`Nano/Pico`): Apache-2.0** *(Cảnh báo: bản `S/M/L/X` dùng DINOv3 có điều khoản hạn chế!)* | Nhẹ, sạch CNN nên export FP16 & INT8 tốt | **CHỌN dự phòng nhẹ Apache-2.0** thay YOLO khi cần bản quyền sạch |
| **`YOLOX`** | `Megvii-BaseDetection/YOLOX` (~10.7k) | **Apache-2.0** | Đồ thị pure CNN cực dễ quantize `INT8` không lỗi | **CHỌN dự phòng cho Edge INT8 thuần** |
| **`RF-DETR`** (`N/S/M/L`) | `roboflow/rf-detr` (~8.8k) | **Core `N/S/M/L` Apache-2.0** *(bản Plus `Atto/XL` dùng PML 1.0 hạn chế)* | FP16 hay ra `NaN` nếu không ép `LayerNorm/Sqrt/Pow` về `FP32`; INT8 chậm trên Jetson | **KHÔNG ưu tiên cho Edge** |
| **`D-FINE`** / **`YOLOv9`** | `Peterande/D-FINE` (~3.4k) / `YOLOv9` (~9.6k) | `D-FINE` pretrained Objects365 dính hạn chế phi thương mại; `YOLOv9` GPL-3.0 & ít bảo trì | — | **TRÁNH dùng mặc định** |

### 3.3. Tracking Core & Tiện ích CV

| Thư viện | Repo & Sao | License | Quyết định |
|---|---|---|---|
| **Clean-room Core (`tracking/sct/` + `crates/sct-rs`)** | Tự cài đặt `C-BIoU` + `NSA Kalman` + `Lazy Quality Gate` + Rust `PyO3` `edge_mtmc_sct_rs` (`M6`) | Apache-2.0 / MIT | **CHỌN LÀM LÕI CHÍNH (M6 DONE)** — parity `max_abs_bbox_diff = 9.09e-13`, `28.90x` SCT speedup |
| **`roboflow/supervision`** | `roboflow/supervision` (~52k) | **MIT** | **CHỌN** cho ROI polygon, line counter, SAHI tiling, annotators |
| **`roboflow/trackers`** | `roboflow/trackers` (~4.0k) | **Apache-2.0** | **CHỌN** làm clean-room reference/baseline (`ByteTrack`, `OC-SORT`, `BoT-SORT`, `C-BIoU`) |
| **`TrackEval`** | `JonathonLuiten/TrackEval` (~1.3k) | **MIT** | **CHỌN BẮT BUỘC** để chấm `HOTA`, `IDF1`, `MOTA`, `IDSW` |
| **`BoxMOT`** | `mikel-brostrom/boxmot` (~8.3k) | **AGPL-3.0** | **TỪ CHỐI** do vướng bản quyền AGPL-3.0 |

### 3.4. Re-ID Feature Extractor

| Thư viện / Model | Repo & Sao | Trạng thái 2025–2026 | Quyết định Runtime |
|---|---|---|---|
| **`OSNet-AIN`** / **`ResNet-IBN`** (`Torchreid` / `FastReID` / `timm`) | `deep-person-reid` (~5k) / `fast-reid` (~4k) | Framework gốc đã ngưng bảo trì (`legacy`) | **KHÔNG import `torchreid`/`fastreid` lúc chạy!** Chỉ lấy weights / train offline rồi export **standalone ONNX → TensorRT FP16** (`dynamic batch 1..32`) |
| **`CLIP-ReID` (Visual Encoder)** | `Syliz517/CLIP-ReID` (~535) | MIT, nhánh ảnh ViT xuất ONNX sạch sau khi bỏ nhánh text | **CHỌN cho Cloud / High-Acc MTMC** (nhờ độ bền ánh sáng/góc máy xuyên camera) |
| **`SOLIDER-REID`** (Swin) | `tinyvision/SOLIDER-REID` (~100) | Research Archive | **TỪ CHỐI trên Edge** (Swin shifted-window rất hay gãy khi export ONNX/TRT) |

### 3.5. Inference Runtime & Zero-Copy IPC

| Công nghệ | Repo & Sao | License | Tương thích `RTX 5060 sm_120` & Jetson | Quyết định |
|---|---|---|---|---|
| **`ONNX Runtime` + Rust `ort` v2** | `microsoft/onnxruntime` (~22.3k) / `pykeio/ort` (~2.6k) | MIT / Apache-2.0 | Cần ORT `1.21–1.22+` (`CUDA 12.8+ / cuDNN 9 / TRT 10.8+`); 1 file ONNX chạy cả `RTX 5060` & `Jetson` | **CHỌN LÀM RUNTIME MẶC ĐỊNH** (CUDA EP / TRT EP) |
| **Native `TensorRT 10.8+`** | `NVIDIA/TensorRT` (~13.5k) | Apache-2.0 + NVIDIA SLA | Tối đa FPS trên `sm_120` & Jetson; `.engine` build tại chỗ từ `.onnx` | **CHỌN cho Edge Production Max FPS** |
| **`burn` (CubeCL)** / `candle` | `tracel-ai/burn` (~16k) / `candle` (~21.6k) | MIT / Apache-2.0 | Hỗ trợ đa GPU (Vulkan/Metal/CUDA), nhưng chậm hơn TRT ở vision INT8/FP16 | Chỉ dùng nếu cần thoát hệ sinh thái NVIDIA |
| **`kornia-tensorrt`** / **`usls`** | `kornia/tensorrt-rs` (~6) / `jamjamjon/usls` (~500) | Apache-2.0 / MIT | Quá mới / 1 maintainer, dễ gãy API & binding C++ | **TỪ CHỐI dùng làm phụ thuộc lõi** |
| **`NVIDIA Triton`** | `triton-inference-server` (~11.2k) | BSD-3 | Nặng tài nguyên cho 1 Edge Box nhỏ | Chỉ cân nhắc ở quy mô cluster GPU server |
| **`iceoryx2`** / **`Eclipse Zenoh`** | `eclipse-iceoryx/iceoryx2` (~2.7k) / `zenoh` (~3.4k) | Apache-2.0 / MIT / EPL-2.0 | SHM zero-copy (`CUDA IPC` chạy trên Linux bare-metal/Jetson, hạn chế trên WSL2) | **CHỌN ở Tier 2 Bare-Metal/Jetson** nếu tách nhiều AI process dùng chung 1 camera |

### 3.6. Messaging, Vector Search, Backend & Visualization

| Tầng | Lựa chọn Chốt (Modern & Stable) | Repo & Sao | License | Thay thế cho công nghệ cũ / rủi ro |
|---|---|---|---|---|
| **Message Bus** | **`NATS` (JetStream + Leaf Nodes)** *(hoặc **`Valkey`** cục bộ; **`EMQX Cloud Serverless`** cho `$0` Cloud MQTT)* | `nats-io/nats-server` (~21.4k), `valkey-io/valkey` | Apache-2.0 / BSD-3 | Thay cho **`HiveMQ Cloud Free`** *(sắp ngừng 31/12/2026)* và **`Redis 8`** *(AGPLv3)* |
| **Vector Gallery** | **`Qdrant`** *(Filter-aware HNSW cho Spatio-Temporal)* + **`USearch`** *(Embedded SIMD cho sliding window)* | `qdrant/qdrant` (~35.8k), `unum-cloud/usearch` (~4.4k) | Apache-2.0 | Tốt hơn **`FAISS`** (~42.1k) cho dữ liệu MTMC thêm/xóa liên tục + lọc theo `cam_id/timestamp`; giữ FAISS cho batch eval offline |
| **Central API** | **`FastAPI`** (`M1–M4`) → **`Axum` (Rust)** hoặc **`Gin` (Go)** (`M5`) | `fastapi` (~105k), `axum` (~28.2k), `gin` (~89.7k) | MIT / Apache-2.0 | Tránh `Fiber` (Go) vì `fasthttp` kén middleware WebSocket/HTTP2 chuẩn |
| **Live UI, Cloud & Debug (`M5 + M7 DONE`)** | Local 2D Map + `Rerun.io` `.rrd` (`M5`) + **CF Workers Static Assets / D1 / Vectorize / Tunnel (`M7 DONE`)** (`cloud/worker/`, `central/otlp_exporter.py` -> Grafana Cloud OTLP) | `rerun-io/rerun` (~11.9k) | MIT / Apache-2.0 | Triển khai live `$0/tháng` tại `https://edge-mtmc-cloud.khackho01125.workers.dev` |
| **Tier-2 Decision Verifier (`M6 DONE`)** | **`gemini-decision-1`** (`POST /v1beta/decisions`, `.noul` calibrated probs) + **`openai_compat`** qua `central/verifier.py` & `EdgeCropServer` | `googleapis/python-genai` / pure `httpx` | Google Gemini API (Free `$0` / Paid `$0.10`/1M tok) | **ĐÃ TÍCH HỢP (`M6`):** Alert suppression + MTMC tie-break `apply_retroactive_merge`, kẹp `PRIVACY_MODE=strict` (`CV_CLOUD_001`) |

---

## 4. Danh sách Cảnh báo Sống còn (2026 Watchlist)

1. **`HiveMQ Cloud Free` ngừng hoạt động vĩnh viễn ngày `31/12/2026`:** Tuyệt đối không xây dựng phụ thuộc vào đây — chuyển sang **`EMQX Cloud Serverless Free`** (`Spend Limit = 0`) hoặc **`NATS` Leaf Nodes**.
2. **`Cloudflare Tunnel` không proxy được UDP WebRTC:** Luồng live camera qua Tunnel phải đi bằng **`go2rtc` (MSE over WebSocket)** hoặc **`MediaMTX` + `Cloudflare Realtime TURN`** (`1,000 GB/tháng` miễn phí).
3. **`Qdrant Cloud Free` xóa cluster sau 4 tuần không hoạt động** (ngủ sau 1 tuần): Hoặc self-host Qdrant bằng Docker local, hoặc gắn Cloudflare Cron ping nhẹ định kỳ.
4. **Ranh giới bản quyền `AGPL-3.0` (`Ultralytics`, `BoxMOT`, `Redis 8`):** Giữ `BaseDetector` trừu tượng qua ONNX/TensorRT để chuyển đổi sang `RT-DETR` / `DEIMv2-Nano` / `YOLOX` trong 1 dòng config khi thương mại hóa; dùng `roboflow/trackers` + `Valkey` thay `BoxMOT` / `Redis 8`.
5. **Bẫy phần cứng `RTX 5060 sm_120`:** Bắt buộc CUDA `12.8+`, `cuDNN 9`, `TensorRT 10.8+`, `DeepStream 8.0` (bỏ qua 7.1), và chạy GPU Edge native trên WSL2 vì Docker hiện chỉ có `runc`.
6. **Chính sách dữ liệu `gemini-decision-1` Free Tier:** Bản miễn phí ghi nhận *Used to improve our products: Yes*. Chỉ bật cho dataset public/demo; camera riêng tư buộc phải tắt hoặc dùng Paid Tier (`PRIVACY_MODE=strict`), và tuyệt đối không gọi Decision API trong vòng lặp `15–30 FPS`.
