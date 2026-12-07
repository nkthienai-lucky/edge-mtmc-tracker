# Edge-MTMC-Tracker

**Edge-Cloud Multi-Camera Multi-Target Tracking (MTMC) & Smart City Video Analytics**

> **Trạng thái:** `M0 — Research, Architecture & Specification Complete` (chưa triển khai source code; toàn bộ spec kỹ thuật, công thức thuật toán, benchmark protocol và kiến trúc Edge-Cloud đã được chốt tại `docs/`).

**`edge-mtmc-tracker`** là nền tảng theo dõi đa mục tiêu xuyên nhiều camera (**MTMC**) theo kiến trúc **Edge-Cloud Hybrid** dành cho bài toán **Smart City / ITS / Building Security**. Thay vì đẩy luồng video thô về server trung tâm hoặc gọi mặc định `YOLO + ByteTrack` có sẵn, hệ thống kết hợp **cải tiến lõi thuật toán Tracking** ở cả 2 tầng (Single-Camera & Cross-Camera) với **tối ưu suy luận tại Edge (`TensorRT FP16/INT8` + `Lazy Quality-Aware Re-ID`)**.

---

## Điểm nhấn kỹ thuật cốt lõi

1. **Edge-Cloud Hybrid Bandwidth-First:** Media Plane dùng **`MediaMTX` / `go2rtc`**; Edge Node chạy **`ORT`/`TensorRT 10.8+`** + **`CV-CUDA`/`Kornia`** + Single-Camera Tracker cục bộ và chỉ gửi metadata + vector Re-ID `float16` (`~2–5 KB/s/camera`) qua **`NATS` / `Valkey` / `EMQX Serverless`** thay vì stream RTSP thô (`4–8 Mbps`), **tiết kiệm >99% băng thông mạng**.
2. **Cải tiến lõi Single-Camera Tracking (SCT):** Thay thế matching IoU mặc định và Kalman tuyến tính bằng **Cascaded Buffered IoU (`C-BIoU`)** + **Noise-Scale Adaptive Kalman Filter (`NSA Kalman`)** + ngưỡng **Scale/FPS-Invariant** (tương thích `supervision`/`trackers`, sạch bản quyền Apache-2.0/MIT).
3. **Lazy Quality-Aware Keyframe Re-ID:** Thay vì chạy mạng Re-ID ở mọi frame cho mọi box, Edge Node chỉ trích xuất đặc trưng trên các khung hình đạt chuẩn chất lượng (độ tự tin cao, không chồng lấn, sắc nét) qua **standalone TRT FP16 `.engine`** (`OSNet-AIN` / `ResNet-IBN`) — giảm 80–90% chi phí Re-ID mà vẫn tăng `IDF1`.
4. **Cross-Camera Spatio-Temporal Association:** Kết hợp **Quality-Weighted Tracklet Pooling**, **Camera Topology Transition Window** ($[t_{\min}, t_{\max}]$), **`Qdrant` (Filter-aware HNSW) / `USearch`** và **$k$-Reciprocal Re-ranking / Hierarchical Clustering** để gán **Global ID** xuyên camera.
5. **Track-based Anti-False-Alarm & `\$0` Cloud Observability:** Lớp nghiệp vụ phía sau Global ID hỗ trợ đỗ xe sai quy định, xâm nhập/lảng vảng, vật thể bỏ quên (MOD) và hiển thị trên **2D Map UI + `Rerun.io` `.rrd` Replay** với tổng chi phí cloud `\$0/tháng`.

---

## Kiến trúc tổng quan (Edge-Cloud Hybrid)

```mermaid
flowchart LR
    subgraph EDGE["Edge Layer (MediaMTX + Native RTX 5060 / Jetson)"]
        CAM["MediaMTX / go2rtc (RTSP / MSE-WS)"] --> MOD["MOD Motion Gate (Optional)"]
        MOD --> DET["ORT / TRT 10.8+ (YOLO / RT-DETR / DEIMv2)"]
        DET --> SCT["Improved SCT (C-BIoU + NSA Kalman)"]
        SCT --> LAZY["Lazy Gate + CV-CUDA Crop + Standalone TRT Re-ID"]
    end

    subgraph BUS["Transport Layer"]
        REDIS["NATS / Valkey / EMQX Serverless (JSON + f16)"]
    end

    subgraph CENTRAL["Central MTMC Server"]
        ST["Spatio-Temporal Camera Graph"] --> ASSOC["Online Sliding-Window / Offline HAC + k-Reciprocal"]
        ASSOC --> FAISS["Qdrant (Filter-Aware HNSW) / USearch + DB"]
        FAISS --> RULES["Smart City Rule Engine (Anti-False-Alarm)"]
    end

    subgraph UI["Presentation, Debug & $0 Cloud"]
        API["FastAPI -> Axum + CF Workers"] --> MAP["2D Tactical Map + Rerun.io (.rrd)"]
        RULES --> API
    end

    LAZY -->|"~2-5 KB/s metadata"| REDIS
    REDIS --> ST
```

---

## Hai nhánh Dataset Benchmark & Chuyển giao Domain

| Nhánh | Bài toán đại diện | Dataset Multi-Camera (Global GT) | Dataset Single-Camera bổ trợ | Re-ID Pretrained |
|---|---|---|---|---|
| **Track A — Smart Traffic / ITS** | Xe cộ xuyên ngã tư, nội khu đô thị, bãi xe | **`CityFlow`** (`AI City Challenge`), **`Synthehicle`** (64 cảnh, 17h) | `VisDrone-MOT` (proxy mật độ cao/góc cao VN), `UA-DETRAC` | `VeRi-776`, `VehicleID` |
| **Track B — Building / Retail Security** | Người đi bộ xuyên sảnh, TTTM, khu đô thị | **`Wildtrack`** (7 cam, 3D + Global ID), **`MMPTrack`** (23 cam trong nhà), `AI City People` | `MOT17`, `MOT20`, `DanceTrack` | `Market-1501`, `MSMT17` |

*(Ghi chú: Không sử dụng `DukeMTMC` do đã bị thu hồi vì lý do quyền riêng tư.)*

---

## Mục lục tài liệu dự án

| Tài liệu | Nội dung chính |
|---|---|
| **[STATUS.md](./STATUS.md)** | Trạng thái từng milestone `M0–M5`, bảng ghi nhận kết quả thực nghiệm (chỉ điền số đo thật sau khi chạy) |
| **[LESSONS.md](./LESSONS.md)** | Nhật ký bài học kỹ thuật append-only (`SUCCESS` / `WARNING` / `FAILURE`) |
| **[01 — PRD & Scope](./docs/01-PRD-AND-SCOPE.md)** | Tầm nhìn sản phẩm, 4 nút thắt Smart City, Persona, Goals/Non-Goals, KPI định lượng |
| **[02 — System Architecture](./docs/02-ARCHITECTURE.md)** | Kiến trúc Edge-Cloud 4 tầng, luồng dữ liệu, bố cục thư mục mã nguồn dự kiến |
| **[03 — Datasets & Benchmarks](./docs/03-DATASETS-AND-BENCHMARKS.md)** | Chi tiết dataset MOT/MTMC, chiến lược chuyển giao giao thông VN, chuẩn `TrackEval` & Proxy Metrics |
| **[04 — Tracking Algorithms & Improvements](./docs/04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md)** | Công thức toán học `C-BIoU`, `NSA Kalman`, `Lazy Quality Re-ID`, `Spatio-Temporal Graph`, `k`-Reciprocal & ma trận Ablation |
| **[05 — Edge Optimization & Deployment](./docs/05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md)** | Tối ưu `RTX 5060` (`sm_120` Blackwell) / Jetson, TensorRT `FP16`/`INT8`, MOD gating, Docker Compose mô phỏng Edge |
| **[06 — Data Contracts & API Spec](./docs/06-DATA-CONTRACTS-AND-API-SPEC.md)** | Schema bản tin Redis/MQTT, cấu trúc bảng DB/FAISS, hợp đồng FastAPI REST & WebSocket |
| **[07 — Smart City Analytics & Anti-False-Alarm](./docs/07-SMART-CITY-ANALYTICS-AND-ANTI-FALSE-ALARM.md)** | State machine lọc báo động giả, đỗ xe sai quy định, xâm nhập/lảng vảng, vật thể bỏ quên, LPR Voting |
| **[08 — Evaluation, Testing & Roadmap](./docs/08-EVALUATION-TESTING-AND-ROADMAP.md)** | Kế hoạch kiểm thử Unit/Integration/Regression/Load & lộ trình triển khai 8 tuần (`M1–M5`) |
| **[09 — Error Conventions, Logging & Runbooks](./docs/09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md)** | Chuẩn mã lỗi `CV_<SUBSYSTEM>_<NNN>`, JSON Log + RTSP scrubbing, phát hiện lỗi im lặng & 7 Runbooks |
| **[10 — Polyglot Rust/Go, GPU Zero-Copy & \$0 Deploy](./docs/10-ZERO-COST-RUST-GO-GPU-ZEROCOPY-ARCHITECTURE.md)** | Kiến trúc `Rust + Go MediaMTX + Python Eval`, GPU Zero-Copy 3 tầng (`NVDEC`, `DLPack`, `iceoryx2`/`Zenoh`) & `\$0/tháng` Cloud Free Tier |
| **[11 — Chốt Kiến trúc & Ma trận Công nghệ](./docs/11-FINAL-TECH-STACK-DECISION-MATRIX.md)** | Bảng so sánh **Traditional vs Modern** (số sao GitHub, license AGPL/Apache-2.0, độ ổn định 2026), OpenCV vs Kornia vs CV-CUDA, và danh sách cảnh báo 2026 |

### Architecture Decision Records (ADRs)

- **[ADR-001](./docs/adr/ADR-001-edge-cloud-split-and-lazy-reid.md):** Phân tách Edge-Cloud và cơ chế Lazy Quality-Aware Re-ID
- **[ADR-002](./docs/adr/ADR-002-tracker-core-cbiou-nsa-kalman.md):** Chọn `C-BIoU + NSA Kalman` làm lõi Single-Camera Tracker thay vì ByteTrack thuần hoặc DeepSORT nặng
- **[ADR-003](./docs/adr/ADR-003-rtx5060-blackwell-and-edge-runtime.md):** Chiến lược Runtime & Quantization trên `RTX 5060 (Blackwell sm_120)` và chuẩn hóa mục tiêu Edge Deployment
- **[ADR-004](./docs/adr/ADR-004-vms-backbone-vs-standalone-cv-repos.md):** Không tự xây Monolith VMS Backbone; dùng `MediaMTX` + Repo AI độc lập + tách `cv-edge-sdk` sau Project 2
- **[ADR-005](./docs/adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md):** Kiến trúc Polyglot (`Rust kornia-rs` + `Go MediaMTX`), chạy GPU Worker native trên WSL2, cấm `openssl-sys`, và triển khai `\$0/tháng`
