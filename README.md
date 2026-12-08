# Edge-MTMC-Tracker

**Edge-Cloud Multi-Camera Multi-Target Tracking (MTMC) & Smart City Video Analytics**

> **Trạng thái:** `M3 — Lazy Quality-Aware Re-ID & Central MTMC (E3–E5 & Synthehicle) Complete (M4–M5 Pending)` (đã chốt môi trường `Python 3.12 (uv)` trên `RTX 5060`, Baseline `B0` + Ablation `E1–E2+CMC` trên `VisDrone2019-MOT-val` (`IDSW -74.8%`), đường ống 2-cam Walking Skeleton `MediaMTX → EdgeWorker → NATS → Qdrant → FastAPI`, và Ablation `M-Base → E5` + `Qdrant` Online `P95 = 6.03 ms` / `6.25 ms` (`gallery>=100`) trên `Synthehicle` với `-95.86%` Re-ID forward passes & `8.40 KB/s/cam`; xem bảng chi tiết tại [`STATUS.md`](./STATUS.md) và [`LESSONS.md`](./LESSONS.md)).

**`edge-mtmc-tracker`** là nền tảng theo dõi đa mục tiêu xuyên nhiều camera (**MTMC**) theo kiến trúc **Edge-Cloud Hybrid** dành cho bài toán **Smart City / ITS / Building Security**. Thay vì đẩy luồng video thô về server trung tâm hoặc gọi mặc định `YOLO + ByteTrack` có sẵn, hệ thống kết hợp **cải tiến lõi thuật toán Tracking** ở cả 2 tầng (Single-Camera & Cross-Camera) với **tối ưu suy luận tại Edge (`TensorRT FP16/INT8` + `Lazy Quality-Aware Re-ID`)**.

---

## Quickstart (M1–M3)

```bash
# 1. Cài đặt môi trường Python 3.12 qua uv & chạy unit tests
uv sync
.venv/bin/pytest tests/unit -v

# 2. Khởi chạy hạ tầng MediaMTX + NATS JetStream + Qdrant (Docker CPU)
docker compose -f ops/docker-compose.yml --profile mtmc up -d mediamtx nats qdrant

# 3. Đẩy 2 luồng demo RTSP -> EdgeWorker -> Central Server
./ops/stream_demo.sh
.venv/bin/uvicorn central.api:app --host 0.0.0.0 --port 8000
.venv/bin/python -m edge.main --config configs/edge/walking_skeleton_2cam.yaml

# 4. Chạy lại SCT Eval (M1-M2) & MTMC Synthehicle Ablation (M3: M-Base -> E5 + Online Qdrant)
.venv/bin/python -m eval.run_sct_eval --config configs/trackers/e2_cmc_visdrone.yaml
.venv/bin/python -m eval.prepare_synthehicle --config configs/datasets/synthehicle_val.yaml --download
.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/m_base_synthehicle.yaml
.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/e5_rerank_hac_synthehicle.yaml
.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/e4_st_graph_synthehicle.yaml --mode online_sliding_window
```

---

## Điểm nhấn kỹ thuật cốt lõi (Kiến trúc chốt v1 vs Mở rộng v2)

### Ngăn xếp v1 (`M1–M5` — Đóng băng để triển khai ngay)
1. **Edge-Cloud Hybrid Bandwidth-First:** Media Plane dùng **`MediaMTX`** (Docker CPU); Edge chạy **1 Native WSL2 Multi-Stream Batched GPU Worker** (`Python 3.12` via `uv`, `FFmpeg NVDEC`/`PyNvVideoCodec`, `CV-CUDA`/`Kornia v0.9.x`, `ORT`/`TensorRT 10.8+ FP16` via Python `trt.Builder`) và chỉ gửi metadata + vector Re-ID `512-dim float16` (`~3.2–5.5 KB/s/camera`) qua **`NATS JetStream`** (Apache-2.0; `Valkey` BSD-3 làm lựa chọn thay thế) thay vì stream RTSP thô (`4–8 Mbps`), **tiết kiệm ~99% băng thông mạng**.
2. **Cải tiến lõi Single-Camera Tracking (SCT):** Thay thế matching IoU mặc định và Kalman tuyến tính bằng **Cascaded Buffered IoU (`C-BIoU`)** + **Noise-Scale Adaptive Kalman Filter (`NSA Kalman`)** + ngưỡng **Scale/FPS-Invariant** (tương thích `supervision`/`trackers`, sạch bản quyền Apache-2.0/MIT; `BaseDetector` tách `YOLO11` AGPL-3.0 khỏi `RT-DETR`/`DEIMv2-Nano` Apache-2.0).
3. **Lazy Quality-Aware Keyframe Re-ID:** Thay vì chạy mạng Re-ID ở mọi frame cho mọi box, Edge Node chỉ trích xuất đặc trưng trên các khung hình đạt chuẩn chất lượng qua **standalone TRT FP16 `.engine`** (`OSNet-AIN` / `ResNet18-IBN`, `512-dim`, dynamic batch `1..32`) — giảm 80–90% chi phí Re-ID mà vẫn tăng `IDF1`.
4. **Cross-Camera Spatio-Temporal Association:** Kết hợp **Quality-Weighted Tracklet Pooling**, **Camera Topology Transition Window** ($[t_{\min}, t_{\max}]$), **`Qdrant`** (Filter-aware HNSW trên Docker CPU; `USearch` embedded làm phương án nhẹ; `FAISS` chỉ dùng offline eval) và **$k$-Reciprocal Re-ranking / Constrained HAC** để gán **Global ID** xuyên camera.
5. **Track-based Anti-False-Alarm & Replay:** Lớp nghiệp vụ phía sau Global ID (`SQLite`/`DuckDB` + `FastAPI` REST/WS) lọc báo động giả cho đỗ xe sai quy định, xâm nhập/lảng vảng, vật thể bỏ quên (MOD) và hiển thị trên **2D Map / `Rerun.io` `.rrd` Replay**.

### Mở rộng v2 (`Post-M5` Optional)
- **`edge-rs` (Rust Zero-Copy / `PyO3`)** + **`Axum`** + **`iceoryx2`/`Zenoh` Tier-2 `CUDA IPC`** (Linux bare-metal/Jetson).
- **`$0/tháng` Cloud Control Plane:** `go2rtc` (MSE-WS) + `Cloudflare Workers (Static Assets)/D1/R2/Vectorize/Tunnel/Realtime TURN` + `EMQX Serverless` + `Grafana Cloud OTLP` + `Modal`.
- **Tier-2 Semantic Verifier (`gemini-decision-1`):** Bật bất đồng bộ qua Edge on-demand crop buffer (kẹp `PRIVACY_MODE=strict`, `TrackEval` luôn tắt).

---

## Kiến trúc tổng quan (v1 Edge-Cloud Hybrid)

```mermaid
flowchart LR
    subgraph EDGE["Edge Layer (MediaMTX + 1 Native WSL2 Batched Worker on RTX 5060)"]
        CAM["MediaMTX (RTSP)"] --> MOD["MOD Motion Gate (Optional)"]
        MOD --> DET["ORT / TRT 10.8+ FP16 (BaseDetector: YOLO11 / RT-DETR / DEIMv2)"]
        DET --> SCT["Improved SCT (C-BIoU + NSA Kalman)"]
        SCT --> LAZY["Lazy Gate + CV-CUDA Crop + Standalone TRT Re-ID (512-dim f16)"]
    end

    subgraph BUS["Transport Layer (Docker CPU)"]
        BUS_NODE["NATS JetStream (mtmc.updates / mtmc.keyframes / mtmc.lifecycle)"]
    end

    subgraph CENTRAL["Central MTMC Server (FastAPI + SQLite/DuckDB)"]
        ST["Spatio-Temporal Camera Graph"] --> ASSOC["Online Sliding-Window / Offline Constrained HAC + k-Reciprocal"]
        ASSOC --> QDRANT["Qdrant (Filter-Aware HNSW) / USearch"]
        QDRANT --> RULES["Smart City Rule Engine (Anti-False-Alarm)"]
    end

    subgraph UI["Presentation & Debug (v1 Local -> v2 $0 Cloud Optional)"]
        API["FastAPI REST/WS"] --> MAP["2D Tactical Map + Rerun.io (.rrd)"]
        RULES --> API
    end

    LAZY -->|"~3.2-5.5 KB/s metadata"| BUS_NODE
    BUS_NODE --> ST
```

---

## Hai nhánh Dataset Benchmark & Chuyển giao Domain

| Nhánh | Bài toán đại diện | Dataset Multi-Camera (Global GT) | Dataset Single-Camera bổ trợ | Re-ID Pretrained (No Leakage) |
|---|---|---|---|---|
| **Track A — Smart Traffic / ITS *(Primary v1)*** | Xe cộ xuyên ngã tư, nội khu đô thị, bãi xe | **`Synthehicle`** (64 cảnh, 17h — M3 đã benchmark `Town01-N-day` không chồng lấn & `Town01-O-day` chồng lấn), **`CityFlow`** (`AI City Challenge`) | `VisDrone-MOT` (10 lớp góc cao/vật thể nhỏ), `UA-DETRAC` | `VeRi-776`, `VehicleID` *(cấm `CityFlow-ReID` khi chấm `CityFlow`)* |
| **Track B — Building / Retail Security *(Optional v1)*** | Người đi bộ xuyên sảnh, TTTM, khu đô thị | **`Wildtrack`** (7 cam, 400 frame @ 2 FPS chồng lấn 100%), **`MMPTrack`** (23 cam trong nhà, NDA) | `MOT17`, `MOT20`, `DanceTrack` | `Market-1501`, `MSMT17` |

*(Ghi chú: Không sử dụng `DukeMTMC` do đã bị thu hồi; `VisDrone`/`CityFlow`/`Wildtrack`/`MMPTrack` chỉ dùng để benchmark/eval theo điều khoản Non-Commercial. Các bài toán `LPR Temporal Voting` và `VN Traffic Proxy Metrics` được tách sang **Project 2 `smart-traffic-vn`**.)*

---

## Mục lục tài liệu dự án

| Tài liệu | Nội dung chính |
|---|---|
| **[STATUS.md](./STATUS.md)** | Trạng thái từng milestone `M0–M5` & `v2`, bảng ghi nhận kết quả thực nghiệm (chỉ điền số đo thật sau khi chạy) |
| **[LESSONS.md](./LESSONS.md)** | Nhật ký bài học kỹ thuật append-only (`Pre-Code Research` tách riêng khỏi `Post-Execution Incidents`) |
| **[01 — PRD & Scope](./docs/01-PRD-AND-SCOPE.md)** | Tầm nhìn sản phẩm, 4 nút thắt Smart City, Persona, Goals/Non-Goals, KPI định lượng |
| **[02 — System Architecture](./docs/02-ARCHITECTURE.md)** | Kiến trúc Edge-Cloud 4 tầng (v1 `NATS` + `Qdrant` + `Native WSL2 Batched Worker`), luồng dữ liệu, bố cục thư mục |
| **[03 — Datasets & Benchmarks](./docs/03-DATASETS-AND-BENCHMARKS.md)** | Chi tiết dataset MOT/MTMC, chống rò rỉ dữ liệu `CityFlow`, bản quyền, chuẩn `TrackEval` & MTMC evaluator |
| **[04 — Tracking Algorithms & Improvements](./docs/04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md)** | Công thức toán học đã hiệu chỉnh (`C-BIoU`, `NSA Kalman`, `Lazy Quality Re-ID`, `ST Graph`, `k`-Reciprocal & `HAC`) |
| **[05 — Edge Optimization & Deployment](./docs/05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md)** | Tối ưu `RTX 5060` (`sm_120`), `Python 3.12 (uv)`, Python `trt.Builder` (`FP16`/`INT8`), Native Batched Worker + Docker CPU Infra |
| **[06 — Data Contracts & API Spec](./docs/06-DATA-CONTRACTS-AND-API-SPEC.md)** | Schema bản tin `NATS JetStream`, vector `512-dim f16`, bảng `Qdrant` + `SQLite/DuckDB`, hợp đồng `FastAPI` REST/WS |
| **[07 — Smart City Analytics & Anti-False-Alarm](./docs/07-SMART-CITY-ANALYTICS-AND-ANTI-FALSE-ALARM.md)** | State machine lọc báo động giả (đỗ xe sai, xâm nhập, lảng vảng, MOD bỏ quên) & thiết kế tùy chọn `v2` (`gemini-decision-1`) |
| **[08 — Evaluation, Testing & Roadmap](./docs/08-EVALUATION-TESTING-AND-ROADMAP.md)** | Kế hoạch kiểm thử 4 tầng & lộ trình Walking Skeleton 10–11 tuần (`M1–M5`) |
| **[09 — Error Conventions, Logging & Runbooks](./docs/09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md)** | Chuẩn mã lỗi `CV_<SUBSYSTEM>_<NNN>`, JSON Log + secret scrubbing, lỗi im lặng & 7 Runbooks (`NATS`/`Qdrant`/Native WSL2) |
| **[10 — v2 Extensions: Polyglot Rust/Go, GPU Zero-Copy & `$0` Deploy](./docs/10-ZERO-COST-RUST-GO-GPU-ZEROCOPY-ARCHITECTURE.md)** | Kiến trúc mở rộng `Post-M5`: `Rust + Go MediaMTX/go2rtc`, GPU Zero-Copy 3 tầng (`NVDEC`, `DLPack`, `iceoryx2`/`Zenoh`) & `$0/tháng` Cloud |
| **[11 — Chốt Kiến trúc & Ma trận Công nghệ](./docs/11-FINAL-TECH-STACK-DECISION-MATRIX.md)** | Phân tách `v1 (M1–M5)` vs `v2 (Post-M5)`, bảng so sánh **Traditional vs Modern** 2026 & danh sách cảnh báo |

### Architecture Decision Records (ADRs)

- **[ADR-001](./docs/adr/ADR-001-edge-cloud-split-and-lazy-reid.md):** Phân tách Edge-Cloud và cơ chế Lazy Quality-Aware Re-ID *(Amended by ADR-005 / Doc 11)*
- **[ADR-002](./docs/adr/ADR-002-tracker-core-cbiou-nsa-kalman.md):** Chọn `C-BIoU + NSA Kalman` làm lõi Single-Camera Tracker (đã vá thứ tự cascade & scale-proportional Kalman)
- **[ADR-003](./docs/adr/ADR-003-rtx5060-blackwell-and-edge-runtime.md):** Chiến lược Runtime & Quantization trên `RTX 5060 (Blackwell sm_120)` *(Amended for Native WSL2 Batched Worker + Python TRT API)*
- **[ADR-004](./docs/adr/ADR-004-vms-backbone-vs-standalone-cv-repos.md):** Không tự xây Monolith VMS Backbone; dùng `MediaMTX` + Independent Polyrepos + tách `cv-edge-sdk` sau Project 2
- **[ADR-005](./docs/adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md):** Kiến trúc Polyglot (`v2 Post-M5`), chạy GPU Worker native trên WSL2, cấm `openssl-sys`, và triển khai `$0/tháng`
