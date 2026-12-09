# Edge-MTMC-Tracker

**Edge-Cloud Multi-Camera Multi-Target Tracking (MTMC) & Smart City Video Analytics**

> **Trạng thái:** `M5 — Smart City Rules, Dual-Rate MOD & Demo UI Complete (All M0–M5 v1 Milestones Complete)` (đã hoàn tất môi trường `Python 3.12 (uv)` trên `RTX 5060 sm_120`, Baseline `B0` + Ablation `E1–E2+CMC` trên `VisDrone2019-MOT-val` (`IDSW -74.8%`), Ablation `M-Base → E5` + `Qdrant` Online `P95 = 6.03 ms` / `6.25 ms` trên `Synthehicle`, **M4 TensorRT `10.16.1.11` `FP16` + 4-Stream `FFmpeg NVDEC` Live Soak 15 phút (`M4_soak_15m.json`, `git_sha="aeb9382"`): `29.50 FPS/stream`, Peak VRAM `1,481.56 MiB`, Wire `8.30 KB/s/cam`, Central Keyframe `P95 = 18.00 ms`**, và **M5 Smart City Rules + `DualRateMOD` + `SQLite WAL` + `WebhookDispatcher` + 2D Tactical Map UI + `Rerun` `.rrd` (`M5_rules_eval.json`, code `git_sha="fe321cf"`): `100.0%` Controlled FA Reduction, `1.0` Recall / `1.0` Cross-Cam Dedup, `906` Dual-Rate MOD Frames, `RuleEngine P95 = 0.2267 ms`, `317` unit + `5/5` live integration tests passed**; xem bảng chi tiết tại [`STATUS.md`](./STATUS.md) và [`LESSONS.md`](./LESSONS.md)).

**`edge-mtmc-tracker`** là nền tảng theo dõi đa mục tiêu xuyên nhiều camera (**MTMC**) theo kiến trúc **Edge-Cloud Hybrid** dành cho bài toán **Smart City / ITS / Building Security**. Thay vì đẩy luồng video thô về server trung tâm hoặc gọi mặc định `YOLO + ByteTrack` có sẵn, hệ thống kết hợp **cải tiến lõi thuật toán Tracking** ở cả 2 tầng (Single-Camera & Cross-Camera) với **tối ưu suy luận tại Edge (`TensorRT FP16/INT8` + `Lazy Quality-Aware Re-ID`)**.

---

## Quickstart (M1–M5)

```bash
# 1. Cài đặt môi trường Python 3.12 qua uv & chạy unit tests
uv sync
.venv/bin/pytest tests/unit -q

# 2. Khởi chạy hạ tầng MediaMTX + NATS JetStream + Qdrant + Central MTMC (Docker CPU, có 2D Tactical Map UI tại http://127.0.0.1:8000/ui)
docker compose -p ops -f ops/docker-compose.yml --profile central up -d

# 3. Export TensorRT 10.16 engines trên máy đích (RTX 5060 sm_120)
.venv/bin/python -m ops.export_trt --task detect --weights models/yolo11s.pt --onnx-out models/yolo11s_b4.onnx --engine-out models/yolo11s_fp16_b4.engine --precision fp16 --imgsz 640 --max-batch 4
.venv/bin/python -m ops.export_trt --task detect --onnx models/yolo11s_b4.onnx --engine-out models/yolo11s_int8_b4.engine --precision int8 --imgsz 640 --max-batch 4 --calib-dir data/prepared/visdrone_mot
.venv/bin/python -m ops.export_trt --task detect --onnx models/yolo11s_b4.onnx --engine-out models/yolo11s_int8_mixed_b4.engine --precision int8 --imgsz 640 --max-batch 4 --calib-dir data/prepared/visdrone_mot --mixed-precision-head-fp32
.venv/bin/python -m ops.export_trt --task reid --onnx models/resnet34_veri776.onnx --engine-out models/resnet34_veri776_fp16.engine --precision fp16 --min-batch 1 --opt-batch 8 --max-batch 32

# 4. Chạy 4 luồng RTSP demo (cần 4 input video/dir, mặc định dùng Synthehicle Town01-O-day) -> EdgeWorker TRT FP16
./ops/stream_demo.sh --cams 4
.venv/bin/python -m edge.main --config configs/edge/sim_4cam_trt_fp16.yaml

# 5. Chạy lại SCT/MTMC Ablation (M1–M3), M4 Edge TRT Benchmarks & M5 Anti-False-Alarm Suite + Rerun .rrd + Integration Tests
.venv/bin/python -m eval.run_sct_eval --config configs/trackers/e2_cmc_visdrone.yaml
.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/e5_rerank_hac_synthehicle.yaml
.venv/bin/python -m eval.bench_edge --mode precision --out eval/results/M4_precision.json
.venv/bin/python -m eval.bench_edge --mode pipeline --out eval/results/M4_pipeline.json
.venv/bin/python -m eval.bench_edge --mode soak --duration-sec 900 --sample-interval-sec 10 --central-url http://127.0.0.1:8000 --out eval/results/M4_soak_15m.json
.venv/bin/python eval/bench_rules.py --out-json eval/results/M5_rules_eval.json --strict-gate
.venv/bin/python eval/export_rerun.py --seq-dir data/prepared/synthehicle/Town01-O-day --rules-config configs/rules/synthehicle_town01_rules.yaml --out-rrd eval/results/M5_town01_demo.rrd --max-frames 400
.venv/bin/pytest tests/integration -v
```

### Tóm tắt kết quả M4 (`RTX 5060 sm_120`, `git_sha="aeb9382"`) & M5 (`code git_sha="fe321cf"`)

| Hạng mục (`eval/results/M4_*.json` & `M5_*.{json,rrd}`) | Kết quả đo được | Ngưỡng đạt |
|---|---|---|
| **M4 Precision Gate (`M4_precision.json`)** | `TRT FP16` VisDrone `HOTA=29.37%` (`+0.83%` vs `FP32 28.54%`); Re-ID cosine `min=0.999770, mean=0.999926`; `INT8`/`INT8-Mixed` (`HOTA=11.83%/15.89%`) bị `CV_MODEL_004` từ chối & fallback về `FP16` | `ΔHOTA <= 1.5%`, `cos >= 0.995` |
| **M4 Pipeline `B=4` (`M4_pipeline.json`)** | `v1_target` (`NVDEC` + GPU Preprocess + `TRT FP16`): `27.11 FPS/stream` (`108.44` total, `36.79 ms/batch`, `nvdec_fallback_cams=[]`), `max_streams = 216` (`24.0 MiB/stream`) vs `Baseline 67` (`78.67 MiB/stream`) | `nvdec_fallback_cams == []` |
| **M4 15-min Live 4-Stream Soak (`M4_soak_15m.json`)** | **`29.50 FPS/stream`**, Peak VRAM **`1,481.56 MiB`**, Wire **`8.30 KB/s/cam`**, Central Keyframe **`P95 = 18.00 ms`** (`delta = 13,196`), `rss_stable = true`, `tracks_stable = true` | `>=25 FPS`, `<6,656 MiB`, `<=10 KB/s`, `P95<=50 ms` |
| **M5 Controlled 4-Rule Suite (`M5_rules_eval.json`)** | **`episode_false_alarm_reduction_pct = 100.0%`** (`13 -> 0`), **`frame_false_alarm_reduction_pct = 100.0%`** (`1,248 -> 0`), **`true_event_recall = 1.0`** (`5/5`), **`cross_cam_dedup_rate = 1.0`** (`5/5`), `rule_eval` **`P95 = 0.2267 ms`** (`n=9,527`) | `>=70%`, `>=0.95`, `=1.0`, `P95<=5.0 ms` |
| **M5 `DualRateMOD` & `Town01-O-day` Replay / `.rrd`** | `DualRateMOD`: **`906`** frames vs single-rate **`5`** (`ghost FA = 0` vs `90`); `Town01-O-day` cached `YOLO11s`+SCT: **`95.73%` ep / `99.93%` fr** (`164 -> 7` alerts); `M5_town01_demo.rrd` (`RRF2`, `532,344` bytes, `400` frames @ `10.0 FPS`) | `>=750` frames, `RRF2` valid |

---

## Điểm nhấn kỹ thuật cốt lõi (Kiến trúc chốt v1 vs Mở rộng v2)

### Ngăn xếp v1 (`M1–M5` — Đóng băng để triển khai ngay)
1. **Edge-Cloud Hybrid Bandwidth-First:** Media Plane dùng **`MediaMTX`** (Docker CPU); Edge chạy **1 Native WSL2 Multi-Stream Batched GPU Worker** (`Python 3.12` via `uv`, `FFmpeg NVDEC`/`PyNvVideoCodec`, `CV-CUDA`/`Kornia v0.9.x`, `ORT`/`TensorRT 10.8+ FP16` via Python `trt.Builder`) và chỉ gửi metadata + vector Re-ID `512-dim float16` (`~8.3 KB/s/cam` đo thực tế trên 4-stream M4 soak) qua **`NATS JetStream`** (Apache-2.0; `Valkey` BSD-3 làm lựa chọn thay thế) thay vì stream RTSP thô (`4–8 Mbps`), **tiết kiệm ~98–99% băng thông mạng**.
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

    LAZY -->|"~8.3 KB/s/cam metadata"| BUS_NODE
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
