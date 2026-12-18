# Edge-MTMC-Tracker

[![CI](https://github.com/nkthienai-lucky/edge-mtmc-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/nkthienai-lucky/edge-mtmc-tracker/actions/workflows/ci.yml)

**Edge-Cloud Multi-Camera Multi-Target Tracking (MTMC) & Smart City Video Analytics**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-async-009688) ![Rust PyO3](https://img.shields.io/badge/rust-PyO3-orange) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

Edge workers track vehicles and people in each camera on a local GPU and send only track metadata and Re-ID vectors to a CPU-only central server. The central server links the same object across cameras, raises rule-based alerts, and serves them over REST and WebSocket.

## Overview

**Problem.** Following one vehicle or person across many city or building cameras usually means streaming every camera's video to a central GPU server, which costs bandwidth and central compute and moves raw footage around. Here the video stays at the edge. Each edge worker decodes, detects and tracks locally and publishes small events: track boxes, ground-plane positions and, for a few good frames per track, a 512-dimension appearance (Re-ID) vector. In a 15-minute, 4-camera soak test this was 8.30 KB/s per camera. The central server assigns global IDs across cameras, runs four alert rules (illegal parking, intrusion, loitering, abandoned object) with false-alarm suppression, and stores and serves the results.

**Architecture**

- **Edge worker** (`edge/`, Python + CUDA): FFmpeg NVDEC decoding → YOLO11 detector in TensorRT FP16 → single-camera tracker (Python, or the Rust/PyO3 core in `cv-edge-sdk` / `cv_edge_sdk_rs`) → quality-gated Re-ID embeddings.
- **Transport:** NATS JetStream carries JSON events; no video on the bus. The central server fetches single JPEG crops from the edge over HTTP only when it needs one.
- **Central server** (`central/`, FastAPI, CPU Docker image): NATS consumer, cross-camera association backed by Qdrant, rule engine, SQLite store, REST + WebSocket API, Prometheus metrics and a browser map UI.
- **Optional cloud mirror** (`cloud/worker/`, TypeScript): Cloudflare Worker with D1 and Vectorize that receives HMAC-signed events from the central server.
- **Media:** MediaMTX for RTSP and go2rtc for live video in the browser, proxied through the central server.
- **Evaluation** (`eval/`): TrackEval-based benchmarks on VisDrone2019-MOT and Synthehicle; benchmark scripts write JSON to `eval/results/`, which is git-ignored, so the in-repo record of the numbers is [`STATUS.md`](./STATUS.md).

**Tech stack:** Python 3.12 (uv) · FastAPI / asyncio / pydantic v2 · NATS JetStream · Qdrant · SQLite · Prometheus · httpx · PyTorch / TensorRT 10 / ONNX Runtime · Rust (PyO3, maturin) · TypeScript on Cloudflare Workers (D1, Vectorize) · Docker Compose

## Backend highlights (`central/`)

- **REST + WebSocket in one async FastAPI app** ([`central/api.py`](./central/api.py)): global tracks, Re-ID search, alert listing and acknowledgement (`GET`/`PATCH /api/v1/alerts`), ROI updates, a same-origin video proxy and `WS /ws/live-map`. The app is built by a factory with injectable dependencies; `lifespan` starts and stops the background tasks. See [ADR 0009](./docs/adr/0009-single-process-async-fastapi-central.md).
- **NATS JetStream consumer** ([`central/consumer.py`](./central/consumer.py)): one ordered consumer with an application-managed reconnect loop; in the MTMC configuration, blocking work is moved off the event loop with `asyncio.to_thread`. See [ADR 0006](./docs/adr/0006-nats-jetstream-metadata-transport.md).
- **SQLite in WAL mode** ([`central/db.py`](./central/db.py)): cameras, global tracks, tracklets and alerts; indexes behind the alert filters; global-ID merges in one transaction. See [ADR 0007](./docs/adr/0007-sqlite-wal-warm-store.md).
- **Qdrant Re-ID search** ([`tracking/mtmc/gallery.py`](./tracking/mtmc/gallery.py)): nearest-neighbour search filtered by class (and by connected cameras when the topology requires it), with an in-memory fallback when Qdrant is down. The full per-keyframe association step, Qdrant search included, measured P95 6.03 ms on Synthehicle. See [ADR 0008](./docs/adr/0008-qdrant-reid-gallery.md).
- **Observability:** Prometheus `/metrics` (latency histograms, consumed messages, alert and webhook-failure counters) and optional OTLP export of metrics to Grafana Cloud ([`central/otlp_exporter.py`](./central/otlp_exporter.py)).
- **Signed outbound traffic:** HMAC-SHA256-signed sync to the Cloudflare Worker and signed alert webhooks, both with bounded queues and retry with backoff ([`central/cloud_sync.py`](./central/cloud_sync.py), [`central/webhooks.py`](./central/webhooks.py)). See [ADR 0010](./docs/adr/0010-hmac-signed-cloud-sync.md).
- **Rust core with a parity gate:** the tracker core was ported to Rust and is accepted only while it reproduces the Python tracks exactly. See [ADR 0011](./docs/adr/0011-rust-pyo3-sct-core-with-parity-gate.md).
- **Tests:** 412 Python unit tests, 18 Rust tests and 17 Worker tests; 7 integration tests run against live NATS, Qdrant and MediaMTX (some of them need a GPU or the Synthehicle dataset locally).

All decisions: [`docs/adr/`](./docs/adr/README.md). Architecture details: [`docs/02-ARCHITECTURE.md`](./docs/02-ARCHITECTURE.md) (Vietnamese).

## Quick start

Central server only (CPU, Docker). This starts NATS, Qdrant, MediaMTX, go2rtc and the central server; there is no camera input until an edge worker runs.

```bash
docker compose -p ops -f ops/docker-compose.yml --profile central up -d --build
curl http://127.0.0.1:8000/health
# OpenAPI docs: http://127.0.0.1:8000/docs    Map UI: http://127.0.0.1:8000/ui
```

Tests (Python 3.12 via uv; `uv sync` downloads the CUDA builds of PyTorch and TensorRT, several GB):

```bash
uv sync --extra rust            # default install: no AGPL code (see "Licensing" below)
# uv sync --extra rust --extra yolo   # + ultralytics (AGPL-3.0): detector `ultralytics`, ONNX export
# Optional Rust acceleration (cv_edge_sdk_rs) from cv-edge-sdk:
# uvx --from 'maturin>=1.7,<2.0' maturin build --release -m ../cv-edge-sdk/crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/sdk_wheels && uv pip install --reinstall /tmp/sdk_wheels/*.whl
.venv/bin/pytest tests/unit -q
```

### Licensing: `ultralytics` is opt-in (AGPL-3.0)

The default install (`uv sync`, the `central` Docker image) contains no `ultralytics` (AGPL-3.0) code: it is the optional extra `yolo`, and nothing else in `uv.lock` depends on it (`uv tree --invert --package ultralytics` lists only `edge-mtmc-tracker (extra: yolo)`). Opt in with `uv sync --extra rust --extra yolo` (or `pip install 'edge-mtmc-tracker[yolo]'`). It is required only by:

- the `ultralytics` detector (`edge.detectors.ultralytics_detector`; the default when a config has no `detector.type`, and `configs/edge/walking_skeleton_2cam.yaml`);
- `ops/export_trt.py` when exporting `.pt` weights to ONNX (`--weights ...`). Building an engine from an existing ONNX (`--onnx ...`) does not need it.

Without the extra, `edge.main`, `eval.*` and `ops.export_trt` still import; using the detector or the `.pt` export raises an `ImportError` that names the extra. `--detector trt` (pre-exported engine) and `--detector color_box` never need it. Note that `uv sync` without `--extra yolo` removes an already installed `ultralytics`. Whoever redistributes a build that includes the extra takes on the AGPL-3.0 obligations (or needs an Ultralytics Enterprise licence).

Local gate: `./ops/verify.sh` runs the CPU-only CI jobs (Ruff, `pytest tests/unit -m "not gpu"` and the Worker typecheck and tests) with the same commands as [`.github/workflows/ci.yml`](./.github/workflows/ci.yml). It builds a CPU environment in `.venv-ci` (your GPU `.venv` is untouched), clones `cv-edge-sdk` at the CI-pinned tag into `.sdk-src` and builds the Rust wheel. It needs `uv`, Node 22, `cargo` and network access. The Docker-based `python-integration` job is not included.

The full GPU pipeline (TensorRT engine export, 4-camera live demo, benchmarks) is in the original quick start below.

## Detailed status & benchmarks

> **Trạng thái:** `M7 (v2 Phase B — Full v1 + v2) Complete (All M0–M7 Complete · 18 Rust + 412 Python Unit + 17 Cloudflare Worker Tests + 7/7 Live Integration Tests PASSED)` — đã hoàn tất toàn bộ v1 (`M0–M5`) & v2 (`M6–M7`), bao gồm môi trường `Python 3.12 (uv)` trên `RTX 5060 sm_120`, Baseline `B0` + Ablation `E1–E2+CMC` trên `VisDrone2019-MOT-val` (`IDSW -74.8%`), Ablation `M-Base → E5` + `Qdrant` Online `P95 = 6.03 ms` / `6.25 ms` trên `Synthehicle`, **M4 TensorRT `10.16.1.11` `FP16` + 4-Stream `FFmpeg NVDEC` Live Soak 15 phút (`M4_soak_15m.json`, `git_sha="aeb9382"`): `29.50 FPS/stream`, Peak VRAM `1,481.56 MiB`, Wire `8.30 KB/s/cam`, Central Keyframe `P95 = 18.00 ms`**, **M5 Smart City Rules + `DualRateMOD` + `SQLite WAL` + `WebhookDispatcher` + 2D Tactical Map UI + `Rerun` `.rrd` (`M5_rules_eval.json`, `git_sha="fe321cf"`): `100.0%` Controlled FA Reduction, `1.0` Recall / `1.0` Cross-Cam Dedup, `906` Dual-Rate MOD Frames, `RuleEngine P95 = 0.2267 ms`**, **M6 (`M6_rust_sct_bench.json`, `git_sha="0e7a063"`): Rust `PyO3 0.28` `edge_mtmc_sct_rs` đạt `exact_id_match_rate = 1.0`, `max_abs_bbox_diff = 9.09e-13`, `28.90x` SCT speedup (`537.92 → 15,548.03 FPS`), `B=4` pipeline `35.48 FPS/stream` (`141.93` total), `EdgeCropServer` + `DecisionVerifier` + `global_id.merged` WS + same-origin `go2rtc` UI + `./ops/run_live_demo.sh`**, và **M7 (`cloud/worker/`, `central/{crop_client,cloud_sync,otlp_exporter}.py`, `ops/{deploy_cloudflare,run_cloud_tunnel}.sh`, live `$0/tháng` Cloudflare Control Plane tại `https://edge-mtmc-cloud.khackho01125.workers.dev`)**; xem bảng chi tiết tại [`STATUS.md`](./STATUS.md) và [`LESSONS.md`](./LESSONS.md).

**`edge-mtmc-tracker`** là nền tảng theo dõi đa mục tiêu xuyên nhiều camera (**MTMC**) theo kiến trúc **Edge-Cloud Hybrid** dành cho bài toán **Smart City / ITS / Building Security**. Thay vì đẩy luồng video thô về server trung tâm hoặc gọi mặc định `YOLO + ByteTrack` có sẵn, hệ thống kết hợp **cải tiến lõi thuật toán Tracking** ở cả 2 tầng (Single-Camera & Cross-Camera) với **tối ưu suy luận tại Edge (`TensorRT FP16/INT8` + `Lazy Quality-Aware Re-ID`)**.

---

## Quickstart (M1–M7)

```bash
# 1. Cài đặt môi trường Python 3.12 qua uv, cài `cv_edge_sdk_rs` (từ `cv-edge-sdk`) & chạy unit tests
#    `ultralytics` (AGPL-3.0) là extra tùy chọn `yolo`; cần cho detector `ultralytics` & export `.pt` -> ONNX ở bước 3.
uv sync --extra rust --extra yolo
PATH="$HOME/.cargo/bin:$PATH" uvx --from 'maturin>=1.7,<2.0' maturin build --release -m ../cv-edge-sdk/crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/sdk_wheels && uv pip install --reinstall /tmp/sdk_wheels/*.whl
.venv/bin/pytest tests/unit -q

# 2. Chạy trọn gói Live Demo 4 luồng (MediaMTX + go2rtc + NATS + Qdrant + Central + EdgeWorker Rust SCT)
./ops/run_live_demo.sh --cams 4 --rust-sct

# Hoặc chạy thủ công từng bước hạ tầng (2D Tactical Map UI + Live Cameras tại http://127.0.0.1:8000/ui):
docker compose -p ops -f ops/docker-compose.yml --profile central --profile live up -d

# 3. Export TensorRT 10.16 engines trên máy đích (RTX 5060 sm_120)
.venv/bin/python -m ops.export_trt --task detect --weights models/yolo11s.pt --onnx-out models/yolo11s_b4.onnx --engine-out models/yolo11s_fp16_b4.engine --precision fp16 --imgsz 640 --max-batch 4
.venv/bin/python -m ops.export_trt --task detect --onnx models/yolo11s_b4.onnx --engine-out models/yolo11s_int8_b4.engine --precision int8 --imgsz 640 --max-batch 4 --calib-dir data/prepared/visdrone_mot
.venv/bin/python -m ops.export_trt --task detect --onnx models/yolo11s_b4.onnx --engine-out models/yolo11s_int8_mixed_b4.engine --precision int8 --imgsz 640 --max-batch 4 --calib-dir data/prepared/visdrone_mot --mixed-precision-head-fp32
.venv/bin/python -m ops.export_trt --task reid --onnx models/resnet34_veri776.onnx --engine-out models/resnet34_veri776_fp16.engine --precision fp16 --min-batch 1 --opt-batch 8 --max-batch 32

# 4. Chạy 4 luồng RTSP demo -> EdgeWorker TRT FP16 (+ Rust SCT & on-demand crop server)
./ops/stream_demo.sh --cams 4
.venv/bin/python -m edge.main --config configs/edge/sim_4cam_trt_fp16.yaml --tracker-backend rust --crop-http-port 9102

# 5. Chạy lại SCT/MTMC Ablation (M1–M3), M4 Edge TRT Benchmarks, M5 Anti-FA Suite, M6 Rust SCT Parity/Pipeline & Integration Tests
.venv/bin/python -m eval.run_sct_eval --config configs/trackers/e2_cmc_visdrone.yaml
.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/e5_rerank_hac_synthehicle.yaml
.venv/bin/python -m eval.bench_edge --mode precision --out eval/results/M4_precision.json
.venv/bin/python -m eval.bench_edge --mode pipeline --out eval/results/M4_pipeline.json
.venv/bin/python -m eval.bench_edge --mode soak --duration-sec 900 --sample-interval-sec 10 --central-url http://127.0.0.1:8000 --out eval/results/M4_soak_15m.json
.venv/bin/python eval/bench_rules.py --out-json eval/results/M5_rules_eval.json --strict-gate
.venv/bin/python eval/bench_rust_sct.py --out-json eval/results/M6_rust_sct_bench.json --strict-gate
.venv/bin/python eval/export_rerun.py --seq-dir data/prepared/synthehicle/Town01-O-day --rules-config configs/rules/synthehicle_town01_rules.yaml --out-rrd eval/results/M5_town01_demo.rrd --max-frames 400
.venv/bin/pytest tests/integration -v

# 6. M7 Cloud Stack: kiểm tra Worker, deploy $0 Cloudflare & chạy cloudflared Tunnel
./ops/deploy_cloudflare.sh --check
# CLOUD_SYNC_SECRET=... OPERATOR_API_TOKEN=... ./ops/deploy_cloudflare.sh --deploy
# CLOUDFLARE_TUNNEL_TOKEN=... docker compose -p ops -f ops/docker-compose.yml --profile central --profile live --profile cloud up -d
# Hoặc Quick Tunnel cục bộ: ./ops/run_cloud_tunnel.sh --quick --local-url http://127.0.0.1:8000
```

### Tóm tắt kết quả M4 (`aeb9382`), M5 (`fe321cf`) & M6 (`0e7a063`) (`RTX 5060 sm_120`)

> **Evaluation caveat.** The Synthehicle MTMC numbers come from two scenes (`Town01-N-day`, `Town01-O-day`) and there is no held-out scene: `tau_cluster` was swept on both, and `d_max = 4.5 m` was chosen from the ground truth of `Town01-O-day` (it is also the value used by the M4 `Town01-O` runs and by `ops/docker-compose.yml`). Those values are in-sample. MTMC IDF1 and the tuning details are in [`STATUS.md`](./STATUS.md).

| Hạng mục (`eval/results/M{4,5,6}_*.json` & `M5_*.rrd`) | Kết quả đo được | Ngưỡng đạt |
|---|---|---|
| **M4 Precision Gate (`M4_precision.json`)** | `TRT FP16` VisDrone `HOTA=29.37%` (`+0.83%` vs `FP32 28.54%`); Re-ID cosine `min=0.999770, mean=0.999926`; `INT8`/`INT8-Mixed` (`HOTA=11.83%/15.89%`) bị `CV_MODEL_004` từ chối & fallback về `FP16` | `ΔHOTA <= 1.5%`, `cos >= 0.995` |
| **M4 Pipeline `B=4` (`M4_pipeline.json`)** | `v1_target` (`NVDEC` + GPU Preprocess + `TRT FP16`): `27.11 FPS/stream` (`108.44` total, `36.79 ms/batch`, `nvdec_fallback_cams=[]`), VRAM-only stream ceiling `216` (`24.0 MiB/stream`) vs `Baseline 67` (`78.67 MiB/stream`), extrapolated from VRAM alone; only 4 streams were run | `nvdec_fallback_cams == []` |
| **M4 15-min Live 4-Stream Soak (`M4_soak_15m.json`)** | **`29.50 FPS/stream`**, Peak VRAM **`1,481.56 MiB`**, Wire **`8.30 KB/s/cam`**, Central Keyframe **`P95 = 18.00 ms`** (`delta = 13,196`), `rss_stable = true`, `tracks_stable = true` | `>=25 FPS`, `<6,656 MiB`, `<=10 KB/s`, `P95<=50 ms` |
| **M5 Controlled 4-Rule Suite (`M5_rules_eval.json`)** | **`episode_false_alarm_reduction_pct = 100.0%`** (`13 -> 0`), **`frame_false_alarm_reduction_pct = 100.0%`** (`1,248 -> 0`), **`true_event_recall = 1.0`** (`5/5`), **`cross_cam_dedup_rate = 1.0`** (`5/5`), `rule_eval` **`P95 = 0.2267 ms`** (`n=9,527`) | `>=70%`, `>=0.95`, `=1.0`, `P95<=5.0 ms` |
| **M5 `DualRateMOD` & `Town01-O-day` Replay / `.rrd`** | `DualRateMOD`: **`906`** frames vs single-rate **`5`** (`ghost FA = 0` vs `90`); `Town01-O-day` cached `YOLO11s`+SCT: **`95.73%` ep / `99.93%` fr** (`164 -> 7` alerts); `M5_town01_demo.rrd` (`RRF2`, `532,344` bytes, `400` frames @ `10.0 FPS`) | `>=750` frames, `RRF2` valid |
| **M6 Rust `PyO3` SCT Parity (`M6_rust_sct_bench.json`)** | `VisDrone2019-MOT-val` (`2,846` frames `E2+CMC`): **`exact_id_match_rate = 1.0`**, **`max_abs_bbox_diff = 9.09e-13`**, `HOTA/IDF1/IDSW` diff `0` (`29.58%`/`29.18%`/`60`), pure SCT **`28.90x`** (`537.92 → 15,548.03 FPS`) | `=1.0`, `<=1e-6`, `0` TrackEval diff |
| **M6 Pipeline `NVDEC+TRT+Rust SCT` & E2E (`M6_rust_sct_bench.json`)** | `Town01-O-day` `B=1` `83.69 FPS` (`11.90 ms`, `1,775.63 MiB` RAM) / `B=4` `35.48 FPS/stream` (`141.93` total, `28.09 ms/batch`, `1,948.91 MiB` RAM, VRAM-only stream ceiling `219` (extrapolated, not run), `nvdec_fallback_cams=[]`); **`6/6` Live Integration E2E PASSED** | `nvdec_fallback_cams == []`, `6/6` E2E |
| **M7 `$0/month` Cloud Control Plane & OTLP** | `cloud/worker`: **17/17** (`tsc` 0 err), UI XSS/air-gap **5/5**, Python unit **412**, Live Integration **7/7 PASSED** (`wrangler dev --local` + NATS + Qdrant `[]` + OTLP); Live deploy **`https://edge-mtmc-cloud.khackho01125.workers.dev`** (`edge-mtmc-db` + `edge-mtmc-reid`) | `7/7` E2E, `412` unit, live HTTPS smoke |

---

## Điểm nhấn kỹ thuật cốt lõi (Kiến trúc chốt v1 vs Mở rộng v2)

### Ngăn xếp v1 (`M1–M5` — Đóng băng để triển khai ngay)
1. **Edge-Cloud Hybrid Bandwidth-First:** Media Plane dùng **`MediaMTX`** (Docker CPU); Edge chạy **1 Native WSL2 Multi-Stream Batched GPU Worker** (`Python 3.12` via `uv`, `FFmpeg NVDEC`/`PyNvVideoCodec`, `CV-CUDA`/`Kornia v0.9.x`, `ORT`/`TensorRT 10.8+ FP16` via Python `trt.Builder`) và chỉ gửi metadata + vector Re-ID `512-dim float16` (`~8.3 KB/s/cam` đo thực tế trên 4-stream M4 soak) qua **`NATS JetStream`** (Apache-2.0; `Valkey` BSD-3 làm lựa chọn thay thế) thay vì stream RTSP thô (`4–8 Mbps`), **tiết kiệm ~98–99% băng thông mạng**.
2. **Cải tiến lõi Single-Camera Tracking (SCT):** Thay thế matching IoU mặc định và Kalman tuyến tính bằng **Cascaded Buffered IoU (`C-BIoU`)** + **Noise-Scale Adaptive Kalman Filter (`NSA Kalman`)** + ngưỡng **Scale/FPS-Invariant** (tương thích `supervision`/`trackers`, sạch bản quyền Apache-2.0/MIT; `BaseDetector` tách `YOLO11` AGPL-3.0 khỏi `RT-DETR`/`DEIMv2-Nano` Apache-2.0).
3. **Lazy Quality-Aware Keyframe Re-ID:** Thay vì chạy mạng Re-ID ở mọi frame cho mọi box, Edge Node chỉ trích xuất đặc trưng trên các khung hình đạt chuẩn chất lượng qua **standalone TRT FP16 `.engine`** (`OSNet-AIN` / `ResNet18-IBN`, `512-dim`, dynamic batch `1..32`) — giảm 80–90% chi phí Re-ID mà vẫn tăng `IDF1`.
4. **Cross-Camera Spatio-Temporal Association:** Kết hợp **Quality-Weighted Tracklet Pooling**, **Camera Topology Transition Window** ($[t_{\min}, t_{\max}]$), **`Qdrant`** (Filter-aware HNSW trên Docker CPU; `USearch` embedded làm phương án nhẹ; `FAISS` chỉ dùng offline eval) và **$k$-Reciprocal Re-ranking / Constrained HAC** để gán **Global ID** xuyên camera.
5. **Track-based Anti-False-Alarm & Replay:** Lớp nghiệp vụ phía sau Global ID (`SQLite`/`DuckDB` + `FastAPI` REST/WS) lọc báo động giả cho đỗ xe sai quy định, xâm nhập/lảng vảng, vật thể bỏ quên (MOD) và hiển thị trên **2D Map / `Rerun.io` `.rrd` Replay**.

### Mở rộng v2 (`M6` Phase A + `M7` Phase B — Complete)
- **Đã hoàn tất ở `M6` (`v2` Phase A):**
  - **Rust `PyO3 0.28` SCT Core (`crates/sct-rs/`, `edge_mtmc_sct_rs`):** Port chuẩn Crouse (2016) LSAP + `4x4` LU/SVD NSA Kalman + `PyRustSCTCore` (`28.90x` SCT speedup trên `VisDrone`, `max_abs_bbox_diff = 9.09e-13`).
  - **Edge On-Demand Lazy JPEG Crop Server (`edge/crop_buffer.py`):** Ring buffer RAM `TTL=30s` chỉ nén JPEG theo yêu cầu HTTP (`GET /edge/crops/...`), giữ zero raw video trên NATS.
  - **Central Tier-2 Semantic Verifier (`central/verifier.py`) & `global_id.merged`:** Xác minh cảnh báo và giải ca MTMC vùng chi phí mấp mé bằng `gemini-decision-1` (`.noul` calibrated probability) / `openai_compat` dưới `PRIVACY_MODE=strict`, hợp nhất nguyên tử `apply_retroactive_merge` đồng bộ Qdrant/SQLite/RuleEngine/WS.
  - **`go2rtc` Same-Origin Live Cameras UI & `./ops/run_live_demo.sh`:** Xem 4 luồng camera trực tiếp (MSE/WS + JPEG fallback) ngay trên 2D Tactical Map UI.
- **Đã hoàn tất ở `M7` (`v2` Phase B — `$0/tháng` Cloud Control Plane & Observability):**
  - **Cloudflare Worker (`cloud/worker/`):** `Workers + Static Assets + D1 (edge-mtmc-db) + Vectorize (edge-mtmc-reid, 512-dim cosine) + tùy chọn R2` với fallback D1 `evidence_blobs` (`<= 64 KB`) & D1 cosine fallback khi chạy local (`https://edge-mtmc-cloud.khackho01125.workers.dev`).
  - **Cloud Tactical Dashboard (`cloud/worker/public/index.html`):** XSS/air-gap safe (`Blob` ObjectURL crops, ACK/FP Bearer auth, `{tracklet_uid}` Re-ID search, optional `go2rtc` Tunnel live streams).
  - **Central Cloud Sync & Telemetry (`central/{crop_client,cloud_sync,otlp_exporter}.py`):** `CloudSyncBridge` ký HMAC-SHA256 raw bytes (đẩy cảnh báo, crop redacted `?redact=1`, closed tracklet `emb_f16_b64`, merge alias & topology) + `GrafanaOtlpExporter` chuẩn Protobuf-JSON `/v1/metrics` + `ops/{deploy_cloudflare,run_cloud_tunnel}.sh` & Compose `cloudflared` profile `cloud`.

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
| **[STATUS.md](./STATUS.md)** | Trạng thái từng milestone `M0–M7` (`v1 + v2`), bảng ghi nhận kết quả thực nghiệm (chỉ điền số đo thật sau khi chạy) |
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
