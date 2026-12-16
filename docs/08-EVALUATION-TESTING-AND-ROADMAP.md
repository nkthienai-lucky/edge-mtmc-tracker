# 08 — Evaluation, Testing Strategy & Implementation Roadmap

> **Tài liệu liên quan:** [STATUS.md](../STATUS.md) · [03 — Datasets & Benchmarks](./03-DATASETS-AND-BENCHMARKS.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md)

---

## 1. Chiến lược kiểm thử (Testing Pyramid)

Để đảm bảo lõi thuật toán Tracking không sai lệch toán học âm thầm và hệ thống Edge-Cloud chạy ổn định khi mở rộng đa luồng, bộ test được chia thành **4 tầng bắt buộc**:

### Tầng 1 — Unit Tests (`tests/unit/`, chạy offline không cần GPU/Docker, ~15–60s cho 236 tests)
- **SCT & Edge Ingest/Pipeline:** `test_cbiou.py`, `test_nsa_kalman.py`, `test_cmc_and_mod_gate.py`, `test_improved_tracker.py`, `test_bytetrack_adapter.py`, `test_cached_detector.py`, `test_ingest.py`, `test_edge_publisher.py`, `test_logging.py`, `test_schemas.py`.
- **TensorRT, NVDEC & 4-Stream Edge Worker (`M4`):** `test_trt_runtime_and_export.py`, `test_trt_detector_and_reid.py`, `test_ffmpeg_nvdec_and_bench.py`, `test_edge_worker.py`.
- **Eval & Datasets (`VisDrone` / `Synthehicle`):** `test_class_mapping.py`, `test_visdrone_eval_ignore.py`, `test_prepare_and_eval_runner.py`, `test_mtmc_metrics.py`, `test_synthehicle_prepare_and_ingest.py`, `test_mtmc_eval_runner.py`.
- **Lazy Re-ID & Central MTMC:** `test_lazy_reid_gate.py`, `test_reid_embedder_and_cache.py`, `test_mtmc_pooling_and_topology.py`, `test_mtmc_online_and_offline.py`, `test_api_and_store.py`.
- **`test_rules_state_machine.py` *(M5)*:** Giả lập chuỗi tọa độ theo thời gian để test chuyển trạng thái `IDLE -> PENDING -> CONFIRMED -> COOLDOWN -> RESOLVED`, xác minh tắc đường / đèn đỏ không kích hoạt `ILLEGAL_PARKING`.

### Tầng 2 — Integration Tests (`tests/integration/`, 4 tests chạy end-to-end)
- **2-Cam Walking Skeleton & GPU Smoke (`test_walking_skeleton.py`, M1):** Chạy 2 luồng RTSP `MediaMTX` + `EdgeWorker` GPU + `NATS JetStream` + `FastAPI` + TTL eviction.
- **Multi-Cam MTMC + `Qdrant` E2E (`test_mtmc_qdrant_e2e.py`, M3):** Chạy dữ liệu đa camera có vector `512-dim float16` Base64 xuyên qua **`NATS JetStream` thật + `Qdrant` thật** → kiểm tra `OnlineMTMCAssociator` hợp nhất `global_id`, `/api/v1/search/reid`, `/api/v1/tracks/global/{id}`, và `P95 <= 50 ms`.
- **Live 4-Stream TRT `FP16` + `NVDEC` + `NATS` + `Qdrant` E2E (`test_m4_trt_4stream_e2e.py`, M4):** Chạy 4 luồng RTSP Docker `MediaMTX` (`C01..C04`, `FFmpegNVDECRTSPSource`) qua `TrtDetector` + `TrtReIDEmbedder` (`FP16`) → Docker `NATS JetStream` → Central server `FastAPI`/`uvicorn` in-process ephemeral (`create_app`) nối Docker `Qdrant`; xác minh `using_opencv_fallback == False`, đủ `C01..C04` trong `TrackletUpdateEvent` (`coord_space == "world"`) và `TrackletKeyframeEvent` (`keyframe_count > 0`), Central `mtmc_keyframe_process_duration_seconds_count > 0` & `nats_messages_consumed_total > 0`, Edge export `edge_fps{cam_id=...}`, và `0 < peak_vram_mb < 6656.0` MiB *(wire bandwidth & Central `P95` latency được kiểm chứng ở Tầng 4 qua `eval/bench_edge.py --mode soak`)*.

### Tầng 3 — Algorithmic Regression (`eval/run_sct_eval.py` & `eval/run_mtmc_eval.py`)
- Mọi thay đổi trong `tracking/` phải chạy lại tập validation chuẩn trên `VisDrone-MOT` qua **`TrackEval`** (có NumPy 2.x shim) và `Synthehicle`/`CityFlow`/`Wildtrack` qua **MTMC Evaluator (`eval/mtmc_metrics.py` thuần NumPy/SciPy + `TrackEval` shim)** để đảm bảo không làm tụt `HOTA` hoặc `IDF1` so với mốc đã ghi trong `STATUS.md`.
- Tự động lưu file JSON kết quả mỗi lần chạy kèm `git_sha`, `config_hash`, `timestamp` vào `eval/results/` (ignored khỏi Git, tóm tắt đưa vào `STATUS.md`).

### Tầng 4 — Edge Load & Soak Tests (`eval/bench_edge.py`)
- Chạy **1 Native WSL2 4-Stream Batched GPU Worker** nối với `MediaMTX + NATS + Qdrant + Central` trong `15–30 phút` liên tục trên `RTX 5060 (8 GiB)`:
  - Xác nhận Peak VRAM `< 6,656 MiB` (`< 6.5 GiB`, không OOM).
  - Xác nhận bộ nhớ RAM Central Server không tăng tuyến tính (TTL eviction hoạt động).
  - Đo phân phối độ trễ Central `P50 / P95 / P99` và tổng băng thông mạng (`KB/s/camera`).

---

## 2. Quy chuẩn cấu hình tái lập (Reproducibility)

Mọi thí nghiệm chạy qua config YAML (không hardcode tham số trong code Python):

```yaml
# Ví dụ cấu trúc config chuẩn (khớp configs/mtmc/e5_rerank_hac_synthehicle.yaml & configs/edge/sim_4cam_trt_fp16.yaml)
experiment_id: E5_rerank_hac_synthehicle
detector:
  type: trt                    # hoặc ultralytics
  model_path: models/yolo11s_fp16_b4.engine
  imgsz: 640
  conf_floor: 0.10
  preprocess_mode: gpu
tracker:
  type: improved
  conf_low: 0.15
  track_activation_threshold: 0.55
  high_conf_det_threshold: 0.55
  frame_rate: 10.0
  buffer_seconds: 2.0
  cbiou_beta1: 0.50
  cbiou_beta2: 0.85
  size_ratio_max: 2.5
  use_nsa_kalman: true
  use_cmc: false
reid:
  backend: trt                 # hoặc onnx / torch
  model_path: models/resnet34_veri776_fp16.engine
  embedding_dim: 512
  input_size_hw: [256, 256]
  max_batch_size: 32
quality_gate:                  # trong edge config dùng key lazy_reid
  enabled: true
  min_quality: 0.45
  max_keyframes_per_track: 8
  refresh_interval_ms: 2000
mtmc:
  mode: offline_hac            # hoặc online_sliding_window
  offline:
    use_spatio_temporal: true
    use_reranking: true
    rerank_k1: 20
    rerank_lambda: 0.30
```

---

## 3. Lộ trình triển khai Walking Skeleton 10–11 tuần (`M1 → M5` + `v2` Optional)

| Tuần | Milestone | Công việc cụ thể | Definition of Done (DoD) |
|---|---|---|---|
| **Tuần 1–2** | **M1: Env, Baseline `B0` & 2-Cam Walking Skeleton (Done)** | Dựng `uv` venv **`Python 3.12`** trên WSL2 (`torch cu128`, `RTX 5060 sm_120`); tải & chuẩn hóa `VisDrone-MOT` (`Synthehicle` lùi sang M3); tích hợp `TrackEval` (NumPy 2 shim); chạy `B0` **VÀ nối thông 2-cam Walking Skeleton** (`MediaMTX → Native WSL2 Worker → NATS → FastAPI`) | `eval/run_sct_eval.py` ra bảng `B0` lưu vào `STATUS.md`; 2 luồng RTSP đẩy metadata xuyên suốt qua `NATS` tới `FastAPI` |
| **Tuần 3–4** | **M2: Improved SCT (`E1–E2`) (Done)** | Cài đặt `C-BIoU` (đã vá thứ tự cascade & size-ratio guard), scale-proportional `NSA Kalman`, `FPS-invariant`, `CMC` (VisDrone), `MOD Gate`; full Unit Tests Tầng 1 | `pytest tests/unit` & `test_walking_skeleton.py` pass 100%; `E2+CMC` giảm `-74.8% IDSW` (`238 → 60`) trên cùng detections `B0`; báo cáo Go/No-Go Diagnostic (`IDF1 29.18%` vs `B0 33.47%`) đã ghi trong `STATUS.md` & `LESSONS.md` |
| **Tuần 5–7** | **M3: Lazy Re-ID & Central MTMC (`E3–E5`) (Done)** | Chuẩn hóa `Synthehicle`; cài đặt `LazyQualityGate`, `OnnxReIDEmbedder`/`TorchReIDEmbedder` (`ResNet34-VeRi776`, `512-dim f16`), `QualityWeightedPooler`, `SpatioTemporalGraph`, `QdrantVectorGallery` & `OnlineMTMCAssociator`, `k-Reciprocal + Constrained HAC` Offline, tích hợp `eval/mtmc_metrics.py` & `eval/run_mtmc_eval.py` | `pytest tests/unit` (173 passed) & `tests/integration` (3 passed) pass 100%; hoàn thành Ablation `M-Base → E5` (`-95.86%` Re-ID forward, `8.40 KB/s/cam`, `Qdrant` Online `P95 = 6.03 ms` / `6.25 ms` `gallery>=100`, `MTMC IDF1 35.50% → 39.36%`, `Town01-N +8.35` điểm; IDF1 chuẩn, tính lại `2026-12-16`) + Go/No-Go Diagnostic trong `STATUS.md` & `LESSONS.md` |
| **Tuần 8–9** | **M4: Edge TRT & 4-Stream Batched Sim (Done)** | Export ONNX (`onnxslim`) + Python `trt.Builder` `FP16`/`INT8`/`INT8-mixed` (`TRT 10.16.1.11`, `sm_120`); `TrtDetector` + `TrtReIDEmbedder` + `FFmpegNVDEC*Source` (`8`-slot RTSP / `6`-slot Video pinned ring buffer + depth-2 burst queue); chạy **1 Native WSL2 4-Stream Batched GPU Worker** + Docker CPU infra (`MediaMTX`, `NATS`, `Qdrant`, `central-mtmc`) | `pytest tests/unit` (236 passed) & `tests/integration` (4/4 passed, 0 skipped) pass 100%; `M4_precision.json` (`TRT FP16` VisDrone `HOTA=29.37%`, Re-ID cos `min=0.999770`, `INT8`/`INT8-mixed` bị `CV_MODEL_004` từ chối & fallback `FP16`), `M4_pipeline.json` (`v1_target B=4`: `27.11 FPS/stream`, `max_streams=216`, `nvdec_fallback_cams=[]`), và Live 15-min Soak (`M4_soak_15m.json`, `git_sha="aeb9382"`): **`29.50 FPS/stream`**, Peak VRAM **`1,481.56 MiB`**, Wire **`8.30 KB/s/cam`**, Central **`P95=18.00 ms`**, `rss_stable=true`, `tracks_stable=true` |
| **Tuần 10–11** | **M5: Smart City Rules & Demo UI** | Cài đặt 4 State Machine chống báo giả (Illegal Parking có ambient flow, Intrusion, Loitering, Dual-rate MOD Abandoned); hoàn thiện `FastAPI` REST/WS + 2D Map / `Rerun.io` `.rrd` replay | Giảm `>= 70%` false alarm so với baseline theo frame; full test suite pass; có video/screenshot demo 2D Map & báo cáo hoàn chỉnh trong `STATUS.md` |
| **Post-M5** | **v2 Extensions *(Optional)*** | Rust `edge-rs` / `PyO3` SCT, `Axum`, `$0` Cloudflare (`Workers/D1/R2/Vectorize`), `go2rtc` MSE-WS, Tier-2 `gemini-decision-1` | Triển khai tách biệt sau khi `v1` đạt mọi KPI `M1–M5` |

### Nghiệm thu M4 (`eval/results/M4_*.json`, `git_sha="aeb9382"`)

- [x] **Precision Gate (`M4_precision.json`):** `TRT FP16` VisDrone `HOTA = 29.37%` (`+0.83%` vs `FP32 28.54%`); Re-ID parity `min = 0.999770, mean = 0.999926 >= 0.995`; `INT8` (`11.83%`) & `INT8-Mixed` (`15.89%`) kích hoạt `CV_MODEL_004` & fallback về `FP16`.
- [x] **Pipeline Benchmark (`M4_pipeline.json`):** `nvdec_fallback_cams == []`; `v1_target` `B=1` đạt `88.90 FPS` (`11.19 ms`), `B=4` đạt `27.11 FPS/stream` (`108.44` total, `36.79 ms/batch`), VRAM-only stream ceiling `max_streams = 216` (`24.0 MiB/stream`) so với Baseline `67` (`78.67 MiB/stream`); ngoại suy từ VRAM, không phải số luồng đã chạy.
- [x] **15-Min Live 4-Stream Soak (`M4_soak_15m.json`):** `passed = true`, `failed_gates = []` — `29.50 FPS/stream >= 25.0`, `1,481.56 MiB < 6,656.0 MiB`, `8.30 KB/s/cam <= 10.0 KB/s`, Central Keyframe `P95 = 18.00 ms <= 50.0 ms` (`delta = 13,196`), `rss_stable = true` (`150.84 -> 213.05 MiB`), `tracks_stable = true`.
