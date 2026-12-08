# 08 — Evaluation, Testing Strategy & Implementation Roadmap

> **Tài liệu liên quan:** [STATUS.md](../STATUS.md) · [03 — Datasets & Benchmarks](./03-DATASETS-AND-BENCHMARKS.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md)

---

## 1. Chiến lược kiểm thử (Testing Pyramid)

Để đảm bảo lõi thuật toán Tracking không sai lệch toán học âm thầm và hệ thống Edge-Cloud chạy ổn định khi mở rộng đa luồng, bộ test được chia thành **4 tầng bắt buộc**:

### Tầng 1 — Unit Tests (`tests/unit/`, chạy nhanh `< 5s` không cần GPU)
- **`test_cbiou.py`:** Kiểm tra công thức nở box giữ nguyên tâm ($w^\beta = w(1+\beta)$), kiểm chứng 2 box tách rời khớp ở Stage 2 ($\beta_2 = 0.85$), xác nhận High-Conf $\beta_2$ chạy **trước** Low-Conf Rescue ($\beta_1 = 0.50$), và kiểm tra **size-ratio guard** ($> 2.5\times$).
- **`test_nsa_kalman.py`:** Kiểm tra $R_{\text{base}}/Q$ scale theo $(w, h)$, độ lệch cập nhật khi `conf = 0.95` vs `0.20`, kẹp $\alpha_{\min} = 0.15$ và **clamp `w, h > 0`** khi coasting.
- **`test_cmc_and_mod_gate.py`:** Kiểm tra `SparseOpticalFlowCMC` (foreground masking, similarity 4-DoF, fallback reason, pickle-free `.npz` cache) và `MOG2MotionGate` (warmup, quiet streak, `max_skip_frames` safety refresh, fail-safe non-uint8).
- **`test_improved_tracker.py`:** Kiểm tra `ImprovedSCTTracker` (4-stage C-BIoU cascade, per-class isolation, CMC warp trên `TRACKED`/`LOST`/`TENTATIVE`, `buffer_seconds` FPS-invariant, `create_tracker()` factory).
- **`test_edge_publisher.py`:** Kiểm tra `EdgeNATSPublisher` (reconnect, coalescing, critical deque) và `EdgeWorker` (1 CUDA thread, xung đột `mod_gate` + `use_cmc`, truyền `frame_bgr`, validate config).
- **`test_prepare_and_eval_runner.py`:** Kiểm tra chuẩn hóa `VisDrone-MOT` (0-indexed -> 1-indexed, ZipSlip), cache detector/CMC, lan truyền `seqinfo.ini` `frameRate`, và runner `TrackEval`.
- **`test_lazy_reid_gate.py` & `test_reid_embedder_and_cache.py`:** Kiểm tra 4 trigger của `LazyQualityGate`, chặn keyframe khi `occlusion_iou` cao, công thức $Q_t$ có trọng số, dự trữ slot `EXIT_ROI`, fallback khi đóng track, codec `float16` Base64, phát hiện collapse và `ReIDEmbeddingCache` (`.npz` `allow_pickle=False`).
- **`test_mtmc_pooling_and_topology.py` & `test_mtmc_online_and_offline.py`:** Kiểm tra `QualityWeightedPooler`, `SpatioTemporalGraph` (`cannot-link` cùng camera, khoảng thời gian $[t_{\min}, t_{\max}]$, khoảng cách mặt đất `world_xy`, fail-closed `CV_MTMC_004`), `QdrantVectorGallery` (`CV_MTMC_002` + shadow fallback), `OnlineMTMCAssociator` (transitive ST, `tracklet_instance_uid`), và `OfflineMTMCAssociator` (`cannot-link` TRƯỚC $k$-Reciprocal + Constrained Complete-Linkage HAC).
- **`tests/unit/test_mtmc_metrics.py`, `tests/unit/test_synthehicle_prepare_and_ingest.py` & `test_mtmc_eval_runner.py`:** Kiểm tra chuẩn hóa `Synthehicle`, `evaluate_mtmc(GT, GT) == 1.0`, parity `ReIDEmbeddingCache`, `reid_skip_ratio`, chronological min-heap & stratified `gallery_ge_100` latency.
- **`test_rules_state_machine.py`:** Giả lập chuỗi tọa độ theo thời gian để test chuyển trạng thái `IDLE -> PENDING -> CONFIRMED -> COOLDOWN -> RESOLVED`, xác minh tắc đường / đèn đỏ không kích hoạt `ILLEGAL_PARKING`.

### Tầng 2 — Integration Tests (`tests/integration/`, gắn vào DoD `M4`)
- **Multi-Cam Pipeline Round-trip:** Chạy dữ liệu giả lập gồm 2 camera có 3 đối tượng đi xuyên vùng nhìn qua **`NATS JetStream` thật + `Qdrant` thật** → kiểm tra Central Server hợp nhất thành đúng `3 Global ID` và `FastAPI` trả JSON hợp lệ.
- **Data Contract Validation:** Kiểm tra encode/decode embedding `512-dim float16` Base64 giữ nguyên cosine similarity với sai số $< 10^{-3}$.

### Tầng 3 — Algorithmic Regression (`eval/run_sct_eval.py` & `eval/run_mtmc_eval.py`)
- Mọi thay đổi trong `tracking/` phải chạy lại tập validation chuẩn trên `VisDrone-MOT` qua **`TrackEval`** (có NumPy 2.x shim) và `Synthehicle`/`CityFlow`/`Wildtrack` qua **MTMC Evaluator (`py-motmetrics`/AI City adapter)** để đảm bảo không làm tụt `HOTA` hoặc `IDF1` so với mốc đã ghi trong `STATUS.md`.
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
# Ví dụ configs/trackers/e5_full_mtmc.yaml
experiment_id: "E5_wildtrack_fp16"
seed: 42
detector:
  backend: "tensorrt"
  model: "yolo11s"
  precision: "fp16"
  imgsz: 640
  conf_floor: 0.10
tracker:
  type: "improved"
  conf_low: 0.15
  track_activation_threshold: 0.55
  high_conf_det_threshold: 0.55
  frame_rate: 15.0
  buffer_seconds: 2.0
  cbiou_beta1: 0.50
  cbiou_beta2: 0.85
  size_ratio_max: 2.5
  use_nsa_kalman: true
  use_cmc: false
lazy_reid:
  model: "osnet_x0_25"
  min_quality: 0.45
  max_keyframes_per_track: 8
  refresh_seconds: 2.0
mtmc:
  mode: "offline_hac"          # hoặc "online_sliding_window"
  use_spatio_temporal: true
  use_reranking: true
  rerank_k1: 10
  rerank_lambda: 0.3
```

---

## 3. Lộ trình triển khai Walking Skeleton 10–11 tuần (`M1 → M5` + `v2` Optional)

| Tuần | Milestone | Công việc cụ thể | Definition of Done (DoD) |
|---|---|---|---|
| **Tuần 1–2** | **M1: Env, Baseline `B0` & 2-Cam Walking Skeleton (Done)** | Dựng `uv` venv **`Python 3.12`** trên WSL2 (`torch cu128`, `RTX 5060 sm_120`); tải & chuẩn hóa `VisDrone-MOT` (`Synthehicle` lùi sang M3); tích hợp `TrackEval` (NumPy 2 shim); chạy `B0` **VÀ nối thông 2-cam Walking Skeleton** (`MediaMTX → Native WSL2 Worker → NATS → FastAPI`) | `eval/run_sct_eval.py` ra bảng `B0` lưu vào `STATUS.md`; 2 luồng RTSP đẩy metadata xuyên suốt qua `NATS` tới `FastAPI` |
| **Tuần 3–4** | **M2: Improved SCT (`E1–E2`) (Done)** | Cài đặt `C-BIoU` (đã vá thứ tự cascade & size-ratio guard), scale-proportional `NSA Kalman`, `FPS-invariant`, `CMC` (VisDrone), `MOD Gate`; full Unit Tests Tầng 1 | `pytest tests/unit` & `test_walking_skeleton.py` pass 100%; `E2+CMC` giảm `-74.8% IDSW` (`238 → 60`) trên cùng detections `B0`; báo cáo Go/No-Go Diagnostic (`IDF1 29.18%` vs `B0 33.47%`) đã ghi trong `STATUS.md` & `LESSONS.md` |
| **Tuần 5–7** | **M3: Lazy Re-ID & Central MTMC (`E3–E5`) (Done)** | Chuẩn hóa `Synthehicle`; cài đặt `LazyQualityGate`, `OnnxReIDEmbedder`/`TorchReIDEmbedder` (`ResNet34-VeRi776`, `512-dim f16`), `QualityWeightedPooler`, `SpatioTemporalGraph`, `QdrantVectorGallery` & `OnlineMTMCAssociator`, `k-Reciprocal + Constrained HAC` Offline, tích hợp `eval/mtmc_metrics.py` & `eval/run_mtmc_eval.py` | `pytest tests/unit` (168 passed) & `tests/integration` (3 passed) pass 100%; hoàn thành Ablation `M-Base → E5` (`-95.86%` Re-ID forward, `8.40 KB/s/cam`, `Qdrant` Online `P95 = 6.31 ms` / `6.52 ms` `gallery>=100`, `MTMC IDF1 35.45% → 39.18%`, `Town01-N +8.20%`) + Go/No-Go Diagnostic trong `STATUS.md` & `LESSONS.md` |
| **Tuần 8–9** | **M4: Edge TRT & 4-Stream Batched Sim** | Export ONNX (`onnxslim`) + Python `trt.Builder` `FP16` (tùy chọn mixed-precision `INT8` giữ `Δ HOTA <= 1.5%`); chạy **1 Native WSL2 4-Stream Batched GPU Worker** + Docker CPU infra (`MediaMTX`, `NATS`, `Qdrant`, `Central`) | `pytest tests/integration` pass; soak test 30 phút đạt `>= 25 FPS/luồng`, Peak VRAM `< 6.5 GiB` (`< 6,656 MiB`), băng thông `<= 10 KB/s/cam` |
| **Tuần 10–11** | **M5: Smart City Rules & Demo UI** | Cài đặt 4 State Machine chống báo giả (Illegal Parking có ambient flow, Intrusion, Loitering, Dual-rate MOD Abandoned); hoàn thiện `FastAPI` REST/WS + 2D Map / `Rerun.io` `.rrd` replay | Giảm `>= 70%` false alarm so với baseline theo frame; full test suite pass; có video/screenshot demo 2D Map & báo cáo hoàn chỉnh trong `STATUS.md` |
| **Post-M5** | **v2 Extensions *(Optional)*** | Rust `edge-rs` / `PyO3` SCT, `Axum`, `$0` Cloudflare (`Workers/D1/R2/Vectorize`), `go2rtc` MSE-WS, Tier-2 `gemini-decision-1` | Triển khai tách biệt sau khi `v1` đạt mọi KPI `M1–M5` |
