# STATUS — edge-mtmc-tracker

Cập nhật lần cuối: `2026-12-18`

## Trạng thái hiện tại: `M7 + SDK M3b Retrofit Complete (411 Python Unit + 17 Worker Tests + cv-edge-sdk @ 9ce48116)`

Dự án đã hoàn tất toàn bộ pha **`v1` (`M0–M5`)** và pha **`v2` (`M6–M7`)**: **M0**, **M1 (Env, Baseline `B0` trên `VisDrone2019-MOT-val` & 2-cam Walking Skeleton)**, **M2 (Lõi SCT `C-BIoU`, scale-proportional `NSA Kalman`, `SparseOpticalFlowCMC`, `MOG2MotionGate`, `ImprovedSCTTracker`, factory `create_tracker()`, và Ablation `B0_internal → E1 → E2 → E2+CMC`)**, **M3 (Chuẩn hóa `Synthehicle` `Town01-N-day`/`Town01-O-day`, `LazyQualityGate`, `OnnxReIDEmbedder`/`TorchReIDEmbedder` `ResNet34-VeRi776`, `QualityWeightedPooler`, `SpatioTemporalGraph`, `QdrantVectorGallery`, `OnlineMTMCAssociator`, `OfflineMTMCAssociator` $k$-Reciprocal + Constrained HAC, và Ablation `M-Base → E5` + Online `Qdrant` Latency)**, **M4 (Shared `TrtEngineRunner` `TRT 10.16.1.11` trên `RTX 5060 sm_120`, `ops/export_trt.py` `FP16`/`INT8`/`INT8-mixed`, `TrtDetector` + `TrtReIDEmbedder`, `FFmpegNVDEC*Source` với 8-slot RTSP / 6-slot Video pinned `_FrameRingBuffer` & depth-2 burst queue, Docker CPU `central-mtmc` + `MediaMTX` + `NATS` + `Qdrant`, Integration E2E 4-stream và Live 15-min Soak)**, **M5 (`analytics/{geometry,state_machine,rules,dual_rate_mod}.py`, `DualRateMODDetector` 906-frame retention, `WarmDatabase` SQLite WAL + `WebhookDispatcher` HMAC-SHA256 + 3x retry, `FastAPI` REST/WS + zero-build 2D Tactical Map UI, Rerun `.rrd` exporter `RRF2`, và Anti-False-Alarm Benchmark)**, **M6 (`crates/sct-rs` Rust `PyO3 0.28` SCT Core `edge_mtmc_sct_rs` đạt `28.90x` speedup & `max_abs_bbox_diff = 9.09e-13`, `EdgeCropBuffer` + `EdgeCropServer` lazy JPEG, Central `DecisionVerifier` `gemini-decision-1`/`openai_compat` + `PRIVACY_MODE=strict` + `apply_retroactive_merge` + `global_id.merged`, same-origin `go2rtc` Live Cameras UI, và `./ops/run_live_demo.sh`)**, và **M7 (`cloud/worker/` Cloudflare Worker + D1 + Vectorize + tùy chọn R2/D1 `evidence_blobs` + Cloud Tactical Dashboard UI XSS/air-gap safe, `central/cloud_sync.py` `CloudSyncBridge` HMAC-SHA256 raw bytes, `central/otlp_exporter.py` `GrafanaOtlpExporter` Protobuf-JSON, `ops/{deploy_cloudflare,run_cloud_tunnel}.sh`, Compose `--profile cloud` `cloudflared`, deploy live `$0/tháng` tại `https://edge-mtmc-cloud.khackho01125.workers.dev`)**. (Các mở rộng bare-metal như `EMQX` / `Modal` / `iceoryx2` `CUDA IPC` Linux/Jetson giữ sẵn interface tùy chọn ngoài phạm vi RTX 5060 WSL2.)

> **Giấy phép (`2026-12-18`):** `ultralytics` (AGPL-3.0) không còn là dependency lõi mà là extra tùy chọn `yolo` (`uv sync --extra yolo`); bản cài mặc định và image `central` không chứa mã AGPL này. Cần extra khi dùng detector `ultralytics` (mặc định của EdgeWorker) hoặc `ops/export_trt.py --weights`. `ruff check .` PASS, `uv lock --check` PASS (`127` pkgs), `./ops/verify.sh` PASS: `pytest tests/unit -m "not gpu"` **`443 passed`** (`439` + `4` test mới), Worker `17` tests. Chi tiết: [`LESSONS.md`](./LESSONS.md) mục `2026-12-18`.

---

## Tiến độ các Milestone

| Milestone | Phạm vi chính | Trạng thái | Tiêu chí hoàn thành |
|---|---|---|---|
| **M0 — Research & Architecture Docs** | Khởi tạo workspace `AI-Engineer-CV`, repo `edge-mtmc-tracker`, `LESSONS.md`, bộ docs `01–11` + `ADR-001..005` & đồng bộ v1/v2 | **DONE** | Spec toán học, ma trận tech stack v1/v2, hợp đồng `NATS`/`Qdrant`, chuẩn lỗi/log & runbooks đồng bộ |
| **M1 (W1–2) — Env, `B0` & Walking Skeleton** | `uv` ghim `Python 3.12` (RTX 5060 `sm_120`), chuẩn hóa `VisDrone-MOT` (`Synthehicle` lùi sang M3), tích hợp `TrackEval` (NumPy 2 shim), chạy `B0` + **2-cam Walking Skeleton** (`MediaMTX → Native WSL2 Worker → NATS → FastAPI`) | **DONE** | Có số đo `B0` tái lập được (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS`) và luồng 2-cam end-to-end chạy qua `NATS` |
| **M2 (W3–4) — Improved SCT Engine (`E1–E2+CMC`)** | Cài đặt `C-BIoU` (đã vá cascade & size-ratio guard), scale-proportional `NSA Kalman`, `FPS-invariant`, `CMC` (VisDrone), `MOD Gate` + Unit Tests | **DONE** | `tests/unit`, `test_walking_skeleton.py` & `ruff` pass 100%; trên cached `B0` dets (`063a048ee68f033f`), **`E2+CMC`** đạt **`IDSW = 60` (`-74.8%` vs `B0` `238`, vượt ngưỡng `<= 190`)** & `AssA = 58.14%` (`+2.94%`), nhưng `IDF1 = 29.18%` chưa đạt `>= 35.47%` (`B0_internal = 27.88%` → `+1.29%` nội bộ) do `YOLO11s` COCO recall thấp & `72.7%` box `< 0.55` dưới ngưỡng Stage 2/4; đã ghi **Go/No-Go Diagnostic** trong `LESSONS.md` |
| **M3 (W5–7) — Lazy Re-ID & Central MTMC (`E3–E5`)** | Chuẩn hóa `Synthehicle`, `Lazy Quality Gate` (`512-dim f16`, `OnnxReIDEmbedder` `ResNet34-VeRi776`), `Quality Pooling`, `ST Graph`, `Qdrant` Online Associator, Constrained `HAC` + `k-Reciprocal` Offline, MTMC evaluator (NumPy/SciPy + `TrackEval`) | **DONE** | `tests/unit` (173 passed), `tests/integration` (3 passed) & `ruff` pass 100%; `E3–E5` cắt **`95.86%` Re-ID forward pass** (`68,130 → 2,819`) & **`87.8%` wire bytes** (`68.95 → 8.40 KB/s/cam`), `E4 Online Qdrant` đạt **`P95 = 6.03 ms` overall / `6.25 ms` `gallery >= 100`** (`<= 50 ms`); `E5` tăng **`+3.86` điểm `MTMC IDF1`** overall (`35.50% → 39.36%`, riêng `Town01-N-day` **`+8.35`** `37.26% → 45.61%`; `IDF1` chuẩn TrackEval, tính lại `2026-12-16`) — ghi **Go/No-Go Diagnostic** về `d_max_nominal_m=2.5m` trên `Town01-O-day` trong `LESSONS.md` |
| **M4 (W8–9) — Edge TRT & 4-Stream Batched Sim** | Export ONNX (`onnxslim`) + Python `trt.Builder` `FP16`/`INT8`/`INT8-mixed` (`TRT 10.16.1.11`, `sm_120`), `TrtDetector` + `TrtReIDEmbedder`, `FFmpegNVDEC*Source` (`8`-slot RTSP / `6`-slot Video pinned ring buffer + depth-2 burst queue), **1 Native WSL2 4-Stream Batched Worker** + Docker CPU Infra (`MediaMTX`, `NATS`, `Qdrant`, `central-mtmc`), Integration Tests & 15-min Live Soak | **DONE** | `tests/integration` (4/4 passed, 0 skipped); Live 15-min 4-stream soak (`M4_soak_15m.json`, `git_sha="aeb9382"`): **`29.50 FPS/stream`** (`>= 25.0`), Peak VRAM **`1,481.56 MiB`** (`< 6,656 MiB`), Wire **`8.30 KB/s/cam`** (`<= 10.0`), Central Keyframe **`P95 = 18.00 ms`** (`<= 50.0`), `rss_stable=true`, `tracks_stable=true`; `INT8`/`INT8-mixed` bị `CV_MODEL_004` từ chối & fallback về **`FP16`** |
| **M5 (W10–11) — Smart City Rules & Demo UI** | 4 Rule State Machines chống báo động giả (`ILLEGAL_PARKING`, `INTRUSION`, `LOITERING`, `ABANDONED_OBJECT`) + `DualRateMODDetector` + `SQLite WAL` + `WebhookDispatcher` (`HMAC-SHA256` & 3x retry) + `FastAPI` REST/WS + 2D Map UI / `Rerun.io` `.rrd` + regression & live E2E tests | **DONE** | `tests/unit` (**317 passed**), `tests/integration` (**5/5 passed, 0 skipped**), `ruff` pass 100%, CPU Docker non-root `appuser` (`999`) + `HEALTHCHECK` verified; `M5_rules_eval.json` (code `git_sha="fe321cf"`, doc commit follows): **`episode_false_alarm_reduction_pct = 100.0%`**, **`frame_false_alarm_reduction_pct = 100.0%`** (`>= 70%`), **`true_event_recall = 1.0`**, **`cross_cam_dedup_rate = 1.0`**, `DualRateMOD` **`906`** frames vs single-rate **`5`** (`>= 750`), `rule_eval` **`P95 = 0.2267 ms`** (`<= 5.0 ms`); `Town01-O-day` cached `YOLO11s`+SCT cắt **`95.73%` episode / `99.93%` frame** (`164 -> 7` `ILLEGAL_PARKING` alerts); `M5_town01_demo.rrd` (`RRF2`, `532,344` bytes, `400` frames @ `10.0 FPS`) |
| **M6 (`v2` Phase A) — Rust `PyO3` SCT, Tier-2 Verifier & `go2rtc` Live Stack** | Crate `crates/sct-rs` (`edge_mtmc_sct_rs` SciPy Crouse 2016 LSAP + `4x4` LU/SVD NSA Kalman + `PyRustSCTCore`), `EdgeCropBuffer` + `EdgeCropServer` lazy JPEG, `DecisionVerifier` (`gemini-decision-1` + `openai_compat` + `PRIVACY_MODE=strict`) + `apply_retroactive_merge` + `global_id.merged`, `go2rtc` same-origin proxy + Live Cameras UI + `ops/run_live_demo.sh` | **DONE** | `cargo test` (**18 passed**), `tests/unit` (**383 passed**), `tests/integration` (**6/6 passed, 0 skipped**), `ruff` pass 100%, Qdrant `[]`; `M6_rust_sct_bench.json` (`git_sha="0e7a063"`): `VisDrone` **`exact_id_match_rate = 1.0`**, **`max_abs_bbox_diff = 9.09e-13`**, **`HOTA/IDF1/IDSW` diff `0`**, **`28.90x`** SCT speedup (`537.92 → 15,548.03 FPS`), `Town01-O` `NVDEC+TRT FP16+Rust SCT` `B=1` `83.69 FPS` (`1,775.63 MiB` RAM) / `B=4` `35.48 FPS/stream` (`141.93` total, `1,948.91 MiB` RAM, VRAM-only ceiling `219` streams (ngoại suy từ VRAM, chưa chạy thử), `nvdec_fallback_cams=[]`) |
| **M7 (`v2` Phase B) — `$0/month` Cloudflare Cloud, `CloudSyncBridge` & `Grafana OTLP`** | `cloud/worker/` (`Workers + Static Assets + D1 + Vectorize` + R2/D1 fallback), Cloud UI (`index.html`, zero inline/eval/external literals), `central/{crop_client,cloud_sync,otlp_exporter}.py`, `ops/{deploy_cloudflare,run_cloud_tunnel}.sh`, Compose `cloudflared`, live deploy `edge-mtmc-cloud` | **DONE** | `cloud/worker`: **17/17 passed** (`10` unit + `7` Miniflare D1/R2) + `tsc` 0 errors; Python unit: **412 passed** (0 skipped); Integration E2E: **7/7 passed** (`test_m7_cloud_sync_e2e.py` Miniflare `wrangler dev --local` + NATS + Qdrant `[]` + OTLP); `ruff` clean; live `$0` deploy tại `https://edge-mtmc-cloud.khackho01125.workers.dev` (`edge-mtmc-db` + `edge-mtmc-reid` `512`-dim + HTTPS smoke & cleanup PASS) |
| **SDK M3b (`Retrofit`)** | Di trú tầng hạ tầng dùng chung & Rust `PyO3` core (`UnifiedTracker` + `VectorGallery` SIMD) sang [`cv-edge-sdk`](https://github.com/nkthienai-lucky/cv-edge-sdk) (`9ce48116`), xoá `crates/sct-rs/` (`edge_mtmc_sct_rs`) | **DONE** | `ruff check .` PASS, `uv lock --check` PASS (`123` pkgs), `pytest tests/unit -m "not gpu"` **411 passed** (incl. `test_rust_sct_parity.py` `6/6` qua `cv_edge_sdk_rs` + `lost_track_buffer=0`/`size_ratio_max=1.0`/`coasting_velocity_damping` parity), `0` matches `edge_mtmc_sct_rs`/`sct-rs`, Adversarial Audit clean |

---

## Benchmark Ledger (Đã ghi `B0` ở `M1`, `E1–E2+CMC` ở `M2`, `M-Base–E5` ở `M3`, `M4` TRT/NVDEC/Soak, & `M5` Anti-False-Alarm / MOD / Rerun)

> **Quy tắc ghi số liệu:** Tuyệt đối chỉ điền các con số đã được đo trực tiếp từ `TrackEval`, script benchmark trên máy hoặc log CI. Không điền ước lượng.

### 1. Single-Camera Tracking Ablation (`VisDrone-MOT` / `MOT17`)

| Cấu hình | Mô tả | HOTA | IDF1 | MOTA | IDSW | FPS | Ghi chú |
|---|---|---|---|---|---|---|---|
| `B0` | `YOLO11s` + Vanilla `ByteTrack` | `31.74%` | `33.47%` | `21.20%` | `238` | `108.90` | Cold end-to-end FPS (`975.24 tracker_fps` cached det); 6 mapped VisDrone classes, IoA>0.5 ignore-masked; Synthehicle deferred to M3 |
| `E1` | `B0` + `C-BIoU` | `28.48%` | `27.89%` | `17.32%` | `87` | `823.78` | `tracker_fps` (`cached det`, `063a048ee68f033f`); `ImprovedSCTTracker` (`β₁=0.50, β₂=0.85, size_ratio<=2.5`); `DetA 14.82%`, `AssA 55.42%`, `Frag 351` |
| `E2` | `E1` + `NSA Kalman` | `28.68%` | `27.86%` | `17.35%` | `88` | `825.22` | `tracker_fps` (`cached det`); `α∈[0.15, 4.0]`, coasting damping `η=0.5`; `DetA 14.97%`, `AssA 55.78%`, `Frag 345` |
| `E2+CMC` | `E2` + Sparse Optical Flow `CMC` | `29.58%` | `29.18%` | `17.74%` | `60` | `49.44` | **`tracker_fps` (`cached det, cold CMC`: `cmc_ms=52,952.1`, `sct_ms=4,609.7`)**; warm CMC `620.88 tracker_fps` (kết quả trùng 100%); `DetA 15.25%`, `AssA 58.14%`, `Frag 313`, `IDSW -74.8%` vs `B0` |

> **Đối chứng `B0_internal` & Kết luận Go/No-Go Diagnostic M2:**
> - **Control `B0_internal`** (`ImprovedSCTTracker` với `beta1=beta2=0.0`, `size_ratio_max=None`, `stage*=0.20`, `use_nsa_kalman=False`, `coasting_velocity_damping=1.0`, `use_cmc=False` trên cùng cache `063a048ee68f033f`): **`HOTA = 28.47%`**, **`DetA = 14.71%`**, **`AssA = 55.77%`**, **`IDF1 = 27.88%`**, **`MOTA = 17.23%`**, **`IDSW = 82`**, **`Frag = 289`**, **`tracker_fps = 942.59`**.
> - **Tại sao `B0` vs `B0_internal` lệch `IDF1` (`33.47%` vs `27.88%`):** `roboflow/trackers` (`B0`) cho phép `low_boxes` (`[0.15, 0.55)`) khớp cả `TENTATIVE` & `LOST` tracks (`27,774` eval dets, `344` IDs, `25,521` TP) và xuất raw detection box; trong khi `ImprovedSCTTracker` khóa Stage 2/Stage 4 chỉ dùng `high_dets >= 0.55` theo Spec §3.2 (`21,140` eval dets, `251` IDs, `19,969` TP) — do `72.7%` box `YOLO11s` trên `VisDrone` nằm dưới `0.55`, recall giảm làm `IDF1` nền tụt `-5.59%` nhưng cắt `-65.5% IDSW` (`238 → 82`).
> - **Đóng góp thuần của M2 (`B0_internal → E2+CMC`):** `HOTA +1.11%` (`28.47% → 29.58%`), `AssA +2.37%` (`55.77% → 58.14%`), `IDF1 +1.29%` (`27.88% → 29.18%`), `IDSW -26.8%` (`82 → 60`, và **`-74.8%` so với `B0` `238`**). Kết luận Go/No-Go chi tiết theo 7 sequence & sensitivity sweep xem tại [`LESSONS.md`](./LESSONS.md).
> - **Nguồn dữ liệu & Provenance:** JSON tham chiếu `B0` nằm ở repo chính (`eval/results/B0_visdrone_val_20261208T{025628Z,032947Z}.json`), `B0_internal` dùng inline control config trên cùng detection cache `063a048ee68f033f` (`B0_internal_visdrone_val_20261208T052932Z.json`), và các số đếm TrackEval (`TP`, `FP`, `IDR`, `eval dets`, `IDs`) lấy từ TrackEval output / `eval/tmp/` đi kèm các JSON đã lưu.

> **Ablation association vùng confidence thấp (`2026-12-16`, `git_sha="a93060e"`, `eval/results/sct_lowconf_loso_20261216T035505Z/summary.json`, CPU từ cache `063a048ee68f033f`; lệnh: `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m eval.run_sct_loso`):** nền `E2+CMC`, giữ `track_activation_threshold = 0.55`.
>
> | Cấu hình | HOTA | IDF1 | MOTA | IDSW |
> |---|---|---|---|---|
> | `E2+CMC` mặc định (`high 0.55`, LOST không vào low stage) | `29.58%` | `29.18%` | `17.74%` | `60` |
> | (a) `stage4_low_include_lost: true` | `30.77%` | `31.05%` | `19.19%` | `114` |
> | (b) `high_conf_det_threshold: 0.40` | `31.46%` | `32.66%` | `20.44%` | `169` |
> | (b) `high_conf_det_threshold: 0.35` | `32.19%` | `33.83%` | `21.04%` | `157` |
> | (a+b) `0.40` + LOST | `32.37%` | `34.18%` | `21.56%` | `239` |
> | (a+b) `0.35` + LOST | `32.92%` | `35.26%` | `21.97%` | `228` |
> | **Leave-one-sequence-out, chọn theo IDF1** | **`32.92%`** | **`35.26%`** | **`21.97%`** | **`228`** (vượt `190`) |
> | **Leave-one-sequence-out, chọn theo IDF1 với ngân sách `IDSW <= 190`** | **`32.38%`** | **`34.06%`** | **`21.11%`** | **`146`** |
>
> Sáu dòng cấu hình là số trên đủ 7 sequence (in-sample nếu chọn dòng tốt nhất); hai dòng LOSO chọn cấu hình cho mỗi sequence chỉ từ 6 sequence còn lại. Lưới `0.35/0.40` lấy từ các probe `2026-12-08` trên chính 7 sequence này, nên LOSO không khử được phần thiên lệch khi thiết kế lưới. Mục tiêu `IDF1 >= 35.47%` **vẫn chưa đạt**. **Chưa promote; cấu hình mặc định không đổi.**

### 2. Multi-Camera MTMC Ablation (`Synthehicle` `Town01-N-day` + `Town01-O-day` — 10 cams, 18,000 frames)

> Nền cố định chung: `YOLO11s` cached detections (`063a048ee68f033f`, lọc `VEHICLE_CANONICAL_CLS_IDS = {2,3,4,5}`) + `E2 ImprovedSCTTracker` (`use_cmc=false`, `frame_rate=10.0`) + `ResNet34-VeRi776` ONNX (`CUDAExecutionProvider`, `512-dim f16`, `to_rgb=false` ImageNet norm, `reid_cache_hit=True` cho `E3–E5`).

> **Định nghĩa metric:** Cột `MTMC IDF1` là `Identity` chuẩn (mọi cặp GT/pred có `IoU >= 0.5` trong frame, rồi một phép gán ID toàn cục), tính lại ngày `2026-12-16` ở `git_sha="488472a"` từ đúng detection + Re-ID cache cũ và khớp từng `IDTP/IDFP/IDFN` với `TrackEval Identity`. Các số `IDF1` công bố trước đó (`35.45 / 36.02 / 37.54 / 39.18 / Online 37.61`) ghép Hungarian theo frame trước khi đếm nên **không chuẩn**; `HOTA`, `MOTA`, `IDSW` không đổi. Trong cột IDSW, `x` (cross-camera) đếm theo thứ tự **tên camera** đã sắp xếp, không phải số lần chuyển camera theo thời gian, và đổi tên camera có thể làm `x` (cùng `MOTA`) thay đổi; chi tiết ở docstring `eval/mtmc_metrics.evaluate_mtmc`.

| Cấu hình | Mô tả | MTMC IDF1 | MTMC HOTA | MOTA | Global IDSW (`w/x`) | Re-ID Forward (`Skip %`) | Wire (`B/s/cam`) | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| `M-Base` | Every-frame Re-ID + Uniform Mean + Cosine Naive HAC | `35.50%` | `29.88%` | `46.18%` | `783` (`538/245`) | `68,130` (`0.00%`) | `70,609.5` (`68.95 KB/s`) | `Town01-N`: `37.26%`, `Town01-O`: `32.92%` |
| `E3` | `M-Base` + `LazyQualityGate` + Quality-Weighted Pooling | `36.11%` | `29.71%` | `46.17%` | `793` (`538/255`) | **`2,819` (`95.86%`)** | **`8,606.1` (`8.40 KB/s`)** | `Town01-N`: `37.51%`, `Town01-O`: `34.06%` |
| `E4` | `E3` + `SpatioTemporalGraph` (`tau_cluster=0.55`, `d_max=2.5m`) | `37.71%` | `31.04%` | `46.17%` | `796` (`538/258`) | `2,819` (`95.86%`) | `8,606.1` (`8.40 KB/s`) | `Town01-N`: **`43.60%`** (`+6.34`), `Town01-O`: `29.08%` |
| `E5` | `E4` + Masked $k$-Reciprocal Re-ranking (`k1=20, k2=6, λ=0.30`) + HAC | **`39.36%`** | **`32.13%`** | `46.17%` | `801` (`538/263`) | `2,819` (`95.86%`) | `8,606.1` (`8.40 KB/s`) | `Town01-N`: **`45.61%`** (**`+8.35`**), `Town01-O`: `30.20%` |
| `E4 Online` | `OnlineMTMCAssociator` + live Docker `Qdrant` (`127.0.0.1:6333`) | `37.76%` | `30.68%` | `46.17%` | `797` (`538/259`) | `2,819` (`95.86%`) | `8,606.1` (`8.40 KB/s`) | `Town01-N`: `40.99%`, `Town01-O`: `33.01%`; **Overall latency:** `P50=1.64 ms`, **`P95=6.03 ms`**, `P99=7.93 ms` (`n=2,819`); **`gallery>=100`:** `P50=1.68 ms`, **`P95=6.25 ms`**, `P99=9.02 ms` (`n=1,966`) |

> **Kết luận Go/No-Go Diagnostic M3 (`Synthehicle`):**
> - **Đạt vượt ngưỡng 2/3 KPI chính:** giảm **`95.86%`** số forward Re-ID (`>= 80%`), wire bandwidth **`8.40 KB/s/cam`** (`<= 10 KB/s`), và độ trễ Central Online `Qdrant` **`P95 = 6.03 ms` overall / `6.25 ms` `gallery >= 100`** (`<= 50 ms`).
> - **Tại sao `Δ MTMC IDF1` tổng thể là `+3.86` điểm (`35.50% → 39.36%`) thay vì `>= +4.0` dù `Town01-N-day` tăng `+8.35`:** Trên `Town01-O-day` (4 cam chồng lấn), kiểm định trực tiếp `34,251` frame GT đồng thời cho thấy khoảng cách chiếu điểm chân `bbox` 2D xuống mặt đất $Z=0$ giữa các góc máy cùng một chiếc xe dài ~4.5m có **median `2.01 m`, `P75 = 2.57 m`, `P90 = 3.20 m`** — tức **`28.3%` cặp GT thật vượt quá ngưỡng mặc định `d_max_nominal_m = 2.5 m`** (vốn vừa cho người đi bộ) và bị `Complete-Linkage HAC` chặn ghép (`Town01-O` tụt `34.06% → 29.08%`). Probe chẩn đoán với `d_max_nominal_m = 4.5 m / d_max_occluded_m = 6.5 m` nâng `E4`/`E5` lên **`IDF1 = 40.60%` / `40.60%` (`+5.11` điểm so với `M-Base`)** (`Town01-O`: `36.22%` / `33.26%`) — **số này được tune trên tập test, xem cảnh báo ngay dưới.** Ngoài ra `ResNet34-VeRi776` có domain gap CARLA (`cross-cam margin = +0.0256`, `top1 = 0.067` vs `same-cam margin = +0.1809`, `top1 = 0.760`). Chi tiết sweep `tau_cluster ∈ [0.35, 0.75]` xem tại [`LESSONS.md`](./LESSONS.md).
> - **CẢNH BÁO — tune trên tập test, không phải kết quả held-out:** `Town01-N-day` và `Town01-O-day` vừa là hai cảnh duy nhất được báo cáo, vừa là hai cảnh dùng để chọn tham số; không có split validation riêng.
>   - `d_max_nominal_m = 4.5 m / d_max_occluded_m = 6.5 m` được chọn **sau khi đo phân bố khoảng cách trên GT của chính `Town01-O-day`**. Đổi `2.5 → 4.5` không làm đổi một chữ số nào trên `Town01-N-day` (`IDTP/IDFP/IDFN/HOTA/IDSW` giống hệt ở cả `E4` và `E5`), nên phần tăng thêm **so với chính cấu hình đó ở `2.5 m`** (`E4 37.71% → 40.60%`, `E5 39.36% → 40.60%`) đến từ `Town01-O-day`, đúng cảnh đã dùng để chọn. Khoảng `+5.11` điểm so với `M-Base` thì **không** chỉ đến từ cảnh này: theo từng cảnh so với `M-Base`, `E5@4.5` là `N +8.35` / `O +0.34` và `E4@4.5` là `N +6.34` / `O +3.30`. **Không được trích `40.60%` như kết quả đạt KPI `+4.0`.** Kết quả ở cấu hình mặc định là `39.36%` (`+3.86`).
>   - `tau_cluster` cũng được quét trên chính hai cảnh này (`E5`: `39.31 / 39.36 / 39.36 / 38.89 / 38.25%` cho `0.35 … 0.75`); giá trị tốt nhất của sweep là số in-sample.
>   - Trên đĩa hiện không có cảnh Synthehicle nào khác, nên **chưa có đánh giá held-out**.
> - **Nguồn dữ liệu & Provenance:** `eval/results/M_Base_synthehicle_20261208T101700Z.json`, `eval/results/E3_lazy_reid_synthehicle_20261208T101749Z.json`, `eval/results/E4_st_graph_synthehicle_20261208T101841Z.json`, `eval/results/E5_rerank_hac_synthehicle_20261208T101933Z.json` (`git_sha="2c7b8ab"` trước bước đồng bộ doc), và `eval/results/E4_st_graph_synthehicle_online_20261208T111213Z.json` (`git_sha="bab8d16"` sau khi chuẩn hóa timestamp online replay; các commit sau đó chỉ vá concurrency/DDL timeout & docs). `IDF1` chuẩn lấy từ lần chạy lại trên CPU ngày `2026-12-16`: `eval/results/M_Base_synthehicle_20261216T033959Z.json`, `E3_lazy_reid_synthehicle_20261216T033738Z.json`, `E4_st_graph_synthehicle_20261216T034146Z.json`, `E5_rerank_hac_synthehicle_20261216T034315Z.json` (`git_sha="488472a"`) và `E4_st_graph_synthehicle_online_20261216T040434Z.json` (`git_sha="a93060e"`, Qdrant `v1.13.4`; độ trễ trong bảng vẫn là lần đo `2026-12-08`). Đối chứng: chạy evaluator cũ ở `52b21e4` trên cùng cache ra lại đúng các `IDF1` cũ (`eval/results/idf1_fix_control_52b21e4/`). Lệnh: `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/<config>.yaml`.

### 3. Edge Quantization & System Efficiency (`RTX 5060 8GB` Simulation)

> Nguồn dữ liệu: `eval/results/M4_precision.json` (`git_sha="aeb9382"`; `nvdec_fallback_cams=[]` ở cả 4 cấu hình `B=4` offline trên `Synthehicle Town01-O-day`, 7,200 frames) & `eval/results/M4_soak_15m.json` (`git_sha="aeb9382"`, 15-min live 4-stream RTSP soak).

| Runtime / Precision | Số luồng đồng thời | Edge FPS / Stream | Peak VRAM (MiB) | Bandwidth / Cam (KB/s) | Δ HOTA / IDF1 vs FP32 | Ghi chú |
|---|---|---|---|---|---|---|
| PyTorch `FP32` (Every-frame Re-ID) | `4` (`B=4` offline) | `14.79` (`59.15` total) | `1,999.56` (`+844.0` delta) | `62.93` (`24,779` Re-ID) | `0.00% / 0.00%` (Ref) | **VisDrone SCT:** `HOTA=28.54%`, `IDF1=27.57%`; **Synthehicle `Town01-O`:** `HOTA=30.84%`, `IDF1=38.41%`, `MOTA=41.45%` |
| **TRT `FP16` (Lazy Re-ID, Offline `B=4`)** | `4` (`B=4` offline) | `23.97` (`95.87` total) | `1,451.56` (`+252.0` delta) | `8.23` (`1,192` Re-ID, `95.29%` skip) | VisDrone **`+0.83% / +1.28%`**; `Town01-O` `-1.59% / -2.08%` | **Mục tiêu chính (Promoted):** VisDrone `HOTA=29.37%`, `IDF1=28.85%`; `Town01-O` `HOTA=29.25%`, `IDF1=36.33%`, `MOTA=42.25%`; Re-ID cosine parity `min=0.999770, mean=0.999926` (`>=0.995`) |
| **TRT `FP16` (15-min Live RTSP Soak)** | `4` (Live `MediaMTX` + `NATS` + `Qdrant`) | **`29.50`** (`>= 25.0` PASS) | **`1,481.56`** (`< 6,656` PASS) | **`8.30`** (`<= 10.0` PASS) | — (Live soak) | `configs/edge/sim_4cam_trt_fp16.yaml`: Central Keyframe **`P95 = 18.00 ms`** (`delta = 13,196`), `central_rss_mb: 150.84 -> 213.05 MiB` (`+11.01%` 2nd-half, `rss_stable=true`), `tracks_stable=true` (`22` active / `321` gallery) |
| TensorRT `INT8` (PTQ Calibrated, 500 imgs) | `4` (`B=4` offline) | `27.14` (`108.58` total) | `1,471.56` (`+270.0` delta) | `0.23` (under-detect) | VisDrone **`-16.71% / -20.78%`**; `Town01-O` `-27.80% / -36.73%` | **REJECTED (`CV_MODEL_004`):** VisDrone `HOTA=11.83%` (`ΔHOTA=0.1671 > 0.015`) -> fallback về `FP16` |
| TensorRT `INT8-Mixed` (FP32 `/model.23` head) | `4` (`B=4` offline) | `26.65` (`106.61` total) | `1,471.56` (`+270.0` delta) | `0.26` (under-detect) | VisDrone **`-12.65% / -15.92%`**; `Town01-O` `-27.78% / -36.61%` | **REJECTED (`CV_MODEL_004`):** VisDrone `HOTA=15.89%` (`ΔHOTA=0.1265 > 0.015`) -> fallback về `FP16` |

> **Các số `Synthehicle Town01-O` trong bảng này chạy với `d_max_nominal_m = 4.5 m / d_max_occluded_m = 6.5 m`** (ghi đè trong `eval/bench_edge.py`), tức giá trị đã tune trên GT của chính `Town01-O-day`. Dùng để so các precision với nhau, không dùng làm độ chính xác MTMC held-out.

> **`IDF1` của `Town01-O` trong bảng này** đã tính lại bằng định nghĩa chuẩn ngày `2026-12-16` từ cache cũ (`eval/results/idf1_fix_m4/`, `git_sha="a93060e"`; `HOTA/MOTA/IDSW` khớp từng chữ số với JSON `aeb9382`). Giá trị cũ: `38.22 / 36.05 / 1.69 / 1.80%` (FP32 / FP16 / INT8 / INT8-Mixed), giá trị chuẩn: `38.41 / 36.33 / 1.69 / 1.80%`.

### 4. Python CPU vs Python GPU (`NVDEC` + GPU Preprocess + TRT `FP16`) vs `v2` Rust (`PyO3` SCT)

> Nguồn dữ liệu: `eval/results/M4_pipeline.json` (`git_sha="aeb9382"`; `nvdec_fallback_cams=[]` ở cả `B=1` 1,800 frames & `B=4` 7,200 frames) và `eval/results/M6_rust_sct_bench.json` (`git_sha="0e7a063"`; `nvdec_fallback_cams=[]` ở cả `B=1` & `B=4`).

| Pipeline Variant | Decode → Preprocess | Inference + Tracking | Latency / Frame (ms) | VRAM-only stream ceiling (`< 6.5 GiB`, ngoại suy) | Peak RAM (MiB) |
|---|---|---|---|---|---|
| Python `OpenCV CPU` + PyTorch `FP32` *(Baseline `B=1`)* | `2.05 ms` (`P50=1.87, P95=2.71`) + `0.00` | `18.12 ms` (`P50=16.80, P95=25.23`) | **`20.17 ms`** (`P50=18.77, P95=27.37`, `49.52 FPS`) | `67` (`78.67 MiB/stream`, `1,407.56 MiB` VRAM) | `1,927.40` |
| Python `OpenCV CPU` + PyTorch `FP32` *(Baseline `B=4`)* | `8.84 ms` (`P50=8.75, P95=10.21`) + `0.00` | `31.79 ms` (`P50=32.95, P95=40.17`) | **`40.62 ms/batch`** (`P50=41.47, P95=50.10`, `24.60 FPS/stream`, `98.40` total) | `67` (`78.67 MiB/stream`, `1,643.56 MiB` VRAM) | `2,439.04` |
| **Python `FFmpeg NVDEC` + GPU Preprocess + TRT `FP16` *(v1 Target `B=1`)*** | `2.09 ms` + `2.60 ms` (`P95=2.51 / 3.30`) | `6.50 ms` (`P50=6.21, P95=8.19`) | **`11.19 ms`** (`P50=10.56, P95=13.41`, **`88.90 FPS`**) | **`216`** (`24.00 MiB/stream`, `1,475.56 MiB` VRAM) | `2,771.16` |
| **Python `FFmpeg NVDEC` + GPU Preprocess + TRT `FP16` *(v1 Target `B=4`)*** | `16.23 ms` + `7.36 ms` (`P95=19.04 / 8.94`) | `13.20 ms` (`P50=12.94, P95=16.22`) | **`36.79 ms/batch`** (`P50=35.99, P95=41.88`, **`27.11 FPS/stream`**, `108.44` total) | **`216`** (`24.00 MiB/stream`, `1,547.56 MiB` VRAM) | `2,940.36` |
| **`FFmpeg NVDEC` + GPU Preprocess + TRT `FP16` + Rust `PyO3` SCT *(M6 `B=1`)*** | `1.64 ms` + `2.34 ms` (`P95=1.82 / 2.98`) | `7.92 ms` (`P50=5.31, P95=12.65`) | **`11.90 ms`** (`P50=9.11, P95=16.68`, **`83.69 FPS`**) | **`219`** (`24.00 MiB/stream`, `1,409.56 MiB` VRAM) | `1,775.63` |
| **`FFmpeg NVDEC` + GPU Preprocess + TRT `FP16` + Rust `PyO3` SCT *(M6 `B=4`)*** | `12.68 ms` + `6.83 ms` (`P95=14.89 / 8.08`) | `8.58 ms` (`P50=8.36, P95=12.92`) | **`28.09 ms/batch`** (`P50=27.53, P95=32.46`, **`35.48 FPS/stream`**, **`141.93`** total) | **`219`** (`24.00 MiB/stream`, `1,481.56 MiB` VRAM) | **`1,948.91`** |

> **Cột "VRAM-only stream ceiling" không phải số luồng đã chạy được.** Nó chỉ lấy chênh lệch VRAM giữa `B=1` và `B=4` rồi ngoại suy tới ngân sách `6,656 MiB` (`eval/bench_edge.py::estimate_max_streams_under_budget`); không tính compute, NVDEC, CPU hay FPS/luồng. Throughput đo được ở `B=4` offline là `108.44` FPS tổng (`aeb9382`) và `141.93` FPS tổng với Rust SCT (`0e7a063`), thấp hơn nhiều so với mức cần để phục vụ `216–219` luồng real-time. Số luồng đồng thời lớn nhất đã đo trong bảng là `4`.

> **Nguồn dữ liệu & Provenance M4:** `eval/results/M4_precision.json` (`M4_precision_20261209T023903Z.json`), `eval/results/M4_pipeline.json` (`M4_pipeline_20261209T024244Z.json`), và `eval/results/M4_soak_15m.json` (`M4_soak_15m_20261209T030234Z.json`), tất cả chạy trên `git_sha="aeb9382"` với `TRT 10.16.1.11` (`sm_120`), `torch 2.11.0+cu128`, `ort 1.26.0`, và `models/{yolo11s_fp16_b4,yolo11s_int8_b4,yolo11s_int8_mixed_b4,resnet34_veri776_fp16}.engine`.

#### Live soak A/B: tracker `python` vs `rust` (`2026-12-16`, `git_sha="aff52d5"`)

> Hai lượt 15 phút chạy tuần tự trên cùng commit, cùng máy (`RTX 5060`, WSL2), 4 luồng RTSP phát ở 30 FPS, `NATS` + `Qdrant v1.20.3` mới cho từng lượt, Central native trên CPU. Chỉ khác `worker.tracker_backend` (đặt tường minh). Backend được xác nhận bằng log worker và bằng đếm mọi lần gọi `tracker.update()` (`104,944` lần `python`; `105,297` lần `rust`). Số liệu edge lấy sau 20 s warmup.
>
> | Chỉ số | `python` | `rust` |
> |---|---|---|
> | FPS/luồng, trung bình ± sd giữa các mẫu 10 s (`n=89`) | `29.70 ± 0.37` | `29.88 ± 0.33` |
> | `tracker.update()` P50 / P95 / P99 | `1.22 / 2.06 / 2.63 ms` | `0.12 / 0.26 / 0.39 ms` |
> | Edge batch P50 / P95 / P99 | `14.16 / 22.57 / 29.01 ms` | `10.82 / 17.19 / 22.73 ms` |
> | Số frame / số batch | `102,949 / 53,286` | `103,265 / 63,018` |
> | CPU của tiến trình edge (100% = 1 core, không gồm ffmpeg) | `130.4%` | `120.1%` |
> | Peak VRAM (toàn GPU) | `1,501.6 MiB` | `1,501.6 MiB` |
> | Central keyframe P50 / P95 / P99 (nội suy từ histogram) | `0.9 / 7.9 / 12.6 ms` | `0.9 / 7.4 / 9.9 ms` |
>
> **Cách đọc:**
> - **FPS: chênh lệch nằm trong nhiễu.** Nguồn bị giới hạn ở 30 FPS và cả hai lượt đều chạm trần, nên không có cơ sở nói Rust tăng FPS end-to-end.
> - Chi phí riêng của tracker giảm rõ (P50 `1.22 -> 0.12 ms`).
> - Latency theo batch **không so trực tiếp 1:1**: lượt `rust` chia cùng số frame thành nhiều batch nhỏ hơn. Tổng thời gian batch chia cho số frame là `7.71 ms` (`python`) và `6.96 ms` (`rust`).
> - CPU thấp hơn khoảng 10 điểm phần trăm, nhưng mỗi nhánh chỉ có **một lượt**, không có lượt A/A để đo nhiễu giữa các lượt.
> - Latency Central **không dùng để kết luận**: ở cả hai lượt, request tới `Qdrant` timeout nhiều lần và Central rơi về in-memory fallback (`39` / `48` dòng log lỗi). Cũng không so với `P95 = 18.00 ms` của soak `aeb9382`.
>
> Artifact (thư mục `eval/results/` bị gitignore, chỉ có trên máy đo): `eval/results/phase_b_soak_ab_aff52d5/` gồm `soak_{python,rust}.json`, `soak_{python,rust}_edge_timing.json`, log edge/Central và hai script đã dùng (`run_arm.sh`, `soak_launch.py`).

### 5. Smart City Rules, Anti-False-Alarm & Dual-Rate MOD (`M5`)

> Nguồn dữ liệu: `eval/results/M5_rules_eval.json` (code `git_sha="fe321cf"`, doc/artifact sync commit follows; `configs/rules/synthehicle_town01_rules.yaml`, `data/prepared/synthehicle/Town01-O-day`) & `eval/results/M5_town01_demo.rrd` (`RRF2`, `532,344` bytes, `400` frames @ `10.0 FPS`, `2` alerts emitted, `0` non-finite rows filtered out of `57,539`).

| Hạng mục / Quy tắc | Baseline ngây thơ (Naive per-frame) | `RuleEngine` / `DualRateMOD` | Giảm FA (Episode / Frame) | Recall / Dedup / Độ trễ | Ghi chú |
|---|---|---|---|---|---|
| **Controlled 4-Rule Suite (Tổng 18 kịch bản)** | `13` episodes / `1,248` frames | **`0` FA episodes / `0` FA frames** | **`100.0%` / `100.0%`** (`>= 70.0%` PASS) | Recall **`1.0`** (`5/5`); Cross-cam dedup **`1.0`** (`5/5`) | `count=2,327`, `P50=0.0309 ms`, `P95=0.0513 ms`, `mean=0.0331 ms`, `max=0.1426 ms` |
| — `ILLEGAL_PARKING` (`no_parking`) | `4` ep / `906` fr | `0` ep / `0` fr | `100.0%` / `100.0%` | `1/1` true event (dual-cam `C01+C03` dedup) | Chặn drive-through, kẹt xe 2+ xe dừng, flicker, slow-creep drift >2m (`0.012 m/fr`) |
| — `INTRUSION` (`restricted_zone` + `virtual_fence`) | `3` ep / `7` fr | `0` ep / `0` fr | `100.0%` / `100.0%` | `2/2` true events (dual-cam `C01+C04`, `C02+C03`) | Chặn glitch <10fr, sai chiều `right_to_left`, bounce <1.5s |
| — `LOITERING` (`sensitive_zone`) | `2` ep / `160` fr | `0` ep / `0` fr | `100.0%` / `100.0%` | `1/1` true event (dual-cam `C01+C02`, gap `3.0s <= 5.0s`) | Chặn đi ngang 10s & 2 lượt cách nhau 8s (`>5s` reset) |
| — `ABANDONED_OBJECT` (`abandon_zone` + `DualRateMOD`) | `4` ep / `175` fr | `0` ep / `0` fr | `100.0%` / `100.0%` | `1/1` true event (dual-cam `C01+C02`, `52` naive fr / `2` ep) | Chặn owner gần, prop không owner, quay lại <20s, ghost hole (`0/90` FA vs slow-bg baseline trên nền textured) |
| **`DualRateMOD` Retention (`1,000` fr @ `30 FPS`)** | Single-rate (`α=0.05`): **`5`** frames | `DualRateMOD`: **`906`** frames (`910` static) | `ghost FA = 0` vs `90` naive | **`906 >= 750`** PASS | Giữ vật bỏ quên >30s sau khi owner rời đi |
| **`Town01-O-day` Cached `YOLO11s` + SCT (`7,200` cam-fr)** | `164` episodes / `10,587` frame hits | **`7`** alerts (`ILLEGAL_PARKING: 7`) | **`95.73%` ep / `99.93%` fr** suppression | `count=7,200`, `P50=0.1146 ms`, **`P95=0.2448 ms`**, `mean=0.1242 ms`, `max=0.5411 ms` | `det_063a048ee68f033f`, `28,413` obs, `10.0 FPS` |
| **`Town01-O-day` GT Replay (`57,539` rows)** | `161` episodes / `25,098` frame hits | **`24`** alerts (`ILLEGAL_PARKING: 24`) | **`85.09%` ep / `99.9%` fr** suppression | — | Không bịa chỉ số event GT ngoài hộp/ID có sẵn |
| **Tổng hợp độ trễ `RuleEngine` (`--strict-gate`)** | — | `All 6/6 Strict Gates PASSED` | — | `count=9,527`, `P50=0.09 ms`, **`P95=0.2267 ms`**, `mean=0.102 ms` (`<= 5.0 ms`) | `max = 0.5411 ms` |

### 6. Rust `PyO3` SCT, Tier-2 Verifier & Live Video Stack (`M6`)

> Nguồn dữ liệu: `eval/results/M6_rust_sct_bench.json` (code `git_sha="0e7a063"`, doc/lock sync commit follows; `configs/trackers/e2_cmc_visdrone.yaml` với cache `063a048ee68f033f` + `cmc_cache_key: 24115c1c5f4013bb`, và `Synthehicle Town01-O-day` `B=1` 1,800 frames / `B=4` 7,200 frames).

| Hạng mục (`M6`) | Kết quả đo được | Ngưỡng / Tiêu chí | Ghi chú & Provenance |
|---|---|---|---|
| **VisDrone2019-MOT-val SCT Parity (`2,846` frames)** | `exact_id_match_rate = 1.0`, `closed_event_match_rate = 1.0`, **`max_abs_bbox_diff = 9.09e-13`** | `== 1.0`, `<= 1e-6` PASS | Port Crouse (2016) LSAP + `4x4` LU/SVD NSA Kalman + `-0.0` norm trong `crates/sct-rs` |
| **VisDrone `TrackEval` (`E2+CMC` Python vs Rust)** | `HOTA = 29.58%` (`0.295783`), `IDF1 = 29.18%` (`0.291768`), `MOTA = 17.74%`, `IDSW = 60`, `Frag = 313` | `hota_diff = 0.0`, `idf1_diff = 0.0`, `idsw_diff = 0` PASS | Khớp từng chữ số với M2 `E2+CMC` trên cả 7 sequences |
| **Pure SCT-Only Speed (`VisDrone` 2,846 frames)** | Python: `537.92 FPS` (`5,290.77 ms`) → **Rust `PyO3`: `15,548.03 FPS` (`183.05 ms`)** | **`28.90x` speedup** (`198–1,577` → `7,953–25,928 FPS` tùy seq) | `PyRustSCTCore` 1 FFI call/frame |
| **Rust Crate & Python Unit Suite** | `cargo test`: **18 passed**; `pytest tests/unit`: **383 passed** (0 skipped); `ruff check .` clean | 100% PASS, 0 skipped | Wheel `edge_mtmc_sct_rs` thuần Rust (`pyo3 0.28` + `numpy 0.28`, zero `openssl-sys`) |
| **Live V2 E2E (`test_m6_v2_e2e.py`) & Suite** | **`6/6` integration tests PASSED (0 skipped)**, Qdrant collections `[]` | `6/6` PASS, clean teardown | `EdgeWorker(backend="rust", crop_http_port=0)` → `EdgeCropServer` lazy JPEG → NATS → Qdrant → `DecisionVerifier` (suppress `noul=0.12` -> `FALSE_POSITIVE` & tie-break `same_entity=0.91` -> `apply_retroactive_merge` -> `WS global_id.merged`) + `/api/v1/ui/config` + `/go2rtc` proxy |

### 7. `$0/month` Cloudflare Control Plane, `CloudSyncBridge`, `Grafana OTLP` & Tunnel (`M7`)

| Hạng mục (`M7`) | Kết quả đo được | Ngưỡng / Tiêu chí | Ghi chú & Provenance |
|---|---|---|---|
| **Cloudflare Worker + D1/Vectorize (`cloud/worker/`)** | Vitest + Miniflare D1/R2: **17 passed** (`10` unit + `7` integration), `tsc --noEmit` 0 err, `wrangler deploy --dry-run` `72.35 KiB` (`16.31 KiB` gzip) | 100% PASS | Raw-bytes HMAC `±300s`, Bearer `CLOUD_PUBLIC_READ=false` fail-closed + `PATCH` auth, D1 `LIMIT`/100-param guards, Vectorize -> D1 `emb_f16_b64` fallback, R2 `501 CV_CLOUD_R2_DISABLED` fallback -> `evidence_blobs`, Vectorize-first cron prune |
| **Cloud UI XSS & Air-Gap Suite (`test_cloud_ui.py`)** | **`5/5` passed** (`0` skipped), `node --check` valid, zero `https?://` literals, zero `.innerHTML`/`eval`/`on*=` | 100% PASS | `cloud/worker/public/{_redirects,_headers,index.html}` (CSP `sandbox`, `Blob` ObjectURL + `revokeObjectURL`, `{tracklet_uid}` server-side Re-ID lookup) |
| **Central Sync, OTLP & Ops Suites** | `pytest tests/unit`: **412 passed** (`0` skipped); `ruff check .` clean; `docker compose --profile central --profile live --profile cloud config --quiet` PASS | 100% PASS, 0 skipped | `CloudSyncBridge` (`deque(maxlen=512)`, lock-free `TrackStore` seams, `?redact=1`), `GrafanaOtlpExporter` (Protobuf-JSON decimal `asInt`/`timeUnixNano`), `_BASIC_RE` log scrub, `ops/{deploy_cloudflare,run_cloud_tunnel}.sh` |
| **Live Miniflare E2E (`test_m7_cloud_sync_e2e.py`) & Suite** | **`7/7` integration tests PASSED (0 skipped)**, `test_m7_cloud_sync_e2e.py` `66.95s`, Qdrant `[]` | `7/7` PASS, clean teardown | `EdgeWorker` (Rust SCT) + `EdgeCropServer` → NATS → Qdrant → Central `CloudSyncBridge` + `GrafanaOtlpExporter` ↔ `wrangler dev --local` + local OTLP receiver |
| **Live `$0/month` Cloudflare Deployment** | Live URL **`https://edge-mtmc-cloud.khackho01125.workers.dev`** (`edge-mtmc-db` APAC `0001_init.sql` ✅, `edge-mtmc-reid` `512`-dim cosine + 4 metadata indexes, `r2_enabled=false`, `vectorize_enabled=true`, `cloud_public_read=false`) | HTTP 200 live smoke + clean D1/Vectorize cleanup | `./ops/deploy_cloudflare.sh --deploy` (secrets via stdin only; smoke data deleted from live D1 & Vectorize; zero unrelated resources touched) |

### 8. SDK M3b Retrofit — Di trú Hạ tầng & Rust Core sang `cv-edge-sdk` (`9ce48116`)

| Hạng mục di trú & kiểm chứng | Trước retrofit (`M7`) | Sau retrofit (`M3b`) | Artifact / Ghi chú |
|---|---|---|---|
| **Pin SDK & Xoá Crate cục bộ** | Local workspace `crates/sct-rs/` (`edge_mtmc_sct_rs`) | Pin `cv-edge-sdk` @ `9ce48116d0944df39d9010848c83484178b58256`; xoá hoàn toàn `crates/sct-rs/` | `pyproject.toml`, `uv.lock` (`123` pkgs), `.github/workflows/ci.yml`, `.github/dependabot.yml`, `ops/Dockerfile.central`; `0` matches `edge_mtmc_sct_rs`/`sct-rs` |
| **Modules di trú sang SDK** | 11 module hạ tầng cục bộ | Uỷ quyền cho `cv_edge_sdk` (`errors`, `logging`, `trt_runtime` lazy `sha256_file`/`sidecar_meta_path`/`get_trt_logger`, `WarmDatabase` `SQLiteWalConnection` + `DEFERRED`, `QualityWeightedPooler`, `LazyQualityGate` helpers, `CameraProjector`, `InMemoryVectorGallery` `VectorGallery` SIMD, `cbiou`, `kalman`, `ImprovedSCTTracker` `UnifiedTracker.p1_cmc_preset`) | Giữ nguyên nghiệp vụ P1 (`edge/ingest.py`, `tracking/sct/cmc.py`, `analytics/`, `central/` HTTP/NATS/Verifier/CloudSync, `cloud/worker/`) |
| **Unit Suite & Rust Parity** | `412` unit passed | **`411` unit passed** (`ruff check .` PASS, `uv lock --check` PASS) | Chuyển parity suite sang `cv_edge_sdk_rs` (`test_rust_sct_parity.py`: `6/6` passed gồm `lost_track_buffer=0`, `size_ratio_max=1.0`, `coasting_velocity_damping`) |

---

## Phần cứng & Toolchain phát triển đã xác nhận (`2026-12-07`)

| Thành phần | Giá trị quan sát được |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, driver `610.62`) |
| **CPU / RAM** | `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz` (16 threads), `23 GiB` RAM (`~16 GiB` available) |
| **Rust / Go / Python** | `rustc 1.100.0`, `cargo 1.100.0`, `go 1.26.8`, **`uv` pinning `Python 3.12.16`** *(host mặc định `3.14.4`)* |
| **Media / Tunnel / Docker** | `ffmpeg 8.0.1` (`cuda`/`vulkan` hwaccels), `cloudflared`, `docker` (`runc`-only runtime; thiếu `nvcc`/`trtexec`/`gstreamer`/`sudo`) |
