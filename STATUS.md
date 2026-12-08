# STATUS — edge-mtmc-tracker

Cập nhật lần cuối: `2026-12-08`

## Trạng thái hiện tại: `M3 — Lazy Quality-Aware Re-ID & Central MTMC (E3–E5) Complete (Go/No-Go Diagnostic Recorded)`

Dự án đã hoàn tất **M0**, **M1 (Env, Baseline `B0` trên `VisDrone2019-MOT-val` & 2-cam Walking Skeleton)**, **M2 (Lõi SCT `C-BIoU`, scale-proportional `NSA Kalman`, `SparseOpticalFlowCMC`, `MOG2MotionGate`, `ImprovedSCTTracker`, factory `create_tracker()`, và Ablation `B0_internal → E1 → E2 → E2+CMC`)**, và **M3 (Chuẩn hóa `Synthehicle` `Town01-N-day`/`Town01-O-day`, `LazyQualityGate`, `OnnxReIDEmbedder`/`TorchReIDEmbedder` `ResNet34-VeRi776`, `QualityWeightedPooler`, `SpatioTemporalGraph`, `QdrantVectorGallery`, `OnlineMTMCAssociator`, `OfflineMTMCAssociator` $k$-Reciprocal + Constrained HAC, và Ablation `M-Base → E5` + Online `Qdrant` Latency)**. Các pha `M4–M5` tiếp theo đang chờ triển khai theo khung *Benchmark Ledger* bên dưới.

---

## Tiến độ các Milestone

| Milestone | Phạm vi chính | Trạng thái | Tiêu chí hoàn thành |
|---|---|---|---|
| **M0 — Research & Architecture Docs** | Khởi tạo workspace `AI-Engineer-CV`, repo `edge-mtmc-tracker`, `LESSONS.md`, bộ docs `01–11` + `ADR-001..005` & đồng bộ v1/v2 | **DONE** | Spec toán học, ma trận tech stack v1/v2, hợp đồng `NATS`/`Qdrant`, chuẩn lỗi/log & runbooks đồng bộ |
| **M1 (W1–2) — Env, `B0` & Walking Skeleton** | `uv` ghim `Python 3.12` (RTX 5060 `sm_120`), chuẩn hóa `VisDrone-MOT` (`Synthehicle` lùi sang M3), tích hợp `TrackEval` (NumPy 2 shim), chạy `B0` + **2-cam Walking Skeleton** (`MediaMTX → Native WSL2 Worker → NATS → FastAPI`) | **DONE** | Có số đo `B0` tái lập được (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS`) và luồng 2-cam end-to-end chạy qua `NATS` |
| **M2 (W3–4) — Improved SCT Engine (`E1–E2+CMC`)** | Cài đặt `C-BIoU` (đã vá cascade & size-ratio guard), scale-proportional `NSA Kalman`, `FPS-invariant`, `CMC` (VisDrone), `MOD Gate` + Unit Tests | **DONE** | `tests/unit`, `test_walking_skeleton.py` & `ruff` pass 100%; trên cached `B0` dets (`063a048ee68f033f`), **`E2+CMC`** đạt **`IDSW = 60` (`-74.8%` vs `B0` `238`, vượt ngưỡng `<= 190`)** & `AssA = 58.14%` (`+2.94%`), nhưng `IDF1 = 29.18%` chưa đạt `>= 35.47%` (`B0_internal = 27.88%` → `+1.29%` nội bộ) do `YOLO11s` COCO recall thấp & `72.7%` box `< 0.55` dưới ngưỡng Stage 2/4; đã ghi **Go/No-Go Diagnostic** trong `LESSONS.md` |
| **M3 (W5–7) — Lazy Re-ID & Central MTMC (`E3–E5`)** | Chuẩn hóa `Synthehicle`, `Lazy Quality Gate` (`512-dim f16`, `OnnxReIDEmbedder` `ResNet34-VeRi776`), `Quality Pooling`, `ST Graph`, `Qdrant` Online Associator, Constrained `HAC` + `k-Reciprocal` Offline, MTMC evaluator (NumPy/SciPy + `TrackEval`) | **DONE** | `tests/unit` (173 passed), `tests/integration` (3 passed) & `ruff` pass 100%; `E3–E5` cắt **`95.86%` Re-ID forward pass** (`68,130 → 2,819`) & **`87.8%` wire bytes** (`68.95 → 8.40 KB/s/cam`), `E4 Online Qdrant` đạt **`P95 = 6.03 ms` overall / `6.25 ms` `gallery >= 100`** (`<= 50 ms`); `E5` tăng **`+3.73% MTMC IDF1`** overall (`35.45% → 39.18%`, riêng `Town01-N-day` **`+8.20%`** `37.26% → 45.46%`) — ghi **Go/No-Go Diagnostic** về `d_max_nominal_m=2.5m` trên `Town01-O-day` trong `LESSONS.md` (probe `4.5m` đạt **`+5.00%`**, `40.45%`) |
| **M4 (W8–9) — Edge TRT & 4-Stream Batched Sim** | Export ONNX (`onnxslim`) + Python `trt.Builder` `FP16` (tùy chọn mixed `INT8`), **1 Native WSL2 4-Stream Batched Worker** + Docker CPU Infra (`MediaMTX`, `NATS`, `Qdrant`, `Central`), Integration Tests & soak test 30 phút | Pending | `tests/integration` pass; chạy 4 luồng `>= 25 FPS/stream`, Peak VRAM `< 6.5 GiB` (`< 6,656 MiB`), băng thông `<= 10 KB/s/cam` |
| **M5 (W10–11) — Smart City Rules & Demo UI** | 4 Rule State Machines chống báo động giả (Illegal Parking, Intrusion, Loitering, MOD Abandoned) + `FastAPI` REST/WS + 2D Map / `Rerun.io` `.rrd` + regression tests | Pending | Giảm `>= 70%` false alarm so với rule theo frame; demo end-to-end đa luồng + báo cáo hoàn chỉnh |
| **v2 (Post-M5, Optional)** | `edge-rs` Rust / `PyO3` hot-path, `Axum`, `iceoryx2`/`Zenoh` `CUDA IPC`, `$0` Cloudflare (`Workers/D1/R2/Vectorize`), `go2rtc`, Tier-2 `gemini-decision-1` | Backlog | Triển khai tách biệt sau khi v1 hoàn tất và đạt mọi KPI `M1–M5` |

---

## Benchmark Ledger (Đã ghi `B0` ở `M1`, `E1–E2+CMC` ở `M2` & `M-Base–E5` ở `M3` — `M4–M5` chưa chạy)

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

### 2. Multi-Camera MTMC Ablation (`Synthehicle` `Town01-N-day` + `Town01-O-day` — 10 cams, 18,000 frames)

> Nền cố định chung: `YOLO11s` cached detections (`063a048ee68f033f`, lọc `VEHICLE_CANONICAL_CLS_IDS = {2,3,4,5}`) + `E2 ImprovedSCTTracker` (`use_cmc=false`, `frame_rate=10.0`) + `ResNet34-VeRi776` ONNX (`CUDAExecutionProvider`, `512-dim f16`, `to_rgb=false` ImageNet norm, `reid_cache_hit=True` cho `E3–E5`).

| Cấu hình | Mô tả | MTMC IDF1 | MTMC HOTA | MOTA | Global IDSW (`w/x`) | Re-ID Forward (`Skip %`) | Wire (`B/s/cam`) | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| `M-Base` | Every-frame Re-ID + Uniform Mean + Cosine Naive HAC | `35.45%` | `29.88%` | `46.18%` | `783` (`538/245`) | `68,130` (`0.00%`) | `70,609.5` (`68.95 KB/s`) | `Town01-N`: `37.26%`, `Town01-O`: `32.80%` |
| `E3` | `M-Base` + `LazyQualityGate` + Quality-Weighted Pooling | `36.02%` | `29.71%` | `46.17%` | `793` (`538/255`) | **`2,819` (`95.86%`)** | **`8,606.1` (`8.40 KB/s`)** | `Town01-N`: `37.48%`, `Town01-O`: `33.88%` |
| `E4` | `E3` + `SpatioTemporalGraph` (`tau_cluster=0.55`, `d_max=2.5m`) | `37.54%` | `31.04%` | `46.17%` | `796` (`538/258`) | `2,819` (`95.86%`) | `8,606.1` (`8.40 KB/s`) | `Town01-N`: **`43.48%`** (`+6.22%`), `Town01-O`: `28.83%` |
| `E5` | `E4` + Masked $k$-Reciprocal Re-ranking (`k1=20, k2=6, λ=0.30`) + HAC | **`39.18%`** | **`32.13%`** | `46.17%` | `801` (`538/263`) | `2,819` (`95.86%`) | `8,606.1` (`8.40 KB/s`) | `Town01-N`: **`45.46%`** (**`+8.20%`**), `Town01-O`: `29.96%` |
| `E4 Online` | `OnlineMTMCAssociator` + live Docker `Qdrant` (`127.0.0.1:6333`) | `37.61%` | `30.68%` | `46.17%` | `797` (`538/259`) | `2,819` (`95.86%`) | `8,606.1` (`8.40 KB/s`) | `Town01-N`: `40.89%`, `Town01-O`: `32.81%`; **Overall latency:** `P50=1.64 ms`, **`P95=6.03 ms`**, `P99=7.93 ms` (`n=2,819`); **`gallery>=100`:** `P50=1.68 ms`, **`P95=6.25 ms`**, `P99=9.02 ms` (`n=1,966`) |

> **Kết luận Go/No-Go Diagnostic M3 (`Synthehicle`):**
> - **Đạt vượt ngưỡng 2/3 KPI chính:** giảm **`95.86%`** số forward Re-ID (`>= 80%`), wire bandwidth **`8.40 KB/s/cam`** (`<= 10 KB/s`), và độ trễ Central Online `Qdrant` **`P95 = 6.03 ms` overall / `6.25 ms` `gallery >= 100`** (`<= 50 ms`).
> - **Tại sao `Δ MTMC IDF1` tổng thể là `+3.73%` (`35.45% → 39.18%`) thay vì `>= +4.0%` dù `Town01-N-day` tăng `+8.20%`:** Trên `Town01-O-day` (4 cam chồng lấn), kiểm định trực tiếp `34,251` frame GT đồng thời cho thấy khoảng cách chiếu điểm chân `bbox` 2D xuống mặt đất $Z=0$ giữa các góc máy cùng một chiếc xe dài ~4.5m có **median `2.01 m`, `P75 = 2.57 m`, `P90 = 3.20 m`** — tức **`28.3%` cặp GT thật vượt quá ngưỡng mặc định `d_max_nominal_m = 2.5 m`** (vốn vừa cho người đi bộ) và bị `Complete-Linkage HAC` chặn ghép (`Town01-O` tụt `33.88% → 28.83%`). Probe chẩn đoán với `d_max_nominal_m = 4.5 m / d_max_occluded_m = 6.5 m` nâng `E4`/`E5` lên **`IDF1 = 40.43%` (`+4.98%`) / `40.45%` (`+5.00%`)** (`Town01-O`: `35.96%` / `33.09%`). Ngoài ra `ResNet34-VeRi776` có domain gap CARLA (`cross-cam margin = +0.0256`, `top1 = 0.067` vs `same-cam margin = +0.1809`, `top1 = 0.760`). Chi tiết sweep `tau_cluster ∈ [0.35, 0.75]` xem tại [`LESSONS.md`](./LESSONS.md).
> - **Nguồn dữ liệu & Provenance:** `eval/results/M_Base_synthehicle_20261208T101700Z.json`, `eval/results/E3_lazy_reid_synthehicle_20261208T101749Z.json`, `eval/results/E4_st_graph_synthehicle_20261208T101841Z.json`, `eval/results/E5_rerank_hac_synthehicle_20261208T101933Z.json` (`git_sha="2c7b8ab"` trước bước đồng bộ doc), và `eval/results/E4_st_graph_synthehicle_online_20261208T111213Z.json` (`git_sha="bab8d16"` sau khi chuẩn hóa timestamp online replay; các commit sau đó chỉ vá concurrency/DDL timeout & docs).

### 3. Edge Quantization & System Efficiency (`RTX 5060 8GB` Simulation)

| Runtime / Precision | Số luồng đồng thời | Edge FPS / Stream | Peak VRAM (MiB) | Bandwidth / Cam (KB/s) | Δ HOTA / IDF1 vs FP32 | Ghi chú |
|---|---|---|---|---|---|---|
| PyTorch `FP32` (Every-frame Re-ID) | *TBD* | *TBD* | *TBD* | *TBD* | `0.00` (Ref) | Baseline compute |
| ONNX / TensorRT `FP16` (Lazy Re-ID) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Mục tiêu chính |
| TensorRT `INT8` (PTQ Calibrated) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Kiểm tra độ rơi vật thể nhỏ |

### 4. Python CPU vs Python GPU (`CV-CUDA`/`Kornia`) vs `v2` Rust (`edge-rs` / `PyO3`)

| Pipeline Variant | Decode → Preprocess | Inference + Tracking | Latency / Frame (ms) | Max Streams (`< 6.5 GiB`) | Peak RAM (MB) |
|---|---|---|---|---|---|
| Python `OpenCV CPU` + PyTorch `FP32` *(Baseline)* | CPU `Mat` + `cudaMemcpy` | PyTorch + Python SCT | *TBD* | *TBD* | *TBD* |
| **Python `FFmpeg NVDEC` + `CV-CUDA`/`Kornia` + TRT `FP16` *(v1 Target)*** | GPU VRAM + DLPack | TRT `FP16` + Python SCT | *TBD* | *TBD* | *TBD* |
| Rust `edge-rs` (`kornia-rs` + TRT `FP16` / `PyO3` SCT) *(v2 Optional)* | GPU VRAM Fused Kernel | TRT `FP16` + Rust SCT | *TBD* | *TBD* | *TBD* |

---

## Phần cứng & Toolchain phát triển đã xác nhận (`2026-12-07`)

| Thành phần | Giá trị quan sát được |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, driver `610.62`) |
| **CPU / RAM** | `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz` (16 threads), `23 GiB` RAM (`~16 GiB` available) |
| **Rust / Go / Python** | `rustc 1.100.0`, `cargo 1.100.0`, `go 1.26.8`, **`uv` pinning `Python 3.12.16`** *(host mặc định `3.14.4`)* |
| **Media / Tunnel / Docker** | `ffmpeg 8.0.1` (`cuda`/`vulkan` hwaccels), `cloudflared`, `docker` (`runc`-only runtime; thiếu `nvcc`/`trtexec`/`gstreamer`/`sudo`) |
