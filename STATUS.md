# STATUS — edge-mtmc-tracker

Cập nhật lần cuối: `2026-12-08`

## Trạng thái hiện tại: `M2 — Improved SCT Engine (E1–E2+CMC) Complete (Go/No-Go Diagnostic Recorded)`

Dự án đã hoàn tất **M0**, **M1 (Env, Baseline `B0` trên `VisDrone2019-MOT-val` & 2-cam Walking Skeleton)** và **M2 (Lõi SCT `C-BIoU`, scale-proportional `NSA Kalman`, `SparseOpticalFlowCMC`, `MOG2MotionGate`, `ImprovedSCTTracker`, factory `create_tracker()`, tích hợp `EdgeWorker`/`eval/`, và Ablation `B0_internal → E1 → E2 → E2+CMC` trên cached `B0` detections)**. Các pha `M3–M5` tiếp theo đang chờ triển khai theo khung *Benchmark Ledger* bên dưới.

---

## Tiến độ các Milestone

| Milestone | Phạm vi chính | Trạng thái | Tiêu chí hoàn thành |
|---|---|---|---|
| **M0 — Research & Architecture Docs** | Khởi tạo workspace `AI-Engineer-CV`, repo `edge-mtmc-tracker`, `LESSONS.md`, bộ docs `01–11` + `ADR-001..005` & đồng bộ v1/v2 | **DONE** | Spec toán học, ma trận tech stack v1/v2, hợp đồng `NATS`/`Qdrant`, chuẩn lỗi/log & runbooks đồng bộ |
| **M1 (W1–2) — Env, `B0` & Walking Skeleton** | `uv` ghim `Python 3.12` (RTX 5060 `sm_120`), chuẩn hóa `VisDrone-MOT` (`Synthehicle` lùi sang M3), tích hợp `TrackEval` (NumPy 2 shim), chạy `B0` + **2-cam Walking Skeleton** (`MediaMTX → Native WSL2 Worker → NATS → FastAPI`) | **DONE** | Có số đo `B0` tái lập được (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS`) và luồng 2-cam end-to-end chạy qua `NATS` |
| **M2 (W3–4) — Improved SCT Engine (`E1–E2+CMC`)** | Cài đặt `C-BIoU` (đã vá cascade & size-ratio guard), scale-proportional `NSA Kalman`, `FPS-invariant`, `CMC` (VisDrone), `MOD Gate` + Unit Tests | **DONE** | `tests/unit`, `test_walking_skeleton.py` & `ruff` pass 100%; trên cached `B0` dets (`063a048ee68f033f`), **`E2+CMC`** đạt **`IDSW = 60` (`-74.8%` vs `B0` `238`, vượt ngưỡng `<= 190`)** & `AssA = 58.14%` (`+2.94%`), nhưng `IDF1 = 29.18%` chưa đạt `>= 35.47%` (`B0_internal = 27.88%` → `+1.29%` nội bộ) do `YOLO11s` COCO recall thấp & `72.7%` box `< 0.55` dưới ngưỡng Stage 2/4; đã ghi **Go/No-Go Diagnostic** trong `LESSONS.md` |
| **M3 (W5–7) — Lazy Re-ID & Central MTMC (`E3–E5`)** | Chuẩn hóa `Synthehicle`, `Lazy Quality Gate` (512-dim standalone TRT FP16), `Quality Pooling`, `ST Graph`, `Qdrant` Online Associator, Constrained `HAC` + `k-Reciprocal` Offline, MTMC evaluator (`py-motmetrics`/AI City) | Pending | Hoàn thành bảng Ablation `M-Base → E5`; giảm `>= 80%` Re-ID forward pass, tăng `>= +4.0% MTMC IDF1`, Central `P95 <= 50 ms` |
| **M4 (W8–9) — Edge TRT & 4-Stream Batched Sim** | Export ONNX (`onnxslim`) + Python `trt.Builder` `FP16` (tùy chọn mixed `INT8`), **1 Native WSL2 4-Stream Batched Worker** + Docker CPU Infra (`MediaMTX`, `NATS`, `Qdrant`, `Central`), Integration Tests & soak test 30 phút | Pending | `tests/integration` pass; chạy 4 luồng `>= 25 FPS/stream`, Peak VRAM `< 6.5 GiB` (`< 6,656 MiB`), băng thông `<= 10 KB/s/cam` |
| **M5 (W10–11) — Smart City Rules & Demo UI** | 4 Rule State Machines chống báo động giả (Illegal Parking, Intrusion, Loitering, MOD Abandoned) + `FastAPI` REST/WS + 2D Map / `Rerun.io` `.rrd` + regression tests | Pending | Giảm `>= 70%` false alarm so với rule theo frame; demo end-to-end đa luồng + báo cáo hoàn chỉnh |
| **v2 (Post-M5, Optional)** | `edge-rs` Rust / `PyO3` hot-path, `Axum`, `iceoryx2`/`Zenoh` `CUDA IPC`, `$0` Cloudflare (`Workers/D1/R2/Vectorize`), `go2rtc`, Tier-2 `gemini-decision-1` | Backlog | Triển khai tách biệt sau khi v1 hoàn tất và đạt mọi KPI `M1–M5` |

---

## Benchmark Ledger (Đã ghi `B0` ở `M1` & `E1–E2+CMC` ở `M2` — `M3–M5` chưa chạy)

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

### 2. Multi-Camera MTMC Ablation (`Wildtrack` / `Synthehicle` / `CityFlow`)

| Cấu hình | Mô tả | MTMC IDF1 | MTMC HOTA | MOTA | Global IDSW | E2E Latency (ms) | Ghi chú |
|---|---|---|---|---|---|---|---|
| `M-Base` | Every-frame Re-ID + Cosine Naive | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Baseline đa camera |
| `E3` | + `Lazy Quality-Aware Re-ID` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Giảm compute Re-ID |
| `E4` | `E3` + `Spatio-Temporal Graph` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Chặn ghép sai vật lý |
| `E5` | `E4` + `k-Reciprocal Re-ranking` / HAC | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Tối ưu cụm xuyên camera |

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
