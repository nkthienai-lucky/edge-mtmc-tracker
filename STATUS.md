# STATUS — edge-mtmc-tracker

Cập nhật lần cuối: `2026-12-07`

## Trạng thái hiện tại: `M0 — Research, Architecture & Specification Complete`

Dự án đang hoàn tất pha **M0 (Nghiên cứu, Thiết kế Kiến trúc & Lập Specification đầy đủ)**. Chưa có mã nguồn thực thi hoặc kết quả chạy thực nghiệm; mọi bảng số liệu dưới đây đóng vai trò khung ghi nhận chuẩn (*Benchmark Ledger*) cho các pha `M1–M5`.

---

## Tiến độ các Milestone

| Milestone | Phạm vi chính | Trạng thái | Tiêu chí hoàn thành |
|---|---|---|---|
| **M0 — Research & Architecture Docs** | Khởi tạo workspace `AI-Engineer-CV`, repo `edge-mtmc-tracker`, `LESSONS.md`, bộ docs `01–11` + `ADR-001..005` | **DONE** | Đầy đủ spec toán học, ma trận chốt tech stack 2026, Edge-Cloud GPU Zero-Copy, chuẩn lỗi/log, runbooks & `\$0` deploy |
| **M1 — Datasets & Baseline Pipeline** | Chuẩn bị `VisDrone-MOT`, `Wildtrack` / `Synthehicle`, tích hợp `YOLO11` + Vanilla `ByteTrack` + `TrackEval` | Pending | Có số đo Baseline `B0` tái lập được (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS`) |
| **M2 — Improved SCT Engine** | Cài đặt `C-BIoU`, `NSA Kalman`, Scale/FPS-invariant config, tùy chọn `CMC` & `MOD Motion Gate` | Pending | Vượt Baseline `B0` trên `VisDrone-MOT` / `MOT17` về `IDF1` và giảm `IDSW` |
| **M3 — Lazy Re-ID & Central MTMC** | `Lazy Quality-Aware Re-ID`, `Spatio-Temporal Graph`, `k-Reciprocal Re-ranking` / HAC, FAISS | Pending | Hoàn thành bảng Ablation `E1–E5` trên bộ MTMC đa camera |
| **M4 — Edge Optimization & Docker Sim** | Export ONNX/TensorRT `FP16`/`INT8`, Docker Compose Edge Nodes + Redis + Central Server | Pending | Đo thực tế trade-off `FP32 vs FP16 vs INT8`, băng thông mạng & VRAM `< 6.5 GB` trên RTX 5060 |
| **M5 — Smart City Rules & 2D Map UI** | Rule Engine chống báo động giả (Illegal Parking, Intrusion, Loitering, MOD Abandoned) + FastAPI + 2D Map | Pending | Chạy demo end-to-end đa luồng + báo cáo tổng hợp |

---

## Benchmark Ledger (Chưa chạy — Điền số đo thực tế từ `M1–M4`)

> **Quy tắc ghi số liệu:** Tuyệt đối chỉ điền các con số đã được đo trực tiếp từ `TrackEval`, script benchmark trên máy hoặc log CI. Không điền ước lượng.

### 1. Single-Camera Tracking Ablation (`VisDrone-MOT` / `MOT17`)

| Cấu hình | Mô tả | HOTA | IDF1 | MOTA | IDSW | FPS | Ghi chú |
|---|---|---|---|---|---|---|---|
| `B0` | `YOLO11s` + Vanilla `ByteTrack` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Baseline gốc |
| `E1` | `B0` + `C-BIoU` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Cải thiện matching vật thể nhỏ/nhanh |
| `E2` | `E1` + `NSA Kalman` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Thích nghi nhiễu đo theo confidence |
| `E2+CMC` | `E2` + Sparse Optical Flow `CMC` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Cho camera rung/lia (`VisDrone`) |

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

### 4. Python CPU vs Python GPU (`kornia`) vs Rust Zero-Copy (`kornia-rs` + TRT)

| Pipeline Variant | Decode → Preprocess | Inference + Tracking | Latency / Frame (ms) | Max Streams (`< 6.5 GiB`) | Peak RAM (MB) |
|---|---|---|---|---|---|
| Python `OpenCV CPU` + PyTorch `FP32` | CPU `Mat` + `cudaMemcpy` | PyTorch + Python SCT | *TBD* | *TBD* | *TBD* |
| Python `NVDEC` + `kornia` GPU + TRT `FP16` | GPU VRAM + DLPack | TRT `FP16` + Python SCT | *TBD* | *TBD* | *TBD* |
| Rust `edge-rs` (`kornia-rs` + TRT `FP16` Zero-Copy) | GPU VRAM Fused Kernel | TRT `FP16` + Rust SCT | *TBD* | *TBD* | *TBD* |

---

## Phần cứng & Toolchain phát triển đã xác nhận (`2026-12-07`)

| Thành phần | Giá trị quan sát được |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`) |
| **CPU / RAM** | `Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz` (16 threads), `23 GiB` RAM (`16 GiB` available) |
| **Rust / Go / Python** | `rustc 1.100.0`, `cargo 1.100.0`, `go 1.26.8`, `python3 3.14.4`, `uv` |
| **Media / Tunnel / Docker** | `ffmpeg 8.0.1` (`cuda`/`vulkan` hwaccels), `cloudflared`, `docker` (`runc`-only runtime) |
