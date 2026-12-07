# ADR-003: Chiến lược Runtime & Quantization trên `RTX 5060 (Blackwell sm_120)` và Edge Deployment

- **Trạng thái:** Accepted (`2026-12-07`) — *Amended by [ADR-005](./ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md) & [Doc 11](../11-FINAL-TECH-STACK-DECISION-MATRIX.md) (WSL2 chạy **1 Native Batched Worker** thay 4 Docker `--gpus all` container; dùng **Python `trt.Builder` (`10.8+`)** & **`Python 3.12 (uv)`**)*
- **Phạm vi:** Tầng Edge Inference (`edge/`), Quantization & WSL2 Batched Worker (`ops/`)

---

## 1. Bối cảnh (Context)

Máy phát triển cục bộ sở hữu **`NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, kiến trúc Blackwell `sm_120`)**, `i7-10700` (16 threads) và `23 GiB` RAM trên WSL2, trong khi thiết bị triển khai thực tế có thể là `Jetson Orin Nano/NX`, `L4 Server`, hoặc `Intel Mini PC`.

Các ràng buộc phần cứng quan trọng:
1. Kiến trúc **Blackwell (`sm_120`)** không tương thích với các bản PyTorch/CUDA/TensorRT cũ (`< CUDA 12.8`, `< TensorRT 10.8+`).
2. File `.engine` của TensorRT phụ thuộc trực tiếp vào kiến trúc SM và phiên bản TensorRT nên **không thể** build trên RTX 5060 rồi copy sang chạy trên Jetson Orin (`sm_87`).
3. Dung lượng VRAM `8 GiB` trên RTX 5060 (trừ `0.6–1.5 GiB` cho WDDM/WSL2) cùng việc Docker WSL2 chỉ có runtime `runc` buộc mô phỏng `4` luồng camera bằng **1 Native WSL2 Single-Process Batched Worker** (1 CUDA context dùng chung).

---

## 2. Quyết định (Decision)

1. **Chuẩn trao đổi trung gian là `ONNX` (`opset 17`, dynamic batch `1..32` cho Re-ID):**  
   Mọi model Detection (`BaseDetector`: `YOLO11` R&D hoặc `RT-DETR`/`DEIMv2-Nano` Apache-2.0) và Re-ID (`OSNet-AIN`, `ResNet18-IBN`, `512-dim`) được export sang `.onnx` làm chuẩn chung; file `.engine` TensorRT `10.8+` luôn được biên dịch tại chỗ trên thiết bị đích qua **Python `trt.Builder` (`ops/export_trt.py`)** (không phụ thuộc `trtexec` CLI và không commit `.engine` vào Git).
2. **Mặc định `TensorRT FP16` trên Edge, `INT8` PTQ có kiểm soát Mixed-Precision:**  
   - `TensorRT FP16` là cấu hình mặc định cho sản xuất vì ổn định độ chính xác (`Δ HOTA` gần bằng `0`) và giảm một nửa VRAM/latency so với `FP32`.
   - `INT8` PTQ sử dụng tập hiệu chuẩn 500 ảnh đại diện và giữ lớp Detect Head ở `FP16` nếu phát hiện suy giảm Recall vật thể nhỏ (`VisDrone-MOT`).
3. **Trừu tượng hóa `BaseDetector` & `BaseEmbedder`:**  
   Hỗ trợ 3 backend (`PyTorch`, `ONNX Runtime`, `TensorRT`) qua cùng interface để vừa dễ debug trên Python/PyTorch, vừa chạy được trên CPU/OpenVINO, vừa đạt tốc độ tối đa trên TensorRT.
4. **Ngân sách VRAM mô phỏng `< 6.5 GiB` (`< 6,656 MiB`) với 1 Shared Batched Worker:**  
   Thay vì 4 tiến trình/container rời (mỗi tiến trình ngốn `0.8–1.5 GiB` dưới WDDM), chạy **1 Native WSL2 Multi-Stream Batched Worker** dùng chung 1 CUDA context cho cả 4 luồng (`B=4`).

---

## 3. Hệ quả & Đánh đổi (Consequences)

### Tích cực
- Dễ dàng chuyển giao từ môi trường phát triển `RTX 5060` sang `Jetson Orin` hoặc `CPU/OpenVINO` chỉ bằng bước build engine từ file `.onnx`.
- Tránh hoàn toàn lỗi `no kernel image is available for execution on the device` nhờ chốt chuẩn `CUDA 12.8+ / PyTorch cu128+ / TensorRT 10.8+` trong `pyproject.toml` (`Python 3.12` via `uv`).

### Đánh đổi & Biện pháp giảm thiểu
- **Thời gian khởi động container lần đầu lâu hơn** nếu chưa có `.engine` cache (phải biên dịch từ `.onnx` mất 1–3 phút): khắc phục bằng mount volume cache `/models/engines` cho từng kiến trúc GPU.
- **Một số thư viện Re-ID cũ (như `torchreid` legacy)** có thể dùng toán tử PyTorch lỗi thời không hỗ trợ `opset 17` hoặc `PyTorch 2.7+`: kiểm chứng xuất ONNX sớm ở `M3–M4` và thay các op không tương thích (như `AdaptiveAvgPool2d` dynamic) bằng kích thước cố định khi export.
