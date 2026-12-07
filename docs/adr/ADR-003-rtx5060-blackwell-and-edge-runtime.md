# ADR-003: Chiến lược Runtime & Quantization trên `RTX 5060 (Blackwell sm_120)` và Edge Deployment

- **Trạng thái:** Accepted (`2026-12-07`)
- **Phạm vi:** Tầng Edge Inference (`edge/`), Quantization & Docker Simulation (`ops/`)

---

## 1. Bối cảnh (Context)

Máy phát triển cục bộ sở hữu **`NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, kiến trúc Blackwell `sm_120`)**, `i7-10700` (16 threads) và `23 GiB` RAM trên WSL2, trong khi thiết bị triển khai thực tế có thể là `Jetson Orin Nano/NX`, `L4 Server`, hoặc `Intel Mini PC`.

Các ràng buộc phần cứng quan trọng:
1. Kiến trúc **Blackwell (`sm_120`)** không tương thích với các bản PyTorch/CUDA/TensorRT cũ (`< CUDA 12.8`, `< TensorRT 10.x`).
2. File `.engine` của TensorRT phụ thuộc trực tiếp vào kiến trúc SM và phiên bản TensorRT nên **không thể** build trên RTX 5060 rồi copy sang chạy trên Jetson Orin (`sm_87`).
3. Dung lượng VRAM `8 GiB` trên RTX 5060 đòi hỏi kiểm soát chặt ngân sách VRAM khi mô phỏng đồng thời `4` luồng Edge Node container.

---

## 2. Quyết định (Decision)

1. **Chuẩn trao đổi trung gian là `ONNX` (`opset 17`, dynamic batch):**  
   Mọi model Detection (`YOLO11`) và Re-ID (`OSNet`, `ResNet18-IBN`) được export sang `.onnx` làm chuẩn chung; file `.engine` TensorRT luôn được biên dịch tại chỗ trên thiết bị đích qua `ops/export_trt.py` (không commit `.engine` vào Git).
2. **Mặc định `TensorRT FP16` trên Edge, `INT8` PTQ có kiểm soát Mixed-Precision:**  
   - `TensorRT FP16` là cấu hình mặc định cho sản xuất vì ổn định độ chính xác (`Δ HOTA` gần bằng `0`) và giảm một nửa VRAM/latency so với `FP32`.
   - `INT8` PTQ sử dụng tập hiệu chuẩn 500 ảnh đại diện và giữ lớp Detect Head ở `FP16` nếu phát hiện suy giảm Recall vật thể nhỏ (`VisDrone-MOT`).
3. **Trừu tượng hóa `BaseDetector` & `BaseEmbedder`:**  
   Hỗ trợ 3 backend (`PyTorch`, `ONNX Runtime`, `TensorRT`) qua cùng interface để vừa dễ debug trên Python/PyTorch, vừa chạy được trên CPU/OpenVINO, vừa đạt tốc độ tối đa trên TensorRT.
4. **Ngân sách VRAM mô phỏng `< 6.5 GiB`:**  
   Khi chạy 4 Edge containers trên RTX 5060 (`8,151 MiB`), giữ mỗi container trong giới hạn model nhẹ (`YOLO11n/s` + `OSNet-x0_25` `FP16`), và cung cấp chế độ **Batched Shared Inference Worker** nếu cần test `8–12` luồng cùng lúc.

---

## 3. Hệ quả & Đánh đổi (Consequences)

### Tích cực
- Dễ dàng chuyển giao từ môi trường phát triển `RTX 5060` sang `Jetson Orin` hoặc `CPU/OpenVINO` chỉ bằng bước build engine từ file `.onnx`.
- Tránh hoàn toàn lỗi `no kernel image is available for execution on the device` nhờ chốt chuẩn `CUDA 12.8+ / PyTorch cu128+ / TensorRT 10.x` trong `Dockerfile.edge` và `pyproject.toml`.

### Đánh đổi & Biện pháp giảm thiểu
- **Thời gian khởi động container lần đầu lâu hơn** nếu chưa có `.engine` cache (phải biên dịch từ `.onnx` mất 1–3 phút): khắc phục bằng mount volume cache `/models/engines` cho từng kiến trúc GPU.
- **Một số thư viện Re-ID cũ (như `torchreid` legacy)** có thể dùng toán tử PyTorch lỗi thời không hỗ trợ `opset 17` hoặc `PyTorch 2.7+`: kiểm chứng xuất ONNX sớm ở `M3–M4` và thay các op không tương thích (như `AdaptiveAvgPool2d` dynamic) bằng kích thước cố định khi export.
