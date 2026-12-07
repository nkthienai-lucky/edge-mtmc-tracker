# ADR-005: Kiến trúc Polyglot (`v2 Post-M5`), Native WSL2 Batched Worker & Triển khai `$0/tháng`

- **Trạng thái:** Accepted (`2026-12-07`) — *Phần Polyglot Rust (`edge-rs`/`kornia-rs`/`Axum`) & `$0` Cloud được phân pha rõ vào **`v2 (Post-M5)`**; **`v1 (M1–M5)`** đóng băng trên `Python 3.12 (uv)` + `Native WSL2 Batched Worker` + `MediaMTX` + `NATS` + `Qdrant` + `FastAPI`.*
- **Phạm vi:** Tối ưu Edge Hot Path (`v2` `edge-rs` / `PyO3`), Media Plane (`MediaMTX`/`go2rtc`), WSL2 Runtime & Cloud `$0/tháng` (Chi tiết đối chiếu tại [11 — Final Tech Stack Matrix](../11-FINAL-TECH-STACK-DECISION-MATRIX.md))

---

## 1. Bối cảnh (Context)

Qua quá trình nghiên cứu nâng cao cho bài toán triển khai Smart City thực tế với chi phí `$0/tháng` và hiệu năng tối đa trên `RTX 5060 (8 GiB)`, cần giải quyết 3 vấn đề kiến trúc:
1. **Nghẽn cổ chai Python/OpenCV:** Pipeline OpenCV CPU copy frame qua lại CPU ↔ GPU làm lãng phí PCIe bandwidth và tăng latency, đặc biệt khi kéo nhiều camera cùng lúc.
2. **Giới hạn thực tế của môi trường phát triển (`WSL2` đã kiểm tra):**
   - Máy đã cài sẵn `rustc 1.100.0`, `cargo 1.100.0`, `go 1.26.8`, `ffmpeg 8.0.1` (`cuda`/`vulkan`), `cloudflared`, và `docker`.
   - Tuy nhiên `docker info` chỉ có runtime `runc` (chưa có `nvidia` container runtime) và WSL không có `libssl-dev` / `sudo`.
   - `CUDA IPC` giữa nhiều process (`iceoryx2` + `cudaIpcOpenMemHandle`) hoạt động tối ưu trên Linux bare-metal / Jetson nhưng bị giới hạn trên kernel WDDM của WSL2.
3. **Yêu cầu vận hành `$0/tháng` (pha `v2`):** Cần giữ hệ thống chạy bền bỉ không vượt trần miễn phí của `EMQX Cloud Serverless` (thay `HiveMQ Cloud Free` ngừng `31/12/2026`), `NATS`, `Upstash Redis`, `Cloudflare Workers/D1/R2`, `Grafana Cloud` và `Modal`.

---

## 2. Quyết định (Decision)

1. **Áp dụng kiến trúc Polyglot tách theo vai trò:**
   - **Go (`MediaMTX` + `go2rtc`):** Làm VMS Media Plane thu/phát/lưu RTSP/WebRTC/HLS và MSE-over-WebSocket qua Cloudflare Tunnel.
   - **Python (`PyTorch`, `CV-CUDA`, `kornia v0.9.x`, `OpenCV` CPU, `supervision`/`trackers`, `TrackEval`):** Làm nền tảng nghiên cứu thuật toán `M1–M4`, train/fine-tune, export `ONNX/TensorRT`, và chấm `HOTA/IDF1`.
   - **Rust (`pykeio/ort` v2 TRT/CUDA EP, `kornia-rs` pinned `v0.2.x`, `axum`, `usearch`, `rumqttc`/`async-nats` với `rustls` — `v2 Post-M5`):** Làm Edge Hot Path Zero-Copy / `PyO3` SCT & High-Concurrency Central API ở pha tối ưu (`Post-M5`), tránh `kornia-tensorrt`/`usls` ở production.
   - **Inter-Process Zero-Copy (`iceoryx2` / `Zenoh` + `CUDA IPC` + `DLPack`):** Thiết kế sẵn chuẩn giao diện ở Tier 2 để kích hoạt khi chạy trên Linux bare-metal / NVIDIA Jetson.
2. **Chạy 1 Native WSL2 Batched GPU Edge Worker; chỉ dùng Docker cho CPU Infra:**  
   Vì Docker trên WSL2 hiện chỉ có `runc` (không passthrough được GPU `RTX 5060`), các process cần GPU (`NVDEC`, `TensorRT`, `PyTorch`) chạy **native trên WSL2** theo mô hình **1 Single-Process Batched Worker** thông qua `uv` (`Python 3.12`); các dịch vụ CPU (`MediaMTX`, `NATS JetStream` / `Valkey`, `Qdrant`, `Prometheus`, `Central Server`) chạy qua Docker Compose.
3. **Cấm `native-tls` / `openssl-sys` trong mọi crate Rust:**  
   Do WSL thiếu `libssl-dev` và `sudo`, mọi crate mạng/MQTT/HTTP trong Rust (`rumqttc`, `reqwest`, `sqlx`) bắt buộc bật feature `rustls` (tương tự kỷ luật đã kiểm chứng ở `edge-llm-gateway`).
4. **Chiến lược `$0/tháng` (`v2`) kèm Quota Guard:**  
   Kết hợp `RTX 5060` + `cloudflared` + `Qdrant/USearch` (Edge/Local) với `EMQX Cloud Serverless Free` (`Spend Limit = 0`) / `NATS` + `Cloudflare Workers (Static Assets)/D1/R2/Vectorize/Realtime TURN` + `Upstash Redis` + `Grafana Cloud` + `Modal`. Tuyệt đối không ghi log từng frame vào D1/R2 — chỉ đẩy sự kiện `tracklet.closed`, `alert.CONFIRMED` và tối đa 1 ảnh bằng chứng crop + `.rrd` replay khi xác nhận vi phạm *(và chỉ dùng `gemini-decision-1` Free Tier cho dataset public/demo theo `PRIVACY_MODE=strict`)*.

---

## 3. Hệ quả & Đánh đổi (Consequences)

### Tích cực
- Giải quyết triệt để nút thắt copy CPU ↔ GPU ở tầng Edge mà không tốn tiền thuê GPU cloud 24/7.
- Tận dụng 100% toolchain đã có sẵn trên máy (`rustc 1.100.0`, `go 1.26.8`, `ffmpeg 8.0.1 cuda`, `cloudflared`, `RTX 5060`).
- Chia pha **Python `v1` (`M1–M5`) → Rust / Cloud `v2` (`Post-M5`)** tránh kẹt tiến độ vì FFI C++/CUDA trong giai đoạn nghiên cứu thuật toán Tracking và triển khai `v1`.

### Đánh đổi & Cách kiểm soát
- **Tránh bảo trì song song 2 bản SCT (`Python` vs `Rust`):** Trong `v2`, ưu tiên bọc `C-BIoU + NSA Kalman` thành module Rust qua **`PyO3`** (chỉ viết lại full `edge-rs` trên Linux bare-metal/Jetson có đủ `libavcodec-dev`/`gstreamer-dev`), và kiểm chứng bằng **Golden Test Vectors** khớp 100% giữa Python và Rust.
- **Khác biệt `WSL2` vs `Bare-Metal Linux/Jetson` ở Tier 2 CUDA IPC:** Đóng gói rõ qua cờ cấu hình `ipc_mode: "intra_process" | "cuda_ipc"` để không chặn việc phát triển và benchmark trên `RTX 5060 WSL2`.
