# ADR-001: Phân tách Edge-Cloud và cơ chế Lazy Quality-Aware Re-ID

- **Trạng thái:** Accepted (`2026-12-07`) — *Amended by [ADR-005](./ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md) & [Doc 11](../11-FINAL-TECH-STACK-DECISION-MATRIX.md) (`Redis Streams → NATS JetStream`, `FAISS → Qdrant` online, `BaseDetector` tách `AGPL-3.0`, vector `512-dim float16`)*
- **Phạm vi:** Kiến trúc phân tán `Edge Batched Worker ↔ NATS JetStream ↔ Central MTMC Server`

---

## 1. Bối cảnh (Context)

Trong bài toán theo dõi đa mục tiêu xuyên camera (**MTMC**) cho Smart City, có 2 phương án kiến trúc phổ biến:
1. **Centralized Raw-Stream Processing:** Đẩy toàn bộ luồng RTSP HD (`4–8 Mbps/camera`) về máy chủ trung tâm để giải mã, chạy YOLO, Tracker và Re-ID tập trung.
2. **Edge-Cloud Split với Every-frame Re-ID:** Edge chạy YOLO + Tracker + trích xuất đặc trưng Re-ID trên *mọi bounding box ở mọi frame* rồi gửi về trung tâm.

Cả hai cách tiếp cận đều gặp vấn đề lớn khi triển khai thực tế:
- Cách 1 gây nghẽn băng thông mạng nghiêm trọng và quá tải bộ giải mã/GPU ở trung tâm khi mở rộng lên hàng chục hoặc hàng trăm camera.
- Cách 2 tiết kiệm băng thông nhưng đốt tài nguyên tính toán tại thiết bị Edge (Jetson / AI Box) do gọi mạng Re-ID liên tục trên các frame gần như trùng lặp hoặc bị che khuất, đồng thời việc cộng dồn vector từ các frame mờ/chồng lấn lại làm giảm chất lượng so khớp xuyên camera.

---

## 2. Quyết định (Decision)

Áp dụng mô hình **Edge-Cloud Hybrid kết hợp Lazy Quality-Aware Keyframe Re-ID**:
1. **Tại Edge Node:** Chạy toàn bộ **Detection (`BaseDetector`: `YOLO11` R&D hoặc `RT-DETR`/`DEIMv2-Nano` Apache-2.0)** + **Single-Camera Tracking (`C-BIoU + NSA Kalman`)** cục bộ.
2. **Lazy Quality Gate:** Chỉ tính vector đặc trưng Re-ID (`512-dim float16`, L2-normalized) khi crop vượt qua điểm chất lượng $Q_t \ge \tau_Q$ (độ tự tin cao, không chồng lấn box khác, đủ diện tích, có trọng số bảo vệ) và rơi vào các sự kiện trọng yếu (`TRACK_BIRTH`, `OCCLUSION_RECOVERY`, `QUALITY_REFRESH`, `EXIT_ROI`), giới hạn trần $M_{\max}$ keyframe/tracklet.
3. **Truyền tải:** Edge chỉ gửi metadata vị trí (`5–10 Hz`) và keyframe embeddings (`~0.5–1.5/s`) qua **`NATS JetStream`** (`~3.2–5.5 KB/s/camera`).
4. **Tại Central Server:** Chỉ chạy logic nhẹ trên vector & tọa độ (`Quality-Weighted Pooling` + `Spatio-Temporal Graph` + **`Qdrant` / `USearch`** / `k`-Reciprocal Re-ranking) mà không cần GPU decode video.

---

## 3. Hệ quả & Đánh đổi (Consequences)

### Tích cực
- **Giảm `> 99%` băng thông mạng** (`~2–5 KB/s` thay vì `500–1,000 KB/s`).
- **Giảm `80–90%` số lần forward mạng Re-ID** tại Edge so với *Every-frame Re-ID*.
- **Tăng độ sạch đặc trưng (Feature Purity):** Không làm "bẩn" vector đại diện của tracklet bằng các khung hình bị che khuất nửa người/nửa xe.
- **Central Server chạy thuần CPU** với chi phí rất thấp và độ trễ ghép `P95 ≤ 50 ms`.

### Đánh đổi & Biện pháp giảm thiểu
- **Rủi ro thiếu keyframe cho tracklet quá ngắn hoặc bị che khuất liên tục:** Giảm thiểu bằng cơ chế fallback lấy frame có `Q_t` cao nhất khi sự kiện `tracklet.closed` sắp kích hoạt nếu `keyframes_sent == 0`.
- **Phức tạp hóa đồng bộ thời gian (`ts_ms`) giữa các Edge Node:** Bắt buộc gắn timestamp chuẩn UTC/monotonic đồng bộ trên các node (hoặc dùng frame index × FPS chuẩn trên tập benchmark).
