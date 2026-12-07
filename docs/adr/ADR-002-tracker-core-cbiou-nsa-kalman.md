# ADR-002: Chọn `C-BIoU + NSA Kalman` làm lõi Single-Camera Tracker

- **Trạng thái:** Accepted (`2026-12-07`)
- **Phạm vi:** Tầng Single-Camera Tracking (`tracking/sct/`)

---

## 1. Bối cảnh (Context)

Single-Camera Tracking (SCT) tạo ra các **tracklets** đầu vào cho tầng MTMC. Nếu SCT bị đứt đoạn (*fragmentation*) hoặc tráo ID cục bộ (*ID switch*), mọi tầng Cross-Camera Re-ID phía sau đều bị ảnh hưởng dây chuyền.

Các lựa chọn nền phổ biến gồm:
1. **`ByteTrack` gốc:** Nhanh, tận dụng tốt low-confidence detections, nhưng dùng **IoU chuẩn** và **Kalman Filter nhiễu đo $R$ cố định** → dễ mất dấu ở vật thể nhỏ (`VisDrone`), camera 10–15 FPS (giao thông VN), và bị nhiễu vận tốc khi detection mờ/bị che.
2. **`StrongSORT` / `BoT-SORT` đầy đủ:** Tích hợp Re-ID ở mọi frame vào SCT → nặng compute khi chạy đa luồng trên Edge.
3. **`OC-SORT`:** Mạnh về chuyển động phi tuyến cực đoan (thể thao/vũ công), nhưng vẫn có thể cải thiện khả năng sống sót qua khoảng trống IoU = 0 khi FPS thấp bằng cơ chế buffer không gian.

---

## 2. Quyết định (Decision)

Xây dựng lõi SCT module hóa dựa trên khung 2 tầng của `ByteTrack` nhưng thay thế 3 thành phần lõi:
1. **Cascaded Buffered IoU (`C-BIoU` + Size-Ratio Guard):** Thay thế IoU thuần bằng hai mức mở rộng hộp ảo ($\beta_1 = 0.50$ cho matching chặt + low-conf rescue, $\beta_2 = 0.85$ cho khôi phục high-conf khi nhảy bước lớn do FPS thấp hoặc vật thể nhỏ), chạy **High-Conf $\beta_2$ trước Low-Conf Rescue** để tránh false positive cướp ID, kèm ngưỡng tỷ lệ kích thước $\le 2.5\times$.
2. **Scale-Proportional Noise-Scale Adaptive Kalman Filter (`NSA Kalman`):** Ma trận $R_{\text{base}}, Q$ tỷ lệ theo kích thước box $(w, h)$, điều chỉnh động $\tilde{R}_k$ theo confidence $c_k$ với sàn $\alpha_{\min} = 0.15$ và kẹp biên `w, h > 0` + tắt vận tốc $(\dot{w}, \dot{h})$ khi coasting.
3. **Tham số hóa bất biến theo FPS (`track_buffer = round(T_sec * fps)`) + `CMC` tùy chọn:** Tự động co giãn tuổi thọ bộ nhớ theo FPS thực tế và chỉ bật `CMC` (Sparse Optical Flow) khi camera di chuyển (`VisDrone`), tắt trên CCTV cố định.

---

## 3. Hệ quả & Đánh đổi (Consequences)

### Tích cực
- Chi phí tính toán của lõi SCT vẫn chạy thuần CPU trong `< 1 ms/frame`, tương đương `ByteTrack` gốc và nhanh hơn nhiều lần so với `DeepSORT`/`StrongSORT`.
- Khắc phục trực tiếp 2 điểm yếu lớn nhất của giao thông VN & góc cao: **vật thể nhỏ** và **FPS thấp (10–15 FPS)**.
- Tách biệt hoàn toàn phần **Motion/IoU Tracking** ở Edge với **Lazy Quality Re-ID** (không phụ thuộc Re-ID để nối các frame liền kề).

### Đánh đổi & Biện pháp giảm thiểu
- **Nguy cơ ghép nhầm khi đặt $\beta_2$ quá lớn trong cảnh cực đông người:** Giảm thiểu bằng thiết kế **Cascade** (chỉ những track và detection dư thừa chưa khớp được ở $\beta_1$ mới đi xuống tầng $\beta_2$) và bổ sung ngưỡng kiểm soát tỷ lệ kích thước box.
- **Không tự giải quyết được pha đổi hướng 180° sau khi bị che khuất dài:** Với trường hợp mất dấu dài ngày/tranh chấp thể thao, chấp nhận tạo tracklet mới ở SCT và để tầng **Cross-Camera / Tracklet Re-linking** dùng Re-ID nối lại.
