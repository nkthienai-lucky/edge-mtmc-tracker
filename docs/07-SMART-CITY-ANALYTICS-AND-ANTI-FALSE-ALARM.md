# 07 — Smart City Analytics & Anti-False-Alarm Engine

> **Tài liệu liên quan:** [01 — PRD & Scope](./01-PRD-AND-SCOPE.md) · [02 — Architecture](./02-ARCHITECTURE.md) · [06 — Data Contracts & API](./06-DATA-CONTRACTS-AND-API-SPEC.md)

---

## 1. Vì sao Tracking là nền tảng để giảm Báo động giả (Anti-False-Alarm)?

Trong triển khai Smart City thực tế (như khu đô thị Vinhomes, bãi xe, nhà máy), hệ thống camera ngoài trời liên tục gặp nhiễu: **mưa, lá cây rung, bóng nắng đổ dài, côn trùng bay qua ống kính, đèn pha xe lóa ban đêm**. Nếu Rule Engine chỉ nhìn từng khung hình đơn lẻ, tỷ lệ báo động giả (*False Alarm Rate*) sẽ tăng vọt khiến nhân viên vận hành bỏ qua cảnh báo.

**`edge-mtmc-tracker`** giải quyết bài toán này bằng **3 lớp lọc dựa trên quỹ đạo Tracking**:
1. **Track Persistence Gate:** Bỏ qua mọi detection có tuổi đời `< N_confirm` frame liên tiếp hoặc dịch chuyển bất thường vô lý.
2. **Track-level State Machine (Chống nổ alert lặp lại):** Mỗi `global_id` (hoặc `local_track_id`) sở hữu một máy trạng thái riêng — một vi phạm chỉ bắn thông báo **1 lần duy nhất** kèm khoảng thời gian *Cooldown*, tránh spam hàng trăm thông báo cho cùng 1 chiếc xe đang đỗ.
3. **Cross-Camera Deduplication:** Nếu một chiếc xe đỗ ngay vùng giao nhau giữa Cam 1 và Cam 2, nhờ có chung `global_id`, Central Server chỉ tạo **1 cảnh báo hợp nhất** thay vì 2 cảnh báo trùng.

---

## 2. Bộ máy trạng thái chống báo động giả (Alert State Machine)

```mermaid
stateDiagram-v2
    [*] --> IDLE: "New track observed"
    IDLE --> PENDING: "Inside ROI & Condition met"
    PENDING --> IDLE: "Condition broken before T_confirm"
    PENDING --> CONFIRMED: "Sustained >= T_confirm & motion/area valid"
    CONFIRMED --> COOLDOWN: "Alert emitted to API/UI"
    COOLDOWN --> CONFIRMED: "Still violating after T_cooldown"
    COOLDOWN --> RESOLVED: "Object exited ROI or track closed"
    RESOLVED --> [*]
```

### Quy tắc lọc nhiễu đầu vào cho mọi Rule
- **Minimum Track Age:** Chỉ xét rule khi tracklet đã sống $\ge 10$ frame (hoặc $\ge 0.8\text{ s}$) để loại hoàn toàn detection chớp tắt do đèn pha / phản xạ nước.
- **Temporal Hysteresis:** Nếu đối tượng chập chờn mất detection 2–3 frame do cây che, `NSA Kalman` vẫn duy trì trạng thái trong `PENDING` thay vì reset bộ đếm thời gian về `0`.

---

## 3. Các bài toán nghiệp vụ Smart City tích hợp

### 3.1. Phát hiện đỗ xe sai quy định (*Illegal Parking*)
- **Đầu vào:** `global_id` thuộc nhóm phương tiện (`car`, `truck`, `bus`, `motorbike`), vùng cấm đỗ `NoParkingZone` (polygon).
- **Logic chống báo giả:**
  1. Tâm đáy box nằm trong `NoParkingZone`.
  2. Độ dịch chuyển ròng trong cửa sổ trượt $5\text{ s}$ nhỏ hơn ngưỡng $\Delta p_{\max}$ (để phân biệt **xe đang dừng hẳn** với **xe đang đi chậm qua vùng cấm** khi tắc đường!).
  3. Thời gian dừng liên tục vượt ngưỡng $T_{\text{park}}$ (ví dụ `30–60 giây` cấu hình theo khu vực) → chuyển `CONFIRMED`.

### 3.2. Xâm nhập vùng cấm & Vượt rào (*Perimeter Intrusion*)
- **Đầu vào:** `global_id` (`person`), đường ranh giới ảo `VirtualFence` hoặc vùng cấm `RestrictedZone`.
- **Logic chống báo giả:**
  - Dùng phép kiểm tra **cắt hướng quỹ đạo (*Directional Line Crossing*)**: chỉ kích hoạt khi điểm chân đi từ *ngoài* vào *trong* và duy trì trong vùng cấm $\ge 1.5\text{ s}$ (loại bỏ trường hợp bảo vệ/người đi bộ lướt qua sát mép rào hoặc bóng người đổ vào vùng cấm).

### 3.3. Phát hiện lảng vảng (*Loitering Detection*)
- **Đầu vào:** `global_id` (`person`), vùng nhạy cảm `SensitiveZone` (cửa thoát hiểm, bãi xe ban đêm, khu kỹ thuật).
- **Logic:** Đo tổng thời gian tích lũy (*dwell time*) của cùng một `global_id` trong vùng (kể cả khi đối tượng đi ra mép rồi quay lại trong vòng $\Delta t_{\text{gap}}$) vượt $T_{\text{loiter}}$ (ví dụ `45–120 giây`).

### 3.4. Vật thể bỏ quên / Xả rác (*Abandoned Object — MOD + Tracking*)
- **Sự kết hợp đặc biệt giữa MOD và Tracking:**
  1. Tầng **MOD (`MOG2` Static Foreground Detector)** phát hiện một vùng vật thể đứng yên mới xuất hiện vào nền (`static_blob`) mà không thuộc về chuyển động cây/ánh sáng.
  2. Kiểm tra lịch sử quỹ đạo trong $10\text{ s}$ trước đó: tìm `track_id` (`person` hoặc `vehicle`) từng đi ngang qua đúng vị trí `static_blob` này rồi **khoảng cách giữa chủ nhân và vật thể tăng dần vượt ngưỡng $D_{\text{sep}}$** (ví dụ $> 3\text{ m}$).
  3. Vật thể tiếp tục đứng yên $\ge T_{\text{abandon}}$ (ví dụ `20–30 giây`) → phát cảnh báo `ABANDONED_OBJECT` kèm link tới `global_id` của người đã bỏ lại vật thể đó để truy vết xuyên camera!

### 3.5. Đọc biển số bằng bỏ phiếu theo thời gian (*LPR Temporal Voting* — Mở rộng Track A)
- Với luồng xe ở cự ly gần (cổng vào/ra, hầm xe), thay vì tin vào kết quả OCR của 1 frame đơn lẻ (dễ nhầm `8` thành `B`, `5` thành `S` do nhòe), hệ thống thu thập chuỗi ký tự OCR trên `5–15` keyframe sắc nét nhất của cùng một `local_id` / `global_id`, sau đó lấy **Weighted Majority Vote theo từng vị trí ký tự** (trọng số = detection conf × OCR conf).

---

## 4. Nguyên tắc Privacy-by-Design

1. **Không nhận diện danh tính sinh trắc học:** Hệ thống dùng `Global ID` ẩn danh (`G105`) và vector ngoại hình quần áo/phương tiện tạm thời, **không chạy nhận diện khuôn mặt** và không lưu thông tin định danh cá nhân.
2. **TTL cho Vector Đặc trưng:** Embedding trong bộ nhớ FAISS tự động hết hạn sau TTL cấu hình (ví dụ `2–24 giờ`), không lưu trữ vĩnh viễn đặc trưng hình ảnh không cần thiết.
3. **Che mờ tùy chọn trên UI:** Giao diện WebSocket truyền tọa độ trừu tượng lên **2D Tactical Map**; nếu hiển thị crop video cảnh báo cho Operator, có thể bật tùy chọn làm mờ vùng khuôn mặt trước khi lưu ảnh bằng chứng.
