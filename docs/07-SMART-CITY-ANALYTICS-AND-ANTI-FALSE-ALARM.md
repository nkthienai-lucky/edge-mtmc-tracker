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
  2. Độ dịch chuyển ròng trong cửa sổ trượt $5\text{ s}$ nhỏ hơn ngưỡng $\Delta p_{\max}$, **đồng thời kiểm tra tốc độ dòng xe xung quanh** trong vùng lân cận (`ambient_flow_speed > v_congestion`) để phân biệt **xe dừng đỗ trái phép** với **đèn đỏ / kẹt xe toàn làn** (tránh nổ false alarm hàng loạt).
  3. Thời gian dừng liên tục vượt ngưỡng $T_{\text{park}}$ (ví dụ `30–60 giây` cấu hình theo khu vực) → chuyển `CONFIRMED`.

### 3.2. Xâm nhập vùng cấm & Vượt rào (*Perimeter Intrusion*)
- **Đầu vào:** `global_id` (`person`), đường ranh giới ảo `VirtualFence` hoặc vùng cấm `RestrictedZone`.
- **Logic chống báo giả:**
  - Dùng phép kiểm tra **cắt hướng quỹ đạo (*Directional Line Crossing*)**: chỉ kích hoạt khi điểm chân đi từ *ngoài* vào *trong* và duy trì trong vùng cấm $\ge 1.5\text{ s}$ (loại bỏ trường hợp bảo vệ/người đi bộ lướt qua sát mép rào hoặc bóng người đổ vào vùng cấm).

### 3.3. Phát hiện lảng vảng (*Loitering Detection*)
- **Đầu vào:** `global_id` (`person`), vùng nhạy cảm `SensitiveZone` (cửa thoát hiểm, bãi xe ban đêm, khu kỹ thuật).
- **Logic:** Đo tổng thời gian tích lũy (*dwell time*) của cùng một `global_id` trong vùng (kể cả khi đối tượng đi ra mép rồi quay lại trong vòng $\Delta t_{\text{gap}}$) vượt $T_{\text{loiter}}$ (ví dụ `45–120 giây`).

### 3.4. Vật thể bỏ quên / Xả rác (*Abandoned Object — Dual-Rate MOD + Tracking*)
- **Sự kết hợp đặc biệt giữa MOD và Tracking:**
  1. Tầng **MOD dùng Dual-Learning-Rate Background Model (fast vs slow)** thay cho `MOG2` đơn tốc độ (vì `MOG2` mặc định hấp thụ vật đứng yên sau ~500 frame `16–33s` — biến mất trước khi chạm ngưỡng `T_abandon = 20–30s`!) để phát hiện `static_blob` bền vững.
  2. Kiểm tra lịch sử quỹ đạo trong $10\text{ s}$ trước đó: tìm `track_id` (`person` hoặc `vehicle`) từng đi ngang qua đúng vị trí `static_blob` này rồi khoảng cách giữa chủ nhân và vật thể tăng dần vượt ngưỡng $D_{\text{sep}}$ (ví dụ $> 3\text{ m}$ nếu có Homography, hoặc chuẩn hóa theo bội số kích thước box $\ge 2.5 \times \max(w, h)$ khi camera chưa hiệu chuẩn mét).
  3. Vật thể tiếp tục đứng yên $\ge T_{\text{abandon}}$ (ví dụ `20–30 giây`) → phát cảnh báo `ABANDONED_OBJECT` kèm link tới `global_id` của người đã bỏ lại vật thể đó để truy vết xuyên camera!

### 3.5. Đọc biển số bằng bỏ phiếu theo thời gian (*LPR Temporal Voting* — Chuyển sang Project 2 `smart-traffic-vn`)
- *(Ghi chú phạm vi: Được định nghĩa sẵn giao diện keyframe crop ở `edge-mtmc-tracker`, phần pipeline OCR & Weighted Majority Vote đầy đủ triển khai tại **Project 2 `smart-traffic-vn`**.)*
- Nguyên lý: thu thập chuỗi ký tự OCR trên `5–15` keyframe sắc nét nhất của cùng một `local_id` / `global_id`, sau đó lấy **Weighted Majority Vote theo từng vị trí ký tự** (trọng số = detection conf × OCR conf).

### 3.6. Tier-2 Semantic Decision Verifier (`gemini-decision-1` — Optional `v2`)
- **Nguyên tắc vị trí:** Thuộc mở rộng **`v2 (Post-M5)`**, **tuyệt đối không** đặt vào vòng lặp Detection/Tracking `15–30 FPS` tại Edge. Chỉ gọi bất đồng bộ ở tầng Central sau khi Rule Engine cục bộ đã ra ứng viên `CONFIRMED` hoặc gặp ca MTMC mấp mé (chỉ vài chục request/ngày).
- **Vì sao chọn `gemini-decision-1` (Google Decisions API) thay vì `Jev`:**
  - `gemini-decision-1` hỗ trợ **native multimodal** (ảnh/video/audio trong 1 lần prefill, `0` output tokens), trả về xác suất hiệu chuẩn (`0.01–0.99`) cho tới 1.000 câu hỏi `yes/no` (`noul`), `choice`, `rubric` trong 1 request, có **Free Tier (`$0`)** (Paid Tier `$0.10 / 1M` input tokens), và nối thẳng được qua hạ tầng `edge-llm-gateway`. Ngược lại, `Jev` tối ưu cho JSON/text và là dịch vụ trả phí độc quyền.
- **Hai điểm tích hợp tại Central (bảo toàn Zero Raw Video Upstream ở luồng chính):**
  1. **Alert Semantic Verifier:** Khi có ứng viên `CONFIRMED`, Central kéo đúng **1 ảnh crop JPEG (~30 KB)** (hoặc clip `2–3s` khi cần) từ vòng đệm RAM `30s` của Edge qua `GET /edge/crops/{cam_id}/{local_id}/{frame_id}` rồi hỏi đồng thời 4 câu trong 1 request: `is_real_violation` (`noul`), `is_authorized_or_emergency` (`noul`), `is_weather_or_shadow_artifact` (`noul`), và `severity` (`choice`: `false_alarm | low | medium | high`).
  2. **Ambiguous MTMC Tie-Breaker (Bất đồng bộ):** Chỉ kích hoạt khi `Qdrant` trả về điểm cosine nằm trong vùng mơ hồ (`0.62–0.72`). Central vẫn gán `global_id` tạm thời trong `P95 <= 50 ms`, sau đó lấy 2 crop để hỏi `same_entity` (`noul`) và phát sự kiện **`global_id.merged`** bất đồng bộ nếu xác nhận cùng đối tượng.
- **Bốn chốt an toàn bắt buộc:**
  1. **`ENABLE_DECISION_VERIFIER=false` trong toàn bộ `v1 (M1–M4)` & khi chấm Benchmark:** Tắt hoàn toàn trong đánh giá `TrackEval` / MTMC để chứng minh năng lực thuần của thuật toán Tracking.
  2. **Fail-Open Timeout phù hợp payload (`1,500–2,000 ms` cho inline JPEG crop; `3,000–5,000 ms` nếu gửi clip `2–3s`):** Nếu API chậm/lỗi/hết quota, tự động fallback về quyết định của State Machine cục bộ.
  3. **`PRIVACY_MODE=strict` Guard (Không đồng thời `$0` và camera riêng tư):** Free Tier của `gemini-decision-1` có điều khoản *Used to improve our products: Yes*. Do đó Free Tier **chỉ được phép dùng cho dataset public/demo**; camera thực tế có người/biển số nhạy cảm bắt buộc dùng **Paid Tier (`$0.10/1M` tokens, Used to improve: No)** hoặc tắt hoàn toàn Cloud Verifier.
  4. **Redaction trước khi gửi ra ngoài:** Khi bật Paid Tier cho camera thực tế, tùy chọn làm mờ khuôn mặt / biển số không liên quan trước khi gửi crop ra endpoint bên ngoài.

---

## 4. Nguyên tắc Privacy-by-Design

1. **Không nhận diện danh tính sinh trắc học:** Hệ thống dùng `Global ID` ẩn danh (`G105`) và vector ngoại hình quần áo/phương tiện tạm thời, **không chạy nhận diện khuôn mặt** và không lưu thông tin định danh cá nhân.
2. **TTL cho Vector Đặc trưng:** Embedding trong bộ nhớ Qdrant/USearch tự động hết hạn sau TTL cấu hình (ví dụ `2–24 giờ`), không lưu trữ vĩnh viễn đặc trưng hình ảnh không cần thiết.
3. **Che mờ tùy chọn trên UI:** Giao diện WebSocket truyền tọa độ trừu tượng lên **2D Tactical Map**; nếu hiển thị crop video cảnh báo cho Operator, có thể bật tùy chọn làm mờ vùng khuôn mặt trước khi lưu ảnh bằng chứng.
4. **Phân tách Privacy theo môi trường cho Cloud Decision API:** Áp dụng chặt cờ `PRIVACY_MODE=strict` (mục 3.6) để không bao giờ đẩy ảnh camera riêng tư lên endpoint Free Tier có điều khoản dùng dữ liệu huấn luyện.
