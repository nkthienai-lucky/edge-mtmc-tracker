# 09 — Error Conventions, Structured Logging & Operational Runbooks

> **Tài liệu liên quan:** [06 — Data Contracts & API](./06-DATA-CONTRACTS-AND-API-SPEC.md) · [08 — Evaluation & Testing](./08-EVALUATION-TESTING-AND-ROADMAP.md) · [LESSONS.md](../LESSONS.md) · [Workspace CONVENTIONS.md](https://github.com/nkthienai-lucky/AI-Engineer-CV-Roadmap/blob/main/CONVENTIONS.md)

Tài liệu này quy định **chuẩn mã lỗi thống nhất**, **định dạng log JSON bảo mật**, **phát hiện lỗi im lặng của CV/Tracking**, và **7 Runbook xử lý sự cố từng bước** cho toàn hệ thống `edge-mtmc-tracker`.

---

## 1. Quy ước Mã lỗi Chuẩn (`CV_<SUBSYSTEM>_<NNN>`)

Mọi exception nghiệp vụ, bản tin lỗi qua API/WebSocket và trường `error_code` trong JSON log đều tuân thủ định dạng:

`CV_<SUBSYSTEM>_<3-DIGIT>`

- **Phân cấp mức độ nghiêm trọng (Severity):**
  - **`P0` (Critical):** Dừng dịch vụ / mất dữ liệu / GPU OOM / sai lệch kiến trúc (`sm_120` mismatch) — cần can thiệp ngay.
  - **`P1` (High):** Mất một luồng camera, đứt kết nối `NATS`/`Qdrant`, tụt độ chính xác quantize hoặc trễ `P95 > SLA` — hệ thống tự thử kết nối lại nhưng phải cảnh báo.
  - **`P2` (Medium):** Suy giảm cục bộ (1 frame hỏng, 1 vector sai chuẩn, webhook chậm) — bỏ qua đơn vị lỗi và ghi counter Prometheus.
  - **`P3` (Low):** Lỗi phía client gọi API (`400`, `404`, `429`).

### Bảng Danh mục Mã lỗi đầy đủ

| Error Code | Subsystem | Mô tả lỗi | Severity | HTTP / Exit | Retryable | Chính sách phục hồi (Fail-Open / Fail-Closed) |
|---|---|---|---|---|---|---|
| `CV_INGEST_001` | Ingest | Mất kết nối hoặc timeout luồng RTSP / Video từ `MediaMTX` | `P1` | Health `degraded` | Có (Exp backoff `1s→30s`) | Giữ Batched Worker sống, reconnect stream lỗi tự động |
| `CV_INGEST_002` | Ingest | Frame decode hỏng / corrupt bitstream / zero-byte frame | `P2` | Skip frame | Có (Frame tiếp theo) | Bỏ frame hỏng, tăng `ingest_corrupt_frames_total` |
| `CV_INGEST_003` | Ingest | FPS thực tế tụt `< 50%` `target_fps` liên tục `> 10s` | `P1` | Health `degraded` | Tự phục hồi | Bật frame-skipping + mở rộng `C-BIoU` $\beta_2$ |
| `CV_INGEST_004` | Ingest | Kích thước frame thay đổi đột ngột so với Calibration | `P1` | Skip ROI/Homography | Không | Vô hiệu hóa tạm phép chiếu Homography để tránh sai tọa độ |
| `CV_MODEL_001` | Model | Lỗi kiến trúc CUDA SM (`sm_120` mismatch) hoặc TensorRT engine không tương thích | `P0` | Exit `1` | Không | **Fail-Closed:** Dừng worker ngay, rebuild `.engine` từ `.onnx` |
| `CV_MODEL_002` | Model | Không tải được file `.pt` / `.onnx` / `.engine` hoặc checksum lệch | `P0` | Exit `1` | Không | **Fail-Closed:** Dừng khởi động Edge Worker |
| `CV_MODEL_003` | Model | `CUDA Out Of Memory` (OOM) hoặc VRAM vượt trần an toàn | `P0` | Exit `1` / Restart | Có (Giảm batch) | Giải phóng cache, hạ `max_batch` hoặc chuyển Shared Worker |
| `CV_MODEL_004` | Model | `INT8` / Model Regression Gate không đạt (`Δ HOTA > 1.5%`) | `P1` | Eval Exit `2` | Không | Chặn promote engine `INT8`, fallback về `FP16` |
| `CV_MODEL_005` | Model | Tensor đầu ra chứa `NaN`/`Inf` hoặc bbox ngoài biên bất thường | `P2` | Skip frame | Có | Bỏ qua kết quả frame lỗi, giữ trạng thái Kalman dự đoán |
| `CV_TRACK_001` | SCT | Ma trận hiệp phương sai Kalman suy biến / `NaN` | `P2` | Reset tracklet | Không | Đóng `local_id` lỗi, khởi tạo lại tracklet sạch |
| `CV_TRACK_002` | SCT | Bbox đầu vào không hợp lệ ($w \le 0$ hoặc $h \le 0$) | `P2` | Drop box | Không | Lọc bỏ trước khi đưa vào `C-BIoU` |
| `CV_TRACK_003` | SCT | Ước lượng `CMC` Affine suy biến (thiếu điểm nền hoặc scale bất thường) | `P2` | Fallback Identity $I$ | Có | Bỏ qua `CMC` cho frame hiện tại (dùng ma trận đơn vị) |
| `CV_TRACK_004` | SCT | Số track đồng thời vượt trần `MAX_ACTIVE_TRACKS` | `P1` | Evict oldest lost | Tự phục hồi | Cắt tỉa sớm `lost_tracks` cũ nhất |
| `CV_MTMC_001` | MTMC | Embedding sai số chiều (`dim != expected`) hoặc chuẩn L2 $= 0$ | `P2` | Drop keyframe | Không | Bỏ keyframe lỗi, giữ keyframe trước đó của tracklet |
| `CV_MTMC_002` | MTMC | Lỗi truy vấn / upsert vector vào `Qdrant` / `USearch` | `P1` | Degraded / Rebuild | Có | Khôi phục gallery từ danh sách tracklet active trong RAM |
| `CV_MTMC_003` | MTMC | Lệch đồng hồ giữa 2 Edge Node vượt ngưỡng (`> 500 ms`) | `P1` | Cảnh báo + Nới ST | Không | Nới biên $[t_{\min}, t_{\max}]$ tạm thời và bắn alert kiểm tra NTP |
| `CV_MTMC_004` | MTMC | File `camera_topology.yaml` lỗi cú pháp hoặc thiếu ma trận H | `P0` | Exit `1` | Không | **Fail-Closed** lúc khởi động Central Server |
| `CV_MTMC_005` | MTMC | Cửa sổ `active_tracks` vượt giới hạn TTL / RAM tăng cao | `P1` | Force TTL Evict | Tự phục hồi | Ép evict các tracklet quá hạn để bảo vệ RAM |
| `CV_BUS_001` | Bus | Mất kết nối tới `NATS JetStream` / `Valkey` / `EMQX` | `P1` | Local ring buffer | Có (Backoff) | Edge giữ tối đa `200` keyframes trong RAM buffer chờ nối lại |
| `CV_BUS_002` | Bus | Consumer Lag vượt `5,000` messages hoặc P95 latency `> 50 ms` | `P1` | Drop stale updates | Tự phục hồi | Ưu tiên giữ `keyframes` + `alerts`, bỏ qua `updates` quá cũ |
| `CV_BUS_003` | Bus | Bản tin JSON sai schema `schema_version` | `P2` | Dead-letter log | Không | Bỏ qua message hỏng, ghi log cảnh báo có rate-limit |
| `CV_RULE_001` | Rules | Bùng phát cảnh báo nghi ngờ False Alarm Storm (`> N alerts/phút/cam`) | `P1` | Auto-Mute / Cooldown | Tự phục hồi | Tự động tăng `T_confirm` tạm thời và cảnh báo Operator |
| `CV_RULE_002` | Rules | Polygon ROI không hợp lệ (`< 3` đỉnh hoặc tự cắt) | `P3` | HTTP `400` | Không | Từ chối cập nhật ROI qua API |
| `CV_RULE_003` | Rules | Gửi Webhook cảnh báo ra ngoài thất bại | `P2` | Retry queue (3x) | Có | Lưu DB nội bộ và thử lại bất đồng bộ |
| `CV_API_001` | API | Tham số truy vấn hoặc payload đầu vào sai định dạng | `P3` | HTTP `400` | Không | Trả JSON lỗi chuẩn |
| `CV_API_002` | API | Không tìm thấy `global_id`, `cam_id` hoặc `alert_id` | `P3` | HTTP `404` | Không | Trả JSON lỗi chuẩn |
| `CV_API_003` | API | Vượt giới hạn truy vấn / số lượng kết nối WebSocket | `P3` | HTTP `429` | Có (`Retry-After`) | Từ chối bớt kết nối mới |
| `CV_API_004` | API | Central Server quá tải hoặc mất kết nối `Qdrant`/`NATS`/`SQLite` | `P1` | HTTP `503` | Có | Báo `degraded` trên `/health` |
| `CV_CLOUD_001` | Cloud *(v2)* | `gemini-decision-1` timeout/429 hoặc bị chặn bởi `PRIVACY_MODE=strict` | `P2` | Fallback local | Có (Nếu 429) | **Fail-Open:** Giữ nguyên quyết định của Rule Engine cục bộ |

### Cấu trúc JSON Error Response chuẩn trên FastAPI

```json
{
  "error": {
    "code": "CV_API_002",
    "message": "Global track G999 không tồn tại hoặc đã hết hạn TTL",
    "severity": "P3",
    "retryable": false,
    "trace_id": "tr_8f3a1c02",
    "details": {
      "global_id": "G999"
    }
  }
}
```

---

## 2. Quy chuẩn Structured JSON Logging & Bảo mật Log

Mọi dịch vụ (`edge/`, `central/`, `eval/`) phải xuất log ra `stdout` dưới dạng **1 dòng JSON trên mỗi sự kiện** (tương thích Docker log driver, Loki và Grafana).

### 2.1. Schema Log chuẩn

```json
{
  "ts_iso": "2026-12-07T13:15:02.418Z",
  "level": "ERROR",
  "service": "edge-node",
  "edge_node_id": "edge-box-01",
  "cam_id": "cam_02",
  "frame_id": 4820,
  "trace_id": "tr_19ab04c2",
  "error_code": "CV_INGEST_001",
  "msg": "RTSP stream read timeout after 5000ms; scheduling reconnect",
  "latency_ms": 5001.2,
  "suppressed_count": 42,
  "context": {
    "rtsp_url": "rtsp://***:***@10.10.2.15:554/h264",
    "attempt": 3,
    "backoff_sec": 4
  }
}
```

### 2.2. Bốn quy tắc bắt buộc khi ghi Log

1. **Cấm log theo từng frame ở cấp `INFO`/`DEBUG` trong Production:**  
   Vòng lặp 15–30 FPS × 4 camera tạo `60–120` frame/giây. Chỉ log thống kê tổng hợp định kỳ mỗi `10 giây` hoặc `30 giây` (`fps`, `reid_skip_ratio`, `active_tracks`, `vram_mb`).
2. **Rate-Limited Error Aggregation (Chống ngập đĩa khi lỗi lặp):**  
   Với mọi lỗi xảy ra trong vòng lặp frame (như `CV_INGEST_002`, `CV_TRACK_002`, `CV_BUS_001`), logger phải áp dụng cửa sổ gộp theo khóa `(cam_id, error_code)`: chỉ ghi ra tối đa **1 dòng log mỗi `10 giây`**, các lần lặp ở giữa cộng dồn vào trường `suppressed_count`.
3. **Mandatory Secret & Credential Scrubbing:**  
   Trước khi serialize JSON, mọi chuỗi URL/header đi qua hàm `scrub_secrets()`:
   - RTSP/HTTP credentials: `rtsp://user:pass@host` → `rtsp://***:***@host`
   - NATS / MQTT / Valkey / Postgres DSN: `nats://user:pass@host`, `valkey://:pass@host`, `postgres://user:pass@host` → che phần mật khẩu bằng `***`
   - Bearer & API keys (`Authorization`, `Qdrant`, `Cloudflare`, `GEMINI_API_KEY`): `Bearer <token>` / `api-key: <token>` → `[REDACTED]`
4. **Giới hạn xoay vòng Log (Log Rotation):**  
   Trong `ops/docker-compose.yml`, cấu hình logging driver cho mọi container: `max-size: "50m"`, `max-file: "3"`.

---

## 3. Phát hiện "Lỗi Im Lặng" trong Computer Vision (Silent Failures)

Khác với phần mềm web thường báo `500`, hệ thống CV rất hay gặp lỗi **không crash nhưng kết quả Tracking sai hoàn toàn**. Cần giám sát 5 dấu hiệu sau qua Prometheus + `/health`:

| Lỗi im lặng | Biểu hiện quan sát | Chỉ số tự động phát hiện (Health Counter) |
|---|---|---|
| **Camera màn hình đen / đóng băng hình** | Detector trả `0` box liên tục nhưng RTSP vẫn mở | So sánh `frame_hash` hoặc `MAD(frame_t, frame_{t-1}) < 0.5` trong `> 30s` |
| **Vỡ track hàng loạt (*ID Explosion*)** | Số `local_id` mới tạo/phút tăng vọt dù lượng detection ổn định | `new_track_rate / avg_active_detections > 0.5` liên tục |
| **Suy biến Re-ID (*Embedding Collapse*)** | Các đối tượng khác nhau có cosine similarity đều `> 0.95` (do chuẩn hóa sai mean/std hoặc hỏng export ONNX) | Theo dõi phân phối mean/std pairwise cosine trên batch keyframe |
| **Chiếu Homography văng ra vô cực** | Điểm chân box nằm gần đường chân trời khiến $(X, Y)$ văng ra hàng km | Kẹp vùng tọa độ hợp lệ của bản đồ 2D; đếm `homography_out_of_bounds_total` |
| **Lệch đồng hồ giữa các Edge Node** | `dt = t_cam2 - t_cam1 < 0` làm Spatio-Temporal Graph chặn sạch mọi cặp ghép | Kiểm tra chênh lệch `edge_ts_ms` vs `central_recv_ms` qua `edge.heartbeat` |

---

## 4. Operational Runbooks (`RB-01` đến `RB-07`)

### RB-01: Mất kết nối RTSP / Đóng băng khung hình (`CV_INGEST_001`)
- **Triệu chứng:** Alert `edge_fps == 0` hoặc `CV_INGEST_001` lặp lại trên 1 `cam_id`.
- **Kiểm tra nhanh:**
  ```bash
  docker compose -f ops/docker-compose.yml logs --tail=50 mediamtx
  grep CV_INGEST logs/edge_worker.jsonl | tail -n 20
  curl -s http://localhost:9101/metrics | grep -E "edge_fps|ingest_corrupt"
  ```
- **Xử lý:**
  1. Kiểm tra lại đường dẫn file test / luồng RTSP trên `MediaMTX` bằng `ffprobe` (không dán mật khẩu RTSP vào ticket/log).
  2. Nếu do decoder treo trên 1 frame lỗi, xác nhận cơ chế `read_timeout_ms=5000` tự đóng và mở lại tiến trình `FFmpeg NVDEC` / `PyNvVideoCodec` cho riêng stream lỗi.
  3. Kiểm tra `Central` đã tự hết hạn `active_tracks` của camera mất kết nối sau TTL chưa để tránh treo box "ma" trên 2D Map.

### RB-02: GPU OOM hoặc Peak VRAM vượt `6.5 GiB` trên `RTX 5060` (`CV_MODEL_003`)
- **Triệu chứng:** Edge Worker báo `CV_MODEL_003`, hoặc `nvidia-smi` báo VRAM `> 6,656 MiB`.
- **Kiểm tra nhanh:**
  ```bash
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  ```
- **Xử lý:**
  1. Hạ `imgsz` của Detector từ `960` xuống `640` hoặc chuyển `yolo11s` → `yolo11n` / `DEIMv2-Nano` trên các camera mật độ thưa.
  2. Xác nhận đã chạy TensorRT **`FP16`** thay vì PyTorch `FP32`.
  3. Xác nhận chỉ có **1 tiến trình Native WSL2 Batched Worker** đang chạy (tránh mở nhầm 4 tiến trình/CUDA context rời làm ngốn VRAM WDDM).

### RB-03: Lỗi `Blackwell sm_120` hoặc TensorRT `.engine` không tương thích (`CV_MODEL_001`)
- **Triệu chứng:** Edge Worker thoát ngay khi khởi động (`Exit 1`) với `CV_MODEL_001` / `no kernel image is available`.
- **Kiểm tra nhanh:**
  ```bash
  .venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability(0))"
  ```
- **Xử lý:**
  1. Xóa file `.engine` cũ được chép từ máy khác và biên dịch lại tại chỗ từ `.onnx` bằng Python `trt.Builder` (`ops/export_trt.py`):
     ```bash
     .venv/bin/python -m ops.export_trt --task detect --onnx models/yolo11s.onnx --precision fp16 --engine-out models/yolo11s_fp16.engine
     ```
  2. Nếu lỗi từ PyTorch wheel cũ, cài lại đúng bản hỗ trợ `cu128+` trên Python `3.12` cho kiến trúc `(12, 0)`.
  3. Ghi chú vào `LESSONS.md` nếu gặp phiên bản driver/TRT cụ thể có bug mới.

### RB-04: Tụt chất lượng sau lượng tử hóa `INT8` (`CV_MODEL_004`)
- **Triệu chứng:** Script `eval/bench_edge.py` báo `Δ HOTA > 1.5%` hoặc `Recall` vật thể nhỏ trên `VisDrone-MOT` giảm mạnh khi dùng engine `INT8`.
- **Xử lý:**
  1. Kiểm tra lại tập calibration 500 ảnh có chứa đủ mẫu vật thể nhỏ/ban đêm hay bị thiên lệch sang ban ngày.
  2. Chuyển sang **Mixed-Precision (`INT8` backbone + `FP16` Detect Head)** trong `ops/export_trt.py`.
  3. Nếu `Δ HOTA` vẫn `> 1.5%`, giữ `FP16` làm engine mặc định (theo [ADR-003](./adr/ADR-003-rtx5060-blackwell-and-edge-runtime.md)) và ghi lại kết quả vào `STATUS.md` + `LESSONS.md`.

### RB-05: Nghẽn `NATS JetStream` & Central `P95 Latency > 50 ms` (`CV_BUS_002`)
- **Triệu chứng:** Consumer lag trên stream `MTMC` tăng liên tục, độ trễ từ lúc Edge phát đến lúc cập nhật 2D Map trễ nhiều giây.
- **Kiểm tra nhanh:**
  ```bash
  docker compose -f ops/docker-compose.yml exec nats nats stream info MTMC
  curl -s http://localhost:8000/metrics | grep central_match_latency_ms
  ```
- **Xử lý:**
  1. Kiểm tra kích thước `Qdrant` collection (`active_global_tracks`): nếu không evict các tracklet cũ, truy vấn và tính ma trận chi phí chậm dần. Hạ `gallery_ttl_sec` (ví dụ từ `300s` xuống `120s`).
  2. Giảm tần suất gửi `mtmc.updates` từ mỗi frame xuống micro-batch `5 Hz` (`200 ms`) tại Edge.
  3. Bật chế độ ưu tiên tiêu thụ `mtmc.keyframes` trước `mtmc.updates` khi lag `> 5,000`.

### RB-06: Lệch đồng hồ giữa các Edge Node phá vỡ Spatio-Temporal Graph (`CV_MTMC_003`)
- **Triệu chứng:** `MTMC IDF1` tụt mạnh trên môi trường thực tế đa máy, log xuất hiện `CV_MTMC_003` (`clock skew > 500ms`).
- **Xử lý:**
  1. Kiểm tra dịch vụ `chrony` / `systemd-timesyncd` trên từng Edge Box/máy chủ.
  2. Tạm thời kích hoạt `st_clock_slack_ms` để nới biên $[t_{\min} - \delta, t_{\max} + \delta]$ cho cặp camera bị lệch đến khi đồng bộ NTP xong.

### RB-07: Bão báo động giả ngoài trời do mưa / bóng nắng / đèn xe (`CV_RULE_001`)
- **Triệu chứng:** `CV_RULE_001` kích hoạt, Operator đánh dấu nhiều `false_positive` qua `PATCH /api/v1/alerts/{id}`.
- **Xử lý:**
  1. Tăng `min_track_age_frames` từ `10` lên `20` và tăng `T_confirm` trong cấu hình ROI bị nhiễu.
  2. Kiểm tra kích thước tối thiểu `min_box_area_px` cho ROI đó để loại bỏ lá cây/côn trùng gần ống kính.
  3. Xuất các clip gây báo giả làm bộ test hồi quy cho `tests/unit/test_rules_state_machine.py`.

---

## 5. Kỷ luật Postmortem

Mỗi khi xảy ra lỗi `P0`/`P1` hoặc phát hiện lỗi im lặng làm sai lệch kết quả Tracking:
1. Xử lý sự cố theo Runbook tương ứng và thêm test hồi quy (Unit hoặc Integration) để lỗi không tái diễn.
2. Ghi 1 mục mới vào [LESSONS.md](../LESSONS.md) theo đúng cấu trúc `What happened / Why / Next time`.
