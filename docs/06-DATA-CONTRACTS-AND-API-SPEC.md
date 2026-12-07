# 06 — Data Contracts, Storage & API Specification

> **Tài liệu liên quan:** [02 — Architecture](./02-ARCHITECTURE.md) · [05 — Edge Optimization](./05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md) · [07 — Smart City Analytics](./07-SMART-CITY-ANALYTICS-AND-ANTI-FALSE-ALARM.md)

---

## 1. Hợp đồng bản tin Edge → Central (`NATS JetStream`)

Mọi Edge Worker giao tiếp với Central Server thông qua 3 subject **`NATS JetStream`** chuẩn hóa *(có thể chuyển sang `Valkey` hoặc `EMQX` ở v2)*. Thiết kế ưu tiên **JSON gọn + vector `float16` mã hóa Base64** (vector **`512-dim float16`** khớp `OSNet-AIN`/`ResNet18-IBN` tốn `1,024 bytes` thô / `1,368 bytes` Base64).

### 1.1. Subject `mtmc.updates` (Quỹ đạo định kỳ từ SCT)
Phát theo nhịp `5–10 Hz` (gom theo micro-batch `100–200 ms` để giảm round-trip):

```json
{
  "schema_version": "1.0",
  "event_type": "tracklet.update",
  "cam_id": "cam_01",
  "edge_node_id": "edge-box-01",
  "frame_id": 1420,
  "ts_ms": 1733570123450,
  "fps": 15.0,
  "objects": [
    {
      "local_id": 12,
      "cls_id": 0,
      "cls_name": "person",
      "conf": 0.89,
      "bbox_xywh": [412.5, 198.0, 68.0, 174.0],
      "foot_xy": [446.5, 372.0],
      "world_xy": [12.45, 8.30],
      "is_occluded": false
    }
  ]
}
```

---

## 4. Hợp đồng mở rộng `v2` (`Post-M5` Optional)

- **On-Demand Edge Crop Fetch (cho Tier-2 `gemini-decision-1`):** Để bảo toàn nguyên tắc *Zero Raw Video Upstream* ở luồng `15–30 FPS`, Edge giữ vòng đệm crop JPEG trong RAM (`TTL = 30s`) và chỉ phục vụ qua `GET /edge/crops/{cam_id}/{local_id}/{frame_id}` khi Central yêu cầu xác minh cảnh báo hoặc gỡ ca MTMC mấp mé.
- **Asynchronous Retroactive Merge (`global_id.merged`):** Khi Tier-2 MTMC Tie-Breaker xác nhận 2 Global ID là cùng 1 đối tượng sau `100–500 ms`, Central không chặn đường nóng `<= 50 ms` mà phát sự kiện `global_id.merged` (`{source_global_id, target_global_id, confidence}`) để UI/DB hợp nhất bất đồng bộ.

### 1.2. Subject `mtmc.keyframes` (Chỉ gửi khi Lazy Quality Gate PASS)

```json
{
  "schema_version": "1.0",
  "event_type": "tracklet.keyframe",
  "cam_id": "cam_01",
  "local_id": 12,
  "cls_name": "person",
  "frame_id": 1420,
  "ts_ms": 1733570123450,
  "trigger_reason": "TRACK_BIRTH",
  "quality_score": 0.87,
  "occlusion_iou": 0.02,
  "emb_dim": 512,
  "emb_dtype": "float16",
  "emb_norm": "l2",
  "emb_b64": "AAAA..."
}
```
- `trigger_reason` nhận một trong 4 giá trị: `"TRACK_BIRTH"`, `"OCCLUSION_RECOVERY"`, `"QUALITY_REFRESH"`, `"EXIT_ROI"`.

### 1.3. Subject `mtmc.lifecycle` (Đóng Track & Heartbeat)

```json
{
  "schema_version": "1.0",
  "event_type": "tracklet.closed",
  "cam_id": "cam_01",
  "local_id": 12,
  "start_ts_ms": 1733570101200,
  "end_ts_ms": 1733570134900,
  "total_frames": 482,
  "keyframes_sent": 5
}
```
*(Khi Edge đang bật `MOD Motion Gate` ở chế độ nghỉ cảnh tĩnh, Edge gửi bản tin `edge.heartbeat` mỗi `5 giây` kèm `motion_active: false`, `fps`, `vram_mb` để Central phân biệt nút nghỉ với nút chết).*

---

## 2. Mô hình lưu trữ dữ liệu tại Central Server

Hệ thống tách làm **2 tầng lưu trữ**:
- **Hot State (`Qdrant` Filter-Aware HNSW / `USearch` + In-Memory Window):** Giữ các tracklet đang hoạt động trong cửa sổ trượt $\Delta W$ (ví dụ 120 giây gần nhất) và collection **`Qdrant`** (`512-dim` cosine, payload index trên `cam_id`, `cls_name`, `ts_ms`) để đạt độ trễ matching `P95 <= 50 ms`. Tracklet hết TTL tự động bị xóa khỏi Qdrant. *(`FAISS` chỉ dùng cho offline evaluation nếu cần.)*
- **Warm Persistence (`SQLite` / `DuckDB` cho v1 local):** Lưu lịch sử Global Tracks, mối liên kết xuyên camera và danh sách cảnh báo Smart City.

### Sơ đồ quan hệ dữ liệu cốt lõi

```mermaid
erDiagram
    CAMERAS ||--o{ LOCAL_TRACKLETS : captures
    GLOBAL_TRACKS ||--o{ LOCAL_TRACKLETS : merges
    GLOBAL_TRACKS ||--o{ ALERTS : triggers
    CAMERAS {
        string cam_id PK
        string name
        string zone_type
        json homography_3x3
        json rois_polygon
        float target_fps
    }
    LOCAL_TRACKLETS {
        string tracklet_uid PK
        string cam_id FK
        int local_id
        string global_id FK
        string cls_name
        bigint start_ts_ms
        bigint end_ts_ms
        int keyframe_count
        float best_quality_score
        string status
    }
    GLOBAL_TRACKS {
        string global_id PK
        string cls_name
        bigint first_seen_ms
        bigint last_seen_ms
        string last_cam_id
        json attributes
        string status
    }
    ALERTS {
        string alert_id PK
        string rule_type
        string severity
        string global_id FK
        string cam_id
        string state
        bigint triggered_ts_ms
        bigint confirmed_ts_ms
        json evidence_meta
    }
```

---

## 3. Đặc tả API (`FastAPI` REST + WebSocket)

Mặc định chạy tại `http://localhost:8000`.

### 3.1. REST Endpoints

| Method & Path | Mục đích | Tham số / Payload chính | Response chính |
|---|---|---|---|
| `GET /health` | Kiểm tra trạng thái sống & kết nối `NATS`/`Qdrant` | — | `{"status": "ok", "active_global_tracks": 14, "gallery_size": 128}` |
| `GET /metrics` | Export metrics chuẩn Prometheus | — | Plaintext Prometheus exposition format |
| `GET /api/v1/tracks/global` | Truy vấn danh sách Global ID đang hoạt động hoặc lịch sử | `?status=active&cls=person&since_ms=...` | Danh sách `global_id`, `cam_history`, `world_path`, `last_seen_ms` |
| `GET /api/v1/tracks/global/{global_id}` | Chi tiết hành trình xuyên camera của 1 Global ID | `global_id` | Chuỗi `local_tracklets` theo thời gian + tọa độ 2D trên bản đồ |
| `POST /api/v1/search/reid` | Tìm kiếm đối tượng xuyên camera bằng ảnh crop hoặc vector | Upload ảnh hoặc vector `emb_b64` + `top_k` + `time_range` | Top-`k` `global_id` khớp nhất kèm cosine score & camera xuất hiện |
| `GET /api/v1/cameras/topology` | Lấy cấu hình camera, ROI và đồ thị chuyển tiếp không-thời gian | — | JSON danh sách camera, ma trận H và các cạnh `[t_min, t_max]` |
| `PUT /api/v1/cameras/{cam_id}/rois` | Cập nhật vùng ROI (vùng cấm đỗ, vùng xâm nhập, exit zone) | JSON danh sách polygon | `200 OK` đồng bộ tới Rule Engine / Edge |
| `GET /api/v1/alerts` | Lấy danh sách sự kiện cảnh báo Smart City | `?rule_type=ILLEGAL_PARKING&state=CONFIRMED` | Danh sách cảnh báo có kèm `global_id`, bằng chứng & thời gian |
| `PATCH /api/v1/alerts/{alert_id}` | Operator xác nhận hoặc đánh dấu False Alarm (`ack` / `false_positive`) | `{"action": "false_positive", "note": "..."}` | Cập nhật trạng thái phục vụ đo tỷ lệ False Alarm thực tế |

### 3.2. WebSocket Real-Time (`WS /ws/live-map`)

Đẩy snapshot tọa độ 2D mặt đất và sự kiện mới lên giao diện **2D Tactical Map** ở nhịp `5–10 Hz`:

```json
{
  "ts_ms": 1733570123500,
  "active_tracks": [
    {
      "global_id": "G105",
      "cls_name": "person",
      "cam_id": "cam_02",
      "world_xy": [14.2, 6.8],
      "trail": [[12.1, 8.0], [13.0, 7.5], [14.2, 6.8]]
    }
  ],
  "new_alerts": [
    {
      "alert_id": "alt_9912",
      "rule_type": "LOITERING",
      "global_id": "G105",
      "cam_id": "cam_02",
      "dwell_sec": 42.5
    }
  ]
}
```

---

## 4. Hợp đồng mở rộng `v2` (`Post-M5` Optional)

- **On-Demand Edge Crop Fetch (cho Tier-2 `gemini-decision-1`):** Để bảo toàn nguyên tắc *Zero Raw Video Upstream* ở luồng `15–30 FPS`, Edge giữ vòng đệm crop JPEG trong RAM (`TTL = 30s`) và chỉ phục vụ qua `GET /edge/crops/{cam_id}/{local_id}/{frame_id}` khi Central yêu cầu xác minh cảnh báo hoặc gỡ ca MTMC mấp mé.
- **Asynchronous Retroactive Merge (`global_id.merged`):** Khi Tier-2 MTMC Tie-Breaker xác nhận 2 Global ID là cùng 1 đối tượng sau `100–500 ms`, Central không chặn đường nóng `<= 50 ms` mà phát sự kiện `global_id.merged` (`{source_global_id, target_global_id, confidence}`) để UI/DB hợp nhất bất đồng bộ.
