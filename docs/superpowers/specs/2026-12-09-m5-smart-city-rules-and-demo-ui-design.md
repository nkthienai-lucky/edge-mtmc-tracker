# Design Spec — Milestone M5: Smart City Rules & Demo UI

- **Ngày lập:** `2026-12-09`
- **Trạng thái:** `Approved (Passed Gatekeeper Audit — 0 Critical, 0 Major)`
- **Phạm vi:** Milestone `M5` (Tuần 10–11 theo [08 — Evaluation, Testing & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md))
- **Tài liệu nền tảng:** [STATUS.md](../../../STATUS.md) · [LESSONS.md](../../../LESSONS.md) · [01 — PRD & Scope](../../01-PRD-AND-SCOPE.md) · [06 — Data Contracts & API Spec](../../06-DATA-CONTRACTS-AND-API-SPEC.md) · [07 — Smart City Analytics & Anti-False-Alarm](../../07-SMART-CITY-ANALYTICS-AND-ANTI-FALSE-ALARM.md) · [08 — Evaluation & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md) · [09 — Error Conventions](../../09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Đến hết Milestone `M4` (`edge-mtmc-tracker @ 1de093c`), hệ thống đã hoàn tất Edge pipeline (`TensorRT 10.16 FP16`, `FFmpeg NVDEC`, `Lazy Quality Gate`, `ResNet34-VeRi776`, 4-stream `15-min` soak `29.50 FPS/stream`, `8.30 KB/s/cam`), đường nóng `Central MTMC` (`NATS JetStream` + `Qdrant` + `ST Graph`, `Online P95 = 6.03 / 6.25 ms`, `18.00 ms` dưới tải 4 luồng), và API `/health`, `/metrics`, `/api/v1/tracks/global*`, `/api/v1/search/reid`, `/api/v1/cameras/topology`, `WS /ws/live-map` (hiện trả `new_alerts: []`).

**Khoảng trống hiện tại để hoàn chỉnh hệ thống sản phẩm Edge-MTMC Smart City (`M5`):**
1. **Chưa có Smart City Rule Engine (`analytics/`):** Chưa có hình học ROI (`pixel` / `world`), tách biệt đúng 2 tầng động học theo camera-tracklet `(cam_id, local_id)` và hợp nhất FSM theo `global_id`, 4 rule state machines (`IllegalParking`, `Intrusion` + `VirtualFence` định hướng, `Loitering` dung sai gián đoạn không double-count, `AbandonedObject` kèm `DualRateMOD`), và bộ lọc chống báo động giả 3 tầng (`Track Persistence`, `Temporal Hysteresis + Local Ambient Flow`, `Cross-Cam Global-ID Dedup + Storm Auto-Mute CV_RULE_001`).
2. **Chưa có Warm DB & Alert Lifecycle (`central/`):** Chưa có `SQLite WAL` persistence cho `CAMERAS`, `LOCAL_TRACKLETS`, `GLOBAL_TRACKS`, `ALERTS` an toàn với MTMC merge; chưa có các endpoint `PUT /api/v1/cameras/{cam_id}/rois`, `GET /api/v1/alerts`, `PATCH /api/v1/alerts/{alert_id}`, `POST /api/v1/analytics/candidates`; `WS /ws/live-map` chưa đẩy `new_alerts` an toàn đa client; chưa có `WebhookDispatcher` async thread-safe retry 3 lần (`CV_RULE_003`).
3. **Chưa có 2D Tactical Map Demo UI & Replay `.rrd` (`central/static/index.html`, `eval/export_rerun.py`):** Chưa có giao diện web 2D thời gian thực cho operator quan sát bản đồ chiến thuật (chống DOM XSS & zero-span), vẽ/cập nhật ROI trực tiếp, ack / đánh dấu false alarm, kiểm tra hành trình `global_id`, và chưa có script đo benchmark Anti-False-Alarm trên cả `gt_mtmc.txt` lẫn `YOLO11s` detections thực (`eval/bench_rules.py` với KPI `>= 70%` giảm false alarm) hay xuất replay Rerun `.rrd`.

---

## 2. Phương án cân nhắc, Mục tiêu & Ranh giới

### 2.1. Quyết định thiết kế chính
| Hạng mục | Phương án cân nhắc | Lựa chọn đã chốt | Lý do & Ranh giới |
|---|---|---|---|
| **Tách tầng động học vs Global FSM** | Đưa mọi observation `global_id` chung vào 1 cửa sổ trượt vs **Tách 2 tầng: Kinematics + Layer-1 Persistence theo `(cam_id, local_id)` / FSM Dedup theo `(dedup_subject_key, rule_type, dedup_zone_key)`**. | **Tách 2 tầng: Kinematics per `(cam_id, local_id)` + Global Dedup FSM** | Đo thực tế trên `Town01-O-day` cho thấy cùng 1 xe chiếu từ `C01..C04` lệch nhau `median=1.677m, P90=3.198m, max=8.44m`. Tách tầng loại bỏ 100% nhiễu nhảy tọa độ liên camera và ngăn 2 camera ghi đè hysteresis/clock của nhau. |
| **Ngôn ngữ & Stack Demo UI** | React/Vite build step (`ui/node_modules`) vs **Single-page HTML5 `<canvas>` + Vanilla JS (DOM-safe) + CSS thuần** tại `central/static/index.html`. | **Zero-build `central/static/index.html` offline hoàn toàn** | Không cần Node.js/CDN trong container `ops/Dockerfile.central` (`python:3.12-slim`), tải tức thì qua `GET /` / `GET /ui`, hoạt động air-gapped 100%, giữ ảnh Docker nhẹ `< 250 MB`. |
| **Warm Persistence DB** | PostgreSQL ngoài vs `DuckDB` vs **Python stdlib `sqlite3` (`WAL` mode + thread-safe lock)** trong `central/db.py`. | **Stdlib `sqlite3` (`WAL` + `RLock`, hỗ trợ `:memory:` & file path)** | Khớp `docs/06` (*SQLite cho v1 local*), không thêm container mới vào Compose, giữ backward-compatibility 100% cho `create_app()` mặc định (`sqlite_path=None` -> `:memory:`). |
| **Đồng bộ Lock & MTMC Merge** | Gọi SQLite/Rules trong `TrackStore._lock` vs **Lock tách rời có thứ tự (`TrackStore._lock` ≠ `RuleEngine._lock` ≠ `WarmDatabase._lock`, không bao giờ lồng ngược chiều) + `rebound_aliases` + atomic `merge_global_track`**. | **Lock tách rời + Alias path-compression + Atomic DB merge** | Giữ `Central P95 <= 50 ms`; ngăn race TOCTOU khi `apply_keyframe` merge giữa chừng và ngăn `ON DELETE CASCADE` xóa nhầm `local_tracklets` khi đổi `global_id`. |
| **Phân phối `new_alerts` qua `WS /ws/live-map`** | 1 `deque` toàn cục `.pop()` vs **Bounded Ring Buffer kèm monotonic `seq` + per-connection cursor `last_seq`**. | **Bounded Ring Buffer (`maxlen=512`) + per-connection cursor** | Mọi browser tab và integration test kết nối đồng thời đều nhận đủ `new_alerts` theo đúng thứ tự, không mất alert, bộ nhớ cố định O(1). |
| **Dual-Rate MOD (`analytics/dual_rate_mod.py`)** | `cv2.createBackgroundSubtractorMOG2` đơn tốc độ vs **Dual-Learning-Rate EMA (`alpha_fast=0.05`, `alpha_slow=0.0005`) với lazy `import cv2` + suppression xe đang chạy/đậu & edge-energy ghost filter**. | **Dual-Rate EMA (lazy `cv2`) + Track Suppression** | Tránh lỗi MOG2 nuốt vật tĩnh sau ~500 frame trước `T_abandon=20–30s`; lọc xe hơi dừng ở ngã tư để không biến thành blob vật bỏ quên; giữ `analytics/` chạy được bên trong CPU `Dockerfile.central`. |
| **Rerun `.rrd` Export** | Đưa `rerun-sdk` vào `Dockerfile.central` vs **Chỉ đặt `rerun-sdk>=0.22.0` trong `pyproject.toml` phục vụ `eval/export_rerun.py`**. | **Chỉ cài ở host `pyproject.toml`** | Đã kiểm chứng `uv pip install --dry-run "rerun-sdk>=0.22.0"` giải cleanly sang `rerun-sdk==0.45.0` không đụng pin CUDA 12.8/TRT 10.16. |

### 2.2. Goals (Phải đạt)
1. **G1 — Geometry, 3-Layer Anti-False-Alarm FSM & 4 Rules (`analytics/`):**
   - `analytics/geometry.py`: Polygon & Polyline validation (`CV_RULE_002` nếu polygon `< 3` đỉnh sau khi gọt đỉnh đóng vòng trùng, fence `< 2` đỉnh, có đỉnh lặp/chập, cạnh gập 180°, tự cắt / self-intersecting, diện tích `<= 1e-6`, `NaN`/`Inf`/`bool`), `point_in_polygon`, `segments_cross`, `polyline_crossed_directed`, `point_to_polygon_distance`.
   - `analytics/state_machine.py`: Thread-safe `RuleEngine` (`threading.RLock()`): Layer 1 Persistence per `(cam_id, local_id)` (`>= 10` frames OR `>= 800 ms`), Layer 2 FSM (`IDLE -> PENDING -> CONFIRMED -> COOLDOWN -> RESOLVED`) + hysteresis (`enter=2`, `exit=3`) + `rebind_global_id` kèm alias forwarding + `on_track_closed` / empty-frame tick cleanup, Layer 3 Cross-Camera `global_id` dedup và per-cam Storm Auto-Mute (`CV_RULE_001`).
   - `analytics/rules.py`: 4 rule chuẩn (`IllegalParkingRule` với sliding-window per `(cam_id, local_id)` + anchor drift + local/spatial ambient flow anti-jam gate, `IntrusionRule` với `restricted_zone` + `virtual_fence` định hướng có latched post-crossing dwell & reverse-jitter cancel, `LoiteringRule` với gap-tolerant cumulative dwell không double-count khoảng rời vùng, `AbandonedObjectRule` với `10s` owner history + tách rõ đơn vị `world` mét vs `pixel` px + cross-cam proximity dedup).
   - `analytics/dual_rate_mod.py`: `DualRateMODDetector` (`alpha_fast` vs `alpha_slow` kèm tiny foreground leakage + active-track suppression) giữ candidate `> 750–900+ frames` (`> 25–30s`) so với single-rate bị hấp thụ sớm.
2. **G2 — Warm SQLite DB, Webhook Dispatcher & Central Integration (`central/`, `common/schemas.py`, `ops/`):**
   - `common/schemas.py`: `ZoneROISchema`, `CameraROIsUpdateRequest/Response`, `AlertItem` (có `dwell_sec`), `AlertsListResponse`, `AlertPatchRequest`, `AbandonedCandidateItem`, `AbandonedCandidateBatchRequest`, mở rộng `TopologyCameraItem.rois`.
   - `central/db.py`: 4 bảng chuẩn `docs/06` ở chế độ `SQLite WAL` an toàn với MTMC merge (không xóa dây chuyền khi `rebind`), có `dwell_sec` và guard monotonicity ở upsert.
   - `central/webhooks.py`: `WebhookDispatcher` chỉ tạo `asyncio.Queue` / `httpx.AsyncClient` / task bên trong `start()` (`lifespan`), enqueue thread-safe (`asyncio.to_thread` compatible via lock + `call_soon_threadsafe`), retry 3 lần với backoff, log `CV_RULE_003` khi thất bại, optional `HMAC-SHA256`.
   - `central/api.py` & `central/store.py`: `PUT /api/v1/cameras/{cam_id}/rois`, `GET /api/v1/alerts`, `PATCH /api/v1/alerts/{alert_id}`, `POST /api/v1/analytics/candidates`, `WS /ws/live-map` đẩy `new_alerts`, chuyển tiếp `apply_closed` / `evict_expired` / `ev.objects == []` / `rebind_global_id` tới `RuleEngine` & `WarmDatabase`, startup ROI hydration (`YAML defaults <- DB overrides`), `ops/Dockerfile.central` & `ops/docker-compose.yml` mount thư mục rules an toàn.
3. **G3 — 2D Tactical Map Demo UI (`central/static/index.html`):**
   - Phục vụ qua `Path(__file__).resolve().parent / "static" / "index.html"` tại `GET /` và `GET /ui` (mount `/static`), HTML5 Canvas pan/zoom (bảo vệ zero-span bounds + HiDPI `devicePixelRatio`), ROI editor `PUT /api/v1/cameras/{cam_id}/rois`, live WS tracks/trails + pulsing alert halo + tự resync `GET /api/v1/alerts` khi reconnect, Alerts Feed DOM-safe (strict `createElement` + `textContent`, zero `innerHTML`) với nút `ACK` / `False Alarm` (`PATCH`), Global Track Inspector (`encodeURIComponent`, liên kết cả `evidence_meta.owner_global_id` cho alert MOD).
4. **G4 — Benchmark Anti-False-Alarm, Rerun `.rrd`, Integration Test & Docs (`configs/rules/`, `eval/`, `tests/integration/`, `STATUS.md`, `LESSONS.md`):**
   - `configs/rules/synthehicle_town01_rules.yaml` dùng đúng hệ tọa độ `Town01-O-day` (`x ∈ [-9.0, 174.6]`, `y ∈ [101.6, 284.7]`, `10 FPS`).
   - `eval/bench_rules.py` xuất `eval/results/M5_rules_eval.json` đo trên **cả `gt_mtmc.txt` (red-light intersection + cross-cam overlap) lẫn cached `YOLO11s` detections thực (`det_063a048ee68f033f` — có `11,484` noisy person boxes)** + controlled 4-rule/Dual-Rate suite, đạt **`>= 70%` episode-level & frame-level false alarm reduction**, `recall >= 0.95`, `cross_cam_dedup_rate == 1.0`, `dual_rate_retention_frames >= 750`.
   - `eval/export_rerun.py` xuất `eval/results/M5_town01_demo.rrd` đọc đúng `fps` từ `seqinfo.ini`, gọi `rec.save(out)` trước `rec.log(...)`, `rec.flush()`/`disconnect()` trước khi kiểm chứng.
   - `tests/integration/test_m5_rules_ui_e2e.py` kiểm chứng luồng E2E thật qua live FastAPI + NATS + Qdrant + SQLite + WebSocket + HTTP UI + Webhook retry (`5/5 PASSED, 0 skipped`).

### 2.3. Non-Goals & Anti-Goals
- **Non-Goals:** Tier-2 VLM `gemini-decision-1` (`v2`, giữ `ENABLE_DECISION_VERIFIER` ngoài phạm vi v1 theo `docs/07`); Face Recognition / LPR; Rust `edge-rs` / Cloudflare UI.
- **Anti-Goals:**
  - Tuyệt đối không cài `torch`, `tensorrt`, `opencv-python`, hay `rerun-sdk` vào `ops/Dockerfile.central` (`central` chạy CPU-only thuần).
  - Không phá vỡ bất kỳ test/contract nào của `M1–M4` (`236` unit + `4` integration phải tiếp tục PASS nguyên vẹn).
  - Không để disk I/O (`SQLite`) hay network I/O (`Webhook`) nằm bên trong `TrackStore._lock`, và không lồng `RuleEngine._lock` ngược chiều `TrackStore._lock`.
  - Không trộn đơn vị `pixel` và `world` mét trong ROI matching hoặc `D_sep`.

---

## 3. Thiết kế Chi tiết từng Thành phần

### 3.1. Geometry & ROI Validation (`analytics/geometry.py`)
1. **Kiểu dữ liệu & Validation (`validate_zone_geometry`):**
   - `ZoneType = Literal["no_parking", "restricted_zone", "virtual_fence", "sensitive_zone", "abandon_zone"]`
   - Kiểm tra cấu trúc điểm: mọi `(x, y)` hữu hạn (`math.isfinite`), không phải `bool`.
   - **Normalization trước khi kiểm tra đa giác:** Nếu là polygon (`zone_type != "virtual_fence"`) và đỉnh cuối trùng khít đỉnh đầu (`math.hypot(x_last - x0, y_last - y0) <= 1e-9`), gọt bớt đỉnh cuối rồi mới kiểm tra `len(vertices) >= 3`.
   - **Từ chối đỉnh lặp / cạnh chiều dài `0`:** Mọi cặp đỉnh bất kỳ trong polygon (hoặc cặp liên tiếp trong polyline, và đỉnh lặp nội tuyến tự chạm tại 1 đỉnh kiểu số 8) có khoảng cách `<= 1e-9` -> `AppError(ErrorCode.CV_RULE_002)`. (Lưu ý: `virtual_fence` với `len >= 2` cũng kiểm tra không có cạnh chiều dài `<= 1e-9` và tổng chiều dài `> 1e-6`).
   - **Kiểm tra gập ngược collinear `180°` ở MỌI cặp cạnh kề (áp dụng cho `len >= 3` trên cả polygon lẫn `virtual_fence`):**
     - Với 2 vector cạnh liên tiếp $\vec{u} = P_i - P_{i-1}$ và $\vec{v} = P_{i+1} - P_i$: chuẩn hóa $\hat{u}, \hat{v}$. Nếu $|\hat{u} \times \hat{v}| \le 10^{-9}$ **VÀ** $\hat{u} \cdot \hat{v} < 0$ (chồng ngược hướng lên nhau) -> `AppError(ErrorCode.CV_RULE_002)`. *(Cho phép thẳng hàng tiến tiếp $\hat{u} \cdot \hat{v} > 0$)*.
   - **Non-zero Area (chỉ polygon):** Tính shoelace có dịch gốc về `v[0]` để tránh mất chính xác số học dấu phẩy động: $|A| > 10^{-6}$, nếu không -> `AppError(ErrorCode.CV_RULE_002)`.
   - **No Self-Intersection (`_segments_intersect`):** Với mọi cặp cạnh không kề $(e_i, e_j)$, kiểm tra giao nhau kể cả tiếp xúc biên / chồng collinear; mọi vi phạm -> `AppError(ErrorCode.CV_RULE_002, details={"zone_id": ..., "reason": ...})` (HTTP `400`).
2. **Phép toán hình học 2D chính xác:**
   - `_orientation(a, b, c)`: Cross-product chuẩn hóa theo chiều dài tích hai cạnh $\epsilon = 10^{-9} \cdot \max(1.0, |b-a| \cdot |c-a|)$.
   - `segments_cross(p0, p1, q0, q1) -> bool`: Giao nhau giữa đoạn `p0-p1` và `q0-q1` (cả proper và boundary/collinear overlap).
   - `polyline_crossed_directed(prev_pt, curr_pt, fence_vertices, direction="any") -> int`:
     - Nếu `math.hypot(curr_pt[0] - prev_pt[0], curr_pt[1] - prev_pt[1]) <= 1e-9`, trả `0`.
     - Tìm đoạn `(a, b)` đầu tiên trong `fence_vertices` cắt `(prev_pt, curr_pt)`. Nếu không có -> trả `0`.
     - Tính dấu pháp tuyến `side = (b.x - a.x)*(curr_pt.y - a.y) - (b.y - a.y)*(curr_pt.x - a.x)` (dương = phía trái đoạn `a->b`, âm = phía phải đoạn `a->b`).
     - Trả về `+1` (`right_to_left` hoặc vào phía `+` khi đi từ `-` sang `+`), `-1` (`left_to_right` từ `+` sang `-`), hoặc dùng tham số `direction: Literal["left_to_right", "right_to_left", "any"]` xác định chiều hợp lệ (`+1` = xâm nhập theo hướng cấu hình, `-1` = đi ngược hướng cấu hình, `0` = không cắt).
   - `point_in_polygon(pt, vertices) -> bool`: Trả `True` nếu `point_to_segment_distance <= 1e-9` trên bất kỳ cạnh nào HOẶC ray-casting chuẩn bên trong.
   - `point_to_polygon_distance(pt, vertices) -> float`: `0.0` nếu trong polygon, ngược lại `min` khoảng cách tới các cạnh.

### 3.2. Anti-False-Alarm 2-Tier / 3-Layer State Machine (`analytics/state_machine.py`)
1. **Dữ liệu chuẩn hóa & An toàn tọa độ kép:**
   - `RuleType = Literal["ILLEGAL_PARKING", "INTRUSION", "LOITERING", "ABANDONED_OBJECT"]`
   - `AlertState = Literal["CONFIRMED", "ACKED", "FALSE_POSITIVE", "RESOLVED"]`
   - `FSMState = Literal["IDLE", "PENDING", "CONFIRMED", "COOLDOWN", "RESOLVED"]`
   - `RuleObservation` (dataclass):
     - `global_id: str`
     - `cam_id: str`
     - `local_id: int`
     - `cls_name: str`
     - `ts_ms: int`
     - `foot_xy: tuple[float, float] | None` (tọa độ pixel nếu có)
     - `world_xy: tuple[float, float] | None` (tọa độ mặt đất mét nếu chiếu thành công; `None` khi OOB!)
     - `coord_space: CoordSpace` (`"pixel" | "world"` ưu tiên chính của tracklet)
     - `bbox_xywh: tuple[float, float, float, float] | None = None`
     - `is_occluded: bool = False`
     - Helper `point_for_zone(zone: ZoneROI) -> tuple[float, float] | None`: nếu `zone.coord_space == "world"` trả `world_xy`; nếu `zone.coord_space == "pixel"` trả `foot_xy`. Nhờ đó **tuyệt đối không trộn** pixel với ROI world (và vẫn hỗ trợ camera có ROI pixel kèm world MTMC!). Nếu kết quả `None` (OOB), coi như không đánh dấu có mặt ở frame đó (`break`/`outside`).
   - `AlertRecord` (dataclass): `alert_id`, `rule_type`, `severity`, `global_id`, `cam_id`, `zone_id`, `state`, `triggered_ts_ms`, `confirmed_ts_ms`, `dwell_sec: float | None`, `evidence_meta: dict[str, Any]`.
2. **Thread Safety & Stale-Alias Resolution (`RuleEngine._lock`):**
   - Toàn bộ các method public của `RuleEngine` (`process_observations`, `evaluate_abandoned_candidates`, `tick_camera`, `rebind_global_id`, `on_track_closed`, `set_camera_rois`, `get_all_rois`) được bảo vệ bởi `self._lock = threading.RLock()`.
   - `self._rebound_aliases: dict[str, tuple[str, int]]` (`old_gid -> (new_gid, rebound_ts_ms)`) với hàm `_resolve_gid(gid)` (path compression, tự dọn TTL): mọi observation mang `old_gid` đến trễ từ thread khác được ánh xạ ngay sang `new_gid`.
3. **Kiến trúc Tách 2 Tầng (Tracklet Member vs Global Dedup FSM):**
   - **Tầng A — Per-Tracklet Kinematics & Persistence (`tracklet_key = (cam_id, local_id)`):**
     - `PersistenceTracker` khóa cứng theo `(cam_id, local_id)`! Yêu cầu `obs_count >= min_persist_frames` (mặc định `10`) **OR** `(ts_ms - first_seen_ms) >= min_persist_ms` (mặc định `800`). Hai đốm nhiễu 5-frame ở 2 camera khác nhau **không** bao giờ cộng dồn để lọt cổng Persistence!
     - Mỗi rule duy trì trạng thái động học riêng cho từng `tracklet_key` (`IllegalParking` 5s window & `pending_anchor_xy`, `Intrusion` `prev_pt` + latched fence crossing, `Loitering` cumulative dwell & `last_obs_ts_ms` monotonic guard) và hysteresis cục bộ (`enter_streak`, `exit_streak` -> `member_active: bool`).
     - Khi `ts_ms <= member.last_obs_ts_ms` (gói out-of-order / clock skew trên cùng tracklet), bỏ qua không cộng `dt_ms`.
   - **Tầng B — Global Dedup FSM (`fsm_key = (dedup_subject_key, rule_type, dedup_zone_key)`):**
     - `dedup_subject_key = resolved_global_id` nếu `dedup_cross_cam=True` (mặc định `True`), ngược lại `f"{cam_id}:{local_id}"`.
     - `dedup_zone_key = zone_id` (với `AbandonedObjectRule` cross-cam MOD blob, thêm gộp proximity thế giới `<= 2.5 m`!).
     - Mỗi thực thể toàn cục giữ bảng `members: dict[tuple[str, int], _MemberProgress]` (chỉ gồm các tracklet cùng `global_id` đang active cho cặp `(rule_type, zone_id)`).
     - `global_condition = any(m.active for m in members.values())`: Camera `C03` nhìn thấy xe ở rìa hoặc bị mất dấu **không** dập tắt trạng thái đang hoạt động của `C01`!
     - **Chuyển trạng thái chính xác của Global FSM:**
       - `IDLE -> PENDING`: khi `global_condition == True`, ghi nhận `triggered_ts_ms`.
       - `PENDING -> IDLE`: chỉ khi `!global_condition` **VÀ** tất cả các `members` đều đã kết thúc gap/exit hysteresis (`all(m.reset_requested for m in members)`).
       - `PENDING -> CONFIRMED`: khi `max(m.progress_ms for m in members) >= confirm_threshold_ms` (và camera không bị Storm Mute `CV_RULE_001`): phát **đúng 1 `AlertRecord`**, lưu `confirmed_ts_ms = ts_ms`.
       - `CONFIRMED -> CONFIRMED`: giữ im lặng trong suốt thời gian còn thành viên thỏa điều kiện (không bắn lặp).
       - `CONFIRMED -> COOLDOWN`: khi `!global_condition` (tất cả thành viên rời vùng / hoàn tất exit hysteresis), đặt `cooldown_until_ms = ts_ms + cooldown_ms`.
       - `COOLDOWN`: trong thời gian `ts_ms < cooldown_until_ms`, **khóa tái kích hoạt** (`COOLDOWN` hấp thụ nhiễu quay lại tức thì); khi `ts_ms >= cooldown_until_ms` và `!global_condition` -> chuyển `RESOLVED` (dọn FSM về `IDLE`, sẵn sàng phát hiện vi phạm hoàn toàn mới nếu sau đó quay lại!).
4. **Cross-Cam Merge (`rebind_global_id`), Close (`on_track_closed`) & Storm Protection (`CV_RULE_001`):**
   - `rebind_global_id(old_gid, new_gid)`: Đặt `_rebound_aliases[old_gid] = new_gid`, chuyển toàn bộ `members` của `old_gid` sang `new_gid`, hợp nhất `state` theo thứ tự ưu tiên `CONFIRMED > COOLDOWN > PENDING > RESOLVED > IDLE`, giữ `min(triggered_ts_ms)`, `max(progress_ms)`, `max(cooldown_until_ms)`. **Không** bao giờ bắn trùng alert khi hợp nhất.
   - `on_track_closed(cam_id, local_id, global_id, ts_ms)`: Xóa dữ liệu động học/persistence của `(cam_id, local_id)` (ngăn ID reuse kế thừa trạng thái cũ & giữ RSS O(1)), gỡ `(cam_id, local_id)` khỏi `members` của `global_id` để FSM tự tiến về `COOLDOWN`/`RESOLVED` nếu không còn camera nào khác đang theo dõi xe.
   - `tick_camera(cam_id, ts_ms)`: Được gọi kể cả khi `TrackletUpdateEvent.objects == []` để thúc đẩy `exit_streak` / `gap_expiry` / `COOLDOWN -> RESOLVED` cho các tracklet vắng mặt trên frame rỗng.
   - **Alert Storm Auto-Mute (`CV_RULE_001`):** Sliding window `[ts_ms - 60_000, ts_ms]` per `cam_id`. Khi số alert xác nhận `>= max_alerts_per_min_per_cam` (mặc định `20`), bật `muted_until_ms[cam_id] = ts_ms + auto_mute_cooldown_ms` (`60_000 ms`), log structured warning `ErrorCode.CV_RULE_001`, kích hoạt callback `on_storm_muted(cam_id)`.

### 3.3. Four Smart City Rules (`analytics/rules.py`)
1. **`IllegalParkingRule` (`ILLEGAL_PARKING`, `severity="medium"`):**
   - Áp dụng cho `zone_type == "no_parking"` khớp `coord_space` và `target_classes` (`{"car", "truck", "bus", "motorcycle"}`).
   - **Động học per `(cam_id, local_id)`:**
     - `window_deque` lưu `(ts_ms, x, y)` trong cửa sổ `displacement_window_ms = 5_000`.
     - Yêu cầu `window_span_ms >= 0.8 * displacement_window_ms` (`4,000 ms`) và `net_disp <= max_displacement` (`0.8 m` world / `15.0 px` pixel).
     - **Anchor Drift Check (chống bò chậm `0.15 m/s` lọt lưới):** Khi vào `PENDING`, chốt `anchor_xy = point_xy`. Suốt thời gian `PENDING`, bắt buộc `||point_xy - anchor_xy|| <= max_anchor_drift` (`2.0 m` world / `40.0 px` pixel); vượt ngưỡng -> bò chậm di chuyển -> reset `IDLE`.
     - Khi đạt `confirm_sec` (`30.0s` mặc định; cho phép cấu hình `30–60s`), `triggered_ts_ms` được neo về thời điểm bắt đầu đứng yên thực tế (`window_oldest_ts_ms`) để thời gian phản ứng đúng `confirm_sec` thay vì trễ thêm `4s`.
   - **Spatially-Local / Queue-Aware Ambient Flow Gate (chống báo giả đèn đỏ & tự triệt tiêu khi 2 xe đỗ bậy):**
     - Chỉ lấy các track hàng xóm trên cùng `cam_id` (1) nằm trong bán kính lân cận `ambient_radius_m = 25.0 m` (world) hoặc `ambient_radius_px = 350 px` (pixel), (2) có ít nhất `>= 1000 ms` lịch sử tốc độ, và (3) **loại trừ** các track đang đứng bên trong chính `no_parking` zone đó (tránh 2 xe đỗ bậy cùng vùng tự chặn nhau!).
     - Xem xét **tắc nghẽn (`traffic_congested = True`)** nếu:
       - Có `>= min_ambient_tracks` (`2`) xe ngoài zone trong bán kính và `median(neighbor_speeds) < congestion_speed_mps` (`1.0 m/s` world / `12.0 px/s` pixel), **HOẶC**
       - Có `>= min_stopped_neighbors` (`2`) xe khác bên ngoài zone đang có tốc độ `< 0.5 m/s` trong bán kính `20.0 m` (chặn được hàng chờ đèn đỏ ngay cả khi làn cắt ngang đang đèn xanh chạy nhanh!).
     - Khi `traffic_congested == True`: với thành viên đang `IDLE` hoặc `PENDING`, coi như không đủ điều kiện dừng vi phạm (`active = False`, hạ tiến độ); nếu thành viên đã `CONFIRMED` trước đó, **không** wipe ngay thành `COOLDOWN` trừ khi xe thực sự di chuyển ra ngoài (`||p - anchor|| > max_anchor_drift`), tránh bắn alert lặp khi kẹt xe thoáng qua!
2. **`IntrusionRule` (`INTRUSION`, `severity="high"`):**
   - **`restricted_zone` (polygon):** Thỏa `point_in_polygon(pt, vertices)` liên tục `>= confirm_sec` (mặc định `1.5s`), qua hysteresis `enter=2, exit=3`.
   - **`virtual_fence` (polyline):**
     - Dùng `polyline_crossed_directed(prev_pt, curr_pt, zone.vertices, direction=zone.params.get("direction", "any"))`.
     - **Latched Post-Crossing State (tách khỏi `enter_hysteresis=2` vốn không hợp với xung 1-frame):**
       - Khi `crossing == +1` (đi đúng hướng xâm nhập vào vùng bảo vệ), đặt `latched_since_ms = ts_ms` (đưa thẳng thành viên vào trạng thái active trên từng frame kế tiếp).
       - Nếu trước khi đạt `confirm_sec` (`1.5s`), tracklet có một xung cắt ngược chiều (`crossing == -1`) hoặc biến mất/rời khỏi phía bảo vệ quá `exit_hysteresis` -> **hủy latch** (chặn rung bbox trên vạch kẻ!).
       - Khi giữ nguyên bên trong vùng bảo vệ `ts_ms - latched_since_ms >= confirm_ms` (`1,500 ms`), FSM xác nhận `INTRUSION`!
3. **`LoiteringRule` (`LOITERING`, `severity="medium"`):**
   - Áp dụng cho `zone_type == "sensitive_zone"`. Trạng thái per `(cam_id, local_id)`:
     - `last_obs_ts_ms`: chỉ xử lý khi `ts_ms > last_obs_ts_ms` (chặn skew ngược).
     - **Kiểm tra gap TRÊN MỌI QUAN SÁT (cả lúc đang ở ngoài VÀ ngay frame đầu vừa quay lại trong vùng):**
       - Nếu từng vào vùng (`last_in_zone_ts_ms is not None`) và `ts_ms - last_in_zone_ts_ms > max_gap_ms` (mặc định `5_000 ms`): lập tức reset `cumulative_dwell_ms = 0`, `last_in_zone_ts_ms = None`, `was_outside = False`, đưa thành viên về `IDLE`!
     - Nếu `in_zone == True`:
       - Nếu đây là điểm vào đầu tiên (`last_in_zone_ts_ms is None`) HOẶC vừa quay lại sau khoảng tạm rời (`was_outside == True`, dù gap `<= max_gap_ms`): **đặt `dt_ms = 0`** (TUYỆT ĐỐI không cộng thời gian đã đứng bên ngoài vào dwell!), đặt `was_outside = False`, cập nhật `last_in_zone_ts_ms = ts_ms`.
       - Nếu đang liên tục trong vùng (`was_outside == False`): `dt_ms = min(max_step_dt_ms, max(0, ts_ms - last_in_zone_ts_ms))` (`max_step_dt_ms = 2_000`), cộng `cumulative_dwell_ms += dt_ms`, cập nhật `last_in_zone_ts_ms = ts_ms`.
     - Nếu `in_zone == False`: đặt `was_outside = True` (tạm dừng đồng hồ, không reset chừng nào `ts_ms - last_in_zone_ts_ms <= max_gap_ms`).
     - Xác nhận `LOITERING` khi tổng `cumulative_dwell_ms >= confirm_ms` (mặc định `45_000 ms`, cấu hình `45–120s`).
4. **`AbandonedObjectRule` (`ABANDONED_OBJECT`, `severity="high"`):**
   - Chạy qua `evaluate_abandoned_candidates(cam_id, ts_ms, candidates, topology=...)` hoặc tracklet tĩnh thuộc `abandon_target_classes` (`{"suitcase", "backpack", "handbag", "box", "package"}`).
   - **Tách rạch ròi đơn vị theo `coord_space`:**
     - Nếu candidate có `world_xy` (hoặc chiếu được `foot_xy` = đáy giữa bbox `((x1+x2)/2, y2)` sang world qua `topology.project_foot_to_world` tại Central):
       - Yêu cầu `required_sep_m = max(min_separation_m, 2.5 * max(world_w_m, world_h_m, 0.0))` (mặc định `min_separation_m = 3.0 m`; nếu không ước lượng được kích thước mét thì dùng `3.0 m`). So sánh trực tiếp với khoảng cách Euclidean tính bằng **mét**.
       - `owner_attach_dist_m = 2.5 m`.
     - Nếu chạy thuần ở `pixel` (`world_xy is None`):
       - Yêu cầu `required_sep_px = max(min_separation_px, 2.5 * max(bbox_w_px, bbox_h_px))` (mặc định `min_separation_px = 60.0 px`).
       - `owner_attach_dist_px = 90.0 px`.
   - **Candidate Owner History (`owner_history_window_ms = 10_000 ms`):**
     - Lưu sliding window vị trí của mọi track thuộc `owner_classes` (mặc định `{"person"}`, cấu hình được) trên mỗi camera.
     - Khi candidate xuất hiện tại `t0`: tìm các owner từng nằm trong bán kính `owner_attach_dist` trong `[t0 - 10_000, t0]`. Nếu `require_prior_owner=True` (mặc định) mà không tìm thấy owner nào -> giữ `IDLE` (loại trừ vật cố định có sẵn trên đường!).
     - Lưu `owner_global_id` gắn kết đầu tiên vào `evidence_meta["owner_global_id"]`. Nếu `owner` quay lại trong bán kính `<= required_sep` trước `confirm_sec` (`20.0–30.0s`) -> tạm dừng/hủy đồng hồ bỏ quên. Khi mọi owner rời xa `> required_sep` đủ `confirm_ms` (`20_000 ms` mặc định) -> xác nhận `ABANDONED_OBJECT`.
   - **Cross-Cam MOD Dedup:** Hai candidate MOD ở 2 camera khác nhau (`C01` và `C02`) nếu đều có `world_xy` cách nhau `<= 2.5 m` sẽ chia sẻ cùng 1 bucket không gian (`spatial_key = f"world:{round(wx/2.5)}_{round(wy/2.5)}"` kèm proximity check) để chống bắn 2 alert cho 1 chiếc túi trong vùng overlap!

### 3.4. Dual-Learning-Rate MOD Detector (`analytics/dual_rate_mod.py`)
1. **Import an toàn:** `import cv2` chỉ nằm trong thân method (`_lazy_cv2()`); module top-level chỉ dùng `numpy` + stdlib -> import sạch sẽ bên trong CPU-only `Central` container không có `opencv-python`.
2. **Thuật toán Dual-EMA (`DualRateMODDetector`):**
   - Tham số: `alpha_fast: float = 0.05`, `alpha_slow: float = 0.0005`, `alpha_slow_fg_leak: float = 0.0001`, `diff_thresh: float = 20.0`, `warmup_frames: int = 30`, `min_area_px: int = 120`, `max_area_px: int = 25_000`, `candidate_min_frames: int = 5`, `track_suppress_iou: float = 0.4`.
   - Frame `gray = cv2.GaussianBlur(cv2.cvtColor(frame, BGR2GRAY), (5, 5), 0).astype(np.float32)`:
     - Frame 0: `B_fast = B_slow = gray.copy()`.
     - Trong `warmup_frames`: hòa trộn `alpha = 0.1` cho cả hai nền, trả `[]`.
     - Sau warmup:
       - `fg_slow = np.abs(gray - B_slow) > diff_thresh`
       - `fg_fast = np.abs(gray - B_fast) > diff_thresh`
       - `static_mask = fg_slow & (~fg_fast)`
       - **Cập nhật nền:** `B_fast = (1 - alpha_fast)*B_fast + alpha_fast*gray`; `B_slow` cập nhật bằng `alpha_slow` trên `~fg_slow` và rò rỉ cực nhỏ `alpha_slow_fg_leak` (`0.0001`) trên `fg_slow` (giữ vật tĩnh bền vững `> 1,500+` frame ở `30 FPS` — hơn `50s` — nhưng vẫn tự tan dần ghost cổ và chống trôi ánh sáng).
       - **Lọc Ghost & Active Track Suppression:**
         - Kiểm tra tỷ lệ gradient (Sobel/Laplacian energy của vùng hiện tại so với vùng nền `B_slow`): nếu `static_mask` có gradient thấp hơn hẳn nền `B_slow` (dấu hiệu xe đang đậu từ đầu mới vừa chạy đi để lại mặt đường trơn!), giảm ưu tiên / loại bỏ.
         - Nhận optional `active_bboxes_xyxy` từ SCT tracker: loại bỏ mọi connected component có `IoU >= track_suppress_iou` với bất kỳ xe hơi/người đang được detect & track!
       - Theo dõi liên frame bằng IoU/khoảng cách tâm -> chỉ phát `DualRateCandidate` khi ổn định `>= candidate_min_frames`.

### 3.5. Schema Contracts (`common/schemas.py`)
Mở rộng `common/schemas.py` bằng chuẩn `NonBoolInt` / `FiniteFloat` (từ chối `bool`/`NaN`/`Inf`):
- `ZoneType = Literal["no_parking", "restricted_zone", "virtual_fence", "sensitive_zone", "abandon_zone"]`
- `AlertRuleType = Literal["ILLEGAL_PARKING", "INTRUSION", "LOITERING", "ABANDONED_OBJECT"]`
- `AlertState = Literal["CONFIRMED", "ACKED", "FALSE_POSITIVE", "RESOLVED"]`
- `AlertAction = Literal["ack", "false_positive"]`
- `ZoneROISchema(BaseModel)`: `zone_id: str = Field(min_length=1)`, `zone_type: ZoneType`, `coord_space: CoordSpace = "world"`, `vertices: list[Point2D]`, `target_classes: list[str] | None = None`, `enabled: bool = True`, `params: dict[str, str | NonBoolInt | FiniteFloat | bool] = Field(default_factory=dict)`. *(Validator ở schema chỉ check cấu trúc `list[Point2D]`, để handler `PUT /rois` check `cam_id` `404 CV_API_002` TRƯỚC khi gọi `validate_zone_geometry` -> `400 CV_RULE_002`!)*
- `CameraROIsUpdateRequest(BaseModel)`: `rois: list[ZoneROISchema] = Field(default_factory=list)`
- `CameraROIsUpdateResponse(BaseModel)`: `schema_version: Literal["1.0"] = "1.0"`, `cam_id: str = Field(min_length=1)`, `rois: list[ZoneROISchema]`
- Mở rộng `TopologyCameraItem` thêm `rois: list[ZoneROISchema] = Field(default_factory=list)`.
- `AlertItem(BaseModel)`: `alert_id`, `rule_type`, `severity`, `global_id`, `cam_id`, `zone_id`, `state`, `triggered_ts_ms`, `confirmed_ts_ms`, `acked_ts_ms: NonBoolInt | None = None`, `ack_note: str | None = None`, `dwell_sec: FiniteFloat | None = None`, `evidence_meta: dict[str, Any] = Field(default_factory=dict)`.
- `AlertsListResponse(BaseModel)`: `schema_version: Literal["1.0"] = "1.0"`, `alerts: list[AlertItem]`, `total: NonBoolInt`.
- `AlertPatchRequest(BaseModel)`: `action: AlertAction`, `note: str | None = Field(default=None, max_length=500)`.
- `AbandonedCandidateItem(BaseModel)`: `blob_id: str = Field(min_length=1)`, `bbox_xyxy: list[FiniteFloat]` (`len == 4, x2 > x1, y2 > y1`), `centroid_xy: Point2D`, `foot_xy: Point2D | None = None`, `world_xy: Point2D | None = None`, `coord_space: CoordSpace = "pixel"`, `area_px: FiniteFloat = Field(gt=0.0)`.
- `AbandonedCandidateBatchRequest(BaseModel)`: `cam_id: str = Field(min_length=1)`, `ts_ms: NonBoolInt = Field(ge=0)`, `candidates: list[AbandonedCandidateItem] = Field(default_factory=list)`.

### 3.6. Warm SQLite Database (`central/db.py`)
1. **Khởi tạo & An toàn đa luồng:**
   - `WarmDatabase(db_path: str | Path = ":memory:")`
   - Nếu khác `":memory:"`: `Path(db_path).parent.mkdir(parents=True, exist_ok=True)`.
   - `sqlite3.connect(..., check_same_thread=False, timeout=5.0)`, chạy `PRAGMA foreign_keys=ON;`; nếu không phải `":memory:"`, chạy thêm `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`. Bảo vệ bằng `self._lock = threading.RLock()`. Cung cấp `close()`.
2. **Schema SQL khớp `docs/06 §2` & an toàn với MTMC merge:**
   - `cameras(cam_id TEXT PRIMARY KEY, name TEXT NOT NULL, zone_type TEXT NOT NULL, homography_3x3 TEXT, rois_polygon TEXT NOT NULL, target_fps REAL NOT NULL, updated_ts_ms INTEGER NOT NULL)`
   - `global_tracks(global_id TEXT PRIMARY KEY, cls_name TEXT NOT NULL, first_seen_ms INTEGER NOT NULL, last_seen_ms INTEGER NOT NULL, last_cam_id TEXT NOT NULL, attributes TEXT NOT NULL, status TEXT NOT NULL)`
   - `local_tracklets(tracklet_uid TEXT PRIMARY KEY, cam_id TEXT NOT NULL, local_id INTEGER NOT NULL, global_id TEXT NOT NULL, cls_name TEXT NOT NULL, start_ts_ms INTEGER NOT NULL, end_ts_ms INTEGER NOT NULL, keyframe_count INTEGER NOT NULL, best_quality_score REAL NOT NULL, status TEXT NOT NULL)` *(Không ràng buộc `ON DELETE CASCADE` trên `global_id` và không FK cứng `cameras` để tránh `IntegrityError`/mất dữ liệu khi chạy không topology hoặc merge `old_gid -> new_gid`)*
   - `alerts(alert_id TEXT PRIMARY KEY, rule_type TEXT NOT NULL, severity TEXT NOT NULL, global_id TEXT NOT NULL, cam_id TEXT NOT NULL, zone_id TEXT NOT NULL, state TEXT NOT NULL, triggered_ts_ms INTEGER NOT NULL, confirmed_ts_ms INTEGER NOT NULL, acked_ts_ms INTEGER, ack_note TEXT, dwell_sec REAL, evidence_meta TEXT NOT NULL)` + index `(rule_type, state, confirmed_ts_ms DESC)` và `(cam_id)`.
3. **Atomic Transaction & Monotonicity:**
   - `upsert_local_tracklet` & `upsert_global_track` dùng guard SQL không để update trễ hơn ghi đè `status = 'closed'` khi `end_ts_ms <= existing`.
   - `merge_global_track(old_gid, new_global_row, tracklet_uids)`: chạy trong **1 transaction duy nhất** (`with self._conn:`):
     1. Upsert `global_tracks` cho `new_global_row.global_id`,
     2. `UPDATE local_tracklets SET global_id = ? WHERE global_id = ?` (hoặc theo `tracklet_uids`),
     3. `UPDATE alerts SET global_id = ? WHERE global_id = ?`,
     4. `DELETE FROM global_tracks WHERE global_id = ?` (chỉ khi không còn `local_tracklets` nào trỏ về `old_gid`).
   - `mark_alert_resolved(alert_id, ts_ms)`: chỉ chuyển sang `"RESOLVED"` nếu `state = 'CONFIRMED'` (không bao giờ ghi đè `"ACKED"` hoặc `"FALSE_POSITIVE"`!).
   - `insert_alert` tự gọi `INSERT OR IGNORE INTO global_tracks` nếu cần, giữ toàn vẹn tuyệt đối cho mọi truy vấn.

### 3.7. Async Thread-Safe Webhook Dispatcher (`central/webhooks.py`)
1. `WebhookDispatcher(urls: list[str], *, secret: str | None = None, max_retries: int = 3, base_backoff_sec: float = 0.2, timeout_sec: float = 3.0, queue_maxsize: int = 1000, transport: httpx.AsyncBaseTransport | None = None)`:
   - **Lifecycle an toàn trong `lifespan`:** `__init__` KHÔNG tạo `asyncio.Queue` hay `httpx.AsyncClient` hay task (an toàn tuyệt đối khi `create_app()` chạy lúc import module hoặc ngoài event loop!).
   - `async def start()`: lưu `self._loop = asyncio.get_running_loop()`, tạo `self._async_queue` / `self._wake_event = asyncio.Event()`, tạo `httpx.AsyncClient(timeout=timeout_sec, transport=transport)`, spawn background `_worker_task`.
   - `async def stop()`: đặt cờ dừng, đánh thức worker, drain phần tử đang chờ hoặc cancel sạch sẽ, đóng `await self._client.aclose()`.
2. **Thread-Safe `enqueue(alert: AlertItem) -> bool`:**
   - Sử dụng `self._buf_lock = threading.Lock()` + `self._pending: deque[AlertItem]` (nếu `len >= queue_maxsize`, reject & tăng drop metric) + `loop.call_soon_threadsafe(self._wake_event.set)` (bọc `try/except RuntimeError` nếu loop đã đóng). Hoạt động 100% an toàn dù gọi từ event loop HTTP, unit test đồng bộ, hay `asyncio.to_thread` của `CentralNATSConsumer`!
3. `_deliver_with_retry(...)`: thử tối đa `max_retries` (`3`) lần với exponential backoff `base_backoff_sec * (2 ** attempt)`. Thành công khi `status_code < 400`. Thất bại sau 3 lần -> structured log `error_code=ErrorCode.CV_RULE_003` + tăng `central_webhook_failures_total`. Đính kèm `X-Webhook-Signature: sha256=<hex>` khi có `secret`.

### 3.8. Central Store, API & Consumer Integration (`central/store.py`, `central/api.py`, `ops/`)
1. **TrackStore Integration (`central/store.py`):**
   - Optional `__init__` kwargs: `rule_engine: RuleEngine | None = None`, `db: WarmDatabase | None = None`, `on_alerts: Callable[[list[AlertRecord]], None] | None = None`, `on_storm_muted: Callable[[str], None] | None = None`, `max_recent_alerts: int = 512`.
   - **Thứ tự thực thi & Không giữ `TrackStore._lock` quanh DB/Rules:**
     - `apply_update`:
       - Ngay cả khi `not ev.objects`: gọi `self._rule_engine.tick_camera(ev.cam_id, ev.ts_ms)` (ngoài `_lock`) để đẩy hysteresis/gap/cooldown cho các tracklet vắng mặt!
       - Khi có `pending_updates`: bên trong `_lock`, thu thập bản sao snapshot `RuleObservation` (mang ĐỦ `global_id`, `cam_id`, `local_id`, `cls_name`, `ts_ms`, `foot_xy`, `world_xy`, `bbox_xywh`), sau đó giải phóng `_lock` và gọi `rule_engine.process_observations(ev.cam_id, ev.ts_ms, observations)` + `db.upsert_*` (ngoài `_lock`).
     - `apply_keyframe`:
       - Nếu `prev_gid is not None and prev_gid != assigned_gid`: gọi `rule_engine.rebind_global_id(prev_gid, assigned_gid)`, cập nhật các recent WS alerts mang `prev_gid`, và gọi `db.merge_global_track(prev_gid, ...)` (tất cả ngoài `TrackStore._lock`).
     - `apply_closed` & `evict_expired`:
       - Thu thập danh sách `(cam_id, local_id, gid, ts_ms)` vừa đóng/hết hạn và gọi `rule_engine.on_track_closed(...)` + `db.upsert_local_tracklet(..., status="closed")` (ngoài `TrackStore._lock`).
   - **Per-Connection WS Cursor:**
     - `_recent_alerts: deque[tuple[int, dict[str, Any]]]` với `_alert_seq: int = 0` và `_recent_alerts_lock` (hoặc dưới `_lock`).
     - `latest_alert_seq() -> int` và `build_ws_snapshot_with_cursor(since_seq: int) -> tuple[LiveMapSnapshot, int]`. Giữ nguyên `build_ws_snapshot() -> LiveMapSnapshot` cho caller cũ.
   - **Topology Response kể cả khi `self._topology is None`:**
     - `get_topology_response()` hợp nhất danh sách `cam_id` từ `self._topology.cameras` và các `cam_id` có ROIs trong `rule_engine` / DB: điền `TopologyCameraItem(..., rois=rois_for_cam)` nếu có camera trong topology HOẶC có ROIs đã lưu (khi cả 2 rỗng vẫn trả `cameras=[]` giữ nguyên `test_api_and_store.py`).
2. **New & Updated FastAPI Endpoints (`central/api.py`):**
   - `GET /`, `GET /ui`: `FileResponse(Path(__file__).resolve().parent / "static" / "index.html")`; mount `/static`.
   - `PUT /api/v1/cameras/{cam_id}/rois`:
     - Nếu `not app.state.enable_rules` -> `AppError(ErrorCode.CV_API_004, ...)` (`503`).
     - Kiểm tra `cam_id`: nếu `topology is not None` và `cam_id not in topology.cameras` -> `AppError(ErrorCode.CV_API_002)` (`404`).
     - Kiểm tra trùng `zone_id` trong cùng payload và chạy `validate_zone_geometry(roi)` trên từng vùng -> lỗi -> `AppError(ErrorCode.CV_RULE_002)` (`400`).
     - Cập nhật atomic vào `rule_engine.set_camera_rois(cam_id, rois)` và `db.upsert_camera_rois(cam_id, rois)`. Trả `CameraROIsUpdateResponse` (`200 OK`).
   - `GET /api/v1/alerts`: Validate enum `rule_type`/`state` (nếu truyền chuỗi lạ -> `400 CV_API_001`), `limit` trong `[1, 500]`, `since_ms >= 0`. Truy vấn `db.list_alerts(...)` -> `AlertsListResponse`.
   - `PATCH /api/v1/alerts/{alert_id}`: Nhận `AlertPatchRequest`. Lấy alert hiện tại -> không thấy -> `404 CV_API_002`. Map `ack -> ACKED`, `false_positive -> FALSE_POSITIVE`. **Chỉ tăng `central_false_positives_total` khi `prev_state != "FALSE_POSITIVE"` và `new_state == "FALSE_POSITIVE"`** (idempotent khi bấm lặp!).
   - `POST /api/v1/analytics/candidates`: Nếu `not enable_rules` -> `503 CV_API_004`. Check `cam_id` (`404 CV_API_002` nếu `topology` set và thiếu `cam_id`). Chiếu `foot_xy` sang `world_xy` qua `topology` nếu `world_xy is None`. Gọi `store.evaluate_abandoned_candidates(...)`, trả `AlertsListResponse`.
   - **Startup ROI Hydration Precedence:** Trong `create_app()` / `create_app_from_env()`, nếu `RULES_CONFIG_PATH` tồn tại (kiểm tra `is_file()`, nếu được set rõ mà không tồn tại thì raise lỗi rõ ràng) -> load default ROIs vào `RuleEngine`, SAU ĐÓ nạp `db.load_all_camera_rois()` và **ghi đè per-`cam_id`** các camera đã có chỉnh sửa trong `SQLite` để ROI người dùng chỉnh trên UI sống sót qua restart container!
3. **Docker & Compose (`ops/Dockerfile.central`, `ops/docker-compose.yml`, `.gitignore`, `pyproject.toml`):**
   - `ops/Dockerfile.central`: Thêm `"httpx>=0.27.0"`, `RUN mkdir -p /app/data`, `COPY analytics/ /app/analytics/`. Không GPU wheels, không `opencv-python`, không `rerun-sdk`.
   - `ops/docker-compose.yml`: Mount thư mục `${CENTRAL_RULES_DIR_HOST_PATH:-../configs/rules}:/app/config/rules:ro` (tránh lỗi Docker tự tạo thư mục nếu file không tồn tại!) + `./data/central:/app/data`, đặt `RULES_CONFIG_PATH=/app/config/rules/synthehicle_town01_rules.yaml`, `CENTRAL_SQLITE_PATH=/app/data/central.db`.
   - `.gitignore`: Bổ sung `*.db`, `*.db-wal`, `*.db-shm`, `*.sqlite*`, `*.rrd`.
   - `pyproject.toml`: Bổ sung `"rerun-sdk>=0.22.0"` (đã có `"httpx>=0.27.0"`).

### 3.9. 2D Tactical Map Demo UI (`central/static/index.html`)
- **Single-File Zero-Build + Strict DOM XSS Safe:**
  - Tuyệt đối không dùng `.innerHTML` hay inline `onclick="..."` với chuỗi dữ liệu (dùng `document.createElement` + `.textContent` + `addEventListener`, đường dẫn dùng `encodeURIComponent(...)`).
  - Canvas HiDPI (`devicePixelRatio` + `ResizeObserver`), auto-fit bounds bảo vệ zero-span (`max(span, 20.0)`, fallback `[0, 100] x [0, 100]` khi DB rỗng), deduplicate ROI dùng chung `zone_id` khi vẽ, Draw ROI mode chặn save khi `< 3` đỉnh polygon (hoặc `< 2` đỉnh `virtual_fence`).
  - WebSocket tự nhận giao thức `ws://` / `wss://` theo `location.protocol`, reconnect backoff, và trong `ws.onopen` luôn re-fetch `GET /api/v1/alerts` để bù mọi alert lỡ lúc rớt mạng.
  - Pulsing red halo cho `global_id` có alert `CONFIRMED`; click alert / track gọi `GET /api/v1/tracks/global/{id}` (với alert `mod:*`, hỗ trợ chuyển sang `evidence_meta.owner_global_id` nếu có).

### 3.10. Benchmark Anti-False-Alarm, Config & Rerun `.rrd` (`configs/rules/`, `eval/`)
1. `configs/rules/synthehicle_town01_rules.yaml`:
   - Đặt ngưỡng chuẩn `docs/07` + ROI ví dụ theo đúng không gian tọa độ đo được từ `Town01-O-day/gt_mtmc.txt` (`x ∈ [-9.0, 174.6]`, `y ∈ [101.6, 284.7]`, `10.0 FPS`), gồm ít nhất 4 vùng đại diện (`no_parking`, `restricted_zone`, `virtual_fence`, `sensitive_zone`) tương thích trực tiếp với replay demo.
2. `eval/bench_rules.py`:
   - Đo công bằng trên **2 tập dữ liệu độc lập** + báo cáo chi tiết từng kịch bản (cả **episode-level** lẫn **frame-level** để tránh ngụy biện strawman):
     1. **Real `Synthehicle Town01-O-day` (`1,800 frames @ 10 FPS`, `C01..C04`):**
        - **(a) `gt_mtmc.txt` Red-Light Queue & Cross-Cam Overlap:** 36 điểm dừng chờ đèn đỏ / giao lộ đông + nhiều camera cùng nhìn (`16,340` concurrent obs). So sánh baseline thô (chỉ check tốc độ/vùng không persistence/local-ambient-flow/cross-cam-dedup) vs 3-Layer RuleEngine.
        - **(b) Cached `YOLO11s` Detections (`det_063a048ee68f033f` + `ImprovedSCTTracker`):** Chứa `11,484` noisy false-positive `person` detections (`conf p50=0.193`) + vehicle tracks đi qua ROI; đo chính xác số **false-alarm episodes** và **false-alarm events** của baseline so với RuleEngine (`Persistence + Hysteresis + Cross-Cam Dedup`).
     2. **Controlled 4-Rule & Dual-Rate MOD Adversarial Suite:** Đủ 4 kịch bản đúng (`TP`) và kịch bản gây nhiễu (`FP` bẫy): `IllegalParking` (xe đỗ lẻ vs kẹt xe), `Intrusion` (`restricted_zone` + `virtual_fence` cắt vào vs rung ngoài vạch), `Loitering` (rời vùng `4s` rồi quay lại đạt `45s` vs rời `8s > 5s`), `AbandonedObject` bằng `DualRateMODDetector` vs `SingleRate` (trên clip tổng hợp `1,000 frames @ 30 FPS`, túi giữ sáng mask `>= 750` frames vượt `T_abandon = 25s`, owner rời `> 3.0m` vs owner quay lại).
   - Lọc mọi dòng không hữu hạn (`math.isfinite`) khi đọc `gt_mtmc.txt`.
   - Xuất `eval/results/M5_rules_eval.json` chứa `git_sha` và assert pass gates: `episode_false_alarm_reduction_pct >= 70.0`, `frame_false_alarm_reduction_pct >= 70.0`, `true_event_recall >= 0.95`, `cross_cam_dedup_rate == 1.0`, `dual_rate_retention_frames >= 750`, `rule_eval_p95_ms <= 5.0`.
3. `eval/export_rerun.py`:
   - Đọc `fps` gốc từ `seqinfo.ini` (mặc định `10.0` cho `Town01-O-day`), dùng `rec = rr.RecordingStream("edge_mtmc_m5")`, gọi `rec.save(out_rrd)` **trước** `rec.log(...)`.
   - Log tĩnh (`static=True`) ROI polygons khép kín (`verts + [verts[0]]`) và camera origins; per-frame `rec.set_time("frame", sequence=frame_idx)` + `rec.set_time("sim_time", duration=sec)` để log `rr.Points2D` / `rr.LineStrips2D` / `rr.Boxes2D(mins=..., sizes=...)` / `rr.TextLog`. Cuối cùng gọi `rec.flush()` và `rec.disconnect()` trước khi xác nhận file tồn tại (`> 0 bytes` & magic header Rerun hợp lệ).

---

## 4. Kế hoạch Kiểm chứng & Tiêu chí Nghiệm thu M5

| Cổng kiểm chứng | Lệnh / Kịch bản | Ngưỡng bắt buộc |
|---|---|---|
| **Unit Tests** | `uv run pytest tests/unit -q` | Tất cả `236` test cũ + unit tests mới (`geometry`, `state_machine`, `rules`, `dual_rate_mod`, `db`, `webhooks`, `api_rules`) **PASS 100%, 0 skipped** |
| **Lint** | `uv run ruff check .` | `All checks passed!` |
| **CPU-only Central Docker** | `docker build -f ops/Dockerfile.central` + smoke `/health`, `GET /`, `PUT /rois`, `GET /alerts`, `PATCH /alerts/{id}`, `POST /analytics/candidates` | Build sạch không GPU wheels; HTTP `200`/`400`/`404` đúng chuẩn |
| **Anti-False-Alarm Eval** | `uv run python eval/bench_rules.py --out-json eval/results/M5_rules_eval.json` | **`episode_false_alarm_reduction_pct >= 70.0%`**, `recall >= 0.95`, `cross_cam_dedup_rate == 1.0`, `dual_rate_retention_frames >= 750`, `rule_eval_p95_ms <= 5.0` |
| **Rerun Export** | `uv run python eval/export_rerun.py --out-rrd eval/results/M5_town01_demo.rrd --max-frames 400` | Xuất `.rrd` hợp lệ kèm magic bytes Rerun (`RRF2`), mở phát không lỗi |
| **Live Integration E2E** | `uv run pytest tests/integration -v` (gồm `test_m5_rules_ui_e2e.py` + 4 test cũ) | **5/5 PASSED (0 skipped)**: Central + NATS + Qdrant + SQLite + 4-Rule triggers + Cross-cam dedup + MTMC merge rebind + WS `new_alerts` + ROI `400 CV_RULE_002` + Alert `PATCH` + `Webhook` 3x retry (`CV_RULE_003`) + HTML UI `200 OK` |
