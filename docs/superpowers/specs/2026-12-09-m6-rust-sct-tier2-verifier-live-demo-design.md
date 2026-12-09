# Design Spec — Milestone M6 (`v2` Phase A): Rust `PyO3` SCT Core, Tier-2 `gemini-decision-1` Verifier & `go2rtc` Live Demo Stack

- **Ngày lập:** `2026-12-09`
- **Trạng thái:** `Approved (Passed Gatekeeper Audit — 0 Critical, 0 Major)`
- **Phạm vi:** Milestone `M6` — Phần lõi hiệu năng & vận hành live của pha `v2 (Post-M5)` theo [ADR-005](../../adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md), [06 — Data Contracts §4](../../06-DATA-CONTRACTS-AND-API-SPEC.md), [07 — Smart City Analytics §3.6](../../07-SMART-CITY-ANALYTICS-AND-ANTI-FALSE-ALARM.md), và [10 — Polyglot & Zero-Copy](../../10-ZERO-COST-RUST-GO-GPU-ZEROCOPY-ARCHITECTURE.md). *(Phần Cloud `$0/tháng` Cloudflare Workers/D1/R2/Tunnel tách gọn vào `M7`.)*
- **Tài liệu nền tảng:** [STATUS.md](../../../STATUS.md) · [LESSONS.md](../../../LESSONS.md) · [06 §4](../../06-DATA-CONTRACTS-AND-API-SPEC.md) · [07 §3.6](../../07-SMART-CITY-ANALYTICS-AND-ANTI-FALSE-ALARM.md) · [09 — Errors](../../09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md) · [10 — Polyglot](../../10-ZERO-COST-RUST-GO-GPU-ZEROCOPY-ARCHITECTURE.md) · [ADR-005](../../adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Sau khi hoàn tất pha **`v1` (`M0–M5`, `edge-mtmc-tracker @ 9117825`)**, toàn bộ hệ thống từ `FFmpeg NVDEC → TRT 10.16 FP16 → C-BIoU/NSA Kalman → Lazy Re-ID → NATS → Qdrant → 4-Rule Anti-False-Alarm → SQLite WAL → 2D Tactical Map UI → Rerun .rrd` đã đạt `317` unit tests + `5/5` integration tests.

**Bốn khoảng trống pha `v2 (Post-M5)` được hoàn thiện trong `M6` để hệ thống chạy live trọn vẹn và đạt đúng chuẩn thiết kế `docs/06`, `docs/07`, `docs/10`, `ADR-005`:**
1. **Rust `PyO3` SCT Core (`crates/sct-rs`):** Chuyển `C-BIoU + NSA Kalman + SciPy-exact Crouse (2016) LSAP + Warp` sang Rust (`edge_mtmc_sct_rs`) vừa hỗ trợ hàm đơn lẻ vừa có `PyRustSCTCore` chạy 1 lần qua ranh giới FFI mỗi camera-frame, giữ parity `f64` tuyệt đối với Python và hoàn tất dòng cuối **Bảng 4 (`STATUS.md`)**.
2. **Edge On-Demand Crop Ring Buffer (`edge/crop_buffer.py`):** Giữ crop BGR gọn nhẹ trong RAM (`TTL = 30s`) và chỉ nén JPEG lười khi Central kéo qua HTTP (`GET /edge/crops/{cam_id}/{local_id}/{frame_id|latest}`), giữ đường `15–30 FPS` trên Edge hoàn toàn không tốn CPU nén JPEG ở frame thường và giữ *Zero Raw Video Upstream* trên NATS.
3. **Central Tier-2 Semantic Decision Verifier & `global_id.merged` (`central/verifier.py`, `central/store.py`):** Xác minh bất đồng bộ bằng `gemini-decision-1` (`POST /v1beta/decisions`) cho cảnh báo + giải ca MTMC vùng chi phí mấp mé (`tau_online < cost <= tau_online + margin` hoặc Hungarian contention), hợp nhất nguyên tử có kiểm soát khóa đa tầng (`_merge_lock` → Associator → Qdrant `_shadow` → Store → RuleEngine → WarmDB) và đẩy `global_id.merged` qua `WS /ws/live-map`.
4. **`go2rtc` Live Video UI & 1-Command Launcher (`ops/go2rtc.yaml`, `ops/run_live_demo.sh`):** Cắm `go2rtc` (MSE/WS + JPEG fallback) qua same-origin proxy tại `central/api.py` (`/go2rtc/...`) hiển thị 4 luồng camera live ngay cạnh 2D Tactical Map UI (vẫn vượt qua gate air-gap không chứa URL `http://` cứng), khởi chạy trọn gói chỉ bằng 1 lệnh `./ops/run_live_demo.sh`.

---

## 2. Quyết định Kiến trúc & Ranh giới

| Hạng mục | Phương án cân nhắc | Lựa chọn đã chốt | Lý do & Ranh giới |
|---|---|---|---|
| **Thuật toán LSAP & Tuyến tính trong Rust** | Dùng crate `pathfinding` (`Ord` integer, khác thứ tự tie) + Cholesky vs **Port trực tiếp Crouse (2016) shortest-augmenting-path LSAP (y hệt `scipy/optimize/_lsap.cpp`) + 4×4 LU Gaussian Elimination với Partial Pivoting (fallback `(S + 1e-6 I)` LU -> 4×4 Jacobi SVD `pinv`)**. | **Port thuần Rust thuật toán SciPy LSAP + 4×4 LU + IEEE `-0.0` norm** | Bảo đảm parity `max \|bbox_diff\| <= 1e-6` & khớp 100% `local_id` trên mọi ma trận hòa chi phí của `VisDrone2019-MOT-val`; không lệch Pivot với `np.linalg.solve` trên ma trận bất đối xứng/nhiễu. |
| **Granularity PyO3 & Guard AST `tracking/sct/`** | Chỉ bọc hàm nhỏ (`160+` FFI call/batch) vs **Xuất cả hàm đơn lẻ (`compute_*`, `linear_match`, `PyKalmanEngine`) VÀ `PyRustSCTCore` stateful (1 FFI call/frame), nạp lười qua `tracking/sct/rust_backend.py`**. | **Dual-level PyO3 + lazy `rust_backend` + `RuntimeError` chuẩn (CẤM import `common` trong `tracking/sct/`)** | `tests/unit/test_improved_tracker.py` kiểm tra AST `tracking/sct/*.py` cấm tuyệt đối import `common`; `PyRustSCTCore` cắt chi phí GIL/FFI khi chạy batch 4 luồng, còn `cbiou.py`/`kalman.py` giữ nguyên bảo toàn 100% test allowlist cũ. |
| **Packaging `crates/sct-rs` vs `pyproject.toml` & Docker** | Đưa `maturin` build vào `dependencies` bắt buộc của root `pyproject.toml` vs **Giữ `[tool.uv] package = false`, thêm optional `[project.optional-dependencies] rust = ["maturin>=1.7.0"]` + `crates/sct-rs/pyproject.toml` tách riêng (`pyo3 = "0.28"`, `numpy = "0.28"` lockstep) + chặn `crates/`, `target/`, `.cargo/`, `*.whl` trong `.dockerignore`**. | **Optional extra `[rust]` + `.dockerignore` chặn `crates/`/`target/`** | `uv sync` và CI/Docker không có `rustc` vẫn chạy 100% trơn tru; cặp `pyo3 0.28` (đã cache sẵn `0.28.3`) + `numpy 0.28` tương thích hoàn hảo `Python 3.12.16` & `numpy 2.5.5` C-API v2; không gửi hàng GB `target/` vào Docker context. |
| **Gọi `gemini-decision-1` & `PRIVACY_MODE=strict`** | Nhúng SDK nặng hoặc mở cửa Free Tier mọi endpoint vs **Pure `httpx.AsyncClient` gọi `POST /v1beta/decisions` (`"model": "gemini-decision-1"`) + `ChoiceQuestion.criteria` bắt buộc + chặn `PRIVACY_MODE=strict` cho cả Free Tier Gemini lẫn external `openai_compat` (trừ khi `ALLOW_PUBLIC_DEMO_VERIFIER=true`)**. | **Pure `httpx` + Privacy Guard toàn diện (`CV_CLOUD_001`)** | Không tăng thêm package cho `Dockerfile.central`; khớp 100% OpenAPI `v1beta/decisions`; không rò rỉ dữ liệu camera riêng tư ra Free Tier hay server LLM ngoài. |
| **Edge Crop HTTP Server & Nén JPEG** | Nén `cv2.imencode` đồng bộ trong GPU `_process_batch_sync` vs **Lưu mảnh BGR crop nhỏ trong RAM `EdgeCropBuffer` (`TTL=30s`) và chỉ nén JPEG lười khi Central gọi `GET /edge/crops/...`**. | **Lazy JPEG encode trong HTTP handler (`EdgeCropServer`)** | Giữ tốc độ đường nóng GPU Edge (`29.50 FPS/stream`) không bị CPU `imencode` làm trễ; frame không bị gọi sẽ bị evict miễn phí sau 30s. |
| **UI Video Proxy (`go2rtc`) & Air-Gap AST** | Browser gọi chéo cổng `http://localhost:1984` (lỗi CORS/Tunnel & vi phạm test cấm `https?://` trong `index.html`) vs **Same-origin proxy `/go2rtc/api/ws` & `/go2rtc/api/frame.jpeg` qua Central FastAPI tới `GO2RTC_INTERNAL_URL=http://go2rtc:1984` + `ops/go2rtc.yaml` bật `api.origin: "*"` & `#transport=tcp`**. | **Same-origin Central Proxy (`/go2rtc/...`) + `UIConfigResponse.go2rtc_url = "/go2rtc"`** | Chạy xuyên suốt localhost, LAN, lẫn Cloudflare Tunnel (`M7`), không đụng CORS, và giữ `central/static/index.html` sạch 100% khỏi chuỗi literal `http://`/`https://` theo `tests/unit/test_demo_ui.py:72`. |

---

## 3. Thiết kế Chi tiết từng Thành phần

### 3.1. Rust `PyO3` SCT Core (`crates/sct-rs/` & `tracking/sct/`)
1. **Cấu hình Crate & Build (`crates/sct-rs/`):**
   - `crates/sct-rs/Cargo.toml`:
     - `[lib] name = "edge_mtmc_sct_rs", crate-type = ["cdylib"]`
     - `pyo3 = { version = "0.28", features = ["extension-module"] }`
     - `numpy = "0.28"` (khớp lockstep `0.28` với `pyo3`, hỗ trợ NumPy 2 C-API v2 trên Python 3.12 + `numpy 2.5.5`).
     - Zero crate C/OpenSSL (`lib.rs`, `cbiou.rs`, `kalman.rs`, `lsap.rs`, `tracker.rs` thuần Rust).
   - `crates/sct-rs/pyproject.toml`: `[build-system] requires = ["maturin>=1.7,<2.0"], build-backend = "maturin"`, `[project] name = "edge-mtmc-sct-rs", requires-python = ">=3.12"`.
   - Root `pyproject.toml`: giữ `[tool.uv] package = false`, thêm `[project.optional-dependencies] rust = ["maturin>=1.7.0"]`.
   - `.dockerignore`: bổ sung `crates/`, `target/`, `**/target/`, `.cargo/`, `*.whl`, `*.so`.
   - `.gitignore`: bổ sung `target/`, `*.whl`, `.maturin/`, `*.pyd`.
2. **Hàm & Class Xuất sang Python (`edge_mtmc_sct_rs`):**
   - **Validation đồng nhất:** Từ chối mọi `bool`/`np.bool_`/object array chứa `bool`, mọi `NaN`/`Inf`, kiểm tra đúng shape (`(N, 4)`, `(8,)`, `(8, 8)`, `(2, 3)`) và raise `PyTypeError` / `PyValueError` tương ứng với Python.
   - **`lsap.rs` — Port chính xác `scipy/optimize/_lsap.cpp` (Crouse 2016):**
     - Xử lý hình chữ nhật `(n, m)` tự động (nếu `n > m` vẫn giải trên bản chuẩn hóa hoặc giữ đúng nhánh augmenting-path của Crouse theo chiều nhỏ hơn để khớp tie-breaking 100% với `scipy.optimize.linear_sum_assignment`!). Kiểm chứng bằng **matrix có nhiều ô chi phí trùng nhau** như `[[1e6, 0.5, 0.5], [0.5, 1e6, 0.5], [0.5, 0.5, 1e6]]` so trực tiếp với SciPy.
   - **`cbiou.rs`:** `compute_iou_matrix`, `compute_biou_matrix` (giữ nguyên center-preserving expansion và `_LARGE_SIDE_THRESHOLD = 1e150` downscaling), `compute_size_ratio_rejection` (`_MIN_RATIO_SIZE = 1e-3`), `linear_match` (tính `invalid_mask`, `cost = 1.0 - biou`, gán `_DISALLOWED_COST = 1e6`, gọi `lsap::solve`, lọc `invalid_mask`, trả `(matched, unmatched_rows, unmatched_cols)` sorted ascending).
   - **`kalman.rs` (`PyKalmanEngine`):**
     - `_solve_kalman_gain` dùng **4×4 Gaussian Elimination với Partial Pivoting (LU)** trên `S^T`; nếu pivot suy biến (`< 1e-12`), thử lại LU với `(S + 1e-6 * I_4)^T`; nếu vẫn suy biến mới fallback 4×4 Jacobi SVD `pinv(S^T) @ rhs` (khớp 100% `np.linalg.solve` -> reg -> `pinv` trong `kalman.py:103-113`!).
     - `_clamp_state_dimensions`: chuẩn hóa IEEE `-0.0 -> +0.0` (`if v == 0.0 { 0.0 } else { v }`) khi kẹp `w, h >= 1.0` & vận tốc âm.
     - Triển khai đủ `initiate`, `predict`, `update` (Joseph form `I_KH * P * I_KH^T + K * R * K^T` + `_symmetrize` + NSA scaling), `warp_kalman_state` (`det <= 1e-6` guard, `< 1e-7` identity fast-path), `mean_to_xyxy`, `mean_to_bbox_xywh_and_foot`.
   - **`tracker.rs` (`PyRustSCTCore`):**
     - Giữ toàn bộ chu kỳ update mỗi camera frame trong 1 lệnh `step(...)` ở Rust (predict các tracklet active/lost -> 4-stage cascade matching C-BIoU -> size-ratio -> occlusion detect -> Kalman update -> khởi tạo tentative -> prune/closed events) để loại bỏ overhead chuyển `160+` lần qua FFI trong đường nóng `B=4`! *(CMC warp nếu bật có thể truyền `warp_2x3` trực tiếp từ `SparseOpticalFlowCMC` vào `step(..., warp_matrix=warp)`).*
3. **Adapter Python (`tracking/sct/rust_backend.py`, `improved_tracker.py`, `factory.py`):**
   - **BẤT BIẾN AST (`tests/unit/test_improved_tracker.py:41-80`, `test_cbiou.py`, `test_nsa_kalman.py`):**
     - `tracking/sct/cbiou.py` và `tracking/sct/kalman.py` **giữ nguyên 100%**.
     - Tuyệt đối **KHÔNG** import `common` trong bất kỳ file nào thuộc `tracking/sct/` (nếu `backend="rust"` mà thiếu extension `edge_mtmc_sct_rs`, raise **`RuntimeError`** chuẩn stdlib!).
     - `ImprovedSCTTracker.__init__(..., backend: Literal["python", "rust", "auto"] = "python")` vẫn trả chính xác class `ImprovedSCTTracker`; khi `backend="rust"` (hoặc `"auto"` có wheel), import lười `tracking.sct.rust_backend` bên trong `__init__` và ủy quyền phần tính toán sang `PyRustSCTCore` (hoặc wrapper đồng nhất), trả y hệt `(list[TrackState], list[ClosedTrackEvent])`.
   - `tracking/sct/factory.py`: thêm `"backend"` vào `_IMPROVED_ALLOWED_KEYS`; nếu `type == "bytetrack"` (hoặc omitted default `"bytetrack"`) mà nhận `--tracker-backend rust` -> fail-closed `ValueError` rõ ràng!

### 3.2. Edge On-Demand JPEG Crop Ring Buffer (`edge/crop_buffer.py` & `edge/main.py`)
1. **`EdgeCropBuffer` (`edge/crop_buffer.py`):**
   - Lưu mảnh ảnh `crop_bgr: np.ndarray` đã cắt + scale tối đa `max_crop_dim = 384` (chưa nén JPEG!) vào `OrderedDict[(cam_id, local_id, frame_id) -> _CropEntry(crop_bgr, ts_ms, redact)]` kèm map `latest_frame_by_track[(cam_id, local_id)] = frame_id`.
   - Khi có HTTP `GET`: nếu tìm thấy entry trong TTL (`now_ms - entry.ts_ms <= ttl_ms`, mặc định `30_000 ms`), áp dụng privacy blur (nếu `redact=True`) và gọi `cv2.imencode(".jpg", crop, [IMWRITE_JPEG_QUALITY, quality])` theo yêu cầu (`lazy encode`) để giữ GPU loop `29.50 FPS/stream` không tốn CPU cho ảnh không ai hỏi!
   - Dung lượng giới hạn `max_items = 512`, `cache_hz = 2.0` (chỉ cập nhật buffer cho mỗi `(cam_id, local_id)` tối đa `2 Hz` trừ lần đầu tiên xuất hiện hoặc khi phát keyframe), thread-safe qua `threading.RLock()`.
2. **`EdgeCropServer` (Pure `asyncio.start_server` HTTP/1.1):**
   - Chạy trên `crop_http_host: str = "127.0.0.1"`, `crop_http_port: int | None = None` (`None` mặc định — tắt hoàn toàn trong tests M1–M5).
   - Routes:
     - `GET /health` -> `200 application/json` (`{"status": "ok", "buffered_crops": ...}`)
     - `GET /edge/crops/{cam_id}/{local_id}/{frame_id}` (chấp nhận số nguyên `frame_id` hoặc `"latest"`) -> kiểm tra `X-Edge-Crop-Token` nếu cấu hình `auth_token` (`401` nếu sai/thiếu) -> `200 image/jpeg` + `Cache-Control: no-store` hoặc `404` nếu hết TTL/không có.
     - Mọi method khác `GET` -> `405`. Đóng socket & `server.close()` sạch trong `EdgeWorker.stop()`.
3. **`EdgeWorker` Wiring (`edge/main.py`):**
   - Thêm kwargs & CLI flags: `--crop-http-port`, `--crop-http-host`, `--tracker-backend`, và YAML keys `worker.crop_http_port`, `worker.crop_http_host`, `worker.crop_ttl_ms`, `worker.crop_redact_faces`.
   - Trong `_process_batch_sync`: khi `self._crop_buffer is not None`, lưu crop của track active (theo nhịp `cache_hz` hoặc keyframe). Giữ nguyên zero raw images trên NATS!

### 3.3. Truyền dẫn `frame_id`, Tier-2 Ambiguity & `apply_retroactive_merge` (`tracking/mtmc/`, `central/`, `analytics/`, `common/schemas.py`)
1. **Truyền `frame_id` đồng bộ & xử lý MOD Alert:**
   - `CentralTrackRecord`: thêm `latest_frame_id: int | None = None` (cập nhật trong `apply_update` từ `ev.frame_id` khi `ev.ts_ms >= rec.last_seen_ms` và trong `apply_keyframe` từ `ev.frame_id`).
   - `RuleObservation`: thêm optional `frame_id: int | None = None`; `analytics/rules.py` lưu `local_id` (nếu `isinstance(local_id, int)`) và `frame_id` vào `evidence_meta` của mọi `AlertRecord`.
   - Với `ABANDONED_OBJECT` sinh từ `DualRateMOD` (`blob_id` không có integer `local_id`): `DecisionVerifier` ưu tiên dùng `(cam_id, owner_local_id)` (từ `evidence_meta["owner_global_id"]` tra cứu tracklet trên cùng `cam_id`) hoặc gọi `/latest` nếu có tracklet tương ứng; nếu không tìm được track/crop nào thì **fail-open** sạch sẽ (không lỗi parse `int(blob_id)`!).
2. **Tier-2 Ambiguous MTMC Tie-Breaker (`tracking/mtmc/online_associator.py` & `tracking/mtmc/gallery.py`):**
   - Thêm `ambiguous_cost_margin: float = 0.15`, `ambiguous_contention_margin: float = 0.08`, và `allow_cross_cam_tiebreak: bool = True` trên `OnlineAssociatorConfig`.
   - Trong `process_keyframes_batch`, khi một tracklet `inst` vừa được gán `assigned_gid` mới (không khớp với `cand_gid` dù ST graph cho phép):
     - Nếu tồn tại ứng viên `cand_gid` có `tau_online < best_cost <= tau_online + ambiguous_cost_margin` (tức cosine/ST rơi ngay ngoài ranh giới `tau_online` thay vì vùng chết `[0.62, 0.72]` vốn đã tự ghép với `tau_online=0.55`!) **HOẶC** ứng viên runner-up `cost <= tau_online` bị Hungarian contention cướp mất và chênh lệch với winner `<= ambiguous_contention_margin`:
     - Đẩy `AmbiguousMTMCCandidate(source_global_id=assigned_gid, target_global_id=cand_gid, source_cam_id=inst.cam_id, source_local_id=inst.local_id, source_frame_id=..., target_cam_id=hit.cam_id, target_local_id=hit.local_id, target_frame_id=..., score=best_cos, ts_ms=ts_val)` vào deque giới hạn (`maxlen=256`) hoàn toàn **không chặn** đường nóng `<= 50 ms`!
   - Expose `consume_ambiguous_candidates()` và thêm **`OnlineMTMCAssociator.merge_global_ids_off_hot_path(source_gid, target_gid)`** + **`QdrantVectorGallery.rebind_global_id(source_gid, target_gid, point_uids)`**:
     - Cập nhật `_shadow` (`InMemoryVectorGallery`) **dưới `gallery._lock`** trước khi gọi `client.set_payload` ngoài lock (`reconcile_from_shadow()` sẽ KHÔNG BAO GIỜ hoàn tác `global_id` về `source_gid` nếu Qdrant reconnect!).
3. **Thứ tự Khóa Nghiêm ngặt cho `apply_retroactive_merge` (`central/store.py`, `central/db.py`):**
   - Khai báo `TrackStore._merge_lock = threading.Lock()` (khóa ngoài cùng chỉ dành cho merge nối tiếp, `apply_update`/`apply_keyframe`/`evict_expired` KHÔNG BAO GIỜ chạm `_merge_lock`).
   - Thứ tự thực thi (tuyệt đối **không giữ 2 khóa cùng lúc**):
     1. Acquire `_merge_lock`:
     2. `associator.merge_global_ids_off_hot_path(src, dst)` (lấy `associator._lock`, cập nhật RAM associator + `_merged_aliases`, nhả lock -> gọi `gallery.rebind_global_id`!).
     3. Acquire `TrackStore._lock`: giải transitive aliases `_resolve_alias_unlocked(src)` & `_resolve_alias_unlocked(dst)`; nếu trùng -> thoát idempotent; hợp nhất `active_tracks`, `local_to_global`, `_local_tracklets`, `_global_tracks`, `_last_closed_global_id`, `_rebound_aliases`, `_recent_alerts`, và append `GlobalIDMergedEvent` vào **`_recent_merges`** dùng chung **`_ws_seq` đơn điệu thống nhất** với `_recent_alerts`; nhả `TrackStore._lock`.
     4. Gọi `rule_engine.rebind_global_id(resolved_src, resolved_dst)` (dưới `RuleEngine._lock`).
     5. Gọi `db.get_global_track(resolved_dst)` fallback nếu `resolved_dst` đã expired khỏi RAM, rồi `db.merge_global_track(...)` (dưới `WarmDatabase._lock`).
     6. Nhả `_merge_lock`.
   - Song song: đảm bảo `apply_update` (`store.py:564`) và `apply_keyframe` (`store.py:780`) LUÔN chạy `self._resolve_alias_unlocked(...)` trước khi gán `gid` để không hồi sinh `source_global_id` vừa được hợp nhất!
   - `WarmDatabase.apply_tier2_alert_verdict(alert_id, suppressed, verdict_meta, ts_ms)`: sử dụng **`WHERE alert_id = ? AND state = 'CONFIRMED'`** khi `suppressed=True` (bảo vệ tuyệt đối thao tác `ACKED` / `FALSE_POSITIVE` của Operator trong lúc HTTP Verifier đang chạy!).
4. **`DecisionVerifier` & `gemini-decision-1` Wire Contract (`central/verifier.py`, `central/api.py`):**
   - **Phân biệt dứt khoát `.noul` (`P(true) ∈ [0.01, 0.99]`) vs `.confidence` (`max(noul, 1 - noul) ∈ [0.50, 0.99]`) theo đúng OpenAPI `NoulAnswer`:** Mọi ngưỡng phán quyết nhị phân bắt buộc đọc từ **`answers[q]["noul"]`** (KHÔNG bao giờ dùng `.confidence` vốn cao cả khi trả lời NO chắc chắn!); `answers[q]["confidence"]` chỉ lưu làm metadata độ tin cậy của kết luận.
   - `model = "gemini-decision-1"` (đúng OpenAPI spec, không tiền tố `models/`), endpoint `POST https://generativelanguage.googleapis.com/v1beta/decisions`, header `x-goog-api-key`.
   - **Luồng 1 — Alert Verification (`4` câu hỏi trên 1 JSON request):**
     - `input`: block text mô tả `rule_type`, `cam_id`, `zone_id`, `cls_name`, `dwell_sec` + block image `{"type": "image", "data": b64_jpeg, "mime_type": "image/jpeg"}`.
     - `questions`: `is_real_violation` (`{"type": "noul", "instructions": "..."}`), `is_authorized_or_emergency` (`{"type": "noul", "instructions": "..."}`), `is_weather_or_shadow_artifact` (`{"type": "noul", "instructions": "..."}`), `severity` (`{"type": "choice", "instructions": "...", "criteria": {"false_alarm": "...", "low": "...", "medium": "...", "high": "..."}}`).
     - Nếu `answers` rỗng hoặc có `prompt_feedback.block_reason` -> **fail-open** (`decision="fallback_local"`).
     - Ngược lại đọc `p_real = float(answers["is_real_violation"]["noul"])`, `p_auth = float(answers["is_authorized_or_emergency"]["noul"])`, `p_artifact = float(answers["is_weather_or_shadow_artifact"]["noul"])`, `sev_choice = str(answers["severity"]["choice"])`, và `reported_conf = float(answers["is_real_violation"].get("confidence", max(p_real, 1.0 - p_real)))`.
     - **Điều kiện Suppression tường minh:** `suppressed = (p_real < 0.50) or (p_auth >= 0.70) or (p_artifact >= 0.70) or (sev_choice == "false_alarm")` (`decision = "suppressed"` nếu True, `"confirmed"` nếu False).
   - **Luồng 2 — MTMC Tie-Breaker (`same_entity`):**
      - `CreateDecisionRequest`: `input = [text_metadata, image_source_crop, image_target_crop]`, `questions = {"same_entity": {"type": "noul", "instructions": "Do both image crops depict the exact same vehicle or person?", "criteria": {"true_description": "...", "false_description": "..."}}}` (khớp `Schema: Criteria`).
     - **Điều kiện Merge tường minh:** đọc `p_same = float(answers["same_entity"]["noul"])` (tuyệt đối không dùng `.confidence`!). Chỉ gọi `store.apply_retroactive_merge(source_gid, target_gid, confidence=p_same)` khi `p_same >= tiebreak_accept_threshold` (`0.70` mặc định) **và** tái kiểm `st_graph.check_pair` cho phép tại thời điểm hợp nhất.
   - **Privacy Gate (`CV_CLOUD_001`):** Dưới `privacy_mode == "strict"`, chặn `gemini_decisions` khi `gemini_is_free_tier and not allow_public_demo`, VÀ chặn `openai_compat` khi hostname không phải loopback/private (`localhost`, `127.0.0.1`, `::1`, RFC1918/Docker service) trừ khi `allow_public_demo=True`.
   - **Lifespan & API / Env Vars:** Start `DecisionVerifier.start()` **SAU** `await consumer.start()` (và không spawn task khi `enabled=False`); thêm `GET /api/v1/ui/config` và same-origin proxy `/go2rtc/api/ws` + `/go2rtc/api/frame.jpeg` -> `GO2RTC_INTERNAL_URL=http://go2rtc:1984`, đọc `ENABLE_DECISION_VERIFIER`, `DECISION_VERIFIER_PROVIDER` (`"gemini_decisions" | "openai_compat"`), `GEMINI_API_KEY`, `GEMINI_IS_FREE_TIER`, `OPENAI_COMPAT_BASE_URL`, `OPENAI_COMPAT_MODEL`, `OPENAI_COMPAT_API_KEY`, `PRIVACY_MODE`, `ALLOW_PUBLIC_DEMO_VERIFIER`, `EDGE_CROP_URLS` (chấp nhận 1 bare URL mặc định cho mọi camera hoặc danh sách `cam=url`), `EDGE_CROP_TOKEN`, `GO2RTC_INTERNAL_URL`, `GO2RTC_PUBLIC_URL`. (Đồng bộ `Tier2VerdictSchema.provider: Literal["gemini_decisions", "openai_compat"]` và `LiveMapSnapshot.merged_events: list[GlobalIDMergedEvent] = Field(default_factory=list)`.)

### 3.4. `go2rtc` Live Video UI & One-Command Launcher (`ops/`, `central/static/index.html`)
1. **`ops/go2rtc.yaml` & `ops/docker-compose.yml`:**
   - `ops/go2rtc.yaml`:
     ```yaml
     api:
       listen: ":1984"
       origin: "*"
     rtsp:
       listen: ":8555"
     streams:
       C01: "rtsp://mediamtx:8554/C01#transport=tcp"
       C02: "rtsp://mediamtx:8554/C02#transport=tcp"
       C03: "rtsp://mediamtx:8554/C03#transport=tcp"
       C04: "rtsp://mediamtx:8554/C04#transport=tcp"
       cam_01: "rtsp://mediamtx:8554/cam_01#transport=tcp"
       cam_02: "rtsp://mediamtx:8554/cam_02#transport=tcp"
     ```
   - `ops/docker-compose.yml`:
     - Thêm service `go2rtc` (`image: alexxit/go2rtc:1.9.8`, `profiles: ["central", "live"]`, depends_on `mediamtx`, port `1984:1984`, mount `./go2rtc.yaml:/config/go2rtc.yaml:ro`).
     - Trong `central-mtmc`:
       - Thêm `extra_hosts: ["host.docker.internal:host-gateway"]` (để container Docker gọi `http://host.docker.internal:9102` của EdgeWorker WSL2!).
       - Đổi `./data/central:/app/data` sang Docker named volume **`central_data:/app/data`** (tránh lỗi quyền `root:root` vs non-root `USER appuser` khi tạo mới thư mục `central/`!).
       - Truyền `GO2RTC_INTERNAL_URL: http://go2rtc:1984`, `GO2RTC_PUBLIC_URL: /go2rtc`, `EDGE_CROP_URLS: http://host.docker.internal:9102` + các env verifier (mặc định `ENABLE_DECISION_VERIFIER: "false"`).
2. **2D Tactical Map + Live Video UI (`central/static/index.html`):**
   - Nạp `GET /api/v1/ui/config` (cho biết `go2rtc_url` = `"/go2rtc"` mặc định, `tier2_verifier_enabled`). Validate prefix URL an toàn (`/` hoặc runtime protocol `window.location.protocol`) — **TUYỆT ĐỐI không chứa bất kỳ chuỗi literal `http://` hay `https://` nào trong `central/static/index.html`**!
   - Giữ nguyên formatting chuẩn (`\n      }` trên `drawTracks` & `fetchAlerts`) và giữ đúng `1` lần gọi `getComputedStyle(` để bảo toàn `tests/unit/test_demo_ui.py`.
   - Thêm panel thu gọn **Live Cameras**: kết nối MSE/WebSocket qua same-origin `/go2rtc/api/ws?src=C01` + auto-fallback sang snapshot JPEG `/go2rtc/api/frame.jpeg?src=C01` (2–4 Hz) nếu trình duyệt không hỗ trợ MSE codec; hiển thị huy hiệu `Tier-2 Verified` / `Tier-2 Suppressed` trên Alert Card & toast `global_id.merged` qua DOM `createElement`/`textContent` thuần (zero `.innerHTML`).
3. **`ops/run_live_demo.sh`:**
   - Cờ CLI: `--cams 2|4` (mặc định `4`), `--rust-sct` (`tracker.backend=rust`), `--with-verifier` + `--public-demo` (chỉ bật `ALLOW_PUBLIC_DEMO_VERIFIER=true` nếu dùng clip public mặc định + cảnh báo rõ), `--readrate <rate>` (mặc định `1.0` cho live view mượt), `--no-build`, `--keep-infra`, `--status`, `--stop`.
   - `--stop` tuyệt đối **không** dùng `docker compose down -v` (không xóa volume `qdrant`/`central_data`). Tạo file config runtime tạm trong `/tmp` (xóa khi exit, không ghi secret lên disk hay log). Không dùng `set -x` và không echo `GEMINI_API_KEY` / `EDGE_CROP_TOKEN`.

### 3.5. Benchmark & E2E Tests (`eval/bench_rust_sct.py`, `tests/integration/test_m6_v2_e2e.py`, `STATUS.md`, `LESSONS.md`)
1. **`eval/bench_rust_sct.py`:**
   - Chế độ `parity`: chạy `ImprovedSCTTracker(backend="python")` vs `ImprovedSCTTracker(backend="rust")` trên cùng `VisDrone2019-MOT-val` cached detections (`eval/cache/visdrone_mot_val/...`) -> tính `max_abs_bbox_diff <= 1e-6`, `exact_id_match_rate == 1.0`, `TrackEval` `HOTA/IDF1/IDSW` bằng nhau tuyệt đối, và đo thuần **SCT-only FPS (`Python` vs `Rust PyO3`)**.
   - Chế độ `pipeline`: tái sử dụng `eval/bench_edge.py` trên `Synthehicle Town01-O-day` (`B=1` 1,800 frames & `B=4` 7,200 frames) với `FFmpegNVDECVideoSource` + `TrtDetector FP16` + GPU preprocess + **`ImprovedSCTTracker(backend="rust")`** để ghi số đo thật cho dòng cuối **Bảng 4 (`STATUS.md`)**.
   - Xuất `eval/results/M6_rust_sct_bench.json` với `--strict-gate` (lưu ý chỉ dùng đường dẫn tương đối `_repo_rel_path`!).
2. **`tests/integration/test_m6_v2_e2e.py`:**
   - Live NATS + Qdrant (temp collection deleted in `finally`) + SQLite WAL + `EdgeWorker` (`backend="rust"`, `crop_http_port` ephemeral thật) + Central FastAPI (`DecisionVerifier` + local mock `v1beta/decisions` server) -> kiểm chứng:
     - `GET /edge/crops/{cam}/{id}/latest` & `/{frame_id}` trả `200 image/jpeg`, thiếu/hết TTL trả `404`.
     - Alert trigger -> `DecisionVerifier` kéo crop thật từ Edge, gắn `tier2_verdict`, test cả suppression (`FALSE_POSITIVE`) lẫn ambiguous tie-breaker (`same_entity` -> `apply_retroactive_merge` -> `WS /ws/live-map` nhận `merged_events`!).
     - `GET /api/v1/ui/config`, `/go2rtc` proxy graceful error/status, `POST /alerts` + Qdrant `[]`, zero skipped!

---

## 4. Kế hoạch Kiểm chứng & Tiêu chí Nghiệm thu M6

| Cổng kiểm chứng | Lệnh / Kịch bản | Ngưỡng bắt buộc |
|---|---|---|
| **Rust Crate Build & Unit Tests** | `PATH="$HOME/.cargo/bin:$PATH" cargo test --manifest-path crates/sct-rs/Cargo.toml` + `.venv/bin/maturin develop --release -m crates/sct-rs/Cargo.toml` | 100% Rust unit tests PASS (bao gồm ma trận tie giống SciPy `_lsap.cpp`, `4x4` LU, `-0.0` norm, `1e150` BiOU overflow), wheel `edge_mtmc_sct_rs` biên dịch sạch không `openssl` |
| **Rust vs Python SCT Parity & Pipeline** | `.venv/bin/python eval/bench_rust_sct.py --out-json eval/results/M6_rust_sct_bench.json --strict-gate` | `exact_id_match_rate == 1.0`, `max_abs_bbox_diff <= 1e-6`, `HOTA/IDF1/IDSW` trùng khớp 100% trên `VisDrone`, đo đủ `B=1`/`B=4` `NVDEC+TRT+Rust PyO3 SCT` |
| **Full Unit Suite & AST Purity** | `.venv/bin/pytest tests/unit -q` | Toàn bộ `317` test cũ (gồm AST `test_improved_tracker.py` & `test_demo_ui.py`) + unit tests M6 **PASS 100%, 0 skipped** |
| **Lint** | `.venv/bin/ruff check .` | `All checks passed!` |
| **CPU-Only Central Docker** | `docker build -f ops/Dockerfile.central` + smoke `import central.api, central.verifier` | Build sạch (không kéo `crates/`/`target/`), non-root `appuser`, zero GPU/cv2/rust/rerun wheels |
| **Live E2E + Compose/Script Check** | `.venv/bin/pytest tests/integration -v` + `docker compose -p ops -f ops/docker-compose.yml --profile central config --quiet` + `./ops/run_live_demo.sh --help` | **6/6 integration tests PASSED (0 skipped)**, Qdrant `[]`, Compose/go2rtc YAML & `run_live_demo.sh` hợp lệ |
