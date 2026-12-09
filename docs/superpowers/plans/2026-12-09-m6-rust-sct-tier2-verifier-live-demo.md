# M6 Implementation Plan: Rust PyO3 SCT Core, Edge Lazy Crop Server, Tier-2 `gemini-decision-1` Verifier & `go2rtc` Live Demo Stack

> **Spec đã được Gatekeeper duyệt (`0 Critical, 0 Major`):** [2026-12-09-m6-rust-sct-tier2-verifier-live-demo-design.md](../specs/2026-12-09-m6-rust-sct-tier2-verifier-live-demo-design.md)  
> **Workflow thực thi:** Isolated Git Worktree (`feat/m6-rust-sct-tier2-verifier-live-demo`) · strict TDD (Red → Green → Verify) · Subagent-Driven Development (Implementer + `pro` Reviewer mỗi Task).

**Goal:** Hoàn thiện pha `v2 (Post-M5)` cục bộ: biên dịch lõi `edge_mtmc_sct_rs` (`PyO3` + SciPy Crouse 2016 LSAP + 4×4 LU/SVD NSA Kalman + `PyRustSCTCore`), gắn `EdgeCropBuffer` + `EdgeCropServer` lazy JPEG, nối `DecisionVerifier` (`gemini-decision-1` + `openai_compat` + `apply_retroactive_merge` + `global_id.merged`), proxy `go2rtc` Live Cameras vào 2D Tactical Map UI cùng 1-command launcher `ops/run_live_demo.sh`, và chốt benchmark + E2E integration `6/6` passed (`0` skipped).

---

## Tổng quan phân rã 7 Task

1. **Task 1 — Rust `PyO3` SCT Crate (`crates/sct-rs/`)**: `Cargo.toml`, `pyproject.toml`, `lsap.rs` (port chính xác SciPy Crouse 2016), `cbiou.rs`, `kalman.rs` (`4×4` LU → `1e-6*I` → Jacobi SVD, `-0.0` norm), `tracker.rs` (`PyRustSCTCore`), `lib.rs`, root `pyproject.toml` `[rust]` extra + `.dockerignore`/`.gitignore` + `cargo test` & `maturin develop --release`.
2. **Task 2 — Python Adapter `tracking/sct/rust_backend.py` & `ImprovedSCTTracker(backend=...)`**: Giữ nguyên `cbiou.py`/`kalman.py` và bảo toàn bất biến AST cấm `common` trong `tracking/sct/`; cập nhật `ImprovedSCTTracker` & `factory.py`; kiểm chứng `VisDrone` parity unit/smoke tests.
3. **Task 3 — Edge Lazy JPEG Crop Ring Buffer (`edge/crop_buffer.py` & `edge/main.py`)**: `EdgeCropBuffer` (`max_items=512`, `ttl_ms=30_000`, `cache_hz=2.0`, `max_crop_dim=384`), pure asyncio `EdgeCropServer` (`/health`, `/edge/crops/{cam}/{id}/{frame_id|latest}`, `X-Edge-Crop-Token`), gắn vào `EdgeWorker` & CLI flags.
4. **Task 4 — Truyền dẫn `frame_id`, MTMC Ambiguity Hook & `QdrantVectorGallery.rebind_global_id`**: `CentralTrackRecord.latest_frame_id`, `RuleObservation.frame_id`, `evidence_meta["local_id"]`/`"frame_id"` trong `analytics/rules.py`, `OnlineMTMCAssociator` cost-margin & Hungarian contention ambiguity deque (`maxlen=256`), `merge_global_ids_off_hot_path`, `QdrantVectorGallery.rebind_global_id` (`_shadow` trước, `set_payload` ngoài lock).
5. **Task 5 — `DecisionVerifier` (`central/verifier.py`), `apply_retroactive_merge` & API/WS/Proxy (`central/store.py`, `central/db.py`, `central/api.py`, `common/schemas.py`)**: Strict lock order `_merge_lock` → Associator → Qdrant → Store → RuleEngine → WarmDB; unified `_ws_seq` & `GlobalIDMergedEvent`; `WHERE alert_id = ? AND state = 'CONFIRMED'`; `gemini-decision-1` `.noul` vs `.confidence`, `ChoiceQuestion.criteria`, `NoulQuestion.criteria` (`true_description`/`false_description`), `PRIVACY_MODE=strict` (`CV_CLOUD_001`), `GET /api/v1/ui/config`, same-origin `/go2rtc` proxy, CPU Dockerfile smoke check.
6. **Task 6 — `ops/go2rtc.yaml`, Compose Wiring, Live Cameras + Tier-2 UI & `ops/run_live_demo.sh`**: Cấu hình `go2rtc` (`#transport=tcp`), `central-mtmc` (`extra_hosts` + `central_data:/app/data`), cập nhật `central/static/index.html` (giữ zero `https?://`, `.innerHTML` = 0, `getComputedStyle(` == 1, `drawTracks`/`fetchAlerts` brace formatting, `node --check`), viết & kiểm tra `ops/run_live_demo.sh` (`--stop` không dùng `-v`, secret hygiene).
7. **Task 7 — `eval/bench_rust_sct.py`, `tests/integration/test_m6_v2_e2e.py` & Đồng bộ `STATUS.md` / `LESSONS.md` / `README.md`**: Chạy `VisDrone` parity & `Town01` `B=1`/`B=4` (`NVDEC + TRT FP16 + Rust PyO3 SCT`) với `--strict-gate`, kiểm chứng E2E sống (`NATS + Qdrant + EdgeWorker + Central Verifier + WS merged_events`), điền dòng cuối Bảng 4 `STATUS.md` và cập nhật tài liệu dự án.

---

## Chi tiết từng Task

### Task 1: Rust `PyO3` SCT Crate (`crates/sct-rs/`) & Packaging Boundaries
**Files:**
- Create: `crates/sct-rs/Cargo.toml`, `crates/sct-rs/pyproject.toml`
- Create: `crates/sct-rs/src/lib.rs`, `crates/sct-rs/src/lsap.rs`, `crates/sct-rs/src/cbiou.rs`, `crates/sct-rs/src/kalman.rs`, `crates/sct-rs/src/tracker.rs`
- Modify: `pyproject.toml`, `.dockerignore`, `.gitignore`

**Steps (TDD Red → Green):**
1. Cập nhật `pyproject.toml` (giữ `[tool.uv] package = false`, thêm `[project.optional-dependencies] rust = ["maturin>=1.7.0"]`), `.dockerignore` (chặn `crates/`, `target/`, `**/target/`, `.cargo/`, `*.whl`, `*.so`), và `.gitignore` (thêm `target/`, `*.whl`, `.maturin/`, `*.pyd`).
2. Viết `crates/sct-rs/Cargo.toml` (`name = "edge_mtmc_sct_rs"`, `crate-type = ["cdylib"]`, `pyo3 = { version = "0.28", features = ["extension-module"] }`, `numpy = "0.28"`, dev-dependencies nếu cần hoặc thuần Rust `#[cfg(test)]`) và `crates/sct-rs/pyproject.toml` (`requires-python = ">=3.12"`).
3. Trong `lsap.rs`, viết trước unit tests Rust cho ma trận vuông, chữ nhật (`n > m` & `n < m`), ma trận chi phí bằng nhau (`[[1e6, 0.5, 0.5], [0.5, 1e6, 0.5], [0.5, 0.5, 1e6]]`), từ chối `NaN`/`Inf` — port chuẩn thuật toán Crouse (2016) từ `scipy/optimize/_lsap.cpp` để tie-breaking trùng 100% SciPy.
4. Trong `cbiou.rs` + `kalman.rs`: triển khai `compute_iou_matrix`, `compute_biou_matrix` (giữ `_LARGE_SIDE_THRESHOLD = 1e150`), `compute_size_ratio_rejection` (`_MIN_RATIO_SIZE = 1e-3`), `linear_match`, và `PyKalmanEngine` (`4×4` Gaussian elimination với partial pivoting -> fallback `(S + 1e-6 I)` LU -> fallback `4×4` Jacobi SVD `pinv`, Joseph form covariance update + symmetrize, `-0.0 -> +0.0` normalization, `warp_kalman_state`).
5. Trong `tracker.rs` & `lib.rs`: triển khai `PyRustSCTCore` (4-stage cascade matching, occlusion detect, NSA Kalman, tentative promotion, lost/close TTL, trả tuples `(TrackStateTuple, ClosedEventTuple)` cho 1 FFI call/frame) + từ chối `bool`/`NaN`/`Inf` tại ranh giới PyO3.
6. **Verify:**
   - `PATH="$HOME/.cargo/bin:$PATH" cargo test --manifest-path crates/sct-rs/Cargo.toml` -> 100% pass.
   - `PATH="$HOME/.cargo/bin:$PATH" .venv/bin/maturin develop --release -m crates/sct-rs/Cargo.toml` -> build wheel sạch và import thử `edge_mtmc_sct_rs` trong `.venv/bin/python`.
   - `.venv/bin/pytest tests/unit -q` -> không ảnh hưởng `317` test cũ.

---

### Task 2: Python Adapter `tracking/sct/rust_backend.py` & `ImprovedSCTTracker(backend=...)`
**Files:**
- Create: `tracking/sct/rust_backend.py`, `tests/unit/test_rust_sct_parity.py`
- Modify: `tracking/sct/improved_tracker.py`, `tracking/sct/factory.py`
- Untouched: `tracking/sct/cbiou.py`, `tracking/sct/kalman.py`

**Steps (TDD Red → Green):**
1. Viết `tests/unit/test_rust_sct_parity.py` trước:
   - Kiểm tra parity giữa Python và `edge_mtmc_sct_rs` trên các hàm đơn lẻ (`compute_iou_matrix`, `compute_biou_matrix`, `compute_size_ratio_rejection`, `linear_match` trên ma trận tie, `ScaleProportionalKalman` vs `PyKalmanEngine`, `1e150` large-coord BIoU, `det <= 1e-6` warp fallback, `-0.0 -> +0.0`).
   - Kiểm tra `ImprovedSCTTracker(backend="python")` vs `ImprovedSCTTracker(backend="rust")` trên chuỗi synthetic nhiều cảnh (occlusion, CMC warp, re-identification, prune/close events): `type(tracker) is ImprovedSCTTracker`, `exact_id_match_rate == 1.0`, `max_abs_bbox_diff <= 1e-6`.
   - Kiểm tra fail-closed khi `backend="rust"` không có wheel (monkeypatch import lỗi -> raise **`RuntimeError`** stdlib, `factory` từ chối `bytetrack` + `rust` bằng `ValueError`).
   - Kiểm tra AST rule `tests/unit/test_improved_tracker.py` vẫn giữ nguyên cấm import `common` trong `tracking/sct/*.py`.
2. Cài `tracking/sct/rust_backend.py` (chỉ import stdlib + `numpy` + lazy `edge_mtmc_sct_rs`, tuyệt đối KHÔNG import `common`).
3. Cập nhật `ImprovedSCTTracker` (`tracking/sct/improved_tracker.py`) và `create_tracker` (`tracking/sct/factory.py`) thêm `backend: Literal["python", "rust", "auto"] = "python"`. Bảo đảm CMC warp vẫn được resolve ở Python đúng `1` lần mỗi batch rồi truyền `warp_matrix` vào `PyRustSCTCore.step(...)`.
4. **Verify:**
   - `.venv/bin/pytest tests/unit/test_improved_tracker.py tests/unit/test_cbiou.py tests/unit/test_nsa_kalman.py tests/unit/test_rust_sct_parity.py -v` -> 100% pass, 0 skipped.

---

### Task 3: Edge On-Demand Lazy JPEG Crop Ring Buffer (`edge/crop_buffer.py` & `edge/main.py`)
**Files:**
- Create: `edge/crop_buffer.py`, `tests/unit/test_edge_crop_buffer.py`
- Modify: `edge/main.py`

**Steps (TDD Red → Green):**
1. Viết `tests/unit/test_edge_crop_buffer.py` trước:
   - Test `EdgeCropBuffer`: `put` lưu crop BGR scaled `max_crop_dim=384` không gọi `cv2.imencode`; `get_jpeg` nén JPEG lười chỉ khi truy vấn; throttling `cache_hz=2.0` (trừ frame đầu hoặc `force=True`); FIFO/LRU cap `max_items=512`; TTL expiry `30_000 ms`; privacy blur khi `redact=True`; không rò crop với tọa độ lỗi/empty.
   - Test `EdgeCropServer` async HTTP/1.1: `GET /health` (`200`), `GET /edge/crops/{cam}/{id}/{frame_id}` & `/latest` (`200 image/jpeg`, `Cache-Control: no-store`), miss/expired (`404`), token auth (`401` khi thiếu/sai `X-Edge-Crop-Token`), `POST`/`PUT` (`405`), graceful `stop()`.
   - Test `EdgeWorker` integration với `backend="rust"` và `crop_http_port` ephemeral.
2. Triển khai `edge/crop_buffer.py` (`EdgeCropBuffer` với `threading.RLock()` + `EdgeCropServer` pure `asyncio.start_server`).
3. Nối `edge/main.py`: kwargs `crop_http_host: str = "127.0.0.1"`, `crop_http_port: int | None = None`, `crop_ttl_ms: int = 30_000`, `crop_redact_faces: bool = False`, `crop_auth_token: str | None = None`, `tracker_backend: str | None = None`; CLI flags `--crop-http-port`, `--crop-http-host`, `--tracker-backend`; YAML parsing tương ứng trong `worker.*`; start/stop `EdgeCropServer` trong lifecycle `EdgeWorker`; capture crop từ frame gốc trong `_process_batch_sync` mà KHÔNG chạm đường NATS.
4. **Verify:**
   - `.venv/bin/pytest tests/unit/test_edge_crop_buffer.py tests/unit/test_edge_worker.py -v`.

---

### Task 4: Truyền dẫn `frame_id`, MTMC Ambiguity Hook & `QdrantVectorGallery.rebind_global_id`
**Files:**
- Modify: `central/store.py`, `analytics/state_machine.py`, `analytics/rules.py`, `tracking/mtmc/online_associator.py`, `tracking/mtmc/gallery.py`
- Create: `tests/unit/test_mtmc_ambiguity_and_rebind.py`

**Steps (TDD Red → Green):**
1. Viết `tests/unit/test_mtmc_ambiguity_and_rebind.py` trước:
   - `CentralTrackRecord.latest_frame_id` cập nhật đúng từ `apply_update`/`apply_keyframe` chỉ khi timestamp không lùi; `frame_id` & `local_id` đi xuyên qua `RuleObservation` vào `AlertRecord.evidence_meta` (bảo toàn MOD `blob_id` không ép `int`).
   - `OnlineMTMCAssociator` sinh `AmbiguousMTMCCandidate` khi `tau_online < best_cost <= tau_online + ambiguous_cost_margin` hoặc Hungarian runner-up contention `<= ambiguous_contention_margin`, không block `process_keyframes_batch`, `consume_ambiguous_candidates()` trả list và xóa deque.
   - `OnlineMTMCAssociator.merge_global_ids_off_hot_path` + `QdrantVectorGallery.rebind_global_id`: cập nhật `_shadow` trước trong lock rồi `set_payload` ngoài lock; mô phỏng Qdrant down/reconnect (`reconcile_from_shadow`) xác nhận `global_id` KHÔNG quay ngược về `source_gid`.
2. Cập nhật `CentralTrackRecord` + `apply_update`/`apply_keyframe` (`central/store.py`), `RuleObservation` (`analytics/state_machine.py`), và các điểm dựng `RuleObservation` & `evidence_meta` trong `analytics/rules.py` + `central/store.py`.
3. Cập nhật `OnlineAssociatorConfig`, `OnlineMTMCAssociator` (`tracking/mtmc/online_associator.py`), và `VectorGallery`/`InMemoryVectorGallery`/`QdrantVectorGallery.rebind_global_id` (`tracking/mtmc/gallery.py`).
4. **Verify:**
   - `.venv/bin/pytest tests/unit/test_mtmc_ambiguity_and_rebind.py tests/unit/test_online_associator.py tests/unit/test_qdrant_gallery.py tests/unit/test_rules_engine.py -v`.

---

### Task 5: `DecisionVerifier` (`gemini-decision-1` + `openai_compat`), `apply_retroactive_merge` & API/WS/Proxy
**Files:**
- Create: `central/verifier.py`, `tests/unit/test_decision_verifier.py`
- Modify: `common/schemas.py`, `central/store.py`, `central/db.py`, `central/api.py`, `ops/Dockerfile.central`

**Steps (TDD Red → Green):**
1. Viết `tests/unit/test_decision_verifier.py` trước:
   - `TrackStore.apply_retroactive_merge`: concurrency stress test giữa `apply_update`/`apply_keyframe` song song và nhiều `apply_retroactive_merge` đồng thời (không deadlock), transitive alias không hồi sinh `source_gid`, phát `GlobalIDMergedEvent` qua `build_ws_snapshot_with_cursor` dùng chung `_ws_seq` (giữ tương thích `latest_alert_seq()`).
   - `WarmDatabase.apply_tier2_alert_verdict`: chỉ đổi `CONFIRMED -> FALSE_POSITIVE` khi `state = 'CONFIRMED'`; bảo vệ `ACKED` của Operator không bị ghi đè!
   - `DecisionVerifier` với `httpx.MockTransport`:
     - Verify Alert JSON payload đúng OpenAPI (`"model": "gemini-decision-1"`, `ImageContent`, `ChoiceQuestion.criteria`), phân biệt `.noul` vs `.confidence` (`noul=0.10, confidence=0.90` -> suppress; `noul=0.90, confidence=0.90` -> confirm), `prompt_feedback.block_reason` -> `fallback_local`.
     - Verify MTMC Tie-Breaker (`same_entity` với `Criteria: true_description/false_description`, chỉ merge khi `noul >= 0.70` và tái kiểm `st_graph.check_pair` đạt).
     - Verify `PRIVACY_MODE=strict` (`CV_CLOUD_001`): chặn Free Tier Gemini lẫn external `openai_compat` host trừ khi `allow_public_demo=True`, cho phép loopback/RFC1918 local `openai_compat`.
     - Verify MOD `blob_id` alert fallback qua `owner_global_id` hoặc fail-open sạch.
   - Verify `central/api.py`: `GET /api/v1/ui/config`, same-origin `/go2rtc/api/ws` & `/go2rtc/api/frame.jpeg` proxy (200 mock upstream + 502/503 graceful khi go2rtc down), `DecisionVerifier.start()` chạy sau `consumer.start()` và zero background task khi `enabled=False`.
2. Cập nhật `common/schemas.py` (`Tier2VerdictSchema` với `provider: Literal["gemini_decisions", "openai_compat"]`, `GlobalIDMergedEvent`, `LiveMapSnapshot.merged_events`, `UIConfigResponse`).
3. Cập nhật `central/db.py` (`apply_tier2_alert_verdict` có `WHERE alert_id = ? AND state = 'CONFIRMED'`) và `central/store.py` (`_merge_lock`, `_recent_merges`, unified `_ws_seq`, `apply_retroactive_merge`, `apply_tier2_alert_verdict`, `list_recent_merges`, cập nhật `build_ws_snapshot_with_cursor` & alias resolution tại `apply_update`/`apply_keyframe`).
4. Tạo `central/verifier.py` (`DecisionVerifier`, `DecisionVerifierConfig`, Privacy Gate `CV_CLOUD_001`, bare + per-cam `EDGE_CROP_URLS`, alert + tie-break async workers).
5. Cập nhật `central/api.py` (lifespan ordering, `GET /api/v1/ui/config`, `/go2rtc/api/frame.jpeg`, WebSocket `/go2rtc/api/ws`, `create_app` / `create_app_from_env` env wiring).
6. Kiểm tra `ops/Dockerfile.central` có đủ dependency (`httpx`, `websockets`) và giữ CPU-only non-root `appuser`.
7. **Verify:**
   - `.venv/bin/pytest tests/unit/test_decision_verifier.py tests/unit/test_store.py tests/unit/test_warm_db.py tests/unit/test_central_api.py -v`.

---

### Task 6: `ops/go2rtc.yaml`, Compose Wiring, Live Cameras + Tier-2 UI & `ops/run_live_demo.sh`
**Files:**
- Create: `ops/go2rtc.yaml`, `ops/run_live_demo.sh`
- Modify: `ops/docker-compose.yml`, `central/static/index.html`, `tests/unit/test_demo_ui.py` (chỉ mở rộng assertions M6, giữ nguyên các check M5 cũ)

**Steps (TDD Red → Green):**
1. Cập nhật/bổ sung test trong `tests/unit/test_demo_ui.py` cho UI M6 (`liveCamerasGrid`, `/api/v1/ui/config`, `/go2rtc/api/ws`, `/go2rtc/api/frame.jpeg`, `merged_events`, `tier2_verdict`), đồng thời giữ nguyên tất cả invariant cũ (zero `https?://`, zero `.innerHTML`, `getComputedStyle(` == 1, `drawTracks`/`fetchAlerts` brace indentation, `node --check`).
2. Tạo `ops/go2rtc.yaml` (`api.origin: "*"`, `#transport=tcp`, streams `C01..C04`, `cam_01..cam_02`).
3. Cập nhật `ops/docker-compose.yml`: service `go2rtc` (`alexxit/go2rtc:1.9.8`), `central-mtmc` thêm `extra_hosts: ["host.docker.internal:host-gateway"]`, volume `central_data:/app/data`, và env vars (`GO2RTC_*`, `EDGE_CROP_URLS`, `ENABLE_DECISION_VERIFIER`, v.v.).
4. Cập nhật `central/static/index.html`: nạp `/api/v1/ui/config`, thêm panel thu gọn **Live Cameras** (MSE/WS `/go2rtc/api/ws?src=...` + auto-fallback snapshot `/go2rtc/api/frame.jpeg?src=...`), huy hiệu Tier-2 trên Alert Cards & toast `global_id.merged` dùng DOM thuần.
5. Tạo `ops/run_live_demo.sh` (`chmod +x`): hỗ trợ `--cams 2|4`, `--rust-sct`, `--with-verifier`, `--public-demo`, `--readrate`, `--no-build`, `--keep-infra`, `--status`, `--stop` (KHÔNG dùng `down -v`, KHÔNG `set -x`, KHÔNG echo secret, tempfile config trong `/tmp` tự dọn trap `EXIT`).
6. **Verify:**
   - `.venv/bin/pytest tests/unit/test_demo_ui.py -v`
   - `docker compose -p ops -f ops/docker-compose.yml --profile central --profile live config --quiet`
   - `bash -n ops/run_live_demo.sh && ./ops/run_live_demo.sh --help`

---

### Task 7: Benchmark Rust SCT (`eval/bench_rust_sct.py`), Live E2E (`tests/integration/test_m6_v2_e2e.py`) & Docs Sync
**Files:**
- Create: `eval/bench_rust_sct.py`, `tests/integration/test_m6_v2_e2e.py`
- Modify: `STATUS.md`, `LESSONS.md`, `README.md`, `docs/11-FINAL-TECH-STACK-DECISION-MATRIX.md`

**Steps (TDD Red → Green):**
1. Viết `eval/bench_rust_sct.py`:
   - Mode `parity`: đọc cached `VisDrone2019-MOT-val` detections (`eval/cache/visdrone_mot_val`), chạy `ImprovedSCTTracker(backend="python")` vs `backend="rust"`, tính `max_abs_bbox_diff <= 1e-6`, `exact_id_match_rate == 1.0`, `TrackEval` `HOTA/IDF1/IDSW`, và đo `SCT-only FPS` (`Python` vs `Rust PyO3`).
   - Mode `pipeline`: chạy `Synthehicle Town01-O-day` (`B=1` 1,800 frames & `B=4` 7,200 frames) với `FFmpegNVDECVideoSource` + `TrtDetector FP16` + `ImprovedSCTTracker(backend="rust")`, dùng `_repo_rel_path` trong JSON (`eval/results/M6_rust_sct_bench.json`), cờ `--strict-gate`.
2. Viết `tests/integration/test_m6_v2_e2e.py`:
   - Live NATS + Qdrant (collection tạm xóa trong `finally`) + SQLite WAL + `EdgeWorker` (`backend="rust"`, `crop_http_port` ephemeral) + Central FastAPI (`DecisionVerifier` nối mock local HTTP `v1beta/decisions`) -> chứng minh:
     - `/edge/crops/{cam}/{id}/latest` & `/{frame_id}` trả `200 image/jpeg`, thiếu/hết TTL trả `404`.
     - Alert trigger -> `DecisionVerifier` kéo crop thật từ Edge -> `tier2_verdict`, test cả `FALSE_POSITIVE` suppression và ambiguous tie-breaker `same_entity` (`>= 0.70`) -> `apply_retroactive_merge` -> `WS /ws/live-map` nhận `merged_events`.
     - `GET /api/v1/ui/config`, `/go2rtc` proxy, zero skipped, Qdrant `[]`.
3. Chạy `eval/bench_rust_sct.py --out-json eval/results/M6_rust_sct_bench.json --strict-gate` và cập nhật dòng cuối **Bảng 4 (`STATUS.md`)**, thêm bài học thực chiến M6 (`PyO3/SciPy LSAP tie-breaking`, `.noul` vs `.confidence`, Docker `central_data` volume & `extra_hosts`, same-origin `go2rtc` proxy) vào `LESSONS.md`, cập nhật `README.md` và `docs/11-FINAL-TECH-STACK-DECISION-MATRIX.md`.
4. **Verify Toàn Diện Trước Khi Review Cuối Nhánh:**
   - `.venv/bin/ruff check .` -> `All checks passed!`
   - `.venv/bin/pytest tests/unit -q` -> 100% pass, 0 skipped
   - `.venv/bin/pytest tests/integration -v` -> **6/6 PASSED, 0 skipped**
   - `docker build -f ops/Dockerfile.central -t edge-mtmc-central:m6-check .` + smoke import `central.api, central.verifier` -> PASS
   - Kiểm tra Qdrant live collection count clean (`[]`).
