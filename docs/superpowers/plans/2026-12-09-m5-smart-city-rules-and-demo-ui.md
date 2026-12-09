# Milestone M5: Smart City Rules & Demo UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the 2-tier / 3-layer Smart City Rule Engine (`IllegalParking`, `Intrusion` + directed `VirtualFence`, `Loitering`, `AbandonedObject` + `DualRateMODDetector`), `SQLite WAL` persistence, thread-safe `WebhookDispatcher`, FastAPI REST/WS alert/ROI endpoints, zero-build 2D Tactical Map UI, Rerun `.rrd` replay exporter, Anti-False-Alarm benchmark (`>= 70%` FA reduction), and live M5 E2E integration tests.

**Architecture:** Tracklet kinematics and Layer-1 Persistence (`>= 10` frames OR `>= 800 ms`) are keyed strictly by `(cam_id, local_id)` to isolate overlapping-camera footpoint projection jitter (`1.68 m` median in `Town01-O-day`), while Layer-2/3 Global Dedup FSMs aggregate members per `(is_global_dedup, dedup_subject_key, rule_type, zone_id)` under disjoint `TrackStore._lock` / `RuleEngine._lock` / `WarmDatabase._lock` boundaries. FastAPI serves a strict DOM-safe single-file `<canvas>` tactical map (`central/static/index.html`) backed by `WS /ws/live-map` per-connection alert cursors and CPU-only `Dockerfile.central`, while `eval/bench_rules.py` and `eval/export_rerun.py` run offline on `Synthehicle Town01-O-day` + `YOLO11s` cached detections + synthetic 4-rule scenarios.

**Tech Stack:** Python `3.12.16` (`uv`), `FastAPI`, `Pydantic v2`, `sqlite3` (`WAL`), `httpx>=0.27.0`, `NumPy` + lazy `OpenCV` (`DualRateMODDetector` only), `PyYAML`, `Prometheus Client`, `rerun-sdk>=0.23.0` (`0.45.0`), `HTML5 Canvas` + Vanilla JS, Docker (`MediaMTX`, `NATS JetStream`, `Qdrant`).

**Spec:** [2026-12-09-m5-smart-city-rules-and-demo-ui-design.md](../specs/2026-12-09-m5-smart-city-rules-and-demo-ui-design.md)

---

## Global Constraints

- **CPU-only `Central` & lazy `cv2`:** `ops/Dockerfile.central` must NEVER install `torch`, `tensorrt`, `opencv-python`, or `rerun-sdk`; `analytics/__init__.py` and top-level `analytics/{geometry,state_machine,rules,dual_rate_mod}.py` must NEVER eagerly `import cv2` (lazy import inside `DualRateMODDetector` methods only).
- **2-Tier Lock & Async Safety:** Never hold `TrackStore._lock` across `RuleEngine`, `WarmDatabase`, or `WebhookDispatcher` calls, and never nest locks in opposite order. `WebhookDispatcher.__init__` must allocate zero asyncio objects (`start()`/`stop()` live in FastAPI `lifespan` *after* `await consumer.start()`, and skip spawning worker tasks when `urls` is empty to preserve the M1–M4 `tests/unit/test_api_and_store.py:484-553` task-count invariant).
- **Pixel vs World Separation:** Never compare pixel `bbox` dimensions or pixel points against world meter thresholds or world ROIs (`AbandonedObjectRule` and `IllegalParkingRule` split `world` meters vs `pixel` px strictly via `RuleObservation.point_for_zone`).
- **Backward Compatibility:** Preserve all `236` existing unit tests and `4` existing integration tests (`create_app()` with `sqlite_path=None`, `topology_path=None`, `rules_config_path=None`, `enable_rules=True`, and `get_topology_response()` returning `cameras=[]` when unconfigured and no ROIs exist).
- **Dependency & Git Hygiene:** Pin `"rerun-sdk>=0.23.0"` in `pyproject.toml` (leaving `tensorrt-cu12`, `torch cu128`, `onnxruntime-gpu<1.27.0` untouched); add `*.db`, `*.db-wal`, `*.db-shm`, `*.sqlite*`, `*.rrd` to `.gitignore`.
- **Gate Metrics & Exact Reporting:** `eval/bench_rules.py` must prove `episode_false_alarm_reduction_pct >= 70.0`, `frame_false_alarm_reduction_pct >= 70.0`, `true_event_recall >= 0.95`, `cross_cam_dedup_rate == 1.0`, `dual_rate_retention_frames >= 750`, and `rule_eval_p95_ms <= 5.0` on real `Town01-O-day` + `YOLO11s` + controlled 4-rule scenarios; `STATUS.md` and `LESSONS.md` must cite exact measured JSON values only.

## Review Focus

1. Overlapping camera interleaving (`C01` and `C02` projections differing by `1.68–3.2 m` at `10 Hz`) or out-of-order clock skew (`ts_ms <= last_obs_ts_ms`) -> per-`(cam_id, local_id)` kinematics keep stationary parked vehicles locked (`global_condition = any(member_active)`), while `RuleEngine` guards timestamps monotonically (`Task 2`).
2. `LoiteringRule` exit+re-entry within `max_gap_ms` (e.g. `4.5 s <= 5.0 s`) or un-observed gap jumps (`> 5.0 s` with 0 outside frames) -> checks `gap_ms > max_gap_ms` on *every* observation including re-entry and sets `dt_ms = 0` on the re-entry frame (`Task 2`).
3. Concurrent `apply_update` thread (`asyncio.to_thread`) colliding with `apply_keyframe` merge (`"C01:1" -> "G000001"`) or `apply_closed` -> `RuleEngine._rebound_aliases` resolves stale IDs transparently, `WarmDatabase.merge_global_track` migrates `local_tracklets` + `alerts` atomically without cascade-deletion, and `WebhookDispatcher.enqueue` wakes the loop safely via `call_soon_threadsafe` clearing the wake event before draining (`Task 2`, `Task 4`, `Task 5`).
4. Empty/single-point DB or crafted `#` / `<script>` strings in `zone_id` / `global_id` / `ack_note` hitting UI (`central/static/index.html`) or `PUT /rois` on non-existent camera -> handler checks `404 CV_API_002` before geometry `400 CV_RULE_002`, UI uses strict `createElement`/`textContent`/`encodeURIComponent` with zero `.innerHTML`, and canvas clamps span `>= 20.0` (`Task 5`, `Task 6`).
5. `DualRateMODDetector` encountering active intersection vehicles (`6,000–15,000 px²`) or a departed frame-0 parked car -> suppresses blobs matching active SCT bboxes (`IoU >= 0.4`), filters low-gradient empty-asphalt ghosts over a dilated bbox margin, and preserves true dropped bags `>= 750–900+` frames past `T_abandon = 25s` (`Task 3`).

---

### Task 1: Dependencies, Geometry Validation & Schema Contracts

**Files:**
- Modify: `pyproject.toml:8-35`, `.gitignore:60-76`, `common/schemas.py:1-350`, `uv.lock`
- Create: `analytics/__init__.py`, `analytics/geometry.py`
- Test: `tests/unit/test_geometry_and_schemas.py`

**Interfaces:**
- Consumes: `common/errors.py` (`AppError`, `ErrorCode`), `common/schemas.py` (`NonBoolInt`, `FiniteFloat`, `CoordSpace`, `Point2D`, `TopologyCameraItem`)
- Produces:
  - In `common/schemas.py`: `ZoneType`, `AlertRuleType`, `AlertState`, `AlertAction`, `ZoneROISchema`, `CameraROIsUpdateRequest`, `CameraROIsUpdateResponse`, `AlertItem` (with `dwell_sec: FiniteFloat | None = None`), `AlertsListResponse`, `AlertPatchRequest`, `AbandonedCandidateItem` (`x2 > x1, y2 > y1`), `AbandonedCandidateBatchRequest`, `TopologyCameraItem.rois: list[ZoneROISchema] = Field(default_factory=list)`
  - In `analytics/geometry.py`: `ZoneROI` dataclass/adapter, `validate_zone_geometry(zone: ZoneROI | ZoneROISchema) -> list[tuple[float, float]]`, `point_in_polygon(pt, vertices) -> bool`, `segments_cross(p0, p1, q0, q1) -> bool`, `polyline_crossed_directed(prev_pt, curr_pt, fence_vertices, direction="any") -> int`, `point_to_polygon_distance(pt, vertices) -> float`

- [ ] **Step 1: Write failing unit tests for ROI validation, directed fence crossing, polygon geometry, and M5 Pydantic schemas**

In `tests/unit/test_geometry_and_schemas.py`:
- Verify lazy import purity: subprocess `python -c "import sys, analytics, analytics.geometry; assert 'cv2' not in sys.modules and 'torch' not in sys.modules"`.
- Verify `validate_zone_geometry` accepts valid rectangles/concave L-polygons, strips closing duplicate vertex `[p0, p1, p2, p0]` cleanly (accepting 4-item triangle `[a, b, c, a]` while rejecting 3-item `[a, b, a]` as `< 3` vertices with `AppError(ErrorCode.CV_RULE_002)`), rejects figure-8 shared-vertex polygons, rejects zero-area collinear polygons, rejects self-intersecting bowtie polygons, rejects 3-vertex 180-deg foldback `virtual_fence` `[(0,0), (10,0), (5,0)]`, while allowing monotonic straight 3-vertex fence `[(0,0), (5,0), (10,0)]`.
- Verify `point_in_polygon` (inside, edge boundary, exterior), `segments_cross` (crossing, non-crossing, collinear touching), and `polyline_crossed_directed` (`direction="left_to_right"` vs `"right_to_left"` vs `"any"` returning `+1` / `-1` / `0`, plus stationary segment returning `0`).
- Verify `ZoneROISchema`, `AlertItem`, `AlertPatchRequest`, `AbandonedCandidateItem` reject `bool`, `NaN`, `Inf`, inverted bbox `x2 <= x1`, and verify `TopologyCameraItem(cam_id="C01")` still defaults `rois=[]` cleanly.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_geometry_and_schemas.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'analytics'`).

- [ ] **Step 3: Update `pyproject.toml`, `.gitignore`, `uv sync`, `common/schemas.py`, and implement `analytics/__init__.py` & `analytics/geometry.py`**

- Update `pyproject.toml` adding `"rerun-sdk>=0.23.0"`, run `uv sync`, and check `.venv/bin/python -c "import rerun as rr, torch, tensorrt; rec = rr.RecordingStream('test'); print(rr.__version__, torch.__version__, tensorrt.__version__)"`.
- Update `.gitignore` with `*.db`, `*.db-wal`, `*.db-shm`, `*.sqlite*`, `*.rrd`.
- Extend `common/schemas.py` preserving every M1–M4 validator/field. Note: keep `ZoneROISchema` structural so API handler controls `404 CV_API_002` before `400 CV_RULE_002`.
- Implement `analytics/__init__.py` (no `cv2`!) and `analytics/geometry.py` with scale-normalized `_orientation`, normalized adjacent 180-deg foldback check, origin-shifted shoelace area, and `_segments_intersect` (non-adjacent edges).

- [ ] **Step 4: Run targeted tests + M1–M4 schema/unit regression + `ruff`**

Run: `.venv/bin/pytest tests/unit/test_geometry_and_schemas.py tests/unit/test_schemas.py -v && .venv/bin/ruff check pyproject.toml common/schemas.py analytics/ tests/unit/test_geometry_and_schemas.py`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock .gitignore common/schemas.py analytics/__init__.py analytics/geometry.py tests/unit/test_geometry_and_schemas.py
git commit -m "feat(analytics): add M5 schemas, ROI validation, and 2D geometry primitives"
```

---

### Task 2: 2-Tier Anti-False-Alarm FSM, 4 Rules & Town01 Config

**Files:**
- Create: `analytics/state_machine.py`, `analytics/rules.py`, `configs/rules/synthehicle_town01_rules.yaml`
- Test: `tests/unit/test_rules_and_fsm.py`

**Interfaces:**
- Consumes: `analytics/geometry.py`, `common/errors.py` (`ErrorCode`), `common/logging.py` (`get_logger`), `common/schemas.py` (`CoordSpace`), `tracking/mtmc/topology.py` (`CameraTopology` optional)
- Produces:
  - In `analytics/state_machine.py`: `RuleObservation`, `AlertRecord`, `PersistenceTracker`, `GlobalDedupFSM`, `RuleEngineConfig`
  - In `analytics/rules.py`: `RuleEngine(config: RuleEngineConfig, *, on_storm_muted: Callable[[str], None] | None = None)` with thread-safe `set_camera_rois`, `get_camera_rois`, `get_all_rois`, `process_observations`, `evaluate_abandoned_candidates`, `rebind_global_id`, `on_track_closed`, `tick_camera`, `consume_resolved_alerts`, `load_rule_config(path: Path | str)`
  - `configs/rules/synthehicle_town01_rules.yaml`: Town01 world coordinates `x ∈ [-9, 175], y ∈ [101, 285]`, `no_parking`, `restricted_zone`, `virtual_fence`, `sensitive_zone`, `abandon_zone` + rule thresholds

- [ ] **Step 1: Write failing unit tests for 2-tier kinematics/FSM, all 4 rules, Review Focus cases, and YAML loader**

In `tests/unit/test_rules_and_fsm.py`:
- **Persistence & Hysteresis:** 5-frame noise flicker in zone (`< 10` frames & `< 800 ms`) emits zero alerts across two cameras (5 frames on `C01` + 5 frames on `C02` do not bypass persistence); exit/entry 1-frame flicker (`enter=2, exit=3`) resets cleanly; track ID reuse after `on_track_closed` starts fresh from zero persistence/dwell.
- **IllegalParking + Multi-Cam Interleave + Red Light + Slow Crawl:**
  - `C01` and `C02` alternating `10 Hz` observations with `2.0 m` cross-cam projection offset for a truly stopped vehicle in `no_parking` confirms **1** `ILLEGAL_PARKING` alert at `30s`, `cross_cam_dedup` fires zero duplicate alerts (`global_condition = any(member.active)`), and `triggered_ts_ms` back-anchors to stationary window start.
  - Red-light intersection (`2+` stopped neighbor cars `< 0.5 m/s` within `20m` outside zone OR `median < 1.0 m/s` within `25m`, even while perpendicular cars travel at `3.0 m/s`) suppresses `ILLEGAL_PARKING`; `2+` parked cars *inside* `no_parking` on an otherwise empty street do NOT self-suppress!
  - Slow crawl (`0.15 m/s`, `0.75m / 5s`) is caught by `anchor_xy` drift (`> 2.0m`) -> zero alert. Already-`CONFIRMED` car stays `CONFIRMED` across transient congestion without double-firing.
- **Intrusion (`restricted_zone` & directed `virtual_fence`):**
  - Polygon containment `>= 1.5s` fires `INTRUSION`.
  - Directed `virtual_fence` ignores outward crossing, latches inward crossing (`+1`) even though crossing is a 1-frame event (`enter_hysteresis=2` bypassed), cancels on reverse bounce within `1.5s`, and confirms after `1.5s` sustained inside presence.
- **Loitering (gap-tolerant & skew-safe):**
  - Inside `25s` + outside `4.5s` (`<= 5s`) + inside `20s` confirms `LOITERING` at `45s` total *inside* time (`dt_ms = 0` on re-entry frame — oscillating `100ms in / 4.9s out` MUST NOT trigger in 10 cycles!). Un-observed `> 5s` gap resets on next observation; out-of-order `ts_ms <= last_obs_ts_ms` ignored.
- **AbandonedObject (`world` vs `pixel` + Owner History) & Lifecycle:**
  - World candidate (`3.0m` separation, NOT `2.5 * 50px = 125m`!) with prior owner within `10s / 2.5m` separating `> 3.0m` confirms after `20s`; missing prior owner (`require_prior_owner=True`) or returning owner cancels; cross-cam `C01`/`C02` MOD candidates `1.5m` apart deduplicate to 1 alert with `evidence_meta["owner_global_id"]`.
  - `rebind_global_id` migrates state & `_rebound_aliases` forwards stale-ID updates without duplicate alerts; `COOLDOWN -> RESOLVED` populates `consume_resolved_alerts()`; Storm > `max_alerts_per_min_per_cam` triggers `CV_RULE_001` mute & `on_storm_muted` callback; `load_rule_config("configs/rules/synthehicle_town01_rules.yaml")` loads cleanly.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_rules_and_fsm.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'analytics.state_machine'`).

- [ ] **Step 3: Implement `analytics/state_machine.py`, `analytics/rules.py`, and `configs/rules/synthehicle_town01_rules.yaml`**

- Keep `RuleEngine._lock` enclosing all state mutations; invoke `on_storm_muted` *after* releasing `self._lock`.
- Separate `(is_global_dedup, dedup_subject_key, rule_type, dedup_zone_key)` FSM keys cleanly; store `(cam_id, local_id)` members inside each FSM; maintain closed-timestamp guard per `(cam_id, local_id)`.
- Populate `evidence_meta` (`dwell_sec`, `zone_type`, `owner_global_id`, `world_xy`, etc.).

- [ ] **Step 4: Run targeted tests + `ruff`**

Run: `.venv/bin/pytest tests/unit/test_rules_and_fsm.py -v && .venv/bin/ruff check analytics/ configs/rules/ tests/unit/test_rules_and_fsm.py`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add analytics/state_machine.py analytics/rules.py configs/rules/synthehicle_town01_rules.yaml tests/unit/test_rules_and_fsm.py
git commit -m "feat(analytics): add 2-tier anti-false-alarm FSM, 4 Smart City rules, and Town01 config"
```

---

### Task 3: Dual-Learning-Rate MOD Detector (`analytics/dual_rate_mod.py`)

**Files:**
- Create: `analytics/dual_rate_mod.py`
- Test: `tests/unit/test_dual_rate_mod.py`

**Interfaces:**
- Consumes: `common/schemas.py` (`AbandonedCandidateItem`), `analytics/rules.py` (`RuleEngine.evaluate_abandoned_candidates`), lazy `cv2`, `numpy`
- Produces:
  - `DualRateCandidate` dataclass (`blob_id`, `cam_id`, `ts_ms`, `bbox_xyxy`, `centroid_xy`, `foot_xy`, `area_px`, `frames_static`)
  - `DualRateMODDetector(cam_id, alpha_fast=0.05, alpha_slow=0.0005, alpha_slow_fg_leak=0.0001, diff_thresh=20.0, warmup_frames=30, min_area_px=120, max_area_px=25000, candidate_min_frames=5, track_suppress_iou=0.4)` with `update(frame_bgr, ts_ms, active_bboxes_xyxy=None) -> list[DualRateCandidate]` and `reset()`

- [ ] **Step 1: Write failing unit tests for DualRateMODDetector (lazy cv2, 900+ frame retention vs single-rate absorption, track suppression, ghost check, AbandonedObject integration)**

In `tests/unit/test_dual_rate_mod.py`:
- Subprocess check verifying importing `analytics.dual_rate_mod` leaves `cv2` absent from `sys.modules`.
- Synthetic clip test (`30 FPS`, `1,000` frames): empty floor warmup (`40` frames), person/carrier enters at `frame=40` near `(120, 120)`, drops `20x20` textured suitcase at `frame=80`, exits cleanly by `frame=120`, suitcase remains stationary through `frame=1000` (`29.3s` stationary): assert `DualRateMODDetector` detects the dropped bag reliably across **`>= 750` frames** (past `T_abandon = 25s`), whereas a single-rate `alpha=0.01` baseline absorbs it `< 350` frames.
- Active-track suppression test: static car bbox passed in `active_bboxes_xyxy` with `IoU >= 0.4` yields zero `DualRateCandidate` blobs.
- Ghost rejection test: object present during warmup (`frames 0..45`) drives off -> low-gradient empty-asphalt hole (`grad_curr << grad_bg` on dilated bbox margin) is rejected rather than promoted.
- End-to-end python bridge: feed `DualRateMODDetector` output + person owner track into `RuleEngine` (`world` or `pixel`) -> confirms `ABANDONED_OBJECT` alert with `owner_global_id`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_dual_rate_mod.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'analytics.dual_rate_mod'`).

- [ ] **Step 3: Implement `analytics/dual_rate_mod.py`**

- Keep `import cv2` strictly inside `_lazy_cv2()` helper called inside `update()`.
- Implement Dual-EMA `B_fast`/`B_slow`, selective update + `alpha_slow_fg_leak`, dilated bbox gradient ratio ghost filter, active-track IoU suppression, and stable `blob_id` tracking across frames.

- [ ] **Step 4: Run targeted tests + `ruff`**

Run: `.venv/bin/pytest tests/unit/test_dual_rate_mod.py -v && .venv/bin/ruff check analytics/dual_rate_mod.py tests/unit/test_dual_rate_mod.py`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add analytics/dual_rate_mod.py tests/unit/test_dual_rate_mod.py
git commit -m "feat(analytics): add Dual-Learning-Rate MOD detector with track/ghost suppression"
```

---

### Task 4: Warm SQLite WAL DB & Thread-Safe Async Webhook Dispatcher

**Files:**
- Create: `central/db.py`, `central/webhooks.py`
- Test: `tests/unit/test_db_and_webhooks.py`

**Interfaces:**
- Consumes: `common/errors.py` (`ErrorCode`), `common/logging.py` (`get_logger`), `common/schemas.py` (`AlertItem`, `ZoneROISchema`), `httpx`
- Produces:
  - `WarmDatabase(db_path: str | Path = ":memory:")` with `upsert_camera_rois`, `load_all_camera_rois` (preserves empty `[]` list keys!), `upsert_global_track`, `upsert_local_tracklet`, `merge_global_track` (atomic transaction + `rebound_aliases` guard preventing zombie `old_gid`), `insert_alert`, `list_alerts`, `get_alert`, `patch_alert` (`returns (updated_alert, prev_state)`), `mark_alert_resolved`, `close()`
  - `WebhookDispatcher(urls: list[str], *, secret: str | None = None, max_retries: int = 3, base_backoff_sec: float = 0.2, timeout_sec: float = 3.0, queue_maxsize: int = 1000, transport: httpx.AsyncBaseTransport | None = None, on_failure: Callable[[str], None] | None = None)` with `start()`, `stop()`, `enqueue(alert: AlertItem) -> bool`, `has_active_targets`

- [ ] **Step 1: Write failing unit tests for SQLite WAL schema/merges/monotonicity and WebhookDispatcher loop-safety/thread-enqueue/retries**

In `tests/unit/test_db_and_webhooks.py`:
- **SQLite (`WarmDatabase`):**
  - Initialize `:memory:` and `tmp_path / "sub" / "central.db"` (verifying auto `mkdir` and `WAL` journal mode).
  - Insert `global_tracks`, `local_tracklets`, and `alerts` for `"C01:1"`, call `merge_global_track("C01:1", ...) -> "G000001"`, verify `local_tracklets` and `alerts` now point to `"G000001"` (zero cascade-deleted rows!), `"C01:1"` is gone, and a delayed `upsert_global_track("C01:1")` respects `rebound_aliases` without resurrecting `"C01:1"`.
  - Verify `upsert_local_tracklet` monotonicity (`status="active"` with older/equal `end_ts_ms` does NOT revert `"closed"`).
  - Verify `load_all_camera_rois()` distinguishes never-configured camera (`not in dict`) vs operator-cleared camera (`"C01": []`).
  - Verify `mark_alert_resolved` transitions `"CONFIRMED" -> "RESOLVED"` while preserving `"ACKED"` / `"FALSE_POSITIVE"`.
- **Webhooks (`WebhookDispatcher`):**
  - Verify `WebhookDispatcher(["http://example.test/hook"])` constructs cleanly **outside any running event loop** without `RuntimeError`.
  - Verify enqueue from a worker thread (`await asyncio.to_thread(dispatcher.enqueue, alert)`) reliably wakes and delivers POST JSON + `X-Webhook-Signature: sha256=...` via `httpx.MockTransport` without lost-wakeup hangs.
  - Verify transient 500 -> 500 -> 200 succeeds cleanly, and 3 consecutive failures invoke `on_failure` and emit structured `CV_RULE_003` log without crashing worker.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_db_and_webhooks.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'central.db'`).

- [ ] **Step 3: Implement `central/db.py` and `central/webhooks.py`**

- Follow strict lock safety (`WarmDatabase._lock`, `WebhookDispatcher._buf_lock`), clear `_wake_event` safely before draining `_pending`, release connections cleanly in `close()` / `stop()`.

- [ ] **Step 4: Run targeted tests + `ruff`**

Run: `.venv/bin/pytest tests/unit/test_db_and_webhooks.py -v && .venv/bin/ruff check central/db.py central/webhooks.py tests/unit/test_db_and_webhooks.py`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add central/db.py central/webhooks.py tests/unit/test_db_and_webhooks.py
git commit -m "feat(central): add SQLite WAL warm store and thread-safe async webhook dispatcher"
```

---

### Task 5: Central TrackStore Hooks, FastAPI Alert/ROI Endpoints & CPU Docker/Compose

**Files:**
- Modify: `central/store.py:125-994`, `central/api.py:1-428`, `ops/Dockerfile.central:1-28`, `ops/docker-compose.yml:37-61`
- Test: `tests/unit/test_api_rules_and_alerts.py`

**Interfaces:**
- Consumes: `analytics/rules.py` (`RuleEngine`, `load_rule_config`), `analytics/state_machine.py` (`RuleObservation`), `analytics/geometry.py` (`validate_zone_geometry`), `central/db.py` (`WarmDatabase`), `central/webhooks.py` (`WebhookDispatcher`)
- Produces:
  - Updated `TrackStore` (`rule_engine`, `db`, `on_alerts`, `on_storm_muted`, `latest_alert_seq()`, `build_ws_snapshot_with_cursor()`, `evaluate_abandoned_candidates()`, `set_camera_rois()`, `list_alerts()`, `patch_alert()`, `tick_camera` on `ev.objects=[]`, `on_track_closed` on `apply_closed`/`evict_expired`, `rebind_global_id` + `db.merge_global_track` on `apply_keyframe`, `rois` in `get_topology_response()`)
  - Updated `central/api.py`: `GET /`, `GET /ui`, `/static`, `PUT /api/v1/cameras/{cam_id}/rois`, `GET /api/v1/alerts`, `PATCH /api/v1/alerts/{alert_id}`, `POST /api/v1/analytics/candidates`, `WS /ws/live-map` per-client cursor, Prometheus alert/FP/storm/webhook counters, `create_app(...)` & `create_app_from_env()` env vars (`RULES_CONFIG_PATH`, `CENTRAL_SQLITE_PATH`, `ALERT_WEBHOOK_URLS`, `ALERT_WEBHOOK_SECRET`, `ENABLE_RULES`)
  - Updated `ops/Dockerfile.central` & `ops/docker-compose.yml`

- [ ] **Step 1: Write failing unit tests for Central ROI/Alert/Candidate APIs, WS per-client alert fanout, ROI hydration precedence & lock isolation**

In `tests/unit/test_api_rules_and_alerts.py`:
- `PUT /api/v1/cameras/{cam_id}/rois`:
  - Returns `404 CV_API_002` when topology configured and `cam_id` unknown (checked *before* invalid geometry!).
  - Returns `400 CV_RULE_002` on self-intersecting polygon or duplicate `zone_id`.
  - Returns `200`, updates `GET /api/v1/cameras/topology` (`cameras[].rois`), survives restart when hydrated from `CENTRAL_SQLITE_PATH` overriding YAML defaults (including explicit `[]` empty deletion!).
  - Returns `503 CV_API_004` when `enable_rules=False`.
- `GET /api/v1/alerts` + `PATCH /api/v1/alerts/{alert_id}` + `WS /ws/live-map`:
  - Send valid track updates triggering `INTRUSION`, verify `GET /api/v1/alerts` filtering (`rule_type`, `state`, `cam_id`, `since_ms`), `400 CV_API_001` on bad enum, `PATCH /api/v1/alerts/{id}` (`ack` -> `ACKED`, `false_positive` -> `FALSE_POSITIVE` idempotently counting `central_false_positives_total` once!), `404 CV_API_002` on missing alert.
  - Connect **2** WebSocket clients simultaneously to `/ws/live-map` and verify BOTH receive every new alert in `new_alerts` without stealing from each other.
  - Submit `POST /api/v1/analytics/candidates` (with person owner track + world projection via topology) and verify `ABANDONED_OBJECT` alert triggers and exposes `dwell_sec` + `owner_global_id`.
  - Verify `TrackStore._lock` is NOT held during `RuleEngine` or `WarmDatabase` calls, `apply_closed` notifies `RuleEngine`, and `apply_keyframe` merge migrates provisional alerts cleanly.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_api_rules_and_alerts.py -v`
Expected: FAIL (`404 Not Found` / missing kwargs on `TrackStore`).

- [ ] **Step 3: Implement `central/store.py`, `central/api.py`, `ops/Dockerfile.central`, and `ops/docker-compose.yml`**

- Carefully verify `central/api.py` `lifespan` starts `WebhookDispatcher` *after* `await consumer.start()` and only spawns its task when `urls` is non-empty!
- Create placeholder or minimal `central/static/index.html` ONLY if needed for FastAPI `StaticFiles`/`FileResponse` check (Task 6 builds the full UI; for Task 5 test/Docker sanity, create a minimal valid `central/static/index.html` placeholder if absent, or write full UI in Task 6). Better: create a minimal HTML5 stub in `central/static/index.html` right here if needed for `GET /` `StaticFiles`, then replace it cleanly in Task 6!

- [ ] **Step 4: Run targeted tests + FULL M1–M4 unit test suite + `ruff` + CPU Docker build smoke check**

Run:
1. `.venv/bin/pytest tests/unit/test_api_rules_and_alerts.py tests/unit/test_api_and_store.py -v`
2. `.venv/bin/ruff check central/ common/ analytics/ ops/ tests/unit/test_api_rules_and_alerts.py`
3. `docker build -f ops/Dockerfile.central -t edge-mtmc-central:m5-test .` and run `docker run --rm edge-mtmc-central:m5-test python -c "import central.api, analytics.rules; print('CPU-only central import OK')"` (no GPU/cv2/rerun packages).
Expected: All tests PASS and Docker CPU smoke PASS.

- [ ] **Step 5: Commit**

```bash
git add central/store.py central/api.py central/static/index.html ops/Dockerfile.central ops/docker-compose.yml tests/unit/test_api_rules_and_alerts.py
git commit -m "feat(central): wire RuleEngine, WarmDatabase, REST/WS alert APIs, and CPU Dockerfile"
```

---

### Task 6: 2D Tactical Map Demo UI (`central/static/index.html`)

**Files:**
- Modify: `central/static/index.html`
- Create: `tests/unit/test_demo_ui.py`

**Interfaces:**
- Consumes: `GET /api/v1/cameras/topology`, `PUT /api/v1/cameras/{cam_id}/rois`, `GET /api/v1/alerts`, `PATCH /api/v1/alerts/{alert_id}`, `GET /api/v1/tracks/global/{global_id}`, `WS /ws/live-map`
- Produces: Zero-build air-gapped SPA at `central/static/index.html` served at `GET /` & `GET /ui`

- [ ] **Step 1: Write failing unit tests for Demo UI serving, offline safety, DOM XSS absence, and JS syntax**

In `tests/unit/test_demo_ui.py`:
- Verify `GET /` and `GET /ui` return `200`, `text/html`, zero external `http://`/`https://` CDN `<script>`/`<link>` tags, zero `.innerHTML` / `insertAdjacentHTML` / inline `onclick=`/`onchange=` strings in HTML/JS source.
- Verify JS references all required API endpoints (`/api/v1/cameras/topology`, `/api/v1/cameras/`, `/rois`, `/api/v1/alerts`, `/api/v1/tracks/global/`, `/ws/live-map`), uses `encodeURIComponent`, guards `max(span, 20.0)` and `devicePixelRatio`, auto-selects `wss:`/`ws:`, and re-fetches `/api/v1/alerts` inside `ws.onopen`.
- Extract `<script>` block cleanly and run `node --check` via `subprocess` if `node` binary is available on host (skip gracefully only if `node` absent — never fail on missing node in Python-only unit test, while running full HTML/JS validation in Python).

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_demo_ui.py -v`
Expected: FAIL on stub HTML assertions.

- [ ] **Step 3: Implement full zero-build Dark-Mode 2D Tactical Map UI (`central/static/index.html`)**

- Clean dark Smart City Ops layout: Top header (`WS` live badge, `Active Tracks`, `Confirmed Alerts`, `False Positives` badges, rule/state filters, `Draw ROI` toggle + `zone_type` + `camera` selector + `Save ROI` / `Cancel Draw` / `Reset View` buttons).
- `<canvas>` HiDPI (`devicePixelRatio` + `ResizeObserver`), pan/zoom, world grid, `C01..C04` camera origins + overlap links, `zone_id`-deduplicated ROI polygons & directed `virtual_fence` arrows, live trails, color-coded class dots, pulsing red alert halo around `CONFIRMED` global IDs, click-to-inspect tracks.
- Right sidebar: Alerts Feed (`ACK` / `False Alarm` buttons via `addEventListener`, showing `dwell_sec`, `rule_type`, `global_id`, `cam_id`, `state`), Global Track Inspector (`cam_history`, `local_tracklets`, `evidence_meta.owner_global_id` click-through for `mod:*` alerts). Strict `createElement` + `.textContent` throughout.

- [ ] **Step 4: Run targeted tests + `ruff`**

Run: `.venv/bin/pytest tests/unit/test_demo_ui.py tests/unit/test_api_rules_and_alerts.py -v && .venv/bin/ruff check tests/unit/test_demo_ui.py`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add central/static/index.html tests/unit/test_demo_ui.py
git commit -m "feat(ui): add zero-build DOM-safe 2D Tactical Map web UI with live WS and ROI editor"
```

---

### Task 7: Anti-False-Alarm Benchmark, Rerun `.rrd` Export, Live E2E Test & Docs

**Files:**
- Create: `eval/bench_rules.py`, `eval/export_rerun.py`, `tests/integration/test_m5_rules_ui_e2e.py`
- Modify: `STATUS.md`, `LESSONS.md`
- Runtime Outputs (gitignored): `eval/results/M5_rules_eval.json`, `eval/results/M5_town01_demo.rrd`

**Interfaces:**
- Consumes: `analytics/{rules,dual_rate_mod,geometry,state_machine}.py`, `configs/rules/synthehicle_town01_rules.yaml`, `data/prepared/synthehicle/Town01-O-day/{gt_mtmc.txt,topology.yaml,C01/seqinfo.ini}`, `eval/cache/synthehicle_val/Town01-O-day/det_063a048ee68f033f/*.npz`, `tracking/sct/factory.py` (`ImprovedSCTTracker` if used on cached detections), `rerun-sdk>=0.23.0`, live Docker NATS/Qdrant + uvicorn `Central`
- Produces: `eval/results/M5_rules_eval.json`, `eval/results/M5_town01_demo.rrd`, `tests/integration/test_m5_rules_ui_e2e.py`, updated `STATUS.md` & `LESSONS.md`

- [ ] **Step 1: Write unit/smoke tests or contract checks inside `tests/unit/test_bench_and_rerun_smoke.py` + write live integration test `tests/integration/test_m5_rules_ui_e2e.py`**

In `tests/unit/test_bench_and_rerun_smoke.py`:
- Fast unit test verifying `eval/export_rerun.py` helper reads `seqinfo.ini` FPS (`10.0`), exports a valid minimal `.rrd` (`RRF2` header bytes, `> 0 bytes`) into `tmp_path`, and `eval/bench_rules.py` computes honest episode + frame FA reduction metrics without division by zero.

In `tests/integration/test_m5_rules_ui_e2e.py` (live infra, zero skips when NATS/Qdrant reachable — fails cleanly if prereqs down, matching M3/M4 test style!):
- Spins up live `FastAPI/uvicorn` Central app with real **NATS JetStream**, **Qdrant** (isolated temp collection cleaned up in `finally`!), **SQLite WAL** (`tmp_path / "m5_e2e.db"`), `Town01-O-day/topology.yaml`, `RuleEngine` (`synthehicle_town01_rules.yaml`), and a live local asyncio HTTP webhook receiver (first 3 requests fail -> verifies 3x retry + `CV_RULE_003`, subsequent requests return `200` and verify `HMAC-SHA256`!).
- Publishes real NATS `TrackletUpdateEvent` / `TrackletKeyframeEvent` / `TrackletClosedEvent` + calls `POST /api/v1/analytics/candidates`:
  1. Verifies `GET /` & `GET /ui` return `200` HTML.
  2. Verifies `PUT /api/v1/cameras/C01/rois` returns `200` for valid polygon, `400 CV_RULE_002` for self-intersecting polygon, `404 CV_API_002` for unknown cam.
  3. Triggers all 4 rules (`ILLEGAL_PARKING` with dual-cam `C01`+`C02` dedup, `INTRUSION` over directed `virtual_fence`, `LOITERING` with gap tolerance, `ABANDONED_OBJECT` via candidates + owner track).
  4. Verifies `WS /ws/live-map` receives `new_alerts` + active track positions, `GET /api/v1/alerts` filters properly, `PATCH /api/v1/alerts/{id}` (`ack` + `false_positive`) updates SQLite & Prometheus `/metrics`, and MTMC merge `apply_keyframe` cleanly rebinds provisional alert IDs without losing `local_tracklets`.

- [ ] **Step 2: Run smoke test to verify RED**

Run: `.venv/bin/pytest tests/unit/test_bench_and_rerun_smoke.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'eval.bench_rules'`).

- [ ] **Step 3: Implement `eval/bench_rules.py` and `eval/export_rerun.py`, execute both on real `Town01-O-day` data + controlled 4-rule suite**

- Run `.venv/bin/python eval/bench_rules.py --out-json eval/results/M5_rules_eval.json --strict-gate` -> inspect JSON metrics (`episode_false_alarm_reduction_pct >= 70.0`, `frame_false_alarm_reduction_pct >= 70.0`, `true_event_recall >= 0.95`, `cross_cam_dedup_rate == 1.0`, `dual_rate_retention_frames >= 750`, `rule_eval_p95_ms <= 5.0`).
- Run `.venv/bin/python eval/export_rerun.py --seq-dir data/prepared/synthehicle/Town01-O-day --rules-config configs/rules/synthehicle_town01_rules.yaml --out-rrd eval/results/M5_town01_demo.rrd --max-frames 400` -> check `RRF2` header and size.

- [ ] **Step 4: Run live `tests/integration/` (all 5 integration tests), full `tests/unit/`, `ruff`, and update `STATUS.md` & `LESSONS.md` with exact verbatim measured JSON numbers**

Run:
1. `.venv/bin/pytest tests/unit -q`
2. `.venv/bin/pytest tests/integration -v` (requires `NATS` + `Qdrant` + `MediaMTX` running in Docker Compose `-p ops` -> **5/5 PASSED, 0 skipped**, Qdrant clean `[]`)
3. `.venv/bin/ruff check .`
- Update `STATUS.md` (add Table 5 + M5 verdict using strictly exact measured JSON metrics from `eval/results/M5_rules_eval.json`) and `LESSONS.md` (add M5 engineering lessons).

- [ ] **Step 5: Commit**

```bash
git add eval/bench_rules.py eval/export_rerun.py tests/unit/test_bench_and_rerun_smoke.py tests/integration/test_m5_rules_ui_e2e.py STATUS.md LESSONS.md
git commit -m "feat(m5): add anti-false-alarm benchmark, Rerun .rrd exporter, live E2E test, and docs"
```
