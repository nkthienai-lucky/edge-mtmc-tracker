# Improved Single-Camera Tracking Engine (M2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and benchmark a modular, FPS-invariant Single-Camera Tracking engine (`C-BIoU`, scale-proportional `NSA Kalman`, `SparseOpticalFlowCMC`, `MOG2MotionGate`, `ImprovedSCTTracker`, and `create_tracker()`) integrated across offline `eval/run_sct_eval.py` and online `EdgeWorker`, then execute the `VisDrone2019-MOT-val` ablation (`B0_internal`, `E1`, `E2`, cold-CMC `E2+CMC`) on cached `B0` detections and update `STATUS.md` / `LESSONS.md`.

**Architecture:** Implement pure NumPy/SciPy association and 8-state Kalman filtering in `tracking/sct/{cbiou,kalman}.py`, lazy-loaded OpenCV `CMC` / `MOG2MotionGate` in `tracking/sct/{cmc,mod_gate}.py`, and per-class lifecycle management + factory dispatch in `tracking/sct/{base,bytetrack_adapter,improved_tracker,factory,__init__}.py`. Wire the unified factory, backward-compatible `BaseTracker` properties, and isolated timing/cache accounting into `edge/main.py` and `eval/run_sct_eval.py`.

**Tech Stack:** Python 3.12 (`uv`), `numpy 2.5.5`, `scipy 1.18.1` (`linear_sum_assignment`), `opencv-python-headless 5.1.0`, `trackers 2.7.1`, `TrackEval`, `PyYAML`, `pytest`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-08-m2-improved-sct-engine-design.md`

---

## Global Constraints

- Detector weights and detection cache parity: `e1_cbiou_visdrone.yaml`, `e2_nsa_kalman_visdrone.yaml`, and `e2_cmc_visdrone.yaml` MUST copy `b0_bytetrack_visdrone.yaml`'s `detector:` block verbatim so `_resolve_detector()` computes `cache_key = "063a048ee68f033f"` and hits 100% of cached `B0` detections.
- Dependency isolation in `tracking/`: zero imports of `eval`, `ultralytics`, `nats`, or `fastapi`; `cbiou.py`, `kalman.py`, `base.py`, `improved_tracker.py` (when `use_cmc=False`), and importing `tracking.sct.{base,cbiou,kalman,improved_tracker}` MUST NOT eagerly load `cv2` or `supervision` (enforce PEP 562 `__getattr__` in `tracking/sct/__init__.py` and lazy `"bytetrack"` import in `tracking/sct/factory.py`).
- Finite Hungarian assignment: never pass `np.inf` or `NaN` to `scipy.optimize.linear_sum_assignment`; mask invalid pairs with finite `_DISALLOWED_COST = 1e6` and filter post-assignment strictly by `not invalid_mask[r, c]`.
- Pickle-free cache & honesty: `SparseOpticalFlowCMCCache` uses `.npz` with `allow_pickle=False` and 16-field `meta_json` validation; never fabricate metrics or modify detections/evaluation rules to chase KPI numbers; record cold-CMC `tracker_fps` on `E2+CMC` separately from `B0`'s cold end-to-end `108.90 FPS`.
- Lint & suite gate: `.venv/bin/ruff check .`, `.venv/bin/pytest tests/unit -v`, and `.venv/bin/pytest tests/integration/test_walking_skeleton.py -v` must stay green on every task.

## Review Focus

- `SparseOpticalFlowCMC.estimate()` fed `float64`/1-channel frames, odd `1904×1071` VisDrone resolution, negative box coords, or `calcOpticalFlowPyrLK` returning `(None, None, None)` → pinned in Task 3 (`test_cmc_handles_odd_dims_bad_frame_and_empty_pyrlk`).
- `MOG2MotionGate` safety-refresh tick on an empty static scene pulsing `EdgeHeartbeatEvent.motion_active=True`, or skipping detection when a track is `LOST` or `TENTATIVE` → pinned in Task 5 (`test_edge_worker_mod_gate_keeps_motion_active_false_on_safety_refresh_and_holds_lost_tentative`).
- Shrinking `LOST` track collapsing `w -> 1.0 px` under negative `vw` velocity so `Size-Ratio Guard (2.5x)` blocks re-association permanently → pinned in Task 2 (`test_kalman_coasting_arrests_negative_width_velocity_at_boundary`).
- Importing `tracking.sct.{cbiou,kalman,improved_tracker}` eagerly loading `cv2` via `tracking/sct/__init__.py` → `VanillaByteTrackAdapter` → `supervision` → pinned in Task 4 (`test_sct_core_modules_do_not_eager_import_cv2_or_supervision`).
- `eval/run_sct_eval.py` computing CMC twice when `warp_matrix` is passed, resetting between sequences, refreshing `CMCCache` after `"unhashed"` warmup, or conflating `cmc_ms`/`sct_ms`/`tracker_fps` → pinned in Task 6 (`test_run_sct_eval_cmc_timing_cache_and_sequence_reset`).

---

### Task 1: `C-BIoU`, Size-Ratio Guard & Finite Hungarian Matcher

**Files:**
- Create: `tracking/sct/cbiou.py`
- Test: `tests/unit/test_cbiou.py`

**Interfaces:**
- Consumes: `numpy`, `scipy.optimize.linear_sum_assignment`.
- Produces (`tracking/sct/cbiou.py`):
  - `compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray`
  - `compute_biou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray, beta: float = 0.0) -> np.ndarray`
  - `compute_size_ratio_rejection(boxes_a: np.ndarray, boxes_b: np.ndarray, size_ratio_max: float | None) -> np.ndarray`
  - `linear_match(boxes_a: np.ndarray, boxes_b: np.ndarray, *, beta: float = 0.0, min_biou: float = 0.20, size_ratio_max: float | None = 2.5) -> tuple[list[tuple[int, int]], list[int], list[int]]`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_cbiou.py`**
  Cover:
  - `test_biou_preserves_center_matches_iou_at_zero_and_links_disjoint_boxes`: verify `beta=0.0` equals standard IoU; verify two `20x20` boxes separated by `12 px` (`IoU == 0.0`) gain `BIoU > 0.15` at `beta=0.85` while `x_c, y_c` remain unchanged.
  - `test_biou_handles_zero_area_and_inverted_boxes_without_nan`: `w=0`/`h=0` and inverted `x2 < x1, y2 < y1` yield `0.0` with no `NaN`.
  - `test_size_ratio_guard_rejects_excessive_scale_and_validates_bounds`: `20x20` vs `60x20` (`ratio=3.0 > 2.5`) rejected even with high BIoU; `size_ratio_max=None` disables guard; `0.0 < size_ratio_max < 1.0`, `beta < 0`, `min_biou <= 0.0`, or non-finite inputs raise `ValueError`.
  - `test_linear_match_empty_inputs_and_no_inf_cost`: `(0, 4)` vs `(2, 4)` and disjoint `(2, 4)` vs `(2, 4)` return valid sorted unmatched indices without `inf`/`NaN` passed to `linear_sum_assignment`.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_cbiou.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 3: Implement `tracking/sct/cbiou.py`**
  Validate shapes `(N, 4)`, finiteness, `beta >= 0.0`, `min_biou in (0.0, 1.0]`, `size_ratio_max is None or size_ratio_max <= 0 or size_ratio_max >= 1.0`. Compute safe non-negative `w, h`, center-preserving `b^beta`, vectorized intersection/union with `np.where(union > 0.0, inter / union, 0.0)`, `size_ratio_rejected` using `max(w, 1e-3)` / `max(h, 1e-3)`, `invalid_mask = (biou <= 0.0) | (biou < min_biou) | size_ratio_rejected`, `cost[invalid_mask] = 1e6`, and filter matched `(r, c)` pairs strictly by `not invalid_mask[r, c]`.

- [ ] **Step 4: Run tests & lint**
  Run: `.venv/bin/pytest tests/unit/test_cbiou.py -v && .venv/bin/ruff check tracking/sct/cbiou.py tests/unit/test_cbiou.py` (expected PASS).

- [ ] **Step 5: Commit**
  `git add tracking/sct/cbiou.py tests/unit/test_cbiou.py && git commit -m "feat(sct): add C-BIoU matrix, size-ratio guard, and finite matcher"`

---

### Task 2: Scale-Proportional 8-State `NSA Kalman Filter`

**Files:**
- Create: `tracking/sct/kalman.py`
- Test: `tests/unit/test_nsa_kalman.py`

**Interfaces:**
- Consumes: `numpy`, `math`.
- Produces (`tracking/sct/kalman.py`):
  - `@dataclass(slots=True) class KalmanConfig`: `use_nsa_kalman: bool = True`, `nsa_alpha_min: float = 0.15`, `nsa_alpha_max: float = 4.0`, `coasting_velocity_damping: float = 0.5`, `sigma_p: float = 0.05`, `sigma_s: float = 0.05`, `sigma_qp: float = 0.05`, `sigma_qs: float = 0.05`, `sigma_qv: float = 0.00625`, `sigma_qvs: float = 0.00625`.
  - `class ScaleProportionalKalman`:
    - `initiate(z_xc_yc_w_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]`
    - `predict(mean: np.ndarray, cov: np.ndarray, *, is_lost: bool = False, coasting_velocity_damping: float | None = None) -> tuple[np.ndarray, np.ndarray]`
    - `update(mean: np.ndarray, cov: np.ndarray, z_xc_yc_w_h: np.ndarray, *, conf: float = 1.0) -> tuple[np.ndarray, np.ndarray]`
    - `mean_to_xyxy(mean: np.ndarray) -> np.ndarray`
    - `mean_to_bbox_xywh_and_foot(mean: np.ndarray) -> tuple[tuple[float, float, float, float], tuple[float, float]]`
  - `warp_kalman_state(mean: np.ndarray, cov: np.ndarray, warp_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_nsa_kalman.py`**
  Cover:
  - `test_kalman_matrices_scale_quadratically_with_box_dimensions`: verify $P_0, Q, R_{\text{base}}$ scale with $(w^2, h^2)$ for `200×100` vs `20×10`, with $Q$ evaluated on pre-predict $(w_{k-1}, h_{k-1})$ and $R_{\text{base}}$ on prior $(w_{k|k-1}, h_{k|k-1})$.
  - `test_nsa_kalman_adapts_step_by_confidence_and_clips_alpha`: verify `conf=0.90` moves state significantly closer to $z$ than `conf=0.20` when `use_nsa_kalman=True` (and identical when `False`); verify `conf=0.99` clips at `alpha_min=0.15`, `conf=0.10` clips at `alpha_max=4.0`, and non-finite `conf` raises `ValueError`.
  - `test_joseph_form_preserves_psd_over_500_steps`: alternate predict/update/coasting over 500 steps; assert covariance symmetry (`max_abs(P - P.T) < 1e-8`) and minimum eigenvalue `>= 0.0`.
  - `test_kalman_coasting_arrests_negative_width_velocity_at_boundary` *(Review Focus #3)*: damp `(vw, vh)` once inside `predict(is_lost=True)` before `F @ x`, clamp `w, h >= 1.0` cleanly using `<= 1.0`, zero negative `(vw, vh)` when hitting boundary `1.0`, and assert `w, h >= 1.0` without `NaN` over 50 lost steps.
  - `test_warp_kalman_state_transforms_mean_and_covariance_and_rejects_singular`: verify translation + rotation/scale affine transform on `(xc, yc, vx, vy, w, h)` + symmetric `P'`; reject `det(A) <= 1e-6` or reflection `det(A) < 0`.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_nsa_kalman.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 3: Implement `tracking/sct/kalman.py`**
  Implement exact spec equations: `w, h` clamped `>= 1.0` in `initiate`, `predict`, `update`, and `warp_kalman_state`; pre-`F @ x` coasting damping once when `is_lost=True`; Joseph-form update with `np.linalg.solve` (`1e-6 * I` + `pinv` only on `LinAlgError`); and `warp_kalman_state` with $G = \text{block\_diag}(A, sI_2, A, sI_2)$ and `symmetrize(P')`.

- [ ] **Step 4: Run tests & lint**
  Run: `.venv/bin/pytest tests/unit/test_nsa_kalman.py -v && .venv/bin/ruff check tracking/sct/kalman.py tests/unit/test_nsa_kalman.py` (expected PASS).

- [ ] **Step 5: Commit**
  `git add tracking/sct/kalman.py tests/unit/test_nsa_kalman.py && git commit -m "feat(sct): add scale-proportional NSA Kalman filter and affine warp"`

---

### Task 3: `SparseOpticalFlowCMC`, `CMCCache` & `MOG2MotionGate`

**Files:**
- Create: `tracking/sct/cmc.py`, `tracking/sct/mod_gate.py`
- Test: `tests/unit/test_cmc_and_mod_gate.py`

**Interfaces:**
- Consumes: `numpy`, `tracking.types.CANONICAL_ID_TO_NAME`, `tracking.types.Detection`, lazy `import cv2` inside methods.
- Produces (`tracking/sct/cmc.py`):
  - `@dataclass(slots=True) class CMCConfig` + `SparseOpticalFlowCMC.from_config(cfg: Mapping[str, Any] | None) -> SparseOpticalFlowCMC`
  - `filter_cmc_mask_boxes(detections: Detection, *, min_conf: float) -> np.ndarray`
  - `class SparseOpticalFlowCMC`: `.estimate(frame_bgr, dets_xyxy=None, *, frame_id=None, ts_ms=None) -> np.ndarray`, `.reset() -> None`, `.last_fallback_reason -> str | None`, `.config -> CMCConfig`, `.meta_dict(detector_cache_key: str) -> dict[str, Any]`
  - `class SparseOpticalFlowCMCCache`: `.cache_key -> str`, `.exists(seq_name: str) -> bool`, `.save_sequence(seq_name: str, warps: np.ndarray, metadata: dict[str, Any]) -> Path`, `.load_sequence(seq_name: str, *, expected_seq_length: int | None = None) -> np.ndarray`
- Produces (`tracking/sct/mod_gate.py`):
  - `class MOG2MotionGate`: properties `enabled`, `in_warmup`, `motion_ratio_threshold`; `should_detect(frame_bgr: np.ndarray, *, live_track_count: int) -> tuple[bool, float]`, `reset() -> None`, `MOG2MotionGate.from_config(cfg: Mapping[str, Any] | None) -> MOG2MotionGate`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_cmc_and_mod_gate.py`**
  Cover:
  - `test_cmc_estimates_rigid_shift_despite_moving_foreground_boxes`: textured background shifts `(dx=12, dy=-8)` while bright foreground vehicle moves oppositely `(-15, +6)` across $t-1 \to t$; assert `prev_bg_mask` + `curr_bg_mask` isolate background and recover `(tx, ty)` within `< 1.0 px` while filtering `cls_id`/`conf`/`w, h` via `filter_cmc_mask_boxes`.
  - `test_cmc_handles_odd_dims_bad_frame_and_empty_pyrlk` *(Review Focus #1)*: verify `1904×1071` odd VisDrone dims match true scale/rotation without shear; verify `float64`/`1`-channel frame, 1-px resolution change (`prev_shape`), `frame_id <= prev_frame_id` (`"non_monotonic_frame"`), `ts_ms < prev_ts_ms` / `dt_ms > max_gap_ms` (`"timestamp_gap"`), `< min_features`, `PyrLK -> (None, None, None)` / non-finite endpoints, and excessive shift return `I_{2x3}` cleanly with accurate `last_fallback_reason` and `reset()`.
  - `test_cmc_parameter_bounds_and_pickle_free_cache_roundtrip`: validate all `__init__` bounds (`downscale >= 1`, `min_features >= 2`, `min_inliers >= 2`, `0 < quality_level < 1`, `ransac_reproj_threshold > 0`, etc.); save/load `(N, 2, 3)` `float32` warps (`allow_pickle=False`), reject tampered 16-field metadata, wrong shape, non-finite warps, or length mismatch.
  - `test_mod_gate_warmup_quiet_skip_safety_refresh_and_disabled`: verify `enabled=False` short-circuits `(True, 1.0)`; verify no upscaling on `320×240`; verify warmup → `min_quiet_frames` → skip `(False, ratio)` → `max_skip_frames` periodic safety refresh; verify `live_track_count > 0` keeps gate open; validate all bounds (`history >= 1`, `var_threshold > 0`, etc.) and `reset()`.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_cmc_and_mod_gate.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 3: Implement `tracking/sct/cmc.py` and `tracking/sct/mod_gate.py`**
  Implement exact spec design: lazy `cv2` import inside classes/methods, `prev_bg_mask`/`prev_shape` tracking, mask `[0, new_w] x [0, new_h]` clamping, original-space scaling `pts * [sx, sy]` before `estimateAffinePartial2D`, `SparseOpticalFlowCMCCache` atomic temp-file write + strict `load_sequence`, and `MOG2MotionGate` with `detectShadows=True` (`fg_mask == 255`).

- [ ] **Step 4: Run tests & lint**
  Run: `.venv/bin/pytest tests/unit/test_cmc_and_mod_gate.py -v && .venv/bin/ruff check tracking/sct/cmc.py tracking/sct/mod_gate.py tests/unit/test_cmc_and_mod_gate.py` (expected PASS).

- [ ] **Step 5: Commit**
  `git add tracking/sct/cmc.py tracking/sct/mod_gate.py tests/unit/test_cmc_and_mod_gate.py && git commit -m "feat(sct): add SparseOpticalFlowCMC, pickle-free CMCCache, and MOG2MotionGate"`

---

### Task 4: `BaseTracker` Extensions, `ImprovedSCTTracker`, Lazy `__init__` & `create_tracker()`

**Files:**
- Modify: `tracking/sct/base.py`, `tracking/sct/bytetrack_adapter.py`, `tracking/sct/__init__.py`
- Create: `tracking/sct/improved_tracker.py`, `tracking/sct/factory.py`
- Test: `tests/unit/test_improved_tracker.py`

**Interfaces:**
- Consumes: `cbiou.py`, `kalman.py`, `cmc.py` (lazy when `use_cmc=True`), `bytetrack_adapter.py` (lazy in `factory.py` when `type == "bytetrack"`).
- Produces:
  - `BaseTracker` properties (`requires_frame_bgr`, `alive_track_count`, `pending_track_count`, `last_cmc_fallback_reason`) and keyword-only `update(..., *, frame_bgr=None, warp_matrix=None)`.
  - `ImprovedSCTTracker(BaseTracker)`: `create_tracker(tracker_cfg: Mapping[str, Any] | None, *, fps: float) -> BaseTracker`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_improved_tracker.py`**
  Cover:
  - `test_sct_core_modules_do_not_eager_import_cv2_or_supervision` *(Review Focus #4)*: spawn fresh subprocess `.venv/bin/python -c` importing `tracking.sct`, `tracking.sct.base`, `tracking.sct.cbiou`, `tracking.sct.kalman`, `tracking.sct.improved_tracker` (and constructing `create_tracker({"type": "improved"}, fps=30.0)`) and assert `"cv2" not in sys.modules`, `"supervision" not in sys.modules`, `"eval" not in sys.modules`, `"ultralytics" not in sys.modules`.
  - `test_cascade_order_stage2_before_low_conf_stage3_and_tentative_lifecycle`: pin Stage 2 (`lost_tracks` + `unmatched_active_s1` with `high_dets_after_s1`, `beta2=0.85`) matching BEFORE Stage 3 (`low_dets` never rescuing `lost_tracks`), `TENTATIVE` dropping on 1 missed frame without `ClosedTrackEvent`, confirmation-frame `start_ts_ms`/`total_frames` parity with `VanillaByteTrackAdapter`, and `LOST` expiring after `> lost_track_buffer` with `end_ts_ms` held at last real match.
  - `test_atomic_validation_degenerate_skip_and_kalman_output_contract`: mismatched/NaN/empty-shape arrays or invalid `warp_matrix` (`det <= 1e-6`) raise `ValueError` atomically before touching state or CMC; `w <= 0`/`h <= 0` or unknown `cls_id` skipped (`CV_TRACK_002`); output emits `(xc - w/2, yc - h/2, w, h)` only for matched `TRACKED`, clamps `conf in [0, 1]`, checks `is_occluded` using `beta=0.0`, and `flush_closed()` excludes `TENTATIVE` sorted by `local_id`.
  - `test_fps_invariant_buffer_and_factory_validation`: `buffer_seconds=2.0` yields `60` frames at `30 FPS` and `30` at `15 FPS`; `create_tracker()` builds `VanillaByteTrackAdapter` (`pending_track_count`/`alive_track_count` verified) vs `ImprovedSCTTracker`, enforces `frame_rate == fps`, rejects unknown `type`, typo keys, conflicting `buffer_seconds + lost_track_buffer`, and invalid thresholds.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_improved_tracker.py -v` (expected failures/ImportError).

- [ ] **Step 3: Implement `base.py`, `bytetrack_adapter.py`, `improved_tracker.py`, `factory.py`, and lazy `__init__.py`**
  Update `BaseTracker`, add optional kwargs & `alive_track_count`/`pending_track_count` to `VanillaByteTrackAdapter`, convert `tracking/sct/__init__.py` to PEP 562 `__getattr__`, implement `ImprovedSCTTracker` (Steps 0–6 from Spec §3.2) and `create_tracker()` (with per-type allowlists + `SparseOpticalFlowCMC.from_config()`).

- [ ] **Step 4: Run tests & lint**
  Run: `.venv/bin/pytest tests/unit/test_improved_tracker.py tests/unit/test_bytetrack_adapter.py -v && .venv/bin/ruff check tracking/ tests/unit/` (expected PASS).

- [ ] **Step 5: Commit**
  `git add tracking/sct/ tests/unit/test_improved_tracker.py && git commit -m "feat(sct): add ImprovedSCTTracker, create_tracker factory, and lazy init"`

---

### Task 5: Integrate `create_tracker()`, `MOG2MotionGate` & Online `CMC` into `EdgeWorker`

**Files:**
- Modify: `edge/main.py`, `tests/unit/test_edge_publisher.py`

**Interfaces:**
- Consumes: `tracking.sct.factory.create_tracker`, `tracking.sct.mod_gate.MOG2MotionGate`, `BaseTracker.{requires_frame_bgr,alive_track_count,pending_track_count,last_cmc_fallback_reason}`.
- Produces: updated `EdgeWorker.__init__`, `EdgeWorker.from_config()`, `EdgeWorker._process_batch_sync()`, Prometheus counter `edge_mod_gate_skipped_frames_total{cam_id}`, dynamic `EdgeHeartbeatEvent.motion_active`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_edge_publisher.py`**
  Cover:
  - `test_edge_worker_preserves_3arg_mock_tracker_and_forwards_frame_bgr_for_cmc`: confirm `ThreadRecordingTracker` (3-arg `update`) still runs when `requires_frame_bgr=False`, while `use_cmc=True` tracker receives `frame_bgr` and logs rate-limited `CV_TRACK_003` when `last_cmc_fallback_reason` is non-None.
  - `test_edge_worker_mod_gate_keeps_motion_active_false_on_safety_refresh_and_holds_lost_tentative` *(Review Focus #2)*: simulate partial batch (1 cam skipped, 1 active -> `predict_batch` sees len 1, index mapping preserved, `edge_mod_gate_skipped_frames_total` increments), static safety-refresh frame leaves `EdgeHeartbeatEvent.motion_active == False`, and active `LOST`/`TENTATIVE` track prevents gate skipping.
  - `test_edge_worker_rejects_cmc_with_mod_gate_and_mismatched_frame_rate`: fail-fast `ValueError` in both `__init__` and `from_config()` when `mod_gate.enabled=True` + `use_cmc=True` (and when `tracker.frame_rate != worker.target_fps`).

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_edge_publisher.py -k "mod_gate or 3arg or cmc" -v` (expected FAIL).

- [ ] **Step 3: Update `edge/main.py`**
  Add `mod_gate_factory` parameter, `self._last_motion_active: bool = True`, top-level `mod_gate:` parsing in `from_config()` + `create_tracker(trk_cfg, fps=target_fps)`, conflict guards in `__init__`/`from_config()`, index-mapped `packets_to_detect` inside `_process_batch_sync()`, conditional `frame_bgr`, `CV_TRACK_003` logging, and post-update `self._last_motion_active` passed into `EdgeHeartbeatEvent`.

- [ ] **Step 4: Run tests & lint**
  Run: `.venv/bin/pytest tests/unit/test_edge_publisher.py -v && .venv/bin/ruff check edge/main.py tests/unit/test_edge_publisher.py` (expected PASS).

- [ ] **Step 5: Commit**
  `git add edge/main.py tests/unit/test_edge_publisher.py && git commit -m "feat(edge): integrate create_tracker, MODGate, and online CMC into EdgeWorker"`

---

### Task 6: Wire `eval/run_sct_eval.py` & Create M2 Tracker Configs

**Files:**
- Modify: `eval/run_sct_eval.py`, `tests/unit/test_prepare_and_eval_runner.py`
- Create: `configs/trackers/e1_cbiou_visdrone.yaml`, `configs/trackers/e2_nsa_kalman_visdrone.yaml`, `configs/trackers/e2_cmc_visdrone.yaml`

**Interfaces:**
- Consumes: `create_tracker()`, `SparseOpticalFlowCMC`, `SparseOpticalFlowCMCCache`, `filter_cmc_mask_boxes()`.
- Produces: M2 YAML configs matching `b0_bytetrack_visdrone.yaml`'s `detector:` (`063a048ee68f033f`); JSON metrics `cmc_cache_hit`, `cmc_cache_key`, `cmc_ms`, `sct_ms`, `tracker_ms`, `tracker_fps`, `effective_fps`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_prepare_and_eval_runner.py`**
  Cover:
  - `test_m2_configs_share_exact_b0_detector_block_and_valid_schema`: load `b0`, `e1`, `e2`, `e2_cmc` YAMLs; assert identical `detector:` blocks (zero drift on `compute_cache_key`) and valid `create_tracker()` construction without unknown keys.
  - `test_run_sct_eval_cmc_timing_cache_and_sequence_reset` *(Review Focus #5)*: run `run_sct_eval()` twice across 2 synthetic sequences with `use_cmc=True`: confirm run 1 computes warps (`cmc_cache_hit=False`, `cmc_ms > 0`, `cmc.reset()` called between seqs, `warp_matrix` passed so `tracker` does not recompute CMC, `"unhashed"` refresh updates `cmc_cache_key`, `cache_dir` respected); confirm run 2 hits CMC cache (`cmc_cache_hit=True`, `cmc_ms == 0.0`, identical HOTA/IDF1/MOTA/IDSW); and verify `use_cmc=False` emits `cmc_cache_hit=False, cmc_cache_key=None, cmc_ms=0.0, sct_ms=tracker_ms`.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_prepare_and_eval_runner.py -k "m2_configs or cmc_timing" -v` (expected FAIL).

- [ ] **Step 3: Create the 3 M2 YAML configs & update `eval/run_sct_eval.py`**
  Create `e1_cbiou_visdrone.yaml`, `e2_nsa_kalman_visdrone.yaml`, `e2_cmc_visdrone.yaml` per Spec §4.1. Update `eval/run_sct_eval.py`: replace direct `VanillaByteTrackAdapter` in `_track_sequence()` with `create_tracker(trk_params, fps=float(trk_params.get("frame_rate", default_fps)))`, wire conditional `warp_matrix=warps[i]`, build `SparseOpticalFlowCMCCache` under `cache_root` after any `"unhashed"` key refresh, assert `len(warps) == len(detections) == seq_length`, call `cmc.reset()` between sequences, measure `cmc_ms` solely around `cmc.estimate(...)`, and emit/print split metrics cleanly.

- [ ] **Step 4: Run tests & lint**
  Run: `.venv/bin/pytest tests/unit/test_prepare_and_eval_runner.py -v && .venv/bin/ruff check eval/run_sct_eval.py tests/unit/test_prepare_and_eval_runner.py` (expected PASS).

- [ ] **Step 5: Commit**
  `git add configs/trackers/ eval/run_sct_eval.py tests/unit/test_prepare_and_eval_runner.py && git commit -m "feat(eval): support M2 trackers, CMC warp cache, and split eval metrics"`

---

### Task 7: Execute `VisDrone2019-MOT-val` Ablation (`B0_internal`, `E1`, `E2`, Cold `E2+CMC`), Diagnostics & Update `STATUS.md`/`LESSONS.md`

**Files:**
- Modify: `STATUS.md`, `LESSONS.md`, `README.md`, `docs/01-PRD-AND-SCOPE.md`, `docs/08-EVALUATION-TESTING-AND-ROADMAP.md`
- Runtime verification artifacts (gitignored): `eval/results/*.json`, `eval/cache/`

- [ ] **Step 1: Confirm `B0` detection cache hit & run `B0_internal` control + `E1` + `E2` + cold `E2+CMC`**
  Execute directly in worktree `.venv/bin/python`:
  1. Run `B0_internal` control (`ImprovedSCTTracker` with `beta1=beta2=0.0`, `size_ratio_max=None`, all stage IoUs `0.20`, `use_nsa_kalman=False`, `coasting_velocity_damping=1.0`, `use_cmc=False`) on the exact `063a048ee68f033f` detection cache.
  2. Run `.venv/bin/python -m eval.run_sct_eval --config configs/trackers/e1_cbiou_visdrone.yaml` (`cache_hit` must be `true`).
  3. Run `.venv/bin/python -m eval.run_sct_eval --config configs/trackers/e2_nsa_kalman_visdrone.yaml` (`cache_hit` must be `true`).
  4. Ensure any stale `cmc_*` cache directory is cleared before the official `E2+CMC` timing run, then run `.venv/bin/python -m eval.run_sct_eval --config configs/trackers/e2_cmc_visdrone.yaml` (`cache_hit=true`, `cmc_cache_hit=false`), followed by 1 cached `E2+CMC` parity check confirming identical tracking metrics!

- [ ] **Step 2: Evaluate KPI (`>= +2.0% IDF1`, `<= 190 IDSW` / `-20%`) or run Go/No-Go Diagnostic**
  Compare `B0` (`HOTA 31.74%`, `IDF1 33.47%`, `MOTA 21.20%`, `IDSW 238`), `B0_internal`, `E1`, `E2`, and `E2+CMC` across all 7 sequences (`DetA`, `AssA`, `HOTA`, `IDF1`, `IDSW`, `Frag`). If short of `+2.0% IDF1` / `-20% IDSW`, diagnose concrete per-sequence root cause honestly (never fabricate metrics or alter `B0` detection inputs).

- [ ] **Step 3: Update `STATUS.md`, `LESSONS.md`, `README.md`, `docs/01`, `docs/08`**
  Record directly measured `E1`, `E2`, `E2+CMC` numbers in [STATUS.md](../../../STATUS.md) (`M2` row marked **DONE** with measured KPI / Go-No-Go note, `tracker_fps` and `(cached det, cold CMC)` clearly noted), log concrete M2 experimental lessons + `B0_internal` & Go/No-Go summary in `LESSONS.md`, and sync status markers in `README.md`, `docs/01-PRD-AND-SCOPE.md`, `docs/08-EVALUATION-TESTING-AND-ROADMAP.md`.

- [ ] **Step 4: Run full unit + integration + ruff verification**
  Run `.venv/bin/pytest tests/unit -v && .venv/bin/pytest tests/integration/test_walking_skeleton.py -v && .venv/bin/ruff check . && git status --short`.

- [ ] **Step 5: Commit documentation & ledger updates**
  `git add STATUS.md LESSONS.md README.md docs/01-PRD-AND-SCOPE.md docs/08-EVALUATION-TESTING-AND-ROADMAP.md && git commit -m "docs(M2): record E1-E2+CMC VisDrone ablation metrics and lessons"`
