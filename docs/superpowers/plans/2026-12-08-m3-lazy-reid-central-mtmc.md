# Lazy Quality-Aware Re-ID & Central MTMC (M3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and benchmark M3's `Synthehicle` dataset/calibration pipeline, Edge `LazyQualityGate` + `BaseReIDEmbedder` (`ResNet34-VeRi776`), Central MTMC engine (`QualityWeightedPooler`, `SpatioTemporalGraph`, `QdrantVectorGallery` / `InMemoryVectorGallery`, `OnlineMTMCAssociator`, `OfflineMTMCAssociator`), end-to-end `NATS` + `Qdrant` + `FastAPI` wiring, and `M-Base → E3 → E4 → E5` evaluation on `Town01-N-day` + `Town01-O-day`.

**Architecture:** Isolate pure-math Edge Re-ID gating and Central MTMC association inside `tracking/reid/` and `tracking/mtmc/` behind lazy imports and `BaseReIDEmbedder` / `VectorGallery` abstractions, keeping `EdgeWorker` backward-compatible with M1–M2 on its single CUDA thread while keeping blocking `QdrantClient` I/O off `TrackStore._lock` and off the FastAPI/NATS asyncio loop. Evaluate `M-Base → E5` deterministically over cached `YOLO11s` + `E2` SCT tracklets using NumPy/SciPy + `TrackEval` without `py-motmetrics`.

**Tech Stack:** Python `3.12.16` (`uv`), `numpy >= 2.0`, `scipy >= 1.14` (`linear_sum_assignment`, `linkage`, `fcluster`), `torch 2.11+cu128` (`RTX 5060 sm_120`), `onnx >= 1.17`, `onnxruntime-gpu >= 1.20`, `qdrant-client >= 1.12`, `nats-py`, `fastapi`, `pydantic v2`, `TrackEval` shim, `httpx`, `pytest`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-08-m3-lazy-reid-central-mtmc-design.md`

---

## Global Constraints

- **Python & hardware baseline:** Pin Python `3.12` via `.venv/bin/pytest` and `.venv/bin/ruff`; maintain `numpy >= 2.0.0` compatibility on `RTX 5060 sm_120` (`torch 2.11.0+cu128`).
- **Option A Re-ID boundary:** Implement `BaseReIDEmbedder` (`512-dim`, L2-normalized, wire `float16` Base64 `1,024 B` / `1,368` chars) via `OnnxReIDEmbedder` + `TorchReIDEmbedder` (`ResNet34-VeRi776`); defer TensorRT `ops/export_trt.py` `.engine` compilation to M4.
- **Zero banned deps & zero data leakage:** Never import `torchreid`, `fastreid`, `mmdet`, `py-motmetrics`, or `huggingface-hub`; never train or load `Synthehicle`/`CityFlow` weights (use `VeRi-776` only); never read `gt.txt` when generating `topology.yaml` (keep `0 <= t_min_ms <= t_max_ms` in YAML and apply negative overlap slack only at runtime).
- **Finite SciPy inputs:** Never pass `np.inf` or `NaN` to `scipy.optimize.linear_sum_assignment` or `scipy.cluster.hierarchy.linkage`; mask invalid entries with `_DISALLOWED_COST = 1e6` (online/frame matching) or `M_block = 10_000.0` (HAC) and post-filter strictly by mask/threshold.
- **Lazy-import & isolation rules:** No heavy imports (`torch`, `onnxruntime`, `qdrant_client`, `cv2`) at module top level in `tracking/reid/quality_gate.py`, `tracking/mtmc/{pooling,topology,online_associator,offline_associator}.py`, or inside `QdrantVectorGallery` caller modules; use PEP 562 `__getattr__` in `tracking/reid/__init__.py` and `tracking/mtmc/__init__.py`.
- **100% M1–M2 backwards compatibility:** Preserve all `113` existing unit tests and `2` integration tests, keep `EdgeWorker._process_batch_sync()` returning 4-tuples, default all new M3 constructors/params to `None`/`False`, register Prometheus metrics exclusively on per-instance `CollectorRegistry`, and keep `eval/` decoupled from `tracking/`.
- **Worktree `.gitignore` rule:** In any git worktree, run `mkdir -p` for gitignored directories (`data/prepared`, `models`, `eval/cache`, `eval/results`) before symlinking inner subdirectories/files so git never tracks symlinks at ignored paths.

## Review Focus

- Transitive same-camera `cannot-link` violation when `OnlineMTMCAssociator` matches a new camera-B tracklet against a multi-camera `global_id` already owning an overlapping camera-B member → pinned in Task 5 (`test_online_associator_checks_transitive_cannot_link_across_global_members`).
- Central wall-clock Unix epoch (`~1.79e12 ms`) wiping relative-timestamp `VideoFileSource` (`ts_ms = 0..180_000`) tracklets on the first 5s cleanup tick → pinned in Task 5 (`test_online_associator_separates_received_and_event_time_eviction`) and Task 7 (`test_track_store_received_ttl_does_not_wipe_zero_based_stream_associator`).
- Horizon / behind-camera pixels (`x_fwd <= 0`, `|w_hom| >= 1e-6`) passing homography projection or mixing pixel `foot_xy` into `"world"` trails → pinned in Task 1 (`test_carla_projection_rejects_above_horizon_behind_camera_and_bounds`) and Task 7 (`test_track_store_does_not_mix_pixel_into_world_trail_on_oob`).
- Failed Re-ID embedding (`CV_MTMC_001`) incrementing `LazyQualityGate.keyframes_sent` or mislogging as `CV_BUS_003` in `CentralNATSConsumer` → pinned in Task 2 (`test_lazy_gate_separates_evaluate_and_commit_on_failure`) and Task 7 (`test_consumer_logs_cv_mtmc_001_for_corrupt_embedding_not_cv_bus_003`).
- Isolated or same-camera-dense tracklets in `OfflineMTMCAssociator` pulling `cannot_link` pairs into `k1`/`k2` neighbor slices or causing `0/0` `NaN` in Jaccard distance → pinned in Task 5 (`test_offline_associator_masks_cannot_link_before_rerank_and_guards_nan`).

---

### Task 1: `VideoFileSource`, `SYNTHEHICLE_TO_CANONICAL`, and `eval/prepare_synthehicle.py`

**Files:**
- Modify: `edge/ingest.py`
- Modify: `eval/class_mapping.py`
- Create: `eval/prepare_synthehicle.py`
- Create: `configs/datasets/synthehicle_val.yaml`
- Test: `tests/unit/test_synthehicle_prepare_and_ingest.py`

**Interfaces:**
- Consumes: `common.errors.ErrorCode`, `common.logging.StructuredLogger`, `tracking.types.{Detection, FramePacket}`, `edge.ingest.FrameSource`.
- Produces:
  - `edge.ingest.VideoFileSource(video_path: Path | str, cam_id: str, *, fps_override: float | None = None, seqinfo_path: Path | str | None = None, logger: StructuredLogger | None = None)` with `cam_id`, `fps`, `corrupt_frames_count`, `open()`, `read()`, `close()`.
  - `eval.class_mapping.VEHICLE_CANONICAL_CLS_IDS: frozenset[int]` (`frozenset({2, 3, 4, 5})`), `SYNTHEHICLE_TO_CANONICAL: dict[int, int]`, `filter_detections_by_class(detections: Sequence[Detection], allowed_cls_ids: frozenset[int]) -> list[Detection]`.
  - `eval.prepare_synthehicle.sanitize_hf_conflict_text(raw: str) -> str`, `compute_carla_projection_and_homography(cam_info: Mapping[str, Any], *, ground_z0: float = 0.0) -> dict[str, Any]`, `project_foot_to_world_carla(foot_xy: tuple[float, float], h_img_to_world: np.ndarray, extrinsic_matrix: np.ndarray, cam_origin_xy: tuple[float, float], *, ground_z0: float = 0.0, max_world_dist_m: float = 200.0) -> tuple[float, float] | None`, `build_geometry_topology(cam_calibs: Mapping[str, Mapping[str, Any]], image_size_wh: tuple[int, int], *, max_direct_edge_distance_m: float = 250.0) -> dict[str, Any]`, `prepare_synthehicle_scene(...) -> Path`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_synthehicle_prepare_and_ingest.py`**
  Cover:
  - `test_sanitize_hf_conflict_text_strips_git_lfs_markers_and_rejects_malformed`: parses real HuggingFace `<<<<<<< HEAD ... ======= ... >>>>>>>` wrapped `camera_1.txt` JSON and `seqinfo.ini`; raises `ValueError` on broken markers.
  - `test_carla_projection_matches_gt_and_rejects_horizon_and_behind_camera` *(Review Focus #3)*: verifies `P = K @ S @ E[:3, :]` projects real `Town06` sample `Xw` within `< 1e-2 px`; verifies `project_foot_to_world_carla` returns `None` when `|w_hom| < 1e-6`, when above-horizon pixel yields `|w_hom| >= 1e-6` but `x_fwd <= 0.0` (behind camera), and when 2D distance exceeds `200.0 m`.
  - `test_prepare_synthehicle_scene_preserves_gt_and_builds_zero_leakage_topology`: prepares 2 synthetic cameras (`C01`, `C02`) with `gt.txt` + `video.mp4` + conflict-marked `camera_info`/`seqinfo`, asserts `gt_mtmc.txt` has 10 columns (keeping unprojectable GT rows with `nan,nan`), `topology.yaml` has `0 <= t_min_ms <= t_max_ms` and `sigma_ms > 0`, and altering GT IDs/frames produces byte-identical `topology.yaml`.
  - `test_video_file_source_lifecycle_and_timestamps`: writes a 6-frame `.mp4` with `cv2.VideoWriter`, verifies `read()` returns `None` before `open()`, `1-based frame_id`, `ts_ms = round((fid - 1) * 1000.0 / fps)`, `seqinfo.ini` FPS precedence, and idempotent `close()`.
  - `test_filter_detections_by_class_keeps_vehicle_classes_only`: verifies `person (0)` / `bicycle (1)` stripped while `car/truck/bus/motorcycle (2..5)` preserved.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_synthehicle_prepare_and_ingest.py -v` (expected FAIL with `ImportError` / `ModuleNotFoundError`).

- [ ] **Step 3: Implement `VideoFileSource`, class helpers, and `eval/prepare_synthehicle.py`**
  - In `edge/ingest.py`: add `VideoFileSource(FrameSource)` matching `ImageSequenceSource` contract (`cam_id`, `fps`, `corrupt_frames_count`, `open()`, `read()`, `close()`), parsing optional conflict-cleaned `seqinfo.ini` locally without importing `eval/`.
  - In `eval/class_mapping.py`: add `VEHICLE_CANONICAL_CLS_IDS`, `SYNTHEHICLE_TO_CANONICAL`, and `filter_detections_by_class()`.
  - In `eval/prepare_synthehicle.py`: implement HF conflict cleaner, CARLA 3-step projection + OOB guard, full-image `16×12` grid geometry topology builder (`d_lo`, `d_hi`, `v_min=2.0`, `v_max=22.0`, `v_nom=10.0`, `t_min_ms >= 0`, symmetric `overlap_pairs` within `10.0 m`, `max_direct_edge_distance_m=250.0`, embedding each camera's `homography_3x3`=`H_img_to_world`, `extrinsic_matrix`, `ground_z0`, and `cam_origin_xyz` inside `topology.yaml` for standalone `CameraTopology.from_yaml()` loading), `httpx` streaming downloader with `.part` atomic writes, and CLI `--config configs/datasets/synthehicle_val.yaml --download`.
  - Create `configs/datasets/synthehicle_val.yaml` targeting `Town01-N-day` (`C01..C06`) and `Town01-O-day` (`C01..C04`) under `fubel/synthehicle` `train/`.

- [ ] **Step 4: Run tests & lint**
  Run: `.venv/bin/pytest tests/unit/test_synthehicle_prepare_and_ingest.py tests/unit/test_ingest.py tests/unit/test_class_mapping.py -v && .venv/bin/ruff check edge/ingest.py eval/class_mapping.py eval/prepare_synthehicle.py tests/unit/test_synthehicle_prepare_and_ingest.py` (expected PASS).

- [ ] **Step 5: Commit**
  `git add edge/ingest.py eval/class_mapping.py eval/prepare_synthehicle.py configs/datasets/synthehicle_val.yaml tests/unit/test_synthehicle_prepare_and_ingest.py && git commit -m "feat(eval,ingest): add VideoFileSource and Synthehicle dataset/CARLA geometry prep"`

---

### Task 2: Edge `LazyQualityGate` (`tracking/reid/quality_gate.py`)

**Files:**
- Create: `tracking/reid/__init__.py`
- Create: `tracking/reid/quality_gate.py`
- Test: `tests/unit/test_lazy_reid_gate.py`

**Interfaces:**
- Consumes: `tracking.types.{TrackState, ClosedTrackEvent}`, `numpy` (NO `cv2`/`torch`/`onnxruntime` imports at top level).
- Produces (`tracking/reid/quality_gate.py`):
  - `TriggerReason = Literal["TRACK_BIRTH", "OCCLUSION_RECOVERY", "QUALITY_REFRESH", "EXIT_ROI"]`
  - `@dataclass(frozen=True, slots=True) class QualityGateConfig`
  - `@dataclass(frozen=True, slots=True) class KeyframeCandidate`: `local_id`, `cls_id`, `cls_name`, `bbox_xywh`, `foot_xy`, `frame_id`, `ts_ms`, `trigger_reason`, `quality_score`, `occlusion_iou`, `needs_crop_cache`
  - `@dataclass(frozen=True, slots=True) class FallbackKeyframeCandidate`: `local_id`, `cls_id`, `cls_name`, `bbox_xywh`, `foot_xy`, `frame_id`, `ts_ms`, `trigger_reason`, `quality_score`, `occlusion_iou`
  - `class LazyQualityGate`:
    - `evaluate(tracks: Sequence[TrackState], *, frame_id: int, ts_ms: int, frame_wh: tuple[int, int] | None = None, frame_bgr: np.ndarray | None = None) -> list[KeyframeCandidate]`
    - `commit_keyframe(local_id: int, *, ts_ms: int, quality_score: float, trigger_reason: TriggerReason) -> None`
    - `keyframes_sent(local_id: int) -> int`
    - `on_tracks_closed(closed_events: Sequence[ClosedTrackEvent]) -> tuple[list[FallbackKeyframeCandidate], dict[int, int]]`
    - `reset() -> None`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_lazy_reid_gate.py`**
  Cover:
  - `test_quality_score_weighted_and_rejects_small_or_heavily_occluded_boxes`: verifies $Q_t$ stays non-zero in dense scenes, rejects `area < 400.0` or `occ_iou > 0.45`, and validates non-bool config bounds + `sum(weights) == 1.0`.
  - `test_lazy_gate_triggers_birth_occlusion_recovery_lost_gap_and_exit_roi_reservation`: verifies all 4 triggers; verifies `LOST` recovery (`frame_id` jumps `10 -> 15` with `occ_iou <= 0.15`) fires `OCCLUSION_RECOVERY`; verifies `occ_iou > 0.35` updated *before* `max_occlusion_iou` skip still triggers `OCCLUSION_RECOVERY` later; verifies `EXIT_ROI` reserves final slot at `M_max = 8`.
  - `test_lazy_gate_separates_evaluate_and_commit_on_failure` *(Review Focus #4)*: verifies calling `evaluate()` without `commit_keyframe()` (simulating `CV_MTMC_001`) keeps `keyframes_sent(id) == 0` so next valid frame still triggers `TRACK_BIRTH`.
  - `test_lazy_gate_zero_keyframe_close_fallback_and_m_base_disabled_mode`: verifies closed track with `0` sent keyframes emits best sub-threshold fallback (`QUALITY_REFRESH`), cleans up state afterward, and `enabled=False` (`M-Base`) emits every frame `>= min_area_px` without `M_max` cap.
  - `test_lazy_gate_has_no_heavy_top_level_imports`: asserts importing `tracking.reid.quality_gate` does not load `cv2`, `torch`, or `onnxruntime`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_lazy_reid_gate.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 3: Implement `tracking/reid/quality_gate.py` & initial `tracking/reid/__init__.py`**
  Implement exact spec §4.1 logic: vectorized pairwise IoU, `was_lost` frame-gap check + pre-skip `was_occluded_or_lost`, weighted $Q_t$ with optional lazy-cv2 `S_sharp` (`w_s > 0` requires `frame_bgr`), fallback candidate tracking, `EXIT_ROI` slot reservation, `evaluate()` / `commit_keyframe()` split, `on_tracks_closed()` cleanup, and PEP 562 `__getattr__` in `tracking/reid/__init__.py`.

- [ ] **Step 4: Run tests & lint**
  Run: `.venv/bin/pytest tests/unit/test_lazy_reid_gate.py -v && .venv/bin/ruff check tracking/reid/ tests/unit/test_lazy_reid_gate.py` (expected PASS).

- [ ] **Step 5: Commit**
  `git add tracking/reid/__init__.py tracking/reid/quality_gate.py tests/unit/test_lazy_reid_gate.py && git commit -m "feat(reid): implement LazyQualityGate with recovery, EXIT_ROI slot, and fallback"`

---

### Task 3: `BaseReIDEmbedder`, Wire Codec, ONNX/Torch Backends & `ReIDEmbeddingCache`

**Files:**
- Modify: `pyproject.toml`
- Create: `tracking/reid/embedder.py`
- Create: `tracking/reid/cache.py`
- Modify: `tracking/reid/__init__.py`
- Test: `tests/unit/test_reid_embedder_and_cache.py`

**Interfaces:**
- Consumes: `numpy`, lazy `cv2` / `onnxruntime` / `torch`.
- Produces (`tracking/reid/embedder.py`):
  - `class BaseReIDEmbedder(ABC)`: `embedding_dim -> int`, `input_size_hw -> tuple[int, int]`, `warmup()`, `extract_batch(crops_bgr) -> np.ndarray`, optional `cache_metadata() -> dict[str, Any]`
  - `class OnnxReIDEmbedder(BaseReIDEmbedder)`
  - `class TorchReIDEmbedder(BaseReIDEmbedder)`
  - `create_reid_embedder(cfg: Mapping[str, Any]) -> BaseReIDEmbedder`
  - `extract_bbox_crop(frame_bgr: np.ndarray, bbox_xywh: tuple[float, float, float, float]) -> np.ndarray | None`
  - `preprocess_crops_nchw(crops_bgr: Sequence[np.ndarray], input_size_hw: tuple[int, int], *, to_rgb: bool = True, mean: tuple[float, float, float] = (0.485, 0.456, 0.406), std: tuple[float, float, float] = (0.229, 0.224, 0.225)) -> np.ndarray`
  - `normalize_and_validate_embeddings(raw: np.ndarray, expected_dim: int = 512) -> tuple[np.ndarray, np.ndarray]`
  - `encode_embedding_f16_b64(vec: np.ndarray, expected_dim: int = 512) -> str`
  - `decode_embedding_f16_b64(b64: str, expected_dim: int = 512) -> np.ndarray`
  - `detect_embedding_collapse(embeddings: np.ndarray, threshold: float = 0.95) -> tuple[bool, float]`
- Produces (`tracking/reid/cache.py`):
  - `compute_reid_cache_key(meta: Mapping[str, Any]) -> str`
  - `class ReIDEmbeddingCache(cache_dir: Path | str, cache_key: str, expected_meta: Mapping[str, Any] | None = None)` with `exists(cam_id)`, `save_sequence(cam_id: str, entries: Mapping[tuple[int, int], tuple[np.ndarray, tuple[float, float, float, float]]], metadata: Mapping[str, Any]) -> Path`, `load_sequence(cam_id: str) -> dict[tuple[int, int], tuple[np.ndarray, tuple[float, float, float, float]]]` (flat `frame_ids`, `local_ids`, `bboxes_xywh`, `embeddings`, `meta_json` stored pickle-free via `np.savez`, keyed by `(frame_id, local_id)`).

- [ ] **Step 1: Add `onnx>=1.17.0` and `onnxruntime-gpu>=1.20.0` (or verify `uv sync` compatibility in `.venv`)**
  Update `pyproject.toml`, run `uv sync`, and verify `onnx`, `onnxruntime` (test `CUDAExecutionProvider` on dummy ONNX graph) and existing `torch 2.11+cu128` still pass `.venv/bin/pytest tests/unit -v`. *(If `onnxruntime-gpu` fails `CUDAExecutionProvider` kernel init on `sm_120`, keep `onnx` + `onnxruntime` and note `TorchReIDEmbedder` as verified GPU backend in commit/report without failing.)*

- [ ] **Step 2: Write failing unit tests in `tests/unit/test_reid_embedder_and_cache.py`**
  Cover:
  - `test_extract_bbox_crop_and_preprocess_clamps_and_normalizes`: clamps out-of-frame boxes, rejects `< 2 px` / non-uint8, produces expected `(N, 3, H, W)` ImageNet tensor.
  - `test_f16_b64_roundtrip_length_precision_and_validation`: asserts `len(b64) == 1368`, cosine fidelity `> 0.9999`, and `ValueError` on wrong byte length, `NaN`, or zero-norm vector.
  - `test_normalize_and_detect_embedding_collapse`: `valid_mask` flags `NaN`/`Inf`/zero-norm; `detect_embedding_collapse` flags `M >= 4` near-identical vectors (`> 0.95`) and ignores `M < 4`.
  - `test_onnx_and_torch_reid_embedders_respect_static_and_dynamic_batches`: exports a tiny synthetic `Conv+AdaptiveAvgPool+Linear(512)` test model via `torch` to `.onnx` & TorchScript `.pt` in `tmp_path`, verifies static-batch-1 chunking and dynamic-batch inference return L2-unit `(N, 512)` arrays.
  - `test_reid_embedding_cache_roundtrip_and_strict_metadata`: pickle-free `.npz` (`allow_pickle=False`), atomic write, rejects corrupted metadata/dimensions.

- [ ] **Step 3: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_reid_embedder_and_cache.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 4: Implement `tracking/reid/embedder.py`, `tracking/reid/cache.py`, and update `tracking/reid/__init__.py` exports**

- [ ] **Step 5: Run tests & lint & commit**
  Run: `.venv/bin/pytest tests/unit/test_reid_embedder_and_cache.py -v && .venv/bin/ruff check tracking/reid/ tests/unit/test_reid_embedder_and_cache.py` (expected PASS).
  `git add pyproject.toml uv.lock tracking/reid/ tests/unit/test_reid_embedder_and_cache.py && git commit -m "feat(reid): add BaseReIDEmbedder (ONNX/Torch), f16 wire codec, and .npz cache"`

---

### Task 4: Central `QualityWeightedPooler` & `SpatioTemporalGraph` (`tracking/mtmc/`)

**Files:**
- Create: `tracking/mtmc/__init__.py`
- Create: `tracking/mtmc/pooling.py`
- Create: `tracking/mtmc/topology.py`
- Test: `tests/unit/test_mtmc_pooling_and_topology.py`

**Interfaces:**
- Consumes: `common.errors.{AppError, ErrorCode}`, `numpy`, `yaml`, `math`.
- Produces (`tracking/mtmc/pooling.py`):
  - `class QualityWeightedPooler(mode: Literal["quality_weighted", "uniform_mean"] = "quality_weighted", gamma: float = 3.0, expected_dim: int = 512, max_samples: int | None = None)`:
    - `pool(embeddings: Sequence[np.ndarray] | np.ndarray, qualities: Sequence[float] | np.ndarray) -> np.ndarray`
- Produces (`tracking/mtmc/topology.py`):
  - `@dataclass(frozen=True, slots=True) class CameraCalib`, `TransitionEdge`, `TrackletSummary`, `STCheckResult`
  - `class CameraTopology`:
    - `from_yaml(path: Path | str) -> CameraTopology`, `from_dict(data: Mapping[str, Any]) -> CameraTopology`, `to_dict() -> dict[str, Any]`
    - `project_foot_to_world(cam_id: str, foot_xy: tuple[float, float]) -> tuple[float, float] | None`
    - `has_homography(cam_id: str) -> bool`
    - `allowed_next_cameras(cam_id: str, *, use_cross_cam_st: bool = True) -> list[str] | None`
  - `class SpatioTemporalGraph(topology: CameraTopology | None, *, use_cross_cam_st: bool = True, allow_same_cam_relink: bool = False, same_cam_max_gap_ms: int = 2000, max_sync_diff_ms: int = 500, d_max_nominal_m: float = 2.5, d_max_occluded_m: float = 4.5, overlap_tolerance_ms: int = 500, vehicle_group_compatible: bool = True, reject_unconnected_cameras: bool = True)`:
    - `check_pair(u: TrackletSummary, v: TrackletSummary, *, clock_skew_slack_ms: int = 0) -> STCheckResult`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mtmc_pooling_and_topology.py`**
  Cover:
  - `test_quality_weighted_pooler_dominance_uniform_mean_unbounded_and_cv_mtmc_001`: noisy `Q=0.15` vs sharp `Q=0.92` aligns closely with sharp; `uniform_mean` averages without `M_max=8` truncation (`100` samples); canceling/NaN vectors raise `AppError(ErrorCode.CV_MTMC_001)`.
  - `test_camera_topology_fail_closed_cv_mtmc_004`: negative `t_min_ms`, `t_max_ms < t_min_ms`, singular `3×3` homography, unknown edge `cam_id`, or missing file raises `AppError(ErrorCode.CV_MTMC_004)`.
  - `test_st_graph_same_cam_invariant_and_relink_early_return`: `same_cam_overlap` always rejected even when `use_cross_cam_st=False`; non-overlapping same-cam with `allow_same_cam_relink=True` and `gap <= same_cam_max_gap_ms` returns early `allowed=True, reason="same_cam_relink"`; `person` vs `car` rejected before `use_cross_cam_st=False` bypass.
  - `test_st_graph_overlapping_sync_trajectory_and_non_overlapping_window`: synchronous `world_trajectory` (`|dt| <= 500ms`) checks `2.5m` nominal vs `4.5m` occluded (`is_occluded=True`) and safe-passes missing `world_xy`; non-overlapping checks `[-early_slack, t_max + skew_slack]`, rejects fully nested intervals, and computes $P_{\text{time}} \in [0, 1]$.
  - `test_carla_projection_in_topology_guards_horizon`: `CameraTopology.project_foot_to_world()` matches `eval.prepare_synthehicle` bounds (`x_fwd <= 0`, `|w_hom| < 1e-6`, `> 200 m`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_mtmc_pooling_and_topology.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 3: Implement `tracking/mtmc/pooling.py`, `tracking/mtmc/topology.py`, and initial `tracking/mtmc/__init__.py`**

- [ ] **Step 4: Run tests & lint & commit**
  Run: `.venv/bin/pytest tests/unit/test_mtmc_pooling_and_topology.py -v && .venv/bin/ruff check tracking/mtmc/ tests/unit/test_mtmc_pooling_and_topology.py` (expected PASS).
  `git add tracking/mtmc/__init__.py tracking/mtmc/pooling.py tracking/mtmc/topology.py tests/unit/test_mtmc_pooling_and_topology.py && git commit -m "feat(mtmc): add QualityWeightedPooler and SpatioTemporalGraph"`

---

### Task 5: `VectorGallery` (`InMemory` + `Qdrant`), `OnlineMTMCAssociator` & `OfflineMTMCAssociator`

**Files:**
- Create: `tracking/mtmc/gallery.py`
- Create: `tracking/mtmc/online_associator.py`
- Create: `tracking/mtmc/offline_associator.py`
- Modify: `tracking/mtmc/__init__.py`
- Test: `tests/unit/test_mtmc_online_and_offline.py`

**Interfaces:**
- Consumes: `common.errors.{AppError, ErrorCode}`, `tracking.mtmc.pooling.QualityWeightedPooler`, `tracking.mtmc.topology.{SpatioTemporalGraph, TrackletSummary, STCheckResult}`, `scipy.optimize.linear_sum_assignment`, `scipy.cluster.hierarchy.{linkage, fcluster}`, `scipy.spatial.distance.squareform`, lazy `qdrant_client`.
- Produces (`tracking/mtmc/gallery.py`):
  - `@dataclass(frozen=True, slots=True) class GalleryEntry`, `GalleryHit`
  - `class VectorGallery(ABC)`: `is_healthy`, `size()`, `upsert(entry)`, `search(...)`, `delete_by_instance_uids(uids)`, `clear()`
  - `class InMemoryVectorGallery(VectorGallery)`
  - `class QdrantVectorGallery(VectorGallery)`: `connect()`, `ensure_collection()`, `reconcile_from_shadow()`, handles `CV_MTMC_002` shadow RAM fallback.
- Produces (`tracking/mtmc/online_associator.py`):
  - `@dataclass(frozen=True, slots=True) class OnlineAssociatorConfig`
  - `class OnlineMTMCAssociator`:
    - `observe_tracklet_state(cam_id: str, local_id: int, cls_id: int, cls_name: str, ts_ms: int, world_xy: tuple[float, float] | None, is_occluded: bool, *, received_ms: int | None = None) -> None`
    - `process_keyframe(*, cam_id: str, local_id: int, cls_name: str, ts_ms: int, embedding: np.ndarray, quality_score: float, is_occluded: bool = False, world_xy: tuple[float, float] | None = None, cls_id: int | None = None, received_ms: int | None = None, clock_skew_slack_ms: int = 0) -> str`
    - `process_keyframes_batch(...) -> list[str]`
    - `mark_closed(cam_id: str, local_id: int, *, end_ts_ms: int | None = None) -> None`
    - `evict_expired_by_received(now_received_ms: int, ttl_ms: int) -> list[str]`
    - `evict_expired_by_event_time(now_event_ts_ms: int) -> list[str]`
    - `search_by_embedding(query_vec: np.ndarray, *, top_k: int = 5, cls_names: Sequence[str] | None = None, cam_ids: Sequence[str] | None = None, since_ms: int | None = None, until_ms: int | None = None) -> list[GalleryHit]`
    - `get_global_id(cam_id: str, local_id: int) -> str | None`, `snapshot_tracklet_summary(...)`, `reconcile_gallery() -> bool`, `gallery_size: int`, `gallery_healthy: bool`
- Produces (`tracking/mtmc/offline_associator.py`):
  - `@dataclass(frozen=True, slots=True) class OfflineAssociatorConfig`
  - `class OfflineMTMCAssociator`: `associate(tracklets: Sequence[TrackletSummary]) -> dict[str, str]`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mtmc_online_and_offline.py`**
  Cover:
  - `test_qdrant_gallery_cv_mtmc_002_falls_back_to_shadow_and_reconciles`: mocked `QdrantClient` raising `UnexpectedResponse`/connection error marks `is_healthy == False`, continues upsert/search via `InMemoryVectorGallery` shadow, and restores active points + prunes stale ones when `reconcile_from_shadow()` succeeds.
  - `test_online_associator_merges_valid_cross_cam_and_isolates_local_id_reuse`: two matching vehicles `(C01, 1)` -> `(C02, 5)` within `[t_min, t_max]` share 1 `G000001`; closing `(C01, 1)` and starting a brand-new `(C01, 1)` gets a new `tracklet_instance_uid = C01:1#2` and distinct vector without overwriting `#1`.
  - `test_online_associator_checks_transitive_cannot_link_across_global_members` *(Review Focus #1)*: `G000001` owns `C01:1` and `C02:3`; arriving `C02:9` (overlapping `C02:3` in time) retrieves `C01:1` from gallery, is rejected because of member `C02:3`, and receives `G000002`.
  - `test_online_associator_separates_received_and_event_time_eviction` *(Review Focus #2)*: calling `evict_expired_by_received(now_received_ms=1.79e12, ttl_ms=60_000)` does NOT evict fresh tracklets ingested with relative `event_ts_ms = 500`, whereas `evict_expired_by_event_time(now_event_ts_ms=200_000)` evicts `end_ts_ms=500`.
  - `test_offline_associator_masks_cannot_link_before_rerank_and_guards_nan` *(Review Focus #5)*: 2 overlapping tracks in `C01` with identical vectors are NEVER linked into `R(u, k1)` / QE neighbors even when `k1=20 > n_unblocked`, isolated nodes yield finite `D_jaccard`, `D_final` uses finite `M_block = 10_000.0` (0 `inf`/`NaN`), and Complete-Linkage HAC achieves `0` cannot-link violations.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_mtmc_online_and_offline.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 3: Implement `gallery.py`, `online_associator.py`, `offline_associator.py`, and finalize PEP 562 `__init__.py` exports**

- [ ] **Step 4: Run tests & lint & commit**
  Run: `.venv/bin/pytest tests/unit/test_mtmc_online_and_offline.py -v && .venv/bin/ruff check tracking/mtmc/ tests/unit/test_mtmc_online_and_offline.py` (expected PASS).
  `git add tracking/mtmc/ tests/unit/test_mtmc_online_and_offline.py && git commit -m "feat(mtmc): add VectorGallery (InMemory/Qdrant), Online & Offline MTMC associators"`

---

### Task 6: Wire Schemas & Edge Runtime Integration (`common/schemas.py`, `edge/publisher.py`, `edge/main.py`)

**Files:**
- Modify: `common/schemas.py`
- Modify: `edge/publisher.py`
- Modify: `edge/main.py`
- Modify: `tests/unit/test_schemas.py`
- Modify: `tests/unit/test_edge_publisher.py`

**Interfaces:**
- Consumes: `tracking.reid.*` (`LazyQualityGate`, `BaseReIDEmbedder`, `extract_bbox_crop`, `normalize_and_validate_embeddings`, `encode_embedding_f16_b64`, `decode_embedding_f16_b64`, `detect_embedding_collapse`), `tracking.mtmc.topology.CameraTopology`, `common.errors.{AppError, ErrorCode}`.
- Produces:
  - `common/schemas.py`: `TrackletKeyframeEvent`, `LocalTrackletSummary`, `GlobalTrackDetailResponse`, `ReIDSearchRequest`, `ReIDSearchHit`, `ReIDSearchResponse`, `TopologyCameraItem`, `TopologyResponse`.
  - `edge/publisher.py`: `EdgeNATSPublisher.queue_keyframe(ev: TrackletKeyframeEvent) -> None`.
  - `edge/main.py`: `EdgeWorker(..., reid_embedder=None, lazy_gate_factory=None, topology=None)` preserving 4-tuple `_process_batch_sync()`, extended `EdgeWorker.stop()` flush + fallback ordering, and isolated Prometheus metrics.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_schemas.py` and `tests/unit/test_edge_publisher.py`**
  Cover:
  - In `test_schemas.py`: `TrackletKeyframeEvent` valid payload, `AppError(CV_MTMC_001)` raised directly by `@model_validator` on wrong `emb_dim != 512` / byte length / `NaN` / zero-norm while structural errors raise `ValidationError`; `ReIDSearchRequest` rejects `until_ms < since_ms` with `ValidationError`.
  - In `test_edge_publisher.py`: `queue_keyframe` enqueues onto `{prefix}.keyframes` in FIFO order ahead of subsequent `queue_closed`; `EdgeWorker` single-CUDA-thread batched `extract_batch()` across cameras; `CV_MTMC_001` failed embedding does NOT increment `keyframes_sent`; homography writes `world_xy`, sets `coord_space="world"`, and increments `edge_homography_out_of_bounds_total` on `None`; `EdgeWorker.stop()` flushes fallback keyframes before `tracklet.closed` with exact `keyframes_sent` and suppresses teardown errors if `reid_embedder` never warmed up.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_schemas.py tests/unit/test_edge_publisher.py -v` (expected FAIL on missing new symbols).

- [ ] **Step 3: Implement schema, publisher, and `EdgeWorker` extensions (preserving 100% existing M1–M2 tests)**

- [ ] **Step 4: Run full Edge + Schema unit tests & lint & commit**
  Run: `.venv/bin/pytest tests/unit/test_schemas.py tests/unit/test_edge_publisher.py -v && .venv/bin/ruff check common/ edge/ tests/unit/test_schemas.py tests/unit/test_edge_publisher.py` (expected PASS).
  `git add common/schemas.py edge/publisher.py edge/main.py tests/unit/test_schemas.py tests/unit/test_edge_publisher.py && git commit -m "feat(edge,schemas): wire TrackletKeyframeEvent, LazyReID batching, and shutdown fallback"`

---

### Task 7: Central Store, Consumer & FastAPI MTMC Endpoints (`central/`)

**Files:**
- Modify: `central/store.py`
- Modify: `central/consumer.py`
- Modify: `central/api.py`
- Modify: `tests/unit/test_api_and_store.py`

**Interfaces:**
- Consumes: `common.schemas.*`, `common.errors.{AppError, ErrorCode}`, `tracking.mtmc.{OnlineMTMCAssociator, CameraTopology, QdrantVectorGallery, InMemoryVectorGallery, SpatioTemporalGraph}`, `tracking.reid.embedder.decode_embedding_f16_b64`.
- Produces (`central/store.py` & `central/api.py`):
  - `TrackStore(..., associator: OnlineMTMCAssociator | None = None, topology: CameraTopology | None = None)`: `gallery_size`, `gallery_healthy`, `apply_keyframe(ev, *, recv_ts_ms=None) -> str`, `get_global_track_detail(global_id) -> GlobalTrackDetailResponse`, `search_reid(req) -> ReIDSearchResponse`, `get_topology_response() -> TopologyResponse`, `global_id`-aggregated `active_count` / `query_tracks` / `build_ws_snapshot`.
  - `CentralNATSConsumer(..., offload_blocking: bool = False)` catching `AppError` (`CV_MTMC_001`, `CV_MTMC_002`).
  - `create_app(..., topology_path=None, qdrant_url=None, enable_mtmc=False, associator=None, offload_blocking=False)` exposing `GET /health` (`gallery_size`, degraded `503` on unhealthy Qdrant), `GET /api/v1/tracks/global/{global_id}`, `POST /api/v1/search/reid`, `GET /api/v1/cameras/topology` (`200` empty when unconfigured).

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_api_and_store.py`**
  Cover:
  - `test_track_store_aggregates_merged_global_id_across_active_cameras`: `C01:1` + `C02:5` merged to `G000001` yields `active_count == 1`, single merged `GlobalTrackItem`, merged `cam_history`/`world_path`, single `LiveMapTrackItem`, and deletes provisional `GlobalTrackRecord`.
  - `test_track_store_message_ordering_and_no_world_pixel_mixing` *(Review Focus #3)*: handles `apply_keyframe` before `apply_update` (preserving `global_id` on late `apply_update`), `apply_keyframe` with `ts_ms < last_seen_ms`, `apply_closed` without prior `active_tracks` entry, `coord_space="world"` with `world_xy=None` NOT appending pixel `foot_xy` to `world` trail, and `evict_expired()` expiring closed `GlobalTrackRecord`s (`404 CV_API_002`).
  - `test_track_store_received_ttl_does_not_wipe_zero_based_stream_associator` *(Review Focus #2)*: stream tracks at `ts_ms=100..5000` survive `evict_expired()` when `received_ms` is within `track_ttl_ms`.
  - `test_track_store_releases_lock_before_gallery_network_io`: spy gallery checks `not store._lock._is_owned()` (or non-blocking acquire succeeds on another thread) during `Qdrant` search/upsert.
  - `test_consumer_logs_cv_mtmc_001_for_corrupt_embedding_not_cv_bus_003` *(Review Focus #4)*: verifies corrupt `emb_b64` returns `False`, logs `ErrorCode.CV_MTMC_001` (not `CV_BUS_003`), and does not crash `_on_nats_message`.
  - `test_central_api_m3_endpoints_health_and_error_codes`: verifies `GET /health` (`gallery_size`, `503 degraded` when Qdrant unhealthy), `GET /api/v1/tracks/global/{global_id}` (`200` vs `404 CV_API_002`), `POST /api/v1/search/reid` (`200`, `400 CV_API_001` on invalid b64/range, `503 CV_MTMC_002` when MTMC off/down), and `GET /api/v1/cameras/topology` returning `200` empty `TopologyResponse` when unconfigured (never `500 CV_MTMC_004`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_api_and_store.py -v` (expected FAIL on missing M3 endpoints/methods).

- [ ] **Step 3: Implement `central/store.py`, `central/consumer.py`, and `central/api.py`**

- [ ] **Step 4: Run Central tests + full M1–M2 regression suite & lint & commit**
  Run: `.venv/bin/pytest tests/unit/ -v && .venv/bin/ruff check .` (expected ALL PASS).
  `git add central/store.py central/consumer.py central/api.py tests/unit/test_api_and_store.py && git commit -m "feat(central): integrate OnlineMTMCAssociator, Qdrant health, and M3 REST endpoints"`

---

### Task 8: MTMC Evaluator (`eval/mtmc_metrics.py`) & Live `NATS + Qdrant` Integration Test

**Files:**
- Create: `eval/mtmc_metrics.py`
- Create: `tests/unit/test_mtmc_metrics.py`
- Create: `tests/integration/test_mtmc_qdrant_e2e.py`

**Interfaces:**
- Consumes: `eval.trackeval_shim.import_trackeval`, `eval.class_mapping.VEHICLE_CANONICAL_CLS_IDS`, `scipy.optimize.linear_sum_assignment`, `common.schemas`, `edge.publisher`, `central.api`, live Docker `NATS` + `Qdrant`.
- Produces (`eval/mtmc_metrics.py`):
  - `@dataclass(frozen=True, slots=True) class MTMCBox`: `frame_id`, `track_id`, `xywh`, `conf=1.0`, `cls_id=2`
  - `@dataclass(frozen=True, slots=True) class MTMCEvalResult`: `idf1`, `idp`, `idr`, `mota`, `idtp`, `idfp`, `idfn`, `total_idsw`, `within_cam_idsw`, `cross_cam_idsw`, `hota`, `deta`, `assa`
  - `evaluate_mtmc(gt_per_cam: Mapping[str, Sequence[MTMCBox]], pred_per_cam: Mapping[str, Sequence[MTMCBox]], seq_lengths: Mapping[str, int], *, filter_vehicle_classes: bool = True, run_trackeval_hota: bool = True, tmp_root: Path | None = None) -> MTMCEvalResult`

- [ ] **Step 1: Write failing unit & integration tests**
  - In `tests/unit/test_mtmc_metrics.py`:
    - `test_evaluate_mtmc_gt_self_test_is_perfect_one`: `evaluate_mtmc(gt, gt, seq_lengths)` yields `idf1 == 1.0, hota == 1.0, mota == 1.0, total_idsw == 0`.
    - `test_evaluate_mtmc_splits_within_and_cross_cam_idsw_and_matches_trackeval_idsw`: constructs 2-cam sequence with 1 within-cam switch and 1 cross-cam switch; verifies exact counts `within_cam_idsw == 1, cross_cam_idsw == 1, total_idsw == 2`.
    - `test_evaluate_mtmc_rejects_duplicate_same_frame_global_id_and_handles_empty`: raises `ValueError` on same `(cam_id, frame_id, global_id)`; empty GT & Pred yields `1.0`.
  - In `tests/integration/test_mtmc_qdrant_e2e.py`:
    - Reachability skip on `127.0.0.1:4222` and `127.0.0.1:6333`; unique UUID `collection_name`, `stream_name`, `subject_prefix`; `finally` deletes Qdrant collection & NATS stream.
    - Publishes `mtmc.updates`, `mtmc.keyframes`, `mtmc.lifecycle` for 3 matching cross-cam objects (`C01 -> C02` valid window) + 1 invalid cross-cam pair violating ST window; asserts `GET /api/v1/tracks/global` shows merged IDs for the 3 valid pairs and distinct IDs for the ST-violating pair, `POST /api/v1/search/reid` hits, `GET /health` `gallery_size > 0`, and `P95 <= 50 ms`.

- [ ] **Step 2: Run unit tests to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_mtmc_metrics.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 3: Implement `eval/mtmc_metrics.py` & verify against live Docker `NATS` + `Qdrant`**
  - Implement camera-offset combined timeline, vehicle filter, finite Hungarian `cost = np.where(iou >= 0.5, 1.0 - iou, 1e6)`, global bipartite `IDTP`/`IDF1`, `within_cam_idsw` vs `cross_cam_idsw`, and `TrackEval` `MotChallenge2DBox` HOTA mapping filtered rows to `class=1, conf=1, vis=1`.
  - Start Qdrant with `docker compose -f ops/docker-compose.yml --profile mtmc up -d nats qdrant`.

- [ ] **Step 4: Run tests & lint & commit**
  Run: `.venv/bin/pytest tests/unit/test_mtmc_metrics.py tests/integration/test_mtmc_qdrant_e2e.py -v && .venv/bin/ruff check eval/mtmc_metrics.py tests/` (expected ALL PASS).
  `git add eval/mtmc_metrics.py tests/unit/test_mtmc_metrics.py tests/integration/test_mtmc_qdrant_e2e.py && git commit -m "feat(eval,test): add NumPy-2 MTMC metrics evaluator and live NATS+Qdrant E2E test"`

---

### Task 9: `eval/run_mtmc_eval.py`, 4 Ablation Configs, Real `Synthehicle` Benchmark (`M-Base → E5`) & Docs Sync

**Files:**
- Create: `eval/run_mtmc_eval.py`
- Create: `configs/mtmc/m_base_synthehicle.yaml`
- Create: `configs/mtmc/e3_lazy_reid_synthehicle.yaml`
- Create: `configs/mtmc/e4_st_graph_synthehicle.yaml`
- Create: `configs/mtmc/e5_rerank_hac_synthehicle.yaml`
- Create: `tests/unit/test_mtmc_eval_runner.py`
- Modify: `STATUS.md`, `LESSONS.md`, `README.md`, `docs/01-PRD-AND-SCOPE.md`, `docs/08-EVALUATION-TESTING-AND-ROADMAP.md`

**Interfaces:**
- Consumes: `edge.ingest.VideoFileSource`, `edge.detectors.{UltralyticsDetector, CachedDetector}`, `eval.class_mapping.filter_detections_by_class`, `tracking.sct.factory.create_tracker`, `tracking.reid.*`, `tracking.mtmc.*`, `eval.mtmc_metrics.evaluate_mtmc`.
- Produces (`eval/run_mtmc_eval.py`):
  - `run_mtmc_evaluation(config_path: Path | str, *, detector=None, reid_embedder=None, scenes_override=None, gallery_override=None) -> dict[str, Any]` computing per-scene & overall `MTMC IDF1`, `MTMC HOTA`, `MOTA`, `total_idsw`, `within_cam_idsw`, `cross_cam_idsw`, `reid_forward_passes`, `reid_skip_ratio`, `bytes_per_cam_per_sec`, plus `online_sliding_window` overall & `gallery_ge_100` `P50/P95/P99 ms` benchmark, persisted to `eval/results/<exp_id>_<ts>.json`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mtmc_eval_runner.py`**
  Cover:
  - `test_run_mtmc_eval_parity_and_reid_skip_ratio_on_synthetic_2cam`: using fake `detector` + fake `reid_embedder` over 2 synthetic `.mp4` cameras, asserts `M-Base` forward-passes every valid frame box (`0%` skip), while `E3` hits identical detections/SCT tracklets with `>= 50%` skip ratio and populates `ReIDEmbeddingCache` (`.npz`) hit on re-run.
  - `test_run_mtmc_eval_online_chronological_heap_and_stratified_latency`: asserts `online_sliding_window` feeds `OnlineMTMCAssociator` in non-decreasing `ts_ms` order across cameras and reports both overall and `gallery_ge_100` latency percentiles.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/unit/test_mtmc_eval_runner.py -v` (expected `ModuleNotFoundError`).

- [ ] **Step 3: Implement `eval/run_mtmc_eval.py` and the 4 YAML configs (`configs/mtmc/*.yaml`)**
  Run `.venv/bin/pytest tests/unit/test_mtmc_eval_runner.py -v && .venv/bin/ruff check .` (expected PASS).

- [ ] **Step 4: Download & prepare real `Synthehicle` (`Town01-N-day`, `Town01-O-day`) + download `ResNet34-VeRi776` weights + run pre-ablation sanity check**
  - Run `.venv/bin/python -m eval.prepare_synthehicle --config configs/datasets/synthehicle_val.yaml --download`.
  - Download `resnet34_veri776.onnx` (and `resnet34_veri776_deploy.pt` if needed) into gitignored `models/`.
  - Inspect ONNX input shape/normalization & run real crop pair cosine sanity check (`intra_cos > inter_cos`, `mean_cos < 0.90`).

- [ ] **Step 5: Execute real `M-Base → E3 → E4 → E5` Ablation + Online Qdrant `P95` Latency Benchmark**
  - Run:
    - `.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/m_base_synthehicle.yaml`
    - `.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/e3_lazy_reid_synthehicle.yaml`
    - `.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/e4_st_graph_synthehicle.yaml`
    - `.venv/bin/python -m eval.run_mtmc_eval --config configs/mtmc/e5_rerank_hac_synthehicle.yaml`
  - Also run online `E4`/`E5` latency benchmark against live Docker `Qdrant` (`gallery_ge_100 P95 <= 50 ms`).

- [ ] **Step 6: Sync docs (`STATUS.md`, `LESSONS.md`, `README.md`, `docs/01-PRD-AND-SCOPE.md`, `docs/08-EVALUATION-TESTING-AND-ROADMAP.md`) with exact measured outputs**
  - Record exact `MTMC IDF1`, `MTMC HOTA`, `MOTA`, `total_idsw` (`within`/`cross`), `reid_skip_ratio`, `bytes/s/cam`, `P95 ms`, JSON provenance, and Go/No-Go Diagnostic if any KPI falls short on `Synthehicle`.
  - Verify `.venv/bin/pytest tests/unit -v`, `.venv/bin/pytest tests/integration -v`, `.venv/bin/ruff check .`.

- [ ] **Step 7: Commit**
  `git add eval/run_mtmc_eval.py configs/mtmc/ tests/unit/test_mtmc_eval_runner.py STATUS.md LESSONS.md README.md docs/01-PRD-AND-SCOPE.md docs/08-EVALUATION-TESTING-AND-ROADMAP.md && git commit -m "feat(eval,docs): run M3 Synthehicle MTMC ablation (M-Base..E5) and sync project docs"`
