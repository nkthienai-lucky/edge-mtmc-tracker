# Milestone M1: 2-Cam Walking Skeleton & Baseline `B0` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Milestone M1 of `edge-mtmc-tracker`: shared offline/online core interfaces, 2-cam Walking Skeleton (`MediaMTX → Native WSL2 Batched Worker → NATS JetStream → Central FastAPI`), and reproducible `VisDrone2019-MOT-val` Baseline `B0` (`YOLO11s` COCO + detection cache + `ByteTrackTracker` + `VisDroneMot2DBox` `TrackEval`) recorded in `STATUS.md`.

**Architecture:** Unified `FrameSource` / `BaseDetector` / `BaseTracker` interfaces shared across `eval/` and `edge/`, running GPU inference and tracking on a single dedicated CUDA thread (`ThreadPoolExecutor(max_workers=1)`) feeding an async `NATS JetStream` publisher (`5 Hz` latest-frame coalesced `mtmc.updates` + immediate `mtmc.lifecycle`) and a `Central FastAPI` ordered consumer (`DeliverPolicy.NEW`, tombstone-protected RAM `TrackStore`).

**Tech Stack:** Python `3.12` (`uv`), PyTorch `2.11.0+cu128` (`RTX 5060 sm_120`), `ultralytics`, `trackers>=2.7.1`, `supervision>=0.31.0`, `TrackEval` (NumPy 2.x shim), `opencv-python-headless==5.1.0.95`, `nats-py==2.17.0`, `fastapi`, `pydantic`, `prometheus-client`, `MediaMTX 1.12.2`, `NATS 2-alpine`, `ffmpeg 8.0.1`.

**Spec:** `docs/superpowers/specs/2026-12-08-m1-walking-skeleton-and-b0-design.md`

## Global Constraints

- Python `>=3.12,<3.13` via `uv`, `[tool.uv] package = false`, `[tool.pytest.ini_options] pythonpath = ["."]`.
- Resolve OpenCV wheel collision via `[tool.uv] override-dependencies = ["opencv-python; sys_platform == 'never'"]`, keeping `opencv-python-headless`.
- `.gitignore` MUST ignore `eval/cache/`, `samples/`, `*.npz`.
- Docker WSL2 is `runc`-only: **NEVER** use `--gpus all` in `ops/docker-compose.yml`; pin `bluenviron/mediamtx:1.12.2`, `nats:2-alpine`, `qdrant/qdrant:v1.13.4` (`profiles: ["mtmc"]`).
- Never call `ultralytics.YOLO.track()`; always keep `BaseDetector.predict_batch()` separate from `BaseTracker.update()`.
- FFmpeg 8 / OpenCV 5.1: use `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|timeout;5000000"` set once at startup (NEVER `stimeout`) + `CAP_PROP_OPEN_TIMEOUT_MSEC` / `CAP_PROP_READ_TIMEOUT_MSEC`; `cap.release()` ONLY inside capture thread `finally:`; `read()` pops/clears `latest_frame`.
- `ByteTrackTracker` (`roboflow/trackers 2.7.1`): `high_conf_det_threshold=0.55`, `track_activation_threshold=0.55`, `minimum_iou_threshold=0.20`, `lost_track_buffer=60` (`2.0s` at both `30.0` and `15.0` FPS), `minimum_consecutive_frames=3`, filter `tracker_id >= 0`, diff `tracked_objects.tracker_id`, fixed-rate `timestamp=None`.
- `TrackEval`: `USE_PARALLEL=False`, `PLOT_CURVES=False`, `SKIP_SPLIT_FOL=True`, `TRACKER_SUB_FOLDER=""`, `DO_PREPROC=True`, `VisDroneMot2DBox` `crowd_ignore_filter={7: ['13']}` + `IoA > 0.5` Step 3 even when `gt_ids.shape[0] == 0`.
- `NATS JetStream`: single ordered consumer `DeliverPolicy.NEW`, `closed_tombstones` blocking `ts_ms <= end_ts_ms`, separate `latest_update[cam_id]` slot vs `deque(maxlen=200)` lifecycle ring buffer.
- `FastAPI`: isolated `CollectorRegistry()`, `GET /health` returns `200`/`503`, `GET /api/v1/tracks/global` returns `world_path`, `WS /ws/live-map` returns `trail`, `RequestValidationError → 400 CV_API_001` in `docs/09` JSON error envelope.
- `common/logging.py`: recursive `scrub_secrets()`, `threading.Lock` rate-limiter `10.0s` gated on `error_code is not None`, injectable `clock`.

## Review Focus

1. **Empty `gt_ids` frame with non-empty VisDrone `ignored_regions` (`class_id=13`):** predictions inside that ignored region must still be pruned via `IoA > 0.5` without IndexError (pinned in Task 3).
2. **Zero-detection frames fed into `VanillaByteTrackAdapter.update()`:** lost tracks must still age out after `lost_track_buffer` and emit `ClosedTrackEvent` cleanly without crashing on empty detections (pinned in Task 2).
3. **Late `tracklet.update` arriving after `tracklet.closed` (or pending coalesced slot holding closed `local_id`):** Edge strips closed `local_id` from pending update slot and Central tombstone rejects `ts_ms <= end_ts_ms` (pinned in Tasks 6 & 7).
4. **Mixed `mtmc.lifecycle` events (`edge.heartbeat` + malformed JSON):** Central dispatches `edge.heartbeat` (flagging `|central_recv_ms - ts_ms| > 500` as `CV_MTMC_003`) and drops malformed JSON with rate-limited `CV_BUS_003` without crashing the consumer (pinned in Task 6).
5. **Invalid query params on `GET /api/v1/tracks/global?since_ms=abc` or `?status=unknown`:** FastAPI returns HTTP `400` with `docs/09` JSON error envelope (`error.code == "CV_API_001"`), never default `422` (pinned in Task 6).

---

### Task 1: Dependencies, `.gitignore` & `common/` (`errors.py`, `logging.py`, `schemas.py`)

**Files:**
- Modify: `pyproject.toml`, `.gitignore`
- Create: `common/__init__.py`, `common/errors.py`, `common/logging.py`, `common/schemas.py`
- Test: `tests/unit/test_schemas.py`, `tests/unit/test_logging.py`

**Interfaces:**
- Consumes: `pydantic`, `prometheus-client`, `ultralytics`, `trackers`, `supervision`, `trackeval`, `gdown`, `httpx`, `websockets`
- Produces:
  - `common.errors.ErrorCode(StrEnum)`, `ErrorMeta(severity, retryable, http_status)`, `ERROR_META: dict[ErrorCode, ErrorMeta]`, `AppError(Exception)`
  - `common.logging.scrub_secrets(value: Any) -> Any`, `get_logger(service: str, edge_node_id: str | None = None, clock: Callable[[], float] = time.monotonic, stream: TextIO | None = None) -> StructuredLogger` with `.info/.warning/.error(msg, *, cam_id=None, frame_id=None, error_code=None, latency_ms=None, trace_id=None, context=None)`
  - `common.schemas.TrackletObject`, `TrackletUpdateEvent`, `TrackletClosedEvent`, `EdgeHeartbeatEvent`, `HealthResponse`, `GlobalTrackItem`, `GlobalTracksResponse`, `LiveMapSnapshot`, `ErrorEnvelope` (all wire events carry `schema_version: Literal["1.0"] = "1.0"`)

- [ ] **Step 1: Update `pyproject.toml` and `.gitignore`, sync `.venv`, verify imports**
  - Add `ultralytics>=8.3.0`, `trackers>=2.7.1`, `supervision>=0.31.0`, `prometheus-client>=0.21.0`, `trackeval`, `gdown>=5.2.0`, `httpx>=0.27.0`, `websockets>=13.0`, `nvidia-ml-py>=12.560.0` to `dependencies`.
  - Add `[tool.uv] override-dependencies = ["opencv-python; sys_platform == 'never'"]`, `[tool.uv.sources] trackeval = { git = "https://github.com/JonathonLuiten/TrackEval.git" }`, and `pythonpath = ["."]` under `[tool.pytest.ini_options]`.
  - Add `eval/cache/`, `samples/`, `*.npz` to `.gitignore`.
  - Run: `uv sync && .venv/bin/python -c "import cv2, ultralytics, trackers, trackeval; print('IMPORTS_OK')"`
  - Expected: Exit `0`, prints `IMPORTS_OK`.

- [ ] **Step 2: Write failing tests in `tests/unit/test_schemas.py` and `tests/unit/test_logging.py`**

```python
import io, json
from pydantic import ValidationError
import pytest
from common.errors import AppError, ErrorCode
from common.logging import get_logger, scrub_secrets
from common.schemas import EdgeHeartbeatEvent, TrackletClosedEvent, TrackletUpdateEvent

def test_wire_schemas_require_valid_bbox_and_schema_version():
    ev = TrackletUpdateEvent(
        cam_id="cam_01", edge_node_id="edge-01", frame_id=1, ts_ms=1000, fps=15.0,
        objects=[{"local_id": 1, "cls_id": 2, "cls_name": "car", "conf": 0.9,
                  "bbox_xywh": [10.0, 20.0, 30.0, 40.0], "foot_xy": [25.0, 60.0]}],
    )
    assert ev.schema_version == "1.0" and ev.coord_space == "pixel"
    assert TrackletClosedEvent(cam_id="cam_01", local_id=1, start_ts_ms=10, end_ts_ms=20, total_frames=5).schema_version == "1.0"
    assert EdgeHeartbeatEvent(edge_node_id="edge-01", cam_ids=["cam_01"], ts_ms=100, fps=15.0, vram_mb=500.0).schema_version == "1.0"
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(cam_id="cam_01", edge_node_id="e", frame_id=1, ts_ms=1, fps=15.0,
                            objects=[{"local_id": 1, "cls_id": 2, "cls_name": "car", "conf": 0.9,
                                      "bbox_xywh": [1.0, 2.0], "foot_xy": [1.0, 2.0]}])

def test_scrub_secrets_and_rate_limiter_with_fake_clock():
    raw = {"rtsp": "rtsp://admin:s3cr3t@10.0.0.5:554/s1", "nested": [{"nats": "nats://u:pw@host:4222", "api_key": "abc"}]}
    cleaned = scrub_secrets(raw)
    assert "s3cr3t" not in json.dumps(cleaned) and "pw" not in json.dumps(cleaned) and cleaned["nested"][0]["api_key"] == "[REDACTED]"

    now = [0.0]
    buf = io.StringIO()
    log = get_logger("edge-node", edge_node_id="edge-01", clock=lambda: now[0], stream=buf)
    for _ in range(50):
        log.error("timeout rtsp://admin:pass@host/1", cam_id="cam_01", error_code=ErrorCode.CV_INGEST_001)
    log.info("info1")
    log.info("info2")
    now[0] = 10.5
    log.error("timeout again", cam_id="cam_01", error_code=ErrorCode.CV_INGEST_001)
    lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert len(lines) == 4  # 1st error + 2 INFOs (never suppressed!) + 2nd error after 10s
    assert lines[0]["suppressed_count"] == 0 and lines[3]["suppressed_count"] == 49
    assert "pass" not in lines[0]["msg"]
```

- [ ] **Step 3: Run tests to verify they fail**
  - Run: `.venv/bin/pytest tests/unit/test_schemas.py tests/unit/test_logging.py -v`
  - Expected: FAIL with `ModuleNotFoundError: No module named 'common'`.

- [ ] **Step 4: Implement `common/errors.py`, `common/logging.py`, and `common/schemas.py`**
  - `common/errors.py`: populate `ErrorCode(StrEnum)` and `ERROR_META` matching `docs/09` (`CV_INGEST_001`..`CV_API_004`, `CV_CLOUD_001`) plus `AppError(code, message, details=None)`.
  - `common/logging.py`: implement generic URI regex `(?i)\b([a-z][a-z0-9+.-]*://)([^/\s@]+)@` + `Bearer`/key regex + recursive dict/list key redaction (`password|passwd|secret|token|api_key|authorization|dsn`); guard `(cam_id, error_code)` 10.0s window with `threading.Lock` strictly when `error_code is not None`.
  - `common/schemas.py`: implement Pydantic v2 models (`bbox_xywh` length-4, `foot_xy` length-2, `world_xy` optional length-2) plus `GlobalTracksResponse(tracks: list[GlobalTrackItem])`, `LiveMapSnapshot`, `ErrorEnvelope`.

- [ ] **Step 5: Run tests to verify they pass & commit**
  - Run: `.venv/bin/pytest tests/unit/test_schemas.py tests/unit/test_logging.py -v && .venv/bin/ruff check common tests/unit`
  - Expected: PASS, `ruff` exit `0`.
  - Commit: `git add pyproject.toml .gitignore uv.lock common tests/unit/test_schemas.py tests/unit/test_logging.py && git commit -m "feat: add M1 dependencies, common schemas, error codes, and scrubbed JSON logger"`

---

### Task 2: Tracking Core & `VanillaByteTrackAdapter`

**Files:**
- Create: `tracking/__init__.py`, `tracking/types.py`, `tracking/sct/__init__.py`, `tracking/sct/base.py`, `tracking/sct/bytetrack_adapter.py`
- Test: `tests/unit/test_bytetrack_adapter.py`

**Interfaces:**
- Consumes: `eval.class_mapping.CANONICAL_NAMES` (or default dict passed/imported cleanly — keep `CANONICAL_ID_TO_NAME: dict[int, str]` in `tracking/types.py` so `tracking/` has zero dependency on `eval/`!)
- Produces:
  - `tracking.types.Detection(xyxy: np.ndarray, conf: np.ndarray, cls_id: np.ndarray)`, `TrackState`, `ClosedTrackEvent`, `FramePacket`, `CANONICAL_ID_TO_NAME`
  - `tracking.sct.base.BaseTracker` (`update(detections, frame_id, ts_ms) -> tuple[list[TrackState], list[ClosedTrackEvent]]`, `flush_closed() -> list[ClosedTrackEvent]`, `reset() -> None`)
  - `tracking.sct.bytetrack_adapter.VanillaByteTrackAdapter(conf_low=0.15, track_activation_threshold=0.55, high_conf_det_threshold=0.55, minimum_iou_threshold=0.20, lost_track_buffer=60, frame_rate=30.0, minimum_consecutive_frames=3)`

- [ ] **Step 1: Write failing tests in `tests/unit/test_bytetrack_adapter.py`**

```python
import numpy as np
from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter
from tracking.types import Detection

def _empty_det() -> Detection:
    return Detection(xyxy=np.zeros((0, 4), np.float32), conf=np.zeros((0,), np.float32), cls_id=np.zeros((0,), np.int32))

def test_bytetrack_filters_negative_one_isolates_classes_and_emits_closed_on_zero_dets():
    adapter = VanillaByteTrackAdapter(lost_track_buffer=4, frame_rate=30.0, minimum_consecutive_frames=3)
    # 5 frames with overlapping boxes of cls 0 (person) and cls 2 (car) -> independent tracks
    seen_ids = set()
    for f in range(1, 6):
        det = Detection(
            xyxy=np.array([[10 + f, 10, 50 + f, 80], [12 + f, 12, 52 + f, 82]], np.float32),
            conf=np.array([0.85, 0.85], np.float32),
            cls_id=np.array([0, 2], np.int32),
        )
        tracks, closed = adapter.update(det, frame_id=f, ts_ms=f * 33)
        assert all(t.local_id >= 1 for t in tracks)
        assert closed == []
        for t in tracks:
            seen_ids.add((t.cls_id, t.local_id))
    assert len(seen_ids) == 2 and len({lid for _, lid in seen_ids}) == 2

    # Review Focus #2: Feed zero-detection frames until lost_track_buffer expires -> must emit ClosedTrackEvent
    all_closed = []
    for f in range(6, 15):
        tracks, closed = adapter.update(_empty_det(), frame_id=f, ts_ms=f * 33)
        all_closed.extend(closed)
    assert len(all_closed) == 2
    assert all(c.total_frames >= 3 and c.end_ts_ms >= c.start_ts_ms for c in all_closed)
```

- [ ] **Step 2: Run test to verify it fails**
  - Run: `.venv/bin/pytest tests/unit/test_bytetrack_adapter.py -v`
  - Expected: FAIL with `ModuleNotFoundError: No module named 'tracking'`.

- [ ] **Step 3: Implement `tracking/types.py`, `tracking/sct/base.py`, and `tracking/sct/bytetrack_adapter.py`**
  - Maintain one `trackers.ByteTrackTracker` per `cls_id` (`0..5`), pre-filter `conf >= conf_low`, pass `sv.Detections(xyxy=..., confidence=...)` in fixed-rate mode (`timestamp=None`).
  - Filter `result.tracker_id >= 0`, map `(cls_id, internal_id) -> 1-based local_id`, diff `tracker.tracked_objects.tracker_id` across frames to emit `ClosedTrackEvent`, and implement `flush_closed()`.

- [ ] **Step 4: Run test to verify it passes & commit**
  - Run: `.venv/bin/pytest tests/unit/test_bytetrack_adapter.py -v && .venv/bin/ruff check tracking tests/unit/test_bytetrack_adapter.py`
  - Expected: PASS.
  - Commit: `git add tracking tests/unit/test_bytetrack_adapter.py && git commit -m "feat: add tracking core types and per-class VanillaByteTrackAdapter"`

---

### Task 3: VisDrone Mapping, `TrackEval` NumPy 2.x Shim & `VisDroneMot2DBox`

**Files:**
- Create: `eval/__init__.py`, `eval/class_mapping.py`, `eval/trackeval_shim.py`, `eval/visdrone_dataset.py`
- Test: `tests/unit/test_class_mapping.py`, `tests/unit/test_visdrone_eval_ignore.py`

**Interfaces:**
- Consumes: `tracking.types.CANONICAL_ID_TO_NAME`
- Produces:
  - `eval.class_mapping.CLASS_MAP_VERSION`, `COCO_TARGET_CLASSES = [0, 1, 2, 3, 5, 7]`, `coco_to_canonical(coco_id: int) -> int | None`, `convert_visdrone_gt_lines(lines: Iterable[str]) -> list[str]`
  - `eval.trackeval_shim.import_trackeval() -> tuple[Any, Any]` (returns `(trackeval, MotChallenge2DBox)` after patching `np.int`, `np.float`, `np.bool`, `np.object`, `np.str`)
  - `eval.visdrone_dataset.VisDroneMot2DBox` (subclass of `MotChallenge2DBox` supporting `crowd_ignore_filter={7: ['13']}` and Step 3 `IoA > 0.5` pruning)

- [ ] **Step 1: Write failing tests in `tests/unit/test_class_mapping.py` and `tests/unit/test_visdrone_eval_ignore.py`**

```python
import numpy as np
from eval.class_mapping import coco_to_canonical, convert_visdrone_gt_lines
from eval.visdrone_dataset import VisDroneMot2DBox

def test_visdrone_gt_conversion_and_coco_mapping():
    assert coco_to_canonical(7) == 3 and coco_to_canonical(15) is None
    raw = [
        "1,0,100,100,400,200,0,0,0,0",   # ignored_region -> class 13
        "1,0,10,10,20,20,1,7,0,0",       # tricycle (id=0) -> synthetic unique id, score=0, class=8
        "1,0,40,40,20,20,1,11,0,0",      # others (id=0) -> distinct synthetic unique id, score=0, class=8
        "1,5,50,50,30,30,1,4,0,0",       # valid car -> score=1, class=1
    ]
    out = convert_visdrone_gt_lines(raw)
    assert out[0].endswith(",0,13,1")
    assert out[1].split(",")[1] != out[2].split(",")[1]  # unique synthetic IDs!
    assert out[1].endswith(",0,8,1") and out[3] == "1,5,50,50,30,30,1,1,1"

def test_visdrone_dataset_prunes_many_boxes_inside_ignored_region_and_handles_empty_gt(tmp_path):
    gt_dir = tmp_path / "gt" / "seq1" / "gt"
    tr_dir = tmp_path / "tr" / "b0"
    gt_dir.mkdir(parents=True); tr_dir.mkdir(parents=True)
    (tmp_path / "gt" / "seq1" / "seqinfo.ini").write_text("[Sequence]\nname=seq1\nimDir=img1\nframeRate=30\nseqLength=2\nimWidth=1920\nimHeight=1080\nimExt=.jpg\n")
    # Frame 1: 1 valid GT outside + 1 giant ignored_region; Frame 2: empty gt_ids + 1 giant ignored_region (Review Focus #1!)
    (gt_dir / "gt.txt").write_text(
        "1,1,10,10,30,30,1,1,1\n"
        "1,-1,500,500,400,200,0,13,1\n"
        "2,-1,500,500,400,200,0,13,1\n"
    )
    # Tracker predicts 1 TP + 5 small boxes inside ignored_region on frame 1, and 2 small boxes inside ignored_region on frame 2
    preds = ["1,1,10,10,30,30,1,-1,-1,-1"] + [f"1,{10+i},{520+i*40},520,25,20,1,-1,-1,-1" for i in range(5)]
    preds += ["2,20,520,520,25,20,1,-1,-1,-1", "2,21,600,520,25,20,1,-1,-1,-1"]
    (tr_dir / "seq1.txt").write_text("\n".join(preds))

    ds = VisDroneMot2DBox({"SKIP_SPLIT_FOL": True, "GT_FOLDER": str(tmp_path / "gt"), "TRACKERS_FOLDER": str(tmp_path / "tr"),
                          "TRACKERS_TO_EVAL": ["b0"], "TRACKER_SUB_FOLDER": "", "SEQ_INFO": {"seq1": None}, "DO_PREPROC": True})
    data = ds.get_preprocessed_seq_data(ds.get_raw_seq_data("b0", "seq1"), "b0")
    assert len(data["tracker_ids"][0]) == 1  # all 5 inside ignored_region pruned!
    assert len(data["tracker_ids"][1]) == 0  # Review Focus #1: frame 2 empty gt_ids still pruned!
```

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `.venv/bin/pytest tests/unit/test_class_mapping.py tests/unit/test_visdrone_eval_ignore.py -v`
  - Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `eval/class_mapping.py`, `eval/trackeval_shim.py`, and `eval/visdrone_dataset.py`**
  - `eval/visdrone_dataset.py`: override `_load_raw_file` passing `crowd_ignore_filter={7: ['13']}` to `_load_simple_text_file` and override `get_preprocessed_seq_data` adding Step 3 `do_ioa=True` (`IoA > 0.5`) pruning on unmatched tracker dets even when `gt_ids.shape[0] == 0`.
  - Ensure `convert_visdrone_gt_lines` guarantees `id >= 1` for valid rows (`score=1, class=1`) and unique `10_000_000 + row_idx` when `id <= 0` on distractor rows (`score=0, class=8`).

- [ ] **Step 4: Run tests to verify they pass & commit**
  - Run: `.venv/bin/pytest tests/unit/test_class_mapping.py tests/unit/test_visdrone_eval_ignore.py -v && .venv/bin/ruff check eval tests/unit`
  - Expected: PASS.
  - Commit: `git add eval tests/unit/test_class_mapping.py tests/unit/test_visdrone_eval_ignore.py && git commit -m "feat: add VisDrone class mapping, TrackEval NumPy 2 shim, and VisDroneMot2DBox"`

---

### Task 4: Detectors (`BaseDetector`, `UltralyticsDetector`, `CachedDetector`, `ColorBoxDetector`)

**Files:**
- Create: `edge/__init__.py`, `edge/detectors/__init__.py`, `edge/detectors/base.py`, `edge/detectors/ultralytics_detector.py`, `edge/detectors/cached_detector.py`, `edge/detectors/color_box_detector.py`
- Test: `tests/unit/test_cached_detector.py`

**Interfaces:**
- Consumes: `tracking.types.Detection`, `eval.class_mapping.COCO_TARGET_CLASSES`, `coco_to_canonical`, `CLASS_MAP_VERSION`
- Produces:
  - `edge.detectors.base.BaseDetector` (`warmup() -> None`, `predict_batch(frames: Sequence[np.ndarray]) -> list[Detection]`)
  - `edge.detectors.ultralytics_detector.UltralyticsDetector(model_path="models/yolo11s.pt", imgsz=640, conf_floor=0.10, iou=0.70, max_det=500, agnostic_nms=True, device="cuda:0", use_half=True)` + `.cache_key() -> str` + `.cache_metadata() -> dict`
  - `edge.detectors.cached_detector.CachedDetector(cache_dir: Path, cache_key: str, expected_meta: dict | None = None)` with `save_sequence(seq_name, detections, metadata)` and `load_sequence(seq_name) -> list[Detection]` (using `allow_pickle=False` flat arrays!)
  - `edge.detectors.color_box_detector.ColorBoxDetector` (HSV bright-box contour detector outputting `cls_id=2`, `conf=0.90`)

- [ ] **Step 1: Write failing tests in `tests/unit/test_cached_detector.py`**

```python
import cv2, numpy as np, pytest
from edge.detectors.cached_detector import CachedDetector, compute_cache_key
from edge.detectors.color_box_detector import ColorBoxDetector
from tracking.types import Detection

def test_cached_detector_roundtrip_no_pickle_and_key_invalidation(tmp_path):
    meta = {"model_name": "yolo11s.pt", "weights_sha256_prefix": "abc", "ultralytics_version": "8.4.0",
            "imgsz": 640, "conf_floor": 0.10, "iou": 0.70, "max_det": 500, "agnostic_nms": True, "half": True, "class_map_version": "v1"}
    key = compute_cache_key(meta)
    assert key != compute_cache_key({**meta, "agnostic_nms": False})

    dets = [
        Detection(xyxy=np.array([[1, 2, 30, 40]], np.float32), conf=np.array([0.8], np.float32), cls_id=np.array([2], np.int32)),
        Detection(xyxy=np.zeros((0, 4), np.float32), conf=np.zeros((0,), np.float32), cls_id=np.zeros((0,), np.int32)),
    ]
    cd = CachedDetector(cache_dir=tmp_path, cache_key=key, expected_meta=meta)
    cd.save_sequence("seq1", dets, meta)
    loaded = cd.load_sequence("seq1")
    assert len(loaded) == 2 and np.allclose(loaded[0].xyxy, dets[0].xyxy) and len(loaded[1].xyxy) == 0

    with pytest.raises(ValueError):
        CachedDetector(cache_dir=tmp_path, cache_key=key, expected_meta={**meta, "iou": 0.5}).load_sequence("seq1")

def test_color_box_detector_detects_bright_moving_box():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 60), (100, 120), (0, 255, 0), -1)
    dets = ColorBoxDetector().predict_batch([img])
    assert len(dets) == 1 and len(dets[0].xyxy) == 1 and dets[0].cls_id[0] == 2
```

- [ ] **Step 2: Run test to verify it fails**
  - Run: `.venv/bin/pytest tests/unit/test_cached_detector.py -v`
  - Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `edge/detectors/*.py`**
  - `UltralyticsDetector`: call `model.predict(..., classes=COCO_TARGET_CLASSES, iou=iou, max_det=max_det, agnostic_nms=agnostic_nms, half=(use_half and device.startswith("cuda")))`; never call `.track()`.
  - `CachedDetector`: store flat arrays `offsets`, `xyxy`, `conf`, `cls_id`, `meta_json` (`np.frombuffer(json.dumps(...).encode(), dtype=np.uint8)` so `np.load(..., allow_pickle=False)` works cleanly).

- [ ] **Step 4: Run test to verify it passes & commit**
  - Run: `.venv/bin/pytest tests/unit/test_cached_detector.py -v && .venv/bin/ruff check edge/detectors tests/unit/test_cached_detector.py`
  - Expected: PASS.
  - Commit: `git add edge tests/unit/test_cached_detector.py && git commit -m "feat: add BaseDetector, UltralyticsDetector, CachedDetector, and ColorBoxDetector"`

---

### Task 5: Frame Sources (`ImageSequenceSource` & Thread-Safe `RTSPThreadedSource`)

**Files:**
- Create: `edge/ingest.py`
- Test: `tests/unit/test_ingest.py`

**Interfaces:**
- Consumes: `tracking.types.FramePacket`, `common.errors.ErrorCode`, `common.logging.get_logger`
- Produces: `edge.ingest.FrameSource` (abstract), `ImageSequenceSource(seq_dir: Path, cam_id: str)`, `RTSPThreadedSource(cam_id: str, rtsp_url: str, read_timeout_ms: int = 5000, logger=None)` (`read()` pops/clears `latest_frame` returning `FramePacket | None`, `close()` sets `stop_event` and joins cleanly)

- [ ] **Step 1: Write failing tests in `tests/unit/test_ingest.py`**

```python
import cv2, numpy as np
from edge.ingest import ImageSequenceSource, RTSPThreadedSource

def test_image_sequence_source_handles_7digit_names_and_1based_frames(tmp_path):
    seq = tmp_path / "uav001"
    (seq / "img1").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text("[Sequence]\nname=uav001\nimDir=img1\nframeRate=30\nseqLength=2\nimWidth=64\nimHeight=48\nimExt=.jpg\n")
    for idx in (1, 2):
        cv2.imwrite(str(seq / "img1" / f"{idx:07d}.jpg"), np.zeros((48, 64, 3), np.uint8))
    with ImageSequenceSource(seq, cam_id="uav001") as src:
        pkts = [src.read(), src.read(), src.read()]
    assert pkts[0].frame_id == 1 and pkts[1].frame_id == 2 and pkts[2] is None and pkts[0].ts_ms == 0

def test_rtsp_source_pop_and_clean_close_on_unreachable_url():
    # Fast timeout verifies stop_event interrupts backoff and close() does not hang or segfault
    src = RTSPThreadedSource("cam_01", "rtsp://127.0.0.1:59999/dead", read_timeout_ms=300)
    src.open()
    assert src.read() is None
    src.close()
```

- [ ] **Step 2: Run test to verify it fails**
  - Run: `.venv/bin/pytest tests/unit/test_ingest.py -v`
  - Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `edge/ingest.py`**
  - Set `os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")` at module import (never inside capture thread).
  - Inside `RTSPThreadedSource` capture thread: create `cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, read_timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout_ms])`; release `cap` ONLY in thread `finally:`; clear `latest_frame` on disconnect/timeout; `read()` atomically pops `latest_frame` (`None` if not refreshed); use `stop_event.wait(backoff)` (`1s..30s`).

- [ ] **Step 4: Run test to verify it passes & commit**
  - Run: `.venv/bin/pytest tests/unit/test_ingest.py -v && .venv/bin/ruff check edge/ingest.py tests/unit/test_ingest.py`
  - Expected: PASS in `< 3s`.
  - Commit: `git add edge/ingest.py tests/unit/test_ingest.py && git commit -m "feat: add ImageSequenceSource and thread-safe RTSPThreadedSource"`

---

### Task 6: Central Server (`TrackStore`, Ordered `NATS` Consumer, `FastAPI` App)

**Files:**
- Create: `central/__init__.py`, `central/store.py`, `central/consumer.py`, `central/api.py`
- Test: `tests/unit/test_api_and_store.py`

**Interfaces:**
- Consumes: `common.schemas.*`, `common.errors.*`, `common.logging.get_logger`
- Produces:
  - `central.store.TrackStore(track_ttl_ms: int = 60_000, clock_ms: Callable[[], int] = ...)` with `apply_update(ev)`, `apply_closed(ev)`, `record_heartbeat(ev, recv_ts_ms)`, `evict_expired()`, `query_tracks(status="active", cls=None, since_ms=None) -> list[GlobalTrackItem]`, `build_ws_snapshot() -> LiveMapSnapshot`
  - `central.consumer.CentralNATSConsumer` (single ordered consumer `DeliverPolicy.NEW` dispatching on `event_type`, catching invalid JSON with `CV_BUS_003`)
  - `central.api.create_app(nats_url="nats://localhost:4222", stream_name="MTMC", subject_prefix="mtmc", track_ttl_ms=60_000, cleanup_interval_sec=5.0, enable_nats=True) -> FastAPI` (and module-level `app = create_app()` for `uvicorn central.api:app`)

- [ ] **Step 1: Write failing tests in `tests/unit/test_api_and_store.py`**

```python
from fastapi.testclient import TestClient
from central.api import create_app
from central.store import TrackStore
from common.schemas import EdgeHeartbeatEvent, TrackletClosedEvent, TrackletUpdateEvent

def test_tombstone_blocks_late_update_and_heartbeat_dispatched():
    store = TrackStore(track_ttl_ms=5000, clock_ms=lambda: 2000)
    u1 = TrackletUpdateEvent(cam_id="cam_01", edge_node_id="e1", frame_id=1, ts_ms=1000, fps=15.0,
                             objects=[{"local_id": 7, "cls_id": 2, "cls_name": "car", "conf": 0.9,
                                       "bbox_xywh": [0, 0, 10, 10], "foot_xy": [5, 10]}])
    store.apply_update(u1)
    assert len(store.query_tracks()) == 1
    store.apply_closed(TrackletClosedEvent(cam_id="cam_01", local_id=7, start_ts_ms=500, end_ts_ms=1200, total_frames=10))
    assert len(store.query_tracks()) == 0
    # Review Focus #3: stale update ts_ms <= end_ts_ms must NOT resurrect track
    store.apply_update(u1)
    assert len(store.query_tracks()) == 0
    # Review Focus #4: heartbeat recorded & clock skew detected
    skew_ms = store.record_heartbeat(EdgeHeartbeatEvent(edge_node_id="e1", cam_ids=["cam_01"], ts_ms=1000, fps=15.0, vram_mb=400.0), recv_ts_ms=2000)
    assert skew_ms == 1000

def test_api_health_503_tracks_world_path_and_400_error_envelope():
    app = create_app(enable_nats=False)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 503 and r_health.json()["status"] == "degraded"
        # Review Focus #5: invalid query param returns 400 CV_API_001 envelope, NOT 422
        r_bad = client.get("/api/v1/tracks/global?since_ms=abc")
        assert r_bad.status_code == 400 and r_bad.json()["error"]["code"] == "CV_API_001"
        r_bad_status = client.get("/api/v1/tracks/global?status=unknown")
        assert r_bad_status.status_code == 400 and r_bad_status.json()["error"]["code"] == "CV_API_001"
        r_ok = client.get("/api/v1/tracks/global")
        assert r_ok.status_code == 200 and "tracks" in r_ok.json()
```

- [ ] **Step 2: Run test to verify it fails**
  - Run: `.venv/bin/pytest tests/unit/test_api_and_store.py -v`
  - Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `central/store.py`, `central/consumer.py`, and `central/api.py`**
  - `TrackStore`: maintain `active_tracks` and `closed_tombstones` (both TTL-evicted); `world_path` populated from `world_xy or foot_xy`; `coord_space = "pixel"`.
  - `CentralNATSConsumer`: idempotent `ensure_stream` checking `js.stream_info(stream_name)`; single `js.subscribe(f"{subject_prefix}.>", stream=stream_name, ordered_consumer=True, deliver_policy=DeliverPolicy.NEW)`; dispatch `"tracklet.update"`, `"tracklet.closed"`, `"edge.heartbeat"`, and catch JSON/Validation errors with `CV_BUS_003`.
  - `central/api.py`: isolated `CollectorRegistry()` (`Histogram` `central_match_latency_ms`, `Gauge` `active_global_tracks`, `Counter` `nats_messages_consumed_total`); `RequestValidationError` & `AppError` exception handlers emitting `docs/09` envelope; `GET /health` (`200`/`503`), `GET /metrics`, `GET /api/v1/tracks/global`, `WS /ws/live-map` (`5 Hz`).

- [ ] **Step 4: Run test to verify it passes & commit**
  - Run: `.venv/bin/pytest tests/unit/test_api_and_store.py -v && .venv/bin/ruff check central tests/unit/test_api_and_store.py`
  - Expected: PASS.
  - Commit: `git add central tests/unit/test_api_and_store.py && git commit -m "feat: add Central TrackStore with tombstones, NATS ordered consumer, and FastAPI server"`

---

### Task 7: Edge Publisher, Native WSL2 Worker, Docker CPU Infra & Walking Skeleton Integration Test

**Files:**
- Create: `edge/publisher.py`, `edge/main.py`, `ops/docker-compose.yml`, `ops/mediamtx.yml`, `ops/stream_demo.sh`, `configs/edge/walking_skeleton_2cam.yaml`, `eval/generate_sample_clips.py`, `tests/unit/test_edge_publisher.py`, `tests/integration/__init__.py`, `tests/integration/test_walking_skeleton.py`

**Interfaces:**
- Consumes: `edge.ingest.RTSPThreadedSource`, `edge.detectors.base.BaseDetector`, `edge.detectors.color_box_detector.ColorBoxDetector`, `edge.detectors.ultralytics_detector.UltralyticsDetector`, `tracking.sct.bytetrack_adapter.VanillaByteTrackAdapter`, `common.schemas.*`, `central.api.create_app`
- Produces:
  - `edge.publisher.EdgeNATSPublisher(nats_url="nats://localhost:4222", stream_name="MTMC", subject_prefix="mtmc")` with `connect()`, `close()`, `stage_update(ev: TrackletUpdateEvent)`, `queue_closed(ev: TrackletClosedEvent)` (strips `ev.local_id` from staged `latest_update[ev.cam_id]`), `queue_heartbeat(ev: EdgeHeartbeatEvent)`, `flush_updates()`, `pending_critical_count`
  - `edge.main.EdgeWorker` (1 dedicated CUDA thread via `ThreadPoolExecutor(max_workers=1)`, isolated `CollectorRegistry`, `metrics_port: int | None`)
  - `eval/generate_sample_clips.py` (`generate_colored_box_clip(out_path, width=320, height=240, fps=15, duration_sec=4.0, color_bgr=(0, 255, 0))`)

- [ ] **Step 1: Write failing tests in `tests/unit/test_edge_publisher.py` and `tests/integration/test_walking_skeleton.py`**
  - Unit test in `tests/unit/test_edge_publisher.py`: verify staging a `TrackletUpdateEvent` with `local_id=5` then calling `queue_closed(TrackletClosedEvent(..., local_id=5))` removes `local_id=5` from the unsent coalesced slot (Review Focus #3), and verify disconnected publish routes critical events into `deque(maxlen=200)` without losing them to 5 Hz updates.
  - Integration test in `tests/integration/test_walking_skeleton.py`: check TCP `:8554` & NATS `:4222` (skip cleanly only if infra wasn't started, or assert clearly in DoD run); generate 2 synthetic colored-box MP4s via `generate_sample_clips.py`; spawn 2 `ffmpeg` TCP RTSP streams in `try/finally`; run `EdgeWorker` (`ColorBoxDetector`, `metrics_port=None`, `read_timeout_ms=1500`) + `Central` `uvicorn.Server` on ephemeral port (`track_ttl_ms=2000`, `cleanup_interval_sec=0.5`); assert via `httpx` + `websockets.connect`: `GET /health` `200`, `GET /api/v1/tracks/global` returns `world_path` for both `cam_01` and `cam_02`, `WS /ws/live-map` receives `trail`; kill `ffmpeg` and assert tracks evict within `4s`. Include optional `@pytest.mark.gpu` smoke test for `UltralyticsDetector.predict_batch()`.

- [ ] **Step 2: Run unit test to verify it fails**
  - Run: `.venv/bin/pytest tests/unit/test_edge_publisher.py -v`
  - Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `edge/publisher.py`, `edge/main.py`, `eval/generate_sample_clips.py`, `ops/*`, and `configs/edge/walking_skeleton_2cam.yaml`**
  - `ops/docker-compose.yml`: CPU-only (`mediamtx:1.12.2`, `nats:2-alpine -js -m 8222`, `qdrant:v1.13.4` under `profiles: ["mtmc"]`, log rotation `max-size: "50m"`, `max-file: "3"`).
  - `ops/mediamtx.yml`: `rtsp: yes`, `rtspAddress: :8554`, `rtspTransports: [tcp]`, `rtmp/hls/webrtc/srt: no`, `paths: { cam_01: {}, cam_02: {} }`.
  - `EdgeWorker`: `ThreadPoolExecutor(max_workers=1)` for CUDA/detector/tracker; `pynvml` per-PID VRAM with `torch.cuda.memory_reserved()` fallback; clean `metrics_server.shutdown(); server_close()` on stop.

- [ ] **Step 4: Bring up CPU Docker infra, run unit & integration tests & commit**
  - Run: `docker compose -f ops/docker-compose.yml up -d mediamtx nats`
  - Run: `.venv/bin/pytest tests/unit/test_edge_publisher.py tests/integration/test_walking_skeleton.py -v && .venv/bin/ruff check .`
  - Expected: PASS (`cam_01` & `cam_02` tracked end-to-end and evicted cleanly).
  - Commit: `git add edge ops configs eval/generate_sample_clips.py tests/ && git commit -m "feat: add EdgeWorker, NATS publisher, MediaMTX/NATS infra, and walking skeleton test"`

---

### Task 8: VisDrone Dataset Prep & `B0` Evaluation Runner

**Files:**
- Create: `eval/prepare_datasets.py`, `eval/run_sct_eval.py`, `configs/datasets/visdrone_mot_val.yaml`, `configs/trackers/b0_bytetrack_visdrone.yaml`
- Test: `tests/unit/test_prepare_and_eval_runner.py`

**Interfaces:**
- Consumes: `eval.class_mapping`, `eval.trackeval_shim`, `eval.visdrone_dataset.VisDroneMot2DBox`, `edge.ingest.ImageSequenceSource`, `edge.detectors.ultralytics_detector.UltralyticsDetector`, `edge.detectors.cached_detector.CachedDetector`, `tracking.sct.bytetrack_adapter.VanillaByteTrackAdapter`
- Produces:
  - CLI `eval.prepare_datasets` (`--source-dir`, `--source-zip`, `--download`, `--out-dir`) creating `data/prepared/visdrone_mot/val/<seq>/{img1,gt/gt.txt,seqinfo.ini}`
  - CLI `eval.run_sct_eval` (`--config configs/trackers/b0_bytetrack_visdrone.yaml`) returning dict metrics + writing `eval/results/B0_visdrone_val_<ts>.json`

- [ ] **Step 1: Write failing test in `tests/unit/test_prepare_and_eval_runner.py`**
  - Construct a tiny synthetic raw VisDrone folder (1 sequence, 5 frames `0000001.jpg..0000005.jpg`, `annotations/seq_a.txt` with valid cars + 1 `ignored_region`), run `prepare_visdrone_mot(raw_dir, out_dir)` and `run_sct_eval` with a fake `BaseDetector`, assert `seqinfo.ini` reads exact image dimensions, `eval/cache/` `.npz` is written and reused on second run, and result JSON contains `git_sha`, `config_hash`, `eval_scope`, and `COMBINED_SEQ` (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `Frag`, `effective_fps`).

- [ ] **Step 2: Run test to verify it fails**
  - Run: `.venv/bin/pytest tests/unit/test_prepare_and_eval_runner.py -v`
  - Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `eval/prepare_datasets.py`, `eval/run_sct_eval.py`, and configs**
  - `TrackEval` config: `USE_PARALLEL=False`, `PLOT_CURVES=False`, `SKIP_SPLIT_FOL=True`, `TRACKER_SUB_FOLDER=""`, `DO_PREPROC=True`, `SEQ_INFO={seq: None for seq in seqs}`.

- [ ] **Step 4: Run test to verify it passes & commit**
  - Run: `.venv/bin/pytest tests/unit/test_prepare_and_eval_runner.py -v && .venv/bin/ruff check eval configs tests/`
  - Expected: PASS.
  - Commit: `git add eval configs tests/unit/test_prepare_and_eval_runner.py && git commit -m "feat: add VisDrone dataset preparation and B0 TrackEval benchmark runner"`

---

### Task 9: Execute Real `VisDrone2019-MOT-val` `B0` Baseline, Update `STATUS.md` & Final Verification

**Files:**
- Modify: `STATUS.md`

- [ ] **Step 1: Download & prepare `VisDrone2019-MOT-val`**
  - Run: `.venv/bin/python -m eval.prepare_datasets --download --config configs/datasets/visdrone_mot_val.yaml` *(or `--source-zip <local_zip>` if downloaded manually)*.
  - Verify `data/prepared/visdrone_mot/val/` contains all 7 sequences with valid `img1/`, `gt/gt.txt`, `seqinfo.ini`.

- [ ] **Step 2: Run Baseline `B0` on `RTX 5060` & generate cache + results JSON**
  - Run: `.venv/bin/python -m eval.run_sct_eval --config configs/trackers/b0_bytetrack_visdrone.yaml`
  - Verify detection cache created in `eval/cache/` (gitignored) and `eval/results/B0_visdrone_val_*.json` contains real `HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS`.
  - Run it a second time to verify `CachedDetector` cache-hit path produces identical `HOTA`/`IDF1`/`MOTA`/`IDSW`.

- [ ] **Step 3: Update `STATUS.md` with exact measured `B0` numbers & scope note**
  - Fill row `B0` in `STATUS.md` Table 1 with measured numbers from `eval/results/B0_visdrone_val_*.json`, mark `M1` status `DONE`, and add note: `6 mapped VisDrone classes, IoA>0.5 ignore-masked, Synthehicle deferred to M3`.

- [ ] **Step 4: Run full Milestone M1 verification suite**
  - Run:
    - `.venv/bin/pytest tests/unit -v`
    - `docker compose -f ops/docker-compose.yml up -d mediamtx nats && .venv/bin/pytest tests/integration/test_walking_skeleton.py -v`
    - `.venv/bin/ruff check .`
    - `git status --short` (confirm `eval/cache/`, `eval/results/`, `eval/tmp/`, `data/`, `models/` are NOT untracked!)
  - Expected: 100% PASS, clean `ruff`, clean `git status`.

- [ ] **Step 5: Commit `STATUS.md` & verify clean repository**
  - Commit: `git add STATUS.md && git commit -m "docs(M1): record measured VisDrone-MOT B0 baseline metrics in STATUS.md"`
