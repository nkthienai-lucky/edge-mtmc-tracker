# Milestone M4: Edge TensorRT Optimization & 4-Stream Batched Simulation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compile TensorRT `10.16` `FP16` and `INT8` PTQ engines directly on RTX 5060 `sm_120`, add `TrtDetector` / `TrtReIDEmbedder` / `FFmpegNVDEC` ingest / GPU preprocess / Docker CPU `Central`, benchmark Tables 3 & 4 in `STATUS.md`, and pass a live 4-stream 15-minute soak test.

**Architecture:** One shared CUDA 12.8-compatible TensorRT `10.x` runtime (`common/trt_runtime.py`) backs both `TrtDetector` and `TrtReIDEmbedder` using PyTorch CUDA tensors (`execute_async_v3`). `FFmpegNVDECRTSPSource` feeds `EdgeWorker` over RTSP (`C01..C04` matching `Synthehicle Town01-O-day`), publishing to Docker CPU `MediaMTX + NATS + Qdrant + Central FastAPI`, while `eval/bench_edge.py` measures precision gates, stage timings, and live soak stability.

**Tech Stack:** Python `3.12.16` (`uv`), `tensorrt-cu12>=10.8.0,<11` (`10.16.1.11`), `onnxslim>=0.1.50`, `torch 2.11+cu128`, `onnxruntime-gpu<1.27.0`, `ffmpeg 8.0.1`, Docker (`MediaMTX`, `NATS JetStream`, `Qdrant`, `FastAPI`, `Prometheus`).

**Spec:** [2026-12-08-m4-edge-trt-4stream-sim-design.md](../specs/2026-12-08-m4-edge-trt-4stream-sim-design.md)

---

## Global Constraints

- Pin `"tensorrt-cu12>=10.8.0,<11"` and `"onnxslim>=0.1.50"` in `pyproject.toml`; **never** install `tensorrt-cu13` or bump `onnxruntime-gpu >= 1.27.0` or `torch` off `cu128`.
- **TensorRT 10 API only:** call `builder.create_network(0)`, `config.add_optimization_profile(profile)`, `context.set_input_shape(...)`, `context.get_tensor_shape(...)`, `context.set_tensor_address(...)`, `context.execute_async_v3(...)`; **never** use `EXPLICIT_BATCH`, `set_calibration_profile`, `execute_v2`, or `get_binding_shape`.
- Zero eager top-level `tensorrt`, `torch`, `torchvision`, or `cv2` imports in `common/__init__.py`, `common/schemas.py`, `edge/detectors/__init__.py`, or `tracking/reid/`.
- Never commit `.engine`, `.calib`, `*.meta.json`, or `eval/results/*.json`; `.gitignore` must exclude `*.calib`, `models/*.meta.json`, and `*.engine.meta.json`.
- Keep all `173` existing unit tests and `3` integration tests green (preserve `read_process_vram_mb()`, `cam_01..02` M1/M2 skeleton, `create_app()` defaults `2.5 / 4.5 / 0.45`, and `HealthResponse.central_rss_mb: float | None = None`).
- Gate hardware Peak VRAM on `total_gpu_used_mb < 6,656 MiB` (`< 6.5 GiB`) via `read_gpu_device_vram_mb()`.

## Review Focus

1. Corrupted `.engine` or mismatched `sm_capability` / major `trt_version` in sidecar `.meta.json` -> fails closed with `AppError(CV_MODEL_002)` / `AppError(CV_MODEL_001)` in `TrtEngineRunner` (`Task 1`).
2. `TrtDetector.predict_batch()` receiving batch larger than `max_batch` (e.g., 6 frames into `max_batch=4`), zero anchors `> conf_floor`, or `NaN/Inf` tensors -> chunks cleanly without overflow, returns `empty_detection()`, and drops non-finite boxes logging `CV_MODEL_005` (`Task 2`).
3. Stalled RTSP stream, noisy `ffmpeg stderr` (>64 KiB), geometry change across reconnect, or unsupported `mp4v` codec -> uses `-timeout <us>` (not `-rw_timeout`), drains `stderr` in daemon thread, enforces `-vf scale` + `CV_INGEST_004` + `fallback_to_opencv` (`Task 3`).
4. Docker `central-mtmc` empty string `""` vs invalid `TOPOLOGY_PATH` and `> 10 ms` keyframe latency -> treats `""` as `None`, fails closed `CV_MTMC_004` on invalid path, and resolves `P95 <= 50 ms` accurately via `mtmc_keyframe_process_duration_seconds` without `update` dilution (`Task 4`).
5. `INT8` PTQ regression `HOTA(FP32) - HOTA(INT8) > 1.5%` -> logs `CV_MODEL_004`, blocks promotion (`fallback FP16`), exits with status `2` under `--strict-gate` (`Task 6`).

---

### Task 1: Dependencies, `common/trt_runtime.py` & `ops/export_trt.py`

**Files:**
- Modify: `pyproject.toml:8-35`, `uv.lock`, `.gitignore:40-55`, `common/__init__.py` (optional if exports added — keep empty/lazy)
- Create: `common/trt_runtime.py`, `ops/export_trt.py`
- Test: `tests/unit/test_trt_runtime_and_export.py`

**Interfaces:**
- Consumes: `common/errors.py` (`AppError`, `ErrorCode`), `edge/detectors/ultralytics_detector.py` (`YOLO` weights), `models/resnet34_veri776.onnx`
- Produces:
  - `TrtEngineMeta` dataclass (`schema_version`, `model_role`, `precision`, `trt_version`, `sm_capability`, `onnx_sha256`, `engine_sha256`, `input_name`, `output_names`, `input_shapes`, `preprocess`) in `common/trt_runtime.py`
  - `TrtEngineRunner(engine_path: Path | str, *, device: str = "cuda:0")` with properties `meta: TrtEngineMeta`, `input_name: str`, `input_dtype`, `max_batch_size: int`, `warmup()`, `infer(input_tensor) -> dict[str, Any]`
  - `read_gpu_device_vram_mb(device_index: int = 0) -> float` in `common/trt_runtime.py`
  - `export_yolo_onnx(...)`, `EntropyCalibrator2`, `select_head_fp16_layers(network, pattern)`, `build_trt_engine(...)`, and CLI `python -m ops.export_trt` in `ops/export_trt.py`

- [ ] **Step 1: Add unit tests for `TrtEngineRunner` meta/error gates, dtype map, lazy import & `ops/export_trt.py` calibrator/head-regex**

In `tests/unit/test_trt_runtime_and_export.py`:
- `test_common_trt_runtime_lazy_imports()`: subprocess Python `-c "import sys, common, common.schemas, common.trt_runtime; ..."` asserts `"tensorrt"`, `"torch"`, `"cv2"` are absent from `sys.modules`.
- `test_trt_runner_validates_meta_checksum_and_sm_version(tmp_path)`: verifies missing `.engine`/`.meta.json` or bad `engine_sha256` raises `AppError` with `ErrorCode.CV_MODEL_002`, and mismatched `sm_capability` (`"8.9"` vs mocked `(12, 0)`) or major `trt_version` raises `ErrorCode.CV_MODEL_001`.
- `test_trt_runner_execution_sequence_with_fake_trt(tmp_path, monkeypatch)`: mocks TRT `Runtime`/`Engine`/`ExecutionContext` and CUDA tensor dtype conversion, asserts `set_input_shape`, `get_tensor_shape`, `set_tensor_address`, `execute_async_v3`, explicit dtype conversion (no `trt.nptype()` into `torch.empty`), and singleton logger lifetime.
- `test_export_trt_calib_discovery_head_regex_and_cli(tmp_path)`: asserts deterministic calibration image sampling caps at `500`, `/model.23` regex `r".*/model\.23/((?!.*/conv/).*/Conv(Transpose)?$|dfl/(Softmax|conv/Conv)|Sigmoid$)"` paired with `layer.type` filter skips integer `SHAPE`/`GATHER`/`SLICE`/`CONCATENATION`/`SHUFFLE` nodes, and raises `ValueError` if `0` layers match when `mixed_precision_head_fp16=True`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_trt_runtime_and_export.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'common.trt_runtime'`).

- [ ] **Step 3: Pin deps in `pyproject.toml`, run `uv sync`, update `.gitignore`, implement `common/trt_runtime.py` and `ops/export_trt.py`**

- Edit `pyproject.toml`: add `"tensorrt-cu12>=10.8.0,<11"` and `"onnxslim>=0.1.50"`, then run `uv sync` and verify `import tensorrt as trt; print(trt.__version__)` and `import onnxruntime as ort; assert ort.__version__ < "1.27.0"` + `torch.cuda.is_available()`.
- Edit `.gitignore`: add `*.calib`, `models/*.meta.json`, `*.engine.meta.json`.
- Implement `common/trt_runtime.py`: lazy `tensorrt`/`torch` imports, process-singleton `_TRT_LOGGER`, SHA-256 verification, `read_gpu_device_vram_mb()`, explicit `_trt_dtype_to_torch()`, contiguous slice allocation, and `CV_MODEL_001/002/003` mapping.
- Implement `ops/export_trt.py`: `builder.create_network(0)`, `config.add_optimization_profile(profile)` (never `set_calibration_profile`), batch-only `torch.onnx.export` for YOLO11s writing strictly to `--onnx-out`, `onnxslim.slim` with safe fallback, `EntropyCalibrator2` + `/model.23` `layer.type`-guarded head FP16 constraints, `bytes(serialized)` before atomic `.engine` + `.meta.json` write, and Re-ID `FP16` (`1..32`).

- [ ] **Step 4: Run targeted tests + ruff**

Run: `.venv/bin/pytest tests/unit/test_trt_runtime_and_export.py -v && .venv/bin/ruff check pyproject.toml common/trt_runtime.py ops/export_trt.py tests/unit/test_trt_runtime_and_export.py`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock .gitignore common/trt_runtime.py ops/export_trt.py tests/unit/test_trt_runtime_and_export.py
git commit -m "feat(trt): add tensorrt-cu12 runtime helper and ONNX/FP16/INT8 export CLI"
```

---

### Task 2: `TrtDetector`, `TrtReIDEmbedder` & Eval `"trt"` Wiring

**Files:**
- Create: `edge/detectors/trt_detector.py`, `tests/unit/test_trt_detector_and_reid.py`
- Modify: `edge/detectors/__init__.py:1-29`, `tracking/reid/embedder.py:18-35,629-689`, `tracking/reid/__init__.py:1-86`, `eval/run_sct_eval.py:82-115`, `eval/run_mtmc_eval.py:188-219`, `tests/unit/test_reid_embedder_and_cache.py:413-458`

**Interfaces:**
- Consumes: `TrtEngineRunner` (`common/trt_runtime.py`), `BaseDetector`, `eval/class_mapping.py` (`COCO_TARGET_CLASSES`, `coco_to_canonical`), `BaseReIDEmbedder`, `normalize_and_validate_embeddings` (`tracking/reid/embedder.py`)
- Produces:
  - `TrtDetector(model_path: str | Path | None = None, *, engine_path: str | Path | None = None, imgsz: int = 640, conf_floor: float = 0.10, iou: float = 0.70, max_det: int = 500, agnostic_nms: bool = True, device: str = "cuda:0", preprocess_mode: Literal["cpu", "gpu"] = "cpu", runner: TrtEngineRunner | None = None)` with `cache_metadata()`, `cache_key()`, `warmup()`, `predict_batch()`
  - `TrtReIDEmbedder(model_path: str | Path | None = None, *, engine_path: str | Path | None = None, embedding_dim: int = 512, input_size_hw: tuple[int, int] = (256, 256), max_batch_size: int = 32, device: str = "cuda:0", preprocess_mode: Literal["cpu", "gpu"] = "cpu", to_rgb: bool = True, mean: tuple[float, float, float] = ..., std: tuple[float, float, float] = ..., runner: TrtEngineRunner | None = None)` with `cache_metadata()`
  - `create_reid_embedder(cfg)` accepting `backend="trt"` / `.engine` and `_TRT_FACTORY_KEYS`
  - `detector.type: "trt"` support in `_resolve_detector` of `eval/run_sct_eval.py` and `eval/run_mtmc_eval.py`

- [ ] **Step 1: Write failing tests in `tests/unit/test_trt_detector_and_reid.py` and extend lazy-import check in `test_reid_embedder_and_cache.py`**

Include tests for:
- `edge.detectors` and `tracking.reid` lazy import isolation (`"tensorrt"`, `"torch"`, `"torchvision"` absent on package import).
- `TrtDetector` decoding `(B, 84, N)` synthetic logits: strict `> conf_floor`, `COCO_TARGET_CLASSES -> 0..5` mapping, `float32` NMS (`agnostic_nms=True` and `False`), `scale_boxes` math on odd image size `(1904, 1071)`, automatic chunking for `len(frames) == 6 > max_batch == 4`, empty `predict_batch([])`, zero surviving anchors -> `empty_detection()`, `NaN/Inf` box drop logging `CV_MODEL_005`, `model_path` vs mismatched `engine_path` `ValueError`, `imgsz % 32 != 0` `ValueError`.
- `TrtReIDEmbedder`: heterogeneous crop shapes under `"cpu"` and `"gpu"` (mocked CUDA if needed / real CUDA when available), `to_rgb=False` BGR parity, micro-batching `> max_batch_size`, `CV_MTMC_001` norm-zero rejection, `cache_metadata()` returning `reid_model_hash` = `engine_sha256`, and `create_reid_embedder({"model_path": "x.engine", "preprocess_mode": "gpu"})`.
- `_resolve_detector` in `run_sct_eval.py` & `run_mtmc_eval.py` instantiating `TrtDetector` when `detector.type == "trt"`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_trt_detector_and_reid.py tests/unit/test_reid_embedder_and_cache.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'edge.detectors.trt_detector'`).

- [ ] **Step 3: Implement `TrtDetector`, `TrtReIDEmbedder`, `__init__` lazy exports, and `eval/` `_resolve_detector`**

Follow Spec §3.3 strictly (`float32` NMS, strict `> conf_floor`, pre-NMS cap `30_000`, `imgsz % 32 == 0`, `_TRT_FACTORY_KEYS`).

- [ ] **Step 4: Run targeted tests + ruff**

Run: `.venv/bin/pytest tests/unit/test_trt_detector_and_reid.py tests/unit/test_reid_embedder_and_cache.py -v && .venv/bin/ruff check edge/detectors/ tracking/reid/ eval/run_sct_eval.py eval/run_mtmc_eval.py tests/unit/`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add edge/detectors/trt_detector.py edge/detectors/__init__.py tracking/reid/embedder.py tracking/reid/__init__.py eval/run_sct_eval.py eval/run_mtmc_eval.py tests/unit/test_trt_detector_and_reid.py tests/unit/test_reid_embedder_and_cache.py
git commit -m "feat(trt): add TrtDetector and TrtReIDEmbedder backends with eval wiring"
```

---

### Task 3: `FFmpeg NVDEC` Ingest (`edge/ingest.py`) & `EdgeWorker` Config Wiring (`edge/main.py`)

**Files:**
- Modify: `edge/ingest.py:1-547`, `edge/main.py:380-440,529-536,1197-1252`, `tests/unit/test_edge_publisher.py`
- Create: `tests/unit/test_ffmpeg_nvdec_and_bench.py` (Part 1: NVDEC ingest & EdgeWorker wiring tests)

**Interfaces:**
- Consumes: `TrtDetector`, `FrameSource` (`edge/ingest.py`), `ErrorCode` (`CV_INGEST_001/002/004`)
- Produces:
  - `uses_monotonic_ts: bool = True` attribute on both `RTSPThreadedSource` and `FFmpegNVDECRTSPSource`
  - `FFmpegNVDECRTSPSource(cam_id: str, rtsp_url: str, read_timeout_ms: int = 5000, logger: StructuredLogger | None = None, *, fallback_to_opencv: bool = True)` in `edge/ingest.py`
  - `FFmpegNVDECVideoSource(video_path: Path | str, cam_id: str, *, fps_override: float | None = None, seqinfo_path: Path | str | None = None, logger: StructuredLogger | None = None, fallback_to_opencv: bool = True)` in `edge/ingest.py`
  - `EdgeWorker`: supports `worker.decoder_backend` (`"opencv" | "ffmpeg_nvdec"`), `detector.type == "trt"`, `--detector trt`, `getattr(src, "uses_monotonic_ts", False)` in `_event_ts_ms`, preserving `read_process_vram_mb()` untouched

- [ ] **Step 1: Write failing tests in `tests/unit/test_ffmpeg_nvdec_and_bench.py` (Part 1)**

Test via mocked `subprocess.run`/`Popen`:
- `FFmpegNVDECRTSPSource` builds `ffprobe` and `ffmpeg` commands with **`-timeout <us>`** before `-i`, **`-hwaccel cuda`**, **`-vf scale=<W>:<H>`**, sets `uses_monotonic_ts is True`, drains `stderr` in daemon thread (`> 70 KiB` lines without blocking), skips partial/corrupt frames (`CV_INGEST_002`), reconnects on EOF (`CV_INGEST_001`), detects resolution change across reconnect (`CV_INGEST_004`), falls back to OpenCV when NVDEC fails and `fallback_to_opencv=True`, and cleanly terminates subprocess on `close()`.
- `FFmpegNVDECVideoSource` resolves `seqinfo.ini` (with git conflict markers stripped) + `ffprobe` geometry, reads deterministic frames until EOF, and falls back to `VideoFileSource` when `fallback_to_opencv=True` on unsupported codec (`mp4v`).
- `EdgeWorker.from_config` accepts `worker.decoder_backend: ffmpeg_nvdec`, `detector.type: trt`, `--detector trt`, and rejects unknown `decoder_backend`, while `_event_ts_ms()` shifts `FFmpegNVDECRTSPSource` monotonic timestamps by `_mono_to_epoch_ms` and preserves `test_read_process_vram_mb_handles_wsl2_none_used_gpu_memory`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_ffmpeg_nvdec_and_bench.py -v`
Expected: FAIL (`ImportError: cannot import name 'FFmpegNVDECRTSPSource'`).

- [ ] **Step 3: Implement `FFmpegNVDECRTSPSource` & `FFmpegNVDECVideoSource` in `edge/ingest.py` and wire `edge/main.py`**

Ensure `_probe_stream_geometry` & `_start_stderr_drain` helpers are shared cleanly between `FFmpegNVDECRTSPSource` and `FFmpegNVDECVideoSource` (no duplicated subprocess plumbing).

- [ ] **Step 4: Run targeted unit tests + existing `test_edge_publisher.py` & `test_ingest.py` + ruff**

Run: `.venv/bin/pytest tests/unit/test_ffmpeg_nvdec_and_bench.py tests/unit/test_edge_publisher.py tests/unit/test_ingest.py -v && .venv/bin/ruff check edge/`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add edge/ingest.py edge/main.py tests/unit/test_ffmpeg_nvdec_and_bench.py
git commit -m "feat(ingest,edge): add FFmpeg NVDEC frame sources and TRT EdgeWorker config wiring"
```

---

### Task 4: Docker CPU `Central`, Env/Metrics Bootstrap & 4-Stream Ops Config

**Files:**
- Modify: `common/schemas.py:103-111`, `central/api.py:90-265,305-311`, `central/consumer.py:50-120,260-290`, `ops/docker-compose.yml`, `ops/mediamtx.yml`, `ops/stream_demo.sh`, `tests/unit/test_api_and_store.py`, `tests/unit/test_schemas.py`
- Create: `ops/Dockerfile.central`, `ops/prometheus.yml`, `configs/edge/sim_4cam_trt_fp16.yaml`

**Interfaces:**
- Consumes: `TrackStore`, `CentralNATSConsumer`, `CameraTopology`, `SpatioTemporalGraph`, `OnlineMTMCAssociator`
- Produces:
  - `HealthResponse.central_rss_mb: float | None = None` (`common/schemas.py`)
  - `create_app(..., st_d_max_nominal_m: float = 2.5, st_d_max_occluded_m: float = 4.5, mtmc_tau_online: float = 0.45)` + `create_app_from_env() -> FastAPI` (`central/api.py`)
  - `mtmc_keyframe_process_duration_seconds` Histogram (`(0.001..1.0)`s), ms-bucket `central_match_latency_ms` (`(0.5..500.0)`ms), `central_rss_mb` Gauge on `central/api.py` registry
  - Docker `central-mtmc` (`profiles: ["central"]`, `context: ..`, `../data/prepared/synthehicle/Town01-O-day/topology.yaml`, `ST_D_MAX_NOMINAL_M=4.5`, `ST_D_MAX_OCCLUDED_M=6.5`, `MTMC_TAU_ONLINE=0.55`), `qdrant` (`profiles: ["mtmc", "central"]`), `prometheus` (`profiles: ["observability"]`)
  - `ops/stream_demo.sh --cams 4` (`-readrate "${STREAM_READRATE:-3.0}"` replacing `-re` in 4-cam mode; legacy 2-cam mode preserved)

- [ ] **Step 1: Add failing tests in `tests/unit/test_api_and_store.py` & `tests/unit/test_schemas.py`**

Verify:
- `create_app_from_env()` defaults (`4.5 / 6.5 / 0.55`), ignoring empty string `""` for `QDRANT_URL`/`TOPOLOGY_PATH`, failing closed with `CV_MTMC_004` on non-empty nonexistent `TOPOLOGY_PATH`.
- `/metrics` exposes `mtmc_keyframe_process_duration_seconds`, `central_rss_mb`, `active_global_tracks`, and ms-scale buckets (`50.0`, `100.0`) on `central_match_latency_ms`; keyframe histogram increments strictly on `tracklet.keyframe` (not `tracklet.update`).
- `HealthResponse()` stays valid without `central_rss_mb` (`None`), and accepts finite float `central_rss_mb`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_api_and_store.py tests/unit/test_schemas.py -k "env or rss or keyframe_process_duration" -v`
Expected: FAIL (`ImportError` / missing attributes).

- [ ] **Step 3: Implement `common/schemas.py`, `central/api.py`, `central/consumer.py`, `ops/*`, and `configs/edge/sim_4cam_trt_fp16.yaml`**

Follow Spec §3.5 strictly:
- `ops/Dockerfile.central` copies `common/`, `central/`, `tracking/` and installs CPU deps including `scipy` (no `torch`/`tensorrt`/`opencv`).
- Build and smoke-verify the Docker image: `docker compose -f ops/docker-compose.yml --profile central build central-mtmc` and verify `docker run --rm --entrypoint python ops-central-mtmc -c "import central.api, tracking.mtmc.online_associator, scipy; print('ok')"` (and verify `torch`/`tensorrt` NOT installed).
- Syntax-check `bash -n ops/stream_demo.sh` and validate `configs/edge/sim_4cam_trt_fp16.yaml` loads cleanly via YAML.

- [ ] **Step 4: Run targeted tests + ruff**

Run: `.venv/bin/pytest tests/unit/test_api_and_store.py tests/unit/test_schemas.py -v && .venv/bin/ruff check central/ common/`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add common/schemas.py central/api.py central/consumer.py ops/Dockerfile.central ops/docker-compose.yml ops/prometheus.yml ops/mediamtx.yml ops/stream_demo.sh configs/edge/sim_4cam_trt_fp16.yaml tests/unit/test_api_and_store.py tests/unit/test_schemas.py
git commit -m "feat(central,ops): add env-configured Docker central-mtmc, soak metrics, and 4-stream ops"
```

---

### Task 5: Live 4-Stream TensorRT E2E Integration Test

**Files:**
- Create: `tests/integration/test_m4_trt_4stream_e2e.py`

**Interfaces:**
- Consumes: `EdgeWorker` (`edge/main.py`), `TrtDetector`, `TrtReIDEmbedder`, `FFmpegNVDECRTSPSource`, `ops/stream_demo.sh`, `central/api.py` (`create_app`)
- Produces: `@pytest.mark.gpu` integration test `test_m4_trt_4stream_rtsp_nvdec_nats_qdrant_e2e()` verifying `C01..C04` `coord_space == "world"`, `/health == 200`, cross-cam NATS + Qdrant updates/keyframes across all 4 cameras, `total_gpu_used_mb < 6656 MiB`, and clean Qdrant/NATS/FFmpeg teardown in `finally` (clean `pytest.skip` if `models/yolo11s_fp16_b4.engine`, `models/resnet34_veri776_fp16.engine`, `data/prepared/synthehicle/Town01-O-day`, or Docker services are absent).

- [ ] **Step 1: Write `tests/integration/test_m4_trt_4stream_e2e.py` & verify skip/collect cleanly before engines exist**

Write the `@pytest.mark.gpu` integration test matching `test_mtmc_qdrant_e2e.py` cleanup rigor (UUID-isolated NATS stream + Qdrant collection deleted in `finally`, plus subprocess process-group cleanup for `ffmpeg` streams).

- [ ] **Step 2: Run test cleanly (expects SKIP until Task 7 builds `.engine` artifacts, and passes ruff)**

Run: `.venv/bin/pytest tests/integration/test_m4_trt_4stream_e2e.py -v && .venv/bin/ruff check tests/integration/test_m4_trt_4stream_e2e.py`
Expected: `SKIPPED` cleanly (no import/syntax error) and `All checks passed!`.

- [ ] **Step 3: Commit**

```bash
git add tests/integration/test_m4_trt_4stream_e2e.py
git commit -m "test(integration): add live 4-stream TRT FP16 + NVDEC + NATS + Qdrant E2E test"
```

---

### Task 6: `eval/bench_edge.py` Benchmark & Soak Harness + Unit Tests

**Files:**
- Create: `eval/bench_edge.py`
- Modify: `tests/unit/test_ffmpeg_nvdec_and_bench.py` (Part 2: benchmark precision/pipeline/soak unit tests)

**Interfaces:**
- Consumes: `eval/run_sct_eval.py` (`run_evaluation`), `eval/run_mtmc_eval.py` (`run_mtmc_evaluation`), `TrtDetector`, `UltralyticsDetector`, `TrtReIDEmbedder`, `TorchReIDEmbedder`, `OnnxReIDEmbedder`, `VideoFileSource`, `FFmpegNVDECVideoSource`, `EdgeWorker`, `read_gpu_device_vram_mb`
- Produces: CLI `python -m eval.bench_edge --mode {precision|pipeline|soak}` with `--strict-gate` (exit code `2` on `ErrorCode.CV_MODEL_004` when `HOTA(ref) - HOTA(int8) > 1.5%`), `--duration-sec` (default `900`), `--sample-interval-sec` (default `10`), `--central-url`, persisting `eval/results/M4_*.json`.

- [ ] **Step 1: Add failing unit tests for `eval/bench_edge.py` in `tests/unit/test_ffmpeg_nvdec_and_bench.py`**

Test using mocked evaluators / synthetic metrics:
- `test_bench_precision_enforces_cv_model_004_gate()`: simulates `HOTA(FP32)=0.300`, `HOTA(INT8)=0.280` (`Δ=0.020 > 0.015`) -> verifies `CV_MODEL_004` logged, `promoted is False`, and CLI returns **exit code `2`** with `--strict-gate` (and passes `0` when `Δ <= 0.015`).
- `test_bench_pipeline_estimates_max_streams_under_65gb()`: verifies `baseline_vram_mb + n * per_stream_delta_mb < 6656 MiB` calculation from `B=1` and `B=4`.
- `test_bench_soak_gate_checks_fps_vram_bandwidth_p95_and_rss_stability()`: verifies soak Prometheus/health sample parser (`mtmc_keyframe_process_duration_seconds`, `central_rss_mb`, `active_global_tracks`, `gallery_size`) passes healthy samples and fails if `avg_fps_per_stream < 25.0`, `peak_total_gpu_used_mb >= 6656.0`, `wire_kbps > 10.0`, `central_p95_ms > 50.0`, or unbounded RSS growth.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.venv/bin/pytest tests/unit/test_ffmpeg_nvdec_and_bench.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'eval.bench_edge'`).

- [ ] **Step 3: Implement `eval/bench_edge.py`**

Implement all 3 modes cleanly per Spec §3.6 (`precision` running `VisDrone e2_nsa_kalman` `use_half=false` vs `FP16` vs `INT8` + `Synthehicle Town01-O-day` `E5 4.5/6.5` Re-ID/bandwidth/cosine parity + `B=4` unthrottled throughput; `pipeline` measuring stage latencies `B=1`/`B=4`; `soak` scraping Edge + Central metrics over configurable duration and cleaning temporary Qdrant collections/streams cleanly).

- [ ] **Step 4: Run targeted tests + ruff**

Run: `.venv/bin/pytest tests/unit/test_ffmpeg_nvdec_and_bench.py -v && .venv/bin/ruff check eval/bench_edge.py tests/unit/test_ffmpeg_nvdec_and_bench.py`
Expected: PASS and `All checks passed!`.

- [ ] **Step 5: Commit**

```bash
git add eval/bench_edge.py tests/unit/test_ffmpeg_nvdec_and_bench.py
git commit -m "feat(eval): add M4 bench_edge precision, pipeline, and soak harness"
```

---

### Task 7: Build Real RTX 5060 TensorRT Engines, Execute M4 Benchmarks + 15-Min Soak & Sync Docs

**Files:**
- Local binaries (gitignored): `models/resnet34_veri776_deploy.pt`, `models/yolo11s_fp16_b4.engine`, `models/yolo11s_int8_b4.engine`, `models/resnet34_veri776_fp16.engine`, `eval/results/M4_*.json`
- Modify (docs sync with ONLY measured JSON numbers): `STATUS.md`, `LESSONS.md`, `README.md`, `docs/01-PRD-AND-SCOPE.md`, `docs/08-EVALUATION-TESTING-AND-ROADMAP.md`

**Interfaces:**
- Consumes: `ops/export_trt.py`, `eval/bench_edge.py`, `tests/integration/test_m4_trt_4stream_e2e.py`, live Docker `MediaMTX + NATS + Qdrant + Central`
- Produces: Real RTX 5060 `sm_120` benchmark JSONs under `eval/results/`, passing live 4-stream E2E + 15-min soak, synchronized Tables 3 & 4 in `STATUS.md`, M4 technical lessons in `LESSONS.md`, clean `tests/unit` + `tests/integration` + `ruff`.

- [ ] **Step 1: Download `models/resnet34_veri776_deploy.pt` & compile all 3 TensorRT `10.16` engines on RTX 5060 `sm_120`**

Run:
1. Download `https://huggingface.co/dgwon/resnet-34-veri776/resolve/main/resnet34_veri776_deploy.pt` into `models/resnet34_veri776_deploy.pt` (verify `85,278,191` bytes).
2. Build `YOLO11s FP16` (`B=1..4`): `.venv/bin/python -m ops.export_trt --task detect --weights models/yolo11s.pt --precision fp16 --imgsz 640 --max-batch 4 --out models/yolo11s_fp16_b4.engine`.
3. Build `YOLO11s INT8` PTQ (`500`-img calib from `data/prepared/visdrone_mot`): `.venv/bin/python -m ops.export_trt --task detect --weights models/yolo11s.pt --precision int8 --imgsz 640 --max-batch 4 --calib-dir data/prepared/visdrone_mot --out models/yolo11s_int8_b4.engine` (and build `models/yolo11s_int8_mixed_b4.engine` with `--mixed-precision-head-fp16` as mitigation variant for `CV_MODEL_004` evaluation).
4. Build `ResNet34-VeRi776 FP16` (`B=1..32`): `.venv/bin/python -m ops.export_trt --task reid --onnx models/resnet34_veri776.onnx --precision fp16 --min-batch 1 --opt-batch 8 --max-batch 32 --out models/resnet34_veri776_fp16.engine`.
5. Assert all `.engine` + `.engine.meta.json` pass `TrtEngineRunner` checksum/SM load & Re-ID cosine parity `>= 0.995` on real `Synthehicle` crops BEFORE running full sweeps.

- [ ] **Step 2: Run `--mode precision` (Table 3) and `--mode pipeline` (Table 4)**

Run:
- `.venv/bin/python -m eval.bench_edge --mode precision --out eval/results/M4_precision.json` (plus mixed-head variant if `CV_MODEL_004` triggers).
- `.venv/bin/python -m eval.bench_edge --mode pipeline --out eval/results/M4_pipeline.json`.

- [ ] **Step 3: Run live 4-stream integration test (`tests/integration/test_m4_trt_4stream_e2e.py`) and live 15-minute soak (`--mode soak --duration-sec 900`)**

Start Docker stack (`docker compose -f ops/docker-compose.yml --profile central up -d`), run:
- `.venv/bin/pytest tests/integration -v` (confirm all 4 integration tests **PASSED**, zero skipped!).
- `.venv/bin/python -m eval.bench_edge --mode soak --duration-sec 900 --central-url http://127.0.0.1:8000 --out eval/results/M4_soak_15m.json`
Confirm soak PASS gates (`avg_fps_per_stream >= 25.0`, `total_gpu_used_mb < 6656 MiB`, `wire <= 10 KB/s/cam`, `central_keyframe_p95_ms <= 50.0`, bounded `central_rss_mb`), clean up Qdrant collections & NATS streams afterwards.

- [ ] **Step 4: Sync M4 Documentation & Provenance (`STATUS.md`, `LESSONS.md`, `README.md`, `docs/01`, `docs/08`)**

Populate Tables 3 & 4 in `STATUS.md` verbatim from `eval/results/M4_*.json` (exact filenames, `git_sha`, `PyTorch FP32` vs `TRT FP16` vs `TRT INT8`, `OpenCV CPU` vs `FFmpeg NVDEC + GPU Preprocess`, 15-min soak KPIs + any `CV_MODEL_004` / Blackwell findings in `LESSONS.md`).

- [ ] **Step 5: Run Full Verification (`tests/unit`, `tests/integration`, `ruff`, `git status --short`) & Commit Docs**

Run `.venv/bin/pytest tests/unit -q && .venv/bin/pytest tests/integration -v && .venv/bin/ruff check . && git status --short`, verify zero untracked binaries under `models/`/`eval/`, commit docs sync.

```bash
git add STATUS.md LESSONS.md README.md docs/01-PRD-AND-SCOPE.md docs/08-EVALUATION-TESTING-AND-ROADMAP.md
git commit -m "docs(m4): record TensorRT FP16/INT8 benchmarks, NVDEC pipeline timings, and 15m 4-stream soak results"
```
