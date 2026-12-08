# Design Spec — Milestone M1: 2-Cam Walking Skeleton & Baseline `B0` (`edge-mtmc-tracker`)

- **Ngày lập:** `2026-12-08`
- **Trạng thái:** `Draft — Pending Builder Check & User Approval`
- **Phạm vi:** Milestone `M1` (Tuần 1–2 theo [08 — Evaluation, Testing & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md))
- **Tài liệu nền tảng:** [01 — PRD & Scope](../../01-PRD-AND-SCOPE.md) · [02 — Architecture](../../02-ARCHITECTURE.md) · [03 — Datasets & Benchmarks](../../03-DATASETS-AND-BENCHMARKS.md) · [06 — Data Contracts & API](../../06-DATA-CONTRACTS-AND-API-SPEC.md) · [09 — Error Conventions & Runbooks](../../09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md) · [11 — Final Tech Stack Matrix](../../11-FINAL-TECH-STACK-DECISION-MATRIX.md)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

`edge-mtmc-tracker` vừa hoàn tất pha `M0` (tài liệu kiến trúc đã chốt, repo GitHub và môi trường `.venv` Python `3.12.16` + PyTorch `cu128` trên `RTX 5060 sm_120` đã sẵn sàng, chưa có mã nguồn thực thi).

Spec này định nghĩa thiết kế triển khai cho **Milestone M1** nhằm giải quyết đồng thời hai nút thắt trước khi bước vào cải tiến thuật toán ở `M2`:

1. **Chứng minh luồng phân tán Edge-Cloud chạy thông đầu cuối (2-Cam Walking Skeleton):** Dựng ngay đường ống thực tế từ `MediaMTX` (RTSP) → **1 Native WSL2 Batched GPU Worker** → **`NATS JetStream`** → **`Central FastAPI`** (`/health`, `/api/v1/tracks/global`, `WS /ws/live-map`), tránh bẫy "chỉ chạy offline 6 tuần rồi mới ghép mạng ở cuối dự án".
2. **Thiết lập mốc Baseline `B0` trung thực, tái lập được (`TrackEval` trên `VisDrone-MOT` val):** Dùng `YOLO11s` COCO chuẩn + bảng ánh xạ lớp `VisDrone ↔ COCO` + bộ nhớ đệm detection trên đĩa (`eval/cache/`) + Vanilla `ByteTrack` để ghi bộ số đo thật đầu tiên (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `Frag`, `FPS`) vào [STATUS.md](../../../STATUS.md). Việc khóa cứng detection cache ở M1 đảm bảo các thí nghiệm `B0`, `E1 (C-BIoU)`, `E2 (NSA Kalman)` ở M2 chạy trên **cùng 100% đầu vào detections** theo đúng KPI ở [01 — PRD & Scope](../../01-PRD-AND-SCOPE.md#L72).

---

## 2. Mục tiêu, Ngoài phạm vi & Ranh giới tuyệt đối

### 2.1. Goals (Phải đạt trong M1)
- **G1 — Lõi interface dùng chung Offline & Online (*Deterministic Benchmark Parity*):** Thiết kế chung `FrameSource`, `BaseDetector`, `BaseTracker`, Pydantic wire schemas và structured JSON logger (`scrub_secrets()` + rate-limit `10s`) dùng cho cả `eval/run_sct_eval.py` lẫn `edge/main.py`.
- **G2 — Hạ tầng CPU Docker Compose (`ops/`):** Dựng `ops/docker-compose.yml` **chỉ chạy CPU services** (`MediaMTX`, `NATS JetStream`, và `Qdrant` đặt dưới `profiles: ["mtmc"]` sẵn sàng cho M3) kèm `ops/mediamtx.yml`.
- **G3 — 2-Cam Walking Skeleton chạy thực:** 1 tiến trình Python native trên WSL2 đọc 2 luồng RTSP (`cam_01`, `cam_02`), chạy batch `B=2` trên `RTX 5060` (`YOLO11s` + Vanilla `ByteTrack`), gửi `mtmc.updates` (`5 Hz` micro-batch) và `mtmc.lifecycle` (`tracklet.closed`, `edge.heartbeat` mỗi `5s`) qua `NATS JetStream`. `Central FastAPI` tiêu thụ, lưu cửa sổ trượt RAM (`TTL = 60s`), cấp ID tạm `f"{cam_id}:{local_id}"`, phục vụ `GET /health`, `GET /metrics`, `GET /api/v1/tracks/global`, và `WS /ws/live-map` (`5 Hz`).
- **G4 — Hai nguồn phát test cho Walking Skeleton:**
  - *Nguồn offline/CI không phụ thuộc dataset lớn:* Script `eval/generate_sample_clips.py` sinh 2 clip MP4 tổng hợp có chuyển động bbox rõ ràng để `tests/integration/test_walking_skeleton.py` chạy tự động được trên máy local.
  - *Nguồn thực tế từ `VisDrone-MOT`:* Script `ops/stream_demo.sh` dùng `ffmpeg` lặp 2 sequence `VisDrone-MOT` đẩy vào `MediaMTX` làm nguồn RTSP cho demo trực tiếp.
- **G5 — Chuẩn hóa `VisDrone-MOT` val & Benchmark `B0`:** Script `eval/prepare_datasets.py` chuẩn hóa `7` sequences của `VisDrone2019-MOT-val` sang định dạng `MotChallenge2DBox`, chạy `eval/run_sct_eval.py` qua `TrackEval` (có NumPy 2.x shim), lưu kết quả JSON kèm `git_sha`, `config_hash`, `timestamp` vào `eval/results/`, và cập nhật hàng `B0` vào [STATUS.md](../../../STATUS.md).
- **G6 — Kiểm thử tự động M1:** Đủ `tests/unit/` (schemas, secret scrubbing + rate-limit, VisDrone↔COCO mapping, detection cache round-trip, ByteTrack adapter & lifecycle diff) và `tests/integration/test_walking_skeleton.py` (chạy 2-cam round-trip qua `NATS JetStream` thật).

### 2.2. Non-Goals (Không làm trong M1 — để dành M2–M5 / v2)
- Không cài đặt `C-BIoU`, `NSA Kalman`, `CMC`, hoặc `MOD Motion Gate` (thuộc `M2`).
- Không tải `Synthehicle` (`33.5 GB`) hay cài `Lazy Quality Re-ID`, `Qdrant` HNSW query, `Spatio-Temporal Graph`, `k`-Reciprocal/HAC (thuộc `M3`).
- Không export `ONNX`, `TensorRT .engine`, không chuyển ingest sang `FFmpeg NVDEC` / `CV-CUDA` (thuộc `M4`).
- Không cài đặt 4 Smart City Anti-False-Alarm Rules hoặc giao diện bản đồ React/MapLibre/`Rerun.io` (thuộc `M5`).
- Không triển khai Rust `edge-rs`, Cloudflare Workers/D1/R2, `go2rtc`, hay `gemini-decision-1` (thuộc `v2 / Post-M5`).

### 2.3. Anti-Goals (Tuyệt đối tránh)
- **Không ghi số liệu ước lượng vào `STATUS.md`:** Mọi chỉ số `B0` phải xuất phát từ output thật của `eval/run_sct_eval.py` + `TrackEval`.
- **Không gọi `model.track()` trọn gói của Ultralytics:** Phải tách `UltralyticsDetector` (`BaseDetector`) khỏi `VanillaByteTrackAdapter` (`BaseTracker`) để M2 thay thế lõi tracking và khóa chung detection cache.
- **Không dùng `--gpus all` trong `ops/docker-compose.yml`:** Docker trên WSL2 chỉ có runtime `runc`.
- **Không để lộ mật khẩu/token trong JSON logs:** Mọi đường dẫn RTSP/DSN/Bearer đều phải đi qua `scrub_secrets()`.

---

## 3. Ràng buộc Môi trường & Dependencies (Constraints)

### 3.1. Phần cứng & Môi trường WSL2 đã xác nhận
- **GPU:** `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, driver `610.62`).
- **CPU / RAM:** `Intel Core i7-10700` (16 threads), `23 GiB` RAM (`~16 GiB` khả dụng).
- **Python & Toolchain:** `.venv` dùng `uv` ghim `Python 3.12.16` với `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `numpy==2.5.5`, `opencv-python-headless==5.1.0.95`, `fastapi`, `nats-py`, `scipy`, `pydantic`, `pyyaml`, `uvicorn`, `pytest`, `ruff`.
- **Hệ thống phụ trợ:** `ffmpeg 8.0.1` đã có sẵn trên host; Docker daemon đang chạy (lưu ý `roadmap_pg` đang chạy sẵn nên không dùng các cổng xung đột với Postgres `5432`).

### 3.2. Cập nhật `pyproject.toml` cho M1 *(Đề xuất mặc định)*
- Bổ sung vào `dependencies`:
  - `ultralytics>=8.3.0` *(chỉ dùng trong `edge/detectors/ultralytics_detector.py` sau `BaseDetector`, tuân thủ ranh giới `AGPL-3.0` tại `docs/11`)*
  - `trackers>=0.2.0` *(gói `roboflow/trackers` Apache-2.0 cung cấp Vanilla `ByteTrack` sạch bản quyền)*
  - `supervision>=0.25.0` *(MIT — dùng tiện ích chuyển đổi `Detections` nếu cần cho `trackers`)*
  - `prometheus-client>=0.21.0` *(xuất endpoint `/metrics` chuẩn Prometheus cho cả Edge Worker và Central)*
  - `trackeval` *(cài từ `git+https://github.com/JonathonLuiten/TrackEval.git` nếu chưa có wheel mới trên PyPI)*
  - `gdown>=5.2.0` *(hỗ trợ `eval/prepare_datasets.py --download` tải `VisDrone2019-MOT-val.zip` từ Google Drive chính thức nếu chưa có file local)*
  - `websockets>=13.0` *(đã có sẵn trong `.venv` từ `uvicorn[standard]`, giữ rõ cho integration test `WS /ws/live-map`)*
- Giữ `[tool.uv] package = false` và thêm `pythonpath = ["."]` vào `[tool.pytest.ini_options]` để chạy `pytest` và `python -m ...` trực tiếp từ root repo.

---

## 4. Các Phương án đã cân nhắc & Lựa chọn kiến trúc (Approaches)

### 4.1. Nguồn Detector cho Baseline `B0` trên `VisDrone-MOT`
1. **Cách 1 — `YOLO11s` COCO chuẩn + bảng ánh xạ lớp (`VisDrone ↔ COCO`) + detection cache *(Đã chọn)*:**
   - Chạy ngay được trong M1 mà không cần tìm/kiểm chứng checkpoint VisDrone bên ngoài hay tốn thời gian training.
   - Khóa cứng tập detection ra đĩa để `B0`, `E1`, `E2` so sánh công bằng trên cùng đầu vào detections.
   - *Đánh đổi:* Recall vật thể siêu nhỏ trên `VisDrone` bằng weights COCO sẽ thấp hơn weights fine-tune riêng, nhưng vẫn phản ánh chính xác mức cải thiện tương đối giữa các thuật toán tracker.
2. **Cách 2 — Fine-tune hoặc tải weights `YOLO11s` pretrained `VisDrone` trước khi chạy `B0` *(Loại cho M1)*:**
   - Tăng rủi ro trễ M1 vì phải quản lý checkpoint ngoài và trộn việc tối ưu Detector với việc đo Tracker.

### 4.2. Thiết kế Pipeline `FrameSource` & Ingest M1
1. **Hướng A — Lõi thống nhất Offline/Online + `OpenCV` Threaded `FrameSource` cho M1, nâng cấp `NVDEC` ở M4 *(Đã chọn)*:**
   - Dùng chung `BaseDetector` + `BaseTracker` + schemas giữa `eval/` và `edge/`.
   - `RTSPThreadedSource` dùng `cv2.VideoCapture` trên background thread riêng có `read_timeout_ms=5000` và ring-buffer kích thước `1` (luôn lấy frame mới nhất, tránh nghẽn buffer RTSP), nâng cấp lên `FFmpeg NVDEC` / `PyNvVideoCodec` + `CV-CUDA` ở `M4` khi benchmark 4 luồng hiệu năng cao.
2. **Hướng B — `FFmpeg NVDEC` subprocess pipe ngay từ M1 *(Loại cho M1)*:**
   - Kiểm chứng hardware decode sớm hơn, nhưng phức tạp hóa xử lý pipe, pixel format `NV12→BGR` và reconnect ở tuần 1–2, làm chậm mục tiêu `B0` và Walking Skeleton.
3. **Hướng C — Tách riêng script `eval/` chạy `B0` với service `edge/` *(Loại)*:**
   - Nhanh trước mắt nhưng phá nguyên tắc *Deterministic Benchmark Parity* ([02 — Architecture](../../02-ARCHITECTURE.md#L13)), dễ gây lệch kết quả giữa benchmark và runtime.

---

## 5. Thiết kế chi tiết các Thành phần & Giao diện (`M1`)

### 5.1. Cấu trúc thư mục triển khai trong M1
*(Builder call: Bổ sung gói nhẹ `common/` để chứa Pydantic schemas, error codes và JSON logger dùng chung giữa `edge/` và `central/`, tránh phụ thuộc vòng tròn.)*

```text
edge-mtmc-tracker/
├── common/
│   ├── __init__.py
│   ├── errors.py                  # Enum CV_<SUBSYSTEM>_<NNN> khớp docs/09
│   ├── logging.py                 # JSON stdout logger + scrub_secrets() + 10s rate-limiter
│   └── schemas.py                 # Pydantic v2 wire payloads (updates, lifecycle, health, ws)
├── tracking/
│   ├── __init__.py
│   ├── types.py                   # Detection, TrackState, ClosedTrackEvent, FramePacket
│   └── sct/
│       ├── __init__.py
│       ├── base.py                # Abstract BaseTracker
│       └── bytetrack_adapter.py   # Vanilla ByteTrack wrapper (roboflow/trackers)
├── edge/
│   ├── __init__.py
│   ├── ingest.py                  # FrameSource, ImageSequenceSource, RTSPThreadedSource
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── base.py                # Abstract BaseDetector
│   │   ├── ultralytics_detector.py # YOLO11s batched GPU detector + class filter/map
│   │   └── cached_detector.py     # Đọc/ghi detection cache .npz theo sequence
│   ├── publisher.py               # NATS JetStream publisher + 5 Hz micro-batch + ring buffer
│   └── main.py                    # Native WSL2 Batched Worker entrypoint + :9101 /metrics
├── central/
│   ├── __init__.py
│   ├── store.py                   # In-memory sliding window track store (TTL=60s)
│   ├── consumer.py                # NATS JetStream pull/push consumer
│   └── api.py                     # FastAPI REST (/health, /metrics, /api/v1/tracks/global) + WS
├── eval/
│   ├── __init__.py
│   ├── class_mapping.py           # Bảng ánh xạ VisDrone ↔ COCO 6 lớp & filter
│   ├── prepare_datasets.py        # Tải/giải nén & chuẩn hóa VisDrone2019-MOT-val
│   ├── trackeval_shim.py          # Vá np.int/np.float/np.bool cho NumPy 2.x trước khi import
│   ├── run_sct_eval.py            # Chạy B0 (tự sinh/đọc cache) -> TrackEval -> JSON results
│   └── generate_sample_clips.py   # Sinh 2 clip MP4 tổng hợp phục vụ test Walking Skeleton
├── ops/
│   ├── docker-compose.yml         # CPU-only: mediamtx, nats (JetStream), qdrant (profile mtmc)
│   ├── mediamtx.yml               # RTSP :8554, paths cam_01, cam_02
│   └── stream_demo.sh             # Đẩy lặp 2 clip/sequence vào MediaMTX qua ffmpeg
├── configs/
│   ├── datasets/visdrone_mot_val.yaml
│   ├── trackers/b0_bytetrack_visdrone.yaml
│   └── edge/walking_skeleton_2cam.yaml
└── tests/
    ├── unit/
    │   ├── test_schemas.py
    │   ├── test_logging.py
    │   ├── test_class_mapping.py
    │   ├── test_cached_detector.py
    │   └── test_bytetrack_adapter.py
    └── integration/
        └── test_walking_skeleton.py
```

---

### 5.2. Hợp đồng Lõi (`tracking/`, `edge/detectors/`, `edge/ingest.py`)

#### A. Canonical Data Types (`tracking/types.py`)
- **`Detection`** *(output của `BaseDetector` cho 1 frame)*:
  - `xyxy: np.ndarray` shape `(N, 4)`, `dtype=float32` (tọa độ pixel `[x1, y1, x2, y2]`)
  - `conf: np.ndarray` shape `(N,)`, `dtype=float32`
  - `cls_id: np.ndarray` shape `(N,)`, `dtype=int32` (đã ánh xạ về tập canonical `0..5`)
- **`TrackState`** *(output active track của `BaseTracker` tại frame hiện tại)*:
  - `local_id: int`
  - `bbox_xywh: tuple[float, float, float, float]` (`[x_top_left, y_top_left, width, height]` — khớp trường `bbox_xywh` ở [06 — Data Contracts](../../06-DATA-CONTRACTS-AND-API-SPEC.md#L29))
  - `foot_xy: tuple[float, float]` (`[x + w / 2.0, y + h]`)
  - `conf: float`
  - `cls_id: int`, `cls_name: str`
  - `is_occluded: bool = False` *(tính nhanh theo `max IoU > 0.35` với active box khác hoặc mặc định `False` ở M1)*
- **`ClosedTrackEvent`**:
  - `local_id: int`, `start_ts_ms: int`, `end_ts_ms: int`, `total_frames: int`, `keyframes_sent: int = 0`
- **`FramePacket`**:
  - `cam_id: str`, `frame_id: int`, `ts_ms: int`, `fps: float`, `image_bgr: np.ndarray`

#### B. `FrameSource` (`edge/ingest.py`)
- Interface chung: `open()`, `read() -> FramePacket | None`, `close()`, hỗ trợ context manager.
- **`ImageSequenceSource`:** Đọc `img1/*.jpg` + `seqinfo.ini` của `VisDrone-MOT` đã chuẩn hóa; sinh `ts_ms = round((frame_id - 1) * 1000.0 / fps)` để tất định tuyệt đối khi chấm `TrackEval`.
- **`RTSPThreadedSource`:**
  - Chạy luồng nền gọi `cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)` với biến môi trường `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|stimeout;5000000"`.
  - Dùng `latest_frame` slot (size = 1, khóa bằng `threading.Lock`) để worker luôn lấy frame mới nhất, tránh tích tụ độ trễ nếu tốc độ suy luận tạm chậm.
  - Theo dõi `last_frame_monotonic`: nếu quá `read_timeout_ms = 5000` không nhận được frame mới, ghi log mã `CV_INGEST_001` (rate-limited mỗi `10s`, che mật khẩu RTSP) và reconnect theo exponential backoff `1s → 2s → 4s → ... → 30s`.
  - Nếu đọc ra frame rỗng/lỗi kích thước, bỏ qua frame và ghi log `CV_INGEST_002` (rate-limited).
  - Trong Walking Skeleton M1, Edge Worker lấy mẫu theo nhịp `target_fps = 15.0`.

#### C. `BaseDetector` (`edge/detectors/`)
- Interface:
  - `predict_batch(frames: Sequence[np.ndarray]) -> list[Detection]`
  - `warmup() -> None`
- **`UltralyticsDetector`:**
  - Nạp checkpoint `yolo11s.pt` (tự động tải vào `models/` hoặc cache của Ultralytics, thư mục `models/` đã `.gitignore`).
  - Chạy `model.predict(list(frames), imgsz=640, conf=0.10, device="cuda:0", half=True, verbose=False)` — đặt ngưỡng sàn `conf=0.10` để giữ đủ low-confidence detections cho Stage 2 của `ByteTrack` (`conf_low = 0.15`, `conf_high = 0.55`).
  - Lọc giữ 6 lớp COCO ánh xạ (`{0, 1, 2, 3, 5, 7}`) và đổi sang canonical `cls_id` (`0..5`).
- **`CachedDetector`:**
  - Đọc/ghi cache tại `eval/cache/<dataset>/<cache_key>/<seq_name>.npz` (thư mục `eval/cache/` nằm ngoài Git hoặc thêm vào `.gitignore`).
  - `cache_key` băm ngắn từ `{model_name, imgsz, conf_floor, class_map_version}`.
  - Mỗi frame lưu mảng nối phẳng (`offsets`, `xyxy`, `conf`, `cls_id`) kèm JSON metadata kiểm tra tính khớp cấu hình. Khi cache hit, `CachedDetector` trả trực tiếp `Detection` mà không cần chạy GPU.

#### D. `BaseTracker` (`tracking/sct/`)
- Interface:
  - `update(detections: Detection, frame_id: int, ts_ms: int) -> tuple[list[TrackState], list[ClosedTrackEvent]]`
  - `reset() -> None`
- **`VanillaByteTrackAdapter`** *(Builder call — Per-Class Tracking & Exact `B0` Hyperparameters)*:
  - **Per-class tracking trên 6 lớp chuẩn (`0..5`):** Để tránh tráo ID chéo giữa các loại đối tượng khác nhau (`person ↔ motorcycle`, `car ↔ truck`) và giữ bất biến `cls_id`/`cls_name` cho mỗi `local_id` ở `TrackState` & `TrackletUpdateEvent`, adapter chạy 1 instance `ByteTrack` riêng cho từng `cls_id` (`0..5`) và dùng bộ cấp phát `local_id` duy nhất chung trong camera (ví dụ bộ đếm tăng dần `next_local_id` ánh xạ từ `(cls_id, internal_id) -> local_id`).
  - **Lọc sàn `conf_low` trước khi đưa vào `ByteTrack`:** `UltralyticsDetector` trả về detections từ `conf >= 0.10` vào cache (để tương lai thử nghiệm ngưỡng thấp hơn nếu cần), sau đó `VanillaByteTrackAdapter` lọc bỏ `< conf_low` (mặc định `0.15`) trước khi truyền vào `roboflow/trackers` `ByteTrack`.
  - **Bộ siêu tham số chuẩn `B0` (`configs/trackers/b0_bytetrack_visdrone.yaml` — khớp `docs/08`):**
    - `conf_low: 0.15`
    - `track_activation_threshold: 0.55` *(khớp `conf_high = 0.55`)*
    - `lost_track_buffer`: `60` frames cho `VisDrone-MOT` `30 FPS` (`buffer_seconds = 2.0 * 30`); `30` frames cho Walking Skeleton `15 FPS` (`2.0 * 15`).
    - `minimum_matching_threshold`: kiểm tra định nghĩa thực tế của `roboflow/trackers` lúc code (`IoU` threshold `0.20` hay cost threshold `0.80`) để đặt đúng chuẩn `IoU >= 0.20` của ByteTrack gốc.
    - `minimum_consecutive_frames: 3` *(hạn chế ID rác từ detection chớp tắt 1–2 frame)*.
  - Duy trì bảng lịch sử nội bộ `track_meta[local_id] = {start_ts_ms, last_ts_ms, total_frames}` trong adapter: mỗi khi một `local_id` bị loại khỏi trạng thái active/lost nội bộ của `ByteTrack` (hoặc khi `flush_closed()` được gọi lúc kết thúc video), sinh `ClosedTrackEvent` để Edge Worker phát `tracklet.closed` lên `NATS`.

---

### 5.3. Chuẩn hóa `VisDrone-MOT`, Bảng ánh xạ lớp & Giao thức `TrackEval`

#### A. Bảng ánh xạ lớp `VisDrone ↔ COCO` (`eval/class_mapping.py`)
`VisDrone2019-MOT` có `12` mã lớp gốc (`0..11`). Để chạy chuẩn `YOLO11s` pretrained COCO mà không làm nhiễu bởi các lớp không tồn tại trong COCO:

| Canonical ID | Tên lớp chuẩn | Nhãn nguồn `VisDrone-MOT` | Nhãn nguồn `YOLO11` (COCO) |
|---|---|---|---|
| `0` | `person` | `1 (pedestrian)`, `2 (people)` | `0 (person)` |
| `1` | `bicycle` | `3 (bicycle)` | `1 (bicycle)` |
| `2` | `car` | `4 (car)`, `5 (van)` | `2 (car)` |
| `3` | `truck` | `6 (truck)` | `7 (truck)` |
| `4` | `bus` | `9 (bus)` | `5 (bus)` |
| `5` | `motorcycle` | `10 (motor)` | `3 (motorcycle)` |

- **Quy tắc xử lý `ignored regions` & lớp ngoài phạm vi *(Builder call — Bảo toàn `score=0` để không phạt oan FP)*:**
  - Các dòng GT của `VisDrone-MOT` có `score == 0`, hoặc thuộc lớp `0 (ignored regions)`, `7 (tricycle)`, `8 (awning-tricycle)`, `11 (others)` **KHÔNG bị xóa khỏi `gt/gt.txt`** — thay vào đó được ghi giữ lại dưới dạng **ignored/distractor box (`score = 0` ở cột 7)** theo đúng chuẩn `MotChallenge2DBox` của `TrackEval` (`<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,0,2,1` hoặc `score=0` với `id=-1` cho ignored region).
  - Các dòng thuộc 6 lớp đã ánh xạ có `score > 0` được ghi là `<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,1,1,1`.
  - Tại `eval/run_sct_eval.py`, dùng chuẩn `MotChallenge2DBox` (`DO_PREPROC=True`, kiểm chứng trực tiếp rằng các prediction nằm trong vùng `score == 0` / distractor được loại bỏ trước khi tính `FP`, tránh việc `YOLO11s` bắt trúng xe ba bánh hoặc người trong `ignored_regions` bị tính oan thành False Positive kéo sụt `MOTA`/`HOTA`).
  - Khi xuất file tracker output chuẩn `MotChallenge2DBox` cho `TrackEval`, chuẩn hóa `class_id = 1` (class-agnostic single-class MOT evaluation qua 6 lớp đã lọc). *(Trong báo cáo `STATUS.md` và `eval/results/*.json` ghi rõ phạm vi `6 mapped VisDrone classes, VisDrone ignored/unmapped regions masked`.)*

#### B. Chuẩn bị `VisDrone2019-MOT-val` (`eval/prepare_datasets.py`)
- Hỗ trợ 2 chế độ đầu vào *(Builder call — ưu tiên local zip, fallback tải tự động)*:
  1. `--source-dir <path>` hoặc `--source-zip <path/to/VisDrone2019-MOT-val.zip>` (khuyên dùng nếu đã tải sẵn về máy).
  2. `--download`: tải `VisDrone2019-MOT-val.zip` (~1.48 GB) vào `data/raw/` từ mirror cấu hình trong `configs/datasets/visdrone_mot_val.yaml` (hỗ trợ cả HTTP direct URL lẫn `gdown` Google Drive ID từ repo chính thức `VisDrone/VisDrone-Dataset` Task 4; nếu Google Drive giới hạn rate-limit, in hướng dẫn link chính thức để người dùng tải tay và chạy lại với `--source-zip`).
- Chuẩn hóa đầu ra vào `data/prepared/visdrone_mot/val/<seq_name>/` (đúng cấu trúc ở [03 — Datasets & Benchmarks](../../03-DATASETS-AND-BENCHMARKS.md#L76-L84)):
  - `img1/` (liên kết hoặc copy các frame `0000001.jpg`...)
  - `gt/gt.txt` (đã lọc theo `class_mapping.py`, định dạng `<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,1,1,1`)
  - `seqinfo.ini` (`name`, `imDir=img1`, `frameRate=30`, `seqLength`, `imWidth`, `imHeight`, `imExt=.jpg`)
- Kiểm tra toàn vẹn: xác nhận đủ **7 sequences** chuẩn của `VisDrone2019-MOT-val`, không có file rỗng.

#### C. `TrackEval` NumPy 2.x Shim & Runner (`eval/trackeval_shim.py`, `eval/run_sct_eval.py`)
- `eval/trackeval_shim.py` gán các alias đã bị gỡ trên NumPy 2.x (`np.int`, `np.float`, `np.bool`, `np.object`, `np.str` nếu thiếu) **trước khi** `import trackeval`, kèm unit test kiểm chứng shim không phá hàm chuẩn.
- `eval/run_sct_eval.py --config configs/trackers/b0_bytetrack_visdrone.yaml`:
  1. Đọc danh sách sequence từ `configs/datasets/visdrone_mot_val.yaml`.
  2. Chạy `ImageSequenceSource` → `UltralyticsDetector` (nếu chưa có cache) hoặc `CachedDetector` (lưu cache `.npz` ở lần chạy đầu) → `VanillaByteTrackAdapter`.
  3. Đo tổng thời gian suy luận (`detector_ms`, `tracker_ms`, `effective_fps`).
  4. Ghi tracker output ra `eval/tmp/b0_visdrone_val/<seq>.txt` và gọi `TrackEval` tính `HOTA`, `IDF1`, `MOTA`, `IDSW`, `Frag`.
  5. Lưu báo cáo JSON có cấu trúc vào `eval/results/B0_visdrone_val_<timestamp>.json` gồm: `experiment_id`, `git_sha`, `config_hash`, `timestamp`, `eval_scope` (`6 mapped VisDrone classes, class-agnostic MOT`), và bảng metrics từng sequence + tổng hợp (`COMBINED_SEQ`).

---

### 5.4. Hạ tầng, Dữ liệu Mạng & API cho Walking Skeleton (`ops/`, `edge/`, `central/`)

#### A. Docker Compose CPU Infra (`ops/docker-compose.yml` & `ops/mediamtx.yml`)
- **`mediamtx`** (`bluenviron/mediamtx:latest`): mở cổng `8554` (RTSP), `8889` (WebRTC, tắt hoặc giữ mặc định), mount `ops/mediamtx.yml` cho phép publish/pull trên 2 path `cam_01` và `cam_02`.
- **`nats`** (`nats:2-alpine`): chạy với flag `-js -m 8222` (bật JetStream & HTTP monitoring), mở cổng `4222` (client) và `8222` (health/monitor).
- **`qdrant`** (`qdrant/qdrant:latest`): gắn `profiles: ["mtmc"]`, mở cổng `6333`/`6334` — chưa bật mặc định ở M1 để tiết kiệm RAM, sẵn sàng bật khi sang M3.
- Cấu hình log rotation cho mọi service Docker (`max-size: "50m"`, `max-file: "3"`) theo [09 — Error Conventions](../../09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md#L112).

#### B. `NATS JetStream` Subjects & Schemas (`common/schemas.py`)
Khớp hợp đồng tại [06 — Data Contracts & API](../../06-DATA-CONTRACTS-AND-API-SPEC.md#L7-L74):
- Stream `MTMC` (tạo idempotent khi khởi động publisher/consumer): subjects `["mtmc.updates", "mtmc.keyframes", "mtmc.lifecycle"]`, `storage="memory"`, `max_age=3600s`, `max_bytes=268435456` (`256 MB`).
- **Payload `mtmc.updates`** (`TrackletUpdateEvent`): `schema_version="1.0"`, `event_type="tracklet.update"`, `cam_id`, `edge_node_id`, `frame_id`, `ts_ms`, `fps`, `objects` (`local_id`, `cls_id`, `cls_name`, `conf`, `bbox_xywh`, `foot_xy`, `world_xy: list[float] | None = None`, `is_occluded: bool = False`).
- **Payload `mtmc.lifecycle`**:
  - `TrackletClosedEvent`: `event_type="tracklet.closed"`, `cam_id`, `local_id`, `start_ts_ms`, `end_ts_ms`, `total_frames`, `keyframes_sent=0`.
  - `EdgeHeartbeatEvent`: `event_type="edge.heartbeat"`, `edge_node_id`, `cam_ids`, `ts_ms`, `motion_active=True`, `fps`, `vram_mb`.
- *(Builder call)* Ở M1 khi chưa có Homography `H`, `world_xy` gửi `None` (Central dùng fallback `foot_xy` khi hiển thị trên JSON API nếu `world_xy is None`).

#### C. Edge Batched Worker (`edge/main.py` & `edge/publisher.py`)
- Nhận config YAML (`configs/edge/walking_skeleton_2cam.yaml`) khai báo `edge_node_id`, `nats_url`, danh sách 2 camera (`cam_id`, `rtsp_url`), `target_fps=15.0`, `publish_hz=5.0`.
- Vòng lặp chính:
  1. Thu thập frame mới nhất từ 2 `RTSPThreadedSource` theo nhịp `target_fps`.
  2. Chạy `detector.predict_batch([frame_cam1, frame_cam2])` trong **1 CUDA context duy nhất** (hỗ trợ chạy chỉ 1 cam nếu cam còn lại đang reconnect).
  3. Chạy `tracker_by_cam[cam_id].update(...)` (mỗi camera giữ một instance `VanillaByteTrackAdapter` riêng).
  4. **Chiến lược xuất bản `15 FPS` → `5 Hz` *(Builder call — Latest-Frame Coalescing)*:** Edge Worker chạy `detector` và `tracker` ở đủ nhịp `15 FPS` để Kalman & `lost_track_buffer` cập nhật chính xác; còn `edge/publisher.py` giữ `TrackletUpdateEvent` mới nhất cho từng `cam_id` và chỉ publish lên `NATS` subject `mtmc.updates` ở nhịp `5 Hz` (`200 ms`) — giữ nguyên 100% schema 1-frame của [06 — Data Contracts](../../06-DATA-CONTRACTS-AND-API-SPEC.md) và khớp ngân sách băng thông `~1.8 KB/s` của [05 — Edge Optimization](../../05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md#L77). Riêng `tracklet.closed` được phát ngay lập tức lên `mtmc.lifecycle` không coalesce. Nếu mất kết nối NATS, giữ tối đa `200` bản tin gần nhất trong local ring buffer (`deque(maxlen=200)`), ghi log `CV_BUS_001` rate-limited `10s`.
  5. Mỗi `5s`, phát `edge.heartbeat` lên `mtmc.lifecycle` kèm `vram_mb` đo qua `torch.cuda.memory_allocated()` / `pynvml` fallback.
  6. Phục vụ HTTP `/metrics` trên cổng `9101` (`edge_fps`, `edge_vram_mb`, `payload_bytes_total`, `ingest_corrupt_frames_total`).

#### D. Central FastAPI Server (`central/store.py`, `central/consumer.py`, `central/api.py`)
- **`TrackStore` (`central/store.py`):**
  - Lưu in-memory `dict[tuple[str, int], CentralTrackRecord]` (khóa `(cam_id, local_id)`).
  - Gán ID toàn cục tạm thời cho M1: `global_id = f"{cam_id}:{local_id}"` (M3 sẽ thay bằng `G105` từ `Qdrant` + `ST Graph`).
  - Lưu lịch sử điểm ngắn `trail` (tối đa `30` điểm gần nhất) và `last_seen_ms`.
  - Background task chạy mỗi `5s` xóa các bản ghi quá `TTL = 60_000 ms` (hoặc khi nhận `tracklet.closed`).
- **`FastAPI` App (`central/api.py`, cổng `8000`):**
  - Lifespan bật `NATS` subscriber (stream `MTMC`, durable/ephemeral consumer trên `mtmc.updates` và `mtmc.lifecycle`) + TTL cleanup loop.
  - `GET /health`: trả `{"status": "ok" | "degraded", "nats_connected": bool, "active_global_tracks": int, "gallery_size": 0}`.
  - `GET /metrics`: Prometheus metrics (`central_match_latency_ms`, `active_global_tracks`, `nats_messages_consumed_total`).
  - `GET /api/v1/tracks/global`: hỗ trợ filter `?status=active&cls=...&since_ms=...`, trả danh sách `global_id`, `cam_history`, `trail`, `last_seen_ms`.
  - `WS /ws/live-map`: đẩy JSON snapshot nhịp `5 Hz` khớp `docs/06` (`ts_ms`, `active_tracks`, `new_alerts: []`).

#### E. Structured Logging & Error Conventions (`common/logging.py`, `common/errors.py`)
- Mọi service gọi `get_logger(service, edge_node_id=...)` ghi 1 dòng JSON ra `stdout` gồm: `ts_iso`, `level`, `service`, `edge_node_id`, `cam_id`, `frame_id`, `trace_id`, `error_code`, `msg`, `latency_ms`, `suppressed_count`, `context`.
- Hàm `scrub_secrets(text_or_dict)` dùng regex che: `rtsp://user:pass@` → `rtsp://***:***@`, `nats://user:pass@`, `valkey://:pass@`, `postgres://user:pass@`, `Bearer <tok>`, và các key nhạy cảm (`api_key`, `token`, `password`).
- Rate-limiter theo khóa `(cam_id, error_code)` trong cửa sổ `10.0s`: chặn spam log vòng lặp video và cộng dồn vào `suppressed_count` ở lần xuất tiếp theo.

---

## 6. Kiểm thử & Tiêu chí nghiệm thu Milestone M1 (Testing & DoD)

### 6.1. Bộ Unit Tests (`tests/unit/`, chạy `< 5s` không cần GPU/Docker)
1. `test_schemas.py`: Validate chuẩn Pydantic v2 cho `TrackletUpdateEvent`, `TrackletClosedEvent`, `EdgeHeartbeatEvent` (`schema_version="1.0"`, từ chối bbox sai độ dài).
2. `test_logging.py`: Kiểm tra `scrub_secrets()` che sạch password RTSP/NATS/Bearer; kiểm tra rate-limiter gộp 50 lỗi giống nhau trong `< 10s` thành 1 dòng log và ghi đúng `suppressed_count` ở lần kế tiếp.
3. `test_class_mapping.py`: Kiểm tra đủ ánh xạ 6 lớp `VisDrone ↔ COCO` và lọc bỏ các lớp `ignored/tricycle/others`.
4. `test_cached_detector.py`: Ghi `list[Detection]` giả lập ra `.npz` qua `CachedDetector` và đọc lại khớp 100% giá trị + từ chối cache sai `cache_key`.
5. `test_bytetrack_adapter.py`: Đưa chuỗi bbox di chuyển qua 15 frames giả lập vào `VanillaByteTrackAdapter`, xác nhận giữ ổn định `local_id`, sau đó ngừng detection quá `lost_track_buffer` và xác nhận phát đúng `ClosedTrackEvent`.

### 6.2. Integration Test Walking Skeleton (`tests/integration/test_walking_skeleton.py`)
- Yêu cầu `MediaMTX` + `NATS JetStream` đang chạy (`docker compose -f ops/docker-compose.yml up -d mediamtx nats`).
- Sinh 2 clip MP4 tổng hợp (`eval/generate_sample_clips.py`), đẩy qua `ffmpeg` vào `rtsp://localhost:8554/cam_01` và `cam_02`, chạy Edge Worker + Central Server trong tiến trình test:
  - Xác nhận `GET /health` trả `status == "ok"` và `nats_connected == True`.
  - Xác nhận `GET /api/v1/tracks/global` có track cho cả `cam_01` và `cam_02`.
  - Xác nhận `WS /ws/live-map` nhận được snapshot JSON hợp lệ.
  - Xác nhận TTL eviction dọn sạch track sau khi ngắt nguồn phát.

### 6.3. Definition of Done (DoD) để đóng Milestone M1
1. `pytest tests/unit` pass 100%; `ruff check .` sạch lỗi.
2. `pytest tests/integration/test_walking_skeleton.py` pass khi chạy cùng `MediaMTX` + `NATS`.
3. `eval/run_sct_eval.py --config configs/trackers/b0_bytetrack_visdrone.yaml` chạy hoàn tất trên đủ 7 sequences của `VisDrone2019-MOT-val`, sinh detection cache tại `eval/cache/` và file kết quả JSON tại `eval/results/`.
4. Bảng `1. Single-Camera Tracking Ablation` và trạng thái `M1` trong [STATUS.md](../../../STATUS.md) được điền số đo thật (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS`) kèm ghi chú `6 mapped classes`.

---

## 7. Phần để lại cho Builder khi lập Plan & Code (`What's Left to the Builder`)

- Chi tiết tổ chức hàm/class nội bộ trong từng file của `edge/`, `central/`, `tracking/`, `eval/`.
- Chọn thư viện CLI (`argparse` chuẩn Python hoặc `typer` đã có sẵn gián tiếp) cho các script trong `eval/`.
- Thiết kế chi tiết cảnh chuyển động trong `eval/generate_sample_clips.py` (nền + hình chữ nhật di chuyển đủ rõ để `YOLO11` hoặc mock detector nhận diện ổn định trong integration test — *(lưu ý: `YOLO11s` không nhận diện hình chữ nhật đơn sắc, nên integration test cần ghép hoặc dùng fixture video thật / người-xe hoặc cho phép inject `MockMovingBoxDetector` khi test offline nếu muốn test độc lập với weights; builder cần chọn giữa clip ảnh/video thật nhỏ hay fixture video phù hợp với `YOLO11s`)*).
- Cập nhật `pyproject.toml` và chạy `uv sync` để khóa `uv.lock`.
- Xây dựng script kiểm tra `.gitignore` đối với `eval/cache/` và `models/`.
