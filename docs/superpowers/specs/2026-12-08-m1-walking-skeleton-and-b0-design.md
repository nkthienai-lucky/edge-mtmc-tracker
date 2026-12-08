# Design Spec — Milestone M1: 2-Cam Walking Skeleton & Baseline `B0` (`edge-mtmc-tracker`)

- **Ngày lập:** `2026-12-08` (Đã vá toàn bộ 7 Critical + 5 Major từ Round-1 Adversarial Audit)
- **Trạng thái:** `Ready for User Approval (Passed Round-2 Adversarial Audit — 0 Critical, 0 Major)`
- **Phạm vi:** Milestone `M1` (Tuần 1–2 theo [08 — Evaluation, Testing & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md); *lưu ý: `Synthehicle` `33.5 GB` được lùi sang `M3` và sẽ cập nhật chú thích tương ứng trong `STATUS.md` khi chốt M1*)
- **Tài liệu nền tảng:** [01 — PRD & Scope](../../01-PRD-AND-SCOPE.md) · [02 — Architecture](../../02-ARCHITECTURE.md) · [03 — Datasets & Benchmarks](../../03-DATASETS-AND-BENCHMARKS.md) · [06 — Data Contracts & API](../../06-DATA-CONTRACTS-AND-API-SPEC.md) · [09 — Error Conventions & Runbooks](../../09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md) · [11 — Final Tech Stack Matrix](../../11-FINAL-TECH-STACK-DECISION-MATRIX.md)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

`edge-mtmc-tracker` vừa hoàn tất pha `M0` (tài liệu kiến trúc đã chốt, repo GitHub và môi trường `.venv` Python `3.12.16` + PyTorch `cu128` trên `RTX 5060 sm_120` đã sẵn sàng, chưa có mã nguồn thực thi).

Spec này định nghĩa thiết kế triển khai cho **Milestone M1** nhằm giải quyết đồng thời hai nút thắt trước khi bước vào cải tiến thuật toán ở `M2`:

1. **Chứng minh luồng phân tán Edge-Cloud chạy thông đầu cuối (2-Cam Walking Skeleton):** Dựng ngay đường ống thực tế từ `MediaMTX` (RTSP TCP) → **1 Native WSL2 Batched GPU Worker** → **`NATS JetStream`** → **`Central FastAPI`** (`/health`, `/api/v1/tracks/global`, `WS /ws/live-map`), tránh bẫy "chỉ chạy offline 6 tuần rồi mới ghép mạng ở cuối dự án".
2. **Thiết lập mốc Baseline `B0` trung thực, tái lập được (`TrackEval` trên `VisDrone-MOT` val):** Dùng `YOLO11s` COCO chuẩn + bảng ánh xạ lớp `VisDrone ↔ COCO` + bộ nhớ đệm detection trên đĩa (`eval/cache/`) + Vanilla `ByteTrackTracker` để ghi bộ số đo thật đầu tiên (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `Frag`, `FPS`) vào [STATUS.md](../../../STATUS.md). Việc khóa cứng detection cache ở M1 đảm bảo các thí nghiệm `B0`, `E1 (C-BIoU)`, `E2 (NSA Kalman)` ở M2 chạy trên **cùng 100% đầu vào detections** theo đúng KPI ở [01 — PRD & Scope](../../01-PRD-AND-SCOPE.md#L72).

---

## 2. Mục tiêu, Ngoài phạm vi & Ranh giới tuyệt đối

### 2.1. Goals (Phải đạt trong M1)
- **G1 — Lõi interface dùng chung Offline & Online (*Deterministic Benchmark Parity*):** Thiết kế chung `FrameSource`, `BaseDetector`, `BaseTracker`, Pydantic v2 wire schemas và structured JSON logger (`scrub_secrets()` + rate-limit `10s`) dùng cho cả `eval/run_sct_eval.py` lẫn `edge/main.py`.
- **G2 — Hạ tầng CPU Docker Compose & `.gitignore` (`ops/`, `.gitignore`):** Dựng `ops/docker-compose.yml` **chỉ chạy CPU services** (`MediaMTX`, `NATS JetStream`, và `Qdrant` đặt dưới `profiles: ["mtmc"]` sẵn sàng cho M3) kèm `ops/mediamtx.yml`; bổ sung ngay `eval/cache/`, `samples/`, `*.npz` vào `.gitignore`.
- **G3 — 2-Cam Walking Skeleton chạy thực:** 1 tiến trình Python native trên WSL2 đọc 2 luồng RTSP (`cam_01`, `cam_02`), chạy batch `B=2` trên 1 CUDA thread chuyên biệt (`RTX 5060`), gửi `mtmc.updates` (`5 Hz` coalescing) và `mtmc.lifecycle` (`tracklet.closed`, `edge.heartbeat` mỗi `5s`) qua `NATS JetStream`. `Central FastAPI` tiêu thụ qua 1 ordered consumer (`DeliverPolicy.NEW`), lưu cửa sổ trượt RAM (có tombstone chống "hồi sinh" track đã đóng, `TTL = 60s`), cấp ID tạm `f"{cam_id}:{local_id}"`, phục vụ `GET /health`, `GET /metrics`, `GET /api/v1/tracks/global`, và `WS /ws/live-map` (`5 Hz`).
- **G4 — Hai nguồn phát test rõ ràng cho Walking Skeleton:**
  - *Integration Test tất định (`tests/integration/test_walking_skeleton.py`):* Sinh 2 clip MP4 chứa các hộp màu chuyển động (`eval/generate_sample_clips.py`) → đẩy qua `ffmpeg` H.264 RTSP → `MediaMTX` → `RTSPThreadedSource` giải mã thật → `ColorBoxDetector(BaseDetector)` → `VanillaByteTrackAdapter` → `NATS` → `Central` → `REST/WS` (không phụ thuộc GPU/trọng số ngoài, không bỏ qua giải mã RTSP).
  - *Demo / Smoke GPU thực tế (`ops/stream_demo.sh` + `@pytest.mark.gpu`):* Đẩy lặp 2 sequence `VisDrone-MOT` (hoặc clip thực tế) qua `ffmpeg` vào `MediaMTX` chạy với `UltralyticsDetector (YOLO11s)`.
- **G5 — Chuẩn hóa `VisDrone-MOT` val & Benchmark `B0`:** Script `eval/prepare_datasets.py` chuẩn hóa `7` sequences của `VisDrone2019-MOT-val` sang định dạng tương thích `VisDroneMot2DBox(MotChallenge2DBox)` (xử lý đúng `ignored_regions` bằng **IoA > 0.5** và distractor `class_id=8` có ID duy nhất), chạy `eval/run_sct_eval.py` qua `TrackEval` (`USE_PARALLEL=False` giữ nguyên NumPy 2.x shim), lưu kết quả JSON kèm `git_sha`, `config_hash`, `timestamp` vào `eval/results/`, và cập nhật hàng `B0` vào [STATUS.md](../../../STATUS.md).
- **G6 — Kiểm thử tự động M1:** Đủ `tests/unit/` (schemas, secret scrubbing + rate-limit với clock giả, VisDrone↔COCO mapping, VisDrone IoA ignore-region pruning, detection cache round-trip, ByteTrackTracker adapter & `-1` filtering, tombstone + FastAPI `400 CV_API_001` error envelope) và `tests/integration/test_walking_skeleton.py`.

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
- **Không để lộ mật khẩu/token trong JSON logs:** Mọi đường dẫn RTSP/NATS/HTTP/DSN/Bearer đều phải đi qua `scrub_secrets()`.

---

## 3. Ràng buộc Môi trường & Dependencies (Constraints)

### 3.1. Phần cứng & Môi trường WSL2 đã xác nhận
- **GPU:** `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, driver `610.62`).
- **CPU / RAM:** `Intel Core i7-10700` (16 threads), `23 GiB` RAM (`~16 GiB` khả dụng).
- **Python & Toolchain:** `.venv` dùng `uv` ghim `Python 3.12.16` với `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `numpy==2.5.5`, `opencv-python-headless==5.1.0.95` (xây trên `libavformat 63.1.102` / FFmpeg 8.x), `fastapi`, `nats-py==2.17.0`, `scipy==1.18.1`, `pydantic`, `pyyaml`, `uvicorn`, `pytest`, `ruff`.
- **Hệ thống phụ trợ:** `ffmpeg 8.0.1` đã có sẵn trên host (lưu ý `-stimeout` đã bị gỡ khỏi FFmpeg 5+, thay bằng `-timeout` tính theo microsecond); Docker daemon đang chạy (`roadmap_pg` đang chiếm cổng `5432`, nên compose M1 không đụng cổng `5432`).

### 3.2. Cập nhật `pyproject.toml` & `.gitignore` cho M1 *(Yêu cầu bắt buộc)*
- **Bổ sung vào `dependencies`:**
  - `ultralytics>=8.3.0` *(chỉ dùng trong `edge/detectors/ultralytics_detector.py` sau `BaseDetector`, ranh giới `AGPL-3.0`)*
  - `trackers>=2.7.1` *(gói `roboflow/trackers` Apache-2.0 cung cấp `ByteTrackTracker` sạch bản quyền)*
  - `supervision>=0.31.0` *(MIT — phụ thuộc bắt buộc của `trackers 2.7.1` và kiểu dữ liệu `sv.Detections` truyền vào `ByteTrackTracker.update()`)*
  - `prometheus-client>=0.21.0` *(xuất endpoint `/metrics` với `CollectorRegistry` tách biệt cho từng service)*
  - `trackeval` *(khai báo rõ trong `[tool.uv.sources]` là `trackeval = { git = "https://github.com/JonathonLuiten/TrackEval.git" }`)*
  - `gdown>=5.2.0` *(hỗ trợ `eval/prepare_datasets.py --download` tải `VisDrone2019-MOT-val.zip` từ Google Drive chính thức nếu chưa có file local)*
  - `httpx>=0.27.0` & `websockets>=13.0` *(dùng cho `tests/integration/test_walking_skeleton.py`)*
  - `nvidia-ml-py>=12.560.0` *(tùy chọn/nhẹ để đo chính xác VRAM theo PID qua `pynvml`, fallback `torch.cuda.memory_reserved()`)*
- **Xử lý xung đột `opencv-python` vs `opencv-python-headless`:** Vì `ultralytics` và `trackers` đều khai báo phụ thuộc `opencv-python` (bản GUI) có thể ghi đè `opencv-python-headless` và gây lỗi thiếu `libGL.so.1` trên môi trường headless WSL2, thêm `[tool.uv] override-dependencies = ["opencv-python; sys_platform == 'never'"]` (hoặc loại `opencv-python` khỏi wheel cài, giữ duy nhất `opencv-python-headless`) và kiểm chứng ngay sau `uv sync` bằng `.venv/bin/python -c "import cv2, ultralytics, trackers, trackeval"`.
- Giữ `[tool.uv] package = false` và thêm `pythonpath = ["."]` vào `[tool.pytest.ini_options]`.
- **Cập nhật `.gitignore`:** Thêm `eval/cache/`, `samples/`, `*.npz` ngay trong M1.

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
   - `RTSPThreadedSource` dùng `cv2.VideoCapture` trên background thread riêng có timeout đúng chuẩn FFmpeg 8/OpenCV 5.1 và `latest_frame` slot kích thước `1`, nâng cấp lên `FFmpeg NVDEC` / `PyNvVideoCodec` + `CV-CUDA` ở `M4`.
2. **Hướng B — `FFmpeg NVDEC` subprocess pipe ngay từ M1 *(Loại cho M1)*:**
   - Phức tạp hóa xử lý pipe, pixel format `NV12→BGR` và reconnect ở tuần 1–2, làm chậm mục tiêu `B0` và Walking Skeleton.
3. **Hướng C — Tách riêng script `eval/` chạy `B0` với service `edge/` *(Loại)*:**
   - Phá nguyên tắc *Deterministic Benchmark Parity* ([02 — Architecture](../../02-ARCHITECTURE.md#L13)).

---

## 5. Thiết kế chi tiết các Thành phần & Giao diện (`M1`)

### 5.1. Cấu trúc thư mục triển khai trong M1

```text
edge-mtmc-tracker/
├── common/
│   ├── __init__.py
│   ├── errors.py                  # ErrorCode(StrEnum) + ErrorMeta(severity, retryable, http_status)
│   ├── logging.py                 # JSON stdout logger + recursive scrub_secrets() + 10s rate-limiter
│   └── schemas.py                 # Pydantic v2 wire & REST/WS payloads (đủ schema_version="1.0")
├── tracking/
│   ├── __init__.py
│   ├── types.py                   # Detection, TrackState, ClosedTrackEvent, FramePacket
│   └── sct/
│       ├── __init__.py
│       ├── base.py                # Abstract BaseTracker
│       └── bytetrack_adapter.py   # Per-class ByteTrackTracker wrapper (roboflow/trackers)
├── edge/
│   ├── __init__.py
│   ├── ingest.py                  # FrameSource, ImageSequenceSource, RTSPThreadedSource
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── base.py                # Abstract BaseDetector
│   │   ├── ultralytics_detector.py # YOLO11s batched GPU detector (classes filter + agnostic_nms)
│   │   ├── cached_detector.py     # Đọc/ghi detection cache .npz + metadata SHA
│   │   └── color_box_detector.py  # ColorBoxDetector(BaseDetector) dùng cho integration test RTSP
│   ├── publisher.py               # NATS JetStream publisher (latest-update slot + lifecycle ring buffer)
│   └── main.py                    # Native WSL2 Batched Worker (1 CUDA thread + async NATS loop + /metrics)
├── central/
│   ├── __init__.py
│   ├── store.py                   # In-memory sliding window store + closed-track tombstone (TTL configurable)
│   ├── consumer.py                # Single ordered NATS JetStream consumer (DeliverPolicy.NEW, dispatch event_type)
│   └── api.py                     # FastAPI app factory (/health, /metrics, /api/v1/tracks/global, WS, error handlers)
├── eval/
│   ├── __init__.py
│   ├── class_mapping.py           # Bảng ánh xạ VisDrone ↔ COCO 6 lớp & hằng số ignored/distractor
│   ├── prepare_datasets.py        # Tải/giải nén & chuẩn hóa VisDrone2019-MOT-val (kèm synth seqinfo.ini)
│   ├── trackeval_shim.py          # Vá np.int/np.float/np.bool/... trước khi import trackeval
│   ├── visdrone_dataset.py        # VisDroneMot2DBox(MotChallenge2DBox): crowd IoA > 0.5 & distractor 1-1
│   ├── run_sct_eval.py            # Chạy B0 -> TrackEval (USE_PARALLEL=False) -> eval/results/*.json
│   └── generate_sample_clips.py   # Sinh 2 clip MP4 hộp màu chuyển động phục vụ test Walking Skeleton
├── ops/
│   ├── docker-compose.yml         # CPU-only: mediamtx:1.12.2, nats:2-alpine (-js -m 8222), qdrant (profile mtmc)
│   ├── mediamtx.yml               # RTSP TCP :8554, tắt rtmp/hls/webrtc/srt, paths cam_01 & cam_02
│   └── stream_demo.sh             # Đẩy lặp clip hoặc VisDrone JPEG sequence vào MediaMTX bằng ffmpeg
├── configs/
│   ├── datasets/visdrone_mot_val.yaml
│   ├── trackers/b0_bytetrack_visdrone.yaml
│   └── edge/walking_skeleton_2cam.yaml
└── tests/
    ├── unit/
    │   ├── test_schemas.py
    │   ├── test_logging.py
    │   ├── test_class_mapping.py
    │   ├── test_visdrone_eval_ignore.py
    │   ├── test_cached_detector.py
    │   ├── test_bytetrack_adapter.py
    │   └── test_api_and_store.py
    └── integration/
        └── test_walking_skeleton.py
```

---

### 5.2. Hợp đồng Lõi (`tracking/`, `edge/detectors/`, `edge/ingest.py`)

#### A. Canonical Data Types (`tracking/types.py`)
- **`Detection`** *(output của `BaseDetector` cho 1 frame)*:
  - `xyxy: np.ndarray` shape `(N, 4)`, `dtype=float32` (`[x1, y1, x2, y2]` pixel)
  - `conf: np.ndarray` shape `(N,)`, `dtype=float32`
  - `cls_id: np.ndarray` shape `(N,)`, `dtype=int32` (đã ánh xạ về tập canonical `0..5`)
- **`TrackState`** *(output active track của `BaseTracker` tại frame hiện tại)*:
  - `local_id: int` *(>= 1, duy nhất trong phạm vi camera)*
  - `bbox_xywh: tuple[float, float, float, float]` (`[x_top_left, y_top_left, width, height]` — khớp `docs/06`)
  - `foot_xy: tuple[float, float]` (`[x + w / 2.0, y + h]`)
  - `conf: float`
  - `cls_id: int`, `cls_name: str`
  - `is_occluded: bool = False`
- **`ClosedTrackEvent`**:
  - `local_id: int`, `start_ts_ms: int`, `end_ts_ms: int`, `total_frames: int`, `keyframes_sent: int = 0`
- **`FramePacket`**:
  - `cam_id: str`, `frame_id: int`, `ts_ms: int`, `fps: float`, `image_bgr: np.ndarray`

#### B. `FrameSource` (`edge/ingest.py`)
- Interface chung: `open()`, `read() -> FramePacket | None`, `close()`, hỗ trợ context manager.
- **`ImageSequenceSource`:**
  - Quét frame bằng `sorted(img_dir.glob("*.jpg"))` (tương thích cả tên 6 chữ số lẫn 7 chữ số của `VisDrone2019-MOT-val`).
  - Gán `frame_id` liên tục **1-based** (`1..seqLength` — bắt buộc cho `TrackEval`), đọc `fps` từ `seqinfo.ini`, sinh `ts_ms = round((frame_id - 1) * 1000.0 / fps)`.
- **`RTSPThreadedSource`** *(đã vá lỗi FFmpeg 8 `stimeout` & OpenCV thread-safety)*:
  - Chạy luồng nền `daemon=True`. Thiết lập `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|timeout;5000000"` **một lần duy nhất lúc khởi động process** (tuyệt đối không thay `os.environ` từ các thread đang chạy; dùng `timeout` tính bằng microsecond thay cho `stimeout` đã bị FFmpeg 5+/8 bỏ).
  - Mở `cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, read_timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout_ms])` với `read_timeout_ms` cấu hình được (mặc định `5000` ms khi chạy thật, `1500` ms trong test).
  - **Quyền sở hữu tuyệt đối trên capture thread:** `cap` chỉ được tạo, `cap.read()` và `cap.release()` **bên trong khối `try/finally` của chính capture thread** (hàm `close()` của thread chính chỉ set `stop_event`, không bao giờ gọi `cap.release()` trực tiếp để tránh segfault C++).
  - Backoff reconnect dùng `stop_event.wait(backoff_sec)` (`1s → 2s → ... → 30s`) thay cho `time.sleep()` để `close()` + `thread.join(timeout=2.0)` thoát nhanh tức thì.
  - Ghi log `CV_INGEST_001` khi quá `read_timeout_ms` không có frame mới hoặc lỗi mở stream; ghi `CV_INGEST_002` khi frame rỗng/lỗi kích thước (cả hai đi qua rate-limiter `10s` + `scrub_secrets()`).
  - Dùng `latest_frame` slot kích thước `1` (bảo vệ bằng `threading.Lock`): `read()` **pop/lấy ra và xóa slot** (trả `None` nếu chưa có frame mới, và xóa slot khi mất kết nối/timeout) để Edge Worker không xử lý lặp lại cùng 1 frame cũ sau khi ngắt nguồn RTSP theo nhịp `target_fps = 15.0`.

#### C. `BaseDetector` (`edge/detectors/`)
- Interface:
  - `predict_batch(frames: Sequence[np.ndarray]) -> list[Detection]`
  - `warmup() -> None`
- **`UltralyticsDetector`:**
  - Nạp `yolo11s.pt`. Gọi `model.predict(list(frames), imgsz=640, conf=0.10, iou=0.70, max_det=500, classes=[0, 1, 2, 3, 5, 7], agnostic_nms=True, device=device, half=(use_half and device.startswith("cuda")), verbose=False)`:
    - Truyền trực tiếp `classes=[0, 1, 2, 3, 5, 7]` và `max_det=500` để các lớp ngoài phạm vi không chiếm hết hạn mức box trên ảnh `VisDrone` dày đặc.
    - Bật `agnostic_nms=True` để triệt tiêu trường hợp 1 xe bị bắt đúp thành cả `car` lẫn `truck` (tránh tạo 2 track song song biến thành FP/IDSW ảo khi gộp 1 lớp ở `TrackEval`).
    - Giữ sàn `conf=0.10` trong cache để hỗ trợ thử nghiệm `conf_low` sau này.
  - Ánh xạ các COCO `cls_id` `{0, 1, 2, 3, 5, 7}` sang canonical `cls_id` `{0..5}`.
- **`CachedDetector`:**
  - Lưu tại `eval/cache/<dataset>/<cache_key>/<seq_name>.npz` (kèm sidecar JSON hoặc metadata trong `.npz`).
  - `cache_key` băm SHA-256 rút gọn từ đầy đủ các tham số ảnh hưởng output: `{model_name, weights_sha256_prefix, ultralytics_version, imgsz, conf_floor, iou, max_det, agnostic_nms, half, class_map_version}`.
  - Khi cache hit, xác minh metadata khớp 100% trước khi trả về `Detection`.
- **`ColorBoxDetector`** *(chỉ dùng trong `tests/integration/test_walking_skeleton.py`)*:
  - Nhận diện các hộp màu sáng di chuyển trên nền tối bằng ngưỡng màu HSV + `cv2.findContours` sau khi ảnh đã đi qua toàn bộ chuỗi encode H.264 → `MediaMTX` RTSP → `RTSPThreadedSource` decode, xuất `Detection` với `cls_id = 2 ("car")`, `conf = 0.90`.

#### D. `BaseTracker` (`tracking/sct/`)
- Interface:
  - `update(detections: Detection, frame_id: int, ts_ms: int) -> tuple[list[TrackState], list[ClosedTrackEvent]]`
  - `flush_closed() -> list[ClosedTrackEvent]` *(gọi lúc đóng stream để phát hết track còn lại)*
  - `reset() -> None`
- **`VanillaByteTrackAdapter`** *(đã kiểm chứng theo API `roboflow/trackers 2.7.1`)*:
  - Import chuẩn: `from trackers import ByteTrackTracker` và `import supervision as sv`.
  - **Per-class tracking trên 6 lớp (`0..5`):** Khởi tạo 1 instance `ByteTrackTracker` riêng cho mỗi `cls_id` (`0..5`) và cấp phát `local_id` 1-based duy nhất chung trong camera từ bảng ánh xạ `(cls_id, internal_id) -> local_id`.
  - **Pre-filter & Exact Constructor Kwargs (`configs/trackers/b0_bytetrack_visdrone.yaml`):**
    - Adapter lọc bỏ detection có `conf < conf_low` (`0.15`) trước khi tạo `sv.Detections(xyxy=..., confidence=...)`.
    - Tham số truyền chính xác vào `ByteTrackTracker`:
      - `high_conf_det_threshold = 0.55` *(tránh mặc định `0.60` làm rớt khoảng `[0.55, 0.60)`)*
      - `track_activation_threshold = 0.55`
      - `minimum_iou_threshold = 0.20` *(đúng tên tham số và thang đo IoU similarity của `trackers 2.7.1`, KHÔNG dùng `minimum_matching_threshold`)*
      - `lost_track_buffer = 60` *(= `round(2.0 * 30)` — **LUÔN giữ 60** cho cửa sổ `2.0s` ở cả `frame_rate=30.0` lẫn `frame_rate=15.0`, vì `trackers` nội bộ tự nhân `ceil(frame_rate / 30.0 * lost_track_buffer)`!)*
      - `frame_rate = 30.0` *(cho `VisDrone-MOT`) hoặc `15.0` (cho Walking Skeleton live)*
      - `minimum_consecutive_frames = 3`
    - Luôn gọi `tracker.update(sv_dets)` ở chế độ fixed-rate (`timestamp=None`) để `maximum_frames_without_update` hoàn toàn tất định.
  - **Lọc `tracker_id == -1` & Phát hiện Track đóng sạch sẽ:**
    - Chỉ nhận các dòng output từ `result = tracker.update(...)` có `result.tracker_id is not None` và **`tid >= 0`** (loại `-1` là box chưa đủ `minimum_consecutive_frames` hoặc chưa ghép).
    - Sau mỗi bước `update()`, đọc property công khai **`tracker.tracked_objects.tracker_id`** (chứa mọi track đang sống hoặc đang trong `lost_track_buffer`). Lấy hiệu tập `closed_internal_ids = prev_alive_ids[cls_id] - current_alive_ids` để sinh ngay `ClosedTrackEvent` từ bảng `track_meta`.

---

### 5.3. Chuẩn hóa `VisDrone-MOT`, Bảng ánh xạ lớp & Giao thức `TrackEval`

#### A. Bảng ánh xạ lớp `VisDrone ↔ COCO` & Xử lý `ignored_regions` (`eval/class_mapping.py`, `eval/visdrone_dataset.py`)
`VisDrone2019-MOT` có `12` mã lớp gốc (`0..11`). Bảng ánh xạ 6 lớp hợp lệ giữ nguyên như sau:

| Canonical ID | Tên lớp chuẩn | Nhãn nguồn `VisDrone-MOT` | Nhãn nguồn `YOLO11` (COCO) |
|---|---|---|---|
| `0` | `person` | `1 (pedestrian)`, `2 (people)` | `0 (person)` |
| `1` | `bicycle` | `3 (bicycle)` | `1 (bicycle)` |
| `2` | `car` | `4 (car)`, `5 (van)` | `2 (car)` |
| `3` | `truck` | `6 (truck)` | `7 (truck)` |
| `4` | `bus` | `9 (bus)` | `5 (bus)` |
| `5` | `motorcycle` | `10 (motor)` | `3 (motorcycle)` |

- **Quy tắc mã hóa `gt/gt.txt` chuẩn cho `VisDroneMot2DBox(MotChallenge2DBox)`** *(đã vá lỗi `_check_unique_ids` và bẫy IoU vs IoA)*:
  1. **6 lớp hợp lệ có `score > 0` (`cat ∈ {1,2,3,4,5,6,9,10}`):** ghi `<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,1,1,1` (`score=1, class_id=1`).
  2. **Các box cá lẻ ngoài phạm vi hoặc bị đánh dấu bỏ qua (`cat ∈ {7, 8, 11}` hoặc `score == 0` nhưng `cat != 0`):** ghi dưới dạng distractor `<frame>,<unique_id>,...,0,8,1` (`score=0, class_id=8`). Nếu cột `id <= 0`, gán **ID tổng hợp duy nhất** (`10_000_000 + row_idx`) để luôn vượt qua `_check_unique_ids` của `TrackEval` và được lọc 1-1 ở ngưỡng `IoU >= 0.5`.
  3. **Vùng `ignored_regions` (`cat == 0`):** ghi `<frame>,-1,<bb_left>,<bb_top>,<bb_width>,<bb_height>,0,13,1` (`class_id=13`).
- **Subclass `VisDroneMot2DBox(MotChallenge2DBox)` (`eval/visdrone_dataset.py`, ~50 dòng theo mẫu `Kitti2DBox`):**
  - Trong `_load_raw_file`, truyền `crowd_ignore_filter={7: ['13']}` vào `_load_simple_text_file` để tách riêng `class_id=13` vào `raw_data['gt_crowd_ignore_regions'][t]` (không đi qua `_check_unique_ids`, không đếm vào GT hợp lệ).
  - Trong `get_preprocessed_seq_data`, sau bước loại distractor 1-1 (`class_id=8`, `IoU >= 0.5`), chạy bước loại nhiều-1 cho các `unmatched` tracker detections rơi vào `gt_crowd_ignore_regions[t]` với **`do_ioa=True` và `IoA > 0.5`** (tức `intersection / area(tracker_box) > 0.5`, chú ý **vẫn chạy kể cả trên frame có `gt_ids.shape[0] == 0`** nếu `crowd_ignore_regions` khác rỗng), loại sạch toàn bộ detection nhỏ nằm lọt trong hình chữ nhật `ignored_regions` khổng lồ của VisDrone.
- **Kiểm tra ID dương & `.npz` an toàn:** `prepare_datasets.py` bảo đảm mọi dòng GT hợp lệ (`score=1`) đều có `id >= 1`, còn `CachedDetector` lưu toàn bộ mảng phẳng (`offsets`, `xyxy`, `conf`, `cls_id`) không dùng `object` array để đọc `.npz` với `allow_pickle=False`.
- **Tracker Output (`eval/tmp/b0_visdrone_val/<seq>.txt`):** Xuất theo chuẩn `MotChallenge2DBox` (`<frame>,<local_id>,<x>,<y>,<w>,<h>,1,-1,-1,-1`, với `local_id >= 1`, `frame >= 1`). *(Ghi chú phạm vi rõ trong `STATUS.md` & JSON: `6 mapped VisDrone classes, class-agnostic MOT, IoA>0.5 ignored_regions + distractor masked`.)*

#### B. Chuẩn bị `VisDrone2019-MOT-val` (`eval/prepare_datasets.py`)
- Hỗ trợ `--source-dir`, `--source-zip` (ưu tiên file local) và `--download` (tải qua `gdown` / mirror trong `configs/datasets/visdrone_mot_val.yaml`, kèm hướng dẫn link chính thức `VisDrone/VisDrone-Dataset` Task 4 nếu Drive bị giới hạn).
- Đọc ảnh đầu tiên của từng sequence trong `sequences/<seq>/` để lấy đúng `(imWidth, imHeight)` thực tế (VisDrone val có nhiều độ phân giải tới `2000×1125`/`3840×2160`) và đếm số frame tạo `seqinfo.ini` (`frameRate=30`).
- Kiểm tra toàn vẹn: xác nhận đủ **7 sequences** của `VisDrone2019-MOT-val`, frame 1-based liên tục không rỗng.

#### C. `TrackEval` NumPy 2.x Shim & Runner Config (`eval/trackeval_shim.py`, `eval/run_sct_eval.py`)
- `eval/trackeval_shim.py` vá trước khi import `trackeval`: `np.int = int`, `np.float = float`, `np.bool = bool`, `np.object = object`, `np.str = str` (khi thuộc tính chưa tồn tại trên NumPy 2.5.5).
- Cấu hình bắt buộc truyền vào `trackeval.Evaluator` & `VisDroneMot2DBox` trong `eval/run_sct_eval.py`:
  - `eval_config`: **`USE_PARALLEL: False`** *(bắt buộc để không spawn subprocess làm mất shim NumPy 2.x)*, **`PLOT_CURVES: False`** *(tránh phụ thuộc matplotlib GUI/headless)*, `PRINT_RESULTS: True`.
  - `dataset_config`: `SKIP_SPLIT_FOL: True`, `GT_FOLDER: "data/prepared/visdrone_mot/val"`, `TRACKERS_FOLDER: "eval/tmp"`, `TRACKERS_TO_EVAL: ["b0_visdrone_val"]`, `TRACKER_SUB_FOLDER: ""`, `SEQ_INFO: {seq: None for seq in seq_list}`, `DO_PREPROC: True`.
- Xuất JSON vào `eval/results/B0_visdrone_val_<timestamp>.json` gồm `experiment_id`, `git_sha`, `config_hash`, `timestamp`, `eval_scope`, metrics từng sequence và `COMBINED_SEQ` (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `Frag`, `effective_fps`).

---

### 5.4. Hạ tầng, Dữ liệu Mạng & API cho Walking Skeleton (`ops/`, `edge/`, `central/`)

#### A. Docker Compose CPU Infra (`ops/docker-compose.yml` & `ops/mediamtx.yml`)
- **`mediamtx` (`bluenviron/mediamtx:1.12.2` — ghim tag cụ thể, bỏ `:latest`):**
  - `ops/mediamtx.yml`: bật `rtsp: yes`, `rtspAddress: :8554`, `rtspTransports: [tcp]`; tắt `rtmp`, `hls`, `webrtc`, `srt` trong M1 để tránh xung đột cổng/UDP; khai báo `paths: { cam_01: {}, cam_02: {} }`.
  - Kiểm tra sẵn sàng từ host bằng TCP connect `:8554` (vì container MediaMTX bản gọn không có shell/`curl`).
- **`nats` (`nats:2-alpine`):** chạy với `-js -m 8222`, cổng `4222` & `8222`, kiểm tra sẵn sàng qua `http://localhost:8222/jsz`.
- **`qdrant` (`qdrant/qdrant:v1.13.4`):** gắn `profiles: ["mtmc"]`, cổng `6333`/`6334` (tắt mặc định ở M1).
- Mọi service dùng logging driver `max-size: "50m"`, `max-file: "3"`.
- **`ops/stream_demo.sh` & cờ `ffmpeg` đẩy RTSP TCP ổn định:**
  - Với MP4: `ffmpeg -re -stream_loop -1 -fflags +genpts -i <clip.mp4> -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 15 -bf 0 -f rtsp -rtsp_transport tcp rtsp://localhost:8554/<cam_id>`.
  - Với thư mục ảnh VisDrone: `ffmpeg -re -framerate 15 -stream_loop -1 -i img1/%07d.jpg ...`.

#### B. `NATS JetStream`, Schemas & Error Meta (`common/schemas.py`, `common/errors.py`)
- **`common/errors.py`:** Định nghĩa `ErrorCode(StrEnum)` gắn với `ErrorMeta(severity, retryable, http_status)` khớp hoàn toàn bảng mã lỗi của `docs/09` (`CV_INGEST_001`, `CV_INGEST_002`, `CV_BUS_001`, `CV_BUS_003`, `CV_MTMC_003`, `CV_API_001`, `CV_API_002`, `CV_API_004`, ...).
- **Stream `MTMC` (idempotent `ensure_stream`):** Kiểm tra `js.stream_info(stream_name)` trước khi gọi `add_stream`; subjects `["mtmc.updates", "mtmc.keyframes", "mtmc.lifecycle"]`, `storage="memory"`, `max_age=3600s`, `max_bytes=268435456` (`256 MB`). *(Cho phép cấu hình `stream_name` / subject prefix để test integration dùng stream riêng không đụng dữ liệu cũ.)*
- **Tất cả 3 event models đều có `schema_version: Literal["1.0"] = "1.0"`:**
  1. `TrackletUpdateEvent` (`mtmc.updates`): `event_type="tracklet.update"`, `cam_id`, `edge_node_id`, `frame_id`, `ts_ms`, `fps`, `coord_space: Literal["world", "pixel"] = "pixel"`, `objects` (`local_id`, `cls_id`, `cls_name`, `conf`, `bbox_xywh`, `foot_xy`, `world_xy: list[float] | None = None`, `is_occluded: bool = False`). *(Khi `world_xy is None`, Central dùng fallback `foot_xy` làm tọa độ hiển thị với `coord_space="pixel"`.)*
  2. `TrackletClosedEvent` (`mtmc.lifecycle`): `schema_version="1.0"`, `event_type="tracklet.closed"`, `cam_id`, `local_id`, `start_ts_ms`, `end_ts_ms`, `total_frames`, `keyframes_sent: int = 0`.
  3. `EdgeHeartbeatEvent` (`mtmc.lifecycle`): `schema_version="1.0"`, `event_type="edge.heartbeat"`, `edge_node_id`, `cam_ids`, `ts_ms`, `motion_active: bool = True`, `fps`, `vram_mb`.

#### C. Edge Batched Worker (`edge/main.py` & `edge/publisher.py`)
- **Mô hình Concurrency (không nghẽn `asyncio` & 1 CUDA thread duy nhất):**
  - Toàn bộ tác vụ CUDA & tracking đồng bộ (`detector.warmup()`, `detector.predict_batch()`, `tracker.update()`, `tracker.flush_closed()`) được ghim vào **1 thread OS chuyên biệt (`ThreadPoolExecutor(max_workers=1)`)** gọi qua `await loop.run_in_executor(gpu_executor, ...)`.
  - Event loop `asyncio` chỉ lo vòng tick `target_fps`, bộ đếm `5 Hz` (`200 ms`), `edge.heartbeat` (`5s`), `nats-py` `PING/PONG` và bắt tín hiệu dừng `SIGINT`/`SIGTERM`.
- **Publish & Tách Buffer chống mất `tracklet.closed` (`edge/publisher.py`):**
  - Giữ riêng **1 slot `latest_update[cam_id]`** cho `mtmc.updates` (latest-frame coalescing mỗi `200 ms`). Khi một `local_id` đóng (`ClosedTrackEvent`), xóa ngay `local_id` đó khỏi `latest_update[cam_id]` chưa gửi (hoặc gửi tuần tự trước `tracklet.closed`).
  - Giữ riêng **`deque(maxlen=200)` chỉ dành cho các sự kiện không được gộp** (`mtmc.lifecycle` `tracklet.closed`, và `mtmc.keyframes` ở M3).
  - Kiểm tra `nc.is_connected` trước khi gọi `await asyncio.wait_for(js.publish(...), timeout=0.5)`; nếu mất kết nối hoặc timeout, ghi log `CV_BUS_001` (rate-limited `10s`) và đẩy bản tin critical vào ring buffer `deque(maxlen=200)`.
- **Prometheus Metrics (`prometheus_client.CollectorRegistry` tách biệt):**
  - Tạo `registry = CollectorRegistry()` riêng cho mỗi `EdgeWorker` (không dùng registry toàn cục).
  - Tham số `metrics_port: int | None = 9101` (`None` khi test trong cùng process). Khi dừng worker, gọi `server.shutdown(); server.server_close()` sạch sẽ.
  - Metrics: `edge_fps` (nhãn `cam_id`), `ingest_corrupt_frames_total` (nhãn `cam_id`), `payload_bytes_total`, `edge_vram_mb` (đo qua `pynvml` theo PID, fallback `torch.cuda.memory_reserved()` rồi `memory_allocated()`).

#### D. Central FastAPI Server (`central/store.py`, `central/consumer.py`, `central/api.py`)
- **Single Ordered Consumer (`central/consumer.py`):**
  - Dùng **1 ordered consumer duy nhất** cho cả `mtmc.updates` và `mtmc.lifecycle`: `await js.subscribe(f"{subject_prefix}.>", stream=stream_name, ordered_consumer=True, deliver_policy=DeliverPolicy.NEW)`. Điều này đảm bảo đúng thứ tự tuyệt đối giữa `update` và `closed`, không replay dữ liệu cũ 1 giờ khi restart, và không dính vòng lặp redeliver vô hạn khi gặp bản tin lỗi `CV_BUS_003` (nếu chuyển sang explicit ACK ở M3+, bắt buộc gọi `await msg.term()` khi gặp `CV_BUS_003`).
  - Dispatch tường minh theo `event_type`:
    - `"tracklet.update"` → cập nhật `TrackStore`.
    - `"tracklet.closed"` → xóa khỏi active store và ghi tombstone.
    - `"edge.heartbeat"` → lưu `last_heartbeat_by_edge[edge_node_id]`, đo độ lệch đồng hồ `|central_recv_ms - ts_ms| > 500` → log `CV_MTMC_003` (rate-limited `10s`).
- **`TrackStore` với Tombstone & Injectable TTL (`central/store.py`):**
  - Lưu `active_tracks: dict[tuple[str, int], CentralTrackRecord]` (`global_id = f"{cam_id}:{local_id}"`, `trail` tối đa `30` điểm dùng `world_xy or foot_xy`, `coord_space`).
  - Lưu **`closed_tombstones: dict[tuple[str, int], int]`** (lưu `end_ts_ms` với thời hạn `track_ttl_ms`): mọi `tracklet.update` có `ts_ms <= tombstone_end_ts_ms` bị bỏ qua ngay lập tức để **không bao giờ làm sống lại track đã đóng**.
  - Cho phép truyền `track_ttl_ms: int = 60_000` (test dùng `2_000`) và `cleanup_interval_sec: float = 5.0` (test dùng `0.5`).
- **`FastAPI` App Factory & Hợp đồng `docs/06` / `docs/09` (`central/api.py`, cổng `8000`):**
  - Dùng `CollectorRegistry()` riêng cho Central (`central_match_latency_ms` kiểu `Histogram`, `active_global_tracks` kiểu `Gauge`, `nats_messages_consumed_total` kiểu `Counter`).
  - `GET /health`: trả `{"status": "ok", "nats_connected": true, "active_global_tracks": ..., "gallery_size": 0}` với HTTP **`200`** khi `nats_connected == True`, và `status: "degraded"` với HTTP **`503`** khi `nats_connected == False` (khớp `CV_API_004` tại `docs/09`).
  - `GET /api/v1/tracks/global`: hỗ trợ `?status=active&cls=...&since_ms=...` (tham số sai kiểu/giá trị không hợp lệ ném `CV_API_001` HTTP `400`). Trả về `{"tracks": [...]}` với mỗi phần tử gồm `global_id`, `cls_name`, `status`, `cam_history`, **`world_path`** (khớp `docs/06` L152), `coord_space`, `last_seen_ms`.
  - `WS /ws/live-map`: đẩy JSON snapshot `5 Hz` gồm `ts_ms`, `active_tracks` (dùng trường `trail` khớp `docs/06` L173), `new_alerts: []`.
  - **Exception Handlers chuẩn `docs/09`:** Đăng ký handler cho `RequestValidationError` (chuyển HTTP `422` mặc định thành **`400` + `CV_API_001`**) và custom `AppError` trả đúng envelope `{"error": {"code", "message", "severity", "retryable", "trace_id", "details"}}`.

#### E. Structured Logging & Error Conventions (`common/logging.py`)
- Xuất JSON 1 dòng ra `stdout`: `ts_iso`, `level`, `service`, `edge_node_id`, `cam_id`, `frame_id`, `trace_id`, `error_code`, `msg`, `latency_ms`, `suppressed_count`, `context`.
- **`scrub_secrets(obj)`:**
  - Dùng regex tổng quát `(?i)\b([a-z][a-z0-9+.-]*://)([^/\s@]+)@` để che user/password/token trong mọi URI (`rtsp://`, `http://`, `https://`, `nats://`, `mqtt://`, `valkey://`, `postgres://`, `redis://`), cùng regex che `Bearer <token>`, `api-key: <token>`, và chuỗi token/JWT dài.
  - Duyệt **đệ quy** qua toàn bộ `dict` và `list` lồng nhau trong `context` để che mọi giá trị có key khớp `(password|passwd|secret|token|api_key|authorization|dsn)` (không phân biệt hoa thường).
- **Rate-limiter (`threading.Lock` + injectable `clock`):**
  - Chỉ áp dụng rate-limit `10.0s` theo `(cam_id, error_code)` **khi `error_code is not None`** (tránh chặn nhầm log `INFO` thông thường).
  - Bảo vệ bộ đếm `suppressed_count` bằng `threading.Lock` và cho phép truyền `clock: Callable[[], float] = time.monotonic` để `test_logging.py` kiểm chứng trong `< 1 ms` không cần `sleep(10)`.

---

## 6. Kiểm thử & Tiêu chí nghiệm thu Milestone M1 (Testing & DoD)

### 6.1. Bộ Unit Tests (`tests/unit/`, chạy `< 5s` không cần GPU/Docker)
1. `test_schemas.py`: Validate Pydantic v2 cho cả 3 event (`schema_version="1.0"`, từ chối bbox sai độ dài, `coord_space`).
2. `test_logging.py`: Kiểm tra `scrub_secrets()` che sạch password/token ở URI (`rtsp/nats/valkey/http`), `Bearer`, `context` lồng nhau; kiểm tra rate-limiter thread-safe với mock `clock` gộp 50 lỗi cùng `(cam_id, error_code)` trong `< 10s` thành 1 dòng + ghi đúng `suppressed_count` và KHÔNG chặn log `INFO` (`error_code=None`).
3. `test_class_mapping.py`: Kiểm tra ánh xạ 6 lớp `VisDrone ↔ COCO` và mã hóa chuẩn (`score=1, class=1` cho 6 lớp; `score=0, class=8` có ID duy nhất cho `7,8,11`; `class=13` cho `ignored_regions`).
4. `test_visdrone_eval_ignore.py`: Kiểm chứng `VisDroneMot2DBox` không crash khi có nhiều `ignored_regions` (`id=-1`) và loại sạch **5 prediction nhỏ nằm trong 1 vùng `ignored_regions` lớn** bằng `IoA > 0.5`.
5. `test_cached_detector.py`: Ghi `list[Detection]` ra `.npz` qua `CachedDetector`, đọc lại khớp 100%, và cache miss khi thay đổi `iou`/`max_det`/`agnostic_nms`/`half`.
6. `test_bytetrack_adapter.py`: Đưa bbox di chuyển vào `VanillaByteTrackAdapter`, xác nhận lọc bỏ `tracker_id == -1`, tách ID độc lập giữa 2 lớp gần nhau (không tráo ID chéo lớp), và phát `ClosedTrackEvent` chính xác qua `tracked_objects` khi quá `lost_track_buffer`.
7. `test_api_and_store.py`: Kiểm tra `TrackStore` tombstone chặn `tracklet.update` trễ (`ts_ms <= end_ts_ms`) không hồi sinh track đã đóng; `edge.heartbeat` được dispatch sạch (không báo `CV_BUS_003`); `GET /health` trả `503` khi mất NATS; `GET /api/v1/tracks/global?since_ms=bad` trả `400` + `CV_API_001` JSON envelope chuẩn `docs/09` và trường `world_path`.

### 6.2. Integration Test Walking Skeleton (`tests/integration/test_walking_skeleton.py`)
- Yêu cầu `MediaMTX` + `NATS JetStream` đang chạy (`docker compose -f ops/docker-compose.yml up -d mediamtx nats`).
- Sinh 2 clip MP4 hộp màu chuyển động (`eval/generate_sample_clips.py`), đẩy qua 2 subprocess `ffmpeg` (`-f rtsp -rtsp_transport tcp`, bọc `try/finally` dọn subprocess chắc chắn) vào `rtsp://localhost:8554/cam_01` & `cam_02`.
- Chạy `EdgeWorker` (inject **`ColorBoxDetector`**, `metrics_port=None`, `read_timeout_ms=1500`) và `Central` (`uvicorn.Server` cổng ephemeral, `stream_name` riêng cho test, `track_ttl_ms=2_000`, `cleanup_interval_sec=0.5`, `metrics_port=None`):
  - Kiểm chứng qua `httpx` + `websockets.connect(...)`: `GET /health` trả `200` (`status == "ok"`), `GET /api/v1/tracks/global` trả về `world_path` cho cả `cam_01` và `cam_02`, `WS /ws/live-map` nhận được snapshot có `trail`.
  - Dừng `ffmpeg`, đợi tối đa ~`4s` và xác nhận TTL eviction đã xóa sạch active tracks.
- Kèm 1 test đánh dấu `@pytest.mark.gpu` (tùy chọn chạy khi có `RTX 5060`) kiểm chứng `UltralyticsDetector` `predict_batch()` trả kết quả hợp lệ trên 2 ảnh thực tế.

### 6.3. Definition of Done (DoD) để đóng Milestone M1
1. `.gitignore` đã bỏ qua `eval/cache/`, `samples/`, `*.npz`; `.venv/bin/python -c "import cv2, ultralytics, trackers, trackeval"` chạy không lỗi.
2. `pytest tests/unit` pass 100%; `ruff check .` sạch lỗi.
3. `pytest tests/integration/test_walking_skeleton.py` pass khi chạy cùng `MediaMTX` + `NATS`.
4. `eval/run_sct_eval.py --config configs/trackers/b0_bytetrack_visdrone.yaml` chạy hoàn tất trên đủ 7 sequences của `VisDrone2019-MOT-val`, sinh detection cache tại `eval/cache/` và file kết quả JSON tại `eval/results/`.
5. Bảng `1. Single-Camera Tracking Ablation` và trạng thái `M1` trong [STATUS.md](../../../STATUS.md) được điền số đo thật (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS`) kèm ghi chú `6 mapped VisDrone classes, IoA>0.5 ignore-masked, Synthehicle deferred to M3`.

---

## 7. Phần để lại cho Builder khi lập Plan & Code (`What's Left to the Builder`)

- Chi tiết cấu trúc hàm nội bộ trong từng module của `common/`, `edge/`, `central/`, `tracking/`, `eval/`.
- Chọn `argparse` hoặc `typer` cho các CLI trong `eval/` và `edge/`.
- Thiết kế màu sắc/tọa độ hộp chuyển động trong `eval/generate_sample_clips.py` sao cho `ColorBoxDetector` nhận diện ổn định sau nén H.264.
- Cập nhật `pyproject.toml`, `.gitignore` và chạy `uv sync` để khóa `uv.lock`.
