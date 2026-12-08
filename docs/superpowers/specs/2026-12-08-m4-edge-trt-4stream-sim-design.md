# Design Spec — Milestone M4: Edge TensorRT Optimization & 4-Stream Batched Simulation

- **Ngày lập:** `2026-12-08`
- **Trạng thái:** `Approved (Passed Round-3 Final Verification — 0 Critical, 0 Major)`
- **Phạm vi:** Milestone `M4` (Tuần 8–9 theo [08 — Evaluation, Testing & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md))
- **Tài liệu nền tảng:** [STATUS.md](../../../STATUS.md) · [LESSONS.md](../../../LESSONS.md) · [02 — Architecture](../../02-ARCHITECTURE.md) · [05 — Edge Optimization & Deployment](../../05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md) · [08 — Evaluation & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md) · [09 — Error Conventions](../../09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md) · [ADR-003](../../adr/ADR-003-rtx5060-blackwell-and-edge-runtime.md) · [M3 Design Spec](./2026-12-08-m3-lazy-reid-central-mtmc-design.md)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Đến hết Milestone `M3` (`edge-mtmc-tracker @ 43d1a91`), hệ thống đã hoàn tất SCT cải tiến (`B0 → E2+CMC`), `LazyQualityGate`, `OnnxReIDEmbedder`/`TorchReIDEmbedder` (`ResNet34-VeRi776`, `-95.86%` Re-ID forward pass, `8.40 KB/s/cam`), `Central MTMC` (`Qdrant`, `ST Graph`, `Online P95 = 6.03 / 6.25 ms`, `Offline E5 IDF1 = 39.18%`), và 2-cam Walking Skeleton.

**Khoảng trống hiện tại trước khi bước sang Rules/UI (`M5`):**
1. Đường nóng Edge mới chạy detector bằng **PyTorch eager (`UltralyticsDetector`)** và Re-ID bằng **`ONNX Runtime`**, chưa dùng **TensorRT `10.x` `FP16`** (và chưa kiểm chứng **`INT8` PTQ** với cổng regression `CV_MODEL_004` `Δ HOTA <= 1.5%`).
2. `edge/ingest.py` mới chỉ giải mã bằng **OpenCV CPU (`VideoCapture`)**, chưa có đường **FFmpeg `NVDEC` (`cuda`)** + **GPU Tensor Preprocess** để đo bảng đối chứng **CPU vs GPU Decode/Preprocess** (`Bảng 4` trong `STATUS.md`).
3. `central/api.py` chưa có entrypoint cấu hình qua env-vars (`NATS_URL`, `QDRANT_URL`, `TOPOLOGY_PATH`, `ST_D_MAX_*`), chưa có histogram độ trễ dành riêng cho `keyframe` với bucket ms (`> 50 ms`) hay `central_rss_mb`, và `ops/` chưa có `Dockerfile.central` + simulation **4 luồng camera đồng thời (`C01..C04`)** để nghiệm thu tải dài (`>= 25 FPS/stream`, `Peak VRAM < 6,656 MiB`, `<= 10 KB/s/cam`, Central `P95 <= 50 ms`, RAM không rò rỉ).

**Mục tiêu kiến trúc của M4 (Option A):**
Biên dịch trực tiếp bằng Python `tensorrt-cu12` (`10.8+`, `< 11`) tương thích CUDA 12.8 (`torch 2.11+cu128` + `onnxruntime-gpu 1.26.0` trên `RTX 5060 sm_120`), cắm `TrtDetector` & `TrtReIDEmbedder` qua `common/trt_runtime.py`, thêm `FFmpeg NVDEC` ingest + GPU preprocess, đóng gói Docker CPU `Central` + 4-stream RTSP `Synthehicle Town01-O-day` (`C01..C04`), đo đủ **Bảng 3** & **Bảng 4** trong `STATUS.md`, và chạy **soak test 15 phút thật** (tham số hóa `--duration-sec` tới 30+ phút).

---

## 2. Phương án cân nhắc, Mục tiêu & Ranh giới

### 2.1. Approaches & Quyết định công nghệ đã chốt
| Hạng mục | Phương án cân nhắc | Lựa chọn đã chốt | Lý do & Ranh giới |
|---|---|---|---|
| **Phạm vi M4** | **Option A:** `TRT FP16` + `INT8` PTQ (`CV_MODEL_004`), `NVDEC` + GPU preprocess, `Dockerfile.central`, 4-stream **15-min soak** (`--duration-sec` tới `1800`).<br>**Option B:** Chỉ `FP16`, bỏ `INT8`, soak 3–5 phút.<br>**Option C:** Option A + ép soak 30 phút cứng. | **Option A** *(User approved)* | Đo đủ cả Bảng 3 (`FP32 / FP16 / INT8`) và Bảng 4 (`OpenCV CPU / NVDEC GPU`) trong `STATUS.md`, vẫn giữ thời lượng soak hợp lý (mặc định 15 phút = 15× `track_ttl_ms=60s`). |
| **Nhánh TensorRT (`C1`)** | **Path A (`tensorrt-cu12==11.5` + `nvidia-modelopt[onnx]`):** Qua dry-run `uv`, `nvidia-modelopt` nâng `onnxruntime-gpu` lên `1.30.0` (CUDA 13) + `cupy-cuda13x`, xung đột pin CUDA 12.8.<br>**Path B (`tensorrt-cu12>=10.8.0,<11` -> `10.16.1.11`):** Resolve sạch 5 package, giữ nguyên `torch cu128` + `ort 1.26.0`, hỗ trợ `sm_120` & `IInt8EntropyCalibrator2` + `BuilderFlag.FP16/INT8`. | **Path B (`tensorrt-cu12>=10.8.0,<11`)** | Không phá vỡ stack CUDA 12.8 đã kiểm chứng ở M1–M3, hỗ trợ đầy đủ `FP16` và `INT8` PTQ mixed-precision trực tiếp qua `trt.Builder` với `builder.create_network(0)` và execution API TensorRT 10 (`execute_async_v3`). |
| **CUDA Buffer & GPU Crop** | `pycuda` + `CV-CUDA` vs **PyTorch CUDA Tensors + `F.interpolate`**. | **PyTorch CUDA Tensors** | `torch 2.11+cu128` có sẵn wheel ổn định trên `sm_120`; tránh hoàn toàn wheel C++ `pycuda` / `CV-CUDA`. |
| **Camera ID 4-Stream Sim (`C3`)** | Dùng `cam_01..cam_04` giả vs dùng trực tiếp **`C01..C04`** khớp `Town01-O-day/topology.yaml`. | **Dùng `C01..C04` cho M4 4-stream; giữ `cam_01..cam_02` cho M1/M2** | Không cần remap sai lệch; `EdgeWorker` và `Central` dùng nguyên `Town01-O-day/topology.yaml` (`4` cam chồng lấn), đồng thời bảo toàn `100%` backward-compatibility cho `tests/integration/test_walking_skeleton.py`. |
| **Checkpoint Re-ID PyTorch `FP32` Baseline** | Chuyển ngược `.onnx` sang PyTorch vs dùng trực tiếp checkpoint PyTorch chính thức **`resnet34_veri776_deploy.pt`** (`85.3 MB`, `HTTP 200` trên HuggingFace `dgwon/resnet-34-veri776`). | **Tải `models/resnet34_veri776_deploy.pt` (`to_rgb=false`) cho benchmark `TorchReIDEmbedder(use_fp16=False)`** | Khớp 100% kiến trúc/trọng số với `models/resnet34_veri776.onnx` đã đo ở M3 (`TorchReIDEmbedder` trong `tracking/reid/embedder.py` đã hỗ trợ tải trực tiếp `.pt`, không cần cài thêm `onnx2torch`). |

### 2.2. Goals (Phải đạt)
1. **G1 — Dependency & Engine Builder (`pyproject.toml`, `.gitignore`, `ops/export_trt.py`):** Ghim `tensorrt-cu12>=10.8.0,<11` + `onnxslim>=0.1.50`; ignore `*.calib`, `models/*.meta.json`, `*.engine.meta.json`; xây CLI xuất ONNX (`YOLO11s` batch-only dynamic axes) và build `.engine` (`FP16` + `INT8` PTQ 500 ảnh) kèm sidecar `<engine>.meta.json`.
2. **G2 — Shared TensorRT 10 Runtime & Backends (`common/trt_runtime.py`, `edge/detectors/trt_detector.py`, `tracking/reid/embedder.py`):** Cài `TrtEngineRunner` với ánh xạ dtype explicit, guard `CV_MODEL_001/002/003/005`, `TrtDetector` parity `|Δ HOTA| <= 0.5%` vs `UltralyticsDetector FP16` trên `VisDrone`, và `TrtReIDEmbedder` parity `min cosine >= 0.995` vs `OnnxReIDEmbedder` trên `Synthehicle`.
3. **G3 — `FFmpeg NVDEC` Ingest & GPU Preprocess (`edge/ingest.py`, `edge/main.py`):** Thêm `FFmpegNVDECRTSPSource` (dùng **`-timeout <us>`** chuẩn RTSP FFmpeg 8.0.1, `uses_monotonic_ts = True`, drain `stderr` chống deadlock 64 KiB, check `CV_INGEST_004`, fallback OpenCV khi codec không hỗ trợ) & `FFmpegNVDECVideoSource`, kèm `preprocess_mode: "gpu" | "cpu"` cho Detector & Re-ID.
4. **G4 — Docker CPU `Central`, Metrics & 4-Stream Config (`central/`, `ops/`, `configs/edge/`):** Bổ sung `create_app_from_env()` trong `central/api.py`, `mtmc_keyframe_process_duration_seconds` Histogram + `central_match_latency_ms` ms-scale buckets + `central_rss_mb` Gauge, `ops/Dockerfile.central` (COPY `common/`, `central/`, `tracking/`, cài `scipy`), `ops/docker-compose.yml` (`qdrant` ở `profiles: ["mtmc", "central"]`, `central-mtmc` ở `profiles: ["central"]`), `ops/prometheus.yml`, `ops/stream_demo.sh --cams 4`, `configs/edge/sim_4cam_trt_fp16.yaml`.
5. **G5 — Benchmark & 15-Min Soak (`eval/bench_edge.py`, `STATUS.md`, `LESSONS.md`, `tests/integration/test_m4_trt_4stream_e2e.py`):** Hoàn tất Bảng 3 & Bảng 4 trong `STATUS.md` và pass soak test 4-stream 15 phút (`>= 25 FPS/stream`, `total_gpu_used_mb < 6,656 MiB`, `<= 10 KB/s/cam`, `Central P95 <= 50 ms`, RAM ổn định).

### 2.3. Non-Goals & Anti-Goals
- **Non-Goals:** Rule State Machines & Demo UI (`M5`); Rust `edge-rs` / Cloudflare (`v2`); Jetson `.engine`; fine-tuning weights.
- **Anti-Goals:**
  - Tuyệt đối không cài `tensorrt-cu13` hay để `nvidia-modelopt` nâng `onnxruntime-gpu >= 1.27.0` phá CUDA 12.8.
  - Không commit `.engine`, `.calib`, hay `*.meta.json`.
  - Không dùng `NetworkDefinitionCreationFlag.EXPLICIT_BATCH` đã bị gỡ hoặc `config.set_calibration_profile()` lỗi trên TRT 10; không dùng `execute_v2` / `get_binding_shape`.
  - Không import `tensorrt` hoặc `torch` ở top-level trong `common/__init__.py`, `common/schemas.py`, `edge/detectors/__init__.py`, hoặc `tracking/reid/` (giữ lazy-import boundary 100%).
  - Không làm hỏng contract `read_process_vram_mb()` đang có unit test (`tests/unit/test_edge_publisher.py:429`) hay phá vỡ `173` unit tests & `3` integration tests hiện có.

---

## 3. Thiết kế Chi tiết từng Thành phần

### 3.1. Shared TensorRT Runtime Helper (`common/trt_runtime.py`)
1. **Lazy Import:** Chỉ import `tensorrt` và `torch` bên trong class/helper khi khởi tạo hoặc chạy runtime; không import `common.trt_runtime` từ `common/__init__.py` hay `common/schemas.py`.
2. **Process-Lifetime Singleton `trt.Logger`:** Duy trì 1 instance `_TRT_LOGGER` sống suốt vòng đời process để tránh UAF nếu `IRuntime`/`ICudaEngine`/`IExecutionContext` bị GC sau logger.
3. **Sidecar Metadata (`<engine_path>.meta.json`):**
   - Ghi trường động từ ONNX/TRT: `input_name` (e.g. `"images"` cho YOLO11s, `"input"` cho ResNet34), `output_names` (`["output0"]` hoặc `["output"]`), `precision` (`"fp16" | "int8" | "int8_mixed"`), `trt_version`, `sm_capability`, `onnx_sha256`, `engine_sha256`, `input_shapes` (`min/opt/max`), `preprocess`.
   - **Fail-closed:** Thiếu file `.engine` / `.meta.json`, deserialize `None`, hoặc sai `engine_sha256` → `AppError(ErrorCode.CV_MODEL_002)`. Lệch `sm_capability` hoặc major `trt_version` → `AppError(ErrorCode.CV_MODEL_001)`. Lỗi CUDA OOM → `torch.cuda.empty_cache()` + `AppError(ErrorCode.CV_MODEL_003)`.
4. **Dtype Mapping & Execution (`TensorRT 10.16` API):**
   - Ánh xạ tường minh `trt.DataType` → `torch.dtype` (`FLOAT -> torch.float32`, `HALF -> torch.float16`, `INT32 -> torch.int32`, `INT64 -> torch.int64`, `UINT8 -> torch.uint8`, `BOOL -> torch.bool`, `INT8 -> torch.int8`; báo lỗi rõ nếu gặp dtype không hỗ trợ). Không truyền `trt.nptype()` vào `torch.empty`.
   - Khi infer `infer(input_tensor: torch.Tensor) -> dict[str, torch.Tensor]`:
     1. Cast `input_tensor` sang `self.input_dtype` (nếu cần) trên CUDA và đảm bảo `.contiguous()`.
     2. Gọi `context.set_input_shape(self.input_name, tuple(input_tensor.shape))` **trước tiên**.
     3. Với từng output tensor, đọc shape động `out_shape = tuple(int(d) for d in context.get_tensor_shape(out_name))` (kiểm tra không còn `-1`). Trích slice contiguous từ buffer GPU preallocated theo `max_shape`: `out_buf = max_buf.view(-1)[:math.prod(out_shape)].view(out_shape)`.
     4. Gán `context.set_tensor_address(self.input_name, int(input_tensor.data_ptr()))` và `context.set_tensor_address(out_name, int(out_buf.data_ptr()))`.
     5. Chạy `ok = context.execute_async_v3(stream_handle=int(stream.cuda_stream))` (fail `RuntimeError` nếu `!ok`) và `stream.synchronize()`, trả `{out_name: out_buf.clone()}`.

---

### 3.2. Export & Quantization CLI (`ops/export_trt.py`)
1. **Network & Builder (`TRT 10.16` chuẩn):**
   - Dùng `network = builder.create_network(0)` (explicit batch mặc định, không dùng `NetworkDefinitionCreationFlag.EXPLICIT_BATCH`).
   - Parse ONNX qua `trt.OnnxParser(network, logger)`.
   - Cấu hình `OptimizationProfile` với `min/opt/max` shapes; gắn qua `config.add_optimization_profile(profile)`. **Không** gọi `config.set_calibration_profile(...)`.
   - Serialize engine: giữ `serialized = builder.build_serialized_network(network, config)`, ép `engine_bytes = bytes(serialized)` ngay lập tức trước khi `IHostMemory` hết scope, ghi atomic qua `.tmp` → `os.replace()`.
2. **YOLO11s (`--task detect`, `models/yolo11s.pt`):**
   - **Batch-Only Dynamic ONNX:** Nếu input là `.pt`, tải model qua `Ultralytics`, đặt `model.model[-1].export = True`, `.eval()`, gọi `torch.onnx.export(..., opset_version=17, dynamo=False, input_names=["images"], output_names=["output0"], dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}})` ở kích thước cố định `(imgsz, imgsz)` (`imgsz % 32 == 0`), xuất trực tiếp vào `--onnx-out` (không tạo file rác cạnh `yolo11s.pt`), chạy `onnxslim.slim` (fallback giữ ONNX thô nếu `onnxslim` cảnh báo). Output cố định `(B, 84, N)` (`N = 8400` tại `640×640`).
   - **Profile:** `min=(1,3,imgsz,imgsz)`, `opt=(4,3,imgsz,imgsz)`, `max=(4,3,imgsz,imgsz)`.
   - **`fp16`:** `config.set_flag(trt.BuilderFlag.FP16)`.
   - **`int8` PTQ & Mixed-Precision Detect Head Fallback:**
     - Dữ liệu calib: quét tối đa `500` ảnh tuần tự từ `--calib-dir` (mặc định `data/prepared/visdrone_mot`), preprocess letterbox + RGB + `/255.0` thành batch `4` đưa qua `EntropyCalibrator2(trt.IInt8EntropyCalibrator2)` (ghi/đọc `.calib` cache).
     - Bật `trt.BuilderFlag.INT8` + `trt.BuilderFlag.FP16`.
     - Với `--mixed-precision-head-fp16`: bật `trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS` và chỉ khóa **Detect Head Conv/DFL Conv & Final Sigmoid** (regex chuẩn đã test trên `yolo11s.pt` `685`-node graph: `r".*/model\.23/((?!.*/conv/).*/Conv(Transpose)?$|dfl/(Softmax|conv/Conv)|Sigmoid$)"`), đồng thời **lọc theo `layer.type`** (bỏ qua `SHAPE`, `GATHER`, `SLICE`, `CONSTANT`, `CONCATENATION`, `SHUFFLE` và chỉ ép precision với op tính toán `CONVOLUTION`/`ACTIVATION`/`SOFTMAX` có output floating-point; fail rõ nếu 0 layer khớp khi bật `--mixed-precision-head-fp16`). Giữ `Sigmoid` / output layer ở `FLOAT`/`HALF` an toàn. Nếu phát hiện `INT8` calibrator gặp lỗi/thoái hóa trên `sm_120` với TRT `10.16`, báo lỗi minh bạch thay vì ngầm trả về engine `FP16`.
3. **Re-ID (`--task reid`, `models/resnet34_veri776.onnx`):**
   - Đọc tên I/O thực tế từ ONNX/network (`input` / `output` kích thước `['batch', 3, 256, 256]` → `['batch', 512]`), bật `FP16`, profile `min=(1,3,256,256)`, `opt=(8,3,256,256)`, `max=(32,3,256,256)`, ghi `.meta.json` với `to_rgb: false` và ImageNet `mean/std`.

---

### 3.3. Backends TensorRT: `TrtDetector` & `TrtReIDEmbedder`

#### `edge/detectors/trt_detector.py` (`TrtDetector(BaseDetector)`)
- Kế thừa `BaseDetector` (`warmup()`, `predict_batch(frames)`), cung cấp `cache_metadata()` (gồm `engine_sha256`, `trt_version`, `precision`, `preprocess_mode`, `imgsz`, `conf_floor`, `iou`, `max_det`, `agnostic_nms`, `class_map_version`) và `cache_key()`.
- Hỗ trợ cả **`model_path`** và **`engine_path`** (nếu truyền cả hai phải khớp nhau; đọc `max_batch` từ `.meta.json` `input_shapes["max"][0]` và tự động **chia chunk `<= max_batch`** bên trong `predict_batch(frames)`). Validate `imgsz % 32 == 0`.
- **Preprocess (`"cpu"` vs `"gpu"`):** Tính thông số letterbox chuẩn Ultralytics (`r = min(imgsz/h, imgsz/w)`, `new_w = round(w*r)`, `new_h = round(h*r)`, `pad_x = round((imgsz - new_w)/2 - 0.1)`, `pad_y = round((imgsz - new_h)/2 - 0.1)`, `gain_x = new_w / w`, `gain_y = new_h / h`).
  - `"cpu"`: OpenCV `resize(INTER_LINEAR)` + `copyMakeBorder(114)` + RGB + `/255.0`.
  - `"gpu"`: Đưa frame `uint8 BGR` lên GPU, flip BGR→RGB, bilinear resize (`torch.nn.functional.interpolate(..., mode="bilinear", align_corners=False, antialias=False)`), pad `114.0/255.0`.
- **Postprocess (Parity 100% với `UltralyticsDetector`):**
  1. Đưa output tensor `(B, 84, N)` về `float32`, transpose thành `(B, N, 84)`.
  2. Với mỗi ảnh `i` trong batch:
     - Lọc các anchor có `scores = cls_probs.amax(dim=1) > conf_floor` (strict `>`, short-circuit `empty_detection()` nếu 0 anchor!).
     - Ánh xạ `COCO_TARGET_CLASSES` qua `coco_to_canonical` (lọc bỏ class ngoài 6 lớp chuẩn).
     - Giới hạn `max_nms = 30_000` top confidence trước NMS.
     - Đổi `(cx, cy, w, h) → (x1, y1, x2, y2)` ở **`float32`** (không chạy `nms` ở `float16`).
     - Chạy `torchvision.ops.nms` (nếu `agnostic_nms=True`) hoặc `torchvision.ops.batched_nms` (`iou_threshold=iou`), lấy `[:max_det]`.
     - Quy đổi ngược tọa độ bằng `(x - pad_x) / gain_x`, `(y - pad_y) / gain_y`, kẹp `[0, orig_w]` / `[0, orig_h]`.
     - Guard `np.isfinite`: nếu có box `NaN/Inf`, log warning `ErrorCode.CV_MODEL_005` và loại bỏ box đó.
- **Tích hợp CLI & Eval:** Đăng ký lazy export `"TrtDetector"` trong `edge/detectors/__init__.py`; hỗ trợ `detector.type: "trt"` (nhận `model_path` hoặc `engine_path`) trong `edge/main.py` (kể cả `--detector trt` trong `_parse_args()`), `eval/run_sct_eval.py`, và `eval/run_mtmc_eval.py` (`_resolve_detector()`).

#### `tracking/reid/embedder.py` (`TrtReIDEmbedder(BaseReIDEmbedder)`)
- Cài `TrtReIDEmbedder` dùng `TrtEngineRunner`, nhận `preprocess_mode: "cpu" | "gpu"`, `max_batch_size` (mặc định `32`), `to_rgb`, `mean`, `std`.
- Implement **`cache_metadata()`** trả về `backend: "trt"`, `reid_model_hash: engine_sha256`, `reid_preprocess_version`, `embedding_dim`, `input_size_hw`, `to_rgb`, `mean`, `std` để `ReIDEmbeddingCache` tách key an toàn.
- Với `"gpu"` trên batch gồm nhiều crop kích thước `(h_i, w_i, 3)` khác nhau: đưa từng crop BGR `uint8` lên GPU → resize riêng từng crop về `(H, W)` (`256×256`) bằng `F.interpolate(..., mode="bilinear", align_corners=False)` → chuẩn hóa màu (`to_rgb`) & `(x/255.0 - mean) / std` → gộp thành batch contiguous `(N, 3, H, W)` trên GPU trước khi đẩy qua `TrtEngineRunner`.
- Sau mỗi micro-batch `<= max_batch_size`, chuyển về `float32` và chuẩn hóa + kiểm tra `CV_MTMC_001` qua `normalize_and_validate_embeddings`.
- Cập nhật `create_reid_embedder(cfg)`: thêm `_TRT_FACTORY_KEYS = _COMMON_FACTORY_KEYS | {"engine_path", "preprocess_mode", "device"}` (từ chối nếu truyền cả `engine_path` và `model_path` khác nhau), nhận `backend: "trt"` hoặc đuôi `.engine`. Đăng ký `TrtReIDEmbedder` trong `tracking/reid/_LAZY_EXPORTS` và giữ zero top-level `tensorrt`/`torch`/`cv2` import.

---

### 3.4. `FFmpeg NVDEC` Ingest (`edge/ingest.py` & `edge/main.py`)
1. **`FFmpegNVDECRTSPSource(FrameSource)`:**
   - Gắn cờ thuộc tính `uses_monotonic_ts = True` trên cả `RTSPThreadedSource` và `FFmpegNVDECRTSPSource`. Cập nhật `edge/main.py:531` kiểm tra `getattr(src, "uses_monotonic_ts", False)` để quy đổi monotonic→epoch timestamp đồng nhất.
   - `_probe_stream_geometry`: chạy `ffprobe -v error -rtsp_transport tcp -timeout <us> -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of json <rtsp_url>` (subprocess timeout `read_timeout_ms / 1000.0 + 2.0`).
   - Lệnh `ffmpeg`: `ffmpeg -nostdin -loglevel error -hwaccel cuda -rtsp_transport tcp -timeout <us> -i <rtsp_url> -vf scale=<W>:<H> -f rawvideo -pix_fmt bgr24 pipe:1` (`<W>,<H>` lấy từ probe; `-timeout <us>` đặt đúng trước `-i`, **không dùng** `-rw_timeout`). Việc khóa `-vf scale=<W>:<H>` đảm bảo kích thước khung hình byte trên `rawvideo pipe:1` luôn đồng bộ với `frame_bytes = W * H * 3` không bị xé khung; nếu ở lần reconnect `ffprobe` trả kích thước mới khác kích thước ban đầu, nguồn cập nhật kích thước mới và `EdgeWorker` ghi nhận sự kiện đổi geometry `CV_INGEST_004` theo `docs/09`.
   - Mở `stderr=PIPE` kèm **1 daemon drain thread riêng** lưu ring buffer 32 dòng log cuối để tránh deadlock 64 KiB pipe khi soak dài 15–30 phút.
   - Đọc đúng `width * height * 3` byte/khung; frame thiếu byte → đếm + log `CV_INGEST_002` và nối lại stream với exponential backoff `1s → 30s` (`CV_INGEST_001`). Hỗ trợ `fallback_to_opencv: bool = True` nếu `ffmpeg -hwaccel cuda` lỗi codec phần cứng.
   - Đóng tiến trình sạch sẽ (`stdout.close()`, `terminate()`, chờ 2s, `kill()`, `wait()`, join threads).
2. **`FFmpegNVDECVideoSource(FrameSource)`:**
   - Đọc file `.mp4` tuần tự deterministic; resolve `fps` qua `fps_override` / `seqinfo.ini` (tái sử dụng `_strip_git_conflict_markers`) / `ffprobe` và `(W, H)` qua `ffprobe`, dùng chung daemon `stderr` drain thread và hỗ trợ `fallback_to_opencv: bool = True` (`VideoFileSource`) nếu `ffmpeg -hwaccel cuda` gặp codec không hỗ trợ NVDEC (như `mp4v`).
3. **Config `edge/main.py`:** Thêm `worker.decoder_backend: "opencv" | "ffmpeg_nvdec"` (mặc định `"opencv"` giữ nguyên hành vi M1–M3).

---

### 3.5. Docker CPU `Central`, Metrics, Telemetry VRAM & 4-Stream Config

#### A. `central/api.py`, `central/consumer.py` & `common/schemas.py`
1. **Env Bootstrap cho Docker (`create_app_from_env()`):**
   - Giữ `create_app(...)` & `app = create_app()` mặc định nguyên vẹn (`2.5 / 4.5 / 0.45`) để mọi test M1–M3 pass không đổi.
   - Bổ sung tham số tùy chọn trên `create_app`: `st_d_max_nominal_m: float = 2.5`, `st_d_max_occluded_m: float = 4.5`, `mtmc_tau_online: float = 0.45` truyền vào `SpatioTemporalGraph` / `OnlineAssociatorConfig`.
   - Thêm factory `create_app_from_env()`:
     - Đọc `NATS_URL`, `QDRANT_URL`, `ENABLE_MTMC`, `TOPOLOGY_PATH`, `TRACK_TTL_MS`, `STREAM_NAME`, `SUBJECT_PREFIX`, `ST_D_MAX_NOMINAL_M` (mặc định **`4.5`** khi env unset), `ST_D_MAX_OCCLUDED_M` (mặc định **`6.5`** khi env unset), `MTMC_TAU_ONLINE` (mặc định **`0.55`** khi env unset).
     - Coi chuỗi rỗng `""` ở `QDRANT_URL` / `TOPOLOGY_PATH` như chưa cấu hình (`None`); nếu `TOPOLOGY_PATH` khác rỗng mà thiếu file/lỗi cú pháp → **fail closed (`CV_MTMC_004`)**.
     - `ops/Dockerfile.central` chạy `uvicorn central.api:create_app_from_env --factory --host 0.0.0.0 --port 8000`.
2. **Metrics Soak Chính Xác (`P50/P95/P99` & `central_rss_mb`):**
   - Sửa buckets của `central_match_latency_ms` trong `central/api.py` sang thang miligiây `(0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 250.0, 500.0)`.
   - Thêm Histogram riêng **`mtmc_keyframe_process_duration_seconds`** (buckets `(0.001, 0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0)`) đo riêng thời gian xử lý sự kiện `tracklet.keyframe` (không bị pha loãng bởi `update`/`heartbeat`).
   - Giữ nguyên tên Gauge **`active_global_tracks`** trên `/metrics`; thêm Gauge **`central_rss_mb`** (đọc RSS tiến trình từ `/proc/self/statm` × `os.sysconf("SC_PAGE_SIZE") / (1024*1024)`, fallback `resource.getrusage`) cập nhật mỗi lần scrape `/metrics` và `/health`, kèm trường tùy chọn `central_rss_mb: float | None = None` trên `HealthResponse` (mặc định `None`, tương thích ngược `M1–M3`).

#### B. `ops/` & `configs/` (`C01..C04`)
- [ops/mediamtx.yml](../../../ops/mediamtx.yml): Giữ `cam_01`, `cam_02`; thêm `C01`, `C02`, `C03`, `C04`.
- [ops/stream_demo.sh](../../../ops/stream_demo.sh): Giữ nguyên hành vi 2-cam cũ khi gọi không đối số hoặc 2 đối số (`cam_01`, `cam_02`); bổ sung chế độ `--cams 4` đẩy 4 input mặc định là `data/prepared/synthehicle/Town01-O-day/{C01,C02,C03,C04}/video.mp4` vào `C01..C04` bằng `-readrate "${STREAM_READRATE:-3.0}"` (**thay thế** `-re`, không đặt cạnh `-re`!) để đẩy `10 FPS` gốc thành **`30 FPS/stream`** thực.
- `ops/Dockerfile.central`: `python:3.12-slim`, COPY `common/`, `central/`, `tracking/` (cần `tracking/reid/embedder.py` vì `common/schemas.py` import codec f16), cài dependencies CPU (`fastapi`, `uvicorn[standard]`, `pydantic`, `nats-py`, `qdrant-client`, `prometheus-client`, `pyyaml`, `numpy`, **`scipy`**) — tuyệt đối **không** cài `torch`, `tensorrt`, `onnxruntime`, `opencv`, `ultralytics`.
- [ops/docker-compose.yml](../../../ops/docker-compose.yml) & `ops/prometheus.yml`:
  - Cập nhật `qdrant` sang `profiles: ["mtmc", "central"]` để `docker compose --profile central up -d` bật đủ `MediaMTX + NATS + Qdrant + Central` (trong khi `--profile mtmc up -d` vẫn giữ nguyên hành vi M3 chỉ bật `MediaMTX + NATS + Qdrant` không có `central-mtmc`!).
  - Service `central-mtmc` đặt trong `profiles: ["central"]`, `build: {context: .., dockerfile: ops/Dockerfile.central}`, bind mount `../data/prepared/synthehicle/Town01-O-day/topology.yaml:/app/config/topology.yaml:ro` (ghi đè được qua `${CENTRAL_TOPOLOGY_HOST_PATH:-../data/prepared/synthehicle/Town01-O-day/topology.yaml}`), env `ENABLE_MTMC=true`, `NATS_URL=nats://nats:4222`, `QDRANT_URL=http://qdrant:6333`, `TOPOLOGY_PATH=/app/config/topology.yaml`, `ST_D_MAX_NOMINAL_M=4.5`, `ST_D_MAX_OCCLUDED_M=6.5`, `MTMC_TAU_ONLINE=0.55`, `TRACK_TTL_MS=60000`, `mem_limit: 2g`.
  - `prometheus` đặt trong `profiles: ["observability"]`, port `:9090`, `extra_hosts: ["host.docker.internal:host-gateway"]` để scrape `central-mtmc:8000/metrics` và Native WSL2 `edge-worker` (`host.docker.internal:9101/metrics`).
- `configs/edge/sim_4cam_trt_fp16.yaml`: 4 camera **`C01..C04`** (`rtsp://localhost:8554/C01..C04`), `worker.target_fps: 30.0`, `worker.decoder_backend: ffmpeg_nvdec`, `detector.type: trt` (`model_path: models/yolo11s_fp16_b4.engine`, `preprocess_mode: gpu`), `tracker` (`type: improved`, `conf_low: 0.15`, `track_activation_threshold: 0.55`), `reid` (`backend: trt`, `model_path: models/resnet34_veri776_fp16.engine`, `preprocess_mode: gpu`, `to_rgb: false`), `lazy_reid` (enabled), `topology_path: data/prepared/synthehicle/Town01-O-day/topology.yaml`.

#### C. VRAM Accounting trên WSL2 (`edge/main.py` & `eval/bench_edge.py`)
- **Giữ nguyên 100% contract của `read_process_vram_mb()`** (NVML per-PID trước, fallback `torch.cuda.memory_reserved` / `allocated`) để test [test_read_process_vram_mb_handles_wsl2_none_used_gpu_memory](../../../tests/unit/test_edge_publisher.py#L429-L444) tiếp tục PASS không sửa đổi.
- **Thêm `read_gpu_device_vram_mb()`:** Dùng `torch.cuda.mem_get_info()` đọc `(total_bytes - free_bytes) / (1024*1024)` (gồm trọn PyTorch + TensorRT `libnvinfer` + `ffmpeg NVDEC` DPB + WSL2 driver overhead).
- `bench_edge.py` & M4 integration test ghi cả **`pipeline_vram_delta_mb`** (`device_used_peak - device_used_idle_baseline`) lẫn **`total_gpu_used_mb`**, và lấy **`total_gpu_used_mb < 6,656 MiB` (`< 6.5 GiB`)** làm cổng PASS phần cứng chính thức trên `RTX 5060 (8,151 MiB)`.

---

### 3.6. Benchmark & 15-Minute Soak Harness (`eval/bench_edge.py`)
1. **`--mode precision` (Điền Bảng 3 trong `STATUS.md`):**
   - **Bước 1 — VisDrone2019-MOT-val SCT & Cổng `CV_MODEL_004`:** Dùng cố định **`e2_nsa_kalman_visdrone`** (`ImprovedSCTTracker`, `use_cmc=false`, tránh nhiễu 53s cold CMC) chạy 3 precision:
     1. `PyTorch FP32` (`detector.type: ultralytics`, **`use_half: false`** — cache key riêng khỏi M1 FP16)
     2. `TRT FP16` (`detector.type: trt`, `models/yolo11s_fp16_b4.engine`)
     3. `TRT INT8` (`detector.type: trt`, `models/yolo11s_int8_b4.engine`, kèm biến thể `mixed_head_fp16` nếu cần)
     - Kiểm tra `HOTA(FP32) - HOTA(INT8) <= 1.5%`; nếu vượt → log `ErrorCode.CV_MODEL_004`, đánh dấu `promoted: false (fallback FP16)`, và thoát với **exit code `2`** khi bật `--strict-gate`.
   - **Bước 2 — `Synthehicle Town01-O-day` MTMC Parity & Re-ID Compute (`eval/run_mtmc_eval.py`):**
     - Đo cosine parity `TrtReIDEmbedder(FP16)` vs `OnnxReIDEmbedder` (`min_cosine >= 0.995`).
     - Giữ cố định **`offline_hac` + `STGraph(4.5m / 6.5m)` + `k-Reciprocal Rerank (E5, tau_cluster=0.55)`** trên `Town01-O-day`, chỉ đổi Detector + Lazy Gate + Re-ID backend:
       1. `PyTorch FP32 (use_half=false)` + **`Every-frame TorchReIDEmbedder(models/resnet34_veri776_deploy.pt, use_fp16=False, to_rgb=false)`**
       2. `TRT FP16` + `LazyQualityGate` + `TrtReIDEmbedder(FP16)`
       3. `TRT INT8` + `LazyQualityGate` + `TrtReIDEmbedder(FP16)`
     - Ghi `MTMC HOTA`, `MTMC IDF1`, `Bandwidth/cam (KB/s)`, `Re-ID Skip %`.
   - **Bước 3 — 4-Stream Batched Throughput & VRAM (`B=4` unthrottled trên `Town01-O-day C01..C04`):** Dùng cùng decoder `VideoFileSource` (OpenCV) cho cả 3 dòng để cô lập thuần túy tốc độ suy luận `FP32` vs `TRT FP16` vs `TRT INT8` (`Edge FPS / Stream` & `Peak GPU VRAM`).
2. **`--mode pipeline` (Điền Bảng 4 trong `STATUS.md`):**
   - Chạy cùng clip `Town01-O-day C01..C04` qua 2 đường ống đầy đủ:
     - **Baseline (`OpenCV CPU + PyTorch FP32`):** `VideoFileSource` + `UltralyticsDetector(use_half=False)` + `TorchReIDEmbedder(models/resnet34_veri776_deploy.pt, use_fp16=False)` + `ImprovedSCTTracker` (đo `decode_ms`, `preprocess+infer+track_ms`, `Peak RAM MB`, `Peak VRAM`).
     - **v1 Target (`FFmpeg NVDEC + GPU Preprocess + TRT FP16`):** `FFmpegNVDECVideoSource` + `TrtDetector(FP16, preprocess_mode="gpu")` + `TrtReIDEmbedder(FP16, preprocess_mode="gpu")` + `ImprovedSCTTracker` (tách rõ `decode_ms`, `preprocess_ms`, `infer_track_ms`, đo tại `B=1` và `B=4`).
   - Ước tính `Max Streams (< 6,656 MiB)` từ `baseline_vram_mb + n * per_stream_delta_mb` đo trực tiếp giữa `B=1` và `B=4`.
3. **`--mode soak` (Live 4-Stream Simulation & Soak Test):**
   - Chạy với `MediaMTX` (`C01..C04` đẩy `Town01-O-day` qua `-readrate 3.0` ở `30 FPS/cam`) + `NATS` + `Qdrant` + `Central` (`--central-url` tới Docker `--profile central` hoặc local ephemeral `central` khi omitted) + `1 Native WSL2 EdgeWorker` (`sim_4cam_trt_fp16.yaml`).
   - `--duration-sec` mặc định **`900`** (15 phút, hỗ trợ **`1800`**), `--sample-interval-sec 10`.
   - Mỗi chu kỳ 10s, lấy mẫu Edge `/metrics` + `read_gpu_device_vram_mb()`, Central `/metrics` (**`mtmc_keyframe_process_duration_seconds`**, **`central_rss_mb`**, **`active_global_tracks`**), và Central `/health` (**`gallery_size`**), ghi time-series vào `eval/results/M4_soak_*.json`.
   - **PASS Gates:** (1) `avg_fps_per_stream >= 25.0` (sau warmup 20s), (2) `peak_total_gpu_used_mb < 6656.0`, (3) `avg_wire_kbps_per_cam <= 10.0`, (4) `central_keyframe_p95_ms <= 50.0`, (5) `central_rss_mb` và `active_global_tracks` ổn định qua nhiều chu kỳ `track_ttl_ms=60s` (không tăng đơn điệu ở nửa sau của soak).

---

## 4. Chiến lược Kiểm thử (`tests/unit` & `tests/integration`)

1. **Unit Tests (Offline, mock TRT/FFmpeg khi không cần runtime):**
   - `tests/unit/test_trt_runtime_and_export.py`: kiểm tra `.meta.json` validation (`CV_MODEL_001/002`), lazy imports (`common`, `edge.detectors`, `tracking.reid` không load `tensorrt`/`torch`/`cv2`), tensor-address API call sequence, `ops/export_trt.py` CLI + 500-img calibration discovery + mixed-precision pattern scoping (chặn `SHAPE/GATHER/SLICE`).
   - `tests/unit/test_trt_detector_and_reid.py`: kiểm tra `TrtDetector` postprocess (`(B, 84, N)`, chunking `> max_batch`, `float32` NMS, Ultralytics `scale_boxes` math, `NaN/Inf` `CV_MODEL_005`), CPU vs GPU preprocess, `TrtReIDEmbedder` (`CV_MTMC_001`, heterogeneous crops, `cache_metadata()`, `create_reid_embedder` strict allowlist).
   - `tests/unit/test_ffmpeg_nvdec_and_bench.py`: kiểm tra `FFmpegNVDECRTSPSource` & `FFmpegNVDECVideoSource` (`-timeout` flag, `-vf scale`, `uses_monotonic_ts`, `ffprobe` parsing, `CV_INGEST_002`, `CV_INGEST_001` backoff, `stderr` drain, `fallback_to_opencv`), `central/api.py` `create_app_from_env()` & new soak metrics (`mtmc_keyframe_process_duration_seconds`, `central_rss_mb`, ms buckets), `eval/bench_edge.py` (`CV_MODEL_004` exit code `2` với `--strict-gate`, JSON schemas).
2. **Integration Test (`tests/integration/test_m4_trt_4stream_e2e.py`, `@pytest.mark.gpu`):**
   - Bỏ qua sạch (`pytest.skip`) nếu thiếu `Town01-O-day` hoặc `.engine`; khi có đủ, đẩy 4 luồng `C01..C04` qua `MediaMTX` → `1 EdgeWorker` (`TrtDetector FP16 + TrtReIDEmbedder FP16 + FFmpeg NVDEC`) → `NATS` → `Qdrant` + `Central` (~20s), kiểm tra đủ `updates` & `keyframes` cả 4 cam, `C01..C04` `coord_space="world"`, `/health == 200`, `total_gpu_used_mb < 6656 MiB`, dọn sạch Qdrant & NATS stream trong `finally`.

---

## 5. Phần còn lại dành cho Builder
- Thiết kế lớp pool/buffer slice nội bộ trong `common/trt_runtime.py`.
- Chuẩn hóa bộ nhớ đệm và logic sampling 500 ảnh cho `EntropyCalibrator2` trong `ops/export_trt.py`.
- Chi tiết stage-copy của `ops/Dockerfile.central` và helper đo time-series JSON trong `eval/bench_edge.py`.
