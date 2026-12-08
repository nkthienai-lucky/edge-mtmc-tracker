# Design Spec — Milestone M3: Lazy Quality-Aware Re-ID & Central MTMC (`E3`–`E5` & `Synthehicle`)

- **Ngày lập:** `2026-12-08` *(Đã qua Round-1, Round-2 & Round-3 Adversarial Audit — 0 Critical, 0 Major, 0 Minor)*
- **Trạng thái:** `Audited (Passed Round-3 Final Verification — 0 Critical, 0 Major) — Pending User Approval`
- **Phạm vi:** Milestone `M3` (Tuần 5–7 theo [08 — Evaluation, Testing & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md))
- **Tài liệu nền tảng:** [01 — PRD & Scope](../../01-PRD-AND-SCOPE.md) · [02 — Architecture](../../02-ARCHITECTURE.md) · [03 — Datasets & Benchmarks](../../03-DATASETS-AND-BENCHMARKS.md) · [04 — Tracking Algorithms](../../04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md) · [06 — Data Contracts & API](../../06-DATA-CONTRACTS-AND-API-SPEC.md) · [08 — Evaluation & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md) · [09 — Error Conventions](../../09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md) · [ADR-001](../../adr/ADR-001-edge-cloud-split-and-lazy-reid.md) · [M2 Design Spec](./2026-12-08-m2-improved-sct-engine-design.md)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Đến hết Milestone `M2` (`edge-mtmc-tracker @ d961bf3`), dự án đã hoàn tất:
- Đường ống 2-camera Walking Skeleton đầu cuối (`MediaMTX → EdgeWorker → NATS JetStream → FastAPI Central`).
- Lõi SCT cải tiến (`C-BIoU`, scale-proportional `NSA Kalman`, `SparseOpticalFlowCMC`, `MOG2MotionGate`, `ImprovedSCTTracker`, factory `create_tracker()`), giảm `-74.8% IDSW` (`238 → 60`) và tăng `AssA` lên `58.14%` trên `VisDrone2019-MOT-val`.
- **Khoảng trống hiện tại:** `Central` mới chỉ gắn `global_id = f"{cam_id}:{local_id}"` trong [central/store.py](../../../central/store.py#L97) — hoàn toàn **chưa có Re-ID embedding**, **chưa có hợp nhất xuyên camera**, `TrackletKeyframeEvent` chưa tồn tại trong [common/schemas.py](../../../common/schemas.py), `EdgeWorker` chưa gửi `mtmc.keyframes`, `Qdrant` chưa được nối vào `central/`, và chưa có dataset đa camera nào (`Synthehicle` đã được lùi từ M1 sang M3).

**Bài toán của Milestone `M3`:**
1. Tại **Edge**, nếu chạy mạng Re-ID trên *mọi box ở mọi frame* (*Every-frame Re-ID*), GPU sẽ bị quá tải khi mở rộng đa luồng và box che khuất/nhỏ sẽ làm bẩn embedding của cả tracklet. Cần cài đặt **`LazyQualityGate`** + **`BaseReIDEmbedder`** (`512-dim`, L2-normalized, `float16` Base64 trên wire) để giảm `≥ 80%` số lần forward Re-ID mà vẫn giữ hoặc tăng độ chính xác.
2. Tại **Central**, cần cài đặt **`QualityWeightedPooler`**, **`SpatioTemporalGraph`** (chặn cả 2 tình huống *Non-Overlapping transition window `[t_min, t_max]`* và *Overlapping ground-plane distance*), **`QdrantVectorGallery`** (Filter-Aware HNSW), **`OnlineMTMCAssociator`** (`P95 ≤ 50 ms`), và **`OfflineMTMCAssociator`** ($k$-Reciprocal Re-ranking + Constrained Complete-Linkage HAC).
3. Chuẩn hóa tập đa camera **`Synthehicle`** (`fubel/synthehicle`) và xây dựng bộ chấm MTMC sạch bản quyền / tương thích **NumPy 2.x** để hoàn thành bảng Ablation Study **`M-Base → E3 → E4 → E5`**.

---

## 2. Phương án đã chọn, Mục tiêu & Ranh giới

### 2.1. Các quyết định kiến trúc đã chốt
| Hạng mục | Phương án cân nhắc | Lựa chọn đã chốt | Lý do & Ranh giới |
|---|---|---|---|
| **Runtime Re-ID tại M3** | **A (Chọn):** Interface `BaseReIDEmbedder` (`512-dim` L2, `f16` wire) chạy **`OnnxReIDEmbedder` / `TorchReIDEmbedder` (`ResNet34-VeRi776`)**, dời `ops/export_trt.py` (`trt.Builder`) sang **M4**.<br>**B:** Build luôn TensorRT `10.8+ .engine` ở M3. | **Phương án A** *(User đã chốt)* | M3 tập trung trọn vẹn vào thuật toán Lazy Re-ID & Central MTMC; mọi model Re-ID vẫn tuân thủ chặt hợp đồng `512-dim float16` và batched single-CUDA-thread để M4 lắp `TensorRTReIDEmbedder` mà không đổi giao diện. |
| **Backbone & Weights Re-ID** | Pretrained **`ResNet34-VeRi776`** (`dgwon/resnet-34-veri776-onnx/resnet34_veri776.onnx` ~85.1 MB / `dgwon/resnet-34-veri776/resnet34_veri776_deploy.pt` ~85.3 MB; VeRi-776 `mAP 72.95%`, `Rank-1 93.56%`). | **`ResNet34-VeRi776` (`512-dim`)** | Khớp bài toán phương tiện `Synthehicle` và **tuyệt đối sạch data leakage** (huấn luyện trên `VeRi-776`, không chạm `Synthehicle`/`CityFlow`). Hỗ trợ thêm `TorchReIDEmbedder` (`PyTorch 2.11+cu128` native `sm_120` FP16) nếu `onnxruntime-gpu` thiếu kernel `sm_120` hoặc rơi về CPU. |
| **Bộ cảnh `Synthehicle`** | Toàn bộ 64 cảnh (`33.5 GB`) vs chọn lọc 2 cảnh chuẩn đại diện đủ 2 cấu hình ST Graph. | **`Town01-N-day`** (6 cam không chồng lấn, `140` GID / `96` cross-cam) + **`Town01-O-day`** (4 cam chồng lấn, `80` GID / `59` cross-cam) thuộc split `train/` | Split `train/` trên `fubel/synthehicle` cung cấp sẵn single-file `gt/gt.txt` mỗi camera (theo wiki chính thức `fubel/synthehicle` dùng cho eval cục bộ), tải gọn `~70 MB` (`1,800` frames @ `10 FPS`/cam), đủ kiểm chứng cả `transition_window` lẫn `ground_plane`. Dễ mở rộng sang `-night`/`-rain` qua YAML. |
| **MTMC Evaluator** | Cài `py-motmetrics` vs cài thuần NumPy/SciPy + `TrackEval` (đã shim NumPy 2.x). | **Thuần NumPy/SciPy + `TrackEval` shim** | `motmetrics` bị gãy trên NumPy `2.x` do `np.asfarray` đã bị xóa ở NumPy 2.0 (repo khóa `numpy>=2.0.0`). Viết `eval/mtmc_metrics.py` theo đúng giao thức camera-offset timeline của `Synthehicle`/`AI City` tính chính xác `MTMC IDF1`, `IDP`, `IDR`, `MOTA`, `total_idsw`, `within_cam_idsw`, `cross_cam_idsw`, đồng thời dùng `TrackEval` tính `MTMC HOTA`, `DetA`, `AssA`. |

### 2.2. Goals (Phải đạt trong M3)
- **G1 — Chuẩn hóa `Synthehicle` & `VideoFileSource` (`eval/prepare_synthehicle.py`, `edge/ingest.py`):** Tải và chuẩn hóa `Town01-N-day` + `Town01-O-day`, làm sạch git conflict markers trong `camera_info/*.txt` & `seqinfo.ini`, dựng phép chiếu CARLA $P = K S E_{0:3,:}$ và homography mặt đất $H_{\text{w}\to\text{i}}, H_{\text{i}\to\text{w}}$, sinh `gt_mtmc.txt` (có kèm canonical `cls_id`) và `topology.yaml` **thuần hình học không rò rỉ GT**, bổ sung `VideoFileSource` tất định cho `.mp4`.
- **G2 — Edge `LazyQualityGate` & `BaseReIDEmbedder` (`tracking/reid/`):** Cài đặt tính điểm $Q_t$ có lọc cứng occlusion/diện tích, 4 trigger (`TRACK_BIRTH`, `OCCLUSION_RECOVERY`, `QUALITY_REFRESH`, `EXIT_ROI`), cơ chế tách pha `evaluate()` vs `commit_keyframe()`, giữ slot riêng cho `EXIT_ROI`, fallback khi đóng track có `keyframes_sent == 0`, extractor ONNX/PyTorch + cache `.npz` (`allow_pickle=False`) cho `eval/`.
- **G3 — Central MTMC Engine (`tracking/mtmc/`):** Cài đặt `QualityWeightedPooler`, `SpatioTemporalGraph` (fail-closed `CV_MTMC_004`), `QdrantVectorGallery` & `InMemoryVectorGallery` (`CV_MTMC_002`), `OnlineMTMCAssociator` (kiểm tra transitive ST trên toàn bộ thành viên `global_id`, phân tách đồng hồ `received_ms` vs `event_ts_ms`, cô lập `tracklet_instance_uid` khi tái sử dụng `local_id`, `P95 ≤ 50 ms`), và `OfflineMTMCAssociator` ($k$-Reciprocal Re-ranking + Constrained Complete-Linkage HAC).
- **G4 — Hợp đồng Dây truyền & Nối thông Edge ↔ NATS ↔ Qdrant ↔ Central (`common/`, `edge/`, `central/`):** Thêm `TrackletKeyframeEvent`, `publisher.queue_keyframe()`, chạy Re-ID trên **đúng 1 CUDA thread** của `EdgeWorker` (kể cả lúc `stop()` flush), nối `OnlineMTMCAssociator` + `QdrantVectorGallery` vào `TrackStore`/`CentralNATSConsumer`/`FastAPI` (giữ `100%` tương thích ngược `M1–M2`, offload Qdrant I/O khỏi asyncio event loop và khỏi `TrackStore._lock`, gom nhóm kết quả REST/WS theo `global_id`), bổ sung 3 endpoint M3 từ [06 — Data Contracts](../../06-DATA-CONTRACTS-AND-API-SPEC.md#L153-L155).
- **G5 — MTMC Evaluator & Ablation `M-Base → E3 → E4 → E5` (`eval/mtmc_metrics.py`, `eval/run_mtmc_eval.py`):** Đánh giá cả 4 cấu hình trên cùng cached detections + `E2` SCT tracklets cố định của `Synthehicle`, kiểm chứng giảm `≥ 80%` Re-ID forward passes, tăng `MTMC IDF1`, đo `Online P95 ≤ 50 ms` với `Qdrant` thật, cập nhật `STATUS.md` & `LESSONS.md`.
- **G6 — Unit & Integration Tests (`tests/unit/` + `tests/integration/test_mtmc_qdrant_e2e.py`):** Đạt 100% pass toàn bộ test cũ (`M1–M2`) và test mới (`M3`) kể cả integration test đa camera qua `NATS + Qdrant` thật.

### 2.3. Non-Goals (Không làm trong M3)
- Không biên dịch TensorRT `.engine` (`ops/export_trt.py`), không chuyển giải mã sang `FFmpeg NVDEC` / `CV-CUDA` / `Kornia` batch GPU warp, không chạy soak test 4 luồng 30 phút (thuộc **M4**).
- Không cài 4 Rule State Machines (Illegal Parking, Intrusion, Loitering, MOD Abandoned) hay `Rerun.io` `.rrd` / Web UI bản đồ (thuộc **M5**).
- Không dùng `edge-rs`, Cloudflare stack, hoặc `gemini-decision-1` (thuộc **v2**).

### 2.4. Anti-Goals (Tuyệt đối cấm)
- **Không import `torchreid`, `fastreid`, `mmdet`, hoặc `py-motmetrics` ở runtime/eval.**
- **Không dùng weights pretrained trên `Synthehicle` hay `CityFlow`** (chặn data leakage tuyệt đối; chỉ dùng `VeRi-776` hoặc ImageNet + `MSMT17` cho person).
- **Không sinh `topology.yaml` bằng cách đọc `gt.txt` hoặc `global_id` thật** (zero GT topology leakage).
- **Không truyền `np.inf` hoặc `NaN` vào `scipy.optimize.linear_sum_assignment` hay `scipy.cluster.hierarchy.linkage`.**
- **Không import nặng (`torch`, `onnxruntime`, `qdrant_client`, `cv2`) một cách eager ở cấp top-level trong `tracking/reid/quality_gate.py` hoặc các module thuần toán của `tracking/mtmc/` (`pooling.py`, `topology.py`, `online_associator.py`, `offline_associator.py`, và lazy-import `qdrant_client` bên trong `QdrantVectorGallery`),** đồng thời giữ PEP 562 lazy exports trong `__init__.py` theo chuẩn M2.
- **Không phá vỡ `113` unit tests và `2` integration tests của `M1–M2`** (mọi tham số mới trên `EdgeWorker`, `_process_batch_sync`, `TrackStore`, `CentralNATSConsumer`, `create_app()` giữ nguyên chữ ký/mặc định cũ; metric mới chỉ đăng ký trên `CollectorRegistry` riêng từng instance).

---

## 3. Chuẩn hóa Tập Dữ liệu `Synthehicle` & Hiệu chuẩn Camera (`eval/` & `edge/ingest.py`)

### 3.1. `VideoFileSource` (`edge/ingest.py`)
`Synthehicle` lưu video đầu vào dạng `out_rgb/video.mp4` (`1920×1080`, `10 FPS`, `1800 frames`), nên cần bổ sung `VideoFileSource(FrameSource)` vào [edge/ingest.py](../../../edge/ingest.py) ngang hàng và cùng vòng đời với `ImageSequenceSource`:
- **Constructor:** `VideoFileSource(video_path: Path | str, cam_id: str, *, fps_override: float | None = None, seqinfo_path: Path | str | None = None, logger: StructuredLogger | None = None)`.
- **Thuộc tính công khai:** `cam_id`, `fps`, `corrupt_frames_count` (y hệt `ImageSequenceSource`).
- **Đọc metadata FPS:** Khi khởi tạo (hoặc `open()`), kiểm tra `video_path.is_file()` (hoặc báo `FileNotFoundError`). Nếu `fps_override is not None`, validate `isfinite` và `0 < fps <= 240.0`; ngược lại nếu truyền `seqinfo_path` hợp lệ (hoặc `video_path.parent.parent / "seqinfo.ini"` tồn tại), đọc `frameRate` (sau khi chạy `sanitize_hf_conflict_text`); ngược lại lấy `cv2.CAP_PROP_FPS` (fallback `10.0` nếu container không ghi).
- **`open()` & `read()` & `close()`:**
  - `open()` mở `cv2.VideoCapture(str(self._video_path))` và kiểm tra `cap.isOpened()` (nếu fail ném `RuntimeError`).
  - `read()` trả `None` nếu chưa `open()` hoặc đã `close()` hoặc tới EOF. Khi `cap.grab()`/`cap.retrieve()` hoặc `cap.read()` trả `ret=True` nhưng `not _is_valid_frame(img)`, tăng `self._corrupt_frames_count`, log `ErrorCode.CV_INGEST_002` và đọc frame tiếp theo (trả `None` khi stream thực sự kết thúc `ret=False`).
  - `frame_id` **1-based (`1..N`)**, `ts_ms = round((frame_id - 1) * 1000.0 / self._fps)` khớp 100% quy ước của `ImageSequenceSource`.
  - `close()` giải phóng `cap.release()` idempotent.

### 3.2. Làm sạch file Hugging Face, Ánh xạ lớp & Phép chiếu CARLA (`eval/prepare_synthehicle.py`, `eval/class_mapping.py`)
1. **Làm sạch marker Hugging Face (`sanitize_hf_conflict_text(raw: str) -> str`):**
   Trên `fubel/synthehicle`, `calibration/.../camera_i.txt` và `seqinfos/.../seqinfo.ini` chứa git conflict markers (`<<<<<<< HEAD ... ======= ... >>>>>>>`). Hàm `sanitize_hf_conflict_text()` tách phần nội dung nằm **sau dòng `=======` và trước dòng `>>>>>>>`** nếu có marker, và validate parse được thành JSON (`camera_i.txt`) hoặc INI `[Sequence]` (`seqinfo.ini`); nếu lỗi ném `ValueError`.
2. **Ánh xạ lớp `SYNTHEHICLE_TO_CANONICAL` trong `eval/class_mapping.py`:**
   - Trong file `gt/gt.txt` chính thức của `Synthehicle` (`train/<scene>/<cam>/gt/gt.txt`, 10 cột MOTChallenge), cột `class` (index `7`, 0-based) nhận các mã lớp phương tiện CARLA/COCO (cụ thể trên `Town01` đã quan sát `class=3` = `car`, và tập phương tiện `Synthehicle` gồm `car, truck, motorbike`).
   - Script `eval/prepare_synthehicle.py` kiểm định mọi `class` xuất hiện trong `gt.txt` qua bảng ánh xạ tường minh `SYNTHEHICLE_TO_CANONICAL` (hỗ trợ cả các mã lớp chuẩn Synthehicle/COCO vehicle `{1: 2 (car), 2: 2 (car), 3: 2 (car), 4: 5 (motorcycle), 6: 3 (truck), 7: 3 (truck), 8: 4 (bus)}` sau khi xác nhận trực tiếp trên file `gt.txt` + `out_bbox/000300.txt` `vehicle_class` thực tải về — ném `ValueError` nếu gặp mã lớp xe lạ chưa ánh xạ).
   - Toàn bộ đầu ra dự đoán của `YOLO11s` và GT trên `Synthehicle` đều được lọc về nhóm phương tiện hợp lệ **`VEHICLE_CANONICAL_CLS_IDS = frozenset({2, 3, 4, 5})`** (`car, truck, bus, motorcycle`) trước khi vào `ImprovedSCTTracker`/Re-ID hoặc khi chấm MTMC (loại bỏ `person`, `bicycle` nếu detector dự đoán nhầm).
3. **Toán học chiếu CARLA (đã kiểm chứng sai số `0.0004 px` trên frame 300 GT của `Synthehicle`):**
   - `extrinsic_matrix` $E \in \mathbb{R}^{4\times 4}$ biến đổi thế giới $\tilde{\mathbf{X}}_w = [X_w, Y_w, Z_w, 1]^T$ sang hệ trục camera CARLA $\mathbf{X}_{\text{carla}} = [x_{\text{fwd}}, y_{\text{right}}, z_{\text{up}}, 1]^T = E \tilde{\mathbf{X}}_w$.
   - Tâm camera trong tọa độ thế giới lấy trực tiếp từ $(x, y, z)$ trong `camera_i.txt` hoặc $E^{-1}[0,0,0,1]^T$.
   - Ma trận đổi trục pinhole $S$ & phép chiếu $P$:
     $$S = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & -1 \\ 1 & 0 & 0 \end{bmatrix}, \quad P = K \, S \, E_{0:3, :} \in \mathbb{R}^{3\times 4}$$
   - **Homography mặt đất tại cao độ $Z_w = z_0$ (`z0 = 0.0` m mặc định cho mặt đường phẳng `Town01`, có hỗ trợ override `ground_z0` theo từng cảnh trong config dataset):**
     $$H_{\text{w}\to\text{i}}(z_0) = \begin{bmatrix} P_{:,0} & P_{:,1} & P_{:,3} + z_0 P_{:,2} \end{bmatrix} \in \mathbb{R}^{3\times 3}, \quad H_{\text{i}\to\text{w}}(z_0) = \left(H_{\text{w}\to\text{i}}(z_0)\right)^{-1}$$
   - **Bảo vệ đường chân trời / phía sau camera (`edge_homography_out_of_bounds_total{cam_id}`):**
     Khi chiếu điểm chân $\mathbf{p} = [u, v, 1]^T$ qua $[x_{\text{hom}}, y_{\text{hom}}, w_{\text{hom}}]^T = H_{\text{i}\to\text{w}}(z_0)\,\mathbf{p}$:
     1. Nếu `not np.isfinite(w_hom)` hoặc $|w_{\text{hom}}| < 10^{-6}$ (tia song song mặt đất / ngay trên đường chân trời) → trả `None` **ngay lập tức** (không chia cho `w_hom`).
     2. Tính $(X_w, Y_w) = (x_{\text{hom}}/w_{\text{hom}}, y_{\text{hom}}/w_{\text{hom}})$, rồi luôn tính vô điều kiện $[x_{\text{fwd}}, y_{\text{right}}, z_{\text{up}}, 1]^T = E [X_w, Y_w, z_0, 1]^T$: nếu `not np.isfinite(x_fwd)` hoặc **`x_fwd <= 0.0`** *(tia giao mặt đất phía sau lưng camera — xảy ra với mọi pixel phía trên đường chân trời)* → trả `None`.
     3. Nếu `!isfinite(X_w, Y_w)` hoặc khoảng cách 2D tới tâm camera $\|(X_w - x_{\text{cam}}, Y_w - y_{\text{cam}})\|_2 > R_{\max}$ (mặc định `max_world_dist_m = 200.0` m) → trả `None` và phía caller tăng counter `edge_homography_out_of_bounds_total.labels(cam_id=...)`.

### 3.3. Cấu trúc chuẩn hóa & Sinh `topology.yaml` không rò rỉ GT
Mỗi cảnh `Synthehicle` sau khi chạy `eval/prepare_synthehicle.py` (dùng `httpx` streaming / atomic `.part` download tương tự `eval/prepare_datasets.py`, **không** đòi thêm `huggingface-hub`) nằm tại `data/prepared/synthehicle/<scene_name>/`:
```text
data/prepared/synthehicle/Town01-N-day/
├── C01/
│   ├── video.mp4
│   ├── gt/gt.txt          # MOTChallenge 10-col từ train/<scene>/C01/gt/gt.txt
│   └── seqinfo.ini        # đã clean conflict marker, frameRate=10, seqLength=1800
├── ... C06/
├── gt_mtmc.txt            # 10 cột: <cam_id>,<global_id>,<frame>,<x>,<y>,<w>,<h>,<world_x>,<world_y>,<cls_id>
├── calibrations/
│   ├── C01.json           # intrinsic_matrix, extrinsic_matrix, H_img_to_world, H_world_to_img, z0, cam_origin_xyz
│   └── ...
└── topology.yaml          # Graph camera + edge [t_min_ms, t_max_ms, mu_ms, sigma_ms] + overlapping pairs
```
- **Lưu ý `gt_mtmc.txt` với box ở đường chân trời:** Nếu `project_foot_to_world()` trả `None` cho 1 box GT trong `gt.txt`, **giữ nguyên box GT đó** trong `gt_mtmc.txt` và ghi `nan,nan` vào cột `world_x,world_y` (tuyệt đối không xóa GT box). `cls_id` ghi canonical integer (`2, 3, 4, 5`).
- **Thuật toán sinh `topology.yaml` thuần hình học (Zero GT Leakage):**
  - Với mỗi camera $c$, lấy mẫu lưới đều trên **toàn bộ ảnh** (ví dụ lưới `16 × 12` điểm `(u, v)` trải khắp `[0..W] × [0..H]`, vì camera đặt thấp/trung có thể nhìn thấy mặt đường ở nửa trên ảnh), giữ lại các điểm có `project_img_to_world(u, v) is not None` và nằm trong bán kính `<= 120.0 m` quanh tâm camera để tạo tập vùng phủ mặt đất $\mathcal{F}_c \subset \mathbb{R}^2$. Tính tâm vùng phủ $\mathbf{m}_c = \text{mean}(\mathcal{F}_c)$ và bán kính vùng phủ $r_c = \max_{\mathbf{p} \in \mathcal{F}_c} \|\mathbf{p} - \mathbf{m}_c\|_2$.
  - **Overlapping Pairs:** Cặp $(u, v)$ ($u < v$) có khoảng cách gần nhất giữa 2 đám mây điểm $\min_{\mathbf{a}\in\mathcal{F}_u, \mathbf{b}\in\mathcal{F}_v} \|\mathbf{a} - \mathbf{b}\|_2 < 10.0\text{ m}$ (hoặc bounding polygon giao nhau) → đưa vào `overlap_pairs`. (Cặp xuất hiện trong `overlap_pairs` vẫn đồng thời được sinh cạnh `transition_edges` dự phòng khi hai tracklet đi qua không trùng thời điểm.)
  - **Non-Overlapping Directed Transition Edges:** Với mọi cặp $(u, v)$, $u \neq v$:
    - Tính khoảng cách giữa 2 tâm vùng phủ $d_{uv} = \|\mathbf{m}_v - \mathbf{m}_u\|_2$.
    - Để đồ thị không bị suy biến thành clique hoàn toàn mất ý nghĩa của kiểm tra `no_topology_edge` khi các camera cách quá xa qua nhiều ngã tư, cho phép cấu hình `max_direct_edge_distance_m: float = 250.0` (chỉ nối cạnh trực tiếp nếu `d_uv <= max_direct_edge_distance_m`, mặc định bao phủ toàn cụm ngã tư lân cận; nếu vượt ngưỡng thì xem như không nối trực tiếp trong 1 hop). *(Ghi chú: với mạng lưới nhỏ `Town01-N` toàn bộ 6 cam trong 1 cụm ngã tư, lưu giá trị `d_uv` vào metadata để unit test và eval có thể kiểm nghiệm cả `no_topology_edge` lẫn `transition_window_violation`.)*
    - Với dải tốc độ xe CARLA hợp lệ $[v_{\min}, v_{\max}] = [2.0\text{ m/s},\ 22.0\text{ m/s}]$, tốc độ danh định $v_{\text{nom}} = 10.0\text{ m/s}$, khoảng cách ranh giới $d_{\text{lo}} = \max(0.0,\ d_{uv} - r_u - r_v)$ và $d_{\text{hi}} = d_{uv} + r_u + r_v$:
      $$t_{\min}^{uv} = \begin{cases} 0, & \text{if } d_{\text{lo}} == 0 \\ \left\lfloor \frac{1000 \cdot d_{\text{lo}}}{v_{\max}} \right\rfloor, & \text{if } d_{\text{lo}} > 0 \end{cases}$$
      $$t_{\max}^{uv} = \max\left(15000,\ \left\lceil \frac{1000 \cdot d_{\text{hi}}}{v_{\min}} \right\rceil\right), \quad \mu_{uv} = \frac{1000 \cdot d_{uv}}{v_{\text{nom}}}, \quad \sigma_{uv} = \max\left(3000.0,\ \frac{t_{\max}^{uv} - t_{\min}^{uv}}{4.0}\right)$$
      *(Giữ chặt $0 \le t_{\min}^{uv} \le t_{\max}^{uv}$ trong YAML để pass `CameraTopology.from_yaml()` Fail-Closed `CV_MTMC_004`; phần nới biên sớm `-overlap_tolerance_ms = -500 ms` cho vùng tiếp giáp/chồng lấn được cộng trừ tại runtime trong `SpatioTemporalGraph.check_pair()`, không ghi số âm vào YAML.)* Tuyệt đối **không đọc `gt.txt`** khi sinh `topology.yaml`.

---

## 4. Tầng Edge — Lazy Quality-Aware Keyframe Re-ID (`tracking/reid/`)

### 4.1. `LazyQualityGate` (`tracking/reid/quality_gate.py`)
Tách rạch ròi bước **chọn ứng viên (`evaluate()`)** khỏi bước **chốt đếm đã gửi (`commit_keyframe()`)** để một vector Re-ID bị lỗi `CV_MTMC_001` không bao giờ làm hỏng trạng thái `keyframes_sent` của track!

- **Enum `TriggerReason` (khớp 100% [06 — Data Contracts](../../06-DATA-CONTRACTS-AND-API-SPEC.md#L65)):**
  `Literal["TRACK_BIRTH", "OCCLUSION_RECOVERY", "QUALITY_REFRESH", "EXIT_ROI"]`
- **Cấu hình `QualityGateConfig` (validate kiểu chặt — cấm `bool`, `min_area_px > 0`, `0 <= min_quality <= 1`, `0 <= occlusion_clear_iou <= occlusion_high_iou <= 1`, `max_keyframes_per_track >= 1`, `refresh_interval_ms >= 0`):**
  - `enabled: bool = True` *(Khi `False` — dùng cho **`M-Base` Every-frame Re-ID** — bỏ qua lọc chất lượng/occlusion/giới hạn số keyframe, chọn mọi track thỏa `bbox_area >= min_area_px` ở mọi frame.)*
  - `min_quality: float = 0.45` ($\tau_Q$)
  - `min_area_px: float = 400.0` (chặn crop quá nhỏ `< 20×20` px)
  - `max_occlusion_iou: float = 0.45` ($\tau_{\text{occ}}$)
  - `weights: tuple[float, float, float, float] = (0.40, 0.35, 0.25, 0.00)` cho `(w_conf, w_occ, w_area, w_sharp)` với $w_i \ge 0$ và $|\sum w_i - 1.0| < 10^{-6}$
  - `area_ref_px_by_class: dict[int, float]` (mặc định `{0: 4608.0, 1: 3072.0, 2: 4096.0, 3: 4096.0, 4: 4096.0, 5: 4096.0}`, fallback `4096.0` cho `cls_id` lạ)
  - `occlusion_high_iou: float = 0.35`, `occlusion_clear_iou: float = 0.15`
  - `quality_improve_delta: float = 0.10`, `refresh_interval_ms: int = 2000`
  - `max_keyframes_per_track: int = 8` ($M_{\max}$)
  - `exit_rois: list[list[tuple[float, float]]] = ()` & `exit_rois_normalized: bool = True`
- **Chữ ký `evaluate()`:**
  ```python
  def evaluate(
      self,
      tracks: Sequence[TrackState],
      *,
      frame_id: int,
      ts_ms: int,
      frame_wh: tuple[int, int] | None = None,
      frame_bgr: np.ndarray | None = None,
  ) -> list[KeyframeCandidate]:
  ```
  *(Kiểm định fail-fast: nếu `w_s > 0.0` mà `frame_bgr is None` → raise `ValueError`; nếu `exit_rois` không rỗng và `exit_rois_normalized=True` mà `frame_wh is None` → raise `ValueError`.)*
- **Công thức $Q_t(i)$ & Cập nhật trạng thái che khuất / `LOST` trước khi skip:**
  1. Tính `occ_iou[i] = max_{j != i} IoU(bbox_i, bbox_j)` trên toàn bộ `tracks` cùng frame (vectorized NumPy, chéo `0`).
  2. Tính `was_lost = (state.last_seen_frame_id is not None and frame_id - state.last_seen_frame_id > 1)` **VÀ** cập nhật `state.last_seen_frame_id = frame_id`.
  3. **Cập nhật cờ che khuất TRƯỚC khi xét điều kiện loại (`M1`):**
     Nếu `occ_iou[i] > occlusion_high_iou` hoặc `trk.is_occluded` hoặc `was_lost`, đặt `state.was_occluded_or_lost = True`.
  4. Lọc cứng: nếu `w * h < min_area_px` hoặc (khi `enabled=True`) `occ_iou[i] > max_occlusion_iou` → skip frame này (nhưng vẫn giữ `was_occluded_or_lost = True` cho lúc thoát che khuất sau!).
  5. Tính điểm:
     $$Q_t(i) = w_c \cdot \text{clip}(c_i, 0, 1) + w_o \cdot (1 - \text{occ\_iou}[i]) + w_a \cdot \min\left(1.0,\ \frac{w_i h_i}{A_{\text{ref}}(\text{cls}_i)}\right) + w_s \cdot S_{\text{sharp}}$$
  6. **Cập nhật ứng viên fallback khi chưa gửi keyframe nào:** Nếu `state.keyframes_sent == 0` và `Q_t(i)` cao hơn `state.best_fallback.quality_score`, cập nhật `state.best_fallback` (và phát tín hiệu cho `EdgeWorker` giữ tối đa **1 crop dự phòng** trong RAM cho `local_id` này, giới hạn tổng RAM pool `max_fallback_crops = 256` per worker).
  7. **Quy tắc bắn trigger & dự trữ slot `EXIT_ROI` (`C5`):**
     - Nếu `Q_t < min_quality`: không bắn.
     - Nếu `exit_rois` có cấu hình và `not state.exit_roi_sent` và `max_keyframes_per_track >= 2`: dự trữ 1 slot cuối cùng cho `EXIT_ROI` (nghĩa là `QUALITY_REFRESH` và `OCCLUSION_RECOVERY` chỉ được chạy khi `keyframes_sent < max_keyframes_per_track - 1`, còn `EXIT_ROI` và `TRACK_BIRTH` được chạy tới `max_keyframes_per_track`). Nếu không có `exit_rois` (hoặc `exit_roi_sent=True`), dùng trọn cả `max_keyframes_per_track` slots.
     - Thứ tự ưu tiên trigger:
       1. `state.keyframes_sent == 0` → **`TRACK_BIRTH`**
       2. `state.was_occluded_or_lost` và `occ_iou[i] <= occlusion_clear_iou` → **`OCCLUSION_RECOVERY`** (khi `commit_keyframe`, đặt `was_occluded_or_lost = False`)
       3. Điểm chân `foot_xy` nằm trong bất kỳ đa giác nào của `exit_rois` và `not state.exit_roi_sent` → **`EXIT_ROI`**
       4. `Q_t >= state.best_sent_quality + quality_improve_delta` **HOẶC** `ts_ms - state.last_sent_ts_ms >= refresh_interval_ms` → **`QUALITY_REFRESH`**
- **Xác nhận sau khi Embedder hợp lệ (`commit_keyframe(local_id, *, ts_ms, quality_score, trigger_reason)`):**
  Chỉ sau khi `extract_batch()` & `normalize_and_validate_embeddings()` thành công (`valid_mask == True`), caller mới gọi `commit_keyframe()` để tăng `state.keyframes_sent += 1`, cập nhật `best_sent_quality`, `last_sent_ts_ms`, xóa `best_fallback` / crop cache tạm của `local_id`.
- **Đóng track (`on_tracks_closed(closed_events)`):**
  Với mỗi `ClosedTrackEvent`:
  - Nếu `state.keyframes_sent == 0` và `state.best_fallback is not None`: trả về `FallbackKeyframeCandidate(..., trigger_reason="QUALITY_REFRESH")`.
  - Trả về map `{local_id: state.keyframes_sent}` hiện tại trước khi xóa sạch state của `local_id` khỏi `LazyQualityGate` (khi caller quyết định gửi được fallback hợp lệ thì cộng thêm `1` vào `TrackletClosedEvent.keyframes_sent`; nếu crop dự phòng đã bị evict khỏi RAM pool do tràn `max_fallback_crops = 256`, phát an toàn `keyframes_sent = 0`).

### 4.2. `BaseReIDEmbedder`, Wire Codec & Validation (`tracking/reid/embedder.py`)
- **Giao diện chuẩn:**
  ```python
  class BaseReIDEmbedder(ABC):
      @property
      @abstractmethod
      def embedding_dim(self) -> int: ...        # 512
      @property
      @abstractmethod
      def input_size_hw(self) -> tuple[int, int]: ...  # (H, W), e.g. (256, 256)
      @abstractmethod
      def warmup(self) -> None: ...
      @abstractmethod
      def extract_batch(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
          """Return (N, 512) float32 L2-normalized embeddings."""
  ```
- **Tiền xử lý crop dùng chung (`extract_bbox_crop` & `preprocess_crops_nchw`):**
  - `extract_bbox_crop(frame_bgr, bbox_xywh)`: kiểm tra `frame_bgr.dtype == np.uint8` 3 kênh BGR, kẹp `[x1, y1, x2, y2]` vào `[0, W] × [0, H]`, nếu `x2 - x1 < 2` hoặc `y2 - y1 < 2` trả `None`.
  - `preprocess_crops_nchw(crops_bgr, input_size_hw, *, to_rgb=True, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`: resize về `(W, H)`, chuẩn hóa ImageNet về `(N, 3, H, W)` `float32`. Tham số hóa `to_rgb`/`mean`/`std` từ config model để khớp chính xác convention của từng checkpoint.
- **Hai backend M3 trên cùng interface:**
  1. `OnnxReIDEmbedder`: Auto-inspect `session.get_inputs()[0].shape`: nếu chiều `batch` là `int` cố định (ví dụ `1`) thì tự kẹp `effective_max_batch = static_batch`, nếu là `str`/`None` thì chia micro-batch `<= max_batch_size` (mặc định `32`); nếu `H, W` là dynamic thì fallback `default_input_size_hw = (256, 256)`. Ở `warmup()` trên Linux/WSL2, gọi `ort.preload_dlls()` (nếu có trong phiên bản ORT đã cài) và chạy 1 dummy tensor forward để kiểm chứng provider thực tế hoạt động (không crash thầm lặng trên `sm_120`).
  2. `TorchReIDEmbedder`: Dùng `torch.amp.autocast("cuda", dtype=torch.float16)` trên `RTX 5060` (`cu128`), hỗ trợ tải checkpoint TorchScript / state-dict `ResNet34-VeRi776` (`resnet34_veri776_deploy.pt`), đảm bảo `model.eval()` và `torch.inference_mode()`.
  - **Kiểm định thực nghiệm model tải về (Pre-ablation Sanity Check):** Trước khi chạy `M-Base → E5`, xác nhận input convention (`RGB` vs `BGR`, normalization) và kiểm tra cosine margin mẫu trên cặp crop cùng xe vs khác xe thực tế của `Town01` (`intra_cos > inter_cos`, `mean_cos < 0.90`).
- **Hậu xử lý & chống Lỗi Im Lặng (`docs/09` `CV_MTMC_001` & §3):**
  - `normalize_and_validate_embeddings(raw: np.ndarray, expected_dim: int = 512) -> tuple[np.ndarray, np.ndarray]`: đánh dấu `valid_mask[i] = False` khi chứa `NaN`/`Inf`, sai `expected_dim`, hoặc $\|\mathbf{v}_i\|_2 < 10^{-6}$.
  - **Wire Base64 float16:**
    - `encode_embedding_f16_b64(vec: np.ndarray) -> str`: `float16` little-endian `<f2` (`1,024 bytes` cho `512-dim` → `1,368` chars Base64).
    - `decode_embedding_f16_b64(b64: str, expected_dim: int = 512) -> np.ndarray`: `base64.b64decode(..., validate=True)`, kiểm tra đúng `expected_dim * 2` bytes, `float32`, hữu hạn, `norm >= 1e-6`, tái chuẩn hóa L2. Lỗi ném `ValueError`.
  - **Phát hiện Embedding Collapse (`docs/09` §3):** `detect_embedding_collapse(embeddings, threshold=0.95) -> tuple[bool, float]` chỉ kích hoạt khi batch có `>= 4` track phân biệt và trung bình cosine cặp $i \neq j$ vượt `threshold`.

### 4.3. Cache Embedding cho Ablation (`tracking/reid/cache.py`)
`ReIDEmbeddingCache` (`.npz` `allow_pickle=False` tại `eval/cache/synthehicle/<scene>/reid_<key>/<cam_id>.npz`):
- Hash `reid_cache_key` bao gồm `det_cache_key + sct_config_hash + reid_model_hash + reid_preprocess_version`.
- Lưu embedding tính sẵn cho **toàn bộ các box thỏa `area >= min_area_px` (kể cả box ứng viên `best_fallback`)** từ lượt chạy `M-Base` để `E3 → E4 → E5` tái sử dụng **100% đồng nhất** mà vẫn đo chính xác số forward pass được tiết kiệm (`reid_forward_passes`, `reid_skip_ratio`).

---

## 5. Tầng Central — MTMC Association Engine (`tracking/mtmc/`)

### 5.1. `QualityWeightedPooler` (`tracking/mtmc/pooling.py`)
- Nhận `mode: Literal["quality_weighted", "uniform_mean"]`, `gamma: float = 3.0`, `expected_dim: int = 512`, `max_samples: int | None = None` *(mặc định **`None` — không giới hạn** để `M-Base` 1,800 frames/track không bị cắt cụt ở 8; đặt `max_samples = 8` tùy chọn nếu muốn giữ trần RAM cố định ở online stream đã bật Lazy Gate)*.
- Trọng số softmax ổn định số học:
  $$w_r = \frac{\exp(\gamma (Q_r - Q_{\max}))}{\sum_{l=1}^{m} \exp(\gamma (Q_l - Q_{\max}))}, \quad \bar{\mathbf{e}}_u = \frac{\sum_{r=1}^{m} w_r \mathbf{e}_r}{\left\|\sum_{r=1}^{m} w_r \mathbf{e}_r\right\|_2}$$
- Nếu vector tổng có norm $< 10^{-6}$ hoặc `NaN`/`Inf`, ném `AppError(ErrorCode.CV_MTMC_001, ...)`.

### 5.2. `SpatioTemporalGraph` (`tracking/mtmc/topology.py`)
- **Schema `TrackletSummary`:**
  Chứa `tracklet_instance_uid`, `cam_id`, `local_id`, `cls_id`, `cls_name`, `start_ts_ms`, `end_ts_ms`, `pooled_embedding`, `best_quality`, `is_occluded`, `world_trajectory: tuple[tuple[int, float, float], ...] = ()` (dãy `(ts_ms, x, y)` đã được lấy mẫu theo chu kỳ `~200–500 ms` hoặc mỗi frame offline để phục vụ khớp đồng thời trên overlapping cameras), `start_world_xy`, `end_world_xy`, `global_id`.
- **Nạp & kiểm định Fail-Closed lúc khởi động (`CV_MTMC_004`):** `CameraTopology.from_yaml(path)` validate cấu trúc YAML, `cam_id`, `0 <= t_min_ms <= t_max_ms`, `sigma_ms > 0`, ma trận `3×3` khả nghịch (`abs(det) > 1e-12`), cấm `NaN`/`Inf`/`bool`, đồng thời chuẩn hóa `overlap_pairs` thành tập đối xứng cả hai chiều `(u, v)` và `(v, u)`. Lỗi bất kỳ ném **`AppError(ErrorCode.CV_MTMC_004, ...)`** để Central thoát ngay khi startup (`Exit 1`).
- **Tách riêng quy tắc Same-Cam Invariant vs Cross-Cam ST (`C1`):**
  1. **Class Compatibility (chạy đầu tiên):** Khi `vehicle_group_compatible=True` (mặc định cho `Synthehicle`), `{car, truck, bus}` tương thích chéo để chống nhấp nháy `car↔truck` giữa góc gần/xa của CARLA, nhưng không ghép `person` với xe hoặc `motorcycle` với `bus/truck`. Nếu không tương thích → trả `allowed=False, reason="class_mismatch"` ngay.
  2. **Same-Camera Temporal Exclusion (`cannot-link` luôn bật ở mọi cấu hình `M-Base/E3/E4/E5`):**
     Nếu `u.cam_id == v.cam_id`:
     - Nếu khoảng thời gian giao nhau ($\max(u.\text{start}, v.\text{start}) \le \min(u.\text{end}, v.\text{end})$) → **`allowed=False, reason="same_cam_overlap"`**.
     - Nếu không giao nhau: chỉ cho phép khi `allow_same_cam_relink=True` (mặc định `False` ở `M-Base/E3`) **VÀ** khoảng trống `gap = later.start_ts_ms - earlier.end_ts_ms <= same_cam_max_gap_ms` → **trả sớm `allowed=True, penalty=0.0, reason="same_cam_relink"`** (không rơi xuống kiểm tra cạnh chéo camera). Ngược lại trả `allowed=False, reason="same_cam_exceeds_gap"`.
  3. **Kiểm tra chéo camera (`u.cam_id != v.cam_id`, chỉ áp dụng khi `use_cross_cam_st=True`, tức `E4/E5`; khi `False` cho `M-Base/E3` trả sớm `allowed=True, penalty=0.0` sau bước 1–2):**
     - **Overlapping Camera Pair (`(u.cam_id, v.cam_id) in overlap_pairs`):**
       - Tìm cặp mẫu `(ts_u, x_u, y_u) ∈ u.world_trajectory` và `(ts_v, x_v, y_v) ∈ v.world_trajectory` có $|ts_u - ts_v| \le \text{max\_sync\_diff\_ms}$ (`500 ms` mặc định) nhỏ nhất (hoặc lấy nhiều cặp đồng thời và dùng trung vị/khoảng cách nhỏ nhất để chống nhiễu 1 frame!).
       - Nếu tìm được cặp đồng bộ thời gian: đặt $d_{\max} = 4.5\text{ m}$ nếu `u.is_occluded or v.is_occluded` ngược lại $2.5\text{ m}$. Nếu $d_{\text{world}} > d_{\max}$ → `allowed=False, reason="overlap_ground_distance_exceeded"`. Ngược lại trả `allowed=True, penalty = (d_world / d_max)^2 ∈ [0, 1]`.
       - Nếu hai tracklet trên cặp overlap *không giao nhau về thời gian* (chênh lệch `> max_sync_diff_ms`): rơi xuống nhánh Transition Edge bên dưới (hoặc kiểm tra khoảng cách di chuyển từ `end_world_xy` sang `start_world_xy` với $v_{\max}$ nếu thiếu edge).
       - Nếu đang trùng thời điểm nhưng cả 2 thiếu `world_trajectory` hợp lệ (do bbox trên đường chân trời trả `None`): không làm phép trừ `None` gây crash; trả về `allowed=True, penalty=0.0` (*neutral pass* dựa vào appearance).
     - **Non-Overlapping Directed Transition Edge:**
       - Xác định thứ tự thời gian (`earlier`, `later`) theo `(start_ts_ms, end_ts_ms, cam_id)`:
         - Nếu hai khoảng thời gian lồng nhau hoàn toàn (e.g., `u=[1000, 9000], v=[2000, 8000]`) trên cặp *non-overlapping* → `allowed=False, reason="non_overlapping_concurrent_interval"`.
         - Đặt `dt = later.start_ts_ms - earlier.end_ts_ms`.
       - Tra cạnh có hướng `earlier.cam_id → later.cam_id`:
         - Không có cạnh và `reject_unconnected_cameras=True` → `allowed=False, reason="no_topology_edge"`.
         - Khi kiểm tra biên dưới: cho phép trừ thêm `early_slack = (overlap_tolerance_ms if edge.t_min_ms == 0 else 0) + clock_skew_slack_ms`, tức kiểm tra `dt ∈ [edge.t_min_ms - early_slack, edge.t_max_ms + clock_skew_slack_ms]`; nằm ngoài → `allowed=False, reason="transition_window_violation"`.
         - Hợp lệ → $P_{\text{time}} = 1 - \exp(-(\Delta t - \mu)^2 / (2\sigma^2)) \in [0, 1]$.

### 5.3. `VectorGallery` (`InMemoryVectorGallery` & `QdrantVectorGallery` — `tracking/mtmc/gallery.py`)
- **Lazy Import `qdrant_client`:** `import qdrant_client` chỉ nằm bên trong `QdrantVectorGallery` (hoặc được inject), không tải khi chỉ import `tracking.mtmc`.
- **Schema Collection `Qdrant` (`mtmc_tracklets`, `Cosine`, `512-dim`):**
  - Point ID: `str(uuid.uuid5(uuid.NAMESPACE_URL, f"mtmc:{tracklet_instance_uid}"))`.
  - Payload: `tracklet_instance_uid`, `tracklet_key` (`f"{cam_id}:{local_id}"`), `global_id`, `cam_id`, `local_id`, `cls_name`, `start_ts_ms`, `end_ts_ms`, `received_ms`, `best_quality`, `is_occluded`.
  - Payload Indexes: `cam_id`, `cls_name`, `end_ts_ms`, `received_ms`, `global_id`, `tracklet_instance_uid`.
- **Truy vấn & Khôi phục Lỗi (`CV_MTMC_002`):**
  - `QdrantClient(..., timeout=1.0)` (timeout ngắn để fail-fast).
  - Nếu bất kỳ thao tác `ensure_collection` / `upsert` / `search` / `delete` tới `Qdrant` lỗi: ghi log `ErrorCode.CV_MTMC_002`, đặt `qdrant_healthy = False` (khiến `GET /health` báo `503 degraded`), và **rơi tự động sang `InMemoryVectorGallery` giữ đồng bộ trong RAM** (shadow gallery) để pipeline không đứt.
  - **Không crash startup khi Qdrant tắt:** `create_app()`/`QdrantVectorGallery.connect()` nếu fail lúc startup thì đánh dấu `qdrant_healthy = False` và chạy chế độ degraded cho tới khi kết nối lại.
  - **Phục hồi & Đồng bộ lại (`reconcile_from_shadow()`):** Định kỳ (trong `_cleanup_loop` hoặc khi probe Qdrant thành công trở lại), xóa toàn bộ collection hoặc reconcile thêm các active `GalleryEntry` từ shadow RAM + xóa các point đã hết TTL trong lúc mất kết nối, rồi mới chuyển `qdrant_healthy = True`.

### 5.4. `OnlineMTMCAssociator` (`tracking/mtmc/online_associator.py`)
- **Cô lập vòng đời tái sử dụng `local_id` (`C5`):**
  Quản lý bộ đếm đơn điệu `_generation[(cam_id, local_id)]` tạo `tracklet_instance_uid = f"{cam_id}:{local_id}#{gen}"`. Khi `mark_closed(cam_id, local_id)` hoặc phát hiện `start_ts_ms` mới sau khi đã đóng, gỡ liên kết active cũ để một xe mới tái sử dụng `local_id` không bao giờ đè embedding vào point Qdrant của xe cũ.
- **Hai hàm tách biệt theo clock domain (`C3`):**
  1. `evict_expired_by_received(now_received_ms: int, ttl_ms: int) -> list[str]`: dùng cho Central Server chạy thực tế (`received_ms`), xóa các tracklet quá `ttl_ms` kể cả khi luồng video đang replay `ts_ms` từ `0`.
  2. `evict_expired_by_event_time(now_event_ts_ms: int) -> list[str]`: dùng cho `eval/run_mtmc_eval.py` (`online_sliding_window`) và unit test dựa trên `now_event_ts_ms - end_ts_ms > delta_window_ms`.
- **Cập nhật trạng thái nhẹ từ `TrackletUpdateEvent` (`C4`):**
  `observe_tracklet_state(cam_id, local_id, cls_id, cls_name, ts_ms, world_xy, is_occluded)` chỉ cập nhật RAM (`end_ts_ms`, `world_trajectory` với giãn cách lấy mẫu tối thiểu `>= 200 ms`, `is_occluded`) mà **không** ghi Qdrant mỗi frame.
- **Quy trình `process_keyframe()` & Chống vi phạm bắc cầu `global_to_tracklets` (`C2`):**
  1. Nếu tracklet instance đã có `global_id`: cập nhật pooled vector & `upsert` gallery, giữ nguyên `global_id` (tránh lật ID trên bản đồ 2D).
  2. Nếu chưa có `global_id`:
     - Truy vấn Top-$K$ (`top_k = 50` mặc định, lọc theo `allowed_cam_ids` và `cls_names`) từ `VectorGallery` (với `top_k` đủ rộng `50` tránh bị các xe vừa xuất hiện vi phạm `t_min` chiếm hết chỗ).
     - Duy trì `self._global_to_instances: dict[str, set[str]]`. Với từng ứng viên `cand_gid` từ tập hits:
       - Kiểm tra `st_graph.check_pair(curr_summary, member_summary, clock_skew_slack_ms=...)` đối với **MỌI thành viên không bị evict** trong `self._global_to_instances[cand_gid]` (chứ không chỉ duy nhất hit vừa trả về!). Nếu **bất kỳ** thành viên nào `allowed=False` → loại `cand_gid`.
       - Lấy `min(cost)` tốt nhất trên cặp hợp lệ với hit cùng `cand_gid`: `cost = d_app + alpha_st * penalty`.
     - Giải gán 1-1 qua `scipy.optimize.linear_sum_assignment` (hỗ trợ cả 1 keyframe lẫn micro-batch `M` tracklet mới cùng lúc), lọc `cost <= tau_online`. Khớp → tái sử dụng `cand_gid`; không khớp → cấp `G{next_id:06d}` mới, thêm vào `_global_to_instances` và `upsert` gallery.
- **Truy vấn tìm kiếm (`search_by_embedding`):** Trả cosine similarity `score = 1.0 - dist` giảm dần cho `POST /api/v1/search/reid`.

### 5.5. `OfflineMTMCAssociator` (`tracking/mtmc/offline_associator.py`)
1. **Ma trận ngoại hình:** $D_{\text{app}}[u, v] = \text{clip}(1.0 - \bar{\mathbf{e}}_u^T \bar{\mathbf{e}}_v,\ 0.0,\ 2.0)$, $D_{\text{app}}[u, u] = 0.0$.
2. **Ma trận `cannot_link` & `P_st`:**
   - Gọi `st_graph.check_pair(u, v, use_cross_cam_st=self.use_spatio_temporal)`: **luôn** đánh dấu `cannot_link` cho `same_cam_overlap` và bất kỳ cặp vi phạm ST (kể cả khi `use_spatio_temporal=False` cho `M-Base`/`E3` — vẫn khóa cùng camera cùng frame!).
3. **Áp `cannot_link` TRƯỚC $k$-Reciprocal Re-ranking (`E5` vs `E4` & Fix M2):**
   - Trong tập lân cận ban đầu của từng đỉnh $i$: lọc `allowed_idx = [j for j in sorted_by_D_app if not cannot_link[i, j]]` (luôn gồm chính $i$). Do đó bất kỳ node nào có ít hơn $k_1$ hoặc $k_2$ láng giềng hợp lệ sẽ **không bao giờ** kéo cặp `cannot_link` ($D_{\text{in}} = 100.0$) vào tập $\mathcal{R}(i, k_1)$ hay bước Local Query Expansion (`k2`).
   - Khi tính Jaccard $D_{\text{jaccard}}[i, j] = 1 - \frac{\sum \min(V_{qe}[i], V_{qe}[j])}{\max(10^{-12}, \sum \max(V_{qe}[i], V_{qe}[j]))}$, luôn kẹp mẫu số `>= 1e-12` để **không bao giờ phát sinh `NaN` (`0/0`)** trên nút cô lập.
4. **Khoảng cách cuối hữu hạn & Constrained Complete-Linkage HAC:**
   - `M_block = 10_000.0` (lớn hơn hẳn $\tau_{\text{cluster}} < 2.0$).
   - Cặp hợp lệ: $D_{\text{final}}[u, v] = (1 - \lambda) D_{\text{app}}[u, v] + \lambda D_{\text{jaccard}}[u, v] + \alpha_{\text{ST}} P_{\text{ST}}[u, v]$.
   - Cặp `cannot_link`: $D_{\text{final}}[u, v] = M_{\text{block}}$.
   - Kiểm chứng `np.isfinite(D_final).all()`, ép đối xứng `0.5 * (D + D.T)` (đường chéo `0.0`), chạy `linkage(squareform(D_final, checks=True), method="complete")` → `fcluster(..., t=tau_cluster, criterion="distance")`.

---

## 6. Hợp đồng Wire, Edge Runtime & Central API (`common/`, `edge/`, `central/`)

### 6.1. Wire & REST Schemas (`common/schemas.py`)
Bổ sung giữ nguyên 100% schema M1–M2:
- **`TrackletKeyframeEvent` (khớp [06 — Data Contracts](../../06-DATA-CONTRACTS-AND-API-SPEC.md#L47-L65)):**
  - `schema_version: Literal["1.0"] = "1.0"`, `event_type: Literal["tracklet.keyframe"] = "tracklet.keyframe"`
  - `cam_id: str`, `local_id: NonBoolInt (ge=1)`, `cls_name: str`, `frame_id: NonBoolInt (ge=1)`, `ts_ms: NonBoolInt (ge=0)`
  - `trigger_reason: Literal["TRACK_BIRTH", "OCCLUSION_RECOVERY", "QUALITY_REFRESH", "EXIT_ROI"]`
  - `quality_score: FiniteFloat (0..1)`, `occlusion_iou: FiniteFloat (0..1)`, `world_xy: Point2D | None = None`
  - `emb_dim: NonBoolInt = Field(default=512, ge=1)`, `emb_dtype: Literal["float16"] = "float16"`, `emb_norm: Literal["l2"] = "l2"`, `emb_b64: str`
  - Dùng `@model_validator(mode="after")` kiểm tra `emb_dim == 512`, độ dài bytes `emb_dim * 2`, `float16` hữu hạn & L2-unit (`norm >= 1e-6`): khi sai phần embedding thì **ném thẳng `AppError(ErrorCode.CV_MTMC_001, ...)`** (giúp Pydantic v2 không bọc thành `ValidationError`, truyền thẳng tới `except AppError:` của `CentralNATSConsumer._dispatch_dict()` để log đúng mã `CV_MTMC_001` thay vì `CV_BUS_003`), còn các field cấu trúc JSON giữ nguyên `ValidationError` → `CV_BUS_003`. Lưu vector đã giải mã ở thuộc tính nội bộ hoặc helper tránh giải mã lặp lại.
- **REST Response / Request Schemas (`docs/06` §3.1):**
  - `LocalTrackletSummary`, `GlobalTrackDetailResponse`
  - `ReIDSearchRequest` (dùng `@model_validator(mode="after")` ném `ValueError` khi `until_ms < since_ms` hoặc `emb_b64` lỗi để FastAPI `RequestValidationError` handler trả chuẩn HTTP `400 CV_API_001`), `ReIDSearchHit` (`score: FiniteFloat` là cosine similarity), `ReIDSearchResponse`
  - `TopologyResponse`

### 6.2. Edge Publisher & Edge Worker (`edge/publisher.py`, `edge/main.py`)
- **`EdgeNATSPublisher.queue_keyframe(ev: TrackletKeyframeEvent)`:** Xếp JSON vào `_critical_queue` (subject `{subject_prefix}.keyframes`, ring buffer `maxlen = 200` chung FIFO với `tracklet.closed`), nên fallback keyframe xếp trước `tracklet.closed` luôn đi trước khi flush. *(Lưu ý: nếu queue tràn `> 200` khi mất NATS dài, keyframe cũ nhất có thể bị đẩy — Central không được giả định `keyframes_received == ClosedTrackEvent.keyframes_sent`.)*
- **`EdgeWorker` (`edge/main.py` — Giữ nguyên 100% tương thích ngược M1–M2):**
  - Tham số mới tùy chọn (mặc định `None`): `reid_embedder`, `lazy_gate_factory`, `topology`.
  - **Không thay đổi kiểu trả về của `_process_batch_sync(packets)`:** vẫn trả `list[tuple[FramePacket, int, list[TrackState], list[ClosedTrackEvent]]]`. Các `TrackletKeyframeEvent` sinh ra trong tick được chứa trong bộ đệm nội bộ theo batch (và fallback keyframe được đẩy vào trước `closed_events` trong `_stage_batch_outputs()`); `ClosedTrackEvent.keyframes_sent` được cập nhật trước khi trả về.
  - **1 CUDA Worker Thread duy nhất:** `start()` chạy `reid_embedder.warmup()` trong `_gpu_executor`. Trong `_process_batch_sync()`, toàn bộ crop được trigger của các camera trong batch được gộp thành **1 batch `1..32`** qua `reid_embedder.extract_batch()`. Chỉ gọi `lazy_gate.commit_keyframe()` cho những index đạt `valid_mask[i] == True` (`M2`); lỗi thì log `CV_MTMC_001` có rate-limit.
  - **Đồng bộ `world_xy` & `coord_space`:** Khi `topology` có hiệu chuẩn cho `cam_id`, `EdgeWorker` chiếu `trk.foot_xy` → `world_xy` (nếu ra `None` → tăng `edge_homography_out_of_bounds_total.labels(cam_id=pkt.cam_id)`), đặt `TrackletUpdateEvent.coord_space = "world"`.
  - **Xử lý Shutdown sạch (`EdgeWorker.stop()` — Fix `M1`):** Trong `stop()`, trên `_gpu_executor` sau `self._flush_all_trackers_sync()`, gọi `on_tracks_closed()` + chạy nốt batch Re-ID fallback (bọc `with suppress(Exception)` khi `reid_embedder` chưa warmup do rollback lỗi `start()`), phát fallback `TrackletKeyframeEvent` trước `TrackletClosedEvent` với đúng `keyframes_sent`, rồi `reset()` các gate & xóa RAM crop buffer.
  - **Prometheus Metrics (đăng ký CHỈ trên `EdgeWorker.registry` `CollectorRegistry` riêng):**
    - `edge_reid_forward_passes_total` (`Counter`, `["cam_id"]`)
    - `edge_reid_skipped_total` (`Counter`, `["cam_id"]`)
    - `edge_reid_collapse_warnings_total` (`Counter`, worker-level hoặc `["cam_id"]`)
    - `edge_homography_out_of_bounds_total` (`Counter`, `["cam_id"]`)

### 6.3. Central Store, Consumer & FastAPI (`central/store.py`, `central/consumer.py`, `central/api.py`)
- **`TrackStore` Aggregation & Ordering (`C3`, `C4`, `C5`, `M3`, `M4`):**
  - Nội bộ vẫn giữ `active_tracks: dict[tuple[str, int], CentralTrackRecord]` để cô lập update/closed/tombstone từng camera, nhưng khi truy vấn ngoài:
    - **`active_count`:** `len({rec.global_id for rec in self.active_tracks.values()})` (2 cam cùng theo dõi `G000001` tính là **1** active global track!).
    - **`query_tracks()` & `build_ws_snapshot()`:** Nhóm theo `global_id`: ghép `cam_history` không trùng liên tiếp theo thời gian, trộn & sắp xếp `(ts_ms, x, y)` vào `world_path`/`trail` (giữ `MAX_TRAIL_POINTS = 30`), lấy bản ghi mới nhất cho `cam_id`/`world_xy` hiện tại.
  - **Chống trộn hệ tọa độ `"world"` vs `"pixel"` (`M4`):** Trong `apply_update()`, nếu `ev.coord_space == "world"` và `obj.world_xy is None` (OOB frame), chỉ cập nhật `last_seen_ms`/`received_ms` mà **không** nhét pixel `foot_xy` vào `trail` (chỉ fallback `foot_xy` khi `ev.coord_space == "pixel"`, hoặc dùng `topology.project_foot_to_world()` tại Central nếu Central có nạp `topology` mà Edge chưa chiếu!).
  - **Cả 4 trường hợp thứ tự bản tin & TTL lịch sử (`M3`):**
    1. `apply_keyframe` tới *trước* `apply_update` (vì track đóng nhanh trong batch hoặc `update` bị coalesced/dropped): vẫn xử lý hợp lệ miễn không vi phạm `closed_tombstones` (`ts_ms <= tombstone_end`), xóa tombstone nếu `ts_ms > tombstone_end`, tạo `LocalTrackletSummary` (với `cls_id` tạm `None` cho tới khi `apply_update` bổ sung) & `GlobalTrackRecord`. Khi `apply_update` tới sau và tạo `CentralTrackRecord` mới cho `(cam_id, local_id)`, **phải đọc `self.local_to_global.get(key)` trước** thay vì ghi đè `f"{cam_id}:{local_id}"`.
    2. `apply_keyframe` tới với `ts_ms < rec.last_seen_ms` (hợp lệ khi `_critical_queue` xả bù sau đứt mạng NATS!): vẫn cho phép gán/cập nhật pooling.
    3. `apply_closed` khi `key not in active_tracks`: vẫn chuyển `LocalTrackletSummary` / `GlobalTrackRecord` sang `"closed"` và gọi `associator.mark_closed()`.
    4. Khi `(cam_id, local_id)` đổi từ provisional `f"{cam_id}:{local_id}"` sang `G000001`, gộp `LocalTrackletSummary` vào `GlobalTrackRecord("G000001")` và xóa bản ghi tạm cũ để không rò ID mồ côi trên REST. Đồng thời `evict_expired()` cũng dọn các `GlobalTrackRecord` đã `"closed"` quá `track_ttl_ms` (`received_ms`) để `GET /api/v1/tracks/global/{global_id}` trả `404 CV_API_002` đúng hạn TTL.
- **Phân tách Lock & Chống Block Asyncio Event Loop (`C2`):**
  - Tuyệt đối **không giữ `TrackStore._lock` khi gọi `QdrantClient` I/O**: chụp nhanh tham số cần thiết dưới lock → gọi Qdrant search/upsert ngoài `TrackStore._lock` → khóa ngắn để commit kết quả vào `TrackStore`.
  - Trong `CentralNATSConsumer._on_nats_message`: gọi `await asyncio.to_thread(self.process_payload, msg.data)` khi MTMC/Qdrant được bật (hoặc luôn chạy qua `to_thread` ở path Qdrant, giữ sync direct `process_payload()` cho unit tests), và bọc `except AppError` trong `_dispatch_dict()` để phân tách lỗi vector **`CV_MTMC_001`** khỏi lỗi schema **`CV_BUS_003`** (khi `TrackletKeyframeEvent` fail kiểm tra `emb_b64`/`emb_dim`, log `ErrorCode.CV_MTMC_001` thay vì `CV_BUS_003` và return `False` không làm sập NATS consumer!).
  - Tương tự, `_cleanup_loop()`, `GET /health` (probe Qdrant), và `POST /api/v1/search/reid` gọi các hàm Qdrant qua `await asyncio.to_thread(...)`.
- **FastAPI Endpoints (`central/api.py`):**
  - `GET /health`: trả `gallery_size = store.gallery_size` thật; nếu cấu hình Qdrant mà `not gallery.is_healthy` (hoặc `not consumer.is_connected`) → trả `503 {"status": "degraded", ...}`.
  - `GET /api/v1/tracks/global/{global_id}`: `404` (`ErrorCode.CV_API_002`) nếu không tồn tại hoặc đã hết TTL.
  - `POST /api/v1/search/reid`: `400` (`ErrorCode.CV_API_001`) nếu `emb_b64` không hợp lệ / `until_ms < since_ms`; `503` (`ErrorCode.CV_MTMC_002`) nếu `associator is None` hoặc gallery lỗi không truy vấn được.
  - `GET /api/v1/cameras/topology`: **tuyệt đối không** raise `CV_MTMC_004` (`P0`, HTTP `500`) trong HTTP handler; khi `topology is None`, trả **`200 OK` với `TopologyResponse(cameras=[], overlap_pairs=[], transition_edges=[])`**.

---

## 7. Đánh giá MTMC (`eval/mtmc_metrics.py`, `eval/run_mtmc_eval.py`) & Tiêu chí Ablation (`M-Base → E3 → E4 → E5`)

### 7.1. Bộ chấm MTMC (`eval/mtmc_metrics.py`)
- **Đầu vào:** `gt_per_cam`, `pred_per_cam`, `seq_lengths` (cùng lọc về `VEHICLE_CANONICAL_CLS_IDS = {2, 3, 4, 5}` trừ khi cấu hình riêng).
- **Camera-Offset Concatenated Timeline:** Camera $k$ có offset $O_k = \sum_{j < k} L_j$, ánh xạ `global_frame_id = O_k + frame_id`.
- **Kiểm tra duy nhất trước khi chấm (`C1`):** Khẳng định trong mỗi `(cam_id, frame_id)` của `pred_per_cam`, không có 2 box nào mang cùng `global_id` (ném `ValueError` tường minh nếu `same_cam_overlap` bị phá).
- **Chỉ số tính ra (không dùng `py-motmetrics`):**
  1. **Frame-level Hungarian:** Với từng frame, xây ma trận chi phí `cost = np.where(iou >= 0.5, 1.0 - iou, 1e6)` (`_DISALLOWED`), lọc hậu nghiệm `iou[r, c] >= 0.5`.
  2. **`MTMC IDF1`, `IDP`, `IDR`:** Tích lũy `cooccur[gt_gid, pred_gid]`, giải gán 1-1 cực đại, xử lý biên `n_gt == 0` / `n_pred == 0` (`1.0` nếu cả hai rỗng, `0.0` nếu một bên rỗng).
  3. **CLEAR MOT & phân rã IDSW:** `MTMC MOTA`, `total_idsw = within_cam_idsw + cross_cam_idsw` (kiểm chứng trong unit test bằng tổng đúng `TrackEval.CLEAR.IDSW` trên chuỗi nối tiếp).
  4. **`MTMC HOTA`, `DetA`, `AssA`:** Dùng `TrackEval` (`eval/trackeval_shim.py`) trên chuỗi MOT nối tiếp đã ánh xạ mọi `class` GT & Pred sau khi lọc xe về **`class=1, conf=1, vis=1`** (khớp hành vi `eval/run_sct_eval.py`, tránh `MotChallenge2DBox` từ chối `class > 1`).
  5. **Sanity Check bắt buộc:** `evaluate_mtmc(gt_per_cam, gt_per_cam)` phải đạt **`IDF1 == 1.0`, `HOTA == 1.0`, `MOTA == 1.0`, `IDSW == 0`**.

### 7.2. Ma trận Ablation `M-Base → E3 → E4 → E5` (`eval/run_mtmc_eval.py`)
- **Nền cố định chung (`YOLO11s` cached detections + `E2 ImprovedSCTTracker`, `use_cmc=false`):** Cả 4 cấu hình chạy trên cùng detections (`VEHICLE_CANONICAL_CLS_IDS`) và cùng tập SCT tracklets trên `Town01-N-day` + `Town01-O-day`.
- **Chế độ đo:**
  - `offline_hac`: Chuẩn chính bảng `M-Base → E5` (`MTMC IDF1`, `MTMC HOTA`, `MOTA`, `total_idsw`, `within_cam_idsw`, `cross_cam_idsw`, `reid_forward_passes`, `reid_skip_ratio`, `bytes_per_cam_per_sec`). Báo cáo kết quả dùng ngưỡng công bằng cố định (và kèm sensitivity check `tau_cluster` cho `E4` vs `E5` để không thiên vị thang điểm `D_jaccard`).
  - `online_sliding_window`: Trộn các sự kiện từ mọi camera **theo đúng thứ tự thời gian `(ts_ms, cam_id, frame_id)`** (dùng min-heap) để kiểm nghiệm `OnlineMTMCAssociator` + `QdrantVectorGallery` thật trên Docker, đo **cả `overall P50/P95/P99 ms` và stratified `gallery_ge_100 P50/P95/P99 ms`** (có cơ chế seed thêm benign gallery items khi cửa sổ đang `< 100` để đo công bằng ngưỡng tải `>= 100`).
- **Tiêu chí KPI & Go/No-Go Diagnostic M3:**
  - `E3` giảm **`>= 80%` số lần forward Re-ID** so với `M-Base`.
  - `E5` tăng **`>= +4.0% MTMC IDF1`** so với `M-Base`.
  - Central Online Associator đạt **`P95 <= 50 ms`** với `Qdrant`.
  - Nếu có chỉ số nào trên thực địa `Synthehicle` chưa đạt mục tiêu (VD: `Town01` CARLA domain gap của `YOLO11s` COCO hoặc `ResNet34-VeRi776`, hay góc xa xe `< 400 px`), ghi chi tiết **Go/No-Go Diagnostic** theo từng cảnh (`Town01-N-day` vs `Town01-O-day`) vào [LESSONS.md](../../../LESSONS.md) và [STATUS.md](../../../STATUS.md).

---

## 8. Kế hoạch Kiểm thử & Phụ thuộc

### 8.1. Tầng 1 — Unit Tests (`tests/unit/`, không GPU, không Docker)
1. `tests/unit/test_lazy_reid_gate.py`: $Q_t$ có trọng số, lọc cứng `min_area_px` / `max_occlusion_iou`, cập nhật `was_occluded_or_lost` *trước* skip & phục hồi từ `LOST` (`frame_id` gap `> 1`), dự trữ slot `EXIT_ROI`, tách `evaluate()` vs `commit_keyframe()`, fallback khi đóng track có `keyframes_sent == 0`, trường hợp crop bị evict, chế độ `enabled=False` (`M-Base`).
2. `tests/unit/test_reid_embedder_and_cache.py`: `extract_bbox_crop`, `preprocess_crops_nchw`, `encode_embedding_f16_b64`/`decode_embedding_f16_b64`, `detect_embedding_collapse`, static batch `1` vs dynamic batch trong `OnnxReIDEmbedder`, `ReIDEmbeddingCache` `.npz` (`allow_pickle=False`).
3. `tests/unit/test_mtmc_pooling_and_topology.py`: `QualityWeightedPooler` (`max_samples=None` vs capped, `CV_MTMC_001`), `SpatioTemporalGraph` (`CV_MTMC_004` fail-closed, `same_cam_overlap` luôn khóa ngay cả khi `use_cross_cam_st=False`, overlapping `world_trajectory` sync check + missing `world_xy` safe fallback, non-overlapping nested intervals + `clock_skew_slack_ms`, `vehicle_group_compatible`), CARLA projection & horizon guard (`None` + không drop GT box).
4. `tests/unit/test_mtmc_online_and_offline.py`: `InMemoryVectorGallery` & mocked `QdrantVectorGallery` (`CV_MTMC_002` + `reconcile_from_shadow`), `OnlineMTMCAssociator` (kiểm tra transitive `global_to_tracklets`, tách `evict_expired_by_received` vs `evict_expired_by_event_time`, cô lập `tracklet_instance_uid` khi tái sử dụng `local_id`), `OfflineMTMCAssociator` (lọc `~cannot_link` TRƯỚC $k_1/k_2$ trên nút cô lập, `0/0` NaN guard, finite `M_block`, 0% vi phạm `cannot-link` trong Complete-Linkage HAC).
5. `tests/unit/test_mtmc_metrics_and_synthehicle.py`: `sanitize_hf_conflict_text`, `evaluate_mtmc(GT, GT) == 1.0`, khớp `total_idsw == TrackEval.CLEAR.IDSW`, phân rã `within_cam_idsw` / `cross_cam_idsw`, bảo vệ duplicate `(cam_id, frame_id, global_id)`, `VideoFileSource` (`open`/`read`/`close`/corrupt/FPS).
6. Mở rộng `tests/unit/test_edge_publisher.py` & `tests/unit/test_api_and_store.py` (tương thích 100% M1–M2 + `mtmc.keyframes`, `stop()` flush fallback, `TrackStore` aggregation theo `global_id`, không trộn `"world"`/`"pixel"`, `CV_MTMC_001` trong consumer, 3 endpoint M3 & `GET /api/v1/cameras/topology` trả `200` rỗng khi thiếu topology, mọi metrics dùng isolated `CollectorRegistry`).

### 8.2. Tầng 2 — Integration Test với Docker `NATS` + `Qdrant` thật (`tests/integration/test_mtmc_qdrant_e2e.py`)
- Dùng helper skip an toàn khi cổng NATS `:4222` hoặc Qdrant `:6333` không mở (tương tự [test_walking_skeleton.py](../../../tests/integration/test_walking_skeleton.py)).
- Cô lập mỗi lần chạy bằng `collection_name = f"test_mtmc_{uuid4}"`, `stream_name` & `subject_prefix` có hậu tố UUID, và dọn xóa cả Qdrant collection lẫn NATS stream trong khối `finally`.
- Xác nhận 3 đối tượng hợp lệ giữa `C01 ↔ C02` gộp đúng `3` `global_id`, cặp sai ST giữ riêng `2` `global_id`, `/api/v1/tracks/global` trả đúng `3` mục đã gom nhóm, `POST /api/v1/search/reid` trả đúng `score` cosine, và `P95 <= 50 ms`.

### 8.3. Phụ thuộc `.venv` & `pyproject.toml`
- Thêm vào [pyproject.toml](../../../pyproject.toml) khi triển khai M3: `onnx>=1.17.0` và `onnxruntime-gpu>=1.20.0` (kiểm chứng `CUDAExecutionProvider` + `ort.preload_dlls()` trên RTX 5060 `sm_120`; nếu thiếu kernel `sm_120`, dùng `TorchReIDEmbedder` trên `torch 2.11+cu128` FP16 làm backend chạy GPU chính và giữ `onnxruntime` cho export/CPU verify). **Không** thêm `py-motmetrics` hay `huggingface-hub` (`httpx` sẵn có dùng tải trực tiếp).
