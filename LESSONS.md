# LESSONS — edge-mtmc-tracker

Append-only engineering log. Định dạng bắt buộc cho mỗi mục: ngày (`YYYY-MM-DD`), phân loại (`SUCCESS` / `WARNING` / `FAILURE`), **What happened**, **Why**, và **Next time**.

> **Quy tắc vận hành:** Mọi lỗi P0/P1, tụt điểm benchmark (`HOTA`/`IDF1`), bẫy phần cứng/CUDA/TensorRT hoặc sự cố production/simulation đều **phải được ghi nhận vào đây** trước khi đóng task hoặc PR.

---

## Pre-Code Research & Environment Verification Notes (`M0` — `2026-12-07`)

*(Các mục dưới đây là kết quả khảo sát môi trường & kiến trúc trước khi viết code; nhật ký sự cố thực thi `M1–M5` được ghi bên dưới mục `Post-Execution Incidents & Benchmarks`.)*

## 2026-12-07 WARNING: `RTX 5060` (`Blackwell sm_120`) yêu cầu CUDA `12.8+` và file `.engine` không mang sang thiết bị khác được

- **What happened:** Kiểm tra phần cứng cục bộ xác nhận GPU là `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, kiến trúc Blackwell `sm_120`), khác với `Jetson Orin` (`sm_87`) hoặc GPU `Ada/Hopper` (`sm_89`/`sm_90`).
- **Why:** Các wheel PyTorch/TensorRT cũ (`< CUDA 12.8`) thiếu kernel `sm_120` sẽ báo lỗi `no kernel image is available for execution on the device`; đồng thời file `.engine` của TensorRT gắn chặt với kiến trúc SM và phiên bản TensorRT lúc biên dịch.
- **Next time:** Dùng `CUDA 12.8+` / `PyTorch 2.7+ (cu128)` / `TensorRT 10.x` trong mọi Dockerfile và venv; dùng **ONNX (`opset 17`)** làm artifact trao đổi chuẩn và luôn build `.engine` tại máy đích bằng `ops/export_trt.py`. (Xem [ADR-003](docs/adr/ADR-003-rtx5060-blackwell-and-edge-runtime.md).)

## 2026-12-07 WARNING: Trần `8,151 MiB` VRAM trên `RTX 5060` buộc phải giữ ngân sách `< 6.5 GiB` khi mô phỏng 4 Edge Node

- **What happened:** Khi mô phỏng nhiều container Edge độc lập trên cùng 1 GPU 8GB (WSL2), mỗi tiến trình TensorRT/PyTorch khởi tạo riêng một CUDA context tốn khoảng `350–600 MiB` VRAM ngay cả trước khi tính weights và frame buffers.
- **Why:** Nhân chia `4` container độc lập cộng với VRAM nền của WSL2/OS display dễ đẩy tổng mức tiêu thụ tiệm cận `8 GiB` và gây lỗi `CUDA out of memory` ngẫu nhiên.
- **Next time:** Đặt trần cứng Peak VRAM `< 6.5 GiB` (`< 6,600 MiB`) trong bài soak test; dùng `YOLO11n/s FP16` + `OSNet-x0_25 FP16`, và nếu mở rộng `>= 6–8` luồng trên 1 GPU thì chuyển sang **Batched Shared Inference Worker** thay vì 1 container = 1 CUDA context. (Xem [05 — Edge Optimization](docs/05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md).)

## 2026-12-07 WARNING: Không sử dụng `DukeMTMC` — ưu tiên `CityFlow`, `Synthehicle`, `Wildtrack`, `MMPTrack`

- **What happened:** Trong quá trình khảo sát benchmark MTMC, `DukeMTMC` vẫn xuất hiện trong nhiều paper cũ nhưng đã bị tác giả thu hồi vĩnh viễn do vi phạm quyền riêng tư và không được phân phối chính thức.
- **Why:** Dùng bộ dữ liệu bị thu hồi gây rủi ro pháp lý, khó tái lập kết quả và thiếu chuẩn mực khi đưa vào portfolio doanh nghiệp (như Smart City / Vin).
- **Next time:** Tuyệt đối loại bỏ `DukeMTMC`; sử dụng `CityFlow` / `Synthehicle` cho Track A (xe cộ) và `Wildtrack` / `MMPTrack` / `AI City People` cho Track B (người). (Xem [03 — Datasets & Benchmarks](docs/03-DATASETS-AND-BENCHMARKS.md).)

## 2026-12-07 WARNING: Bật `CMC` trên camera CCTV cố định có thể gây biến đổi Affine giả và tốn CPU vô ích

- **What happened:** Các tracker hiện đại (`BoT-SORT`, `StrongSORT`) thường bật mặc định Camera Motion Compensation (`CMC` dùng Sparse Optical Flow / ECC) cho mọi cấu hình.
- **Why:** Trên camera cột đèn giao thông hoặc sảnh tòa nhà cố định, nền không chuyển động — nhưng vào giờ cao điểm khi xe chiếm >60% khung hình, điểm đặc trưng có thể bám vào xe đang chạy và tính ra ma trận affine sai lệch cho toàn cảnh, vừa giảm độ chính xác vừa mất thêm vài ms CPU/frame.
- **Next time:** Cấu hình `use_cmc` tách biệt theo từng camera (`true` cho drone/camera lia như `VisDrone-MOT`, `false` mặc định cho CCTV cố định). (Xem [ADR-002](docs/adr/ADR-002-tracker-core-cbiou-nsa-kalman.md).)

## 2026-12-07 WARNING: `INT8` PTQ toàn bộ đồ thị YOLO dễ làm sụt mạnh Recall ở vật thể nhỏ (`VisDrone-MOT`)

- **What happened:** Lượng tử hóa `INT8` đồng loạt cho tất cả các lớp trong YOLO trên ảnh góc cao thường làm méo ngưỡng phân biệt ở các lớp đầu ra regression/classification độ phân giải cao (nhánh P3 cho vật thể nhỏ).
- **Why:** Phân phối activation ở Detect Head có dải động rộng và nhạy cảm với bước lượng tử hóa thô hơn so với backbone.
- **Next time:** Luôn đo đối chiếu `Δ HOTA` giữa `FP16` và `INT8` bằng `TrackEval` trên 500 ảnh calibration đại diện; nếu `Δ HOTA > 1.5%`, ép giữ Detect Head ở `FP16` (Mixed-Precision `INT8 + FP16`). (Xem [05 — Edge Optimization](docs/05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md).)

## 2026-12-07 WARNING: Log vòng lặp Video High-FPS và URL RTSP có nguy cơ lộ mật khẩu & tràn ổ cứng

- **What happened:** Chuỗi kết nối RTSP của camera IP thực tế luôn nhúng trực tiếp username/password (`rtsp://admin:secret@10.0.0.5:554/stream1`), đồng thời vòng lặp video chạy ở `15–30 FPS` nếu log lỗi mỗi frame khi mất mạng sẽ sinh hàng chục nghìn dòng log/phút.
- **Why:** Lỗi kết nối hoặc lỗi giải mã khung hình trên vòng lặp frame xảy ra liên tục nếu không có cơ chế gộp nhóm theo cửa sổ thời gian (*rate-limited aggregation*) và lọc chuỗi nhạy cảm (*credential scrubbing*).
- **Next time:** Mọi logger trong `edge/` và `central/` phải chạy qua `scrub_secrets()` (che `rtsp://***:***@...`, API token, Redis password), xuất JSON có mã lỗi `CV_<SUBSYSTEM>_<NNN>`, và kìm log lỗi trùng lặp theo `(cam_id, error_code)` tối đa 1 log / `10s` kèm `suppressed_count`. (Xem [09 — Error Conventions, Logging & Runbooks](docs/09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md).)

## 2026-12-07 WARNING: Máy phát triển không có `~/.gitconfig` toàn cục — bắt buộc set `user.name`/`user.email` cục bộ cho từng repo

- **What happened:** Kiểm tra môi trường ban đầu cho thấy không tồn tại `~/.gitconfig`, khiến `git commit` mặc định thất bại nếu chưa khai báo danh tính cục bộ.
- **Why:** Cấu hình author được quản lý cục bộ trong từng repo (theo quy ước `ThienKym <nkthien.ai@gmail.com>` đang dùng ở các dự án trước).
- **Next time:** Khi khởi tạo bất kỳ sub-repo mới nào trong `AI-Engineer-CV`, luôn chạy `git config user.name` và `git config user.email` cục bộ ngay sau `git init -b main`.


## 2026-12-07 WARNING: Docker trên WSL2 hiện chỉ có runtime `runc` (chưa có NVIDIA runtime) — chạy GPU Edge Worker native

- **What happened:** Kiểm tra `docker info --format '{{.Runtimes}}'` trên máy phát triển cho thấy Docker chỉ đăng ký `runc` và `io.containerd.runc.v2` (không có `nvidia` runtime), đồng thời môi trường WSL không có quyền `sudo`.
- **Why:** Nếu chạy `docker run --gpus all` hoặc đặt GPU Edge Container trong `docker-compose.yml` khi thiếu `nvidia-container-toolkit`, container sẽ không truy cập được `RTX 5060` và `NVDEC`.
- **Next time:** Chạy **GPU Edge Worker** (Python/Rust `NVDEC` + `TensorRT`) **native trên WSL2** theo mô hình **1 Single-Process Batched Worker**; chỉ dùng Docker cho hạ tầng CPU (`MediaMTX`, `NATS JetStream` / `Valkey`, `Qdrant`, `Prometheus`, `Central Server`). (Xem [ADR-005](docs/adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md).)

## 2026-12-07 WARNING: `CUDA IPC` liên tiến trình bị giới hạn trên WSL2 WDDM so với Linux bare-metal / Jetson

- **What happened:** Nghiên cứu kiến trúc Zero-Copy GPU đa tiến trình (`iceoryx2` / `Zenoh` + `cudaIpcMemHandle_t` + `DLPack`) cho thấy `CUDA IPC` chia sẻ VRAM giữa các process hoạt động chuẩn trên Linux bare-metal và NVIDIA Jetson, nhưng bị giới hạn trên driver WDDM của WSL2.
- **Why:** Mô hình ảo hóa GPU của WSL2 qua `libdxcore` không hỗ trợ đầy đủ mọi cơ chế `cudaIpcOpenMemHandle` giữa hai tiến trình tách biệt như nhân Linux thuần.
- **Next time:** Dùng **Tier 1 (Intra-Process Multi-Stream GPU Zero-Copy)** làm mặc định khi chạy và benchmark trên `RTX 5060 WSL2`; giữ giao diện **Tier 2 (`iceoryx2` + `CUDA IPC` + `DLPack`)** sau cờ cấu hình `ipc_mode` để kích hoạt khi triển khai trên Linux bare-metal / Jetson. (Xem [10 — Zero-Cost Rust/Go/GPU Zero-Copy](docs/10-ZERO-COST-RUST-GO-GPU-ZEROCOPY-ARCHITECTURE.md).)

## 2026-12-07 WARNING: Mọi crate Rust trong CV Edge Node bắt buộc dùng `rustls`, cấm `native-tls` / `openssl-sys`

- **What happened:** Máy cục bộ có `rustc 1.100.0` và `cargo 1.100.0` tại `~/.cargo/bin`, nhưng thiếu `libssl-dev` và `sudo` trên WSL2 (đã từng ghi nhận ở hệ sinh thái `edge-llm-gateway`).
- **Why:** Các crate mạng/MQTT/HTTP mặc định kéo `openssl-sys` sẽ lỗi biên dịch ở bước liên kết header C của OpenSSL.
- **Next time:** Mọi dependency mạng trong `edge-rs` (`rumqttc`, `reqwest`, `tokio-tungstenite`, `sqlx`) bắt buộc bật feature `rustls` và tắt `default-features` nếu có `native-tls`. (Xem [ADR-005](docs/adr/ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md).)


## 2026-12-07 WARNING: `HiveMQ Cloud Free` ngừng hoạt động `31/12/2026` và `Redis 8` dùng `AGPLv3`

- **What happened:** Khảo sát thực tế các dịch vụ messaging cuối 2026 xác nhận **HiveMQ Cloud Free** (Serverless) đóng cửa vĩnh viễn vào `31/12/2026`, còn **Redis 8** đã chuyển sang cấp phép `RSALv2/SSPLv1/AGPLv3`.
- **Why:** Nếu xây hạ tầng Edge-Cloud trên HiveMQ Cloud Free sẽ gãy kết nối ngay cuối 2026; dùng Redis 8 có rủi ro ràng buộc AGPLv3 nếu đóng gói thương mại.
- **Next time:** Dùng **`EMQX Cloud Serverless Free`** (`Spend Limit = 0`, 1M session-min/tháng) cho MQTT Cloud miễn phí, **`NATS` (Apache-2.0, JetStream + Leaf Nodes)** cho Edge-Cloud event bus tự chủ, và **`Valkey` (BSD-3)** thay cho Redis 8 ở hạ tầng cục bộ. (Xem [11 — Final Tech Stack Matrix](docs/11-FINAL-TECH-STACK-DECISION-MATRIX.md).)

## 2026-12-07 WARNING: Ranh giới bản quyền `AGPL-3.0` (`Ultralytics`, `BoxMOT`) và bẫy checkpoint thương mại

- **What happened:** `ultralytics` (YOLO11/YOLO26) và `mikel-brostrom/boxmot` đều mang giấy phép **`AGPL-3.0`** (yêu cầu mua Enterprise License nếu chạy SaaS/Edge đóng nguồn). Ngoài ra, `D-FINE` pretrained `Objects365` kế thừa điều khoản phi thương mại của tập dữ liệu, và `RF-DETR[plus]` dùng `PML 1.0`.
- **Why:** Cài trực tiếp các thư viện AGPL-3.0 hoặc checkpoint hạn chế thương mại vào pipeline sản phẩm sẽ tạo rào cản pháp lý khi thương mại hóa.
- **Next time:** Dùng **`roboflow/supervision` (MIT) + `roboflow/trackers` (Apache-2.0)** + lõi tự cài đặt `C-BIoU/NSA` thay cho `BoxMOT`; tách Detector qua **`BaseDetector` ONNX/TensorRT** để dùng `YOLO11/YOLO26` cho R&D benchmark và chuyển sang **`RT-DETR` / `DEIMv2-Nano (HGNetv2)` / `YOLOX` (Apache-2.0)** trong 1 dòng config khi triển khai thương mại. (Xem [11 — Final Tech Stack Matrix](docs/11-FINAL-TECH-STACK-DECISION-MATRIX.md).)

## 2026-12-07 WARNING: Rủi ro API churn (`kornia-rs`, `kornia-tensorrt`, `usls`), `DeepStream 7.1` trên `sm_120` & `torchreid`/`fastreid` lỗi thời

- **What happened:** Khảo sát thực tế GitHub 2025–2026 cho thấy: (1) `kornia-tensorrt` (`~6` sao) và `usls` (`~500` sao) còn quá non/ít người bảo trì; `kornia-rs` (`v0.2.0`) từng yank bản `0.1.15` do breaking change; (2) `DeepStream 7.1` không hỗ trợ `RTX 5060 sm_120` (bắt buộc `8.0`); (3) `torchreid` và `fastreid` đã ngưng bảo trì nên cài thẳng vào container runtime rất dễ vỡ dependency.
- **Why:** Chọn công nghệ pre-1.0 hoặc framework nghiên cứu cũ vào production hot path gây tốn công sửa FFI/dependency thay vì cải thiện tracking.
- **Next time:** Dùng **`OpenCV`** cho CPU (calib/homography/HUD), **`CV-CUDA` / `Kornia v0.9.x`** cho GPU tensor & VarShape Re-ID crop, **`ONNX Runtime` (`pykeio/ort` v2) / native `TensorRT 10.8+`** cho inference, và xuất Re-ID (`OSNet-AIN` / `ResNet-IBN` / `CLIP-ReID` visual) ra **standalone TRT FP16 `.engine`** (không import `torchreid`/`fastreid` lúc chạy). Ghim chặt `Cargo.lock` nếu dùng `kornia-rs` ở pha `M5+`.

## 2026-12-07 WARNING: `Cloudflare Tunnel` chặn UDP WebRTC & `Qdrant Cloud Free` tự xóa sau 4 tuần idle

- **What happened:** Cloudflare Tunnel miễn phí không proxy được lưu lượng UDP WebRTC thô từ `MediaMTX`; đồng thời `Qdrant Cloud Free` ngủ sau 1 tuần và xóa vĩnh viễn dữ liệu sau 4 tuần không hoạt động.
- **Why:** Đường truyền Tunnel chạy trên HTTP/TCP và gói miễn phí của Qdrant Cloud dọn cluster nhàn rỗi.
- **Next time:** Dùng **`go2rtc` (MSE over WebSocket)** hoặc ghép `MediaMTX` với **`Cloudflare Realtime TURN` (`1,000 GB/tháng` free)** khi stream live qua Tunnel; chạy **`Qdrant` self-host Docker local** (hoặc **`USearch`** embedded) làm Re-ID gallery chính thay vì phụ thuộc cluster cloud miễn phí có TTL xóa.


## 2026-12-07 WARNING: `gemini-decision-1` Free Tier dùng dữ liệu cải thiện sản phẩm & không đặt vào hot path `15–30 FPS`

- **What happened:** Tra cứu đặc tả chính thức của Google `gemini-decision-1` (ra mắt 11/11/2026) cho thấy model hỗ trợ multimodal (`0` output tokens, xác suất hiệu chuẩn) với Free Tier `$0`, nhưng mục *Used to improve our products* trên Free Tier là **`Yes`** (chỉ Paid Tier `$0.10/1M` input tokens mới là `No`).
- **Why:** Đẩy hình ảnh camera thực tế có người/biển số lên Free Tier vi phạm yêu cầu bảo mật; ngoài ra gọi cloud API (`100–500 ms`) ở luồng `15–30 FPS` sẽ phá vỡ real-time.
- **Next time:** Chỉ dùng `gemini-decision-1` làm **Tier-2 Semantic Verifier (`v2 Post-M5` optional)** sau Rule Engine cục bộ (vài chục ca/ngày, fail-open timeout `1,500–2,000 ms` cho crop hoặc `3–5s` cho clip, tắt khi chấm `TrackEval`), và bắt buộc kẹp cờ `PRIVACY_MODE=strict` (chỉ cho phép Free Tier trên dataset public/demo). (Xem [07 — Smart City Analytics](docs/07-SMART-CITY-ANALYTICS-AND-ANTI-FALSE-ALARM.md#36-tier-2-semantic-decision-verifier-gemini-decision-1--optional-v2).)

---

## Post-Execution Incidents & Benchmarks (`M1–M5`)

*(Bắt đầu ghi từ Milestone `M1` khi triển khai mã nguồn và chạy thực nghiệm thực tế.)*

## 2026-12-08 WARNING: `VisDrone2019-MOT-val` dùng `target_id` 0-indexed (`0..N-1`) cho vật thể hợp lệ

- **What happened:** Khi chuẩn hóa 7 sequence thật của `VisDrone2019-MOT-val` bằng `eval/prepare_datasets.py`, cả 7 file annotation đều có track hợp lệ mang `target_id = 0` (`score = 1`, `category ∈ {1, 4}`), làm `eval/class_mapping.py` báo lỗi `Valid VisDrone GT row ... must have target_id >= 1, got 0`.
- **Why:** Thiết kế ban đầu giả định `target_id` của GT hợp lệ bắt đầu từ `1` như `MOTChallenge`, trong khi nhãn gốc `VisDrone2019-MOT` đánh số track theo `0-indexed` (`>= 0`). Ngược lại, xuất trực tiếp `id = 0` vào `gt/gt.txt` lại vi phạm chuẩn 1-indexed của `MOTChallenge` (`MotChallenge2DBox` giả định `id >= 1`, còn distractor `id <= 0` dùng ID tổng hợp `>= 10_000_000`).
- **Next time:** Luôn xác thực bộ chuyển đổi định dạng (`class_mapping.py`) trên dữ liệu thật ngoài bộ fixture tổng hợp; chấp nhận `target_id >= 0` ở đầu vào `VisDrone2019-MOT` (từ chối `< 0`) và **ánh xạ song ánh (`+1` nhất quán toàn sequence khi xuất hiện `target_id == 0` hợp lệ)** để mọi ID xuất ra `gt/gt.txt` luôn `>= 1` theo chuẩn `MOTChallenge`.

## 2026-12-08 WARNING: `nats-py` mặc định `allow_reconnect=True` gây treo startup 120s và lệch `sseq` sau khi restart Memory stream

- **What happened:** Khi kiểm tra audit hệ thống, `nats.connect()` dùng mặc định `allow_reconnect=True`, `max_reconnect_attempts=60`, `reconnect_time_wait=2`, khiến startup bị treo tới 120s nếu NATS đang tắt, và chết hẳn sau outage >120s vì thiếu `closed_cb`. Ngoài ra, khi NATS dùng `StorageType.MEMORY` bị restart, sequence stream reset về `1` trong khi ordered consumer cũ tự phục hồi bằng `BY_START_SEQUENCE` (`old_sseq + 1`), làm nuốt toàn bộ thông điệp mới.
- **Why:** Để thư viện client tự reconnect ngầm tạo trạng thái nửa vời giữa `nats-py` reconnect loop và `JetStream` ephemeral ordered consumer trên stream bộ nhớ không bền vững.
- **Next time:** Luôn truyền `allow_reconnect=False` kèm `connect_timeout=2.0`, dùng chung helper `ensure_jetstream_stream()` trong `common/nats_utils.py`, và gắn `closed_cb` vào `_reconnect_loop()` do ứng dụng tự quản lý để luôn tạo lại stream `MTMC` và ordered subscription `DeliverPolicy.NEW` sau mỗi lần mất kết nối.

## 2026-12-08 WARNING: `asyncio.CancelledError` kế thừa `BaseException` (Python 3.12) & `json.dumps(..., default=str)` làm lọt mật khẩu khỏi `scrub_secrets()`

- **What happened:** Ở Python 3.12, `except Exception:` trong `start()` / `stop()` / `_connect_once()` bỏ sót `asyncio.CancelledError`, làm rò rỉ NATS socket, worker thread và Prometheus WSGI server. Đồng thời, `scrub_secrets()` trước đó chỉ đệ quy qua `str`/`dict`/`list`/`tuple`, nên `Exception`, `set`, `MappingProxyType`, `bytes` đi thẳng tới `json.dumps(..., default=str)` và làm lộ credential nguyên văn; regex cũng sót `GEMINI_API_KEY`, `Authorization: Basic ...` và mật khẩu chứa `@`.
- **Why:** Tin rằng `Exception` bắt mọi ngoại lệ tác vụ và giả định mọi giá trị nhạy cảm trong log đều là chuỗi phẳng hoặc `dict`.
- **Next time:** Luôn bắt `BaseException` (hoặc cô lập từng bước teardown trong `try ... finally` lồng nhau) tại các lifecycle hook bất đồng bộ; cho `scrub_secrets()` đệ quy đầy đủ `Mapping`/`set`/`BaseException`/`bytes`, scrub luôn bên trong fallback `default=` của `json.dumps`, và viết test cho khóa có prefix env, `Basic` auth và ký tự `@` trong userinfo.

## 2026-12-08 WARNING: VisDrone2019-MOT-val M2 Ablation (`B0_internal`, `E1`, `E2`, `E2+CMC`) — `IDSW -74.8%` (`238 → 60`) nhưng `IDF1` (`29.18%` vs `B0` `33.47%`) chưa đạt ngưỡng `+2.0%`: Go/No-Go Diagnostic

- **What happened:** Chạy đủ 5 lượt `eval/run_sct_eval.py` trên **100% cùng bộ detection cache `B0` (`cache_key = "063a048ee68f033f"`, `2,846` frames, `6` lớp ánh xạ, `IoA > 0.5` ignore-masked)**:
  - `B0` (`VanillaByteTrackAdapter`, M1): `HOTA = 31.74%`, `DetA = 18.59%`, `AssA = 55.20%`, `IDF1 = 33.47%`, `MOTA = 21.20%`, `IDSW = 238`, `Frag = 954`, `108.90` cold E2E FPS (`975.24 tracker_fps` cached det).
  - `B0_internal` (`ImprovedSCTTracker` control: `beta1=beta2=0.0, size_ratio_max=None, stage*=0.20, use_nsa_kalman=False, damping=1.0, use_cmc=False`): `HOTA = 28.47%`, `DetA = 14.71%`, `AssA = 55.77%`, `IDF1 = 27.88%` (`0.278846`), `MOTA = 17.23%`, `IDSW = 82`, `Frag = 289`, `942.59 tracker_fps` (`cached det`).
  - `E1` (`+ C-BIoU` $\beta_1=0.50, \beta_2=0.85, \text{size\_ratio\_max}=2.5$): `HOTA = 28.48%`, `DetA = 14.82%`, `AssA = 55.42%`, `IDF1 = 27.89%` (`0.278854`), `MOTA = 17.32%`, `IDSW = 87`, `Frag = 351`, `823.78 tracker_fps` (`cached det`).
  - `E2` (`E1 + NSA Kalman` $\alpha \in [0.15, 4.0], \eta=0.5$): `HOTA = 28.68%`, `DetA = 14.97%`, `AssA = 55.78%`, `IDF1 = 27.86%` (`0.278590`), `MOTA = 17.35%`, `IDSW = 88`, `Frag = 345`, `825.22 tracker_fps` (`cached det`).
  - `E2+CMC` (`E2 + SparseOpticalFlowCMC`, **Run 1 cold CMC**, `cmc_cache_key = "24115c1c5f4013bb"`): **`HOTA = 29.58%`**, `DetA = 15.25%`, **`AssA = 58.14%`**, **`IDF1 = 29.18%`** (`0.291768`), `MOTA = 17.74%`, **`IDSW = 60`**, `Frag = 313`, **`49.44 tracker_fps`** (`cmc_ms = 52,952.1`, `sct_ms = 4,609.7`); **Run 2 warm CMC** đạt `620.88 tracker_fps` (`cmc_ms = 0.0`) và khớp **100% từng chữ số** ở mọi metric trên cả 7 sequence.
  - Theo từng sequence (`B0` → `B0_internal` → `E2+CMC`):
    - `uav0000086_00000_v` (ít lia, `all-frame mean_shift=1.85 px`): `HOTA 28.75→27.73→26.79%`, `IDF1 34.25→32.19→31.45%`, `IDSW 38→20→24`
    - `uav0000117_02622_v` (`all-frame mean_shift=5.72, max=73.09 px`): `HOTA 30.41→27.30→29.59%`, `AssA 51.19→53.02→57.76%`, `IDF1 32.01→27.29→30.43%`, `IDSW 33→9→4`
    - `uav0000137_00458_v` (`all-frame mean_shift=9.11, max=80.85 px`): `HOTA 37.02→32.67→33.93%`, `AssA 62.10→61.84→64.10%`, `IDF1 40.75→33.03→33.71%`, `IDSW 55→19→14`
    - `uav0000182_00000_v` (`all-frame mean_shift=7.13, p95=31.71 px`, median raw det `31.5×30.5`, chỉ `12.1%` det `>=0.55`): `HOTA 27.63→19.95→20.89%`, `IDF1 30.81→18.18→19.81%`, `IDSW 39→12→9`
    - `uav0000268_05773_v` (`4K`, ít lia `all-frame mean_shift=1.99 px`): `HOTA 29.95→28.74→29.00%`, `AssA 64.42→65.25→65.46%`, `IDF1 27.18→24.58→25.40%`, `IDSW 23→3→2`
    - `uav0000305_00000_v` (`1904×1071`, lia mạnh `all-frame mean_shift=31.29, max=155.35 px, rot=7.62°`, `DetA 1.78→0.96→1.98%`): `HOTA 4.61→3.28→5.81%`, `AssA 12.00→11.25→17.09%`, `IDF1 3.04→1.70→4.06%`, `IDSW 8→5→1`
    - `uav0000339_00001_v` (`1904×1071`, `all-frame mean_shift=4.82, max=36.44 px`): `HOTA 39.73→36.19→39.97%`, `AssA 61.48→59.97→70.78%`, `IDF1 41.74→36.67→40.60%`, `IDSW 42→14→6`
  - **KPI verdict:** Đạt vượt mức mục tiêu giảm `IDSW` (`60 <= 190`, giảm **`-74.8%`** so với `238`) và tăng `AssA` (`+2.94%` so với `B0`), **nhưng `IDF1 = 29.18%` chưa đạt ngưỡng `>= 35.47%` (`+2.0%` vs `B0` `33.47%`)**, kích hoạt **Go/No-Go Diagnostic**.
- **Why:** Hai nguyên nhân gốc tách biệt hoàn toàn (đã kiểm chứng bằng đo đạc trực tiếp; các số đếm chi tiết `TP`/`FP`/`IDR`/`DetRe`/`eval dets`/`IDs` lấy từ TrackEval stdout và `eval/tmp/` đi kèm các JSON đã lưu):
  1. **Trần Recall của `YOLO11s` COCO zero-shot + phân bố confidence lệch thấp trên `VisDrone`:** Trong `59,452` detection có `conf >= 0.15` (so với `108,645` GT boxes), chỉ **`16,218` (`27.3%`)** đạt `conf >= 0.55`, còn **`43,234` (`72.7%`)** rơi vào vùng `[0.15, 0.55)` (riêng `uav0000182` chỉ có `12.1%` đạt `>= 0.55`). `DetRe` bị chặn ở `15–19%` (`IDR` = `16.66%` ở `B0_internal`, `17.51%` ở `E2+CMC`, `21.02%` ở `B0` từ TrackEval stdout / `eval/tmp/`) khiến `IDF1` không thể vượt trần detector nếu không hạ ngưỡng hoặc fine-tune detector.
  2. **Khác biệt cấu trúc `B0` (`roboflow/trackers 2.7.1`) vs `B0_internal` (`ImprovedSCTTracker` Spec §3.2):** `ByteTrackTracker` cho phép `low_boxes` (`[0.15, 0.55)`) ghép với **cả `TENTATIVE` lẫn `LOST` tracks** và xuất raw detection box (`27,774` eval dets, `344` IDs, `25,521` TP, `2,253` FP), nên giữ được nhiều box điểm thấp nhưng sinh `238 IDSW` và `954 Frag`. Ngược lại, `ImprovedSCTTracker` cô lập `Stage 2` (`LOST`) & `Stage 4` (`TENTATIVE`) chỉ nhận `high_dets >= 0.55` (`21,140` eval dets, `251` IDs, `19,969` TP), khiến `B0_internal` tụt `-5.59% IDF1` nền so với `B0` (`33.47% → 27.88%`) nhưng cắt `-65.5% IDSW` (`238 → 82`).
  3. **Kiểm tra độ nhạy (5 ad-hoc CLI diagnostic probes trên `E2+CMC` — không lưu thành `configs/trackers/*.yaml` hay `eval/results/*.json` chính thức):**
     - Đổi `(cbiou_beta2, stage2_iou_threshold)` trong cấu hình chuẩn (`0.55/0.55`) qua 3 lần chạy thăm dò cho thấy `beta2=0.65, s2=0.15` đạt `HOTA=29.62%, AssA=58.44%, IDF1=29.25%, IDSW=57`; nới lỏng `beta2=0.85/1.00, s2=0.10` tụt về `IDF1=28.93%/28.61%, IDSW=63/66` — tức lõi matching `E2+CMC` đã ở vùng tối ưu và không phải nút thắt gây thiếu `IDF1`.
     - Trong khi đó, giữ nguyên `063a048ee68f033f` cache và hạ `(high_conf_det_threshold, track_activation_threshold)` xuống `(0.40, 0.40)` / `(0.35, 0.40)` (2 lần chạy thăm dò) nâng ngay `E2+CMC` lên `HOTA = 32.31% / 33.06%`, `DetA = 19.69% / 20.59%`, **`IDF1 = 34.81% / 36.18%`**, `MOTA = 22.46% / 23.30%`, nhưng `IDSW` bật lại lên `266 / 288` do detection nhiễu vùng `[0.35, 0.55)`.
- **Next time:** **Conditional GO sang M3** trên tập đa camera mục tiêu (`Synthehicle` / `Wildtrack` / `CityFlow`) mà không sửa rule chấm điểm hay bịa chỉ số `VisDrone`; nếu tối ưu tiếp cho drone/vật thể nhỏ sau này, cần fine-tune detector trên domain aerial (hoặc hiệu chỉnh `high_conf_det_threshold` theo bài toán chấp nhận đánh đổi `IDF1` vs `IDSW`) chứ không nới `cbiou_beta2 > 0.85` hay `stage2_iou < 0.15`.

## 2026-12-08 WARNING: `SparseOpticalFlowCMC` (`downscale=2`) trên luồng `4K` (`3840×2160`) chiếm `66.5%` tổng thời gian CPU (`35.2s / 52.95s`)

- **What happened:** Trong lượt chạy cold `E2+CMC` trên `VisDrone2019-MOT-val`, tổng `tracker_fps` giảm từ `825.22 FPS` (`E2`) xuống `49.44 FPS` (`cmc_ms = 52,952.1 ms` vs `sct_ms = 4,609.7 ms`). Riêng sequence `uav0000268_05773_v` (`3840×2160`, `978` frames, camera ít lia `mean_shift = 1.99 px`) tốn `35,221.2 ms` (`36.0 ms/frame`, chiếm `66.5%` tổng `cmc_ms`) nhưng `HOTA` không đổi (`29.01% → 29.00%`).
- **Why:** Cấu hình `downscale=2` trên khung hình `4K` vẫn chạy `goodFeaturesToTrack + calcOpticalFlowPyrLK + RANSAC` trên ảnh `1920×1080` bằng CPU ở mọi frame.
- **Next time:** Khi triển khai runtime `EdgeWorker` (`M4`) cho luồng `>= 2K/4K` có camera chuyển động, tăng `downscale >= 4` (hoặc chuẩn hóa bề ngang CMC `<= 640–960 px`), và luôn giữ `use_cmc=false` trên camera CCTV cố định (`MOG2MotionGate` chỉ dùng cho CCTV cố định, cấm bật cùng `CMC`).

## 2026-12-08 WARNING: Cấu trúc `fubel/synthehicle` trên HuggingFace & chuẩn tiền xử lý `BGR ImageNet` của `resnet34_veri776.onnx`

- **What happened:** Khi chạy `eval/prepare_synthehicle.py --download`, URL giả định `seqinfos/<scene>/<cam>/seqinfo.ini` và `calibration/<scene>/camera_<N>.txt` trả về `404` vì repo `fubel/synthehicle` lưu thực tế tại `seqinfos/<scene>/<scene>-<cam>/seqinfo.ini` và `calibration/{non_overlapping|overlapping}/<town>/camera_info/camera_<N>.txt` (vẫn kèm git conflict markers). Sau khi chuẩn hóa `Town01-N-day` (`6` cam, `140` GID / `96` cross-cam) & `Town01-O-day` (`4` cam, `80` GID / `59` cross-cam), kiểm định tiền xử lý `models/resnet34_veri776.onnx` (`CUDAExecutionProvider` trên `RTX 5060`) cho thấy:
  - Không chia `255.0` (`0..255`) gây collapse nặng (`intra=0.997, inter=0.986`).
  - `to_rgb=False` (BGR + ImageNet mean/std) vượt trội `to_rgb=True`: same-cam `intra=0.8442, inter=0.6633, margin=+0.1809, top1=0.760` (vs `+0.1619, top1=0.680`); cross-cam `intra=0.6759, inter=0.6503, margin=+0.0256, top1=0.067` (vs `+0.0016, top1=0.033`), `mean_cos=0.6542 < 0.90`.
- **Why:** File `seqinfos` & `calibration` trên HuggingFace tuân theo cấu trúc thư mục tách theo `overlapping`/`non_overlapping` và tiền tố cảnh, còn `resnet34_veri776.onnx` (`dgwon/resnet-34-veri776-onnx`) được export theo thứ tự kênh BGR từ OpenCV + ImageNet normalization.
- **Next time:** Luôn kiểm tra API cây thư mục HuggingFace trước khi đóng băng downloader và **luôn chạy Pre-Ablation Real Crop Cosine Sanity Check** (`RGB` vs `BGR` và normalization) trên tập mục tiêu trước khi chạy toàn bộ bảng Ablation.

## 2026-12-08 WARNING: Synthehicle M3 Ablation (`M-Base → E5` & `Online Qdrant`) — `-95.86%` Re-ID, `P95 = 6.03/6.25 ms`, `Δ IDF1 = +3.73%` (`+8.20%` `Town01-N` vs `-2.84%` `Town01-O`): Go/No-Go Diagnostic

- **What happened:** Chạy đủ 4 cấu hình offline + 1 cấu hình online trên **100% cùng bộ detection cache (`063a048ee68f033f`, lọc `VEHICLE_CANONICAL_CLS_IDS`) + SCT `E2` + `ReIDEmbeddingCache` (`reid_cache_hit=True` cho `E3–E5`)** trên `Town01-N-day` + `Town01-O-day` (`10` cam, `18,000` frames):
  - `M-Base` (`M_Base_synthehicle_20261208T101700Z.json`): `IDF1 = 35.45%` (`N=37.26%, O=32.80%`), `HOTA = 29.88%`, `MOTA = 46.18%`, `IDSW = 783 (538w/245x)`, `68,130` Re-ID forward (`0.00%` skip), `70,609.5 B/s/cam`.
  - `E3` (`E3_lazy_reid_synthehicle_20261208T101749Z.json`): `IDF1 = 36.02%` (`N=37.48%, O=33.88%`), `HOTA = 29.71%`, `MOTA = 46.17%`, `IDSW = 793 (538w/255x)`, **`2,819` Re-ID forward (`95.86%` skip)**, **`8,606.1 B/s/cam` (`8.40 KB/s`)**.
  - `E4` (`E4_st_graph_synthehicle_20261208T101841Z.json`, `d_max=2.5m`): `IDF1 = 37.54%` (`N=43.48%, O=28.83%`), `HOTA = 31.04%`, `MOTA = 46.17%`, `IDSW = 796 (538w/258x)`.
  - `E5` (`E5_rerank_hac_synthehicle_20261208T101933Z.json`, `k1=20, k2=6, λ=0.30`): **`IDF1 = 39.18%` (`+3.73%` overall; `N=45.46%` `+8.20%`, `O=29.96%` `-2.84%`)**, **`HOTA = 32.13%` (`+2.25%`)**, `MOTA = 46.17%`, `IDSW = 801 (538w/263x)`.
  - `E4 Online` (`E4_st_graph_synthehicle_online_20261208T111213Z.json` qua live Docker `Qdrant` `127.0.0.1:6333`): `IDF1 = 37.61%` (`N=40.89%, O=32.81%`), `HOTA = 30.68%`, `MOTA = 46.17%`, `IDSW = 797 (538w/259x)`; độ trễ **`overall P50=1.64 / P95=6.03 / P99=7.93 ms`** (`n=2,819`) và **`gallery>=100 P50=1.68 / P95=6.25 / P99=9.02 ms`** (`n=1,966`).
  - **Kiểm tra độ nhạy `tau_cluster ∈ {0.35, 0.45, 0.55, 0.65, 0.75}`** cho thấy `E5` vượt `E4` và `E3` ở **mọi ngưỡng**:
    - `E3`: `36.33% / 36.02% / 36.02% / 36.02% / 36.02%`
    - `E4`: `37.74% / 37.66% / 37.54% / 37.54% / 37.54%`
    - `E5`: `39.14% / 39.18% / 39.18% / 38.71% / 38.09%` (riêng `Town01-N-day` đạt `46.66%` tại `tau=0.35`).
- **Why:** Đạt vượt KPI về giảm Re-ID (`95.86% >= 80%`), băng thông (`8.40 <= 10 KB/s`) và Central latency (`P95 6.03/6.25 ms <= 50 ms`), nhưng `Δ IDF1` tổng thể dừng ở `+3.73%` (thiếu `0.27%` so với `+4.0%`) do:
  1. **`d_max_nominal_m = 2.5 m` quá chặt đối với xe hơi dài ~4.5m trên cảnh chồng lấn `Town01-O-day`:** Đo trực tiếp trên `34,251` frame GT (`304` cặp tracklet cùng xe) của `Town01-O-day` cho thấy điểm chân `bbox` 2D chiếu xuống mặt đất $Z=0$ lệch giữa góc nhìn đầu xe vs hông/đuôi xe tới **`median = 2.01 m, P75 = 2.57 m, P90 = 3.20 m, max = 8.44 m`** — **`28.3%` cặp GT thật vượt `2.5 m`** (nhưng **`98.7% <= 4.5 m`**), khiến `Complete-Linkage HAC` chặn ghép (`Town01-O` tụt `-3.97%` ở `E4`). Probe với `d_max_nominal_m = 4.5 m / d_max_occluded_m = 6.5 m` nâng `Town01-O` lên `35.96%` (`E4`) / `33.09%` (`E5`) và đưa **overall `IDF1 = 40.43%` (`+4.98%`) / `40.45%` (`+5.00%`)**, đạt ngưỡng `+4.0%`.
  2. **CARLA Synthetic-to-Real Re-ID Domain Gap + Detection Ceiling:** `ResNet34-VeRi776` (ảnh xe thật) đạt phân tách nội camera tốt (`margin=+0.1809`) nhưng xuyên camera trên texture CARLA lặp lại cho `margin=+0.0256`, trong khi `YOLO11s` COCO giữ `MOTA = 46.18%` ở `M-Base` (`46.17%` trên `E3–E5`) và `IDR = 29.48%` ở `E5` (`26.68%` ở `M-Base`; `538` within-cam `IDSW`).
- **Next time:** **Conditional GO sang M4** (`Edge TRT FP16 + 4-Stream Batched Worker`); dùng **`d_max_nominal_m = 4.5 m` / `d_max_occluded_m = 6.5 m`** khi triển khai MTMC phương tiện có camera chồng lấn (`Synthehicle` / `CityFlow`) thay vì mặc định `2.5 m` cỡ người đi bộ.

## 2026-12-09 SUCCESS: Ghim `tensorrt-cu12>=10.8.0,<11` (`10.16.1.11`) chung sống sạch với `PyTorch 2.11+cu128` & `ORT 1.26.0` trên `RTX 5060 (sm_120)`

- **What happened:** Khi khóa dependency M4 trong `pyproject.toml` (`"tensorrt-cu12>=10.8.0,<11"`, `"onnxslim>=0.1.50"`), `uv sync` cài đặt thành công `tensorrt 10.16.1.11` và `onnxslim 0.1.99` cùng `torch 2.11.0+cu128`, `onnxruntime-gpu 1.26.0` trên `RTX 5060` (`compute capability 12.0`). Cả 4 engine (`yolo11s_fp16_b4`, `yolo11s_int8_b4`, `yolo11s_int8_mixed_b4`, `resnet34_veri776_fp16`) được biên dịch qua Python `trt.Builder` (không cần `trtexec`/`nvcc` trên WSL2) và nạp kiểm tra SHA-256 + SM `12.0` qua `TrtEngineRunner`.
- **Why:** Ràng buộc `<11` tránh kéo nhánh TRT 11 không tương thích wheel CUDA 12.8; dùng `builder.create_network(0)` chuẩn TRT 10.x và `bytes(serialized)` trước khi giải phóng `IHostMemory` giữ vòng đời bộ nhớ an toàn không phụ thuộc `trt.nptype()` sang `torch.empty`.
- **Next time:** Giữ nguyên ràng buộc `"tensorrt-cu12>=10.8.0,<11"` trong `pyproject.toml` và luôn xuất sidecar `.engine.meta.json` kiểm tra `engine_sha256`, `trt_version` major, và `sm_capability` lúc nạp.

## 2026-12-09 WARNING: TRT `10.16.1.11` trên `sm_120` sập `MyelinCheckException utils.cpp:4054` khi bật `FP16 + INT8`, và `CV_MODEL_004` từ chối `INT8`/`INT8-Mixed` trên `VisDrone`

- **What happened:**
  1. Khi build `YOLO11s INT8` trên `RTX 5060 (sm_120)` với cả hai cờ `BuilderFlag.FP16` và `BuilderFlag.INT8`, TensorRT `10.16.1.11` sập ở bước tối ưu hóa với lỗi `MyelinCheckException: utils.cpp:4054`. Bỏ cờ `FP16` trên build `INT8` (trừ khi truyền `--int8-allow-fp16`) và ép các tầng `/model.23` head về `trt.DataType.FLOAT` (`FP32`, qua `--mixed-precision-head-fp32` / `int8_mixed`) giúp build thành công `yolo11s_int8_b4.engine` (`12.57 MB`) và `yolo11s_int8_mixed_b4.engine` (`12.96 MB`).
  2. Tuy nhiên, khi chạy `eval/bench_edge.py --mode precision` (`eval/results/M4_precision.json`, `git_sha="aeb9382"`):
     - `VisDrone2019-MOT-val`: `FP32` đạt `HOTA = 28.54%` (`IDF1 = 27.57%`), **`TRT FP16`** đạt **`HOTA = 29.37%`** (`IDF1 = 28.85%`, vượt `FP32` `+0.83%`), trong khi `TRT INT8` tụt xuống **`HOTA = 11.83%`** (`Δ = 16.71%`) và `TRT INT8-Mixed` chỉ cứu lên **`HOTA = 15.89%`** (`Δ = 12.65%`) — cả hai đều kích hoạt **`CV_MODEL_004`** (`max_drop = 0.015`) và tự động fallback về **`FP16`**.
     - Trên `Synthehicle Town01-O-day`: `TRT FP16` + Lazy Re-ID giữ `HOTA = 29.25%` (`IDF1 = 36.05%`, `MOTA = 42.25%`, `95.29%` Re-ID skip, `8.23 KB/s/cam`) và `ResNet34-VeRi776 FP16` đạt cosine parity `min = 0.999770`, `mean = 0.999926` (`>= 0.995`); còn `INT8`/`INT8-Mixed` tụt về `HOTA = 3.04% / 3.06%`.
- **Why:** Kiến trúc `sm_120` trên TRT `10.16.1.11` gặp xung đột tactic Myelin khi ghép đồng thời `FP16 + INT8` PTQ; ngoài ra, PTQ `EntropyCalibrator2` trên 500 ảnh góc cao `VisDrone` vẫn làm méo activation phân tách ngưỡng confidence của vật thể nhỏ ở các lớp backbone/neck trước head, khiến `INT8` và `INT8-Mixed` đều sụt recall nặng.
- **Next time:** Dùng **`TRT FP16` (`yolo11s_fp16_b4.engine` + `resnet34_veri776_fp16.engine`)** làm cấu hình sản phẩm mặc định trên `RTX 5060`; giữ `INT8` + `FP32` head protection cùng cổng `CV_MODEL_004` làm cơ chế kiểm định bắt buộc cho mọi thí nghiệm lượng tử hóa sau này.

## 2026-12-09 WARNING: `ops/stream_demo.sh` phải dùng `-c:v copy -bsf:v h264_mp4toannexb,dump_extra=freq=all` — chỉ `dump_extra` làm `ffprobe` báo `0x0`

- **What happened:** Khi đẩy 4 luồng H.264 `.mp4` qua `MediaMTX`, `libx264` phần mềm ăn CPU làm tụt tốc độ worker; chuyển sang `-c:v copy` với chỉ `-bsf:v dump_extra` khiến `ffprobe` trên `rtsp://localhost:8554/C01..C04` nhận `0x0` (`CV_INGEST_001`) vì container `.mp4` dùng đóng gói AVCC thay vì Annex-B.
- **Why:** RTSP/RTP H.264 yêu cầu chuỗi NAL Annex-B kèm tham số `SPS`/`PPS` định kỳ để `FFmpegNVDECRTSPSource` giải mã được khi nối vào giữa luồng lặp.
- **Next time:** Luôn probe codec qua `ffprobe` trong `ops/stream_demo.sh`: nếu đã là `h264`, dùng `-an -c:v copy -bsf:v h264_mp4toannexb,dump_extra=freq=all -f rtsp -rtsp_transport tcp`; chỉ transcode `libx264` cho đầu vào chuỗi ảnh hoặc codec khác.

## 2026-12-09 SUCCESS: Tối ưu đường ống `NVDEC` + `TrtDetector` + `EdgeWorker` đưa 4-stream live soak từ các mốc chẩn đoán trung gian (`8.28` / `12.82`) lên `29.50 FPS/stream` và wire `8.30 KB/s/cam` (`aeb9382`)

- **What happened:** Trong quá trình tối ưu M4 cho 4 luồng live `1080p` (`MediaMTX → FFmpeg NVDEC → TrtDetector FP16 → NATS → Qdrant → Central`):
  1. Ở các **earlier intermediate diagnostic runs** trước tối ưu trên `94d5ea8` / `5137781` *(không lưu trong `eval/results/M4_*.json`; đã bị thay thế hoàn toàn bởi các artifact `git_sha="aeb9382"`)*, soak 15 phút chẩn đoán tạm chỉ đạt `8.28 FPS/stream` (`16.03 KB/s/cam`), rồi `12.82 FPS/stream` (`10.52 KB/s/cam`) — fail cả hai gate `>= 25.0 FPS` và `<= 10.0 KB/s` do: (a) đọc 4 RTSP tuần tự trên event loop với chu kỳ sleep lượng tử hóa, (b) `malloc` khung `1080p` `6.22 MB` mỗi frame khi đọc pipe stdout, (c) vòng lặp hậu xử lý NMS từng ảnh trên GPU, và (d) nhịp gửi keyframe `publish_hz=2.0` / `refresh_interval_ms=5000` / `max_keyframes=5`.
  2. Trên `HEAD` (`aeb9382`): triển khai **6-slot DMA-pinned `_FrameRingBuffer`** + `readinto` + **depth-2 RTSP burst queue (`deque(maxlen=2)`)** trong `edge/ingest.py`, **batch GPU preprocessing (`_gpu_u8_buf`, `_coco_lookup_cache`) + vectorized `torchvision.ops.batched_nms`** trong `edge/detectors/trt_detector.py`, **vòng lặp RTSP event-driven** (`uses_monotonic_ts=True`, `batch_coalesce_ms=0.0` mặc định) trong `edge/main.py`, và tinh chỉnh cadence `configs/edge/sim_4cam_trt_fp16.yaml` (`publish_hz: 1.5`, `refresh_interval_ms: 8000`, `max_keyframes_per_track: 4`).
  3. Kết quả chính thức được lưu bền vững trên `aeb9382` (`eval/results/M4_*.json`):
     - **`eval/results/M4_pipeline.json` (`B=4` offline):** `v1_target` đạt `27.11 FPS/stream` (`108.44` total FPS, `total_ms.mean = 36.79 ms`, `infer_track_ms.mean = 13.20 ms`, `preprocess_ms.mean = 7.36 ms`, giảm từ các số đo chẩn đoán trung gian trước tối ưu `21.65 ms` / `12.24 ms` trên `5137781` đã bị `aeb9382` thay thế), `nvdec_fallback_cams = []`, `max_streams = 216` (`24.0 MiB/stream`; VRAM-only ceiling, ngoại suy từ VRAM, không phải số luồng đã chạy).
     - **`eval/results/M4_soak_15m.json` (15-min live 4-stream soak):** **PASS 7/7 gates** — **`avg_fps_per_stream = 29.50`**, **`peak_total_gpu_used_mb = 1,481.56 MiB`**, **`avg_wire_kbps_per_cam = 8.30 KB/s`**, **`central_keyframe_p95_ms = 18.00 ms`** (`delta = 13,196`), **`rss_stable = true`** (`150.84 -> 213.05 MiB`, `+11.01%` nửa sau), **`tracks_stable = true`**.
- **Why:** Loại bỏ cấp phát lại bộ nhớ host mỗi frame, đọc pipe trực tiếp vào pinned buffer, gộp NMS cả batch trên GPU bằng `batched_nms`, và bỏ ngủ cố định giữa các tick giúp tận dụng triệt để `NVDEC` + `TensorRT FP16` ở chế độ 4 luồng đồng thời mà vẫn giữ tải mạng dưới ngưỡng `10 KB/s/cam`.
- **Next time:** Giữ nguyên `_FrameRingBuffer(slots=6)` + `deque(maxlen=2)` + `batched_nms` + vòng lặp event-driven cho mọi cấu hình Edge live RTSP, và luôn kiểm tra `nvdec_fallback_cams == []` kèm 7 cổng soak sau mọi thay đổi pipeline.

## 2026-12-09 WARNING: Thứ tự cập nhật liên camera cho `ABANDONED_OBJECT` và khoảng cách thời gian `displacement_window_sec` trong `RuleEngine`

- **What happened:** Trong quá trình chạy benchmark `eval/bench_rules.py` và live E2E `tests/integration/test_m5_rules_ui_e2e.py` trên `RuleEngine`:
  1. Ở kịch bản `ab_true_dual_cam_abandoned_bag`, khi `C01` gọi `evaluate_abandoned_candidates` ở `ts=2000` *trước* khi `C02` kịp đẩy `process_observations` của chính `ts=2000` (khiến `_latest_owner_state["C02"]` vẫn giữ vị trí cũ của owner sát túi ở `ts=1900`), `C01` coi `owner_near=True` và ghim `ab_state.fsm_key` sớm trước khi FSM được tạo trong `_fsms`; sau đó `C02` tạo FSM riêng dẫn đến 2 alert thay vì dedup còn 1. Khi xử lý `process_observations` của các camera chồng lấn ở cùng bước thời gian trước `evaluate_abandoned_candidates`, dedup liên camera đạt `1.0` (`5/5`).
  2. Ở `ILLEGAL_PARKING` (`displacement_window_sec=5.0s`), gửi bước cập nhật thưa `6s` (`> 5.0s`) làm hàng đợi `st.window` bị cắt còn đúng 1 phần tử (`span_ms=0 < 0.8 * 5000`), khiến `is_stationary` luôn `False`. Nhịp `<= 1s–2s` (`5 Hz` hoặc `1 Hz`) giữ đủ độ rộng cửa sổ `4–5s` và kích hoạt đúng sau `30s`.
- **Why:** Kiểm tra sở hữu liên camera (`_is_owner_within_sep_unlocked`) tra cứu trạng thái mới nhất trên toàn cụm camera, còn bộ đo đứng yên theo cửa sổ trượt (`st.window`) yêu cầu mật độ mẫu dày hơn `displacement_window_sec`.
- **Next time:** Luôn đảm bảo `EdgeNATSPublisher` / test replay đẩy cập nhật ít nhất `>= 0.5–1 Hz` (`<= 2s` mỗi bước cho `displacement_window_sec=5.0`), và chạy bước `process_observations` đồng bộ trước khi gọi `evaluate_abandoned_candidates` trong các bộ replay/benchmark đa camera.

## 2026-12-09 SUCCESS: M5 Smart City Rules (`100%` Controlled FA Reduction, `906`-Frame Dual-Rate MOD, Live 5/5 E2E & Rerun `RRF2` Export)

- **What happened:** Hoàn tất M5 (`analytics/`, `central/{db,webhooks,api,store,static/}`, `eval/bench_rules.py`, `eval/export_rerun.py`, `tests/integration/test_m5_rules_ui_e2e.py`) trên `git_sha="e2c58f6"`:
  - `eval/results/M5_rules_eval.json` (`--strict-gate` PASS 6/6): **`episode_false_alarm_reduction_pct = 100.0%`** (`13 -> 0`), **`frame_false_alarm_reduction_pct = 100.0%`** (`1,248 -> 0`), **`true_event_recall = 1.0`** (`5/5`), **`cross_cam_dedup_rate = 1.0`** (`5/5`), `DualRateMOD` giữ vật bỏ quên **`906` frames** (so với **`5` frames** của single-rate `α=0.05` trên chuỗi `1,000` frames @ `30 FPS`), độ trễ `RuleEngine` tổng hợp **`P95 = 0.1915 ms`** (`n=9,527`). Trên `Town01-O-day` (`YOLO11s` `det_063a048ee68f033f` + `ImprovedSCTTracker`, `28,413` obs), cắt `164 -> 7` `ILLEGAL_PARKING` alerts (**`95.73%` episode / `99.93%` frame**).
  - `eval/results/M5_town01_demo.rrd`: export thành công `400` frames @ `10.0 FPS` từ `Town01-O-day` với magic `RRF2` (`532,442` bytes) bằng `rec.save(out_rrd)` gọi trước `rec.log(...)`.
  - Live E2E (`tests/integration/test_m5_rules_ui_e2e.py`): xác minh `FastAPI/uvicorn` + live `NATS` + live `Qdrant` + `SQLite WAL` + local webhook server (`3x 500 -> CV_RULE_003`, sau đó `200` + kiểm tra `HMAC-SHA256`) + `WS /ws/live-map` + `PUT /rois` (`200`, `400 CV_RULE_002`, `404 CV_API_002`) + MTMC merge rebind giữ nguyên `local_tracklets`.
- **Why:** Tách 3 lớp chống báo động giả (`PersistenceTracker` -> hysteresis & state machine -> cross-cam `GlobalDedupFSM` & storm mute), giữ tốc độ học kép trên `DualRateMODDetector`, và gọi `QdrantClient.delete_collection` độc lập ở `finally` để dọn sạch collection tạm (`[]`).
- **Next time:** Luôn dọn collection `Qdrant` bằng `QdrantClient(..., check_compatibility=False).delete_collection(...)` (tránh truy cập thuộc tính nội bộ của wrapper) và giữ mọi benchmark/export script tự thêm `_REPO_ROOT` vào `sys.path` khi `package = false`.

## 2026-12-09 WARNING: Post-M5 Adversarial Audit fixes — `SQLite` state preservation, off-lock `rebind` race, TTL memory bounds, `REST/WS` UI race & symlink-safe repo paths (`fe321cf`)

- **What happened:** Rà soát đối kháng sau M5 phát hiện và vá triệt để 16 vấn đề trên code commit `fe321cf` (doc & benchmark sync ở commit kế tiếp):
  1. **Critical (`central/db.py`, `central/store.py`, `eval/bench_rules.py`):**
     - `WarmDatabase.insert_alert` dùng `CASE WHEN alerts.state = 'CONFIRMED' THEN excluded.state ELSE alerts.state END` để không ghi đè trạng thái `ACKED`/`FALSE_POSITIVE`/`RESOLVED`; thêm `self._closed` guard (`CV_API_004`) mọi query/mutation; `upsert_camera_rois(..., name=None, zone_type=None)` dùng `COALESCE` giữ metadata camera.
     - `TrackStore` và `WarmDatabase` resolve đồng thời `global_id` lẫn `evidence_meta["owner_global_id"]` bên trong `TrackStore._lock` trước khi đẩy `_recent_alerts`/`_on_alerts`/DB và cập nhật `alerts.evidence_meta` trong `merge_global_track` (`json_set`/`json_extract`).
     - `_repo_rel_path` trong `eval/bench_rules.py` ưu tiên `os.path.abspath` trước `.resolve()` nên đường dẫn symlink `data/` trong worktree vẫn xuất sạch `data/prepared/synthehicle/Town01-O-day` (không rò đường dẫn tuyệt đối `.worktrees/...`).
  2. **Major (`central/`, `analytics/`, `tracking/`, `ops/`):**
     - `TrackStore._rebound_aliases` (TTL-pruned, cap `10,000`) hỗ trợ `get_global_track_detail(old_gid)` sau MTMC merge (`tests/unit/test_api_and_store.py` cập nhật kỳ vọng M5 thay cho `CV_API_002` cũ của M3); giới hạn bộ nhớ 24/7 cho `WarmDatabase._rebound_aliases`, `TrackStore._instance_gen`, `OnlineMTMCAssociator._generation` (cap `10,000` + cooldown chỉ xóa khóa hết hạn/không active), và `RuleEngine` (`_closed_ts`, `_latest_owner_state`, `blob:*`/`int` `_abandoned_states`).
     - `list_alerts` trả về `(items, total_count)` thật (`SELECT COUNT(*)` ở SQLite / `len(filtered)` ở RAM); `validate_zone_geometry` kiểm tra `ZoneROISchema.params` (`CV_RULE_002`); `RuleEngine.set_camera_rois` dọn FSM/kinematics khi sửa/tắt/xóa ROI; `WebhookDispatcher` kiểm tra `http`/`https` + gửi `asyncio.gather` song song; 2D Tactical Map UI (`central/static/index.html`) bỏ `alertsById.clear()` race, đồng bộ delta alert qua `WS`, thêm Delete/Toggle ROI và chuyển đổi `world`/`pixel`; `RuleEngine` sửa `AbandonedObject` hoãn ghim `fsm_key` khi `owner_near=True`, giữ `superseded_alert_ids` qua `merge_from`, chống creep `0.06 m/s` & chặn prop đỗ lâu làm tắc giả ở `IllegalParking`, và dọn `prev_nonzero_side` khi ra khỏi ROI; `DualRateMODDetector` siết đầu vào `uint8`/non-bool hữu hạn; `ops/Dockerfile.central` chạy non-root `appuser` (`uid=999`) + `HEALTHCHECK`, và `ops/docker-compose.yml` dùng file mặc định tracked `configs/topology/town01_o_day_topology.yaml`.
  3. **Benchmark & Tests trên `fe321cf`:** `tests/unit` **`317 passed`**, `tests/integration` **`5/5 passed (0 skipped)`**, `ruff check .` clean, Docker CPU build + non-root check pass; `M5_rules_eval.json` PASS 6/6 (`episode_false_alarm_reduction_pct = 100.0%`, `frame_false_alarm_reduction_pct = 100.0%`, `true_event_recall = 1.0`, `cross_cam_dedup_rate = 1.0`, `DualRateMOD = 906` vs `5`, `ghost_false_alarms = 0` trên nền textured, `rule_eval` `P95 = 0.2267 ms` tổng `9,527` mẫu; `Town01-O-day` GT `85.09%` ep / `99.9%` fr; cached `YOLO11s`+SCT `95.73%` ep / `99.93%` fr); `M5_town01_demo.rrd` (`RRF2`, `532,344` bytes, `400` frames @ `10.0 FPS`).
- **Why:** Trạng thái SQLite, map bất đồng bộ REST/WS, alias sau MTMC merge và bộ đệm 24/7 đều cần bất biến chặt ở ranh giới khóa và tái chạy benchmark trên đúng commit code cuối cùng để số liệu khớp 100%.
- **Next time:** Luôn commit code trước khi sinh artifact benchmark/Rerun, kiểm tra zero absolute path leaks trong JSON kết quả, và giữ `LESSONS.md` + `STATUS.md` khớp từng chữ số đo được.


## 2026-12-09 SUCCESS: Crouse (2016) reverse column scan & transpose trong `crates/sct-rs` đạt parity tuyệt đối `max_abs_bbox_diff = 9.09e-13` & `27.34x` SCT speedup

- **What happened:** Khi port lõi `ImprovedSCTTracker` sang Rust (`crates/sct-rs/`, `edge_mtmc_sct_rs`, `PyRustSCTCore`), ma trận chi phí có nhiều ô bằng nhau (ví dụ `[[1e6, 0.5, 0.5], [0.5, 1e6, 0.5], [0.5, 0.5, 1e6]]`) hoặc ma trận chữ nhật `n > m` cho thứ tự chọn cặp khác nhau giữa các crate Hungarian phổ thông với `scipy.optimize.linear_sum_assignment`. Khi port chính xác thuật toán Crouse (2016) từ `scipy/optimize/_lsap.cpp` (chuyển vị khi `nr > nc` + quét ngược cột trong bước tìm đường tăng cường), kèm bộ giải `4×4` LU partial pivoting -> fallback `(S + 1e-6 I)` LU -> `4×4` Jacobi SVD `pinv`, và chuẩn hóa IEEE `-0.0 -> +0.0`, `eval/bench_rust_sct.py` trên `VisDrone2019-MOT-val` (`2,846` frames, `97cecc6`) đạt **`exact_id_match_rate = 1.0`**, **`closed_event_match_rate = 1.0`**, **`max_abs_bbox_diff = 9.09e-13`**, **`HOTA/IDF1/IDSW` diff `0`**, và **`12,878.45 FPS`** (`27.34x` so với Python `471.02 FPS`).
- **Why:** Sai lệch dù nhỏ ở tie-breaking LSAP hoặc pivot gần suy biến của Kalman tích lũy qua hàng trăm frame sẽ làm lệch `local_id` và `IDSW` trên chuỗi dài.
- **Next time:** Giữ unit test ma trận hòa chi phí + ma trận chữ nhật `n > m` / `n < m` và cổng `--strict-gate` trong `eval/bench_rust_sct.py` cho mọi thay đổi ở `crates/sct-rs`.

## 2026-12-09 WARNING: Bẫy `.noul` vs `.confidence` của `gemini-decision-1`, PyO3 0-D `np.ndarray` bool, MSE `sb.remove`, & Docker `central_data` / `extra_hosts` / Qdrant `wait=True` (`M6`)

- **What happened:** Trong quá trình cài đặt và kiểm thử tích hợp M6 (`v2 Phase A`):
  1. **`.noul` vs `.confidence` trên `gemini-decision-1`:** OpenAPI `NoulAnswer` trả về `.noul` $\in [0.01, 0.99]$ là $P(\text{true})$, còn `.confidence = \max(\text{noul}, 1 - \text{noul}) \in [0.50, 0.99]$ luôn cao ngay cả khi model chắc chắn là **NO** (`noul=0.12 -> confidence=0.88`). Nếu đọc nhầm `.confidence` thay vì `.noul`, mọi cảnh báo sai bị khẳng định ngược thành thật!
  2. **PyO3 0-D `np.ndarray` bool trap:** `np.array(True)` là mảng NumPy 0 chiều mang dtype `bool`, dễ lọt qua kiểm tra `isinstance(x, bool)` đơn thuần ở cả Python lẫn ranh giới PyO3.
  3. **MSE `SourceBuffer` trên `go2rtc` Live UI (`central/static/index.html`):** Luồng MSE/WebSocket chạy liên tục sẽ ném `QuotaExceededError` nếu không kiểm tra `!sb.updating` và gọi `sb.remove(0, end - keepSec)` trước `sb.appendBuffer(...)`, đồng thời phải đi qua same-origin `/go2rtc/api/ws` & `/go2rtc/api/frame.jpeg` để giữ `index.html` không chứa literal `http://`/`https://` (`tests/unit/test_demo_ui.py`).
  4. **Docker `central_data` volume, `extra_hosts`, & Qdrant `set_payload(wait=True)` timeout:** Bind mount `./data/central:/app/data` do Docker tạo với quyền `root:root` làm `central-mtmc` (`USER appuser`, `uid=999`) lỗi permission khi mở SQLite WAL; dùng named volume `central_data:/app/data` + `extra_hosts: ["host.docker.internal:host-gateway"]` giải quyết trọn vẹn. Ngoài ra, trong test E2E sống `tests/integration/test_m6_v2_e2e.py`, `QdrantVectorGallery(timeout=1.0)` mặc định bị timeout HTTP sau `1.0s` khi `rebind_global_id` gọi `set_payload(wait=True)` mất `1.21s` trên fsync Docker WSL2, khiến kiểm tra ngay sau merge thấy `G000003` chưa kịp đổi xong; nâng `timeout=5.0` cho gallery E2E giữ `is_healthy=True` và đồng bộ Qdrant nhất quán 100%.
- **Why:** Ranh giới FFI kiểu động, hợp đồng OpenAPI xác suất, buffer trình duyệt và quyền sở hữu/fsync container Docker đều có hành vi khác với giả định đơn giản trong unit mock.
- **Next time:** Luôn đọc ngưỡng phán quyết từ `answers[q]["noul"]` (và giữ `ChoiceQuestion.criteria` + `PRIVACY_MODE=strict` `CV_CLOUD_001`), chặn `bool`/`np.bool_`/0-D & object boolean array ở ranh giới FFI, trim MSE `SourceBuffer` trước `appendBuffer`, dùng Docker named volume cho `USER appuser`, và đặt `timeout >= 5.0` cho Qdrant `set_payload(wait=True)` khi kiểm chứng ngay sau `apply_retroactive_merge`.

## 2026-12-09 WARNING: Bẫy Cloudflare Free Tier (`D1` / `Vectorize` / `Wrangler 4.x`) & Bất biến `CloudSyncBridge` / `OTLP` (`M7`)

- **What happened:** Trong quá trình triển khai và kiểm thử thực tế M7 trên Miniflare & tài khoản Cloudflare `$0/tháng` (`https://edge-mtmc-cloud.khackho01125.workers.dev`):
  1. **Wrangler `4.x` `VECTORIZE` local proxy, D1 SQL limits & thứ tự `deploy` / `secret put`:** Trong `wrangler dev --local` / Miniflare, `env.VECTORIZE` không phải `undefined` mà là proxy ném lỗi `"Binding VECTORIZE needs to be run remotely"` — Worker phải bật cờ `ENABLE_VECTORIZE` và fallback mượt sang D1 `closed_tracklets.emb_f16_b64` (`< 1.5 ms`). Trên D1 thật, `DELETE ... LIMIT N` bị khóa mặc định và giới hạn 100 bound params/statement -> phải viết `WHERE pk IN (SELECT pk ... LIMIT N)` và `IN (SELECT value FROM json_each(?))`. Trên Vectorize V2, bắt buộc `create-metadata-index --propertyName=<prop>` (`cls_name`, `cam_id`, `start_ts_ms`, `end_ts_ms`) trước khi upsert và `returnMetadata: "all"` + `topK <= 50`. Ngoài ra `wrangler deploy` phải chạy trước `wrangler secret put` trên Worker mới tạo, còn D1 primary-to-replica có thể trễ ~1s ngay sau `DELETE` từ `wrangler d1 execute --remote`.
  2. **Raw-bytes HMAC, `_BASIC_RE` false positives & event-loop `CloudSyncBridge.flush()`:** Ký HMAC trên binary JPEG crop (`/api/v1/ingest/evidence/...`) sẽ gãy hoàn toàn nếu chạy `decode('utf-8')`/`JSON.stringify` trước khi xác minh — Worker phải đọc `new Uint8Array(await request.arrayBuffer())` đúng 1 lần trước mọi parse JSON. Ở Python logger (`common/logging.py`), regex quá rộng cho `"Basic ..."` sẽ redact nhầm văn xuôi tiếng Anh (`"Basic summary"`, `"Basic non-HTTPS"`) nên phải đi qua `_is_plausible_basic_token` kiểm tra dấu hiệu credential RFC 7617. Trong `CloudSyncBridge`, việc defer `drain_event.clear()` qua `call_soon_threadsafe` tạo race khiến `flush()` trả `True` trước khi item rời queue — phải quản lý `drain_event` + `_in_flight` thuần trên event loop. Cuối cùng trong OTLP/HTTP Protobuf-JSON (`GrafanaOtlpExporter`), số nguyên 64-bit `asInt`/`timeUnixNano`/`startTimeUnixNano` phải encode dạng decimal string (`"1700000000000000000"`) kèm `aggregationTemporality: 2` (`CUMULATIVE`) và `isMonotonic: true`.
  3. **Bẫy test stub shell:** Trong `test_m7_ops_scripts.py`, tạo stub `node` gọi `exec /usr/bin/env node "$@"` khi `tmp_path` đứng đầu `PATH` gây vòng lặp đệ quy vô hạn; và đọc `sys.stdin.read()` không điều kiện trong stub `npx` làm test treo EOF vĩnh viễn khi pytest không đóng stdin.
- **Why:** Ranh giới binary HTTP crypto, hành vi thực tế của Miniflare/Cloudflare D1/Vectorize, quy tắc protobuf JSON 64-bit, và cơ chế `PATH`/pipe của subprocess test khác biệt rõ rệt so với giả định naive.
- **Next time:** Luôn đọc raw `ArrayBuffer` 1 lần khi kiểm HMAC, render `.wrangler.deploy.jsonc` tạm (`0600`, `trap cleanup EXIT INT TERM`) tại `cloud/worker/` để giữ đường dẫn tương đối Wrangler, luôn tách `ENABLE_VECTORIZE` fallback sang D1 cho môi trường local/air-gap, và luôn đặt `stdin=subprocess.DEVNULL` + `timeout=` cho mọi `subprocess.run` trong test suite.

## 2026-12-11 WARNING: CI xanh không chứng minh được bản nâng `tensorrt-cu12 11` / `onnxruntime-gpu >= 1.27` — cả hai đều gãy GPU path trên `RTX 5060`

- **What happened:** Dependabot mở PR #9 (`tensorrt-cu12 10.16.1.11 → 11.5.0.63`, nới bound lên `<12`) và PR #8 (`onnxruntime-gpu 1.26.0 → 1.32.0`, nới bound lên `<1.33.0`); cả hai đều qua toàn bộ CI. Kiểm tra thật trên `RTX 5060 (sm_120)`:
  1. **TRT 11.5:** `BuilderFlag.FP16/INT8`, `PREFER_PRECISION_CONSTRAINTS`, `IInt8EntropyCalibrator2` và `ILayer.precision` đã bị xóa (`NetworkDefinitionCreationFlag` chỉ còn `STRONGLY_TYPED` + cờ plugin) → `python -m ops.export_trt` sập ngay lúc import (`AttributeError: module 'tensorrt' has no attribute 'IInt8EntropyCalibrator2'`); engine `10.16` có sẵn bị `TrtEngineRunner` từ chối đúng thiết kế (`CV_MODEL_001`).
  2. **ORT 1.27+:** wheel PyPI `onnxruntime-gpu` (đã kiểm `1.27.0` và `1.32.0`) link `libcublasLt.so.13` / `libcudart.so.13` (CUDA 13), trong khi stack là CUDA `12.8` → `CUDAExecutionProvider` không nạp được và `OnnxReIDEmbedder` **âm thầm** rơi về `['CPUExecutionProvider']` (ResNet34 Re-ID batch 8: `~9 ms` → `~513 ms`).
- **Why:** `ops/ci/sync_cpu_env.sh` bỏ qua toàn bộ wheel CUDA/TensorRT và ORT chạy CPU EP trên runner GitHub, nên CI không thể phát hiện thay đổi API builder TRT hay ABI CUDA của ORT.
- **Next time:** `.github/dependabot.yml` bỏ qua major `tensorrt-cu12*` và `onnxruntime-gpu >= 1.27.0`. Chỉ nâng thủ công cùng lúc cả stack (torch `cu13x` + `tensorrt-cu13` + ORT CUDA 13), viết lại `ops/export_trt.py` cho mạng strongly-typed (ONNX FP16 / Q/DQ), build lại mọi `.engine` và chạy lại `eval.bench_edge --mode precision` trên GPU đích trước khi merge.

## 2026-12-13 WARNING: 4 Bẫy Khi Di Trú `edge-mtmc-tracker` Sang `cv-edge-sdk` (`M3b Retrofit`, `9ce48116`)

- **What happened:** Trong quá trình retrofit Project 1 lên `cv-edge-sdk` (`9ce48116`) và kiểm toán đối kháng toàn nhánh, phát hiện và xử lý 4 bẫy thực tế:
  1. **`lost_vel_damping` vs `kalman.coasting_velocity_damping`:** `UnifiedTrackerConfig.p1_cmc_preset(...)` kế thừa `lost_vel_damping=0.85` của SDK và ghi đè `kalman.coasting_velocity_damping=0.5` mỗi lần predict track `LOST` nếu wrapper `ImprovedSCTTracker` không truyền tường minh `lost_vel_damping=damp`.
  2. **Import Eager `cv2` qua `cv_edge_sdk.inference`:** `from cv_edge_sdk.inference.runner import ...` ở top-level `common/trt_runtime.py` kích hoạt `cv_edge_sdk/inference/__init__.py` -> `_preprocess.py` (`import cv2`), làm rò `cv2` trong `test_common_trt_runtime_lazy_imports`; đồng thời test singleton `_TRT_LOGGER` của P1 cần giữ hook `_import_tensorrt` nội bộ khi monkeypatch giả lập.
  3. **`SQLiteWalConnection` `isolation_level=None` & Docker Central missing SDK:** `SQLiteWalConnection` mở ở chế độ autocommit (`isolation_level=None`) khiến các khối `with self._conn:` trong `central/db.py` thành no-op nếu không đặt lại `self._conn.isolation_level = "DEFERRED"`; ngoài ra `ops/Dockerfile.central` cài pip thủ công nên thiếu `git` và `cv-edge-sdk @ 9ce48116`.
  4. **Atomicity ở `InMemoryVectorGallery.upsert`:** Ghi `self._entries[uid]` trước `self._sdk.upsert(...)` làm lệch state nếu SDK validate ném lỗi.
- **Why:** Lớp cấu hình `UnifiedTrackerConfig` ưu tiên preset top-level (`lost_vel_damping`), package `__init__.py` kéo submodule có `cv2`, và Docker build rời `uv.lock`.
- **Next time:** Luôn truyền đồng thời `lost_vel_damping` và `kalman.coasting_velocity_damping`; lazy-import `cv_edge_sdk.inference.*` trong thân hàm nếu module đích có test `sys.modules` sạch; kiểm tra lại `ops/Dockerfile*` mỗi khi thêm dependency git vào `pyproject.toml`.

## 2026-12-16 FAILURE: `MTMC IDF1` tự cài đặt không phải `IDF1` chuẩn (ghép Hungarian theo frame trước khi đếm)

- **What happened:** `eval/mtmc_metrics.py` chỉ đếm đồng xuất hiện (GT ID, pred ID) trên các cặp sống sót sau Hungarian theo IoU của từng frame, trong khi `Identity` của TrackEval đếm **mọi** cặp có `IoU >= 0.5` rồi mới gán ID toàn cục. Phản ví dụ: GT 10 frame + pred 10 frame ở IoU `0.65` + pred trùng 4 frame ở IoU `0.95` cho `IDF1 = 0.500` trong repo và `0.833` trong TrackEval. Sửa ở `488472a`, rồi chạy lại trên CPU từ cache cũ: `M-Base 35.45 → 35.50%`, `E3 36.02 → 36.11%`, `E4 37.54 → 37.71%`, `E5 39.18 → 39.36%`, `E4 Online 37.61 → 37.76%`, `M4 Town01-O` FP32 `38.22 → 38.41%`, FP16 `36.05 → 36.33%`. `HOTA/MOTA/IDSW` không đổi; chạy evaluator cũ (`52b21e4`) trên cùng cache ra lại đúng số cũ, nên chênh lệch chỉ đến từ metric. Sweep `tau_cluster ∈ {0.35, 0.45, 0.55, 0.65, 0.75}` với metric chuẩn: `E3 36.43/36.11/36.11/36.11/36.11`, `E4 37.87/37.78/37.71/37.71/37.71`, `E5 39.31/39.36/39.36/38.89/38.25`; probe `d_max 4.5/6.5 m`: `E4 40.60%`, `E5 40.60%` (`eval/results/idf1_fix_probes/`). Các số `IDF1` MTMC ở những mục `2026-12-08` / `2026-12-09` phía trên là giá trị theo metric cũ.
- **Why:** Unit test chỉ có các ca mỗi GT box chồng đúng một pred box, nơi hai định nghĩa trùng nhau, và chỉ đối chiếu `IDSW` với TrackEval chứ không đối chiếu `IDF1`. Thêm nữa: `cross_cam_idsw` đi theo thứ tự tên camera đã sắp xếp với `last_matched` dùng chung, nên không phải số lần handoff theo thời gian.
- **Next time:** Mọi metric tự cài lại phải có test đối chiếu trực tiếp với cài đặt tham chiếu trên ca có pred trùng/chồng lấn. Ưu tiên gọi TrackEval thay vì viết lại.

## 2026-12-16 WARNING: `d_max = 4.5 m` và sweep `tau_cluster` là tune trên tập test

- **What happened:** Probe `d_max_nominal_m = 4.5 m` (mục `2026-12-08` phía trên, từng ghi là "đạt ngưỡng `+4.0%`") được chọn sau khi đo phân bố khoảng cách trên GT của `Town01-O-day`, rồi chấm trên chính `Town01-O-day` + `Town01-N-day`. Chạy lại với IDF1 chuẩn: probe cao hơn `M-Base` `+5.11` điểm, theo từng cảnh là `E5@4.5`: `N +8.35` / `O +0.34` và `E4@4.5`: `N +6.34` / `O +3.30`. Trên `Town01-N-day` kết quả giống hệt từng chữ số với `2.5 m`, nên riêng phần tăng thêm do đổi `d_max` (`E4 37.71% → 40.60%`, `E5 39.36% → 40.60%`) là đến từ cảnh dùng để chọn; khoảng cách so với `M-Base` thì không quy hết cho cảnh đó được. Sweep `tau_cluster` cũng chạy trên hai cảnh được báo cáo.
- **Why:** Chỉ có hai cảnh được chuẩn bị và không tách cảnh validation trước khi bắt đầu ablation.
- **Next time:** Chốt tham số trên cảnh validation riêng (hoặc leave-one-scene-out khi đủ cảnh) trước khi nhìn số test. Số chọn trên test luôn phải ghi là in-sample ngay tại chỗ trích dẫn.

## 2026-12-16 WARNING: Nới association vùng confidence thấp tăng `IDF1` nhưng không chạm mục tiêu `35.47%` ở giao thức held-out

- **What happened:** Mở `stage4_low_include_lost` ra config (`941d9ca`, mặc định vẫn `false`) và chạy `python -m eval.run_sct_loso` trên CPU từ cache `063a048ee68f033f` (`git_sha="a93060e"`, `eval/results/sct_lowconf_loso_20261216T035505Z/`). Trên đủ 7 sequence: nền `29.18% IDF1 / 60 IDSW`; (a) LOST vào low stage `31.05% / 114`; (b) `high=0.40` `32.66% / 169`; (b) `high=0.35` `33.83% / 157`; (a+b) `0.40` `34.18% / 239`; (a+b) `0.35` `35.26% / 228`. Leave-one-sequence-out: chọn theo IDF1 thì cả 7 fold lấy (a+b) `0.35` -> `HOTA 32.92% / IDF1 35.26% / IDSW 228` (vượt trần `190`); chọn với ngân sách `IDSW <= 190` (chia theo tỉ lệ frame) thì 6 fold lấy (b) `0.35`, 1 fold lấy (a) -> `HOTA 32.38% / IDF1 34.06% / IDSW 146`.
- **Why:** Recall tăng (`DetA 15.25% -> 18.33%` ở dòng LOSO có ngân sách) nhưng phải trả bằng identity switch và fragmentation (`IDSW 60 -> 146`, `Frag 313 -> 691`). Đưa LOST vào low stage nhân `Frag` lên hơn gấp đôi ngay cả khi dùng một mình (`313 -> 701`).
- **Next time:** Kết quả âm đối với mục tiêu: **tinh chỉnh ngưỡng/low stage không đủ để đạt `IDF1 >= 35.47%` khi vẫn giữ `IDSW <= 190`**. Không promote vào config mặc định trong đợt này. Hướng tiếp theo hợp lý là detector fine-tune cho ảnh aerial, hoặc kiểm chứng `high=0.35` trên tập chưa dùng để thiết kế lưới.

## 2026-12-18 WARNING: `ultralytics` (AGPL-3.0) chuyển từ dependency lõi sang extra tùy chọn `yolo`

- **What happened:** `ultralytics>=8.3.0` (AGPL-3.0) nằm trong `[project].dependencies`, nên mọi `uv sync`/`pip install` (kể cả môi trường CI) đều kéo mã AGPL cùng `ultralytics-thop`, `ultralytics-platform`, `polars`, `httpx2`, `truststore`... dù ranh giới `BaseDetector` đã cô lập nó khỏi lõi. Đã chuyển sang `[project.optional-dependencies] yolo` (`uv lock` chỉ đổi 8 dòng, không đổi phiên bản gói nào; `uv tree --invert --package ultralytics` chỉ còn `edge-mtmc-tracker (extra: yolo)`). `UltralyticsDetector` nay import có bảo vệ: module vẫn nạp được khi thiếu gói, và `warmup()`/`predict_batch()` (đầu tiên cần nạp weights) cùng `ops.export_trt.export_yolo_onnx` ném `ImportError` nêu rõ `uv sync --extra yolo` / `pip install 'edge-mtmc-tracker[yolo]'`. Image `ops/Dockerfile.central` vốn không cài `ultralytics` (không đổi).
- **Why:** Mục `2026-12-07` đã nêu rủi ro AGPL nhưng chỉ tách ở tầng mã, chưa tách ở tầng cài đặt: bản cài mặc định vẫn chứa AGPL. Hệ quả cần biết: (1) `uv sync` không kèm `--extra yolo` sẽ **gỡ** `ultralytics` khỏi `.venv` hiện có; (2) detector mặc định của edge (`type: ultralytics`) và `ops.export_trt --weights` yêu cầu extra này; `--detector trt`/`color_box` và `export_trt --onnx` thì không; (3) `cache_metadata()["ultralytics_version"]` là `"not-installed"` khi thiếu gói, nên cache detection ghi bởi môi trường có `ultralytics` sẽ không khớp key ở môi trường không có nó.
- **Next time:** CI CPU không cài extra này (`sync_cpu_env.sh` không đổi); `tests/unit/test_ultralytics_optional_extra.py` mô phỏng thiếu gói, kiểm tra thông báo hành động được, kiểm tra phần còn lại của package import được và kiểm tra `pyproject.toml`/`uv.lock` không để `ultralytics` lọt lại vào dependency mặc định (kể cả qua gói khác). Suite `tests/unit -m "not gpu"` từ `439` lên `443` (`+4` test mới; không test nào bị bỏ/skip). Không thêm gói nào phụ thuộc `ultralytics` ngoài extra `yolo`; nếu thương mại hóa, thay bằng detector `Apache-2.0` sau `BaseDetector`.
