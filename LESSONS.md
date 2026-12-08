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
