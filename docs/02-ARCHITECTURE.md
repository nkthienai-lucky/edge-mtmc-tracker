# 02 — System Architecture (Kiến trúc Edge-Cloud Hybrid)

> **Tài liệu liên quan:** [ADR-001](./adr/ADR-001-edge-cloud-split-and-lazy-reid.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md) · [05 — Edge Optimization](./05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md) · [06 — Data Contracts](./06-DATA-CONTRACTS-AND-API-SPEC.md)

---

## 1. Triết lý thiết kế kiến trúc

Hệ thống được thiết kế theo mô hình **Edge-Cloud Split (Tách biệt Xử lý Thị giác tại Biên & Hợp nhất Không gian-Thời gian tại Trung tâm)** với 4 nguyên tắc cốt lõi:

1. **Zero Raw Video Upstream *(mặc định v1)*:** Video thô chỉ tồn tại trong bộ nhớ cục bộ của Edge Worker (hoặc GPU NVDEC buffer). Mọi liên lạc ra ngoài chỉ là metadata cấu trúc và embedding nén `512-dim float16` *(nếu bật Tier-2 Cloud Verifier ở v2, Edge chỉ cấp crop theo yêu cầu sau khi có ứng viên vi phạm/cảnh báo)*.
2. **Decoupled Runtime vs Algorithm Core:** Toàn bộ thuật toán Tracking (`C-BIoU`, `NSA Kalman`, `Lazy Gate`, `ST Graph`, `Re-ranking`) viết thuần Python/NumPy/SciPy tách rời khỏi engine suy luận (`PyTorch` / `ONNX Runtime` / `TensorRT 10.8+`) qua `BaseDetector` (hỗ trợ cả `YOLO11` AGPL-3.0 cho R&D lẫn `RT-DETR`/`DEIMv2-Nano` Apache-2.0 thương mại). Nhờ vậy, cùng một lõi thuật toán chạy được cả trong **offline benchmark** lẫn **real-time Batched Edge Worker**.
3. **Deterministic Benchmark Parity:** Có hai chế độ chạy dùng chung code lõi:
   - **Offline Evaluation Mode:** Đọc chuỗi ảnh/video + camera calibration từ disk, chạy tuần tự/batch để xuất file chuẩn MOT/MTMC chấm `TrackEval` & MTMC evaluator.
   - **Online Streaming Mode:** Chạy **1 Native WSL2 Single-Process Multi-Stream Batched GPU Worker** (kết nối `MediaMTX` RTSP) đẩy qua **`NATS JetStream`** về **Central MTMC Server** trong cửa sổ thời gian thực *(Docker WSL2 chỉ chạy CPU infra)*.
4. **Fail-Safe & Bounded Memory:** Tại Central Server, cả **`Qdrant`** (hoặc `USearch` embedded), Sliding Window tracklets và state machine cảnh báo đều có cơ chế TTL eviction để chạy liên tục nhiều giờ mà không rò rỉ RAM/VRAM.

---

## 2. Kiến trúc 4 tầng chi tiết (`v1` Locked Stack)

```mermaid
flowchart TB
    subgraph L1["1. Edge Worker Layer (1 Native WSL2 Batched Process / 4 Cameras)"]
        ING["Ingest (MediaMTX RTSP / FFmpeg NVDEC / PyNvVideoCodec)"]
        MOD["MOD Motion Gate (Dual-Rate Background / Frame-Diff)"]
        DET["Detector Engine (BaseDetector: YOLO11 / RT-DETR / DEIMv2 TRT 10.8+ FP16)"]
        CMC["Optional CMC (Sparse Optical Flow / ORB)"]
        SCT["Improved SCT (C-BIoU + NSA Kalman)"]
        QG["Lazy Quality Gate (Conf + Non-Occlusion + Area + Opt Sharpness)"]
        REID["Standalone TRT FP16 Re-ID (OSNet-AIN / ResNet18-IBN, 512-dim)"]
        PUB["Telemetry & Metadata Publisher"]

        ING --> MOD
        MOD -->|"Active frames"| DET
        ING -.->|"Static skip / heartbeat"| PUB
        DET --> SCT
        CMC -.->|"Camera affine warp"| SCT
        SCT --> QG
        QG -->|"CV-CUDA VarShape GPU crop"| REID
        SCT --> PUB
        REID --> PUB
    end

    subgraph L2["2. Message Bus Layer (Docker CPU)"]
        BUS["NATS JetStream (mtmc.updates / mtmc.keyframes / mtmc.lifecycle)"]
    end

    subgraph L3["3. Central MTMC & Analytics Layer (Docker CPU)"]
        BUF["Tracklet Sliding Window Buffer"]
        HOMO["Ground-Plane Homography Projector"]
        STG["Spatio-Temporal Camera Graph (Topology & Time Window)"]
        POOL["Quality-Weighted Embedding Pooler"]
        QDR["Qdrant Filter-Aware HNSW / USearch (Active Global Gallery)"]
        MATCH["Cross-Cam Associator (Online Hungarian / Offline Constrained HAC + k-Reciprocal)"]
        GRE["Global ID Registry (SQLite / DuckDB)"]
        RULES["Smart City Rule Engine (Anti-False-Alarm State Machine)"]

        BUF --> HOMO
        HOMO --> STG
        BUF --> POOL
        POOL --> QDR
        STG --> MATCH
        QDR --> MATCH
        MATCH --> GRE
        GRE --> RULES
    end

    subgraph L4["4. Presentation & Observability Layer"]
        API["FastAPI REST + WebSocket Server"]
        UI["2D Tactical Map & Rerun.io (.rrd) Replay"]
        PROM["Prometheus Metrics (Optional Local Dev)"]

        API --> UI
        RULES --> API
        PUB --> PROM
        MATCH --> PROM
    end

    PUB -->|"JSON + 512-dim f16 b64 (~3.2-5.5 KB/s/cam)"| BUS
    BUS --> BUF
```

### Diễn giải trách nhiệm từng tầng

#### Tầng 1 — Edge Layer (`edge/`)
- **Video Ingest:** Kết nối luồng RTSP từ `MediaMTX` hoặc file video benchmark (`FFmpeg NVDEC` / `PyNvVideoCodec`, `OpenCV` fallback CPU cho ảnh tĩnh), gắn timestamp đồng bộ (`ts_ms`) và chuẩn hóa FPS xử lý (`target_fps`, mặc định `10–15 FPS` cho CCTV). *(Lưu ý: `GStreamer nvcodec` dành cho Linux bare-metal/Jetson có quyền cài package hệ thống.)*
- **MOD Motion Gate (Tùy chọn cho camera cố định):** Kiểm tra tỷ lệ pixel chuyển động. Nếu cảnh tĩnh hoàn toàn qua `N` frame (ban đêm, hành lang vắng), bỏ qua Detector và chỉ gửi `heartbeat` nhẹ; khi có chuyển động quay lại chạy full pipeline ngay lập tức.
- **Detector Engine:** Giao diện thống nhất `BaseDetector` với 3 backend: `PyTorchDetector`, `ONNXDetector`, `TensorRTDetector` (hỗ trợ batch `B=4` camera trong 1 CUDA context trên `RTX 5060`), tách biệt `YOLO11` (`AGPL-3.0`) khỏi `RT-DETR`/`DEIMv2-Nano` (`Apache-2.0`).
- **Improved SCT:** Duy trì `local_track_id` riêng từng camera bằng `C-BIoU` + `NSA Kalman` (+ `CMC` nếu camera di chuyển/drone).
- **Lazy Quality Gate + Re-ID:** Lọc các box đủ chuẩn chất lượng theo các sự kiện kích hoạt (*Birth, Occlusion-Exit, Periodic Refresh, Zone-Exit*). Chỉ các crop vượt qua gate mới được `CV-CUDA`/`Kornia` crop trên GPU và đi qua standalone TRT `FP16` Re-ID engine để sinh vector `512-dim` L2-normalized chuyển sang `float16`.

#### Tầng 2 — Message Bus (`NATS JetStream` / `Valkey`)
- Dùng **`NATS JetStream`** (Apache-2.0, chạy nhẹ trên Docker CPU; có thể đổi sang `Valkey` BSD-3 hoặc `EMQX Serverless` ở v2).
- Tách 3 subject rõ ràng:
  - `mtmc.updates`: cập nhật vị trí bbox + tọa độ 2D mặt đất theo nhịp (`~5–10 Hz` hoặc batch mỗi `200 ms`).
  - `mtmc.keyframes`: gửi vector Re-ID `512-dim float16` chỉ khi Lazy Gate kích hoạt.
  - `mtmc.lifecycle`: sự kiện `tracklet.closed` và `edge.heartbeat`.

#### Tầng 3 — Central MTMC & Analytics (`central/`)
- **Ground-Plane Homography Projector:** Nếu camera có ma trận Homography `H` (`3×3`), chiếu điểm chân đối tượng $(x_{\text{foot}}, y_{\text{foot}})$ sang tọa độ mặt đất thực $(X, Y)$ phục vụ bản đồ 2D và tính khoảng cách địa lý.
- **Spatio-Temporal Camera Graph:** Kiểm tra tính khả thi vật lý giữa `cam_i -> cam_j` dựa trên đồ thị kết nối camera và khoảng thời gian di chuyển $[t_{\min}, t_{\max}]$ hoặc vận tốc tối đa $v_{\max}$.
- **Cross-Camera Associator:**
  - *Chế độ Online (Real-time):* Cửa sổ trượt $\Delta W$ (ví dụ 30–120 giây gần nhất), lọc theo `cam_id`/`timestamp` trực tiếp trên **`Qdrant`** (Filter-Aware HNSW; hoặc `USearch` embedded) + Spatio-Temporal penalty + **Hungarian Algorithm** để gán `global_id` với độ trễ `P95 <= 50 ms`.
  - *Chế độ Offline (Benchmark Maximum Accuracy):* Gom toàn bộ tracklets trong sequence, áp dụng `cannot-link` mask, tính ma trận khoảng cách bằng **$k$-Reciprocal Re-ranking**, rồi chạy **Constrained Hierarchical Agglomerative Clustering (Complete Linkage)** (`FAISS` chỉ dùng cho batch eval offline nếu cần).
- **Smart City Rule Engine:** Nhận luồng `global_id` + `local_track_id` để đánh giá các quy tắc đỗ xe sai quy định, xâm nhập vùng cấm, lảng vảng, và vật thể bỏ quên.

#### Tầng 4 — Presentation & Observability (`ui/` & `ops/`)
- **FastAPI Server:** Cung cấp REST API truy vấn lịch sử quỹ đạo, tìm kiếm đối tượng theo embedding, cấu hình ROI/Topology và đẩy WebSocket real-time lên **2D Tactical Map UI** / xuất `.rrd` replay cho **`Rerun.io`**.
- **Metrics:** Theo dõi `edge_fps`, `edge_reid_skip_ratio`, `edge_vram_mb`, `payload_bytes_total`, `central_match_latency_ms`, `active_global_tracks`, `confirmed_alerts_total`.

---

## 3. Luồng tuần tự xử lý một đối tượng xuyên camera (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    participant C1 as "Edge Batched Worker (Cam-1)"
    participant BUS as "NATS JetStream"
    participant CEN as "Central MTMC Associator"
    participant RULE as "Smart City Rule Engine"
    participant UI as "2D Tactical Map UI"

    C1->>C1: "Detect + C-BIoU/NSA Track (local_id=12)"
    C1->>C1: "Lazy Gate PASS -> Standalone TRT Re-ID (512-dim f16)"
    C1->>BUS: "Publish mtmc.keyframes (cam=1, local=12, emb_f16)"
    BUS->>CEN: "Consume keyframe"
    CEN->>CEN: "Search Qdrant + Check ST Graph (no prior match)"
    CEN->>CEN: "Allocate global_id=G105, upsert Qdrant"
    CEN->>UI: "Push WebSocket (G105 on Cam-1)"

    Note over C1,CEN: "Object exits Cam-1 and enters Cam-2 after 18s"

    participant C2 as "Edge Batched Worker (Cam-2)"
    C2->>C2: "Detect + Track (local_id=47) -> Lazy Gate PASS"
    C2->>BUS: "Publish mtmc.keyframes (cam=2, local=47, emb_f16)"
    BUS->>CEN: "Consume keyframe"
    CEN->>CEN: "ST Graph Cam1->Cam2 dt=18s in [5s, 45s] VALID"
    CEN->>CEN: "Qdrant Cosine(G105) = 0.89 > threshold -> Link (cam2,47) -> G105"
    CEN->>RULE: "Emit unified trajectory G105"
    RULE->>RULE: "Check ROI Dwell / Intrusion State Machine"
    CEN->>UI: "Update 2D Map (G105 continuous path Cam1 -> Cam2)"
```

---

## 4. Bố cục thư mục mã nguồn dự kiến

Cấu trúc thư mục được thiết kế rõ ràng, phân tách module nghiên cứu thuật toán (`tracking/`), runtime Edge (`edge/`), máy chủ trung tâm (`central/`), đánh giá chuẩn (`eval/`) và hạ tầng CPU Docker (`ops/`):

```text
edge-mtmc-tracker/
├── README.md
├── STATUS.md
├── LESSONS.md
├── LICENSE
├── .python-version                # 3.12 (uv pinned)
├── pyproject.toml                 # Python 3.12 + torch cu128 + runtime/eval deps
├── configs/
│   ├── datasets/                  # YAML định nghĩa Synthehicle & VisDrone-MOT
│   ├── edge/                      # YAML Edge worker (walking_skeleton_2cam.yaml, ...)
│   ├── mtmc/                      # Config M-Base, E3, E4, E5 Synthehicle MTMC
│   └── trackers/                  # Config B0 (ByteTrack), E1 (C-BIoU), E2 (NSA Kalman), E2+CMC
├── tracking/                      # Lõi thuật toán độc lập (pure Python/NumPy/SciPy)
│   ├── types.py                   # Kiểu dữ liệu tracklet, TrackState, ClosedTrackEvent
│   ├── sct/
│   │   ├── base.py                # Interface BaseSCTTracker
│   │   ├── bytetrack_adapter.py   # Wrapper Baseline B0 (ByteTrack)
│   │   ├── cbiou.py               # Cascaded Buffered IoU matching + size-ratio guard
│   │   ├── kalman.py              # Scale-proportional NSA Kalman + w,h clamp
│   │   ├── cmc.py                 # Sparse Optical Flow Camera Motion Compensation
│   │   ├── mod_gate.py            # Dual-rate / MOG2 Moving Object Detection Gate
│   │   ├── improved_tracker.py    # Improved SCT orchestrator (C-BIoU + NSA + CMC + MOD)
│   │   └── factory.py             # Factory create_tracker() cho EdgeWorker & eval
│   ├── reid/
│   │   ├── quality_gate.py        # Lazy Quality-Aware keyframe scoring & trigger logic
│   │   ├── embedder.py            # BaseReIDEmbedder (OnnxReIDEmbedder / TorchReIDEmbedder, f16 codec)
│   │   └── cache.py               # Pickle-free .npz ReIDEmbeddingCache
│   └── mtmc/
│       ├── pooling.py             # Quality-weighted tracklet embedding pooling
│       ├── topology.py            # CameraTopology & SpatioTemporalGraph (homography + bounds)
│       ├── gallery.py             # VectorGallery (InMemory & Qdrant với shadow fallback)
│       ├── online_associator.py   # Sliding-window Qdrant + ST + Hungarian MTMC
│       └── offline_associator.py  # Constrained HAC & Masked k-Reciprocal Re-ranking
├── edge/                          # Native WSL2 Single-Process Batched GPU Worker
│   ├── ingest.py                  # MediaMTX RTSP / VideoFileSource reader
│   ├── detectors/                 # BaseDetector, UltralyticsDetector, CachedDetector
│   ├── publisher.py               # NATS JetStream serializer (5Hz coalesced updates + f16 keyframes)
│   └── main.py                    # EdgeWorker batched GPU inference + Lazy Re-ID loop
├── central/                       # Central MTMC Server (Docker CPU / Local FastAPI)
│   ├── store.py                   # TrackStore RAM sliding-window + MTMC state + lock-free Qdrant I/O
│   ├── consumer.py                # NATS JetStream consumer + schema dispatch
│   ├── api.py                     # FastAPI REST + WebSocket /ws/live-map + /metrics
│   └── rules/                     # (M5) Anti-False-Alarm state machine & Smart City modules
├── eval/                          # Benchmark & Evaluator Harness
│   ├── prepare_datasets.py        # Chuẩn hóa VisDrone-MOT & track GT
│   ├── prepare_synthehicle.py     # Tải/chuẩn hóa Synthehicle + CARLA Z=0 homography topology
│   ├── class_mapping.py           # Ánh xạ 6/4 lớp chuẩn & lọc phương tiện
│   ├── trackeval_shim.py          # NumPy 2.x shim cho JonathonLuiten/TrackEval
│   ├── mtmc_metrics.py            # Bộ chấm MTMC thuần NumPy/SciPy (IDF1, HOTA, MOTA, IDSW w/x)
│   ├── run_sct_eval.py            # Chạy Ablation B0 -> E2+CMC trên VisDrone-MOT
│   ├── run_mtmc_eval.py           # Chạy Ablation M-Base -> E5 (Offline HAC & Online Qdrant)
│   └── bench_edge.py              # (M4) Benchmark FP32 vs FP16 vs INT8, VRAM, Bandwidth
├── ops/                           # CPU Infra & TRT Export (no --gpus all on WSL2)
│   ├── docker-compose.yml         # MediaMTX + NATS JetStream + Qdrant
│   ├── mediamtx.yml               # Cấu hình VMS Media Plane RTSP/WebRTC
│   └── export_trt.py              # (M4) ONNX (onnxslim) -> Python trt.Builder FP16/INT8
├── ui/                            # (M5) 2D Tactical Map & Rerun.io (.rrd) Demo Viewer
├── tests/                         # Unit tests (tests/unit/) & live NATS/Qdrant integration (tests/integration/)
└── (v2 optional layout: crates/edge-rs/, cloudflare/, go2rtc/)
```
