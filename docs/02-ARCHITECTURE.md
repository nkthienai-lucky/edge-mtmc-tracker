# 02 — System Architecture (Kiến trúc Edge-Cloud Hybrid)

> **Tài liệu liên quan:** [ADR-001](./adr/ADR-001-edge-cloud-split-and-lazy-reid.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md) · [05 — Edge Optimization](./05-EDGE-OPTIMIZATION-AND-DEPLOYMENT.md) · [06 — Data Contracts](./06-DATA-CONTRACTS-AND-API-SPEC.md)

---

## 1. Triết lý thiết kế kiến trúc

Hệ thống được thiết kế theo mô hình **Edge-Cloud Split (Tách biệt Xử lý Thị giác tại Biên & Hợp nhất Không gian-Thời gian tại Trung tâm)** với 4 nguyên tắc cốt lõi:

1. **Zero Raw Video Upstream:** Video thô chỉ tồn tại trong bộ nhớ cục bộ của Edge Node (hoặc GPU NVDEC buffer). Mọi liên lạc ra ngoài chỉ là metadata cấu trúc và embedding nén `float16`.
2. **Decoupled Runtime vs Algorithm Core:** Toàn bộ thuật toán Tracking (`C-BIoU`, `NSA Kalman`, `Lazy Gate`, `ST Graph`, `Re-ranking`) viết thuần Python/NumPy/SciPy tách rời khỏi engine suy luận (`PyTorch` / `ONNX Runtime` / `TensorRT`). Nhờ vậy, cùng một lõi thuật toán có thể chạy cả trong **offline benchmark** lẫn **real-time Docker Edge Node**.
3. **Deterministic Benchmark Parity:** Có hai chế độ chạy dùng chung code lõi:
   - **Offline Evaluation Mode:** Đọc chuỗi ảnh/video + camera calibration từ disk, chạy tuần tự/batch để xuất file chuẩn MOT/MTMC chấm `TrackEval`.
   - **Online Streaming Mode:** Chạy phân tán nhiều Edge Node container đẩy qua **Redis Streams** về **Central MTMC Server** trong cửa sổ thời gian thực.
4. **Fail-Safe & Bounded Memory:** Tại Central Server, cả FAISS index, Sliding Window tracklets và state machine cảnh báo đều có cơ chế TTL eviction để chạy liên tục nhiều giờ mà không rò rỉ RAM/VRAM.

---

## 2. Kiến trúc 4 tầng chi tiết

```mermaid
flowchart TB
    subgraph L1["1. Edge Node Layer (1-4 Camera / Node)"]
        ING["Ingest (RTSP / Video Reader / NVDEC)"]
        MOD["MOD Motion Gate (MOG2 / Frame-Diff)"]
        DET["Detector Engine (YOLO11 TensorRT FP16/INT8)"]
        CMC["Optional CMC (Sparse Optical Flow / ORB)"]
        SCT["Improved SCT (C-BIoU + NSA Kalman)"]
        QG["Lazy Quality Gate (Conf + Non-Occlusion + Sharpness + Area)"]
        REID["Lightweight Re-ID (OSNet-x0.25 / ResNet18-IBN)"]
        PUB["Telemetry & Metadata Publisher"]

        ING --> MOD
        MOD -->|"Active frames"| DET
        ING -.->|"Static skip / heartbeat"| PUB
        DET --> SCT
        CMC -.->|"Camera affine warp"| SCT
        SCT --> QG
        QG -->|"Only selected keyframes"| REID
        SCT --> PUB
        REID --> PUB
    end

    subgraph L2["2. Message Bus Layer"]
        RS["Redis Streams (mtmc:tracklets / mtmc:keyframes / mtmc:alerts)"]
    end

    subgraph L3["3. Central MTMC & Analytics Layer"]
        BUF["Tracklet Sliding Window Buffer"]
        HOMO["Ground-Plane Homography Projector"]
        STG["Spatio-Temporal Camera Graph (Topology & Time Window)"]
        POOL["Quality-Weighted Embedding Pooler"]
        FAISS["FAISS FlatIP Index (Active Global Gallery)"]
        MATCH["Cross-Cam Associator (Online Hungarian / Offline HAC + k-Reciprocal)"]
        GRE["Global ID Registry (Postgres / DuckDB)"]
        RULES["Smart City Rule Engine (Anti-False-Alarm State Machine)"]

        BUF --> HOMO
        HOMO --> STG
        BUF --> POOL
        POOL --> FAISS
        STG --> MATCH
        FAISS --> MATCH
        MATCH --> GRE
        GRE --> RULES
    end

    subgraph L4["4. Presentation & Observability Layer"]
        API["FastAPI REST + WebSocket Server"]
        UI["2D Tactical Map & Multi-Cam Dashboard"]
        PROM["Prometheus Metrics + Grafana"]

        API --> UI
        RULES --> API
        PUB --> PROM
        MATCH --> PROM
    end

    PUB -->|"JSON + float16 b64 (~2-5 KB/s/cam)"| RS
    RS --> BUF
```

### Diễn giải trách nhiệm từng tầng

#### Tầng 1 — Edge Layer (`edge/`)
- **Video Ingest:** Giải mã luồng RTSP hoặc file video benchmark (`PyAV` / `OpenCV` / `NVDEC`), gắn timestamp đồng bộ (`ts_ms`) và chuẩn hóa FPS xử lý (`target_fps`, mặc định `10–15 FPS` cho CCTV).
- **MOD Motion Gate (Tùy chọn cho camera cố định):** Tính tỷ lệ pixel chuyển động bằng `MOG2` hoặc `Frame Difference` có ngưỡng thích nghi. Nếu cảnh tĩnh hoàn toàn qua `N` frame (ban đêm, hành lang vắng), bỏ qua YOLO và chỉ gửi `heartbeat` nhẹ; khi có chuyển động quay lại chạy full pipeline ngay lập tức.
- **Detector Engine:** Giao diện thống nhất `BaseDetector` với 3 backend: `UltralyticsPyTorchDetector`, `ONNXDetector`, `TensorRTDetector` (hỗ trợ batch inference nhiều camera trên cùng 1 Edge Node).
- **Improved SCT:** Duy trì `local_track_id` riêng từng camera bằng `C-BIoU` + `NSA Kalman` (+ `CMC` nếu camera di chuyển/drone).
- **Lazy Quality Gate + Re-ID:** Lọc các box đủ chuẩn chất lượng (độ tự tin cao, không chồng lấn với box khác, sắc nét, kích thước tối thiểu) theo các sự kiện kích hoạt (*Birth, Occlusion-Exit, Periodic Refresh, Zone-Exit*). Chỉ các crop vượt qua gate mới đi qua model Re-ID để sinh vector L2-normalized chuyển sang `float16`.

#### Tầng 2 — Message Bus (`Redis Streams` / `MQTT`)
- Dùng **Redis Streams** (mặc định cho Docker simulation vì nhẹ, hỗ trợ Consumer Group, ACK và replay khi test) hoặc **MQTT** (tùy chọn cho Edge IoT ngoài thực địa).
- Tách 3 stream rõ ràng:
  - `mtmc:updates`: cập nhật vị trí bbox + tọa độ 2D mặt đất theo nhịp (`~5–10 Hz` hoặc batch mỗi `200 ms`).
  - `mtmc:keyframes`: gửi vector Re-ID `float16` chỉ khi Lazy Gate kích hoạt.
  - `mtmc:lifecycle`: sự kiện `track_closed` và `edge_heartbeat`.

#### Tầng 3 — Central MTMC & Analytics (`central/`)
- **Ground-Plane Homography Projector:** Nếu camera có ma trận Homography `H` (`3×3`), chiếu điểm chân đối tượng $(x_{\text{foot}}, y_{\text{foot}})$ sang tọa độ mặt đất thực $(X, Y)$ phục vụ bản đồ 2D, lọc chồng lấn 3D/BEV và tính khoảng cách địa lý.
- **Spatio-Temporal Camera Graph:** Kiểm tra tính khả thi vật lý giữa `cam_i -> cam_j` dựa trên đồ thị kết nối camera và khoảng thời gian di chuyển $[t_{\min}, t_{\max}]$ hoặc vận tốc tối đa $v_{\max}$.
- **Cross-Camera Associator:**
  - *Chế độ Online (Real-time):* Cửa sổ trượt $\Delta W$ (ví dụ 30–120 giây gần nhất), kết hợp FAISS cosine similarity + Spatio-Temporal penalty + thuật toán **Hungarian (Linear Sum Assignment)** để gán `global_id` với độ trễ `< 50 ms`.
  - *Chế độ Offline (Benchmark Maximum Accuracy):* Gom toàn bộ tracklets trong sequence, tính ma trận khoảng cách bằng **$k$-Reciprocal Re-ranking**, áp dụng ràng buộc không trùng thời gian trên cùng camera (*cannot-link constraints*), rồi chạy **Hierarchical Agglomerative Clustering (Average Linkage)**.
- **Smart City Rule Engine:** Nhận luồng `global_id` + `local_track_id` để đánh giá các quy tắc đỗ xe sai quy định, xâm nhập vùng cấm, lảng vảng, vật thể bỏ quên và tổng hợp LPR.

#### Tầng 4 — Presentation & Observability (`ui/` & `ops/`)
- **FastAPI Server:** Cung cấp REST API truy vấn lịch sử quỹ đạo, tìm kiếm đối tượng theo embedding, cấu hình ROI/Topology và đẩy WebSocket real-time lên **2D Tactical Map UI**.
- **Prometheus Metrics:** Theo dõi `edge_fps`, `edge_reid_skip_ratio`, `edge_vram_mb`, `payload_bytes_total`, `central_match_latency_ms`, `active_global_tracks`, `confirmed_alerts_total`.

---

## 3. Luồng tuần tự xử lý một đối tượng xuyên camera (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    participant C1 as "Edge Node Cam-1"
    participant BUS as "Redis Streams"
    participant CEN as "Central MTMC Associator"
    participant RULE as "Smart City Rule Engine"
    participant UI as "2D Tactical Map UI"

    C1->>C1: "Detect + C-BIoU/NSA Track (local_id=12)"
    C1->>C1: "Lazy Gate PASS -> Run OSNet FP16"
    C1->>BUS: "Publish tracklet.keyframe (cam=1, local=12, emb_f16)"
    BUS->>CEN: "Consume keyframe"
    CEN->>CEN: "Search FAISS + Check ST Graph (no prior match)"
    CEN->>CEN: "Allocate global_id=G105, index emb_f16"
    CEN->>UI: "Push WebSocket (G105 on Cam-1)"

    Note over C1,CEN: "Object exits Cam-1 and enters Cam-2 after 18s"

    participant C2 as "Edge Node Cam-2"
    C2->>C2: "Detect + Track (local_id=47) -> Lazy Gate PASS"
    C2->>BUS: "Publish tracklet.keyframe (cam=2, local=47, emb_f16)"
    BUS->>CEN: "Consume keyframe"
    CEN->>CEN: "ST Graph Cam1->Cam2 dt=18s in [5s, 45s] VALID"
    CEN->>CEN: "FAISS Cosine(G105) = 0.89 > threshold -> Link (cam2,47) -> G105"
    CEN->>RULE: "Emit unified trajectory G105"
    RULE->>RULE: "Check ROI Dwell / Intrusion State Machine"
    CEN->>UI: "Update 2D Map (G105 continuous path Cam1 -> Cam2)"
```

---

## 4. Bố cục thư mục mã nguồn dự kiến

Cấu trúc thư mục được thiết kế rõ ràng, phân tách module nghiên cứu thuật toán (`tracking/`), runtime Edge (`edge/`), máy chủ trung tâm (`central/`), đánh giá chuẩn (`eval/`) và hạ tầng Docker (`ops/`):

```text
edge-mtmc-tracker/
├── README.md
├── STATUS.md
├── pyproject.toml
├── configs/
│   ├── datasets/                  # YAML định nghĩa CityFlow, Synthehicle, VisDrone, Wildtrack
│   ├── trackers/                  # Config B0 (ByteTrack), E1 (C-BIoU), E2 (NSA), E3-E5
│   └── topologies/                # Camera topology graph & Homography H matrices
├── tracking/                      # Lõi thuật toán độc lập (pure Python/NumPy/SciPy)
│   ├── sct/
│   │   ├── cbiou.py               # Cascaded Buffered IoU matching
│   │   ├── nsa_kalman.py          # Noise-Scale Adaptive Kalman Filter
│   │   ├── cmc.py                 # Sparse Optical Flow / ORB Camera Motion Compensation
│   │   ├── mod_gate.py            # MOG2 / Frame-diff Moving Object Detection Gate
│   │   └── tracker.py             # Improved SCT orchestrator
│   ├── reid/
│   │   ├── quality_gate.py        # Lazy Quality-Aware keyframe scoring & trigger logic
│   │   └── pooling.py             # Quality-weighted tracklet embedding pooling
│   └── mtmc/
│       ├── spatio_temporal.py     # Camera Topology Graph & transition time priors
│       ├── reranking.py           # k-Reciprocal Re-ranking
│       ├── online_associator.py   # Sliding-window FAISS + Hungarian MTMC
│       └── offline_cluster.py     # Hierarchical Agglomerative Clustering (benchmark mode)
├── edge/                          # Edge Node Runtime (Multi-stream & TensorRT/ONNX)
│   ├── ingest.py                  # Video / RTSP reader + FPS normalizer
│   ├── detectors/                 # PyTorch / ONNX / TensorRT YOLO11 backends
│   ├── embedders/                 # PyTorch / ONNX / TensorRT OSNet & Vehicle Re-ID
│   ├── publisher.py               # Redis Streams / MQTT float16 serializer + metrics
│   └── main.py                    # Edge Node worker entrypoint
├── central/                       # Central MTMC Server & Smart City Rules
│   ├── consumer.py                # Redis Streams consumer + tracklet state store
│   ├── gallery.py                 # FAISS gallery + TTL eviction
│   ├── rules/                     # Anti-False-Alarm state machine & Smart City modules
│   ├── db.py                      # Postgres / DuckDB persistence
│   └── api.py                     # FastAPI REST + WebSocket + Prometheus /metrics
├── eval/                          # Benchmark & Proxy Metric Harness
│   ├── prepare_datasets.py        # Chuẩn hóa GT sang format TrackEval MOT/MTMC
│   ├── run_sct_eval.py            # Chạy Ablation B0 -> E2 +CMC trên VisDrone/MOT17
│   ├── run_mtmc_eval.py           # Chạy Ablation E3 -> E5 trên Wildtrack/Synthehicle/CityFlow
│   ├── proxy_metrics.py           # Đo không cần GT (Unique ID ratio, Frag rate, Count MAE)
│   └── bench_edge.py              # Benchmark FP32 vs FP16 vs INT8, VRAM, Bandwidth
├── ops/                           # Deployment & Simulation Infrastructure
│   ├── docker-compose.yml         # 3-4 Edge Nodes + Redis + Central + Prometheus + UI
│   ├── Dockerfile.edge            # CUDA/TensorRT edge container
│   ├── Dockerfile.central         # Lightweight CPU central aggregator
│   └── export_trt.py              # ONNX -> TensorRT FP16/INT8 PTQ calibration script
├── ui/                            # 2D Tactical Map & Multi-Cam Demo Dashboard
└── tests/                         # Unit tests (SCT, Re-ID gate, ST graph, API) & integration
```
