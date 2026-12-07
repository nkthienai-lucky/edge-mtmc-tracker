# 08 — Evaluation, Testing Strategy & Implementation Roadmap

> **Tài liệu liên quan:** [STATUS.md](../STATUS.md) · [03 — Datasets & Benchmarks](./03-DATASETS-AND-BENCHMARKS.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md)

---

## 1. Chiến lược kiểm thử (Testing Pyramid)

Để đảm bảo lõi thuật toán Tracking không sai lệch toán học âm thầm và hệ thống Edge-Cloud chạy ổn định khi mở rộng đa luồng, bộ test được chia thành **4 tầng bắt buộc**:

### Tầng 1 — Unit Tests (`tests/unit/`, chạy nhanh `< 5s` không cần GPU)
- **`test_cbiou.py`:** Kiểm tra công thức nở box giữ nguyên tâm ($w^\beta = w(1+\beta)$), kiểm chứng trường hợp 2 box tách rời (`IoU = 0`) nhưng khớp ở Stage 3 ($\beta_2 = 0.50$), kiểm tra thứ tự cascade.
- **`test_nsa_kalman.py`:** Kiểm tra độ lệch cập nhật trạng thái khi `conf = 0.95` so với `conf = 0.20` (box tự tin thấp ít kéo lệch vận tốc hơn), kiểm tra kẹp ngưỡng $\alpha_{\min}, \alpha_{\max}$ không chia cho `0`.
- **`test_quality_gate.py`:** Kiểm tra 4 trigger của `Lazy Quality Gate`, chặn keyframe khi `occlusion_iou` cao, và giới hạn trần $M_{\max}$ keyframe/tracklet.
- **`test_spatio_temporal.py`:** Kiểm tra đồ thị camera `cannot-link`, loại cặp sai khoảng thời gian $[t_{\min}, t_{\max}]$, và kiểm tra khoảng cách mặt đất `world_xy`.
- **`test_reranking.py`:** Kiểm tra tính chất đối xứng/chuẩn hóa của Jaccard distance trong $k$-Reciprocal Re-ranking.
- **`test_rules_state_machine.py`:** Giả lập chuỗi tọa độ theo thời gian để test chuyển trạng thái `IDLE -> PENDING -> CONFIRMED -> COOLDOWN -> RESOLVED`, xác minh xe chạy chậm không kích hoạt `ILLEGAL_PARKING`.

### Tầng 2 — Integration Tests (`tests/integration/`)
- **Multi-Cam Pipeline Round-trip:** Chạy dữ liệu giả lập gồm 2 camera có 3 đối tượng đi xuyên vùng nhìn qua **Redis Streams thật** → kiểm tra Central Server hợp nhất thành đúng `3 Global ID` và FastAPI trả JSON hợp lệ.
- **Data Contract Validation:** Kiểm tra encode/decode embedding `float16` Base64 giữ nguyên cosine similarity với sai số $< 10^{-3}$.

### Tầng 3 — Algorithmic Regression (`eval/run_sct_eval.py` & `eval/run_mtmc_eval.py`)
- Mọi thay đổi trong `tracking/` phải chạy lại tập validation chuẩn trên `VisDrone-MOT` / `Wildtrack` qua **`TrackEval`** để đảm bảo không làm tụt `HOTA` hoặc `IDF1` so với mốc đã ghi trong `STATUS.md`.
- Tự động lưu file JSON kết quả mỗi lần chạy kèm `git_sha`, `config_hash`, `timestamp` vào `eval/results/` (ignored khỏi Git, tóm tắt đưa vào `STATUS.md`).

### Tầng 4 — Edge Load & Soak Tests (`eval/bench_edge.py`)
- Chạy đồng thời **4 Edge Node containers** trong `15–30 phút` liên tục trên `RTX 5060 (8 GiB)`:
  - Xác nhận Peak VRAM `< 6,600 MiB` (không OOM).
  - Xác nhận bộ nhớ RAM Central Server không tăng tuyến tính (TTL eviction hoạt động).
  - Đo phân phối độ trễ Central `P50 / P95 / P99` và tổng băng thông mạng (`KB/s/camera`).

---

## 2. Quy chuẩn cấu hình tái lập (Reproducibility)

Mọi thí nghiệm chạy qua config YAML (không hardcode tham số trong code Python):

```yaml
# Ví dụ configs/trackers/e5_full_mtmc.yaml
experiment_id: "E5_wildtrack_fp16"
seed: 42
detector:
  backend: "tensorrt"
  model: "yolo11s"
  precision: "fp16"
  imgsz: 640
  conf_low: 0.15
  conf_high: 0.55
sct:
  target_fps: 15.0
  buffer_seconds: 2.0
  cbiou_beta1: 0.25
  cbiou_beta2: 0.50
  nsa_kalman: true
  use_cmc: false
lazy_reid:
  model: "osnet_x0_25"
  min_quality: 0.45
  max_keyframes_per_track: 8
  refresh_seconds: 2.0
mtmc:
  mode: "offline_hac"          # hoặc "online_sliding_window"
  use_spatio_temporal: true
  use_reranking: true
  rerank_k1: 10
  rerank_lambda: 0.3
```

---

## 3. Lộ trình triển khai chi tiết 8 tuần (`M1 → M5`)

| Tuần | Milestone | Công việc cụ thể | Definition of Done (DoD) |
|---|---|---|---|
| **Tuần 1–2** | **M1: Datasets & Baseline `B0`** | Cài đặt môi trường `uv` tương thích `RTX 5060` (`sm_120`); tải & chuẩn hóa `VisDrone-MOT` và `Wildtrack` (kèm `Synthehicle` nếu chọn Track A); tích hợp `TrackEval`; chạy `YOLO11s + Vanilla ByteTrack` | Chạy `eval/run_sct_eval.py` ra bảng số liệu `B0` (`HOTA, IDF1, MOTA, IDSW, FPS`) và lưu vào `STATUS.md` |
| **Tuần 3–4** | **M2: Improved SCT (`E1–E2`)** | Cài đặt `C-BIoU`, `NSA Kalman`, `FPS-invariant buffer`, `CMC` (cho VisDrone), `MOD Motion Gate`; viết đầy đủ Unit Test Tầng 1 | `pytest tests/unit` pass 100%; `E2` vượt `B0` rõ rệt về `IDF1` và giảm `IDSW` |
| **Tuần 5–6** | **M3: Lazy Re-ID & MTMC (`E3–E5`)** | Cài đặt `Lazy Quality Gate`, `Quality Pooling`, `Spatio-Temporal Graph`, `FAISS Online Associator`, `k-Reciprocal + HAC Offline` | Hoàn thành full bảng Ablation `M-Base → E3 → E4 → E5`; chứng minh giảm `≥ 80%` Re-ID forward pass |
| **Tuần 7** | **M4: Edge TensorRT & Docker Sim** | Export ONNX & build TensorRT `FP16`/`INT8` trên RTX 5060; dựng `docker-compose.yml` 4 Edge Nodes + Redis + Central + Prometheus | Đo thực tế trade-off `FP32 vs FP16 vs INT8`; chạy 4 luồng `< 6.5 GiB` VRAM; băng thông `< 10 KB/s/cam` |
| **Tuần 8** | **M5: Smart City Rules & 2D Map UI** | Cài đặt State Machine chống báo giả (Illegal Parking, Intrusion, Loitering, MOD Abandoned); hoàn thiện FastAPI + WebSocket + 2D Map UI; test proxy metrics trên video giao thông VN | Full test suite pass; có video/screenshot demo 2D Map đa camera và báo cáo hoàn chỉnh trong `STATUS.md` |
