# ADR-004: Kiến trúc tổng thể CV — Monolith VMS Backbone vs Các Repo Dự án Độc lập + Thin SDK

- **Trạng thái:** Accepted (`2026-12-07`) — *Amended for Option B Independent Polyrepos & updated P3 (`open-vocab-video-analytics`)*
- **Phạm vi:** Chiến lược tổ chức toàn bộ workspace `AI-Engineer-CV` (`edge-mtmc-tracker`, `smart-traffic-vn`, `open-vocab-video-analytics`, `bev-3d-perception`)

---

## 1. Bối cảnh & Câu hỏi kiến trúc (Context)

Khi mở rộng workspace `AI-Engineer-CV` từ dự án đầu tiên (`edge-mtmc-tracker`) sang nhiều bài toán khác như **Giao thông thông minh VN**, **Open-Vocabulary Video Analytics**, hay **3D BEV Perception**, có hai hướng thiết kế đối lập nhau:

1. **Xây 1 repo xương sống kiểu VMS (Video Management System) làm nền tảng chung:** Tự viết hệ thống quản lý camera, giải mã RTSP, lưu trữ video/NVR, phân quyền user, giao diện xem lại (playback), rồi cắm từng bài toán AI vào làm plugin/service phía sau.
2. **Triển khai các hệ thống xử lý khác nhau trong các repo riêng biệt:** Mỗi dự án AI tự quản lý pipeline ingest, inference, tracking và output tối ưu riêng cho bài toán của nó.

---

## 2. Phân tích 3 phương án

| Tiêu chí đánh giá | Phương án A: Monolith VMS Backbone Repo | Phương án B: Tách hoàn toàn (Zero Sharing) | Phương án C (Chọn): Standalone AI Repos + Commodity VMS (`MediaMTX`) + Thin SDK sau Project 2 |
|---|---|---|---|
| **Tốc độ ra sản phẩm AI/CV** | **Chậm:** Tốn 60–70% thời gian làm hạ tầng media/NVR/auth thay vì thuật toán CV & Tracking | **Nhanh:** Đi thẳng vào model, tracking và benchmark | **Nhanh:** Tận dụng `MediaMTX` làm tầng VMS miễn phí, tập trung 100% vào AI/Tracking |
| **Xung đột thư viện (CUDA/Deps)** | **Rất cao:** `YOLO/TensorRT`, `MMPose`, `Open3D/BEV`, `DeepStream` dễ xung đột phiên bản PyTorch/CUDA trong 1 repo | **Bằng 0:** Mỗi repo khóa môi trường `uv` / Docker riêng | **Bằng 0:** Mỗi repo độc lập hoàn toàn về dependencies |
| **Chất lượng kiến trúc theo bài toán** | Bị ép vào 1 khuôn (ví dụ Đá bóng dùng clip Broadcast + Pitch Homography, không giống CCTV RTSP) | Tối ưu hoàn toàn cho từng domain (ITS vs Sports vs 3D) | Tối ưu riêng cho từng domain, không bị gò bó bởi khung VMS |
| **Tránh lặp code & đồng bộ chuẩn** | Tốt (dùng chung code) | **Kém:** Dễ copy-paste lệch chuẩn log, mã lỗi, wrapper ONNX/TRT | **Tốt:** Thống nhất ngay từ đầu bằng *Contracts* (`CONVENTIONS.md`), chỉ tách `cv-edge-sdk` khi có từ 2 dự án dùng thật |
| **Giá trị Portfolio / Tuyển dụng** | Loãng thành dự án CRUD/Media Server hơn là AI/CV Engineer | Rõ ràng từng dự án chuyên sâu | **Mạnh nhất:** Thể hiện tư duy hệ thống thực tế (biết ghép với VMS chuẩn công nghiệp chứ không phát minh lại bánh xe) |

---

## 3. Quyết định (Decision)

**Không tự viết 1 repo VMS Monolith làm xương sống.** Thay vào đó, áp dụng kiến trúc **3 tầng tách biệt (Decoupled Commodity VMS + Independent AI Repos + Thin Shared SDK về sau)**:

```mermaid
flowchart LR
    subgraph VMS["Media Plane (Commodity Open-Source VMS - Khong tu viet)"]
        CAM["IP Cameras / Test Videos"] --> MTX["MediaMTX (RTSP / WebRTC / HLS / Recording)"]
    end

    subgraph REPOS["AI Processing Repos (Doc lap moi bai toan)"]
        P1["edge-mtmc-tracker (Smart City MTMC + Edge TRT)"]
        P2["smart-traffic-vn (VN Traffic + Data Flywheel + LPR + Speed)"]
        P3["open-vocab-video-analytics (SAM2 + VLM Grounding)"]
    end

    subgraph STD["Shared Contracts & Phase-2 SDK"]
        CONV["Workspace CONVENTIONS.md (Error Codes, JSON Log, TrackEvent)"]
        SDK["cv-edge-sdk (Tach sau Project 2: Python uv/pip + opt PyO3)"]
    end

    MTX -->|"Standard RTSP / Video"| P1
    MTX -->|"Standard RTSP / Video"| P2
    CAM -.->|"Video Clips"| P3
    STD -.->|"Contract & Thin Pip Package"| P1
    STD -.->|"Contract & Thin Pip Package"| P2
    STD -.->|"Contract & Thin Pip Package"| P3
```

### Ba nguyên tắc triển khai cụ thể:

1. **Dùng VMS mã nguồn mở có sẵn làm Media Plane (không tự code NVR/RTSP Server):**  
   Khi cần mô phỏng nhiều camera RTSP thật, dùng **`MediaMTX`** (1 container nhẹ bằng Go hỗ trợ RTSP, WebRTC, HLS, record vòng lặp) hoặc **NVIDIA DeepStream** ở tầng ingest. Mọi repo AI chỉ đọc chuẩn `RTSP` hoặc video file đầu vào và xuất `JSON/WebSocket/Webhook` đầu ra — nhờ đó có thể cắm trực tiếp vào bất kỳ VMS doanh nghiệp nào (Milestone, Nx Witness, VinBigData Vizone) mà không sửa lõi AI.
2. **Mỗi bài toán lớn là 1 Repo xử lý độc lập (Independent Polyrepos — Option B):**  
   - **`edge-mtmc-tracker`**: Edge-Cloud MTMC đa camera + `NATS JetStream` + `Qdrant` + Spatio-Temporal Graph.
   - **`smart-traffic-vn`**: Camera đơn/góc cao VN + Data-Centric fine-tuning xe máy/Re-ID + đếm làn + Homography đo tốc độ + LPR Temporal Voting.
   - **`open-vocab-video-analytics`**: Multimodal VLM + Open-Vocabulary Grounding & Video Mask Tracking (`SAM2` / `SigLIP`).
   Lý do: pipeline dữ liệu, mô hình nền tảng và tập benchmark của 3 bài toán này **khác nhau về bản chất** (không nên ép chung một hệ thống xử lý).
3. **Thống nhất Chuẩn trước, tách SDK sau (*Rule of Two/Three*):**  
   - **Ngay từ Project 1 (`edge-mtmc-tracker`):** Áp dụng chuẩn chung của workspace ([CONVENTIONS.md](https://github.com/nkthienai-lucky/AI-Engineer-CV-Roadmap/blob/main/CONVENTIONS.md)) về mã lỗi `CV_<SUBSYSTEM>_<NNN>`, JSON Log có `scrub_secrets()`, `LESSONS.md`, `STATUS.md`, và cấu trúc module sạch (`tracking/`, `edge/detectors/`).
   - **Sau khi hoàn thành Project 2 (`smart-traffic-vn`):** Chỉ rút những phần thực sự lặp lại y hệt (ví dụ `BaseDetector` ONNX/TensorRT, `C-BIoU` + `NSA Kalman`, `cv_logging` rate-limiter) thành một thư viện **Python (`uv`/`pip`)** nhẹ **`cv-edge-sdk`** (có thể bọc thêm `PyO3` Rust hot-path nếu cần) — tuyệt đối không tách thành nền tảng nặng.

---

## 4. Hệ quả & Đánh đổi (Consequences)

### Tích cực
- Tập trung tối đa thời gian vào **cải tiến thuật toán Tracking, Tối ưu TensorRT/Edge và Benchmark `TrackEval`** — đúng thứ nhà tuyển dụng CV/AI R&D đánh giá cao nhất.
- Mỗi repo luôn nhẹ, dễ clone, dễ test CI độc lập và không bao giờ dính xung đột thư viện giữa các bài toán (2D CCTV vs Sports Broadcast vs 3D BEV).
- Vẫn giữ được tính nhất quán chuẩn production trên toàn bộ workspace `AI-Engineer-CV` thông qua chuẩn log, mã lỗi và giao tiếp RTSP/`NATS` tiêu chuẩn.

### Đánh đổi & Cách kiểm soát
- Có thể lặp nhẹ một số file tiện ích nhỏ (như logger hoặc TensorRT loader) giữa Project 1 và Project 2 trước khi trích xuất `cv-edge-sdk`: đây là chi phí chấp nhận được để tránh thiết kế sai abstraction quá sớm (*premature abstraction*).
