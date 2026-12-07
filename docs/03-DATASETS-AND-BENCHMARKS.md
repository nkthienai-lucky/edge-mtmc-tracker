# 03 — Datasets, Benchmarks & Domain Transfer Strategy

> **Tài liệu liên quan:** [01 — PRD & Scope](./01-PRD-AND-SCOPE.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md) · [08 — Evaluation & Roadmap](./08-EVALUATION-TESTING-AND-ROADMAP.md)

---

## 1. Chiến lược chọn Dataset: Có sẵn Global GT + Chuyển giao thực tế

Để vừa **đo đạc chuẩn khoa học (`HOTA`, `IDF1`, `MOTA`, `IDSW`)** mà không tốn thời gian gán nhãn `track_id` thủ công hàng nghìn frame, vừa **sát bài toán Smart City / Giao thông Việt Nam**, hệ thống chia dữ liệu thành 4 nhóm rõ ràng:

1. **Multi-Camera Vehicle MTMC (`CityFlow`, `Synthehicle`):** Có sẵn `global_id` xe cộ xuyên nhiều camera + ma trận hiệu chuẩn.
2. **Multi-Camera Person MTMC (`Wildtrack`, `MMPTrack`, `AI City People`):** Có sẵn `global_id` người đi bộ xuyên nhiều camera chồng lấn/không chồng lấn.
3. **Single-Camera Hard MOT (`VisDrone-MOT`, `MOT17`/`MOT20`, `DanceTrack`):** Dùng để đánh giá riêng tầng cải tiến SCT (`C-BIoU`, `NSA Kalman`, `CMC`) và là cầu nối sang giao thông VN.
4. **Target Domain không có GT (Video giao thông VN tự thu / công khai):** Dùng để fine-tune Detection (nếu cần) và kiểm chứng cải tiến Tracking thông qua **Proxy Metrics**.

> **Chính sách dữ liệu:** Tuyệt đối **không sử dụng `DukeMTMC`** vì bộ dữ liệu này đã bị tác giả thu hồi vĩnh viễn do các vấn đề về quyền riêng tư.

---

## 2. Danh mục Dataset chi tiết

### 2.1. Multi-Camera MTMC Datasets (Đánh giá toàn trình Cross-Camera)

| Dataset | Đối tượng | Quy mô & Đặc điểm | Calibration / Ground Map | Cách tiếp cận | Vai trò trong dự án |
|---|---|---|---|---|---|
| **`Synthehicle`** *(WACV 2023)* | Xe cộ (`CARLA`) | ~17 giờ video, 340 camera trên 64 cảnh ảo (ngày, đêm, mưa, nắng), có 2D/3D bbox + Global ID | Đầy đủ thông số camera nội/ngoại (3D/BEV) | **Tải trực tiếp** qua repo chính thức (`fubel/synthehicle`) | **Tập Vehicle MTMC khởi điểm nhanh** (test pipeline ngày/đêm/mưa ngay lập tức) |
| **`CityFlow` / `AI City Challenge`** | Xe cộ thực tế | >3 giờ video HD từ ~40 camera tại nhiều ngã tư thành phố, >200k bbox, Global ID | Có GPS homography & camera topology | Cổng [aicitychallenge.org](https://www.aicitychallenge.org) (đăng ký miễn phí, các bộ lịch sử đã mở khóa truy cập) | **Chuẩn vàng Vehicle MTMC thực tế** cho Smart Traffic |
| **`Wildtrack`** *(EPFL)* | Người đi bộ | 7 camera Full HD đồng bộ quay quảng trường công cộng, mật độ đông, che khuất nhiều | Có calibration 3D & ground-plane `480×1440` | Public trực tiếp từ EPFL / academic mirrors | **Tập Person MTMC gọn nhẹ nhất**, phù hợp RTX 5060 8GB để lặp nhanh |
| **`MMPTrack`** *(Microsoft)* | Người (Indoor) | 5 bối cảnh trong nhà (Retail, Office, Cafe, Lobby...), 23 camera, >500k frame annotations | Đầy đủ camera calibration | Repo chính thức tác giả `MMPTrack` | **Chuẩn sát nhất cho Vincom / Vinhomes Building Security** |
| **`AI City 2023/2024 Track 1`** | Người / Robot | Cảnh kho hàng, cửa hàng, sảnh bệnh viện quy mô lớn, đa camera | Có bản đồ 2D & camera calibration | Cổng AI City Challenge | Mở rộng kiểm thử đa góc nhìn rộng |

### 2.2. Single-Camera MOT Datasets (Đánh giá chuyên sâu tầng SCT)

| Dataset | Đặc điểm thách thức | Vì sao dùng để chấm cải tiến SCT |
|---|---|---|
| **`VisDrone-MOT`** | Góc cao/drone, vật thể rất nhỏ, mật độ xe máy/xe điện/ô tô dày đặc, camera bay rung | **Proxy sát nhất cho camera giao thông VN góc cao**; bộc lộ rõ điểm yếu IoU thuần và Kalman tuyến tính |
| **`MOT17` / `MOT20`** | Người đi bộ bị che khuất nặng (*crowded occlusion*), chuyển động giao cắt | Kiểm chứng `NSA Kalman` và `Lazy Quality Gate` không bị tráo ID khi che khuất |
| **`DanceTrack`** | Ngoại hình đồng nhất, đổi hướng phi tuyến mạnh | Kiểm chứng sức mạnh motion matching của `C-BIoU` trước khi cần tới Re-ID |
| **`UA-DETRAC`** | Camera CCTV đường phố cố định, ngày/đêm/mưa | Dùng để benchmark `MOD Motion Gate` + đếm xe / đo tốc độ camera tĩnh |

### 2.3. Bộ dữ liệu Re-ID Pretrained (Không cần tự train từ đầu)

- **Người đi bộ (Person Re-ID):** Weights pretrained trên `Market-1501` và `MSMT17` từ thư viện **`Torchreid`** (`osnet_x0_25`, `osnet_ain_x1_0`). `MSMT17` đa điều kiện sáng (trong nhà/ngoài trời) rất tốt cho chuyển giao sang camera thực tế.
- **Phương tiện (Vehicle Re-ID):** Weights pretrained trên `VeRi-776`, `VehicleID`, và `CityFlow-ReID` từ **`FastReID`** (`resnet18_ibn_a`, `mobilenetv3_reid`).

---

## 3. Chiến lược chuyển giao sang Giao thông Việt Nam (Domain Transfer without GT)

Camera giao thông Việt Nam có 4 khác biệt lớn so với `CityFlow` hay `UA-DETRAC` (châu Âu/Mỹ):
1. **70–80% lưu lượng là xe máy** đi thành cụm sát nhau, luồn lách phi tuyến.
2. **FPS thực tế thường chỉ 10–15 FPS** (do băng thông RTSP NVR cũ), khiến khoảng dịch chuyển pixel giữa 2 frame lớn → IoU chuẩn dễ về `0`.
3. **Góc camera đặt cao/xiên**, xe ở xa rất nhỏ và xe gần rất lớn.
4. **Ánh sáng ban đêm lóa đèn pha xe máy**.

### Giải pháp chuyển giao 3 bước:
1. **Chứng minh tổng quát hóa trên cặp GT chéo domain:** Mọi cải tiến lõi SCT (`C-BIoU`, `NSA Kalman`, `Scale/FPS-invariant buffer`) phải **cùng tăng `IDF1 / HOTA` trên cả `VisDrone-MOT` (góc cao mật độ xe máy/ô tô dày) LẪN `MOT17` (che khuất nặng)** để đảm bảo không bị overfit.
2. **Tham số hóa bất biến theo FPS & kích thước ảnh:**
   - Quy đổi `track_buffer` theo giây (`buffer_frames = round(buffer_seconds * fps)`), tự động mở rộng bán kính buffer `C-BIoU` khi `fps <= 15`.
   - Điều chỉnh nhẹ độ giãn nở bounding box theo độ sâu ảnh (tọa độ $y$ hoặc diện tích box).
3. **Kiểm chứng trên video giao thông VN không có GT bằng Proxy Metrics:**
   - Chọn 3–5 đoạn clip giao thông VN (1–3 phút/clip: ngã tư đông giờ cao điểm, hầm xe, ban đêm) có gắn Fine-tuned YOLO (`Vietnam Traffic` public trên Kaggle/Roboflow).
   - Đo 4 **Proxy Metrics** định lượng (không cần vẽ bbox GT cho từng frame):
     - **Counting Error (`MAE` / `MAPE`):** So tổng số xe đếm được qua vạch ảo với số đếm thủ công bởi người thật.
     - **Unique ID Inflation Ratio ($\text{ID}_{\text{gen}} / N_{\text{true}}$):** Tracker bị vỡ track sẽ sinh ra số ID duy nhất lớn gấp 2–3 lần số xe thật đi qua cảnh; tỷ lệ càng gần `1.0` càng tốt.
     - **Short-Track Fragmentation Rate:** Tỷ lệ track có thời lượng sống `< 5 frame` (dấu hiệu track vỡ vụn hoặc detection nhiễu).
     - **Mean Track Duration (giây):** Độ dài sống trung bình của các track hợp lệ.

---

## 4. Chuẩn hóa lưu trữ Dataset & Định dạng Ground Truth cục bộ

Mọi dataset tải về được đặt ngoài Git (trong `data/`, đã `.gitignore`) và chuẩn hóa qua script `eval/prepare_datasets.py` theo cấu trúc thống nhất để `TrackEval` và hệ thống Edge-Cloud đọc chung một định dạng:

```text
data/
├── prepared/
│   ├── visdrone_mot/
│   │   └── val/
│   │       └── <seq_name>/
│   │           ├── img1/              # 000001.jpg ...
│   │           ├── gt/gt.txt          # MOTChallenge format
│   │           └── seqinfo.ini        # fps, imWidth, imHeight, seqLength
│   ├── wildtrack/
│   │   ├── cam_01/ ... cam_07/
│   │   ├── gt_mtmc.txt                # <cam_id, global_id, frame, x, y, w, h, wx, wy>
│   │   ├── calibrations/              # Homography H & intrinsic/extrinsic
│   │   └── topology.yaml              # Graph & min/max transition time
│   └── synthehicle_or_cityflow/
│       └── ...
```

### Schema file Ground Truth (`gt.txt` & `gt_mtmc.txt`)
- **Single-Camera MOT (`gt.txt`):** `<frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class>, <visibility>`
- **Multi-Camera MTMC (`gt_mtmc.txt`):** `<cam_id>, <global_id>, <frame>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <world_x>, <world_y>`

---

## 5. Bộ chỉ số đánh giá chuẩn (`TrackEval`)

Dự án sử dụng thư viện chuẩn cộng đồng **`JonathonLuiten/TrackEval`** để tính toán đồng bộ cả 3 nhóm chỉ số:

1. **HOTA (*Higher Order Tracking Accuracy*):** Chỉ số chính cân bằng công bằng giữa độ chính xác phát hiện (`DetA`) và độ chính xác liên kết quỹ đạo (`AssA`):
   $$\text{HOTA} = \sqrt{\text{DetA} \cdot \text{AssA}}$$
2. **IDF1 (*Identification F1-Score*):** Chỉ số nhạy nhất với lỗi mất ID và tráo ID xuyên suốt video hoặc xuyên nhiều camera (**chỉ số trọng tâm của MTMC**):
   $$\text{IDF1} = \frac{2 \cdot \text{IDTP}}{2 \cdot \text{IDTP} + \text{IDFP} + \text{IDFN}}$$
3. **CLEAR MOT Metrics:**
   - **MOTA:** Tổng hợp lỗi bỏ sót (`FN`), nhận nhầm (`FP`) và nhảy ID (`IDSW`).
   - **IDSW (*ID Switches*):** Tổng số lần đối tượng bị đổi ID giữa chừng.
   - **Frag (*Fragmentations*):** Tổng số lần một quỹ đạo bị đứt đoạn rồi nối lại.
