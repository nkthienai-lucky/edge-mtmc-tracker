# 03 — Datasets, Benchmarks & Domain Transfer Strategy

> **Tài liệu liên quan:** [01 — PRD & Scope](./01-PRD-AND-SCOPE.md) · [04 — Tracking Algorithms](./04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md) · [08 — Evaluation & Roadmap](./08-EVALUATION-TESTING-AND-ROADMAP.md)

---

## 1. Chiến lược chọn Dataset: Có sẵn Global GT + Chuyển giao thực tế

Để vừa **đo đạc chuẩn khoa học (`HOTA`, `IDF1`, `MOTA`, `IDSW`)** mà không tốn thời gian gán nhãn `track_id` thủ công hàng nghìn frame, vừa **sát bài toán Smart City / Giao thông Việt Nam**, hệ thống chia dữ liệu thành 4 nhóm rõ ràng:

1. **Multi-Camera Vehicle MTMC (`CityFlow`, `Synthehicle`):** Có sẵn `global_id` xe cộ xuyên nhiều camera + ma trận hiệu chuẩn.
2. **Multi-Camera Person MTMC (`Wildtrack`, `MMPTrack`, `AI City People`):** Có sẵn `global_id` người đi bộ xuyên nhiều camera chồng lấn/không chồng lấn.
3. **Single-Camera Hard MOT (`VisDrone-MOT`, `MOT17`/`MOT20`, `DanceTrack`):** Dùng để đánh giá riêng tầng cải tiến SCT (`C-BIoU`, `NSA Kalman`, `CMC`) và là cầu nối sang giao thông VN.
4. **Target Domain không có GT (Video giao thông VN tự thu / công khai):** Dùng để fine-tune Detection (nếu cần) và kiểm chứng cải tiến Tracking thông qua **Proxy Metrics**.

> **Chính sách dữ liệu & Bản quyền:**
> - Tuyệt đối **không sử dụng `DukeMTMC`** do đã bị thu hồi vì lý do quyền riêng tư.
> - Các bộ **`VisDrone-MOT`**, **`CityFlow`**, **`Wildtrack`** và **`MMPTrack`** đều mang điều khoản **Non-Commercial / Academic NDA** → chỉ dùng để **đánh giá / benchmark**, không dùng để huấn luyện trọng số thương mại đóng nguồn.

---

## 2. Danh mục Dataset chi tiết

### 2.1. Multi-Camera MTMC Datasets (Đánh giá toàn trình Cross-Camera)

| Dataset | Đối tượng | Quy mô & Đặc điểm | Calibration / Ground Map | Cách tiếp cận | Vai trò trong dự án |
|---|---|---|---|---|---|
| **`Synthehicle`** *(WACV 2023)* | Xe cộ (`CARLA`) | ~17 giờ video, 340 camera trên 64 cảnh ảo (ngày, đêm, mưa, nắng), có 2D/3D bbox + Global ID | Đầy đủ thông số camera nội/ngoại (3D/BEV) | **Tải trực tiếp** qua repo chính thức (`fubel/synthehicle`) | **Tập Vehicle MTMC khởi điểm nhanh** (test pipeline ngày/đêm/mưa ngay lập tức) |
| **`CityFlow` / `AI City Challenge`** | Xe cộ thực tế | >3 giờ video HD từ ~40 camera tại nhiều ngã tư thành phố, >200k bbox, Global ID | Có GPS homography & camera topology | Cổng [aicitychallenge.org](https://www.aicitychallenge.org) (đăng ký miễn phí, các bộ lịch sử đã mở khóa truy cập) | **Chuẩn vàng Vehicle MTMC thực tế** cho Smart Traffic |
| **`Wildtrack`** *(EPFL)* | Người đi bộ | 7 camera Full HD đồng bộ quay quảng trường công cộng (`400` frame gán nhãn @ `2 FPS`, chồng lấn góc nhìn 100%) | Có calibration 3D & ground-plane `480×1440` | Public trực tiếp từ EPFL / academic mirrors | **Tập Person MTMC gọn nhẹ** *(lưu ý: không kiểm thử được transition window không chồng lấn `[t_min, t_max]`; dùng `Synthehicle` cho bài toán không chồng lấn)* |
| **`MMPTrack`** *(Microsoft)* | Người (Indoor) | 5 bối cảnh trong nhà (Retail, Office, Cafe, Lobby...), 23 camera, >500k frame annotations | Đầy đủ camera calibration | Repo chính thức tác giả `MMPTrack` | **Chuẩn sát nhất cho Vincom / Vinhomes Building Security** |
| **`AI City 2023/2024 Track 1`** | Người / Robot | Cảnh kho hàng, cửa hàng, sảnh bệnh viện quy mô lớn, đa camera | Có bản đồ 2D & camera calibration | Cổng AI City Challenge | Mở rộng kiểm thử đa góc nhìn rộng |

### 2.2. Single-Camera MOT Datasets (Đánh giá chuyên sâu tầng SCT)

| Dataset | Đặc điểm thách thức | Vì sao dùng để chấm cải tiến SCT |
|---|---|---|
| **`VisDrone-MOT`** | Góc cao/drone, vật thể rất nhỏ, 10 lớp khác COCO (`pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor`), camera bay rung | **Kiểm thử SCT khắt khe nhất** (bộc lộ rõ điểm yếu IoU thuần & Kalman tuyến tính; cần ánh xạ lớp hoặc detector pretrained trên VisDrone để tránh recall thấp làm nhiễu ablation `B0→E2`) |
| **`MOT17` / `MOT20`** | Người đi bộ bị che khuất nặng (*crowded occlusion*), chuyển động giao cắt | Kiểm chứng `NSA Kalman` và `Lazy Quality Gate` không bị tráo ID khi che khuất |
| **`DanceTrack`** | Ngoại hình đồng nhất, đổi hướng phi tuyến mạnh | Kiểm chứng sức mạnh motion matching của `C-BIoU` trước khi cần tới Re-ID |
| **`UA-DETRAC`** | Camera CCTV đường phố cố định, ngày/đêm/mưa | Dùng để benchmark `MOD Motion Gate` + đếm xe / đo tốc độ camera tĩnh |

### 2.3. Bộ dữ liệu Re-ID Pretrained (Không rò rỉ dữ liệu & Standalone Export)

- **Người đi bộ (Person Re-ID):** Weights pretrained trên `Market-1501` và `MSMT17` (`osnet_x0_25`, `osnet_ain_x1_0`, xuất standalone ONNX/TRT `512-dim`, **không** import `torchreid` lúc chạy). `MSMT17` đa điều kiện sáng rất tốt cho chuyển giao sang camera thực tế.
- **Phương tiện (Vehicle Re-ID):** Weights pretrained trên **`VeRi-776` và `VehicleID`** (`resnet18_ibn_a`, `mobilenetv3_reid`, xuất standalone ONNX/TRT). **Tuyệt đối CẤM dùng weights `CityFlow-ReID` khi benchmark MTMC trên `CityFlow`** để tránh **data leakage** trực tiếp (vì GT public của `CityFlow` trùng với các scene huấn luyện `CityFlow-ReID`).

---

## 3. Chiến lược chuyển giao sang Giao thông Việt Nam *(Chuyển giao sang Project 2 `smart-traffic-vn`)*

> **Phân định phạm vi v1:** `edge-mtmc-tracker` tập trung giải quyết bài toán cốt lõi **MTMC trên tập có Global GT** (`Synthehicle`, `CityFlow`, `Wildtrack`) và **SCT** (`VisDrone-MOT`). Toàn bộ pipeline chuyên biệt hóa giao thông Việt Nam (fine-tune detector, Re-ID xe máy/người lái và đo Proxy Metrics) được tách sang **Project 2 (`smart-traffic-vn`)** để tránh chồng lấn scope.

Camera giao thông Việt Nam có 4 khác biệt lớn so với `CityFlow` hay `UA-DETRAC`:
1. **70–80% lưu lượng là xe máy** đi thành cụm sát nhau — các model Re-ID ô tô (`VeRi-776`/`VehicleID`) sẽ suy giảm mạnh trên xe máy nếu không có fine-tuning kết hợp trang phục/mũ bảo hiểm người lái ở Project 2.
2. **FPS thực tế thường chỉ 10–15 FPS** (khoảng dịch chuyển pixel giữa 2 frame lớn → IoU chuẩn dễ về `0`).
3. **Góc camera đặt cao/xiên**, xe ở xa rất nhỏ và xe gần rất lớn.
4. **Ánh sáng ban đêm lóa đèn pha xe máy**.

### Nguyên tắc chuẩn bị từ `edge-mtmc-tracker` cho Project 2:
1. **Chứng minh tổng quát hóa trên cặp GT chéo domain:** Cải tiến lõi SCT (`C-BIoU`, `NSA Kalman`, `Scale/FPS-invariant buffer`) phải cùng tăng `IDF1 / HOTA` trên cả `VisDrone-MOT` lẫn `MOT17`.
2. **Tham số hóa bất biến theo FPS & kích thước ảnh:** Quy đổi `track_buffer = max(5, round(T_sec * fps))` và hỗ trợ mở rộng đệm khi `fps <= 15`.
3. **Khung Proxy Metrics (triển khai ở Project 2 `smart-traffic-vn`):** Counting Error (`MAE`/`MAPE`), Unique ID Inflation Ratio ($\text{ID}_{\text{gen}} / N_{\text{true}}$), Short-Track Fragmentation Rate (`< 5` frame), và Mean Track Duration.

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

## 5. Bộ chỉ số đánh giá chuẩn (`TrackEval` SCT & MTMC Evaluator)

- **Single-Camera MOT (`JonathonLuiten/TrackEval`):** Tính `HOTA`, `IDF1`, `MOTA`, `IDSW`, `Frag` cho `VisDrone-MOT` / `MOT17` *(lưu ý: `TrackEval` gốc dùng `np.int`/`np.float`/`np.bool` đã bị bỏ trên NumPy 2.x, cần thêm compatibility shim trước khi import)*.
- **Multi-Camera MTMC (`eval/mtmc_metrics.py` thuần NumPy/SciPy + `TrackEval` shim):** Thay cho `py-motmetrics` (không tương thích `NumPy 2.x`), hệ thống triển khai bộ chấm MTMC chuẩn cho schema `gt_mtmc.txt` (`<cam_id, global_id, ...>`) với unit test kiểm chứng trước khi chạy bảng `M-Base → E5` trên `Synthehicle` ở M3.

1. **HOTA (*Higher Order Tracking Accuracy*):** Chỉ số chính cân bằng công bằng giữa độ chính xác phát hiện (`DetA`) và độ chính xác liên kết quỹ đạo (`AssA`):
   $$\text{HOTA} = \sqrt{\text{DetA} \cdot \text{AssA}}$$
2. **IDF1 (*Identification F1-Score*):** Chỉ số nhạy nhất với lỗi mất ID và tráo ID xuyên suốt video hoặc xuyên nhiều camera (**chỉ số trọng tâm của MTMC**):
   $$\text{IDF1} = \frac{2 \cdot \text{IDTP}}{2 \cdot \text{IDTP} + \text{IDFP} + \text{IDFN}}$$
3. **CLEAR MOT Metrics:**
   - **MOTA:** Tổng hợp lỗi bỏ sót (`FN`), nhận nhầm (`FP`) và nhảy ID (`IDSW`).
   - **IDSW (*ID Switches*):** Tổng số lần đối tượng bị đổi ID giữa chừng.
   - **Frag (*Fragmentations*):** Tổng số lần một quỹ đạo bị đứt đoạn rồi nối lại.
