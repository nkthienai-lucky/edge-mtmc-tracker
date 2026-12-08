# Design Spec — Milestone M2: Improved Single-Camera Tracking Engine (`E1`–`E2+CMC` & `MOD Gate`)

- **Ngày lập:** `2026-12-08` *(Đã qua Round-1, Round-2 & Round-3 Adversarial Audit — 0 Critical, 0 Major, 0 Minor)*
- **Trạng thái:** `Approved & Audited (Passed Round-3 Final Skeptical Audit — 0 Critical, 0 Major, 0 Minor)`
- **Phạm vi:** Milestone `M2` (Tuần 3–4 theo [08 — Evaluation, Testing & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md))
- **Tài liệu nền tảng:** [01 — PRD & Scope](../../01-PRD-AND-SCOPE.md) · [02 — Architecture](../../02-ARCHITECTURE.md) · [04 — Tracking Algorithms](../../04-TRACKING-ALGORITHMS-AND-IMPROVEMENTS.md) · [06 — Data Contracts & API](../../06-DATA-CONTRACTS-AND-API-SPEC.md) · [08 — Evaluation & Roadmap](../../08-EVALUATION-TESTING-AND-ROADMAP.md) · [09 — Error Conventions](../../09-ERROR-CONVENTIONS-LOGGING-AND-RUNBOOKS.md) · [ADR-002](../../adr/ADR-002-tracker-core-cbiou-nsa-kalman.md) · [M1 Design Spec](./2026-12-08-m1-walking-skeleton-and-b0-design.md)

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Milestone `M1` đã hoàn tất hạ tầng cốt lõi (`main @ 7d3bd58`):
- Luồng 2-cam Walking Skeleton chạy thông đầu cuối (`RTSP → MediaMTX → EdgeWorker → NATS → FastAPI`).
- Mốc Baseline **`B0`** (`YOLO11s` COCO + `VanillaByteTrackAdapter`) đo trên **7 sequence thật của `VisDrone2019-MOT-val`** (`2,846` frames, `6` lớp ánh xạ, `IoA > 0.5` ignore-masking) đạt:
  - **`HOTA = 31.74%`**, **`IDF1 = 33.47%`**, **`MOTA = 21.20%`**, **`IDSW = 238`**, **`Frag = 954`**, **cold `FPS = 108.90`** (ghi trong [STATUS.md](../../../STATUS.md#L33)).
- Bộ detection `YOLO11s` đã được khóa cứng dạng pickle-free `.npz` (`cache_key = "063a048ee68f033f"`) trong `eval/cache/visdrone2019_mot_val/<cache_key>/` (`b0_bytetrack_visdrone.yaml`).

**Bài toán của Milestone `M2`:**
`VanillaByteTrackAdapter` dùng **IoU chuẩn** (dễ vỡ thành `IoU = 0` với vật thể nhỏ trên `VisDrone` hoặc ở `10–15 FPS` giao thông thực tế), **Kalman Filter nhiễu đo $R$ cố định** (bị detection mờ/che khuất làm lệch vector vận tốc), **buffer đếm frame cứng `60`** (không bất biến theo FPS), và **chưa bù rung camera (`CMC`)** hay **cổng tiết kiệm detector cho camera cố định (`MOD Gate`)**.

M2 xây dựng lõi SCT module hóa thuần Python/NumPy/SciPy trong `tracking/sct/`, tách biệt khỏi `roboflow/trackers`, chạy Ablation Study công bằng **`B0 → E1 (C-BIoU) → E2 (NSA Kalman) → E2+CMC`** trên **100% cùng tập detections đã cache của `B0`**, và đấu thẳng vào cả pipeline đánh giá (`eval/`) lẫn runtime trực tuyến (`edge/`).

---

## 2. Mục tiêu, Ngoài phạm vi & Ranh giới tuyệt đối

### 2.1. Goals (Phải đạt trong M2)
- **G1 — Lõi `C-BIoU` + Size-Ratio Guard (`tracking/sct/cbiou.py`):** Cài đặt `BIoU` mở rộng box giữ nguyên tâm, **Cascade Matching 3 bước cho track đã xác nhận + bước 4 cho track `TENTATIVE`** (**Stage 1 High $\beta_1$ → Stage 2 High $\beta_2$ gồm cả `lost_tracks` → Stage 3 Low $\beta_1$ → Stage 4 Tentative**), kiểm soát tỷ lệ kích thước $\le 2.5\times$, và dùng bộ giải Hungarian hữu hạn (`scipy.optimize.linear_sum_assignment`).
- **G2 — `NSA Kalman` tỷ lệ theo kích thước box (`tracking/sct/kalman.py`):** Kalman Filter 8 chiều $[x_c, y_c, w, h, \dot{x}_c, \dot{y}_c, \dot{w}, \dot{h}]^T$ hỗ trợ 2 chế độ trên cùng mã nguồn: `use_nsa_kalman=False` (nhiễu $R_{\text{base}}$ bất biến theo confidence cho **`E1`**) và `use_nsa_kalman=True` ($\tilde{R}_k = \text{clip}((1-c_k)/c_k, \alpha_{\min}, \alpha_{\max}) R_{\text{base}}(w, h)$ cho **`E2`**), cập nhật Joseph-form ổn định số học và bảo vệ biên khi coasting (`w, h >= 1.0`, kẹp vận tốc âm tại biên, tắt dần $(\dot{w}, \dot{h})$ bằng hệ số $\eta$).
- **G3 — `CMC` & `MOD Motion Gate` (`tracking/sct/{cmc,mod_gate}.py`):**
  - **Camera Motion Compensation (`CMC`):** Ước lượng biến đổi Affine $M_t \in \mathbb{R}^{2\times 3}$ giữa frame $t-1$ và $t$ bằng Sparse Optical Flow Lucas-Kanade trên điểm nền (dùng **mask $t-1$** cho `goodFeaturesToTrack` và **mask $t$** để lọc LK endpoints, xử lý đúng kích thước lẻ như `1904×1071`, reset khi đổi resolution hoặc nhảy `dt_ms`), biến đổi mean & covariance Kalman trước bước matching; có `.npz` (`allow_pickle=False`) warp cache cho `eval/` với đo tách bạch `cmc_ms`, `sct_ms`, `tracker_ms`, `tracker_fps`.
  - **MOD Motion Gate (`MOG2`):** Phát hiện khung hình tĩnh trên **CCTV cố định** để bỏ qua batch detector khi camera rỗi (`no foreground motion` trong $K$ frame liên tiếp **VÀ** không còn `alive`/`tentative` track), cập nhật trung thực `EdgeHeartbeatEvent.motion_active`, mặc định **tắt** cho drone/camera di chuyển và cấm bật đồng thời với `tracker.use_cmc=True`.
- **G4 — `ImprovedSCTTracker`, `FPS-invariant buffer` & `Factory` dùng chung (`tracking/sct/{improved_tracker,factory}.py`):**
  - Thực thi `BaseTracker`, giữ nguyên hợp đồng `1`-based `local_id`, `ClosedTrackEvent` (confirmation-frame semantics khớp `VanillaByteTrackAdapter`), `flush_closed()`, `reset()`, tách track độc lập theo từng lớp `CANONICAL_ID_TO_NAME`.
  - Bổ sung kwargs tùy chọn (`frame_bgr`, `warp_matrix`) cùng các property mặc định (`requires_frame_bgr`, `alive_track_count`, `pending_track_count`) trên `BaseTracker` giữ tương thích ngược 100% với các subclass 3-arg của M1.
  - Đấu qua `create_tracker(tracker_cfg, *, fps)` dùng chung cho cả `eval/run_sct_eval.py` và `edge/main.py` (*Deterministic Benchmark Parity*).
- **G5 — Ablation `E1 → E2 → E2+CMC` trên `VisDrone2019-MOT-val` & Cập nhật `STATUS.md`:**
  - Chạy [eval/run_sct_eval.py](../../../eval/run_sct_eval.py) với 3 config YAML mới (`configs/trackers/{e1_cbiou,e2_nsa_kalman,e2_cmc}_visdrone.yaml`) sao chép nguyên khối `detector:` của `b0_bytetrack_visdrone.yaml` để hit 100% detection cache `B0`.
  - Ghi số đo thật (`HOTA`, `IDF1`, `MOTA`, `IDSW`, `tracker_fps`) vào [STATUS.md](../../../STATUS.md): đối với `E2+CMC`, bắt buộc đo từ lượt chạy **cold CMC (`cmc_cache_hit=false`, cached detections)** và chú thích rạch ròi với `B0` cold end-to-end `FPS = 108.90`. Nếu `E2`/`E2+CMC` chưa đạt KPI (`+2.0% IDF1`, `-20% IDSW` so với `B0`), lập báo cáo **Go/No-Go Diagnostic** theo từng sequence và nguyên nhân gốc.
- **G6 — Unit & Integration Hardening (`tests/unit/`):**
  - Đủ 4 bộ test Tầng 1 ([08 — Evaluation](../../08-EVALUATION-TESTING-AND-ROADMAP.md#L11-L13)): `test_cbiou.py`, `test_nsa_kalman.py`, `test_cmc_and_mod_gate.py`, `test_improved_tracker.py` (bao gồm cả partial-batch `MODGate`, 3-arg backwards compat, resolution/dt_ms/odd-dim CMC, `create_tracker` validation, và `eval/run_sct_eval.py` CMC cache parity).

### 2.2. Non-Goals (Không làm trong M2)
- Không tải `Synthehicle`, không cài `Lazy Quality Re-ID`, `OSNet`, `Qdrant`, `ST Graph`, `k`-Reciprocal/HAC (thuộc `M3`).
- Không export `ONNX` / `TensorRT .engine`, không chuyển decode sang `FFmpeg NVDEC` / `CV-CUDA` (thuộc `M4`).
- Không cài 4 Smart City Rules hay UI bản đồ (thuộc `M5`).
- Không dùng Rust `edge-rs` hay `gemini-decision-1` (thuộc `v2`).

### 2.3. Anti-Goals (Tuyệt đối tránh)
- **Không đổi detector config hoặc trọng số giữa `B0`, `E1`, `E2`, `E2+CMC`:** `cache_key` detection phải giữ nguyên **`063a048ee68f033f`** của `B0_visdrone_val`.
- **Không monkey-patch `roboflow/trackers`:** Giữ nguyên `VanillaByteTrackAdapter` cho `B0`.
- **Không kéo `eval/`, `ultralytics`, `nats`, `fastapi` vào `tracking/`, và bắt buộc lazy-import `cv2`/`supervision`:** `cbiou.py` và `kalman.py` chỉ dùng `numpy`, `scipy`, `math`; `cmc.py` và `mod_gate.py` lazy-import `cv2`; **`tracking/sct/__init__.py` bắt buộc dùng PEP 562 `__getattr__`** (lazy-load `VanillaByteTrackAdapter`, `ImprovedSCTTracker`, `SparseOpticalFlowCMC`, `MOG2MotionGate`, `create_tracker`) và **`tracking/sct/factory.py` bắt buộc lazy-import `VanillaByteTrackAdapter` bên trong nhánh `"bytetrack"`** (vì `VanillaByteTrackAdapter -> supervision` kéo theo `cv2` ngay khi import!). Nhờ vậy import `tracking.sct.{base,cbiou,kalman,improved_tracker}` (khi `use_cmc=False`) hoàn toàn không nạp `cv2` hay `supervision`.
- **Không truyền `np.inf` hoặc `NaN` vào `scipy.optimize.linear_sum_assignment`:** Mọi cặp bị cấm dùng chi phí hữu hạn `_DISALLOWED_COST = 1e6` và lọc hậu nghiệm **duy nhất theo `not invalid_mask[r, c]`**.

---

## 3. Thiết kế chi tiết các module (`tracking/sct/`)

### 3.1. Cập nhật giao diện `BaseTracker` (`tracking/sct/base.py`)

Mở rộng chữ ký `update()` với keyword-only optional kwargs và thêm 4 property mặc định không bắt buộc override:

```python
class BaseTracker(ABC):
    @property
    def requires_frame_bgr(self) -> bool:
        """Whether update() consumes raw BGR frames (e.g., online CMC)."""
        return False

    @property
    def alive_track_count(self) -> int:
        """Number of confirmed tracks currently alive (TRACKED + LOST)."""
        return 0

    @property
    def pending_track_count(self) -> int:
        """Number of unconfirmed TENTATIVE tracks awaiting activation."""
        return 0

    @property
    def last_cmc_fallback_reason(self) -> str | None:
        """Optional reason string when CMC fell back to identity on the last update."""
        return None

    @abstractmethod
    def update(
        self,
        detections: Detection,
        frame_id: int,
        ts_ms: int,
        *,
        frame_bgr: np.ndarray | None = None,
        warp_matrix: np.ndarray | None = None,
    ) -> tuple[list[TrackState], list[ClosedTrackEvent]]: ...
```

- **Tương thích ngược M1:**
  - `VanillaByteTrackAdapter` giữ nguyên 3 tham số vị trí, chấp nhận và bỏ qua `*, frame_bgr=None, warp_matrix=None`, cài đặt `alive_track_count` (`len(self._track_meta)`) và `pending_track_count` (`sum(1 for t in self._trackers.values() for trk in t.tracks if trk.tracker_id < 0)`).
  - Các caller (`EdgeWorker._process_batch_sync()` và `eval/run_sct_eval.py`) chỉ truyền `frame_bgr=pkt.image_bgr` khi `getattr(tracker, "requires_frame_bgr", False)` là `True`, và chỉ truyền `warp_matrix=warp` khi `warp is not None`. Mọi `BaseTracker` 3-arg trong test M1 (`ThreadRecordingTracker`, `CancelFlushTracker`) tiếp tục hoạt động mà không vỡ `TypeError`.
- **Thứ tự phân giải ma trận CMC trong `ImprovedSCTTracker`:**
  1. Nếu `warp_matrix is not None`: kiểm tra shape `(2, 3)`, `np.isfinite`, và `det(warp_matrix[:, :2]) > 1e-6` (`raise ValueError` nếu sai shape, không hữu hạn, suy biến hoặc phản xạ); dùng trực tiếp bất kể `frame_bgr` có mặt hay không.
  2. Ngược lại, nếu `use_cmc=True` và `frame_bgr is not None`: gọi `self._cmc.estimate(frame_bgr, filtered_xyxy, frame_id=frame_id, ts_ms=ts_ms)` đúng **1 lần mỗi frame/camera** (trước vòng lặp từng class).
  3. Ngược lại: không áp dụng warp ($M_t = I_{2\times 3}$).

---

### 3.2. `C-BIoU`, Size-Ratio Guard & Pipeline Cascade (`tracking/sct/cbiou.py`)

#### Công thức Buffered IoU (`compute_biou_matrix`)
- Đầu vào: `boxes_a: np.ndarray` shape `(N, 4)`, `boxes_b: np.ndarray` shape `(M, 4)`, `beta: float >= 0.0` (raise `ValueError` nếu shape sai, không hữu hạn, hoặc `beta < 0` / non-finite).
- Cho mỗi box `[x1, y1, x2, y2]`: kẹp kích thước an toàn `w = np.maximum(x2 - x1, 0.0)`, `h = np.maximum(y2 - y1, 0.0)`, tâm $(x_c, y_c) = (\frac{x_1+x_2}{2}, \frac{y_1+y_2}{2})$:

$$w^{\beta} = w \cdot (1 + \beta), \quad h^{\beta} = h \cdot (1 + \beta)$$
$$b^{\beta} = \left[x_c - \frac{w^{\beta}}{2},\ y_c - \frac{h^{\beta}}{2},\ x_c + \frac{w^{\beta}}{2},\ y_c + \frac{h^{\beta}}{2}\right]$$

- Không kẹp biên `[0, W]` để bảo toàn tâm gần mép ảnh.
- Tính giao `inter` và hợp `union = area_a + area_b - inter`; dùng `np.where(union > 0.0, inter / union, 0.0)` để box diện tích `0` luôn trả về `0.0` (tuyệt đối không phát sinh `NaN`).

#### Size-Ratio Guard & Bộ giải `linear_match`
- Kiểm tra `size_ratio_max`: cho phép `None` hoặc `<= 0` (tắt guard), hoặc `>= 1.0`; **raise `ValueError`** nếu `0.0 < size_ratio_max < 1.0` hoặc non-finite.
- Khi bật (`size_ratio_max >= 1.0`): với `w_safe = np.maximum(w, 1e-3)`, `h_safe = np.maximum(h, 1e-3)`:

$$\text{size\_ratio\_rejected}_{ij} = \left(\max\left(\frac{w_i}{w_j}, \frac{w_j}{w_i}\right) > \text{size\_ratio\_max}\right) \lor \left(\max\left(\frac{h_i}{h_j}, \frac{h_j}{h_i}\right) > \text{size\_ratio\_max}\right)$$

- Kiểm tra `min_biou`: yêu cầu hữu hạn và `min_biou > 0.0` (raise `ValueError` nếu `<= 0.0` hoặc `> 1.0`, ngăn box tách rời hoàn toàn có `BIoU == 0.0` tự ghép bừa).
- Mặt nạ loại bỏ: `invalid_mask = (biou <= 0.0) | (biou < min_biou) | size_ratio_rejected`.
- Ma trận chi phí: `cost = 1.0 - biou`, gán `cost[invalid_mask] = _DISALLOWED_COST` (`1e6`). Chạy `linear_sum_assignment(cost)` và chỉ giữ `(r, c)` thỏa `not invalid_mask[r, c]`, trả về `(matched_pairs, sorted_unmatched_rows, sorted_unmatched_cols)`.

#### Thứ tự thực thi tất định mỗi frame trong `ImprovedSCTTracker.update()`

1. **Bước 0 — Validation nguyên tử (Atomic Pre-check):**
   - Kiểm tra `ts_ms >= 0`, `len(xyxy) == len(conf) == len(cls_id)`, `xyxy.ndim == 2 and xyxy.shape[1] == 4` (kể cả khi `len == 0` phải là `(0, 4)`), `conf.ndim == 1`, `cls_id.ndim == 1`, và toàn bộ `xyxy`, `conf`, `cls_id` hữu hạn (`np.isfinite`); kiểm tra `warp_matrix` (nếu có). Mọi vi phạm **raise `ValueError` trước khi chạm tới CMC hay bất kỳ Kalman state nào**.
   - Với từng box hợp lệ về mảng: bỏ qua âm thầm (`continue`, tuân chuẩn `CV_TRACK_002`) các box suy biến `x2 <= x1` hoặc `y2 <= y1`, box có `conf < conf_low`, hoặc `cls_id` không nằm trong `CANONICAL_ID_TO_NAME`.
2. **Bước 1 — Tính `CMC` chung toàn camera (nếu bật):**
   - Dùng chung hàm `filter_cmc_mask_boxes(detections, min_conf=cmc.mask_conf_threshold)` (giữ box có `cls_id in CANONICAL_ID_TO_NAME`, `w > 0, h > 0`, `conf >= min_conf`, mặc định `conf_low = 0.15`; dùng cùng helper này cả trong `ImprovedSCTTracker` lẫn `eval/run_sct_eval.py`).
   - Phân giải $M_t$ (chỉ 1 lần cho frame).
3. **Vòng lặp độc lập theo từng class `cls_id` trong `CANONICAL_ID_TO_NAME`:**
   - **Bước 2 — Predict & CMC Warp cho TOÀN BỘ track đang tồn tại (`TRACKED`, `LOST`, `TENTATIVE`):**
     - Gọi `track.kalman.predict(is_lost=(track.state == LOST), coasting_velocity_damping=...)`: tắt dần $(\dot{w}, \dot{h})$ *trước* bước chuyển trạng thái $F\mathbf{x}$, kẹp `w, h >= 1.0` và chặn vận tốc âm tại biên `1.0` (Mục 3.3).
     - Nếu $M_t \neq I_{2\times 3}$, gọi `track.kalman.apply_warp(M_t)` (Mục 3.4).
   - **Bước 3 — Cascade Matching (tuyệt đối không để low-conf hoặc duplicate track chen ngang):**
     - Tách detections của class thành `high_dets` (`conf >= high_conf_det_threshold`) và `low_dets` (`conf_low <= conf < high_conf_det_threshold`).
     - Tách tracks của class thành `confirmed_active` (`state == TRACKED`), `lost_tracks` (`state == LOST`), và `unconfirmed_tracks` (`state == TENTATIVE`).
     - **Stage 1 (Strict High-Conf Match):** ghép `confirmed_active` với `high_dets` dùng `cbiou_beta1` (`0.50`), `min_biou = stage1_iou_threshold` (`0.20`), Size-Ratio Guard → ra `unmatched_active_s1`, `high_dets_after_s1`.
     - **Stage 2 (Wide Buffer High-Conf Recovery):** ghép `(unmatched_active_s1 ∪ lost_tracks)` với `high_dets_after_s1` dùng `cbiou_beta2` (`0.85`), `min_biou = stage2_iou_threshold` (`0.15`), Size-Ratio Guard → ra `unmatched_active_s2`, `unmatched_lost_s2`, `high_dets_after_s2`.
     - **Stage 3 (Low-Conf Occlusion Rescue):** ghép `unmatched_active_s2` *(chỉ active, **không** ghép `unmatched_lost_s2`)* với `low_dets` dùng `cbiou_beta1` (`0.50`), `min_biou = stage3_iou_threshold` (`0.20`), Size-Ratio Guard → ra `unmatched_active_s3`.
     - **Stage 4 (Tentative Confirmation):** ghép `unconfirmed_tracks` với `high_dets_after_s2` dùng `cbiou_beta1` (`0.50`), `min_biou = tentative_iou_threshold` (`0.20`), Size-Ratio Guard → ra `unmatched_tentative_s4`, `high_dets_after_s4`.
   - **Bước 4 — Cập nhật cặp đã khớp:**
     - Với mọi track khớp được `(track, det)`: gọi `track.kalman.update(det_xc_yc_w_h, det_conf)`, đặt `time_since_update = 0`, `last_matched_conf = clamp(det_conf, 0.0, 1.0)`, `hits += 1`.
     - Nếu là `TRACKED` hoặc `LOST` vừa phục hồi: đặt `state = TRACKED`, `end_ts_ms = max(end_ts_ms, ts_ms)`, `total_frames += 1`.
     - Nếu là `TENTATIVE` và `hits >= minimum_consecutive_frames`: thăng cấp thành `TRACKED`, cấp `local_id = next_local_id` (tăng 1-based), đặt **`start_ts_ms = ts_ms`**, `end_ts_ms = ts_ms`, `total_frames = 1` *(giữ 100% ngữ nghĩa confirmation-frame giống `VanillaByteTrackAdapter`)*.
   - **Bước 5 — Hậu xử lý Track Unmatched & Khởi tạo mới:**
     - Với mọi `det` còn lại trong `high_dets_after_s4` có `conf >= track_activation_threshold`: tạo track mới (`hits = 1`); nếu `minimum_consecutive_frames <= 1`, thăng cấp ngay thành `TRACKED` với `local_id`, `start_ts_ms = end_ts_ms = ts_ms`, `total_frames = 1`; ngược lại đặt `state = TENTATIVE`.
     - **Xóa ngay `unmatched_tentative_s4`** (không phát `ClosedTrackEvent`).
     - Với **mọi track đã xác nhận bị miss** trong `(unmatched_active_s3 ∪ unmatched_lost_s2)`: đặt `state = LOST`, tăng `time_since_update += 1`. Nếu `time_since_update > lost_track_buffer`, xóa track và phát `ClosedTrackEvent(local_id, start_ts_ms, end_ts_ms, total_frames)` (lưu ý `end_ts_ms` giữ nguyên timestamp lần khớp thật cuối cùng, bảo vệ tombstone ở `TrackStore`).
4. **Bước 6 — Xuất `TrackState`:**
   - Chỉ xuất các track có `state == TRACKED` và `time_since_update == 0` trong frame hiện tại (tuyệt đối không xuất `LOST` hay `TENTATIVE`).
   - Tính `is_occluded` bằng **IoU chuẩn không đệm (`beta = 0.0`)** trên toàn bộ danh sách `TrackState` sắp xuất ra (giữa mọi lớp): `True` nếu tồn tại track khác có `IoU > occlusion_iou_threshold` (`0.30`).

---

### 3.3. Scale-Proportional `NSA Kalman Filter` (`tracking/sct/kalman.py`)

#### Không gian trạng thái & Chuyển đổi tọa độ
$$\mathbf{x}_k = \begin{bmatrix} x_c & y_c & w & h & \dot{x}_c & \dot{y}_c & \dot{w} & \dot{h} \end{bmatrix}^T \in \mathbb{R}^8, \quad \mathbf{z}_k = \begin{bmatrix} x_c & y_c & w & h \end{bmatrix}^T \in \mathbb{R}^4$$

$$F = \begin{bmatrix} I_4 & I_4 \\ 0_4 & I_4 \end{bmatrix}, \quad H = \begin{bmatrix} I_4 & 0_4 \end{bmatrix}$$

- **Chuyển đổi sang `TrackState`:** Từ hậu nghiệm $\mathbf{x}_k$ sau `update()` (đã kẹp `w >= 1.0, h >= 1.0`), xuất `bbox_xywh = (xc - w / 2.0, yc - h / 2.0, w, h)` và `foot_xy = (xc, yc + h / 2.0)`.

#### Hiệp phương sai $Q$, $R_{\text{base}}$ & $P_0$ tỷ lệ theo $(w, h)$
Đặt $\text{safe}(u) = \max(u, 1.0)$:
- **Trong `initiate(z)`:** kẹp `w = max(w_z, 1.0), h = max(h_z, 1.0)` trước khi tạo state và tính $P_0$:

$$P_0 = \text{diag}\Big((2 \sigma_{qp} w)^2,\ (2 \sigma_{qp} h)^2,\ (2 \sigma_{qs} w)^2,\ (2 \sigma_{qs} h)^2,\ (10 \sigma_{qv} w)^2,\ (10 \sigma_{qv} h)^2,\ (10 \sigma_{qvs} w)^2,\ (10 \sigma_{qvs} h)^2\Big)$$

- **Trong `predict(is_lost, coasting_velocity_damping)`:** dùng kích thước **trước bước predict** $(w_{k-1}, h_{k-1})$ để tính $Q(w_{\text{safe}}, h_{\text{safe}})$:

$$Q = \text{diag}\Big((\sigma_{qp} w)^2,\ (\sigma_{qp} h)^2,\ (\sigma_{qs} w)^2,\ (\sigma_{qs} h)^2,\ (\sigma_{qv} w)^2,\ (\sigma_{qv} h)^2,\ (\sigma_{qvs} w)^2,\ (\sigma_{qvs} h)^2\Big)$$

  Tham số nền: $\sigma_p = 0.05,\ \sigma_s = 0.05,\ \sigma_{qp} = 0.05,\ \sigma_{qs} = 0.05,\ \sigma_{qv} = 0.00625,\ \sigma_{qvs} = 0.00625$.
- **Thứ tự bên trong `predict()`:**
  1. Nếu `is_lost=True`: nhân $(\dot{w}, \dot{h}) \leftarrow \eta (\dot{w}, \dot{h})$ (**duy nhất một lần ở đây**, *trước* `x = F @ x`).
  2. Tính $\mathbf{x}_{k|k-1} = F \mathbf{x}_{k-1}$ và $P_{k|k-1} = F P_{k-1} F^T + Q$; đối xứng hóa $P_{k|k-1} \leftarrow \frac{1}{2}(P_{k|k-1} + P_{k|k-1}^T)$.
  3. **Bảo vệ biên coasting (chống tụt `w=1.0` khóa `Size-Ratio Guard`):** kẹp nhất quán theo ngưỡng `<= 1.0`: nếu $w \le 1.0$: đặt $w = 1.0$ và nếu $\dot{w} < 0$: đặt $\dot{w} = 0.0$ (tương tự cho $h, \dot{h}$).

#### NSA Adaptive Measurement Noise ($\tilde{R}_k$) & Joseph Update
Trong `update(z, conf)`:
- Kiểm tra `math.isfinite(conf)` (`raise ValueError` nếu non-finite) và $w_{\text{prior}}, h_{\text{prior}}$ lấy từ **trạng thái tiên nghiệm $\mathbf{x}_{k|k-1}$** (`BoT-SORT ScaleAwareNoiseTracklet` convention):
  - `R_base = diag((σ_p * max(w_prior, 1.0))^2, (σ_p * max(h_prior, 1.0))^2, (σ_s * max(w_prior, 1.0))^2, (σ_s * max(h_prior, 1.0))^2)`
  - Nếu `use_nsa_kalman = False` (**`E1`**): $\tilde{R}_k = R_{\text{base}}$.
  - Nếu `use_nsa_kalman = True` (**`E2`**): $c = \min(1.0, \max(10^{-3}, \text{float}(\text{conf})))$, $\alpha = \text{clip}((1.0 - c)/c, \alpha_{\min}, \alpha_{\max})$ với $\alpha_{\min}=0.15, \alpha_{\max}=4.0$, suy ra $\tilde{R}_k = \alpha \cdot R_{\text{base}}$.
- **Giải Gain & Joseph Form:**
  - $S = H P_{k|k-1} H^T + \tilde{R}_k$ (không cộng $\epsilon_S I_4$ mặc định vì $\tilde{R}_k$ đã strictly positive definite; chỉ thêm $\epsilon_S I_4 = 10^{-6} I_4$ hoặc fallback `pinv` nếu `np.linalg.solve` gặp `LinAlgError`).
  - $K = \text{solve}(S^T, H P_{k|k-1}^T)^T$.
  - $\mathbf{x}_k = \mathbf{x}_{k|k-1} + K (\mathbf{z}_k - H \mathbf{x}_{k|k-1})$, sau đó kẹp nhất quán nếu $w \le 1.0$ (`w = 1.0`, triệt $\dot{w} < 0$) và tương tự cho $h$.
  - $P_k = (I_8 - K H) P_{k|k-1} (I_8 - K H)^T + K \tilde{R}_k K^T$, rồi $P_k \leftarrow \frac{1}{2}(P_k + P_k^T)$.

---

### 3.4. Camera Motion Compensation (`tracking/sct/cmc.py`)

#### Thiết kế `SparseOpticalFlowCMC`
- **Khởi tạo & Kiểm tra biên (`__init__`, `from_config`):**
  - Mọi tham số đều được validate hữu hạn và đúng miền: `downscale >= 1` (`int`), `max_corners >= 2`, `0.0 < quality_level < 1.0`, `min_distance >= 0.0`, `block_size >= 1`, `mask_margin_px >= 0`, `0.0 <= mask_conf_threshold <= 1.0`, `min_features >= 2`, `min_inliers >= 2`, `ransac_reproj_threshold > 0.0`, `0.0 < min_scale <= max_scale`, `max_translation_ratio > 0.0`, `max_gap_ms >= 0`. Cung cấp `SparseOpticalFlowCMC.from_config(cmc_cfg)` dùng chung giữa `ImprovedSCTTracker` và `eval/run_sct_eval.py`.
- **Phương thức public:**
  - `estimate(frame_bgr: np.ndarray, dets_xyxy: np.ndarray | None = None, *, frame_id: int | None = None, ts_ms: int | None = None) -> np.ndarray` (luôn trả về `np.ndarray` shape `(2, 3)` `float32`).
  - `reset() -> None`: xóa `prev_gray`, `prev_bg_mask`, `prev_shape`, `prev_frame_id`, `prev_ts_ms`, `last_fallback_reason`.
  - Property `last_fallback_reason: str | None`: `None` khi ước lượng thành công hoặc frame khởi tạo đầu tiên; gán chuỗi lý do (`"empty_frame"`, `"resolution_changed"`, `"non_monotonic_frame"`, `"timestamp_gap"`, `"insufficient_features"`, `"insufficient_inliers"`, `"invalid_affine"`) khi fallback về $I_{2\times 3}$, được chuyển tiếp qua `ImprovedSCTTracker.last_cmc_fallback_reason` để `EdgeWorker` log `CV_TRACK_003` rate-limited mà không kéo `common/` vào `tracking/`.

- **Thuật toán chính xác cho mỗi frame $(I_t, \text{dets}_t)$:**
  1. Kiểm tra `frame_bgr` hợp lệ (`isinstance(frame_bgr, np.ndarray)`, `dtype == np.uint8`, `ndim == 2` hoặc `(ndim == 3 and shape[2] in (3, 4))`, `H > 0, W > 0` — sai định dạng/kênh/dtype trả về `I_{2x3}` kèm `last_fallback_reason = "empty_frame"` không crash `cv2.error`); chuyển sang grayscale $I_t^{\text{gray}}$, tính kích thước scale `new_w = max(1, W // downscale)`, `new_h = max(1, H // downscale)`, resize nếu `downscale > 1` để thu được `curr_small`.
  2. Xây dựng `curr_bg_mask` kích thước `(new_h, new_w)` (`uint8`, giá trị `255`): với mỗi box trong `dets_xyxy`, kiểm tra hữu hạn (`np.isfinite`), bỏ qua box suy biến `x2 <= x1` hoặc `y2 <= y1`, quy đổi theo `(new_w / W, new_h / H)`, cộng lề `margin_small = max(0, round(mask_margin_px / downscale))` rồi **kẹp chặt `[0, new_w] × [0, new_h]`** trước khi gán `0` (tránh wrap-around âm trong NumPy slicing).
  3. **Kiểm tra điều kiện reset trước Optical Flow:**
     - Nếu `prev_gray is None` *(frame đầu tiên)*, hoặc `prev_shape != (H, W)` / `curr_small.shape != prev_gray.shape` *(`"resolution_changed"`, bắt cả thay đổi `1 px` như `1904→1905`)*, hoặc `frame_id is not None and prev_frame_id is not None and frame_id <= prev_frame_id` *(`"non_monotonic_frame"`)*, hoặc `ts_ms is not None and prev_ts_ms is not None and (ts_ms < prev_ts_ms or (ts_ms - prev_ts_ms) > max_gap_ms)` *(`"timestamp_gap"`, mặc định `max_gap_ms = 1000`)*: cập nhật `prev_gray = curr_small`, `prev_bg_mask = curr_bg_mask`, `prev_shape = (H, W)`, `prev_frame_id`, `prev_ts_ms` và trả về $I_{2\times 3}$.
  4. **Trích xuất góc trên `prev_gray` với **`mask=prev_bg_mask`** (đồng bộ không-thời gian $t-1$!):**
     `pts_prev = cv2.goodFeaturesToTrack(prev_gray, maxCorners=max_corners, qualityLevel=quality_level, minDistance=min_distance, blockSize=block_size, mask=prev_bg_mask)` (`100, 0.01, 10, 3`). Nếu `pts_prev is None` hoặc `len(pts_prev) < self._min_features`: cập nhật `prev_*` sang frame $t$ và trả về $I_{2\times 3}$ (`"insufficient_features"`).
  5. **Theo dõi Lucas-Kanade & Lọc điểm đích trên `curr_bg_mask`:**
     `pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_small, pts_prev, None)`
     Kiểm tra `if pts_curr is None or status is None:` → cập nhật `prev_*` và trả về $I_{2\times 3}$ (`"insufficient_inliers"`). Giữ các cặp `(p0, p1)` có `status == 1`, **`np.isfinite(p1).all()` trước khi `round()`**, `0 <= round(p1.x) < new_w`, `0 <= round(p1.y) < new_h`, và `curr_bg_mask[round(p1.y), round(p1.x)] > 0`. Nếu số cặp `< max(2, self._min_inliers)`: cập nhật `prev_*` và trả về $I_{2\times 3}$ (`"insufficient_inliers"`).
  6. **Scale điểm về hệ gốc & RANSAC 4-DoF (không méo shear trên ảnh lẻ `1904×1071`):**
     Quy đổi `valid_prev_orig = valid_prev * [sx, sy]`, `valid_curr_orig = valid_curr * [sx, sy]` với `sx = W / new_w`, `sy = H / new_h` **trước** khi gọi RANSAC, rồi chạy:
     `M_orig, inliers = cv2.estimateAffinePartial2D(valid_prev_orig, valid_curr_orig, method=cv2.RANSAC, ransacReprojThreshold=ransac_reproj_threshold * 0.5 * (sx + sy))`.
     Nhờ khớp trực tiếp trong hệ pixel gốc, $A_{\text{orig}}$ luôn là similarity 4-DoF đẳng hướng thuần (không sinh méo shear khi `sx != sy`). Nếu `M_orig is None` hoặc `inliers is None` hoặc `np.count_nonzero(inliers) < max(2, self._min_inliers)` hoặc `not np.isfinite(M_orig).all()`: cập nhật `prev_*` và trả về $I_{2\times 3}$ (`"insufficient_inliers"` / `"invalid_affine"`).
  7. **Sanity Gate:** Tính `det_A = det(A_orig)`. Từ chối (`"invalid_affine"`) nếu `det_A <= 1e-6`, `s = sqrt(det_A) not in [min_scale, max_scale]` (`[0.85, 1.15]`), hoặc `hypot(tx, ty) > max_translation_ratio * max(W, H)` (`0.15`). Cuối cùng **luôn cập nhật `prev_*` sang frame $t$** trước khi return.

#### Biến đổi Kalman State & Covariance (`warp_kalman_state(mean, cov, M_t)`)
Với $M_t = [A \mid \mathbf{t}]$ ($\det(A) > 10^{-6}$), $s = \sqrt{\det(A)}$:

$$G = \text{block\_diag}(A,\ s I_2,\ A,\ s I_2) \in \mathbb{R}^{8\times 8}, \quad \mathbf{b} = [t_x,\ t_y,\ 0,\ 0,\ 0,\ 0,\ 0,\ 0]^T$$
$$\mathbf{x}' = G \mathbf{x} + \mathbf{b}, \quad P' = \frac{1}{2}\big(G P G^T + (G P G^T)^T\big)$$

Sau warp, kẹp nhất quán nếu $w' \le 1.0$ (`w' = 1.0`, triệt $\dot{w}' < 0$) và tương tự cho $h'$. Nếu $\|M_t - I_{2\times 3}\|_\infty < 10^{-7}$, bỏ qua bước nhân ma trận.

#### `SparseOpticalFlowCMCCache` & Giao thức Eval (`eval/run_sct_eval.py`)
- Đường dẫn cache: `<cache_root>/cmc_<cmc_cache_key>/<seq>.npz` (`allow_pickle=False`), với `cache_root = Path(tracker_cfg.get("cache_dir", "eval/cache")) / dataset_name`.
- `meta_json` & `cmc_cache_key` băm SHA-256 trên **tất cả** trường: `cmc_version: 1`, `detector_cache_key`, `downscale`, `max_corners`, `quality_level`, `min_distance`, `block_size`, `mask_margin_px`, `mask_conf_threshold`, `min_features`, `min_inliers`, `ransac_reproj_threshold`, `min_scale`, `max_scale`, `max_translation_ratio`, `max_gap_ms`.
- Khi `load_sequence(seq)`: bắt buộc kiểm tra `stored_meta == expected_meta`, `warps.ndim == 3`, `warps.shape == (seq_length, 2, 3)`, `warps.dtype == np.float32`, `np.isfinite(warps).all()`; sai khác xem như cache miss hoặc raise `ValueError`.
- Trong `eval/run_sct_eval.py`:
  - Khởi tạo (hoặc làm mới) `SparseOpticalFlowCMCCache` dưới `cache_root` **sau** mọi lần cập nhật `cache_key` hậu-`warmup()` khi `weights_sha256_prefix == "unhashed"`, đảm bảo `detector_cache_key` luôn là hash thật.
  - Khi `use_cmc=True`: giữa mỗi sequence bắt buộc gọi `cmc.reset()` để frame 1 của sequence kế tiếp không kích hoạt `"non_monotonic_frame"` giả. Nếu CMC cache hit (và khớp `seq_length`) thì lấy `warps` và đặt `seq_cmc_ms = 0.0`, `seq_cmc_cache_hit = True`; nếu miss thì mở `ImageSequenceSource`, gọi `cmc.estimate(pkt.image_bgr, filter_cmc_mask_boxes(det, min_conf=cmc.mask_conf_threshold), frame_id=pkt.frame_id, ts_ms=pkt.ts_ms)`, **chỉ cộng `time.perf_counter()` quanh `cmc.estimate(...)` vào `seq_cmc_ms`** (không tính thời gian giải mã JPEG từ ổ đĩa), bắt buộc kiểm tra `len(warps) == len(detections) == seq_length`, rồi `save_sequence()`.
  - Khi gọi `_track_sequence()`: truyền `warps` để `tracker.update(det, frame_id=fid, ts_ms=ts_ms, warp_matrix=warps[i])` (**không truyền `frame_bgr`**, tránh tính lại CMC lần 2!).
  - Kết quả JSON (từng sequence, top-level, và `COMBINED_SEQ`) & stdout CLI ghi rõ: `cmc_cache_hit`, `cmc_cache_key`, `cmc_ms`, `sct_ms`, `tracker_ms` (`cmc_ms + sct_ms`), `tracker_fps`, `effective_fps` (khi `use_cmc=False`: `cmc_cache_hit=False`, `cmc_cache_key=None`, `cmc_ms=0.0`, `sct_ms=tracker_ms`).

---

### 3.5. `MOG2MotionGate` (`tracking/sct/mod_gate.py`) & Tích hợp `EdgeWorker` (`edge/main.py`)

#### `MOG2MotionGate`
- Tham số khởi tạo: `enabled: bool = True`, `downscale_width: int = 320`, `history: int = 500`, `var_threshold: float = 16.0`, `detect_shadows: bool = True`, `learning_rate: float = -1.0`, `motion_ratio_threshold: float = 0.005`, `warmup_frames: int = 30`, `min_quiet_frames: int = 5`, `max_skip_frames: int = 15` (validate hữu hạn toàn bộ tham số: `downscale_width >= 16`, `history >= 1`, `var_threshold > 0.0`, `learning_rate == -1.0 or 0.0 <= learning_rate <= 1.0`, `0.0 <= motion_ratio_threshold <= 1.0`, `warmup_frames >= 0`, `min_quiet_frames >= 1`, `max_skip_frames >= 0`).
- Properties công khai: `enabled -> bool` (`return self._enabled`), `in_warmup -> bool` (`self._frame_count <= self._warmup_frames`), và `motion_ratio_threshold -> float` (`return self._motion_ratio_threshold`).
- `should_detect(frame_bgr: np.ndarray, *, live_track_count: int) -> tuple[bool, float]`:
  1. Nếu `not self._enabled`: **short-circuit ngay**, trả về `(True, 1.0)`.
  2. Nếu `frame_bgr is None` hoặc `frame_bgr.size == 0`: trả về `(True, 1.0)`.
  3. Chỉ resize nếu `W > downscale_width` (tính `new_h = max(1, round(H * downscale_width / W))` — không upscale clip nhỏ `320×240`).
  4. `fg_mask = self._subtractor.apply(small_bgr, learningRate=self._learning_rate)`. Nếu `detect_shadows=True`, chỉ đếm pixel `fg_mask == 255` (`motion_ratio = np.count_nonzero(fg_mask == 255) / fg_mask.size`).
  5. Nếu `frame_count <= warmup_frames`: `quiet_streak = 0`, `skipped_streak = 0`, trả về `(True, motion_ratio)`.
  6. Nếu `motion_ratio >= motion_ratio_threshold` hoặc `live_track_count > 0`: `quiet_streak = 0`, `skipped_streak = 0`, trả về `(True, motion_ratio)`.
  7. Ngược lại (`motion_ratio < threshold` và `live_track_count == 0`): tăng `quiet_streak += 1`. Nếu `quiet_streak < min_quiet_frames`: trả về `(True, motion_ratio)`. Nếu `skipped_streak >= max_skip_frames`: reset `skipped_streak = 0` và trả về `(True, motion_ratio)` *(safety refresh — không làm `motion_active` nhấp nháy `True` giả)*; ngược lại `skipped_streak += 1`, trả về `(False, motion_ratio)`.
- Cài `reset() -> None` khởi tạo lại subtractor và bộ đếm.
- *Ghi nhận đánh đổi thiết kế:* Khi có xe đỗ tĩnh trong khung hình (`TRACKED`), `live_track_count > 0` giữ detector bật để tránh đánh rơi/chuyển nhầm ID xe đỗ (bắt buộc cho bài toán Illegal Parking ở M5). Đối tượng mới đi vào ở frame safety refresh tạo track `TENTATIVE` (`pending_track_count >= 1`) sẽ tự động giữ gate mở ở các frame kế tiếp để đủ `minimum_consecutive_frames` xác nhận mà không bị bỏ đói.

#### Tích hợp sạch vào `EdgeWorker` (`edge/main.py`)
- Khối YAML top-level tùy chọn `mod_gate:` (mặc định `enabled: false` trong `walking_skeleton_2cam.yaml` và mọi config M1):
  ```yaml
  mod_gate:
    enabled: false
    downscale_width: 320
    history: 500
    var_threshold: 16.0
    detect_shadows: true
    learning_rate: -1.0
    motion_ratio_threshold: 0.005
    warmup_frames: 30
    min_quiet_frames: 5
    max_skip_frames: 15
  ```
- `EdgeWorker.__init__` khởi tạo `self._last_motion_active: bool = True` (tránh lỗi trước tick đầu tiên), bổ sung `mod_gate_factory: Callable[[str], MOG2MotionGate] | None = None`, và kiểm tra xung đột ngay trong **cả `from_config()` lẫn `__init__()`**: **fail-fast `ValueError`** nếu có bất kỳ camera nào bật cả `getattr(gate, "enabled", True)` lẫn `getattr(tracker, "requires_frame_bgr", False)`.
- Bên trong `EdgeWorker._process_batch_sync(packets)` (chạy trên `_gpu_executor` single thread — mọi state `MOG2MotionGate` và `SparseOpticalFlowCMC` gắn theo từng `cam_id` và chỉ chạm trên thread này):
  1. Khởi tạo `any_motion_triggered = self._mod_gates is None` (khi tắt `MODGate`, mọi tick hợp lệ đều coi là `motion_active=True`). Nếu `mod_gates` được bật: với mỗi chỉ số `idx, pkt` trong `packets`, đọc `live_tracks = tracker.alive_track_count + tracker.pending_track_count`, gọi `should_det, motion_ratio = mod_gate.should_detect(pkt.image_bgr, live_track_count=live_tracks)`. Ghi nhận `motion_triggered = (not mod_gate.enabled) or mod_gate.in_warmup or (motion_ratio >= mod_gate.motion_ratio_threshold)` và gộp `any_motion_triggered |= motion_triggered` **(tách bạch với frame safety-refresh để frame tĩnh hoàn toàn không nhấp nháy `motion_active=True` định kỳ)**.
  2. Xây dựng danh sách `(idx, pkt)` cần detect khi `should_det == True`. Nếu rỗng → **bỏ qua hoàn toàn** lời gọi `self._detector.predict_batch(...)`; ngược lại gọi đúng 1 batch và ánh xạ kết quả theo **vị trí `idx` trong batch** (`detections_by_idx[idx]`, không ghi đè theo `cam_id`), còn packet bị skip nhận `empty_detection()` và tăng counter `edge_mod_gate_skipped_frames_total{cam_id}` (đăng ký trên `CollectorRegistry` cô lập của `EdgeWorker`).
  3. Gọi `tracker.update(...)` cho từng packet (truyền `frame_bgr=pkt.image_bgr` **chỉ khi** `getattr(tracker, "requires_frame_bgr", False)` là `True`; đọc `reason = getattr(tracker, "last_cmc_fallback_reason", None)` và nếu khác `None` thì log cảnh báo rate-limited với mã `CV_TRACK_003`).
  4. **Sau** khi cập nhật `tracker.update()`, gán `self._last_motion_active = bool(any_motion_triggered or any(getattr(t, "alive_track_count", 0) + getattr(t, "pending_track_count", 0) > 0 for t in self._trackers.values()))` và truyền vào `EdgeHeartbeatEvent(..., motion_active=self._last_motion_active)` thay cho giá trị hardcode `True` ở `edge/main.py:566`.

---

### 3.6. `ImprovedSCTTracker` & `create_tracker()` Factory (`tracking/sct/{improved_tracker,factory}.py`)

#### FPS-Invariant Buffer & Lifecycle
$$N_{\text{buffer}} = \begin{cases} \text{int}(\text{lost\_track\_buffer}) & \text{nếu } \text{lost\_track\_buffer is not None} \text{ và } \text{buffer\_seconds is None} \\ \max\big(5,\ \text{round}(\text{buffer\_seconds} \cdot \text{fps})\big) & \text{nếu } \text{buffer\_seconds is not None} \end{cases}$$

- **`ImprovedSCTTracker.__init__(..., frame_rate: float = 30.0)`** (có default `frame_rate = 30.0` cho khởi tạo trực tiếp) thực thi đầy đủ các property trên `BaseTracker`:
  - `requires_frame_bgr` -> `bool(self._use_cmc)`
  - `alive_track_count` -> tổng số track `TRACKED` + `LOST` đang quản lý
  - `pending_track_count` -> tổng số track `TENTATIVE` đang chờ xác nhận
  - `last_cmc_fallback_reason` -> `self._cmc.last_fallback_reason` nếu `self._cmc is not None` và frame vừa rồi dùng `self._cmc.estimate(...)`, ngược lại `None`
- Nếu cả `lost_track_buffer` lẫn `buffer_seconds` đều `None`, mặc định `buffer_seconds = 2.0`.
- `create_tracker()` / `ImprovedSCTTracker.__init__()` từ chối (`ValueError`) nếu đồng thời truyền cả `lost_track_buffer` và `buffer_seconds` trong cấu hình `"improved"` (tránh mơ hồ 60 frames ở 15 FPS).
- Kiểm tra mọi tham số đều hữu hạn và đúng miền: `fps > 0`, `buffer_seconds > 0` (hoặc `lost_track_buffer >= 0`), `0.0 <= conf_low <= high_conf_det_threshold <= track_activation_threshold <= 1.0`, `minimum_consecutive_frames >= 1`, `cbiou_beta1 >= 0.0`, `cbiou_beta2 >= 0.0`, `0.0 < stage1_iou_threshold, stage2_iou_threshold, stage3_iou_threshold, tentative_iou_threshold <= 1.0`, `0.0 <= occlusion_iou_threshold <= 1.0`, `0.0 < nsa_alpha_min <= nsa_alpha_max`, `0.0 < coasting_velocity_damping <= 1.0`.
- `flush_closed()`: chỉ xuất `ClosedTrackEvent` cho các track đã xác nhận (`TRACKED` hoặc `LOST`, **tuyệt đối loại `TENTATIVE`**), sắp xếp tăng dần theo `local_id`, xóa toàn bộ state và gọi `cmc.reset()` (nếu bật CMC) nhưng giữ `_next_local_id` đúng chuẩn `VanillaByteTrackAdapter`. `reset()` đặt lại `_next_local_id = 1`, xóa toàn bộ track và gọi `cmc.reset()`.

#### Factory dùng chung (`tracking/sct/factory.py`)
```python
def create_tracker(tracker_cfg: Mapping[str, Any] | None, *, fps: float) -> BaseTracker:
```
- **Quyền ưu tiên `fps` & Kiểm tra chặt khóa YAML:** `fps` là tham số bắt buộc (authoritative).
  - Nếu `tracker_cfg` chứa `"frame_rate"`, validate `math.isclose(float(tracker_cfg["frame_rate"]), float(fps), rel_tol=0.0, abs_tol=1e-6)` (raise `ValueError` nếu xung đột giữa `frame_rate` và `fps`).
  - Trong `eval/run_sct_eval.py`: gọi `create_tracker(trk_params, fps=float(trk_params.get("frame_rate", seq_fps)))`.
  - Trong `edge/main.py`: `EdgeWorker.from_config()` gọi `create_tracker(trk_cfg, fps=target_fps)`.
  - Kiểm tra allowlist khóa hợp lệ theo từng `type` (từ chối khóa gõ sai hoặc xung đột như `buffer_seconds` trên `"bytetrack"`, hay `minimum_iou_threshold` còn sót trên `"improved"`), và dựng `cmc` qua `SparseOpticalFlowCMC.from_config(trk_cfg.get("cmc"))`.
- **`type` hỗ trợ:** `"bytetrack"` (mặc định khi thiếu `type` → lazy-import `VanillaByteTrackAdapter`) hoặc `"improved"` (alias `"cbiou"` / `"nsa_kalman"` → `ImprovedSCTTracker`). Mọi `type` lạ raise `ValueError`.
- *Ghi chú đồng bộ từ vựng với [08 — Evaluation](../../08-EVALUATION-TESTING-AND-ROADMAP.md#L50-L57):* YAML production/eval dùng khóa `tracker:` (`use_nsa_kalman`, `use_cmc`, `cbiou_beta1`, `cbiou_beta2`, `size_ratio_max`, `buffer_seconds`) giữ liền mạch với `b0_bytetrack_visdrone.yaml` & `walking_skeleton_2cam.yaml` từ M1.

---

## 4. Ma trận Ablation Study & Tiêu chí Go / No-Go

### 4.1. Cấu hình YAML mới (`configs/trackers/`)
Tất cả 3 file dùng **y hệt** `dataset_config: configs/datasets/visdrone_mot_val.yaml` và block `detector:` (`cache_key = "063a048ee68f033f"`) của `b0_bytetrack_visdrone.yaml`:
1. **`configs/trackers/e1_cbiou_visdrone.yaml` (`experiment_id: E1_visdrone_val`):**
   - `tracker.type: improved`, `cbiou_beta1: 0.50`, `cbiou_beta2: 0.85`, `size_ratio_max: 2.5`, `use_nsa_kalman: false`, `coasting_velocity_damping: 1.0`, `use_cmc: false`, `buffer_seconds: 2.0`, `conf_low: 0.15`, `track_activation_threshold: 0.55`, `high_conf_det_threshold: 0.55`, `stage1_iou_threshold: 0.20`, `stage2_iou_threshold: 0.15`, `stage3_iou_threshold: 0.20`, `tentative_iou_threshold: 0.20`, `minimum_consecutive_frames: 3`.
2. **`configs/trackers/e2_nsa_kalman_visdrone.yaml` (`experiment_id: E2_visdrone_val`):**
   - Kế thừa `E1`, bật `use_nsa_kalman: true`, `nsa_alpha_min: 0.15`, `nsa_alpha_max: 4.0`, `coasting_velocity_damping: 0.5`.
3. **`configs/trackers/e2_cmc_visdrone.yaml` (`experiment_id: E2_cmc_visdrone_val`):**
   - Kế thừa `E2`, bật `tracker.use_cmc: true` với khối **`tracker.cmc:`** lồng cố định bên dưới `tracker:` (không đặt `cmc:` ở top-level, giữ nhất quán tuyệt đối giữa `eval/run_sct_eval.py` và `EdgeWorker` qua `create_tracker(trk_cfg, fps=...)`): `downscale: 2`, `max_corners: 100`, `quality_level: 0.01`, `min_distance: 10`, `block_size: 3`, `mask_margin_px: 8`, `mask_conf_threshold: 0.15`, `min_features: 10`, `min_inliers: 8`, `ransac_reproj_threshold: 3.0`, `min_scale: 0.85`, `max_scale: 1.15`, `max_translation_ratio: 0.15`, `max_gap_ms: 1000`.

### 4.2. Kiểm soát biến ẩn (`B0` vs `E1` Internal Control)
Vì `B0` dùng `roboflow/trackers.ByteTrackTracker` (dạng `XYXY`, nhiễu hằng số, xuất raw matched detection) còn `E1` dùng `ImprovedSCTTracker` (dạng `XCYCWH`, nhiễu tỷ lệ $(w,h)$, xuất hậu nghiệm Kalman), báo cáo thực nghiệm M2 phải chạy thêm cấu hình đối chứng nội bộ `ImprovedSCTTracker(cbiou_beta1=0.0, cbiou_beta2=0.0, size_ratio_max=None, stage1_iou_threshold=0.20, stage2_iou_threshold=0.20, stage3_iou_threshold=0.20, tentative_iou_threshold=0.20, use_nsa_kalman=False, coasting_velocity_damping=1.0, use_cmc=False)` để tách rạch ròi phần đóng góp thuần của `C-BIoU` vs Kalman nền (hàng `B0` chính thức trong `STATUS.md` vẫn giữ nguyên phép đo chuẩn của M1).

### 4.3. Tiêu chí nghiệm thu & Giao thức Go / No-Go (`STATUS.md` + `LESSONS.md`)
- **Mục tiêu KPI ([01-PRD-AND-SCOPE](../../01-PRD-AND-SCOPE.md#L72) & [08-EVALUATION](../../08-EVALUATION-TESTING-AND-ROADMAP.md#L78)):**
  - Toàn bộ unit & integration tests pass 100% (`pytest tests/unit`, `pytest tests/integration/test_walking_skeleton.py`, `ruff check .`).
  - Kết quả đo `E2` / `E2+CMC` trên **cùng tập detections `B0`**: **`IDF1` tăng `>= +2.0%`** (từ `33.47%` lên `>= 35.47%`) **VÀ** **`IDSW` giảm `>= 20%`** (từ `238` xuống `<= 190`).
- **Giao thức Go / No-Go nếu thực nghiệm chưa chạm ngưỡng:**
  - Tuyệt đối không đổi detector/ngưỡng detection hoặc nới rule chấm điểm.
  - Tự động trích xuất bảng phân tích theo 7 sequence (`HOTA`, `DetA`, `AssA`, `IDF1`, `IDSW`, `Frag`), phân loại nguyên nhân (`YOLO11s` COCO miss vật thể nhỏ vs `AssA`/IDSW khi drone lia camera), kiểm tra độ nhạy `stage2_iou_threshold`/`cbiou_beta2`, và ghi đầy đủ kết luận Go/No-Go Diagnostic vào [STATUS.md](../../../STATUS.md) & [LESSONS.md](../../../LESSONS.md).

---

## 5. Chiến lược Kiểm thử Tự động (Acceptance Criteria)

1. **`tests/unit/test_cbiou.py`:**
   - `compute_biou_matrix`: kiểm tra tâm bất biến, `beta=0.0` trùng `IoU` chuẩn, cặp box tách rời khớp ở `beta=0.85`, an toàn với box `w=0`/`h=0` hoặc box đảo tọa độ `x2 < x1` (không sinh `NaN`).
   - Thứ tự Cascade: Stage 2 (`high_dets_after_s1` + `lost_tracks`, `beta2=0.85`) khớp **trước** Stage 3 (`low_dets`), và Stage 4 trừ khớp khỏi `high_dets_after_s4` (không sinh track trùng lặp).
   - Size-Ratio Guard (> `2.5x` chặn ghép; `0 < size_ratio_max < 1` raise `ValueError`), `linear_match` chỉ lọc theo `not invalid_mask[r, c]`, không truyền `inf`/`NaN`, `min_biou <= 0` raise `ValueError`.
2. **`tests/unit/test_nsa_kalman.py`:**
   - $Q(w, h)$ và $R_{\text{base}}(w, h)$ tỷ lệ bình phương theo kích thước; $Q$ dùng $(w_{k-1}, h_{k-1})$ trước predict, $R_{\text{base}}$ dùng $(w_{k|k-1}, h_{k|k-1})$ trước update.
   - NSA adaptive: `conf=0.90` kéo state mạnh hơn `conf=0.20`, kẹp $\alpha_{\min}=0.15$ (`conf=0.99`), $\alpha_{\max}=4.0$ (`conf=0.10`), reject `NaN`/`Inf` conf.
   - Joseph form giữ $P_k$ đối xứng và trị riêng $\ge 0$ sau 500 bước; coasting guard chỉ damp $(\dot{w}, \dot{h})$ đúng **1 lần** ở đầu `predict(is_lost=True)` (không damp kép), kẹp `w, h >= 1.0`, triệt tiêu $(\dot{w}, \dot{h}) < 0$ tại biên `1.0`.
3. **`tests/unit/test_cmc_and_mod_gate.py`:**
   - `SparseOpticalFlowCMC`: dịch chuyển nền cứng `(dx=12, dy=-8)` kèm hộp foreground chuyển động ngược chiều trên cả frame $t-1$ và $t$ → xác nhận `prev_bg_mask` giữ góc nền và khôi phục Kalman mean/cov chính xác; kiểm chứng ảnh kích thước lẻ (`1904×1071`), đổi độ phân giải giữa dòng (reset an toàn không crash `CV`), nhảy `dt_ms > max_gap_ms`, non-monotonic `frame_id`, `det(A) <= 1e-6`, `reset()`, và `SparseOpticalFlowCMCCache` (`allow_pickle=False`, check đủ meta + shape + finiteness).
   - `MOG2MotionGate`: warmup → quiet → skip; không skip khi `live_track_count > 0` (kể cả track ở `LOST` hoặc `TENTATIVE`); không upscale frame `320×240`; kiểm `max_skip_frames` safety refresh và `reset()`.
4. **`tests/unit/test_improved_tracker.py`:**
   - Atomic validation (`xyxy`/`conf`/`cls_id` mismatch/NaN trước khi chạm CMC/state), bỏ qua box `w<=0 or h<=0` & `cls_id` lạ (`CV_TRACK_002`), giữ nguyên tương thích 3-arg `BaseTracker`, xuất đúng `(xc - w/2, yc - h/2, w, h)` chỉ cho `TRACKED` (`time_since_update == 0`), `conf` trong `[0, 1]`, `ClosedTrackEvent` confirmation-frame semantics & `flush_closed()` loại `TENTATIVE` sắp theo `local_id`, `FPS-invariant` buffer (`30 FPS` = `60` frames vs `15 FPS` = `30` frames), `is_occluded` chuẩn `beta=0.0`.
   - `create_tracker()` validation (`type` lạ, conflict `buffer_seconds` + `lost_track_buffer`, bounds sai, mismatch `frame_rate` vs `target_fps`).
   - `EdgeWorker`: tích hợp `MODGate` partial-batch (1 cam skip, 1 cam active → `predict_batch` độ dài `1`, metric `edge_mod_gate_skipped_frames_total`, `EdgeHeartbeatEvent.motion_active` chuyển `False`/`True` đúng thực tế, `LOST` track giữ gate mở), tương thích 3-arg mock tracker khi `requires_frame_bgr=False`, `frame_bgr` truyền khi `use_cmc=True`, cấm `use_cmc + mod_gate`.
   - `eval/run_sct_eval.py`: test tích hợp E1/E2/E2+CMC hit detection cache, CMC miss vs cache hit (`cmc_ms`, `sct_ms`, `tracker_ms`, `tracker_fps`, không chạy lại CMC khi truyền `warp_matrix`).
5. **Kiểm tra ranh giới import & chất lượng mã:**
   - Test xác nhận import `tracking.sct.{base,cbiou,kalman,improved_tracker}` (khi `use_cmc=False`) hoàn toàn không tải `cv2`, `supervision`, `eval`, `ultralytics`, `nats`, hoặc `fastapi`.
   - Toàn bộ `pytest tests/unit`, `pytest tests/integration/test_walking_skeleton.py`, và `ruff check .` pass 100%.
