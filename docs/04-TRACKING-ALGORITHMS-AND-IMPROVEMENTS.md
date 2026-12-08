# 04 — Tracking Algorithms & Research Improvements

> **Tài liệu liên quan:** [02 — Architecture](./02-ARCHITECTURE.md) · [03 — Datasets & Benchmarks](./03-DATASETS-AND-BENCHMARKS.md) · [ADR-002](./adr/ADR-002-tracker-core-cbiou-nsa-kalman.md)

Tài liệu này mô tả chi tiết các cải tiến toán học và thuật toán tại hai tầng: **Single-Camera Tracking (SCT)** và **Cross-Camera MTMC Association**, nhằm giải quyết các điểm yếu đã biết của `ByteTrack` / `DeepSORT` mặc định.

---

## 1. Tầng Single-Camera Tracking (SCT cải tiến)

### 1.1. Cascaded Buffered IoU (`C-BIoU`)

**Vấn đề của IoU chuẩn:**  
Trong `SORT` / `ByteTrack`, chi phí ghép cặp giữa track dự đoán $T$ và detection $D$ dùng IoU chuẩn. Khi đối tượng nhỏ (`VisDrone`), di chuyển nhanh (`CityFlow`), hoặc camera bị tụt xuống `10–15 FPS` (camera giao thông VN), bounding box ở frame $t$ và $t+1$ có thể hoàn toàn tách rời nhau ($\text{IoU}(T, D) = 0$), khiến bộ ghép Hungarian từ chối nối track và cấp ID mới.

**Giải pháp — Buffered IoU (`BIoU`) & Cascade Matching:**  
Với mỗi bounding box có tâm $(x_c, y_c)$ và kích thước $(w, h)$, ta mở rộng kích thước ảo theo biên đệm hai phía $b > 0$ (tương đương hệ số $\beta = 2b$ theo paper C-BIoU gốc) mà **giữ nguyên tâm** và **chỉ dùng trong bước tính ma trận chi phí** (không làm biến dạng tọa độ lưu trong Kalman state):

$$w^{\beta} = w \cdot (1 + \beta) = w \cdot (1 + 2b), \quad h^{\beta} = h \cdot (1 + \beta) = h \cdot (1 + 2b)$$

$$\text{BIoU}_{\beta}(T, D) = \text{IoU}\left(T^{\beta}, D^{\beta}\right)$$

Để tránh trường hợp mở rộng quá lớn gây ghép nhầm trong đám đông hoặc nối nhầm track đang chạy nhanh vào false positive độ tự tin thấp, hệ thống dùng **Cascaded Matching 3 bước + Size-Ratio Guard**:
1. **Stage 1 (Strict High-Conf Match):** Ghép `active_tracks` với `high_conf_dets` ($c \ge \tau_{\text{high}}$) bằng đệm vừa $\beta_1 = 0.50$ ($b_1 = 0.25$ mỗi phía).
2. **Stage 2 (Wide Buffer High-Conf Recovery — Ưu tiên High-Conf trước Low-Conf):** Các `unmatched_active_tracks` cùng `lost_tracks` được ghép với `remaining_high_dets` bằng đệm rộng $\beta_2 = 0.85$ ($b_2 = 0.425$ mỗi phía; cấu hình tới `1.00` cho FPS thấp) để cứu kịp các pha nhảy cóc do tụt FPS trước khi xét detection độ tự tin thấp.
3. **Stage 3 (Low-Conf Occlusion Rescue):** Các `still_unmatched_active_tracks` mới được ghép với `low_conf_dets` ($\tau_{\text{low}} \le c < \tau_{\text{high}}$) dùng $\beta_1$ để giữ các đối tượng bị che khuất một phần.
4. **Size-Ratio Guard:** Từ chối mọi cặp ghép ở Stage 1–3 nếu tỷ lệ kích thước vượt ngưỡng $\max(w_T/w_D, w_D/w_T) > 2.5$ hoặc $\max(h_T/h_D, h_D/h_T) > 2.5$ (tránh xe máy nhảy dính vào xe buýt/xe tải).

---

### 1.2. Noise-Scale Adaptive Kalman Filter (`NSA Kalman`)

**Vấn đề của Kalman Filter gốc:**  
Kalman Filter tiêu chuẩn giả định ma trận hiệp phương sai nhiễu đo lường $R$ là hằng số bất biến theo chất lượng detection. Thực tế, một detection bị nhòe/che khuất có `confidence` $c = 0.25$ có độ lệch biên box lớn hơn nhiều so với detection rõ nét có $c = 0.90$. Nếu cập nhật với cùng trọng số $R$, nhiễu của box kém chất lượng sẽ kéo lệch vector vận tốc Kalman (*velocity corruption*), gây trôi quỹ đạo ở các frame sau.

**Giải pháp — Scale-Proportional Adaptive Measurement Noise:**  
Dùng vector trạng thái 8 chiều:

$$\mathbf{x}_k = [x_c, y_c, w, h, \dot{x}_c, \dot{y}_c, \dot{w}, \dot{h}]^T$$

Khác với hằng số pixel cố định (dễ hỏng ở góc xiên), cả ma trận nhiễu đo nền $R_{\text{base}}$ và nhiễu quá trình $Q$ đều **tỷ lệ theo kích thước box $(w, h)$**:

$$R_{\text{base}}(w, h) = \text{diag}\left((\sigma_p w)^2,\ (\sigma_p h)^2,\ (\sigma_s w)^2,\ (\sigma_s h)^2\right)$$

Tại bước cập nhật Kalman (*Update step*), $R_k$ được điều chỉnh động theo điểm tự tin $c_k \in [\tau_{\text{low}}, 1.0]$ với sàn kẹp $\alpha_{\min} = 0.15$ (tránh khuếch đại nhiễu rung biên YOLO khi $c_k \approx 0.95$):

$$\tilde{R}_k = \text{clip}\left(\frac{1 - c_k}{c_k},\ \alpha_{\min},\ \alpha_{\max}\right) R_{\text{base}}(w, h), \quad (\alpha_{\min}=0.15,\ \alpha_{\max}=4.0)$$

- **Bảo vệ biên khi coasting:** Sau mỗi bước `predict()`, luôn kẹp `w = max(w, eps)`, `h = max(h, eps)` và tắt dần vận tốc kích thước $(\dot{w}, \dot{h}) \leftarrow \eta (\dot{w}, \dot{h})$ ($\eta \approx 0.5$) khi track ở trạng thái `lost` để tránh box co về $\le 0$ gây `NaN` trong `BIoU`.

---

### 1.3. Scale/FPS-Invariant Config & Optional CMC / MOD

1. **FPS-Invariant Buffer:**  
   Thay vì đặt cứng `track_buffer = 30` (1 giây ở 30 FPS nhưng thành 3 giây ở 10 FPS), cấu hình theo thời gian thực:
   $$N_{\text{buffer}} = \max\left(5,\ \text{round}(T_{\text{sec}} \cdot \text{FPS}_{\text{eff}})\right)$$
2. **Camera Motion Compensation (`CMC` — Cờ bật theo loại camera):**  
   - Với camera bay/cầm tay (`VisDrone-MOT`): Tính biến đổi Affine $M_t \in \mathbb{R}^{2 \times 3}$ giữa hai frame bằng **Sparse Optical Flow (Lucas-Kanade)** trên các điểm đặc trưng nền (loại trừ vùng bên trong bounding box đối tượng), rồi chiếu lại tâm và kích thước dự đoán của Kalman trước khi chạy `C-BIoU`.
   - Với CCTV cột đèn cố định (`CityFlow`, `Wildtrack`, giao thông VN): **Tắt `CMC`** để tiết kiệm CPU và tránh biến đổi giả khi toàn cảnh xe di chuyển cùng hướng.
3. **MOD Motion Gate (Cho camera cố định):**  
   Dùng `MOG2` nền thích nghi tính tỷ lệ pixel chuyển động $r_{\text{fg}}$. Nếu $r_{\text{fg}} < \theta_{\text{motion}}$ liên tiếp $K$ frame và không có `active_track`, bỏ qua Detector để tiết kiệm năng lượng tại Edge.

---

## 2. Lazy Quality-Aware Keyframe Re-ID (Cầu nối Edge → Central)

### 2.1. Điểm đánh giá chất lượng Keyframe $Q_t$

Thay vì trích xuất vector Re-ID ở mọi frame (hoặc nhân 4 hệ số trong $[0,1]$ dễ làm $Q_t$ sụp về gần $0$ trên cảnh đông/xa), hệ thống dùng **Composite Quality Score có trọng số & sàn bảo vệ** $Q_t \in [0, 1]$ cho mỗi box $i$ tại frame $t$:

$$Q_t(i) = w_c c_t(i) + w_o \left(1 - \max_{j \neq i} \text{IoU}(b_i, b_j)\right) + w_a S_{\text{area}}(b_i) + w_s S_{\text{sharp}}(I_{b_i})$$

với $\sum w = 1$ (và kẹp cứng điều kiện chắn: nếu $\max_{j \neq i}\text{IoU} > \tau_{\text{occ}}$ hoặc $w_i \cdot h_i < A_{\min}$ thì loại ngay trước khi tính $Q_t$).
- $c_t(i)$: Detection confidence.
- $1 - \max_{j \neq i}\text{IoU}(b_i, b_j)$: **Non-Occlusion Score** — chặn nhúng nhầm màu áo/thân xe của đối tượng che khuất.
- $S_{\text{area}}(b_i) = \min\left(1.0,\ \frac{w_i \cdot h_i}{A_{\text{ref}}}\right)$: Ưu tiên box đủ lớn ($A_{\text{ref}} = 48 \times 96$ px với người, $64 \times 64$ px với xe).
- $S_{\text{sharp}}(I_{b_i})$ *(tùy chọn GPU-side hoặc đặt $w_s = 0$)*: Lưu ý `Var(∇²I)` thiên vị phạt xe bề mặt trơn và thưởng nhiễu ISO cao ban đêm, nên dùng như tín hiệu phụ trợ nhẹ hoặc tắt khi ưu tiên GPU zero-copy.

### 2.2. Điều kiện kích hoạt trích xuất Re-ID (Lazy Triggers)

Một crop chỉ được gửi qua mạng Re-ID (`OSNet` / `ResNet18-IBN`) khi thỏa $Q_t(i) \ge \tau_Q$ **VÀ** rơi vào 1 trong 4 sự kiện sau (kèm giới hạn tối đa $M_{\max} = 8$ keyframe mỗi tracklet để chặn bùng nổ compute):

1. **Track Birth:** Tracklet vừa được xác nhận (sau `min_hits` frame đầu tiên).
2. **Occlusion Recovery:** Track vừa thoát trạng thái chồng lấn ($\max \text{IoU}$ vừa giảm từ $> 0.35$ xuống $< 0.15$) hoặc vừa phục hồi từ `lost`.
3. **Quality Improvement / Periodic Refresh:** $Q_t(i) > Q_{\text{best}} + \Delta_Q$ (gặp góc nhìn đẹp hơn hẳn) **HOẶC** đã qua $\Delta T_{\text{refresh}}$ giây (ví dụ 2.0s) chưa cập nhật góc nhìn mới.
4. **Exit Zone Trigger:** Đối tượng đi vào vùng biên thoát khỏi camera (*Exit ROI*).

---

## 3. Tầng Cross-Camera MTMC Association (Central Server)

### 3.1. Quality-Weighted Tracklet Embedding Pooling

Một tracklet $T_u$ sở hữu tập các keyframe embeddings $\{\mathbf{e}_1, \dots, \mathbf{e}_m\}$ (đã L2-normalize) cùng điểm chất lượng $\{Q_1, \dots, Q_m\}$. Vector đại diện của cả tracklet được tổng hợp có trọng số thay vì trung bình đều:

$$\bar{\mathbf{e}}_u = \frac{\sum_{r=1}^{m} w_r \mathbf{e}_r}{\left\|\sum_{r=1}^{m} w_r \mathbf{e}_r\right\|_2}, \quad w_r = \frac{\exp(\gamma Q_r)}{\sum_{l=1}^{m} \exp(\gamma Q_l)}$$

với $\gamma > 0$ (mặc định $\gamma = 3.0$) giúp các keyframe nét, không bị che khuất chi phối hoàn toàn đặc trưng của tracklet.

### 3.2. Spatio-Temporal Camera Graph Constraints

Trước khi so sánh ngoại hình giữa tracklet $T_u$ (tại camera $c_u$, kết thúc ở $t_u^{\text{end}}$) và tracklet $T_v$ (tại camera $c_v$, bắt đầu ở $t_v^{\text{start}}$):

1. **Same-Camera Temporal Exclusion (Cannot-Link):**  
   Nếu $c_u = c_v$ và khoảng thời gian tồn tại của $T_u, T_v$ giao nhau ($[t_u^{\text{start}}, t_u^{\text{end}}] \cap [t_v^{\text{start}}, t_v^{\text{end}}] \neq \emptyset$), không thể là cùng một đối tượng (trừ trường hợp hai camera khác nhau cùng quan sát một vùng chồng lấn).
2. **Topology Transition Window (Non-Overlapping Cameras):**  
   Dựa trên đồ thị có hướng `camera_topology.yaml`, nếu có cạnh $c_u \rightarrow c_v$ với khoảng thời gian di chuyển hợp lý $[t_{\min}^{uv}, t_{\max}^{uv}]$, ta kiểm tra $\Delta t = t_v^{\text{start}} - t_u^{\text{end}}$:
   - Nếu $\Delta t \notin [t_{\min}^{uv}, t_{\max}^{uv}]$ → gán khoảng cách $D_{\text{ST}}(u, v) = +\infty$ (loại ngay khỏi ứng viên ghép).
   - Nếu hợp lệ → tính điểm phạt thời gian **đã chuẩn hóa trong $[0, 1]$** để đồng nhất thang đo với $D_{\text{app}}, D_{\text{jaccard}}$:
     $$P_{\text{time}}(u, v) = 1 - \exp\left(-\frac{(\Delta t - \mu_{uv})^2}{2 \sigma_{uv}^2}\right) \in [0, 1]$$
3. **World Ground-Plane Constraint (Overlapping Cameras — `Wildtrack`, `MMPTrack`):**  
   Khi hai camera chồng lấn vùng nhìn tại cùng thời điểm $t$, chiếu điểm chân sang tọa độ 2D mặt đất $(X, Y)$ qua Homography. Thay vì cắt cứng một ngưỡng $2.5\text{ m}$ (dễ loại nhầm khi chân người bị che làm điểm đáy box trôi $2\text{–}5\text{ m}$), áp dụng ngưỡng thích nghi theo độ cao/trạng thái che khuất ($d_{\max} \in [2.5\text{ m}, 4.5\text{ m}]$ hoặc trọng số phạt mềm trước khi loại cứng).

### 3.3. $k$-Reciprocal Re-ranking & Hai chế độ Association

- **Khoảng cách kết hợp (áp dụng `cannot-link` mask TRƯỚC khi tính $\mathcal{R}(u, k)$):**
  $$D_{\text{app}}(u, v) = 1 - \bar{\mathbf{e}}_u^T \bar{\mathbf{e}}_v$$
  Trong chế độ **Offline Evaluation (hoặc Micro-batch Window)**, ta loại bỏ các cặp vi phạm `cannot-link` (gán khoảng cách lớn vượt ngưỡng trước khi xây tập lân cận để tránh người/xe trùng màu trên cùng camera làm nhiễu $\mathcal{R}(u, k)$), rồi áp dụng **$k$-Reciprocal Re-ranking**:
  $$D_{\text{final}}(u, v) = (1 - \lambda) D_{\text{app}}(u, v) + \lambda D_{\text{jaccard}}(u, v) + \alpha_{\text{ST}} P_{\text{time}}(u, v)$$
  với $\lambda \in [0.2, 0.4]$.
- **Hai chế độ thực thi:**
  1. **Online Sliding-Window Mode (Production Real-time):** Truy vấn Top-$K$ ứng viên trong **`Qdrant` (Filter-Aware HNSW)** hoặc **`USearch`** (lọc trực tiếp theo `cam_id` & `timestamp`), áp dụng `Spatio-Temporal Mask`, rồi giải gán tối ưu 1-1 trong cửa sổ trượt bằng **Hungarian Algorithm** (độ trễ `P95 <= 50 ms`).
  2. **Offline Clustering Mode (Benchmark `TrackEval` / MTMC tối đa HOTA/IDF1):** Tính ma trận khoảng cách hữu hạn $D_{\text{final}}$ (thay `cannot-link` bằng trần hữu hạn $M_{\text{block}} \gg \tau_{\text{cluster}}$, tuyệt đối không truyền `inf` vào `scipy.cluster.hierarchy.linkage`), sau đó chạy **Constrained Hierarchical Agglomerative Clustering (Complete Linkage)** dừng tại ngưỡng $\tau_{\text{cluster}}$ để đảm bảo không gộp cụm chứa cặp `cannot-link`.

---

## 4. Ma trận thực nghiệm Ablation Study (`B0 → E5`)

Để chứng minh từng module đóng góp giá trị thực sự (không cộng gộp mù quáng), hệ thống áp dụng lộ trình **7 cấu hình** dưới đây (SCT `B0–E2+CMC` đã đo ở M1–M2 trên `VisDrone2019-MOT-val`; MTMC `M-Base → E5` đã đo ở M3 trên `Synthehicle`, số liệu trong `STATUS.md`):

| ID | Cấu hình | Thay đổi so với bước trước | Kỳ vọng kiểm chứng |
|---|---|---|---|
| **`B0`** | `YOLO11` + Vanilla `ByteTrack` | Baseline gốc | Điểm xuất phát SCT |
| **`E1`** | `B0` + `C-BIoU` ($\beta_1=0.50, \beta_2=0.85$ + size-ratio guard) | Thay IoU chuẩn bằng Cascaded Buffered IoU (High-Conf $\beta_2$ trước Low-Conf) | Giảm `IDSW` trên vật thể nhỏ / FPS thấp |
| **`E2`** | `E1` + `NSA Kalman` (+ `CMC` cho drone) | Thay $R$ cố định bằng $R(c_k)$ | Tăng `IDF1` / `AssA` khi có che khuất hoặc box mờ |
| **`M-Base`** | `E2` + Every-frame Re-ID + Cosine Naive | Baseline đa camera không lọc | Đo trần compute Re-ID và điểm MTMC cơ bản |
| **`E3`** | `E2` + `Lazy Quality-Aware Re-ID` + Quality Pooling | Bỏ Re-ID mọi frame, chỉ dùng keyframe sạch | Giảm `≥ 80%` chi phí Re-ID, giữ hoặc tăng `MTMC IDF1` |
| **`E4`** | `E3` + `Spatio-Temporal Graph` | Chặn các cặp ghép phi lý về không gian/thời gian | Giảm mạnh `False Cross-Cam Merge` |
| **`E5`** | `E4` + `k-Reciprocal Re-ranking` / `HAC` | Tinh chỉnh cụm theo cấu trúc lân cận tương hỗ | Đạt đỉnh `MTMC HOTA` & `IDF1` |
