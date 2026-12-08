"""Unit tests for BaseTracker extensions, ImprovedSCTTracker, lazy __init__, and factory."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tracking.types import CANONICAL_ID_TO_NAME, ClosedTrackEvent, Detection

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _empty_det() -> Detection:
    return Detection(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        conf=np.zeros((0,), dtype=np.float32),
        cls_id=np.zeros((0,), dtype=np.int32),
    )


def _det(
    boxes: list[list[float]],
    confs: list[float],
    cls_ids: list[int | float],
    *,
    cls_dtype: Any = np.int32,
) -> Detection:
    return Detection(
        xyxy=np.asarray(boxes, dtype=np.float32),
        conf=np.asarray(confs, dtype=np.float32),
        cls_id=np.asarray(cls_ids, dtype=cls_dtype),
    )


def test_sct_core_modules_do_not_eager_import_cv2_or_supervision() -> None:
    forbidden = {"eval", "ultralytics", "nats", "fastapi", "common"}
    forbidden_top_level = {"cv2", "supervision"}
    sct_files = (
        "tracking/sct/__init__.py",
        "tracking/sct/base.py",
        "tracking/sct/cbiou.py",
        "tracking/sct/kalman.py",
        "tracking/sct/improved_tracker.py",
        "tracking/sct/factory.py",
    )
    for rel_path in sct_files:
        source = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name.split(".")[0] not in forbidden_top_level, rel_path
            elif isinstance(stmt, ast.ImportFrom) and stmt.module is not None:
                assert stmt.module.split(".")[0] not in forbidden_top_level, rel_path
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, rel_path
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden, rel_path

    core_code = (
        "import sys; "
        "import numpy as np; "
        "import tracking.sct; "
        "import tracking.sct.base; "
        "import tracking.sct.cbiou; "
        "import tracking.sct.kalman; "
        "import tracking.sct.improved_tracker; "
        "import tracking.sct.factory; "
        "from tracking.types import Detection; "
        "tracker = tracking.sct.create_tracker({'type': 'improved'}, fps=30.0); "
        "assert isinstance(tracker, tracking.sct.BaseTracker); "
        "assert type(tracker) is tracking.sct.ImprovedSCTTracker; "
        "assert tracker.requires_frame_bgr is False; "
        "det = Detection("
        "    xyxy=np.array([[10.0, 10.0, 40.0, 40.0]], dtype=np.float32),"
        "    conf=np.array([0.9], dtype=np.float32),"
        "    cls_id=np.array([2], dtype=np.int32),"
        "); "
        "tracker.update(det, frame_id=1, ts_ms=33); "
        "forbidden = ('cv2', 'supervision', 'trackers', 'eval', 'ultralytics', 'nats', 'fastapi', 'common'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly loaded forbidden modules: {loaded}'\n"
        "try:\n"
        "    _ = tracking.sct.NonExistentAttr\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected AttributeError for unknown tracking.sct attribute')\n"
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", core_code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert proc.stdout.strip() == "OK"

    # Verify PEP 562 lazy resolution for the remaining __all__ exports in a fresh subprocess.
    lazy_exports_code = (
        "import sys; "
        "import tracking.sct as sct; "
        "cmc_cls = sct.SparseOpticalFlowCMC; "
        "gate_cls = sct.MOG2MotionGate; "
        "assert 'cv2' not in sys.modules; "
        "bt_cls = sct.VanillaByteTrackAdapter; "
        "assert cmc_cls.__name__ == 'SparseOpticalFlowCMC'; "
        "assert gate_cls.__name__ == 'MOG2MotionGate'; "
        "assert bt_cls.__name__ == 'VanillaByteTrackAdapter'; "
        "print('OK')"
    )
    proc_lazy = subprocess.run(
        [sys.executable, "-c", lazy_exports_code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_lazy.returncode == 0, f"stderr:\n{proc_lazy.stderr}\nstdout:\n{proc_lazy.stdout}"
    assert proc_lazy.stdout.strip() == "OK"


def test_cascade_order_stage2_before_low_conf_stage3_and_tentative_lifecycle() -> None:
    from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter
    from tracking.sct.improved_tracker import ImprovedSCTTracker

    # A. Stage 2 (beta2=0.85, high_dets_after_s1) MUST run BEFORE Stage 3 (low_dets).
    tracker = ImprovedSCTTracker(
        conf_low=0.15,
        track_activation_threshold=0.55,
        high_conf_det_threshold=0.55,
        minimum_consecutive_frames=2,
        lost_track_buffer=3,
        cbiou_beta1=0.50,
        cbiou_beta2=0.85,
        stage1_iou_threshold=0.20,
        stage2_iou_threshold=0.15,
        stage3_iou_threshold=0.20,
        tentative_iou_threshold=0.20,
        use_nsa_kalman=True,
        coasting_velocity_damping=0.5,
    )
    # Confirm track 1 on frames 1 & 2 at [100, 100, 120, 120] (20x20, zero velocity).
    _, closed = tracker.update(_det([[100.0, 100.0, 120.0, 120.0]], [0.90], [2]), frame_id=1, ts_ms=33)
    assert closed == []
    assert tracker.pending_track_count == 1
    assert tracker.alive_track_count == 0

    active2, closed2 = tracker.update(
        _det([[100.0, 100.0, 120.0, 120.0]], [0.90], [2]), frame_id=2, ts_ms=66
    )
    assert closed2 == []
    assert len(active2) == 1
    assert active2[0].local_id == 1
    assert tracker.pending_track_count == 0
    assert tracker.alive_track_count == 1

    # Frame 3: offer BOTH an overlapping low-conf box (IoU=1.0) AND a shifted high-conf box
    # at dx=24 px (BIoU@beta1=0.50 is 1/9=0.111 < 0.20 -> fails S1; BIoU@beta2=0.85 is 13/61=0.213 >= 0.15 -> S2).
    # Stage 2 must claim the high-conf box (conf=0.82) BEFORE Stage 3 can touch low-conf (conf=0.30).
    active3, closed3 = tracker.update(
        _det(
            [[100.0, 100.0, 120.0, 120.0], [124.0, 100.0, 144.0, 120.0]],
            [0.30, 0.82],
            [2, 2],
        ),
        frame_id=3,
        ts_ms=99,
    )
    assert closed3 == []
    assert len(active3) == 1
    assert active3[0].local_id == 1
    assert active3[0].conf == pytest.approx(0.82)
    assert tracker.pending_track_count == 0
    assert tracker.alive_track_count == 1

    # B. low_dets NEVER rescues a LOST track; Stage 2 (high_det @ beta2=0.85) DOES rescue LOST track.
    # Miss frame 4 -> track 1 becomes LOST (time_since_update=1).
    active4, closed4 = tracker.update(_empty_det(), frame_id=4, ts_ms=132)
    assert active4 == []
    assert closed4 == []
    assert tracker.alive_track_count == 1

    # Frame 5: offer a low_det directly on predicted box -> LOST track must NOT be rescued!
    pred_x, pred_y, pred_w, pred_h = active3[0].bbox_xywh
    # Predict step moves roughly slightly right; span a generous low_det around center.
    active5, closed5 = tracker.update(
        _det([[pred_x - 5.0, pred_y - 5.0, pred_x + pred_w + 15.0, pred_y + pred_h + 5.0]], [0.35], [2]),
        frame_id=5,
        ts_ms=165,
    )
    assert active5 == []
    assert closed5 == []
    assert tracker.alive_track_count == 1

    # Frame 6 (still time_since_update=2 <= 3): offer a high_det displaced enough to require beta2=0.85.
    # Track 1 center was ~110..124, width ~20. Reset a clean static track to pin exact Stage 2 LOST rescue:
    tracker.reset()
    tracker.update(_det([[100.0, 100.0, 120.0, 120.0]], [0.90], [2]), frame_id=1, ts_ms=100)
    t_conf, _ = tracker.update(_det([[100.0, 100.0, 120.0, 120.0]], [0.90], [2]), frame_id=2, ts_ms=133)
    assert len(t_conf) == 1 and t_conf[0].local_id == 1
    # Miss frame 3 -> LOST (time_since_update=1)
    assert tracker.update(_empty_det(), frame_id=3, ts_ms=166) == ([], [])
    # Low-conf det on exact box on frame 4 -> LOST must NOT recover (time_since_update=2)
    assert tracker.update(
        _det([[100.0, 100.0, 120.0, 120.0]], [0.30], [2]), frame_id=4, ts_ms=200
    ) == ([], [])
    # High-conf det shifted dx=24 px on frame 5 -> Stage 2 (beta2=0.85) rescues LOST track!
    recovered, closed_rec = tracker.update(
        _det([[124.0, 100.0, 144.0, 120.0]], [0.88], [2]), frame_id=5, ts_ms=233
    )
    assert closed_rec == []
    assert len(recovered) == 1
    assert recovered[0].local_id == 1
    assert recovered[0].conf == pytest.approx(0.88)

    # C. TENTATIVE drops on 1 missed frame with NO ClosedTrackEvent, and Stage 4 consumes matched dets.
    tracker_tent = ImprovedSCTTracker(minimum_consecutive_frames=3, lost_track_buffer=4)
    # Frame 1 & 2: build TENTATIVE hits=2.
    tracker_tent.update(_det([[50.0, 50.0, 90.0, 90.0]], [0.85], [0]), frame_id=1, ts_ms=33)
    tracker_tent.update(_det([[50.0, 50.0, 90.0, 90.0]], [0.85], [0]), frame_id=2, ts_ms=66)
    assert tracker_tent.pending_track_count == 1
    assert tracker_tent.alive_track_count == 0
    # Miss frame 3 -> TENTATIVE dropped immediately with NO ClosedTrackEvent.
    a_miss, c_miss = tracker_tent.update(_empty_det(), frame_id=3, ts_ms=99)
    assert a_miss == []
    assert c_miss == []
    assert tracker_tent.pending_track_count == 0
    assert tracker_tent.alive_track_count == 0
    assert tracker_tent.flush_closed() == []

    # Verify Stage 4 consumes matched det so no duplicate track spawns and confirms on frame 3.
    tracker_tent.reset()
    tracker_tent.update(_det([[50.0, 50.0, 90.0, 90.0]], [0.85], [0]), frame_id=1, ts_ms=33)
    tracker_tent.update(_det([[50.0, 50.0, 90.0, 90.0]], [0.85], [0]), frame_id=2, ts_ms=66)
    assert tracker_tent.pending_track_count == 1
    assert tracker_tent.alive_track_count == 0
    a_conf3, c_conf3 = tracker_tent.update(
        _det([[50.0, 50.0, 90.0, 90.0]], [0.85], [0]), frame_id=3, ts_ms=99
    )
    assert c_conf3 == []
    assert len(a_conf3) == 1 and a_conf3[0].local_id == 1
    assert tracker_tent.pending_track_count == 0
    assert tracker_tent.alive_track_count == 1

    # D. Confirmation-frame start_ts_ms / total_frames parity with VanillaByteTrackAdapter.
    bt = VanillaByteTrackAdapter(lost_track_buffer=60, frame_rate=30.0, minimum_consecutive_frames=3)
    imp = ImprovedSCTTracker(lost_track_buffer=60, frame_rate=30.0, minimum_consecutive_frames=3)
    for f in range(1, 5):
        frame_det = _det([[100.0, 200.0, 140.0, 260.0]], [0.90], [2])
        bt_tracks, bt_closed = bt.update(frame_det, frame_id=f, ts_ms=f * 33)
        imp_tracks, imp_closed = imp.update(frame_det, frame_id=f, ts_ms=f * 33)
        assert bt_closed == [] and imp_closed == []
        if f < 3:
            assert bt_tracks == [] and imp_tracks == []
        else:
            assert len(bt_tracks) == 1 and len(imp_tracks) == 1
            assert bt_tracks[0].local_id == imp_tracks[0].local_id == 1
    assert bt.flush_closed() == imp.flush_closed() == [
        ClosedTrackEvent(local_id=1, start_ts_ms=99, end_ts_ms=132, total_frames=2)
    ]

    # E. LOST expires strictly after > lost_track_buffer with end_ts_ms held at last real match.
    exp_trk = ImprovedSCTTracker(lost_track_buffer=3, minimum_consecutive_frames=3)
    for f, ts in ((1, 100), (2, 133), (3, 166)):
        tracks, closed = exp_trk.update(_det([[10.0, 10.0, 50.0, 50.0]], [0.9], [2]), frame_id=f, ts_ms=ts)
        assert closed == []
    assert len(tracks) == 1 and tracks[0].local_id == 1
    # Missed frames 1, 2, 3 survive (time_since_update <= 3).
    for f, ts in ((4, 200), (5, 233), (6, 266)):
        m_tracks, m_closed = exp_trk.update(_empty_det(), frame_id=f, ts_ms=ts)
        assert m_tracks == []
        assert m_closed == []
        assert exp_trk.alive_track_count == 1
    # Missed frame 4 (time_since_update = 4 > 3) -> expires with end_ts_ms=166 (last real match).
    m_tracks4, m_closed4 = exp_trk.update(_empty_det(), frame_id=7, ts_ms=300)
    assert m_tracks4 == []
    assert exp_trk.alive_track_count == 0
    assert m_closed4 == [ClosedTrackEvent(local_id=1, start_ts_ms=166, end_ts_ms=166, total_frames=1)]


def test_atomic_validation_degenerate_skip_and_kalman_output_contract() -> None:
    from tracking.sct.cmc import SparseOpticalFlowCMC
    from tracking.sct.improved_tracker import ImprovedSCTTracker
    from tracking.sct.kalman import ScaleProportionalKalman

    class _SpyCMC(SparseOpticalFlowCMC):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def estimate(
            self,
            frame_bgr: np.ndarray,
            dets_xyxy: np.ndarray | None = None,
            *,
            frame_id: int | None = None,
            ts_ms: int | None = None,
        ) -> np.ndarray:
            self.calls += 1
            return super().estimate(frame_bgr, dets_xyxy, frame_id=frame_id, ts_ms=ts_ms)

    spy_cmc = _SpyCMC()
    tracker = ImprovedSCTTracker(
        minimum_consecutive_frames=1,
        lost_track_buffer=5,
        use_cmc=True,
        cmc=spy_cmc,
        occlusion_iou_threshold=0.30,
    )
    frame_img = np.zeros((64, 64, 3), dtype=np.uint8)

    # Frame 1: confirm track 1 atomically.
    t1, _ = tracker.update(
        _det([[100.0, 100.0, 140.0, 140.0]], [0.9], [2]),
        frame_id=1,
        ts_ms=33,
        frame_bgr=frame_img,
    )
    assert len(t1) == 1 and spy_cmc.calls == 1

    # Invalid inputs must raise ValueError BEFORE touching CMC (spy_cmc.calls stays 1) or track state!
    invalid_cases: list[tuple[Detection, int, np.ndarray | None]] = [
        # Mismatched lengths
        (
            Detection(
                xyxy=np.array([[100.0, 100.0, 140.0, 140.0]], np.float32),
                conf=np.array([0.9, 0.8], np.float32),
                cls_id=np.array([2], np.int32),
            ),
            66,
            None,
        ),
        # Empty non-(0, 4) xyxy
        (
            Detection(
                xyxy=np.zeros((0, 5), np.float32),
                conf=np.zeros((0,), np.float32),
                cls_id=np.zeros((0,), np.int32),
            ),
            66,
            None,
        ),
        # 1D empty xyxy
        (
            Detection(
                xyxy=np.zeros((0,), np.float32),
                conf=np.zeros((0,), np.float32),
                cls_id=np.zeros((0,), np.int32),
            ),
            66,
            None,
        ),
        # Non-1D conf
        (
            Detection(
                xyxy=np.array([[100.0, 100.0, 140.0, 140.0]], np.float32),
                conf=np.array([[0.9]], np.float32),
                cls_id=np.array([2], np.int32),
            ),
            66,
            None,
        ),
        # Non-finite xyxy
        (_det([[100.0, np.nan, 140.0, 140.0]], [0.9], [2]), 66, None),
        # Non-finite conf
        (_det([[100.0, 100.0, 140.0, 140.0]], [np.inf], [2]), 66, None),
        # Non-finite cls_id
        (_det([[100.0, 100.0, 140.0, 140.0]], [0.9], [np.nan], cls_dtype=np.float32), 66, None),
        # Negative ts_ms
        (_empty_det(), -1, None),
        # Invalid warp_matrix: bad shape
        (_empty_det(), 66, np.eye(3, dtype=np.float32)),
        # Invalid warp_matrix: non-finite
        (_empty_det(), 66, np.array([[1.0, 0.0, np.nan], [0.0, 1.0, 0.0]], dtype=np.float32)),
        # Invalid warp_matrix: singular det <= 1e-6
        (_empty_det(), 66, np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)),
        # Invalid warp_matrix: reflection det < 0
        (_empty_det(), 66, np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)),
    ]
    for bad_det, bad_ts, bad_warp in invalid_cases:
        with pytest.raises(ValueError):
            tracker.update(
                bad_det,
                frame_id=2,
                ts_ms=bad_ts,
                frame_bgr=frame_img,
                warp_matrix=bad_warp,
            )
        assert spy_cmc.calls == 1
        assert tracker.alive_track_count == 1
        assert tracker.pending_track_count == 0

    # Valid frame 2 with explicit identity warp must NOT call spy_cmc.estimate() and keeps track 1 intact.
    t2, _ = tracker.update(
        _det([[105.0, 100.0, 145.0, 140.0]], [0.9], [2]),
        frame_id=2,
        ts_ms=66,
        frame_bgr=frame_img,
        warp_matrix=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    )
    assert spy_cmc.calls == 1
    assert tracker.last_cmc_fallback_reason is None
    assert len(t2) == 1 and t2[0].local_id == 1

    # Degenerate w <= 0 / h <= 0 and unknown cls_id silently skipped (CV_TRACK_002); conf clamped to [0, 1].
    tracker_deg = ImprovedSCTTracker(minimum_consecutive_frames=1, lost_track_buffer=5)
    deg_det = _det(
        [
            [10.0, 10.0, 10.0, 40.0],  # zero width
            [10.0, 10.0, 40.0, 10.0],  # zero height
            [40.0, 10.0, 10.0, 40.0],  # negative width
            [10.0, 40.0, 40.0, 10.0],  # negative height
            [10.0, 10.0, 40.0, 40.0],  # unknown cls_id -1
            [10.0, 10.0, 40.0, 40.0],  # unknown cls_id 99
            [10.0, 10.0, 40.0, 40.0],  # fractional cls_id 2.5
            [200.0, 200.0, 240.0, 240.0],  # valid car with conf > 1.0
        ],
        [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 1.4],
        [2, 2, 2, 2, -1, 99, 2.5, 2],
        cls_dtype=np.float32,
    )
    deg_tracks, deg_closed = tracker_deg.update(deg_det, frame_id=1, ts_ms=33)
    assert deg_closed == []
    assert len(deg_tracks) == 1
    assert deg_tracks[0].cls_id == 2
    assert deg_tracks[0].cls_name == CANONICAL_ID_TO_NAME[2]
    assert deg_tracks[0].conf == pytest.approx(1.0)
    assert 0.0 <= deg_tracks[0].conf <= 1.0

    # Kalman posterior output contract: (xc - w/2, yc - h/2, w, h) & foot_xy = (xc, yc + h/2).
    kf = ScaleProportionalKalman()
    trk_kf = ImprovedSCTTracker(minimum_consecutive_frames=1, use_nsa_kalman=True)
    mean, cov = kf.initiate(np.array([120.0, 120.0, 40.0, 40.0], dtype=np.float64))
    trk_kf.update(_det([[100.0, 100.0, 140.0, 140.0]], [0.85], [2]), frame_id=1, ts_ms=33)

    mean, cov = kf.predict(mean, cov, is_lost=False)
    mean, cov = kf.update(mean, cov, np.array([130.0, 120.0, 40.0, 40.0], dtype=np.float64), conf=0.85)
    t_kf2, _ = trk_kf.update(_det([[110.0, 100.0, 150.0, 140.0]], [0.85], [2]), frame_id=2, ts_ms=66)

    mean, cov = kf.predict(mean, cov, is_lost=False)
    mean, cov = kf.update(mean, cov, np.array([136.0, 120.0, 40.0, 40.0], dtype=np.float64), conf=0.25)
    t_kf3, _ = trk_kf.update(_det([[116.0, 100.0, 156.0, 140.0]], [0.25], [2]), frame_id=3, ts_ms=99)

    expected_bbox, expected_foot = ScaleProportionalKalman.mean_to_bbox_xywh_and_foot(mean)
    assert len(t_kf2) == 1 and len(t_kf3) == 1
    assert t_kf3[0].bbox_xywh == pytest.approx(expected_bbox, abs=1e-6)
    assert t_kf3[0].foot_xy == pytest.approx(expected_foot, abs=1e-6)
    # Posterior x differs from raw detection x=116.0 due to Kalman velocity prior + NSA weighting.
    assert t_kf3[0].bbox_xywh[0] != pytest.approx(116.0, abs=1e-2)

    # is_occluded uses standard beta=0.0 IoU across ALL emitted classes (not beta1=0.50).
    occ_trk = ImprovedSCTTracker(
        minimum_consecutive_frames=1,
        cbiou_beta1=0.50,
        occlusion_iou_threshold=0.30,
    )
    # Two 20x20 boxes separated by 2 px: standard IoU = 0.0, BIoU@0.50 = (8*30)/(1800-240) = 0.1538.
    # Better: two 20x20 boxes overlapping by 6 px -> IoU = 120 / (800 - 120) = 120 / 680 = 0.176 <= 0.30,
    # whereas BIoU@0.50 = (16*30) / (1800 - 480) = 480 / 1320 = 0.3636 > 0.30!
    # At beta=0.0, is_occluded MUST be False!
    non_occ, _ = occ_trk.update(
        _det([[0.0, 0.0, 20.0, 20.0], [14.0, 0.0, 34.0, 20.0]], [0.9, 0.9], [0, 2]),
        frame_id=1,
        ts_ms=33,
    )
    assert len(non_occ) == 2
    assert all(tr.is_occluded is False for tr in non_occ)

    # Overlapping > 0.30 at beta=0.0 across different classes -> both True!
    occ_trk.reset()
    is_occ, _ = occ_trk.update(
        _det([[0.0, 0.0, 20.0, 20.0], [5.0, 0.0, 25.0, 20.0]], [0.9, 0.9], [0, 2]),
        frame_id=1,
        ts_ms=33,
    )
    assert len(is_occ) == 2
    assert all(tr.is_occluded is True for tr in is_occ)

    # flush_closed() excludes TENTATIVE, includes TRACKED + LOST sorted by local_id, resets CMC,
    # and preserves _next_local_id; reset() resets _next_local_id = 1 and CMC.
    class _ResetSpyCMC(SparseOpticalFlowCMC):
        def __init__(self) -> None:
            super().__init__()
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1
            super().reset()

    cmc_spy = _ResetSpyCMC()
    fl_trk = ImprovedSCTTracker(
        minimum_consecutive_frames=2,
        lost_track_buffer=5,
        use_cmc=True,
        cmc=cmc_spy,
    )
    # Frame 1 & 2: confirm track 1 (cls 2); start cls 0 on frame 2 & confirm track 2 on frame 3.
    fl_trk.update(
        _det([[10.0, 10.0, 50.0, 50.0]], [0.9], [2]),
        frame_id=1,
        ts_ms=33,
    )
    t_f2, _ = fl_trk.update(
        _det([[10.0, 10.0, 50.0, 50.0], [200.0, 200.0, 240.0, 240.0]], [0.9, 0.9], [2, 0]),
        frame_id=2,
        ts_ms=66,
    )
    assert [t.local_id for t in t_f2] == [1]
    t_f3, _ = fl_trk.update(
        _det([[10.0, 10.0, 50.0, 50.0], [200.0, 200.0, 240.0, 240.0]], [0.9, 0.9], [2, 0]),
        frame_id=3,
        ts_ms=99,
    )
    assert [t.local_id for t in t_f3] == [2, 1]

    # Frame 4: keep track 2 (cls 0) TRACKED, let track 1 (cls 2) go LOST, spawn 1 TENTATIVE (cls 3).
    t_f4, _ = fl_trk.update(
        _det([[200.0, 200.0, 240.0, 240.0], [400.0, 400.0, 440.0, 440.0]], [0.9, 0.9], [0, 3]),
        frame_id=4,
        ts_ms=132,
    )
    assert [t.local_id for t in t_f4] == [2]  # Track 1 is LOST (not emitted), Track 3 is TENTATIVE
    assert fl_trk.alive_track_count == 2
    assert fl_trk.pending_track_count == 1

    flushed = fl_trk.flush_closed()
    assert cmc_spy.reset_calls == 1
    assert fl_trk.alive_track_count == 0
    assert fl_trk.pending_track_count == 0
    # Sorted ascending by local_id ([1, 2]) even though CANONICAL_ID_TO_NAME visits cls 0 (id=2) first.
    assert flushed == [
        ClosedTrackEvent(local_id=1, start_ts_ms=66, end_ts_ms=99, total_frames=2),
        ClosedTrackEvent(local_id=2, start_ts_ms=99, end_ts_ms=132, total_frames=2),
    ]
    assert fl_trk.flush_closed() == []

    # After flush_closed(), next confirmed track continues local_id from 3.
    fl_trk.update(_det([[10.0, 10.0, 50.0, 50.0]], [0.9], [2]), frame_id=5, ts_ms=165)
    t_after_flush, _ = fl_trk.update(_det([[10.0, 10.0, 50.0, 50.0]], [0.9], [2]), frame_id=6, ts_ms=198)
    assert len(t_after_flush) == 1 and t_after_flush[0].local_id == 3

    # reset() clears tracks, resets CMC, and restarts local_id at 1.
    fl_trk.reset()
    assert cmc_spy.reset_calls >= 2
    assert fl_trk.alive_track_count == 0
    assert fl_trk.pending_track_count == 0
    fl_trk.update(_det([[10.0, 10.0, 50.0, 50.0]], [0.9], [2]), frame_id=1, ts_ms=33)
    t_after_reset, _ = fl_trk.update(_det([[10.0, 10.0, 50.0, 50.0]], [0.9], [2]), frame_id=2, ts_ms=66)
    assert len(t_after_reset) == 1 and t_after_reset[0].local_id == 1


def test_fps_invariant_buffer_and_factory_validation() -> None:
    from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter
    from tracking.sct.factory import create_tracker
    from tracking.sct.improved_tracker import ImprovedSCTTracker

    # 1. FPS-invariant buffer_seconds=2.0 -> 60 frames at 30 FPS, 30 frames at 15 FPS, min 5.
    trk_30 = ImprovedSCTTracker(buffer_seconds=2.0, frame_rate=30.0, minimum_consecutive_frames=1)
    trk_15 = ImprovedSCTTracker(buffer_seconds=2.0, frame_rate=15.0, minimum_consecutive_frames=1)
    trk_low = ImprovedSCTTracker(buffer_seconds=0.5, frame_rate=4.0, minimum_consecutive_frames=1)
    trk_default = ImprovedSCTTracker(frame_rate=30.0)
    assert trk_30.lost_track_buffer == 60
    assert trk_15.lost_track_buffer == 30
    assert trk_low.lost_track_buffer == 5
    assert trk_default.lost_track_buffer == 60

    box = _det([[100.0, 100.0, 140.0, 140.0]], [0.9], [2])
    trk_30.update(box, frame_id=1, ts_ms=33)
    for step in range(1, 61):
        _, closed = trk_30.update(_empty_det(), frame_id=1 + step, ts_ms=(1 + step) * 33)
        assert closed == []
        assert trk_30.alive_track_count == 1
    _, closed_30_exp = trk_30.update(_empty_det(), frame_id=62, ts_ms=62 * 33)
    assert len(closed_30_exp) == 1 and trk_30.alive_track_count == 0

    trk_15.update(box, frame_id=1, ts_ms=66)
    for step in range(1, 31):
        _, closed = trk_15.update(_empty_det(), frame_id=1 + step, ts_ms=(1 + step) * 66)
        assert closed == []
        assert trk_15.alive_track_count == 1
    _, closed_15_exp = trk_15.update(_empty_det(), frame_id=32, ts_ms=32 * 66)
    assert len(closed_15_exp) == 1 and trk_15.alive_track_count == 0

    # Extreme finite buffer_seconds * frame_rate product overflowing float -> ValueError (not OverflowError).
    with pytest.raises(ValueError):
        ImprovedSCTTracker(buffer_seconds=1e300, frame_rate=1e20)

    # 2. create_tracker() constructs VanillaByteTrackAdapter & ImprovedSCTTracker (+ aliases) cleanly.
    bt = create_tracker(None, fps=30.0)
    assert isinstance(bt, VanillaByteTrackAdapter)
    assert bt.requires_frame_bgr is False
    assert bt.last_cmc_fallback_reason is None
    assert bt.alive_track_count == 0
    assert bt.pending_track_count == 0

    # Verify VanillaByteTrackAdapter pending_track_count and alive_track_count across lifecycle.
    bt_cfg = create_tracker(
        {
            "type": "bytetrack",
            "lost_track_buffer": 2,
            "minimum_consecutive_frames": 3,
            "frame_rate": 30.0,
        },
        fps=30.0,
    )
    assert isinstance(bt_cfg, VanillaByteTrackAdapter)
    bt_cfg.update(box, frame_id=1, ts_ms=33, frame_bgr=np.zeros((4, 4, 3), np.uint8), warp_matrix=np.eye(2, 3, dtype=np.float32))
    assert bt_cfg.pending_track_count == 1
    assert bt_cfg.alive_track_count == 0
    bt_cfg.update(box, frame_id=2, ts_ms=66)
    assert bt_cfg.pending_track_count == 1
    assert bt_cfg.alive_track_count == 0
    bt_cfg.update(box, frame_id=3, ts_ms=99)
    assert bt_cfg.pending_track_count == 0
    assert bt_cfg.alive_track_count == 1
    # Missed frames 1 & 2 survive in LOST state; still alive_track_count == 1.
    bt_cfg.update(_empty_det(), frame_id=4, ts_ms=132)
    assert bt_cfg.pending_track_count == 0
    assert bt_cfg.alive_track_count == 1
    bt_cfg.update(_empty_det(), frame_id=5, ts_ms=165)
    assert bt_cfg.alive_track_count == 1
    _, bt_closed = bt_cfg.update(_empty_det(), frame_id=6, ts_ms=198)
    assert len(bt_closed) == 1
    assert bt_cfg.alive_track_count == 0

    # Improved aliases & CMC config propagation.
    for alias in ("improved", "cbiou", "nsa_kalman"):
        inst = create_tracker({"type": alias, "buffer_seconds": 2.0}, fps=15.0)
        assert isinstance(inst, ImprovedSCTTracker)
        assert inst.lost_track_buffer == 30
        assert inst.requires_frame_bgr is False

    inst_cmc = create_tracker(
        {
            "type": "improved",
            "use_cmc": True,
            "frame_rate": 30.0,
            "cmc": {"downscale": 3, "min_inliers": 6},
        },
        fps=30.0,
    )
    assert isinstance(inst_cmc, ImprovedSCTTracker)
    assert inst_cmc.requires_frame_bgr is True

    # 3. frame_rate == fps mismatch rejected.
    with pytest.raises(ValueError):
        create_tracker({"type": "improved", "frame_rate": 15.0}, fps=30.0)
    with pytest.raises(ValueError):
        create_tracker({"type": "bytetrack", "frame_rate": 15.0}, fps=30.0)

    # 4. Unknown type, typo keys, cross-type keys, nested unknown CMC keys (even with use_cmc=False),
    # and simultaneous buffer_seconds + lost_track_buffer rejected.
    bad_value_configs: list[tuple[dict[str, Any], float]] = [
        ({"type": "botsort"}, 30.0),
        ({"type": "bytetrack", "buffer_seconds": 2.0}, 30.0),
        ({"type": "bytetrack", "unknown_key": 1}, 30.0),
        ({"type": "improved", "minimum_iou_threshold": 0.20}, 30.0),
        ({"type": "improved", "cbiou_bta1": 0.50}, 30.0),
        ({"type": "improved", "buffer_seconds": 2.0, "lost_track_buffer": 60}, 30.0),
        ({"type": "improved", "use_cmc": False, "cmc": {"bad_cmc_key": 1}}, 30.0),
        # Numeric bounds
        ({"type": "improved"}, 0.0),
        ({"type": "improved"}, -15.0),
        ({"type": "improved"}, float("nan")),
        ({"type": "improved", "buffer_seconds": 0.0}, 30.0),
        ({"type": "improved", "lost_track_buffer": -1}, 30.0),
        ({"type": "improved", "conf_low": -0.01}, 30.0),
        ({"type": "improved", "conf_low": 0.60, "high_conf_det_threshold": 0.55}, 30.0),
        ({"type": "improved", "high_conf_det_threshold": 0.70, "track_activation_threshold": 0.60}, 30.0),
        ({"type": "improved", "track_activation_threshold": 1.1}, 30.0),
        ({"type": "improved", "minimum_consecutive_frames": 0}, 30.0),
        ({"type": "improved", "cbiou_beta1": -0.1}, 30.0),
        ({"type": "improved", "cbiou_beta2": float("inf")}, 30.0),
        ({"type": "improved", "size_ratio_max": 0.5}, 30.0),
        ({"type": "improved", "stage1_iou_threshold": 0.0}, 30.0),
        ({"type": "improved", "stage2_iou_threshold": 1.1}, 30.0),
        ({"type": "improved", "stage3_iou_threshold": -0.2}, 30.0),
        ({"type": "improved", "tentative_iou_threshold": 0.0}, 30.0),
        ({"type": "improved", "occlusion_iou_threshold": -0.1}, 30.0),
        ({"type": "improved", "occlusion_iou_threshold": 1.2}, 30.0),
        ({"type": "improved", "nsa_alpha_min": 0.0}, 30.0),
        ({"type": "improved", "nsa_alpha_min": 2.0, "nsa_alpha_max": 1.0}, 30.0),
        ({"type": "improved", "coasting_velocity_damping": 0.0}, 30.0),
        ({"type": "improved", "coasting_velocity_damping": 1.5}, 30.0),
        ({"type": "bytetrack", "lost_track_buffer": -1}, 30.0),
        ({"type": "bytetrack", "minimum_iou_threshold": 0.0}, 30.0),
        ({"type": "bytetrack", "minimum_consecutive_frames": 0}, 30.0),
    ]
    for bad_cfg, bad_fps in bad_value_configs:
        with pytest.raises(ValueError):
            create_tracker(bad_cfg, fps=bad_fps)

    # Boolean / type rejections
    bad_type_configs: list[tuple[Any, float]] = [
        ("invalid_mapping", 30.0),
        ({"type": 123}, 30.0),
        ({"type": "improved"}, True),
        ({"type": "improved", "use_cmc": "yes"}, 30.0),
        ({"type": "improved", "use_nsa_kalman": 1}, 30.0),
        ({"type": "improved", "minimum_consecutive_frames": True}, 30.0),
        ({"type": "improved", "buffer_seconds": True}, 30.0),
        ({"type": "bytetrack", "lost_track_buffer": False}, 30.0),
    ]
    for bad_cfg, bad_fps in bad_type_configs:
        with pytest.raises(TypeError):
            create_tracker(bad_cfg, fps=bad_fps)


def test_improved_tracker_cmc_warps_all_states_cascade_isolation_and_bool_rejection() -> None:
    import cv2

    from tracking.sct.base import BaseTracker
    from tracking.sct.improved_tracker import ImprovedSCTTracker

    # 1. Direct 3-arg BaseTracker subclass honors defaults and 3-arg update contract.
    class _DirectThreeArgTracker(BaseTracker):
        def update(self, detections: Detection, frame_id: int, ts_ms: int):
            return [], []

        def flush_closed(self):
            return []

        def reset(self) -> None:
            return None

    direct_sub = _DirectThreeArgTracker()
    assert isinstance(direct_sub, BaseTracker)
    assert direct_sub.requires_frame_bgr is False
    assert direct_sub.alive_track_count == 0
    assert direct_sub.pending_track_count == 0
    assert direct_sub.last_cmc_fallback_reason is None
    assert direct_sub.update(_empty_det(), 1, 0) == ([], [])

    # 2. Non-identity explicit warp_matrix & online use_cmc=True textured-frame warps
    # move TRACKED, LOST, and TENTATIVE tracks coherently across a (dx=18, dy=-10) camera pan.
    def _run_three_state_warp_scenario(*, use_online_cmc: bool) -> None:
        trk = ImprovedSCTTracker(
            minimum_consecutive_frames=2,
            lost_track_buffer=4,
            cbiou_beta1=0.0,
            cbiou_beta2=0.0,
            stage1_iou_threshold=0.50,
            stage2_iou_threshold=0.50,
            tentative_iou_threshold=0.50,
            use_cmc=use_online_cmc,
            cmc={"downscale": 1, "min_inliers": 6, "mask_margin_px": 4} if use_online_cmc else None,
        )
        rng = np.random.default_rng(1234)
        coarse = rng.integers(30, 190, size=(45, 60, 3), dtype=np.uint8)
        canvas = cv2.resize(coarse, (480, 360), interpolation=cv2.INTER_CUBIC)
        canvas = cv2.GaussianBlur(canvas, (5, 5), 1.0)
        for _ in range(120):
            xx = int(rng.integers(8, 450))
            yy = int(rng.integers(8, 330))
            sw = int(rng.integers(8, 24))
            sh = int(rng.integers(8, 24))
            color = tuple(int(c) for c in rng.integers(15, 245, size=3))
            cv2.rectangle(canvas, (xx, yy), (xx + sw, yy + sh), color, -1)
            cv2.rectangle(canvas, (xx, yy), (xx + sw, yy + sh), (20, 20, 20), 1)

        ox, oy = 40, 40
        f_static = canvas[oy : oy + 240, ox : ox + 360].copy()
        dx_pan, dy_pan = 12, -8
        f_panned = canvas[oy - dy_pan : oy - dy_pan + 240, ox - dx_pan : ox - dx_pan + 360].copy()
        id_warp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        pan_warp = np.array([[1.0, 0.0, float(dx_pan)], [0.0, 1.0, float(dy_pan)]], dtype=np.float32)

        def _step(det: Detection, fid: int, ts: int, *, panned: bool = False) -> list[Any]:
            if use_online_cmc:
                img = f_panned if panned else f_static
                active, _ = trk.update(det, frame_id=fid, ts_ms=ts, frame_bgr=img)
                assert trk.last_cmc_fallback_reason is None
                return active
            active, _ = trk.update(
                det, frame_id=fid, ts_ms=ts, warp_matrix=pan_warp if panned else id_warp
            )
            return active

        # Frames 1-2: confirm cls 0 (id=1) at [100, 100] and cls 2 (id=2) at [200, 100].
        _step(_det([[100.0, 100.0, 120.0, 120.0], [200.0, 100.0, 220.0, 120.0]], [0.9, 0.9], [0, 2]), 1, 33)
        a2 = _step(_det([[100.0, 100.0, 120.0, 120.0], [200.0, 100.0, 220.0, 120.0]], [0.9, 0.9], [0, 2]), 2, 66)
        assert sorted(t.local_id for t in a2) == [1, 2]

        # Frame 3: keep id=1 (cls 0) TRACKED, drop id=2 (cls 2) -> LOST, spawn cls 3 TENTATIVE at [280, 100].
        a3 = _step(_det([[100.0, 100.0, 120.0, 120.0], [280.0, 100.0, 300.0, 120.0]], [0.9, 0.9], [0, 3]), 3, 99)
        assert [t.local_id for t in a3] == [1]
        assert trk.alive_track_count == 2
        assert trk.pending_track_count == 1

        # Frame 4: camera pans (+18, -10); boxes move by (+18, -10) -> all 3 lifecycle states match!
        a4 = _step(
            _det(
                [
                    [100.0 + dx_pan, 100.0 + dy_pan, 120.0 + dx_pan, 120.0 + dy_pan],
                    [200.0 + dx_pan, 100.0 + dy_pan, 220.0 + dx_pan, 120.0 + dy_pan],
                    [280.0 + dx_pan, 100.0 + dy_pan, 300.0 + dx_pan, 120.0 + dy_pan],
                ],
                [0.9, 0.9, 0.9],
                [0, 2, 3],
            ),
            4,
            132,
            panned=True,
        )
        assert sorted(t.local_id for t in a4) == [1, 2, 3]
        assert trk.alive_track_count == 3
        assert trk.pending_track_count == 0

    _run_three_state_warp_scenario(use_online_cmc=False)
    _run_three_state_warp_scenario(use_online_cmc=True)

    # 3. Stage 3 low_dets active rescue keeps TRACKED track alive with low-conf detection.
    trk_s3 = ImprovedSCTTracker(
        conf_low=0.15,
        high_conf_det_threshold=0.55,
        track_activation_threshold=0.55,
        minimum_consecutive_frames=1,
    )
    a_s3_1, _ = trk_s3.update(_det([[100.0, 100.0, 120.0, 120.0]], [0.90], [2]), frame_id=1, ts_ms=33)
    assert [t.local_id for t in a_s3_1] == [1]
    a_s3_2, _ = trk_s3.update(_det([[100.0, 100.0, 120.0, 120.0]], [0.30], [2]), frame_id=2, ts_ms=66)
    assert len(a_s3_2) == 1
    assert a_s3_2[0].local_id == 1
    assert a_s3_2[0].conf == pytest.approx(0.30)

    # 4. Asymmetric high_conf_det_threshold < track_activation_threshold:
    # mid-conf det (0.50) cannot spawn new track (<0.65), yet rescues LOST track (>=0.40).
    trk_asym = ImprovedSCTTracker(
        conf_low=0.15,
        high_conf_det_threshold=0.40,
        track_activation_threshold=0.65,
        minimum_consecutive_frames=1,
        lost_track_buffer=3,
    )
    assert trk_asym.update(_det([[50.0, 50.0, 90.0, 90.0]], [0.50], [2]), 1, 33) == ([], [])
    assert trk_asym.alive_track_count == 0 and trk_asym.pending_track_count == 0
    a_asym, _ = trk_asym.update(_det([[50.0, 50.0, 90.0, 90.0]], [0.75], [2]), 2, 66)
    assert [t.local_id for t in a_asym] == [1]
    assert trk_asym.update(_empty_det(), 3, 99) == ([], [])
    a_rescued, _ = trk_asym.update(_det([[50.0, 50.0, 90.0, 90.0]], [0.50], [2]), 4, 132)
    assert len(a_rescued) == 1 and a_rescued[0].local_id == 1 and a_rescued[0].conf == pytest.approx(0.50)

    # 5. minimum_consecutive_frames=1 immediately confirms on frame 1; cross-class isolation blocks match.
    trk_cls = ImprovedSCTTracker(minimum_consecutive_frames=1, lost_track_buffer=3)
    a_car, _ = trk_cls.update(_det([[100.0, 100.0, 140.0, 140.0]], [0.9], [2]), frame_id=1, ts_ms=33)
    assert len(a_car) == 1 and a_car[0].local_id == 1 and a_car[0].cls_id == 2
    assert trk_cls.pending_track_count == 0 and trk_cls.alive_track_count == 1
    # Exact same box with cls 0 (person) must NOT match cls 2 (car).
    a_person, _ = trk_cls.update(_det([[100.0, 100.0, 140.0, 140.0]], [0.9], [0]), frame_id=2, ts_ms=66)
    assert len(a_person) == 1 and a_person[0].local_id == 2 and a_person[0].cls_id == 0
    assert trk_cls.alive_track_count == 2  # car (LOST) + person (TRACKED)

    # 6. use_cmc=True with empty frame sets last_cmc_fallback_reason == "empty_frame".
    trk_empty = ImprovedSCTTracker(use_cmc=True)
    trk_empty.update(
        _empty_det(),
        frame_id=1,
        ts_ms=33,
        frame_bgr=np.zeros((0, 0, 3), dtype=np.uint8),
    )
    assert trk_empty.last_cmc_fallback_reason == "empty_frame"

    # 7. Mixed Python sequence & object-array boolean rejection in Detection and warp_matrix.
    for bad_det in (
        Detection(
            xyxy=[[10.0, 20.0, True, 40.0]],  # type: ignore[arg-type]
            conf=np.array([0.9], dtype=np.float32),
            cls_id=np.array([2], dtype=np.int32),
        ),
        Detection(
            xyxy=np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32),
            conf=[True],  # type: ignore[arg-type]
            cls_id=np.array([2], dtype=np.int32),
        ),
        Detection(
            xyxy=np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32),
            conf=np.array([0.9], dtype=np.float32),
            cls_id=[True],  # type: ignore[arg-type]
        ),
        Detection(
            xyxy=np.array([[10.0, 20.0, False, 40.0]], dtype=object),
            conf=np.array([0.9], dtype=np.float32),
            cls_id=np.array([2], dtype=np.int32),
        ),
    ):
        with pytest.raises(TypeError):
            trk_cls.update(bad_det, frame_id=3, ts_ms=99)

    with pytest.raises(TypeError):
        trk_cls.update(
            _empty_det(),
            frame_id=3,
            ts_ms=99,
            warp_matrix=[[1.0, 0.0, True], [0.0, 1.0, 0.0]],  # type: ignore[arg-type]
        )
