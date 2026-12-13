"""Parity, validation, backend resolution, and AST purity tests for Rust PyO3 SCT via cv_edge_sdk_rs."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tracking.sct.factory import create_tracker
from tracking.sct.improved_tracker import ImprovedSCTTracker
from tracking.types import ClosedTrackEvent, Detection, TrackState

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


def test_improved_tracker_rust_validation_atomic() -> None:
    trk_rust = ImprovedSCTTracker(minimum_consecutive_frames=1, backend="rust")
    active, _ = trk_rust.update(_det([[100.0, 100.0, 140.0, 140.0]], [0.9], [2]), frame_id=1, ts_ms=33)
    assert len(active) == 1
    assert trk_rust.alive_track_count == 1

    with pytest.raises(ValueError):
        ImprovedSCTTracker(conf_low=float("nan"), backend="rust")
    with pytest.raises(TypeError):
        ImprovedSCTTracker(conf_low=True, backend="rust")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        trk_rust.update(
            Detection(
                xyxy=np.array([[10.0, 20.0, False, 40.0]], dtype=object),
                conf=np.array([0.9], dtype=np.float32),
                cls_id=np.array([2], dtype=np.int32),
            ),
            frame_id=2,
            ts_ms=66,
        )
    with pytest.raises(ValueError):
        trk_rust.update(_det([[100.0, np.nan, 140.0, 140.0]], [0.9], [2]), frame_id=2, ts_ms=66)
    assert trk_rust.alive_track_count == 1


def _assert_tracks_parity(
    py_tracks: list[TrackState],
    rs_tracks: list[TrackState],
    *,
    atol: float = 1e-6,
) -> float:
    assert len(rs_tracks) == len(py_tracks)
    py_by_id = {t.local_id: t for t in py_tracks}
    rs_by_id = {t.local_id: t for t in rs_tracks}
    assert set(rs_by_id) == set(py_by_id)

    max_diff = 0.0
    for lid, pt in py_by_id.items():
        rt = rs_by_id[lid]
        assert rt.cls_id == pt.cls_id
        assert rt.cls_name == pt.cls_name
        assert rt.is_occluded == pt.is_occluded
        assert rt.conf == pytest.approx(pt.conf, abs=1e-12)
        for pv, rv in zip(pt.bbox_xywh, rt.bbox_xywh, strict=True):
            diff = abs(pv - rv)
            max_diff = max(max_diff, diff)
            assert diff <= atol
        for pv, rv in zip(pt.foot_xy, rt.foot_xy, strict=True):
            assert abs(pv - rv) <= atol
    return max_diff


def test_improved_tracker_python_vs_rust_multiframe_parity() -> None:
    import cv2

    from tracking.sct.cmc import SparseOpticalFlowCMC

    kwargs: dict[str, Any] = {
        "conf_low": 0.15,
        "high_conf_det_threshold": 0.55,
        "track_activation_threshold": 0.55,
        "minimum_consecutive_frames": 2,
        "lost_track_buffer": 4,
        "cbiou_beta1": 0.50,
        "cbiou_beta2": 0.85,
        "size_ratio_max": 2.5,
        "stage1_iou_threshold": 0.20,
        "stage2_iou_threshold": 0.15,
        "stage3_iou_threshold": 0.20,
        "tentative_iou_threshold": 0.20,
        "occlusion_iou_threshold": 0.30,
        "use_nsa_kalman": True,
        "coasting_velocity_damping": 0.5,
    }
    trk_py = ImprovedSCTTracker(**kwargs, backend="python")
    trk_rs = ImprovedSCTTracker(**kwargs, backend="rust")
    assert type(trk_py) is ImprovedSCTTracker
    assert type(trk_rs) is ImprovedSCTTracker
    assert trk_py.backend == "python"
    assert trk_rs.backend == "rust"

    # Rich multi-class, occlusion, Stage 2/3/4, degenerate skipping, explicit warp, and TTL expiration sequence
    pan_warp = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, -4.0]], dtype=np.float32)
    frames: list[tuple[Detection, np.ndarray | None]] = [
        # f1: car + overlapping person + unknown cls + degenerate box -> TENTATIVE
        (
            _det(
                [
                    [100.0, 100.0, 140.0, 140.0],
                    [105.0, 105.0, 135.0, 155.0],
                    [200.0, 200.0, 200.0, 220.0],  # zero width
                    [300.0, 300.0, 340.0, 340.0],  # unknown class 99
                    [400.0, 400.0, 430.0, 430.0],  # low conf -> cannot spawn
                ],
                [0.92, 0.88, 0.90, 0.95, 0.30],
                [2, 0, 2, 99, 2],
            ),
            None,
        ),
        # f2: confirm car (id=1) & person (id=2), occluded cross-class; spawn truck (cls=3)
        (
            _det(
                [
                    [104.0, 100.0, 144.0, 140.0],
                    [108.0, 105.0, 138.0, 155.0],
                    [260.0, 200.0, 320.0, 250.0],
                ],
                [0.91, 0.87, 0.85],
                [2, 0, 3],
            ),
            None,
        ),
        # f3: explicit warp pan (+8, -4); confirm truck (id=3), low-conf Stage 3 keeps person (id=2)
        (
            _det(
                [
                    [116.0, 96.0, 156.0, 136.0],
                    [119.0, 101.0, 149.0, 151.0],
                    [268.0, 196.0, 328.0, 246.0],
                ],
                [0.89, 0.32, 0.90],
                [2, 0, 3],
            ),
            pan_warp,
        ),
        # f4: person disappears (LOST), car shifts sharply for Stage 2 beta2=0.85, spawn bus (cls=4) tentative
        (
            _det(
                [
                    [138.0, 92.0, 178.0, 132.0],
                    [272.0, 192.0, 332.0, 242.0],
                    [500.0, 100.0, 580.0, 160.0],
                ],
                [0.88, 0.90, 0.80],
                [2, 3, 4],
            ),
            None,
        ),
        # f5: bus dropped silently; person stays LOST (low-conf on person must NOT rescue LOST)
        (
            _det(
                [
                    [146.0, 88.0, 186.0, 128.0],
                    [122.0, 97.0, 152.0, 147.0],
                    [276.0, 188.0, 336.0, 238.0],
                ],
                [0.91, 0.30, 0.92],
                [2, 0, 3],
            ),
            None,
        ),
        # f6: person rescued via Stage 2 high-conf box; car continues
        (
            _det(
                [
                    [154.0, 84.0, 194.0, 124.0],
                    [125.0, 95.0, 155.0, 145.0],
                    [280.0, 184.0, 340.0, 234.0],
                ],
                [0.93, 0.84, 0.89],
                [2, 0, 3],
            ),
            None,
        ),
        # f7-f11: empty frames to force TTL expiration (> lost_track_buffer=4 -> 5th miss expires all 3)
        (_empty_det(), None),
        (_empty_det(), None),
        (_empty_det(), None),
        (_empty_det(), None),
        (_empty_det(), None),
    ]

    max_bbox_diff = 0.0
    closed_all_py: list[ClosedTrackEvent] = []
    closed_all_rs: list[ClosedTrackEvent] = []
    for idx, (det, warp) in enumerate(frames, start=1):
        ts_ms = idx * 33
        py_active, py_closed = trk_py.update(det, frame_id=idx, ts_ms=ts_ms, warp_matrix=warp)
        rs_active, rs_closed = trk_rs.update(det, frame_id=idx, ts_ms=ts_ms, warp_matrix=warp)
        assert trk_rs.alive_track_count == trk_py.alive_track_count
        assert trk_rs.pending_track_count == trk_py.pending_track_count
        max_bbox_diff = max(max_bbox_diff, _assert_tracks_parity(py_active, rs_active))
        assert rs_closed == py_closed
        closed_all_py.extend(py_closed)
        closed_all_rs.extend(rs_closed)

    assert max_bbox_diff <= 1e-6
    assert len(closed_all_rs) == 3
    assert [ev.local_id for ev in closed_all_rs] == [1, 2, 3]
    assert trk_rs.alive_track_count == 0
    assert trk_rs.pending_track_count == 0

    # flush_closed() and reset() parity with online CMC spy (calls == 1 per valid frame)
    class _SpyCMC(SparseOpticalFlowCMC):
        def __init__(self) -> None:
            super().__init__(downscale=1, min_inliers=6, mask_margin_px=4)
            self.calls = 0
            self.reset_calls = 0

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

        def reset(self) -> None:
            self.reset_calls += 1
            super().reset()

    rng = np.random.default_rng(77)
    canvas = cv2.resize(
        rng.integers(30, 190, size=(45, 60, 3), dtype=np.uint8),
        (360, 240),
        interpolation=cv2.INTER_CUBIC,
    )
    for _ in range(80):
        x, y = int(rng.integers(8, 330)), int(rng.integers(8, 210))
        cv2.rectangle(canvas, (x, y), (x + 16, y + 16), (220, 40, 40), -1)

    spy_py = _SpyCMC()
    spy_rs = _SpyCMC()
    cmc_py = ImprovedSCTTracker(
        minimum_consecutive_frames=1, use_cmc=True, cmc=spy_py, backend="python"
    )
    cmc_rs = ImprovedSCTTracker(
        minimum_consecutive_frames=1, use_cmc=True, cmc=spy_rs, backend="rust"
    )

    for fid in (1, 2):
        det_cmc = _det([[100.0, 100.0, 130.0, 130.0]], [0.9], [2])
        a_py, _ = cmc_py.update(det_cmc, frame_id=fid, ts_ms=fid * 33, frame_bgr=canvas)
        a_rs, _ = cmc_rs.update(det_cmc, frame_id=fid, ts_ms=fid * 33, frame_bgr=canvas)
        _assert_tracks_parity(a_py, a_rs)
    assert spy_py.calls == 2
    assert spy_rs.calls == 2
    assert cmc_rs.last_cmc_fallback_reason == cmc_py.last_cmc_fallback_reason

    # Invalid input must NOT call CMC in Rust backend either
    with pytest.raises(ValueError):
        cmc_rs.update(_empty_det(), frame_id=3, ts_ms=-5, frame_bgr=canvas)
    assert spy_rs.calls == 2

    flushed_py = cmc_py.flush_closed()
    flushed_rs = cmc_rs.flush_closed()
    assert flushed_rs == flushed_py
    assert spy_rs.reset_calls == 1
    assert cmc_rs.alive_track_count == 0

    # After flush_closed(), next ID continues from 2; after reset(), restarts at 1
    a_cont_py, _ = cmc_py.update(_det([[50.0, 50.0, 80.0, 80.0]], [0.9], [0]), frame_id=3, ts_ms=99)
    a_cont_rs, _ = cmc_rs.update(_det([[50.0, 50.0, 80.0, 80.0]], [0.9], [0]), frame_id=3, ts_ms=99)
    assert [t.local_id for t in a_cont_rs] == [t.local_id for t in a_cont_py] == [2]

    cmc_py.reset()
    cmc_rs.reset()
    assert spy_rs.reset_calls == 2
    a_rst_py, _ = cmc_py.update(_det([[50.0, 50.0, 80.0, 80.0]], [0.9], [0]), frame_id=1, ts_ms=33)
    a_rst_rs, _ = cmc_rs.update(_det([[50.0, 50.0, 80.0, 80.0]], [0.9], [0]), frame_id=1, ts_ms=33)
    assert [t.local_id for t in a_rst_rs] == [t.local_id for t in a_rst_py] == [1]


def test_backend_auto_resolution_and_missing_rust_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tracking.sct.rust_backend import is_rust_sct_available

    # When wheel is present, auto resolves to rust
    assert is_rust_sct_available() is True
    trk_auto = ImprovedSCTTracker(backend="auto", minimum_consecutive_frames=1)
    assert type(trk_auto) is ImprovedSCTTracker
    assert trk_auto.backend == "rust"

    # Extreme finite buffer_seconds must fail cleanly with ValueError
    for bad_sec in (1e20, float(1 << 53) / 30.0):
        with pytest.raises(ValueError):
            ImprovedSCTTracker(frame_rate=30.0, buffer_seconds=bad_sec, backend="rust")

    # Simulate missing cv_edge_sdk_rs extension
    monkeypatch.setitem(sys.modules, "cv_edge_sdk_rs", None)
    assert is_rust_sct_available() is False

    # backend="auto" falls back cleanly to Python
    trk_fallback = ImprovedSCTTracker(backend="auto", minimum_consecutive_frames=1)
    assert type(trk_fallback) is ImprovedSCTTracker
    assert trk_fallback.backend == "python"
    active, closed = trk_fallback.update(_det([[10.0, 10.0, 40.0, 40.0]], [0.9], [2]), 1, 33)
    assert len(active) == 1 and closed == []

    # backend="rust" MUST fail closed with standard Python RuntimeError (never AppError)
    with pytest.raises(RuntimeError) as exc_info:
        ImprovedSCTTracker(backend="rust")
    assert type(exc_info.value) is RuntimeError

    # Invalid backend validation
    with pytest.raises(ValueError):
        ImprovedSCTTracker(backend="cuda")  # type: ignore[arg-type]
    for bad_type in (123, True, None):
        with pytest.raises(TypeError):
            ImprovedSCTTracker(backend=bad_type)  # type: ignore[arg-type]


def test_factory_backend_routing_and_bytetrack_rejection() -> None:
    from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter

    for alias in ("improved", "cbiou", "nsa_kalman"):
        for backend in ("python", "rust", "auto"):
            trk = create_tracker({"type": alias, "backend": backend}, fps=30.0)
            assert type(trk) is ImprovedSCTTracker
            expected_backend = "rust" if backend in ("rust", "auto") else "python"
            assert trk.backend == expected_backend

        trk_override = create_tracker(
            {"type": alias, "backend": "python"},
            fps=30.0,
            tracker_backend_override="rust",
        )
        assert type(trk_override) is ImprovedSCTTracker
        assert trk_override.backend == "rust"

    # Reject backend="rust" for bytetrack (explicit or omitted default) with ValueError
    with pytest.raises(ValueError):
        create_tracker({"type": "bytetrack", "backend": "rust"}, fps=30.0)
    with pytest.raises(ValueError):
        create_tracker({"type": "bytetrack"}, fps=30.0, tracker_backend_override="rust")
    with pytest.raises(ValueError):
        create_tracker(None, fps=30.0, tracker_backend_override="rust")
    with pytest.raises(ValueError):
        create_tracker({}, fps=30.0, tracker_backend_override="rust")
    with pytest.raises(ValueError):
        create_tracker({"type": "bytetrack", "backend": "python"}, fps=30.0)

    # Auto / python override on bytetrack falls back to VanillaByteTrackAdapter cleanly
    bt_auto = create_tracker(None, fps=30.0, tracker_backend_override="auto")
    assert isinstance(bt_auto, VanillaByteTrackAdapter)
    bt_py = create_tracker({"type": "bytetrack"}, fps=30.0, tracker_backend_override="python")
    assert isinstance(bt_py, VanillaByteTrackAdapter)


def test_rust_backend_ast_purity_and_lazy_import() -> None:
    forbidden = {"eval", "ultralytics", "nats", "fastapi", "common"}
    forbidden_top_level = {"cv2", "supervision", "cv_edge_sdk_rs"}
    for rel_path in (
        "tracking/sct/rust_backend.py",
        "tracking/sct/improved_tracker.py",
        "tracking/sct/factory.py",
    ):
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

    # Default Python backend must not eagerly import cv_edge_sdk_rs or common
    code = (
        "import sys; "
        "from tracking.sct.factory import create_tracker; "
        "trk = create_tracker({'type': 'improved'}, fps=30.0); "
        "assert trk.backend == 'python'; "
        "assert 'cv_edge_sdk_rs' not in sys.modules; "
        "assert 'common' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert proc.stdout.strip() == "OK"


def test_improved_tracker_edge_configs_python_vs_rust_parity() -> None:
    # 1. lost_track_buffer=0 expires immediately on first missed frame
    for be in ("python", "rust"):
        trk0 = ImprovedSCTTracker(
            minimum_consecutive_frames=1,
            lost_track_buffer=0,
            backend=be,  # type: ignore[arg-type]
        )
        assert trk0.lost_track_buffer == 0
        a1, c1 = trk0.update(_det([[10.0, 10.0, 50.0, 50.0]], [0.9], [2]), frame_id=1, ts_ms=33)
        assert len(a1) == 1 and c1 == []
        a2, c2 = trk0.update(_empty_det(), frame_id=2, ts_ms=66)
        assert a2 == [] and len(c2) == 1 and c2[0].local_id == 1

    # 2. size_ratio_max=1.0 accepts identical size and rejects > 1.0x across both backends
    for be in ("python", "rust"):
        trk1 = ImprovedSCTTracker(
            minimum_consecutive_frames=1,
            size_ratio_max=1.0,
            backend=be,  # type: ignore[arg-type]
        )
        a1, _ = trk1.update(_det([[100.0, 100.0, 140.0, 140.0]], [0.9], [2]), frame_id=1, ts_ms=33)
        assert [t.local_id for t in a1] == [1]
        a2, _ = trk1.update(_det([[102.0, 102.0, 152.0, 152.0]], [0.9], [2]), frame_id=2, ts_ms=66)
        # 50x50 vs 40x40 exceeds size_ratio_max=1.0 -> must spawn track 2, not match track 1
        assert [t.local_id for t in a2] == [2]

    # 3. coasting_velocity_damping accurately damps vw/vh on LOST frames in both Python and Rust
    for damp in (0.5, 0.25):
        results: dict[str, tuple[float, float]] = {}
        for be in ("python", "rust"):
            trk_d = ImprovedSCTTracker(
                minimum_consecutive_frames=1,
                lost_track_buffer=4,
                coasting_velocity_damping=damp,
                use_nsa_kalman=False,
                backend=be,  # type: ignore[arg-type]
            )
            trk_d.update(_det([[100.0, 100.0, 140.0, 140.0]], [0.9], [2]), frame_id=1, ts_ms=33)
            trk_d.update(_det([[100.0, 100.0, 150.0, 148.0]], [0.9], [2]), frame_id=2, ts_ms=66)
            trk_d.update(_empty_det(), frame_id=3, ts_ms=99)
            trk_d.update(_empty_det(), frame_id=4, ts_ms=132)
            a5, _ = trk_d.update(
                _det([[100.0, 100.0, 156.0, 152.0]], [0.9], [2]),
                frame_id=5,
                ts_ms=165,
            )
            assert len(a5) == 1 and a5[0].local_id == 1
            results[be] = (a5[0].bbox_xywh[2], a5[0].bbox_xywh[3])
        assert results["rust"][0] == pytest.approx(results["python"][0], abs=1e-6)
        assert results["rust"][1] == pytest.approx(results["python"][1], abs=1e-6)
        assert trk_d._sdk.config.lost_vel_damping == pytest.approx(damp)
