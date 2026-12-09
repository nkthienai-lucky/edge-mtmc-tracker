"""Parity, validation, backend resolution, and AST purity tests for Rust PyO3 SCT."""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import edge_mtmc_sct_rs as rs_sct
import numpy as np
import pytest

from tracking.sct.cbiou import (
    compute_biou_matrix as py_compute_biou_matrix,
)
from tracking.sct.cbiou import (
    compute_iou_matrix as py_compute_iou_matrix,
)
from tracking.sct.cbiou import (
    compute_size_ratio_rejection as py_compute_size_ratio_rejection,
)
from tracking.sct.cbiou import (
    linear_match as py_linear_match,
)
from tracking.sct.factory import create_tracker
from tracking.sct.improved_tracker import ImprovedSCTTracker
from tracking.sct.kalman import (
    KalmanConfig,
    ScaleProportionalKalman,
)
from tracking.sct.kalman import (
    warp_kalman_state as py_warp_kalman_state,
)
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


def test_standalone_cbiou_and_lsap_parity() -> None:
    boxes_a = np.array(
        [
            [0.0, 0.0, 20.0, 20.0],
            [10.5, 20.5, 30.5, 40.5],
            [100.0, 100.0, 100.0, 120.0],  # zero width
            [150.0, 150.0, 130.0, 120.0],  # inverted
        ],
        dtype=np.float64,
    )
    boxes_b = np.array(
        [
            [0.0, 0.0, 20.0, 20.0],
            [10.0, 0.0, 30.0, 20.0],
            [32.0, 0.0, 52.0, 20.0],
            [-24.0, 0.0, -4.0, 20.0],
            [0.0, 0.0, 60.0, 20.0],
        ],
        dtype=np.float64,
    )

    assert np.allclose(
        rs_sct.compute_iou_matrix(boxes_a, boxes_b),
        py_compute_iou_matrix(boxes_a, boxes_b),
        atol=1e-12,
        rtol=1e-12,
    )

    for beta in (0.0, 0.50, 0.85, 2.0):
        assert np.allclose(
            rs_sct.compute_biou_matrix(boxes_a, boxes_b, beta=beta),
            py_compute_biou_matrix(boxes_a, boxes_b, beta=beta),
            atol=1e-12,
            rtol=1e-12,
        )

    for ratio in (None, 0.0, 1.0, 2.5):
        assert np.array_equal(
            rs_sct.compute_size_ratio_rejection(boxes_a, boxes_b, ratio),
            py_compute_size_ratio_rejection(boxes_a, boxes_b, ratio),
        )

    # Empty matrices
    empty = np.zeros((0, 4), dtype=np.float64)
    assert rs_sct.compute_iou_matrix(empty, boxes_b).shape == (0, len(boxes_b))
    assert rs_sct.linear_match(empty, boxes_b) == py_linear_match(empty, boxes_b)
    assert rs_sct.linear_match(boxes_a, empty) == py_linear_match(boxes_a, empty)

    # Extreme finite coordinates >= 1e150 without overflow
    extreme_cases = [
        np.array([[0.0, 0.0, 1e150, 1e150], [1e150, 1e150, 1.5e150, 1.5e150]], dtype=np.float64),
        np.array([[0.0, 0.0, 1e200, 1e200], [0.0, 0.0, 20.0, 20.0]], dtype=np.float64),
        np.array([[-1e308, -1e308, 1e308, 1e308]], dtype=np.float64),
    ]
    for arr in extreme_cases:
        assert np.allclose(
            rs_sct.compute_iou_matrix(arr, arr),
            py_compute_iou_matrix(arr, arr),
            atol=1e-12,
        )
        for beta in (0.0, 0.50, 0.85):
            assert np.allclose(
                rs_sct.compute_biou_matrix(arr, arr, beta=beta),
                py_compute_biou_matrix(arr, arr, beta=beta),
                atol=1e-12,
            )
        assert np.array_equal(
            rs_sct.compute_size_ratio_rejection(arr, arr, 2.5),
            py_compute_size_ratio_rejection(arr, arr, 2.5),
        )
        assert rs_sct.linear_match(arr, arr, beta=0.85, min_biou=0.20, size_ratio_max=2.5) == (
            py_linear_match(arr, arr, beta=0.85, min_biou=0.20, size_ratio_max=2.5)
        )

    # Equal-cost tie-breaking parity vs SciPy Crouse (2016) LSAP:
    # Construct boxes yielding identical pairwise BIoU values across multiple candidate pairs,
    # plus rectangular n > m and n < m configurations.
    tie_a = np.array(
        [
            [0.0, 0.0, 20.0, 20.0],
            [100.0, 0.0, 120.0, 20.0],
            [200.0, 0.0, 220.0, 20.0],
        ],
        dtype=np.float64,
    )
    # Identical overlapping boxes + identical shifted boxes so costs tie exactly.
    tie_b_equal = np.array(
        [
            [104.0, 0.0, 124.0, 20.0],
            [204.0, 0.0, 224.0, 20.0],
            [4.0, 0.0, 24.0, 20.0],
            [104.0, 0.0, 124.0, 20.0],
        ],
        dtype=np.float64,
    )
    assert rs_sct.linear_match(tie_a, tie_b_equal, beta=0.50, min_biou=0.15) == py_linear_match(
        tie_a, tie_b_equal, beta=0.50, min_biou=0.15
    )
    assert rs_sct.linear_match(tie_b_equal, tie_a, beta=0.50, min_biou=0.15) == py_linear_match(
        tie_b_equal, tie_a, beta=0.50, min_biou=0.15
    )

    # Dense symmetric tie matrix (3x3 identical overlaps -> all off-diagonal pairs equal)
    cluster_a = np.array(
        [
            [50.0, 50.0, 70.0, 70.0],
            [50.0, 50.0, 70.0, 70.0],
            [50.0, 50.0, 70.0, 70.0],
        ],
        dtype=np.float64,
    )
    cluster_b = np.array(
        [
            [52.0, 50.0, 72.0, 70.0],
            [52.0, 50.0, 72.0, 70.0],
            [52.0, 50.0, 72.0, 70.0],
        ],
        dtype=np.float64,
    )
    assert rs_sct.linear_match(cluster_a, cluster_b, beta=0.50, min_biou=0.20) == py_linear_match(
        cluster_a, cluster_b, beta=0.50, min_biou=0.20
    )

    # Randomized rectangular tie/near-tie matching parity
    rng = np.random.default_rng(42)
    for _ in range(25):
        n = int(rng.integers(1, 8))
        m = int(rng.integers(1, 8))
        # Discrete grid coordinates encourage frequent cost ties
        xa = rng.integers(0, 6, size=(n, 2)) * 10.0
        xb = rng.integers(0, 6, size=(m, 2)) * 10.0
        wa = rng.integers(2, 4, size=(n, 2)) * 10.0
        wb = rng.integers(2, 4, size=(m, 2)) * 10.0
        ba = np.hstack([xa, xa + wa])
        bb = np.hstack([xb, xb + wb])
        assert rs_sct.linear_match(ba, bb, beta=0.85, min_biou=0.15, size_ratio_max=2.5) == (
            py_linear_match(ba, bb, beta=0.85, min_biou=0.15, size_ratio_max=2.5)
        )


def test_standalone_kalman_and_warp_parity() -> None:
    py_kf = ScaleProportionalKalman(KalmanConfig(use_nsa_kalman=True))
    rs_kf = rs_sct.PyKalmanEngine(use_nsa_kalman=True)

    # initiate + small box clamping
    for z in (
        np.array([120.0, 150.0, 40.0, 60.0], dtype=np.float64),
        np.array([10.0, 20.0, 0.2, -3.0], dtype=np.float64),
    ):
        pm, pc = py_kf.initiate(z)
        rm, rc = rs_kf.initiate(z)
        assert np.allclose(rm, pm, atol=1e-12, rtol=1e-12)
        assert np.allclose(rc, pc, atol=1e-12, rtol=1e-12)

    # 200-step predict/update trajectory parity (including lost coasting & NSA confidence)
    rng = np.random.default_rng(12345)
    pm, pc = py_kf.initiate(np.array([200.0, 150.0, 40.0, 60.0], dtype=np.float64))
    rm, rc = rs_kf.initiate(np.array([200.0, 150.0, 40.0, 60.0], dtype=np.float64))
    for step in range(200):
        is_lost = 12 <= (step % 25) < 18
        pm, pc = py_kf.predict(pm, pc, is_lost=is_lost)
        rm, rc = rs_kf.predict(rm, rc, is_lost=is_lost)
        assert np.allclose(rm, pm, atol=1e-10, rtol=1e-10)
        assert np.allclose(rc, pc, atol=1e-10, rtol=1e-10)
        if not is_lost:
            z = np.array(
                [
                    200.0 + 1.5 * step + float(rng.normal(0.0, 1.0)),
                    150.0 + 0.4 * step + float(rng.normal(0.0, 1.0)),
                    40.0 + float(rng.normal(0.0, 0.5)),
                    60.0 + float(rng.normal(0.0, 0.5)),
                ],
                dtype=np.float64,
            )
            conf = float(rng.uniform(0.05, 0.99))
            pm, pc = py_kf.update(pm, pc, z, conf=conf)
            rm, rc = rs_kf.update(rm, rc, z, conf=conf)
            assert np.allclose(rm, pm, atol=1e-10, rtol=1e-10)
            assert np.allclose(rc, pc, atol=1e-10, rtol=1e-10)

        assert np.allclose(
            rs_sct.PyKalmanEngine.mean_to_xyxy(rm),
            ScaleProportionalKalman.mean_to_xyxy(pm),
            atol=1e-12,
        )
        r_bbox, r_foot = rs_sct.PyKalmanEngine.mean_to_bbox_xywh_and_foot(rm)
        p_bbox, p_foot = ScaleProportionalKalman.mean_to_bbox_xywh_and_foot(pm)
        assert r_bbox == pytest.approx(p_bbox, abs=1e-12)
        assert r_foot == pytest.approx(p_foot, abs=1e-12)

    # -0.0 -> +0.0 velocity normalization at w, h <= 1.0 boundary
    neg_zero_state = np.array([10.0, 20.0, 1.0, 0.5, 0.0, 0.0, -0.0, -0.0], dtype=np.float64)
    pm_nz, _ = py_kf.predict(neg_zero_state, np.eye(8, dtype=np.float64), is_lost=False)
    rm_nz, _ = rs_kf.predict(neg_zero_state, np.eye(8, dtype=np.float64), is_lost=False)
    assert np.allclose(rm_nz, pm_nz, atol=1e-12)
    assert rm_nz[6] == 0.0 and math.copysign(1.0, float(rm_nz[6])) == 1.0
    assert rm_nz[7] == 0.0 and math.copysign(1.0, float(rm_nz[7])) == 1.0

    # Singular innovation covariance fallback parity:
    # Force singular S directly by setting tiny sigma_p/sigma_s and zero covariance
    # (exact zero S -> LU singular -> reg LU / SVD pinv fallback).
    py_kf_sing = ScaleProportionalKalman(
        KalmanConfig(use_nsa_kalman=False, sigma_p=1e-12, sigma_s=1e-12)
    )
    rs_kf_sing = rs_sct.PyKalmanEngine(use_nsa_kalman=False, sigma_p=1e-12, sigma_s=1e-12)
    zero_cov = np.zeros((8, 8), dtype=np.float64)
    # Also construct rank-deficient positive-semidefinite cov with identical rows + tiny R
    rank1_vec = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rank1_cov = np.outer(rank1_vec, rank1_vec)
    prior_m = np.array([50.0, 50.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    z_sing = np.array([52.0, 51.0, 21.0, 19.0], dtype=np.float64)
    for test_cov in (zero_cov, rank1_cov):
        pm_s, pc_s = py_kf_sing.update(prior_m, test_cov, z_sing, conf=0.8)
        rm_s, rc_s = rs_kf_sing.update(prior_m, test_cov, z_sing, conf=0.8)
        assert np.isfinite(rm_s).all() and np.isfinite(rc_s).all()
        assert np.allclose(rm_s, pm_s, atol=1e-6, rtol=1e-6)
        assert np.allclose(rc_s, pc_s, atol=1e-6, rtol=1e-6)

    # Warp state parity (rotation + scale + translation and near-identity fast path)
    theta = np.deg2rad(25.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float64)
    warp_sim = np.column_stack((1.15 * rot, np.array([14.0, -9.0], dtype=np.float64)))
    near_id = np.array([[1.0 + 1e-8, 0.0, -1e-8], [0.0, 1.0 - 1e-8, 1e-8]], dtype=np.float64)
    for w_mat in (warp_sim, near_id):
        pm_w, pc_w = py_warp_kalman_state(pm, pc, w_mat)
        rm_w, rc_w = rs_sct.warp_kalman_state(rm, rc, w_mat)
        assert np.allclose(rm_w, pm_w, atol=1e-10, rtol=1e-10)
        assert np.allclose(rc_w, pc_w, atol=1e-10, rtol=1e-10)


def test_rust_validation_rejects_bools_nan_inf_and_none() -> None:
    valid_boxes = np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float64)
    valid_mean = np.array([10.0, 10.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    valid_cov = np.eye(8, dtype=np.float64)
    valid_z = np.array([10.0, 10.0, 20.0, 20.0], dtype=np.float64)
    rs_kf = rs_sct.PyKalmanEngine()
    rs_core = rs_sct.PyRustSCTCore()

    # Bool scalars, 0-D bool arrays, object bool arrays -> TypeError
    for bad_bool in (True, False, np.bool_(True), np.array(True), np.array(False), np.array(True, dtype=object)):
        with pytest.raises(TypeError):
            rs_sct.compute_biou_matrix(valid_boxes, valid_boxes, beta=bad_bool)
        with pytest.raises(TypeError):
            rs_sct.compute_size_ratio_rejection(valid_boxes, valid_boxes, bad_bool)
        with pytest.raises(TypeError):
            rs_sct.linear_match(valid_boxes, valid_boxes, min_biou=bad_bool)
        with pytest.raises(TypeError):
            rs_kf.update(valid_mean, valid_cov, valid_z, conf=bad_bool)
        with pytest.raises(TypeError):
            rs_sct.PyKalmanEngine(nsa_alpha_min=bad_bool)
        with pytest.raises(TypeError):
            rs_sct.PyRustSCTCore(conf_low=bad_bool)
        with pytest.raises(TypeError):
            rs_core.step(valid_boxes, np.array([0.9]), np.array([2]), ts_ms=bad_bool)

    for bad_arr in (
        np.array(True),
        np.array(False),
        np.array(True, dtype=object),
        np.ones((1, 4), dtype=bool),
        np.array([[0.0, 0.0, True, 20.0]], dtype=object),
    ):
        with pytest.raises(TypeError):
            rs_sct.compute_iou_matrix(bad_arr, valid_boxes)
        with pytest.raises(TypeError):
            rs_sct.linear_match(valid_boxes, bad_arr)

    # Explicit None for required non-optional numeric inputs -> TypeError / ValueError
    with pytest.raises((TypeError, ValueError)):
        rs_sct.compute_iou_matrix(None, valid_boxes)
    with pytest.raises((TypeError, ValueError)):
        rs_sct.compute_biou_matrix(valid_boxes, valid_boxes, beta=None)
    with pytest.raises((TypeError, ValueError)):
        rs_kf.initiate(None)
    with pytest.raises((TypeError, ValueError)):
        rs_sct.warp_kalman_state(valid_mean, valid_cov, None)
    with pytest.raises((TypeError, ValueError)):
        rs_core.step(valid_boxes, np.array([0.9]), np.array([2]), ts_ms=None)

    # NaN / Inf / singular warp -> ValueError
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            rs_sct.compute_biou_matrix(
                np.array([[0.0, 0.0, bad_val, 20.0]], dtype=np.float64),
                valid_boxes,
            )
        with pytest.raises(ValueError):
            rs_kf.update(valid_mean, valid_cov, np.array([10.0, 10.0, bad_val, 20.0]), conf=0.8)
        with pytest.raises(ValueError):
            rs_core.step(
                np.array([[0.0, 0.0, bad_val, 20.0]], dtype=np.float64),
                np.array([0.9]),
                np.array([2]),
                ts_ms=33,
            )

    with pytest.raises(ValueError):
        rs_sct.warp_kalman_state(
            valid_mean,
            valid_cov,
            np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        )

    # Tracker with backend="rust" rejects invalid Detection inputs cleanly without mutating state
    trk_rust = ImprovedSCTTracker(backend="rust", minimum_consecutive_frames=1)
    trk_rust.update(_det([[100.0, 100.0, 140.0, 140.0]], [0.9], [2]), frame_id=1, ts_ms=33)
    with pytest.raises(TypeError):
        trk_rust.update(None, frame_id=2, ts_ms=66)  # type: ignore[arg-type]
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
    cmc_py = ImprovedSCTTracker(minimum_consecutive_frames=1, use_cmc=True, cmc=spy_py, backend="python")
    cmc_rs = ImprovedSCTTracker(minimum_consecutive_frames=1, use_cmc=True, cmc=spy_rs, backend="rust")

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

    # Extreme finite buffer_seconds must fail cleanly with ValueError (not saturate to usize::MAX)
    for bad_sec in (1e20, float(1 << 53) / 30.0):
        with pytest.raises(ValueError):
            rs_sct.PyRustSCTCore(frame_rate=30.0, buffer_seconds=bad_sec)
        with pytest.raises(ValueError):
            ImprovedSCTTracker(frame_rate=30.0, buffer_seconds=bad_sec, backend="rust")

    # Simulate missing edge_mtmc_sct_rs extension
    monkeypatch.setitem(sys.modules, "edge_mtmc_sct_rs", None)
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
    forbidden_top_level = {"cv2", "supervision", "edge_mtmc_sct_rs"}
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

    # Default Python backend must not eagerly import edge_mtmc_sct_rs or common
    code = (
        "import sys; "
        "from tracking.sct.factory import create_tracker; "
        "trk = create_tracker({'type': 'improved'}, fps=30.0); "
        "assert trk.backend == 'python'; "
        "assert 'edge_mtmc_sct_rs' not in sys.modules; "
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
