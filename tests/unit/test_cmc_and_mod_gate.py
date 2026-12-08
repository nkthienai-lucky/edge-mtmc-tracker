"""Unit tests for SparseOpticalFlowCMC, SparseOpticalFlowCMCCache, and MOG2MotionGate."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from tracking.sct.cmc import (
    CMCConfig,
    SparseOpticalFlowCMC,
    SparseOpticalFlowCMCCache,
    filter_cmc_mask_boxes,
)
from tracking.sct.mod_gate import MOG2MotionGate
from tracking.types import CANONICAL_ID_TO_NAME, Detection

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_textured_background(height: int, width: int, seed: int = 42) -> np.ndarray:
    """Create a non-periodic, multi-scale textured BGR canvas with unique local corners."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(30, 190, size=(max(8, height // 8), max(8, width // 8), 3), dtype=np.uint8)
    bg = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    bg = cv2.GaussianBlur(bg, (5, 5), 1.0)
    # Draw non-periodic shapes of varied sizes/colors so optical flow locks uniquely without aliasing.
    num_shapes = max(80, (height * width) // 2500)
    for _ in range(num_shapes):
        x = int(rng.integers(8, max(9, width - 28)))
        y = int(rng.integers(8, max(9, height - 28)))
        sw = int(rng.integers(8, 26))
        sh = int(rng.integers(8, 26))
        color = tuple(int(c) for c in rng.integers(15, 245, size=3))
        if int(rng.integers(0, 2)) == 0:
            cv2.rectangle(bg, (x, y), (x + sw, y + sh), color, -1)
            cv2.rectangle(bg, (x, y), (x + sw, y + sh), (20, 20, 20), 1)
        else:
            cx = x + sw // 2
            pts = np.array([[x, y + sh], [cx, y], [x + sw, y + sh]], dtype=np.int32)
            cv2.fillPoly(bg, [pts], color)
    return bg


def _draw_textured_foreground(
    frame: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
) -> None:
    """Paint a bright corner-rich foreground vehicle box over ``frame`` in place."""
    x1, y1, x2, y2 = box_xyxy
    cv2.rectangle(frame, (x1, y1), (x2, y2), (245, 245, 245), -1)
    # Internal high-contrast features that would bias optical flow if unmasked.
    for dy in range(8, max(9, y2 - y1 - 8), 16):
        for dx in range(8, max(9, x2 - x1 - 8), 16):
            cv2.rectangle(frame, (x1 + dx, y1 + dy), (x1 + dx + 6, y1 + dy + 6), (10, 10, 220), -1)


def test_cmc_estimates_rigid_shift_despite_moving_foreground_boxes() -> None:
    # 1. Verify filter_cmc_mask_boxes filters canonical class, positive dimensions, and conf.
    valid_cls = min(CANONICAL_ID_TO_NAME.keys())
    other_valid_cls = sorted(CANONICAL_ID_TO_NAME.keys())[2]
    det = Detection(
        xyxy=np.array(
            [
                [10.0, 20.0, 50.0, 60.0],  # valid, conf == min_conf (keep)
                [10.0, 20.0, 50.0, 60.0],  # invalid cls_id -1 (drop)
                [10.0, 20.0, 50.0, 60.0],  # invalid cls_id 99 (drop)
                [30.0, 30.0, 30.0, 60.0],  # zero width (drop)
                [30.0, 40.0, 60.0, 40.0],  # zero height (drop)
                [60.0, 30.0, 30.0, 60.0],  # inverted width (drop)
                [100.0, 120.0, 200.0, 220.0],  # low conf < 0.15 (drop)
                [200.0, 100.0, 320.0, 210.0],  # valid (keep)
                [np.nan, 10.0, 40.0, 50.0],  # non-finite coord (drop)
            ],
            dtype=np.float32,
        ),
        conf=np.array([0.15, 0.95, 0.90, 0.90, 0.90, 0.90, 0.149, 0.85, 0.99], dtype=np.float32),
        cls_id=np.array([valid_cls, -1, 99, valid_cls, valid_cls, valid_cls, valid_cls, other_valid_cls, valid_cls], dtype=np.int32),
    )
    filtered = filter_cmc_mask_boxes(det, min_conf=0.15)
    assert filtered.dtype == np.float32
    assert filtered.shape == (2, 4)
    assert np.allclose(filtered[0], [10.0, 20.0, 50.0, 60.0])
    assert np.allclose(filtered[1], [200.0, 100.0, 320.0, 210.0])

    empty_filtered = filter_cmc_mask_boxes(
        Detection(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            conf=np.zeros((0,), dtype=np.float32),
            cls_id=np.zeros((0,), dtype=np.int32),
        ),
        min_conf=0.15,
    )
    assert empty_filtered.shape == (0, 4)
    assert empty_filtered.dtype == np.float32

    # 2. Textured background shifts (dx=12, dy=-8) while a dominant bright foreground object
    # moves oppositely (-15, +6) across t-1 -> t.
    h, w = 480, 640
    bg_base = _make_textured_background(h + 60, w + 60, seed=7)
    dx_bg, dy_bg = 12, -8
    ox, oy = 30, 30
    frame_prev = bg_base[oy : oy + h, ox : ox + w].copy()
    # Shifting background by (+12, -8) means point (x, y) in prev appears at (x + 12, y - 8) in curr.
    frame_curr = bg_base[oy - dy_bg : oy - dy_bg + h, ox - dx_bg : ox - dx_bg + w].copy()

    # Make the foreground object ~200x140 (~60 downscaled corners > ~40 background corners in
    # max_corners=100) so unmasked CMC gets hijacked by (-15, +6), while masking leaves >= 40
    # background corners around it.
    box_prev = (220, 170, 420, 310)
    box_curr = (220 - 15, 170 + 6, 420 - 15, 310 + 6)
    _draw_textured_foreground(frame_prev, box_prev)
    _draw_textured_foreground(frame_curr, box_curr)

    cmc_unmasked = SparseOpticalFlowCMC.from_config(
        {"downscale": 2, "max_corners": 100, "min_inliers": 8}
    )
    _ = cmc_unmasked.estimate(frame_prev, None, frame_id=1, ts_ms=0)
    m_unmasked = cmc_unmasked.estimate(frame_curr, None, frame_id=2, ts_ms=33)
    # Without foreground masking, the moving foreground dominates away from (+12, -8).
    assert abs(float(m_unmasked[0, 2]) - float(dx_bg)) > 5.0

    det_prev = Detection(
        xyxy=np.array([[*box_prev], [10.0, 10.0, 100.0, 100.0]], dtype=np.float32),
        conf=np.array([0.92, 0.05], dtype=np.float32),
        cls_id=np.array([2, 2], dtype=np.int32),
    )
    det_curr = Detection(
        xyxy=np.array([[*box_curr], [10.0, 10.0, 100.0, 100.0]], dtype=np.float32),
        conf=np.array([0.91, 0.05], dtype=np.float32),
        cls_id=np.array([2, 2], dtype=np.int32),
    )

    cmc = SparseOpticalFlowCMC.from_config({"downscale": 2, "mask_margin_px": 8, "min_inliers": 8})
    m0 = cmc.estimate(
        frame_prev,
        filter_cmc_mask_boxes(det_prev, min_conf=cmc.mask_conf_threshold),
        frame_id=1,
        ts_ms=0,
    )
    assert m0.shape == (2, 3)
    assert m0.dtype == np.float32
    assert np.allclose(m0, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
    assert cmc.last_fallback_reason is None

    m1 = cmc.estimate(
        frame_curr,
        filter_cmc_mask_boxes(det_curr, min_conf=cmc.mask_conf_threshold),
        frame_id=2,
        ts_ms=33,
    )
    assert m1.shape == (2, 3)
    assert m1.dtype == np.float32
    assert cmc.last_fallback_reason is None
    assert abs(float(m1[0, 2]) - float(dx_bg)) < 1.0
    assert abs(float(m1[1, 2]) - float(dy_bg)) < 1.0
    assert abs(float(m1[0, 0]) - 1.0) < 0.02
    assert abs(float(m1[1, 1]) - 1.0) < 0.02

    # 3. Verify curr_bg_mask specifically filters points whose endpoints land inside curr boxes.
    cmc.reset()
    assert cmc.last_fallback_reason is None
    _ = cmc.estimate(frame_prev, None, frame_id=1, ts_ms=0)
    m_curr_masked = cmc.estimate(
        frame_curr,
        np.array([box_curr], dtype=np.float32),
        frame_id=2,
        ts_ms=33,
    )
    assert cmc.last_fallback_reason is None
    assert abs(float(m_curr_masked[0, 2]) - float(dx_bg)) < 1.0
    assert abs(float(m_curr_masked[1, 2]) - float(dy_bg)) < 1.0


def test_cmc_handles_odd_dims_bad_frame_and_empty_pyrlk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    # 1. Odd 1904x1071 VisDrone resolution with rotation + scale + shift -> zero shear!
    h_odd, w_odd = 1071, 1904
    frame_odd_0 = _make_textured_background(h_odd, w_odd, seed=101)
    theta = math.radians(2.5)
    true_scale = 1.03
    true_tx, true_ty = 14.0, -9.0
    m_true = np.array(
        [
            [true_scale * math.cos(theta), -true_scale * math.sin(theta), true_tx],
            [true_scale * math.sin(theta), true_scale * math.cos(theta), true_ty],
        ],
        dtype=np.float64,
    )
    frame_odd_1 = cv2.warpAffine(
        frame_odd_0,
        m_true,
        (w_odd, h_odd),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    cmc = SparseOpticalFlowCMC(downscale=2, mask_margin_px=8)
    assert np.allclose(cmc.estimate(frame_odd_0, frame_id=1, ts_ms=0), identity)
    assert cmc.last_fallback_reason is None

    # Include negative, out-of-bounds, degenerate, and non-finite mask boxes -> clamped safely.
    messy_boxes = np.array(
        [
            [-120.0, -80.0, -10.0, -5.0],
            [-30.0, -20.0, 40.0, 50.0],
            [w_odd + 10.0, 20.0, w_odd + 90.0, 80.0],
            [100.0, 100.0, 100.0, 180.0],
            [150.0, 200.0, 120.0, 240.0],
            [np.nan, 10.0, 50.0, 60.0],
            [10.0, np.inf, 50.0, 60.0],
        ],
        dtype=np.float32,
    )
    m_est = cmc.estimate(frame_odd_1, messy_boxes, frame_id=2, ts_ms=33)
    assert m_est.shape == (2, 3)
    assert m_est.dtype == np.float32
    assert cmc.last_fallback_reason is None
    assert abs(float(m_est[0, 2]) - true_tx) < 1.0
    assert abs(float(m_est[1, 2]) - true_ty) < 1.0
    est_scale = math.sqrt(float(np.linalg.det(m_est[:, :2])))
    assert abs(est_scale - true_scale) < 0.01
    # Zero shear: similarity constraint a00 == a11 and a01 == -a10.
    assert abs(float(m_est[0, 0]) - float(m_est[1, 1])) < 1e-4
    assert abs(float(m_est[0, 1]) + float(m_est[1, 0])) < 1e-4

    # 2. Bad frames -> "empty_frame" without crashing.
    bad_frames: list[Any] = [
        None,
        np.zeros((0, 0, 3), dtype=np.uint8),
        np.zeros((240, 320, 3), dtype=np.float64),
        np.zeros((240, 320, 1), dtype=np.uint8),
        "not_an_array",
    ]
    for bad in bad_frames:
        out = cmc.estimate(bad, frame_id=3, ts_ms=66)  # type: ignore[arg-type]
        assert np.allclose(out, identity)
        assert out.dtype == np.float32
        assert cmc.last_fallback_reason == "empty_frame"

    # 3. 1-px resolution change (1904x1071 -> 1905x1071) caught by prev_shape even though //2 is equal.
    frame_1905 = np.zeros((1071, 1905, 3), dtype=np.uint8)
    frame_1905[:, :1904] = frame_odd_1
    out_res = cmc.estimate(frame_1905, frame_id=3, ts_ms=66)
    assert np.allclose(out_res, identity)
    assert cmc.last_fallback_reason == "resolution_changed"

    # 4. Non-monotonic frame_id -> "non_monotonic_frame".
    out_mono_eq = cmc.estimate(frame_1905, frame_id=3, ts_ms=99)
    assert np.allclose(out_mono_eq, identity)
    assert cmc.last_fallback_reason == "non_monotonic_frame"

    out_mono_lt = cmc.estimate(frame_1905, frame_id=2, ts_ms=132)
    assert np.allclose(out_mono_lt, identity)
    assert cmc.last_fallback_reason == "non_monotonic_frame"

    # 5. Timestamp backwards & timestamp gap > max_gap_ms -> "timestamp_gap".
    out_ts_back = cmc.estimate(frame_1905, frame_id=4, ts_ms=100)
    assert np.allclose(out_ts_back, identity)
    assert cmc.last_fallback_reason == "timestamp_gap"

    out_ts_gap = cmc.estimate(frame_1905, frame_id=5, ts_ms=1200)
    assert np.allclose(out_ts_gap, identity)
    assert cmc.last_fallback_reason == "timestamp_gap"

    # 6. < min_features on blank frame -> "insufficient_features".
    cmc.reset()
    assert cmc.last_fallback_reason is None
    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    assert np.allclose(cmc.estimate(blank, frame_id=1, ts_ms=0), identity)
    assert cmc.last_fallback_reason is None
    assert np.allclose(cmc.estimate(blank, frame_id=2, ts_ms=33), identity)
    assert cmc.last_fallback_reason == "insufficient_features"

    # 7. PyrLK returning (None, None, None) or non-finite endpoints -> "insufficient_inliers".
    cmc.reset()
    small_0 = _make_textured_background(240, 320, seed=5)
    small_1 = _make_textured_background(240, 320, seed=6)
    _ = cmc.estimate(small_0, frame_id=1, ts_ms=0)

    with monkeypatch.context() as mp:
        mp.setattr(cv2, "calcOpticalFlowPyrLK", lambda *args, **kwargs: (None, None, None))
        out_none = cmc.estimate(small_1, frame_id=2, ts_ms=33)
        assert np.allclose(out_none, identity)
        assert cmc.last_fallback_reason == "insufficient_inliers"

    with monkeypatch.context() as mp:
        def _nan_pyrlk(prev_img: Any, next_img: Any, pts_prev: np.ndarray, next_pts: Any) -> Any:
            pts = np.full_like(pts_prev, np.nan, dtype=np.float32)
            pts[0, 0, 0] = np.inf
            status = np.ones((len(pts_prev), 1), dtype=np.uint8)
            err = np.zeros((len(pts_prev), 1), dtype=np.float32)
            return pts, status, err

        mp.setattr(cv2, "calcOpticalFlowPyrLK", _nan_pyrlk)
        out_nan = cmc.estimate(small_0, frame_id=3, ts_ms=66)
        assert np.allclose(out_nan, identity)
        assert cmc.last_fallback_reason == "insufficient_inliers"

    # 7b. estimateAffinePartial2D returning (None, None) or NaN matrix -> fallback cleanly.
    with monkeypatch.context() as mp:
        mp.setattr(cv2, "estimateAffinePartial2D", lambda *args, **kwargs: (None, None))
        out_aff_none = cmc.estimate(small_1, frame_id=4, ts_ms=99)
        assert np.allclose(out_aff_none, identity)
        assert cmc.last_fallback_reason == "insufficient_inliers"

    with monkeypatch.context() as mp:
        mp.setattr(
            cv2,
            "estimateAffinePartial2D",
            lambda *args, **kwargs: (
                np.full((2, 3), np.nan, dtype=np.float64),
                np.ones((20, 1), dtype=np.uint8),
            ),
        )
        out_aff_nan = cmc.estimate(small_0, frame_id=5, ts_ms=132)
        assert np.allclose(out_aff_nan, identity)
        assert cmc.last_fallback_reason == "invalid_affine"

    # 7b-2. estimateAffinePartial2D returning finite matrix with det <= 1e-6 -> "invalid_affine".
    for bad_det_matrix in (
        np.array([[1e-3, 0.0, 0.0], [0.0, 1e-3, 0.0]], dtype=np.float64),  # det == 1e-6
        np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),  # det == -1.0
    ):
        with monkeypatch.context() as mp:
            mp.setattr(
                cv2,
                "estimateAffinePartial2D",
                lambda *args, mat=bad_det_matrix, **kwargs: (
                    mat.copy(),
                    np.ones((20, 1), dtype=np.uint8),
                ),
            )
            next_fid = 6 if bad_det_matrix[0, 0] > 0 else 7
            next_ts = 165 if next_fid == 6 else 198
            next_img = small_1 if next_fid == 6 else small_0
            out_det = cmc.estimate(next_img, frame_id=next_fid, ts_ms=next_ts)
            assert np.allclose(out_det, identity)
            assert cmc.last_fallback_reason == "invalid_affine"

    # 7c. 2D (H, W) uint8 grayscale and 4-channel BGRA uint8 frames are accepted cleanly.
    cmc_gray = SparseOpticalFlowCMC(downscale=1)
    g0 = cv2.cvtColor(small_0, cv2.COLOR_BGR2GRAY)
    g1 = np.roll(g0, shift=5, axis=1)
    g0_mut = g0.copy()
    assert np.allclose(cmc_gray.estimate(g0_mut, frame_id=1, ts_ms=0), identity)
    g0_mut[:] = 0  # Ensure internal _prev_gray was copied, not aliased to caller buffer.
    m_gray = cmc_gray.estimate(g1, frame_id=2, ts_ms=33)
    assert cmc_gray.last_fallback_reason is None
    assert abs(float(m_gray[0, 2]) - 5.0) < 1.0

    bgra_0 = cv2.cvtColor(small_0, cv2.COLOR_BGR2BGRA)
    bgra_1 = cv2.cvtColor(np.roll(small_0, shift=-4, axis=0), cv2.COLOR_BGR2BGRA)
    cmc_gray.reset()
    _ = cmc_gray.estimate(bgra_0, frame_id=1, ts_ms=0)
    m_bgra = cmc_gray.estimate(bgra_1, frame_id=2, ts_ms=33)
    assert cmc_gray.last_fallback_reason is None
    assert abs(float(m_bgra[1, 2]) + 4.0) < 1.0

    # 8. Excessive shift & invalid scale -> "invalid_affine".
    cmc_strict = SparseOpticalFlowCMC(downscale=1, max_translation_ratio=0.05, min_scale=0.95, max_scale=1.05)
    big_bg = _make_textured_background(300, 380, seed=11)
    f0 = big_bg[40:280, 40:360].copy()
    f_big_shift = big_bg[40:280, 10:330].copy()  # shift tx=30 (> 0.05 * 320 = 16 px)
    _ = cmc_strict.estimate(f0, frame_id=1, ts_ms=0)
    out_shift = cmc_strict.estimate(f_big_shift, frame_id=2, ts_ms=33)
    assert np.allclose(out_shift, identity)
    assert cmc_strict.last_fallback_reason == "invalid_affine"

    # Excessive scale (0.70 < min_scale=0.95) -> "invalid_affine".
    f_shrink = cv2.warpAffine(
        f0,
        np.array([[0.70, 0.0, 0.0], [0.0, 0.70, 0.0]], dtype=np.float64),
        (320, 240),
        borderMode=cv2.BORDER_REFLECT_101,
    )
    cmc_strict.reset()
    _ = cmc_strict.estimate(f0, frame_id=1, ts_ms=0)
    out_scale = cmc_strict.estimate(f_shrink, frame_id=2, ts_ms=33)
    assert np.allclose(out_scale, identity)
    assert cmc_strict.last_fallback_reason == "invalid_affine"

    # 9. reset() allows starting fresh at frame_id=1, ts_ms=0 cleanly.
    cmc_strict.reset()
    assert cmc_strict.last_fallback_reason is None
    assert np.allclose(cmc_strict.estimate(f0, frame_id=1, ts_ms=0), identity)
    assert cmc_strict.last_fallback_reason is None


def test_cmc_parameter_bounds_and_pickle_free_cache_roundtrip(tmp_path: Path) -> None:
    # Parameter bounds & bool / non-finite rejections on CMCConfig & SparseOpticalFlowCMC.
    for bad_bool in (True, False, np.bool_(True)):
        for field in (
            "downscale",
            "max_corners",
            "quality_level",
            "min_distance",
            "block_size",
            "mask_margin_px",
            "mask_conf_threshold",
            "min_features",
            "min_inliers",
            "ransac_reproj_threshold",
            "min_scale",
            "max_scale",
            "max_translation_ratio",
            "max_gap_ms",
        ):
            with pytest.raises(TypeError):
                CMCConfig(**{field: bad_bool})  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                SparseOpticalFlowCMC(**{field: bad_bool})  # type: ignore[arg-type]

    for bad_kwargs in (
        {"downscale": 0},
        {"downscale": -1},
        {"downscale": 1.5},
        {"max_corners": 1},
        {"quality_level": 0.0},
        {"quality_level": 1.0},
        {"quality_level": -0.1},
        {"quality_level": float("nan")},
        {"min_distance": -0.1},
        {"min_distance": float("inf")},
        {"block_size": 0},
        {"mask_margin_px": -1},
        {"mask_conf_threshold": -0.01},
        {"mask_conf_threshold": 1.01},
        {"mask_conf_threshold": float("nan")},
        {"min_features": 1},
        {"min_inliers": 1},
        {"ransac_reproj_threshold": 0.0},
        {"ransac_reproj_threshold": -1.0},
        {"ransac_reproj_threshold": float("inf")},
        {"min_scale": 0.0},
        {"min_scale": -0.5},
        {"min_scale": 1.2, "max_scale": 1.0},
        {"max_scale": float("inf")},
        {"max_translation_ratio": 0.0},
        {"max_translation_ratio": -0.2},
        {"max_translation_ratio": float("nan")},
        {"max_gap_ms": -1},
    ):
        with pytest.raises(ValueError):
            CMCConfig(**bad_kwargs)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            SparseOpticalFlowCMC(**bad_kwargs)  # type: ignore[arg-type]

    # Boundary values that must succeed.
    cfg_edge = CMCConfig(
        downscale=1,
        max_corners=2,
        quality_level=0.5,
        min_distance=0.0,
        block_size=1,
        mask_margin_px=0,
        mask_conf_threshold=0.0,
        min_features=2,
        min_inliers=2,
        ransac_reproj_threshold=0.1,
        min_scale=1.0,
        max_scale=1.0,
        max_translation_ratio=0.01,
        max_gap_ms=0,
    )
    assert SparseOpticalFlowCMC(cfg_edge).config == cfg_edge
    with pytest.raises(ValueError):
        SparseOpticalFlowCMC.from_config({"unknown_param": 1})

    # Verify 16-field meta_dict and pickle-free cache roundtrip.
    cmc = SparseOpticalFlowCMC()
    meta = cmc.meta_dict("063a048ee68f033f")
    expected_fields = {
        "cmc_version",
        "detector_cache_key",
        "downscale",
        "max_corners",
        "quality_level",
        "min_distance",
        "block_size",
        "mask_margin_px",
        "mask_conf_threshold",
        "min_features",
        "min_inliers",
        "ransac_reproj_threshold",
        "min_scale",
        "max_scale",
        "max_translation_ratio",
        "max_gap_ms",
    }
    assert set(meta.keys()) == expected_fields
    assert len(meta) == 16
    assert meta["cmc_version"] == 1
    assert meta["detector_cache_key"] == "063a048ee68f033f"

    cache = SparseOpticalFlowCMCCache(tmp_path, expected_meta=meta)
    assert len(cache.cache_key) == 16
    assert cache.exists("uav0000086_00000_v") is False

    # Changing any of the 16 fields changes cache_key.
    for key_to_tweak, new_val in (
        ("detector_cache_key", "ffffffffffffffff"),
        ("downscale", 4),
        ("max_corners", 50),
        ("quality_level", 0.05),
        ("min_distance", 5.0),
        ("block_size", 5),
        ("mask_margin_px", 4),
        ("mask_conf_threshold", 0.30),
        ("min_features", 12),
        ("min_inliers", 6),
        ("ransac_reproj_threshold", 2.0),
        ("min_scale", 0.90),
        ("max_scale", 1.10),
        ("max_translation_ratio", 0.25),
        ("max_gap_ms", 500),
    ):
        other = SparseOpticalFlowCMCCache(tmp_path, expected_meta={**meta, key_to_tweak: new_val})
        assert other.cache_key != cache.cache_key

    warps = np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.99, -0.02, 5.5], [0.02, 0.99, -3.25]],
            [[1.01, 0.01, -2.0], [-0.01, 1.01, 1.0]],
        ],
        dtype=np.float32,
    )
    saved_path = cache.save_sequence("uav0000086_00000_v", warps, meta)
    assert saved_path == tmp_path / f"cmc_{cache.cache_key}" / "uav0000086_00000_v.npz"
    assert saved_path.is_file()
    assert cache.exists("uav0000086_00000_v") is True

    with np.load(saved_path, allow_pickle=False) as arc:
        assert set(arc.files) == {"warps", "meta_json"}
        assert arc["warps"].dtype == np.float32
        assert arc["meta_json"].dtype == np.uint8

    loaded = cache.load_sequence("uav0000086_00000_v", expected_seq_length=3)
    assert loaded.dtype == np.float32
    assert loaded.shape == (3, 2, 3)
    assert np.allclose(loaded, warps)

    with pytest.raises(FileNotFoundError):
        cache.load_sequence("missing_seq")

    with pytest.raises(ValueError):
        cache.load_sequence("uav0000086_00000_v", expected_seq_length=4)

    # Reject non-float32 / non-finite / wrong-shape warps on save.
    with pytest.raises(ValueError):
        cache.save_sequence("bad_dtype", warps.astype(np.float64), meta)
    with pytest.raises(ValueError):
        cache.save_sequence("bad_shape", np.zeros((3, 3, 3), dtype=np.float32), meta)
    bad_nan = warps.copy()
    bad_nan[1, 0, 2] = np.nan
    with pytest.raises(ValueError):
        cache.save_sequence("bad_nan", bad_nan, meta)

    # Tamper .npz payloads and verify strict load_sequence rejections.
    valid_meta_bytes = np.frombuffer(
        json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        dtype=np.uint8,
    )
    tampered_path = tmp_path / f"cmc_{cache.cache_key}" / "tampered.npz"

    # 1) Wrong meta value & bool spoofing (cmc_version: True == 1 in Python!)
    for bad_meta in (
        {**meta, "downscale": 4},
        {**meta, "cmc_version": True},
        {k: v for k, v in meta.items() if k != "max_gap_ms"},
        {**meta, "extra_field": 1},
    ):
        np.savez(
            tampered_path,
            warps=warps,
            meta_json=np.frombuffer(json.dumps(bad_meta).encode("utf-8"), dtype=np.uint8),
        )
        with pytest.raises(ValueError):
            cache.load_sequence("tampered")

    # 2) Wrong warps dtype (float64) & wrong shape & non-finite values.
    np.savez(tampered_path, warps=warps.astype(np.float64), meta_json=valid_meta_bytes)
    with pytest.raises(ValueError):
        cache.load_sequence("tampered")

    np.savez(tampered_path, warps=np.zeros((3, 2, 2), dtype=np.float32), meta_json=valid_meta_bytes)
    with pytest.raises(ValueError):
        cache.load_sequence("tampered")

    bad_inf = warps.copy()
    bad_inf[2, 1, 2] = np.inf
    np.savez(tampered_path, warps=bad_inf, meta_json=valid_meta_bytes)
    with pytest.raises(ValueError):
        cache.load_sequence("tampered")


def test_mod_gate_warmup_quiet_skip_safety_refresh_and_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Parameter bounds & bool/type checks.
    for bad_non_bool in (1, 0, "true", None):
        with pytest.raises(TypeError):
            MOG2MotionGate(enabled=bad_non_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            MOG2MotionGate(detect_shadows=bad_non_bool)  # type: ignore[arg-type]

    for bad_bool in (True, False, np.bool_(True)):
        for field in (
            "downscale_width",
            "history",
            "var_threshold",
            "learning_rate",
            "motion_ratio_threshold",
            "warmup_frames",
            "min_quiet_frames",
            "max_skip_frames",
        ):
            with pytest.raises(TypeError):
                MOG2MotionGate(**{field: bad_bool})  # type: ignore[arg-type]

    for bad_kwargs in (
        {"downscale_width": 15},
        {"downscale_width": 0},
        {"history": 0},
        {"var_threshold": 0.0},
        {"var_threshold": -1.0},
        {"var_threshold": float("nan")},
        {"learning_rate": -0.5},
        {"learning_rate": -2.0},
        {"learning_rate": 1.01},
        {"learning_rate": float("inf")},
        {"motion_ratio_threshold": -0.01},
        {"motion_ratio_threshold": 1.01},
        {"motion_ratio_threshold": float("nan")},
        {"warmup_frames": -1},
        {"min_quiet_frames": 0},
        {"max_skip_frames": -1},
    ):
        with pytest.raises(ValueError):
            MOG2MotionGate(**bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        MOG2MotionGate.from_config({"unknown_key": 123})

    # 2. Disabled short-circuits immediately to (True, 1.0).
    gate_off = MOG2MotionGate.from_config({"enabled": False, "motion_ratio_threshold": 0.02})
    assert gate_off.enabled is False
    assert gate_off.in_warmup is False
    assert gate_off.motion_ratio_threshold == pytest.approx(0.02)
    static_small = np.full((240, 320, 3), 120, dtype=np.uint8)
    assert gate_off.should_detect(static_small, live_track_count=0) == (True, 1.0)
    assert gate_off.should_detect(None, live_track_count=0) == (True, 1.0)  # type: ignore[arg-type]

    # 3. No upscaling on 320x240; downscales only when W > downscale_width.
    resize_calls: list[tuple[int, int]] = []
    real_resize = cv2.resize

    def _spy_resize(src: np.ndarray, dsize: tuple[int, int], *args: Any, **kwargs: Any) -> np.ndarray:
        resize_calls.append(dsize)
        return real_resize(src, dsize, *args, **kwargs)

    gate_size = MOG2MotionGate(downscale_width=320, warmup_frames=0)
    assert gate_size.in_warmup is False
    with monkeypatch.context() as mp:
        mp.setattr(cv2, "resize", _spy_resize)
        _ = gate_size.should_detect(static_small, live_track_count=0)
        assert resize_calls == []
        _ = gate_size.should_detect(np.full((480, 640, 3), 120, dtype=np.uint8), live_track_count=0)
        assert resize_calls == [(320, 240)]

    # 4. Warmup -> min_quiet_frames -> skip -> max_skip_frames safety refresh -> live_track_count -> reset.
    gate = MOG2MotionGate(
        enabled=True,
        downscale_width=320,
        history=50,
        var_threshold=16.0,
        detect_shadows=True,
        learning_rate=-1.0,
        motion_ratio_threshold=0.01,
        warmup_frames=3,
        min_quiet_frames=2,
        max_skip_frames=2,
    )
    assert gate.enabled is True
    assert gate.in_warmup is True
    assert gate.motion_ratio_threshold == pytest.approx(0.01)

    # Frames 1..3: warmup always detects and keeps in_warmup=True.
    for _ in range(3):
        should_det, ratio = gate.should_detect(static_small, live_track_count=0)
        assert should_det is True
        assert 0.0 <= ratio <= 1.0
        assert gate.in_warmup is True

    # Frame 4: post-warmup quiet #1 (< min_quiet_frames=2) -> detect=True, in_warmup=False.
    should_det_4, ratio_4 = gate.should_detect(static_small, live_track_count=0)
    assert gate.in_warmup is False
    assert ratio_4 < gate.motion_ratio_threshold
    assert should_det_4 is True

    # Frames 5 & 6: quiet #2 & #3 -> skip (False, ratio).
    assert gate.should_detect(static_small, live_track_count=0)[0] is False
    assert gate.should_detect(static_small, live_track_count=0)[0] is False

    # Frame 7: skipped_streak == max_skip_frames (2) -> periodic safety refresh (True, ratio)!
    should_det_7, ratio_7 = gate.should_detect(static_small, live_track_count=0)
    assert should_det_7 is True
    assert ratio_7 < gate.motion_ratio_threshold

    # Frame 8 & 9: skips again before next safety refresh.
    assert gate.should_detect(static_small, live_track_count=0)[0] is False
    assert gate.should_detect(static_small, live_track_count=0)[0] is False

    # live_track_count > 0 holds gate open even on static frame and resets quiet streak.
    assert gate.should_detect(static_small, live_track_count=1)[0] is True
    # Dropping live_track_count back to 0 must wait min_quiet_frames=2 before skipping again.
    assert gate.should_detect(static_small, live_track_count=0)[0] is True
    assert gate.should_detect(static_small, live_track_count=0)[0] is False

    # Active motion (large moving bright patch) opens gate immediately.
    moving = static_small.copy()
    cv2.rectangle(moving, (40, 40), (220, 200), (255, 255, 255), -1)
    should_det_move, ratio_move = gate.should_detect(moving, live_track_count=0)
    assert should_det_move is True
    assert ratio_move >= gate.motion_ratio_threshold

    # detect_shadows=True counts strictly fg_mask == 255, ignoring shadow pixels (127).
    class _ShadowOnlySubtractor:
        def apply(self, frame: np.ndarray, learningRate: float = -1.0) -> np.ndarray:
            return np.full(frame.shape[:2], 127, dtype=np.uint8)

    shadow_gate = MOG2MotionGate(detect_shadows=True, warmup_frames=0)
    with monkeypatch.context() as mp:
        mp.setattr(
            cv2,
            "createBackgroundSubtractorMOG2",
            lambda **kwargs: _ShadowOnlySubtractor(),
        )
        should_det_shadow, ratio_shadow = shadow_gate.should_detect(
            static_small, live_track_count=0
        )
        assert should_det_shadow is True
        assert ratio_shadow == pytest.approx(0.0)

    # Empty frame while enabled returns (True, 1.0) safely.
    assert gate.should_detect(np.zeros((0, 0, 3), dtype=np.uint8), live_track_count=0) == (True, 1.0)

    # Non-uint8 frames (both W <= downscale_width and W > downscale_width) fail safe to (True, 1.0).
    for bad_dtype in (np.float64, np.int32, np.float16, np.bool_):
        for shape in ((240, 320, 3), (480, 640, 3)):
            bad_frame = np.zeros(shape, dtype=bad_dtype)
            assert gate.should_detect(bad_frame, live_track_count=0) == (True, 1.0)
            assert gate.in_warmup is False

    # reset() restores warmup & counters.
    gate.reset()
    assert gate.in_warmup is True
    for _ in range(3):
        assert gate.should_detect(static_small, live_track_count=0)[0] is True
        assert gate.in_warmup is True
    assert gate.should_detect(static_small, live_track_count=0)[0] is True
    assert gate.in_warmup is False


def test_cmc_and_mod_gate_lazy_import_cv2_and_isolation() -> None:
    forbidden = {"eval", "ultralytics", "nats", "fastapi", "common", "supervision"}
    for rel_path in ("tracking/sct/cmc.py", "tracking/sct/mod_gate.py"):
        source = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source)

        # Top-level statements must NOT import cv2.
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                assert all(alias.name.split(".")[0] != "cv2" for alias in stmt.names)
            elif isinstance(stmt, ast.ImportFrom) and stmt.module is not None:
                assert stmt.module.split(".")[0] != "cv2"

        # Nowhere in module may forbidden packages be imported.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden

    # Runtime subprocess verification: importing tracking.sct.cmc and tracking.sct.mod_gate
    # alone (without executing M1's tracking.sct.__init__) does not load cv2.
    code = (
        "import pathlib, sys, types; "
        "pkg_root = pathlib.Path('tracking/sct').resolve(); "
        "t_pkg = types.ModuleType('tracking'); "
        "t_pkg.__path__ = [str(pkg_root.parent)]; "
        "s_pkg = types.ModuleType('tracking.sct'); "
        "s_pkg.__path__ = [str(pkg_root)]; "
        "sys.modules['tracking'] = t_pkg; "
        "sys.modules['tracking.sct'] = s_pkg; "
        "import tracking.types; "
        "from tracking.sct.cmc import CMCConfig, SparseOpticalFlowCMC, SparseOpticalFlowCMCCache; "
        "from tracking.sct.mod_gate import MOG2MotionGate; "
        "cmc = SparseOpticalFlowCMC(); "
        "gate = MOG2MotionGate(enabled=False); "
        "gate.should_detect(None, live_track_count=0); "
        "assert 'cv2' not in sys.modules, 'cv2 loaded eagerly!'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert proc.stdout.strip() == "OK"


def test_cmc_hardening_object_bool_zero_mask_float32_det_cache_key_and_mod_gate_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    # 1. filter_cmc_mask_boxes object-dtype [2.5, np.nan, 2] and bool rejection.
    obj_det = Detection(
        xyxy=np.array(
            [
                [10.0, 10.0, 50.0, 50.0],
                [20.0, 20.0, 60.0, 60.0],
                [30.0, 30.0, 70.0, 70.0],
            ],
            dtype=np.float32,
        ),
        conf=np.array([0.9, 0.9, 0.9], dtype=np.float32),
        cls_id=np.array([2.5, np.nan, 2], dtype=object),
    )
    filtered_obj = filter_cmc_mask_boxes(obj_det, min_conf=0.15)
    assert filtered_obj.shape == (1, 4)
    assert np.allclose(filtered_obj[0], [30.0, 30.0, 70.0, 70.0])

    for bad_cls in (
        [True],
        np.array([True], dtype=object),
        np.array([True], dtype=bool),
    ):
        with pytest.raises(TypeError):
            filter_cmc_mask_boxes(
                Detection(
                    xyxy=np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32),
                    conf=np.array([0.9], dtype=np.float32),
                    cls_id=bad_cls,  # type: ignore[arg-type]
                ),
                min_conf=0.15,
            )

    with pytest.raises(TypeError):
        filter_cmc_mask_boxes(
            Detection(
                xyxy=[[10.0, 20.0, True, 40.0]],  # type: ignore[arg-type]
                conf=np.array([0.9], dtype=np.float32),
                cls_id=np.array([2], dtype=np.int32),
            ),
            min_conf=0.15,
        )

    # _build_bg_mask rejects boolean sequences/object arrays before np.asarray.
    cmc = SparseOpticalFlowCMC.from_config(None)
    assert cmc.config == CMCConfig()
    frame_tex = _make_textured_background(240, 320, seed=17)
    for bad_mask_boxes in (
        [[10.0, 20.0, True, 40.0]],
        np.array([[10.0, 20.0, True, 40.0]], dtype=object),
        np.ones((1, 4), dtype=bool),
    ):
        with pytest.raises(TypeError):
            cmc.estimate(frame_tex, bad_mask_boxes, frame_id=1, ts_ms=0)  # type: ignore[arg-type]

    # 2. All-zero prev_bg_mask on textured frame -> "insufficient_features".
    cmc.reset()
    full_box = np.array([[0.0, 0.0, 320.0, 240.0]], dtype=np.float32)
    assert np.allclose(cmc.estimate(frame_tex, full_box, frame_id=1, ts_ms=0), identity)
    assert cmc.last_fallback_reason is None
    assert np.allclose(cmc.estimate(frame_tex, None, frame_id=2, ts_ms=33), identity)
    assert cmc.last_fallback_reason == "insufficient_features"

    # 3. Post-float32-cast determinant re-verification catches float64 > 1e-6 -> float32 <= 1e-6.
    cmc_tiny = SparseOpticalFlowCMC(downscale=1, min_scale=0.0005, max_scale=1.5)
    frame_tex_2 = _make_textured_background(240, 320, seed=18)
    _ = cmc_tiny.estimate(frame_tex, frame_id=1, ts_ms=0)
    a_edge = 0.00099999998
    c_edge = 0.00000021
    edge_mat64 = np.array([[a_edge, -c_edge, 0.0], [c_edge, a_edge, 0.0]], dtype=np.float64)
    assert float(np.linalg.det(edge_mat64[:, :2])) > 1e-6
    assert float(np.linalg.det(edge_mat64[:, :2].astype(np.float32).astype(np.float64))) <= 1e-6
    with monkeypatch.context() as mp:
        mp.setattr(
            cv2,
            "estimateAffinePartial2D",
            lambda *args, **kwargs: (edge_mat64.copy(), np.ones((20, 1), dtype=np.uint8)),
        )
        out_tiny = cmc_tiny.estimate(frame_tex_2, frame_id=2, ts_ms=33)
        assert np.allclose(out_tiny, identity)
        assert cmc_tiny.last_fallback_reason == "invalid_affine"

    # 4. Explicit cache_key traversal / empty rejection in SparseOpticalFlowCMCCache.__init__.
    meta = cmc.meta_dict("063a048ee68f033f")
    for bad_key in ("", ".", "..", "../evil", "sub/dir", "sub\\dir", "abc..def"):
        with pytest.raises(ValueError):
            SparseOpticalFlowCMCCache(tmp_path, expected_meta=meta, cache_key=bad_key)

    # 5. MOG2MotionGate.from_config(None), detect_shadows=False, and max_skip_frames=0.
    gate_default = MOG2MotionGate.from_config(None)
    assert gate_default.enabled is True

    class _ShadowMask127:
        def apply(self, frame: np.ndarray, learningRate: float = -1.0) -> np.ndarray:
            return np.full(frame.shape[:2], 127, dtype=np.uint8)

    gate_noshadow = MOG2MotionGate(detect_shadows=False, warmup_frames=0)
    with monkeypatch.context() as mp:
        mp.setattr(
            cv2,
            "createBackgroundSubtractorMOG2",
            lambda **kwargs: _ShadowMask127(),
        )
        should_det_ns, ratio_ns = gate_noshadow.should_detect(frame_tex, live_track_count=0)
        assert should_det_ns is True
        assert ratio_ns == pytest.approx(1.0)

    gate_noskip = MOG2MotionGate(
        warmup_frames=0,
        min_quiet_frames=1,
        max_skip_frames=0,
        motion_ratio_threshold=0.05,
    )
    static_img = np.full((120, 160, 3), 100, dtype=np.uint8)
    for _ in range(5):
        should_det_0, _ = gate_noskip.should_detect(static_img, live_track_count=0)
        assert should_det_0 is True
