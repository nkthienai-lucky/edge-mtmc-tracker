"""Unit tests for the scale-proportional 8-state NSA Kalman filter and affine warp."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tracking.sct.kalman as kalman_mod
from tracking.sct.kalman import (
    KalmanConfig,
    ScaleProportionalKalman,
    warp_kalman_state,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_kalman_matrices_scale_quadratically_with_box_dimensions() -> None:
    cfg = KalmanConfig(use_nsa_kalman=False)
    kf = ScaleProportionalKalman(cfg)

    z_large = np.array([100.0, 150.0, 200.0, 100.0], dtype=np.float64)
    z_small = np.array([100.0, 150.0, 20.0, 10.0], dtype=np.float64)

    mean_large, p0_large = kf.initiate(z_large)
    mean_small, p0_small = kf.initiate(z_small)

    assert mean_large.shape == (8,)
    assert p0_large.shape == (8, 8)
    assert np.allclose(mean_large, [100.0, 150.0, 200.0, 100.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(mean_small, [100.0, 150.0, 20.0, 10.0, 0.0, 0.0, 0.0, 0.0])

    # P0 diagonal scales by 10^2 = 100 when (w, h) scales by 10x.
    expected_p0_large = np.diag(
        [
            (2.0 * cfg.sigma_qp * 200.0) ** 2,
            (2.0 * cfg.sigma_qp * 100.0) ** 2,
            (2.0 * cfg.sigma_qs * 200.0) ** 2,
            (2.0 * cfg.sigma_qs * 100.0) ** 2,
            (10.0 * cfg.sigma_qv * 200.0) ** 2,
            (10.0 * cfg.sigma_qv * 100.0) ** 2,
            (10.0 * cfg.sigma_qvs * 200.0) ** 2,
            (10.0 * cfg.sigma_qvs * 100.0) ** 2,
        ]
    )
    assert np.allclose(p0_large, expected_p0_large, rtol=1e-12, atol=1e-12)
    assert np.allclose(np.diag(p0_large) / np.diag(p0_small), np.full(8, 100.0), rtol=1e-12)

    # Q uses pre-predict (w_{k-1}, h_{k-1}) and scales quadratically with (w, h).
    zero_cov = np.zeros((8, 8), dtype=np.float64)
    pre_large = np.array([10.0, 20.0, 200.0, 100.0, 1.0, -1.0, 40.0, 20.0], dtype=np.float64)
    pre_small = np.array([10.0, 20.0, 20.0, 10.0, 1.0, -1.0, 4.0, 2.0], dtype=np.float64)

    _, q_large = kf.predict(pre_large, zero_cov)
    _, q_small = kf.predict(pre_small, zero_cov)

    expected_q_large = np.diag(
        [
            (cfg.sigma_qp * 200.0) ** 2,
            (cfg.sigma_qp * 100.0) ** 2,
            (cfg.sigma_qs * 200.0) ** 2,
            (cfg.sigma_qs * 100.0) ** 2,
            (cfg.sigma_qv * 200.0) ** 2,
            (cfg.sigma_qv * 100.0) ** 2,
            (cfg.sigma_qvs * 200.0) ** 2,
            (cfg.sigma_qvs * 100.0) ** 2,
        ]
    )
    assert np.allclose(q_large, expected_q_large, rtol=1e-12, atol=1e-12)
    assert np.allclose(np.diag(q_large) / np.diag(q_small), np.full(8, 100.0), rtol=1e-12)

    # Specifically confirm Q did NOT use post-predict (240, 120).
    wrong_post_q_diag = np.array(
        [
            (cfg.sigma_qp * 240.0) ** 2,
            (cfg.sigma_qp * 120.0) ** 2,
            (cfg.sigma_qs * 240.0) ** 2,
            (cfg.sigma_qs * 120.0) ** 2,
            (cfg.sigma_qv * 240.0) ** 2,
            (cfg.sigma_qv * 120.0) ** 2,
            (cfg.sigma_qvs * 240.0) ** 2,
            (cfg.sigma_qvs * 120.0) ** 2,
        ]
    )
    assert not np.allclose(np.diag(q_large), wrong_post_q_diag)

    # R_base scales quadratically with prior (w_prior, h_prior), independent of z's (w_z, h_z).
    # With P_prior = I_8 and unscaled R_base, K_diag = 1 / (1 + R_diag), so:
    # R_diag = (z[:4] - x_post[:4]) / (x_post[:4] - x_prior[:4]).
    eye_cov = np.eye(8, dtype=np.float64)
    prior_large = np.array([100.0, 150.0, 200.0, 100.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    prior_small = np.array([100.0, 150.0, 20.0, 10.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    z_shifted_large = np.array([110.0, 160.0, 210.0, 110.0], dtype=np.float64)
    z_shifted_small = np.array([110.0, 160.0, 30.0, 20.0], dtype=np.float64)

    post_large, cov_post_large = kf.update(prior_large, eye_cov, z_shifted_large, conf=0.5)
    post_small, _ = kf.update(prior_small, eye_cov, z_shifted_small, conf=0.5)

    r_diag_large = (z_shifted_large - post_large[:4]) / (post_large[:4] - prior_large[:4])
    r_diag_small = (z_shifted_small - post_small[:4]) / (post_small[:4] - prior_small[:4])
    expected_r_large = np.array(
        [
            (cfg.sigma_p * 200.0) ** 2,
            (cfg.sigma_p * 100.0) ** 2,
            (cfg.sigma_s * 200.0) ** 2,
            (cfg.sigma_s * 100.0) ** 2,
        ]
    )
    assert np.allclose(r_diag_large, expected_r_large, rtol=1e-12, atol=1e-12)
    assert np.allclose(r_diag_large / r_diag_small, np.full(4, 100.0), rtol=1e-12)

    # Changing z's (w_z, h_z) while keeping prior (200, 100) leaves xc, yc update & P_post unchanged.
    z_diff_size = np.array([110.0, 160.0, 20.0, 10.0], dtype=np.float64)
    post_diff_size, cov_post_diff_size = kf.update(prior_large, eye_cov, z_diff_size, conf=0.5)
    assert np.allclose(post_diff_size[:2], post_large[:2], rtol=1e-12, atol=1e-12)
    assert np.allclose(cov_post_diff_size, cov_post_large, rtol=1e-12, atol=1e-12)


def test_nsa_kalman_adapts_step_by_confidence_and_clips_alpha() -> None:
    prior = np.array([100.0, 100.0, 50.0, 50.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cov = np.eye(8, dtype=np.float64)
    z = np.array([120.0, 110.0, 60.0, 55.0], dtype=np.float64)

    kf_nsa = ScaleProportionalKalman(KalmanConfig(use_nsa_kalman=True))
    post_high, cov_high = kf_nsa.update(prior, cov, z, conf=0.90)
    post_low, cov_low = kf_nsa.update(prior, cov, z, conf=0.20)

    # Higher confidence pulls state closer to z and tightens posterior covariance.
    assert abs(post_high[0] - z[0]) < abs(post_low[0] - z[0])
    assert abs(post_high[2] - z[2]) < abs(post_low[2] - z[2])
    assert np.all(np.diag(cov_high)[:4] < np.diag(cov_low)[:4])

    # Unclipped intermediate confidences: conf=0.80 (alpha=0.25) vs conf=0.25 (alpha=3.0).
    post_080, _ = kf_nsa.update(prior, cov, z, conf=0.80)
    post_025, _ = kf_nsa.update(prior, cov, z, conf=0.25)
    alpha_080 = (z[0] - post_080[0]) / (post_080[0] - prior[0]) / ((0.05 * 50.0) ** 2)
    alpha_025 = (z[0] - post_025[0]) / (post_025[0] - prior[0]) / ((0.05 * 50.0) ** 2)
    assert alpha_080 == pytest.approx(0.25, rel=1e-12)
    assert alpha_025 == pytest.approx(3.0, rel=1e-12)

    # Lower clip alpha_min=0.15: (1 - 0.99)/0.99 = 0.0101 -> clipped to 0.15 (matches conf=1.0).
    post_099, cov_099 = kf_nsa.update(prior, cov, z, conf=0.99)
    post_100, cov_100 = kf_nsa.update(prior, cov, z, conf=1.0)
    alpha_099 = (z[0] - post_099[0]) / (post_099[0] - prior[0]) / ((0.05 * 50.0) ** 2)
    assert alpha_099 == pytest.approx(0.15, rel=1e-12)
    assert np.allclose(post_099, post_100, rtol=1e-12, atol=1e-12)
    assert np.allclose(cov_099, cov_100, rtol=1e-12, atol=1e-12)

    # Upper clip alpha_max=4.0: (1 - 0.10)/0.10 = 9.0 -> clipped to 4.0 (matches conf=0.0).
    post_010, cov_010 = kf_nsa.update(prior, cov, z, conf=0.10)
    post_000, cov_000 = kf_nsa.update(prior, cov, z, conf=0.0)
    alpha_010 = (z[0] - post_010[0]) / (post_010[0] - prior[0]) / ((0.05 * 50.0) ** 2)
    assert alpha_010 == pytest.approx(4.0, rel=1e-12)
    assert np.allclose(post_010, post_000, rtol=1e-12, atol=1e-12)
    assert np.allclose(cov_010, cov_000, rtol=1e-12, atol=1e-12)

    # When use_nsa_kalman=False, confidence does not alter R_base (alpha=1.0, i.e. conf=0.5).
    kf_fixed = ScaleProportionalKalman(KalmanConfig(use_nsa_kalman=False))
    fixed_high, cov_fixed_high = kf_fixed.update(prior, cov, z, conf=0.90)
    fixed_low, cov_fixed_low = kf_fixed.update(prior, cov, z, conf=0.20)
    nsa_half, cov_nsa_half = kf_nsa.update(prior, cov, z, conf=0.50)
    assert np.allclose(fixed_high, fixed_low, rtol=1e-12, atol=1e-12)
    assert np.allclose(cov_fixed_high, cov_fixed_low, rtol=1e-12, atol=1e-12)
    assert np.allclose(fixed_high, nsa_half, rtol=1e-12, atol=1e-12)
    assert np.allclose(cov_fixed_high, cov_nsa_half, rtol=1e-12, atol=1e-12)

    # Non-finite conf raises ValueError; bool conf raises TypeError.
    for bad_conf in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            kf_nsa.update(prior, cov, z, conf=bad_conf)
    for bool_conf in (True, False, np.bool_(True)):
        with pytest.raises(TypeError):
            kf_nsa.update(prior, cov, z, conf=bool_conf)  # type: ignore[arg-type]


def test_joseph_form_preserves_psd_over_500_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(20261208)
    kf = ScaleProportionalKalman(KalmanConfig(use_nsa_kalman=True))

    mean, cov = kf.initiate(np.array([200.0, 150.0, 40.0, 60.0], dtype=np.float64))
    for step in range(500):
        is_coasting = 15 <= (step % 30) < 22
        mean, cov = kf.predict(mean, cov, is_lost=is_coasting)
        if not is_coasting:
            noise = rng.normal(loc=0.0, scale=[1.5, 1.5, 1.0, 1.2])
            true_z = np.array(
                [
                    200.0 + 1.5 * step,
                    150.0 + 0.4 * step,
                    40.0 + 0.05 * np.sin(step * 0.1),
                    60.0 + 0.05 * np.cos(step * 0.1),
                ],
                dtype=np.float64,
            )
            conf = 0.99 if step % 3 == 0 else (0.12 if step % 3 == 1 else 0.65)
            mean, cov = kf.update(mean, cov, true_z + noise, conf=conf)

        assert np.isfinite(mean).all()
        assert np.isfinite(cov).all()
        assert np.max(np.abs(cov - cov.T)) < 1e-8
        assert float(np.linalg.eigvalsh(cov).min()) >= 0.0

    # Also verify LinAlgError regularization (1e-6 * I) and pinv fallback in update().
    calls = {"count": 0}
    real_solve = np.linalg.solve

    def _fail_once_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        calls["count"] += 1
        if calls["count"] == 1:
            raise np.linalg.LinAlgError("simulated singular S")
        return real_solve(a, b)

    monkeypatch.setattr(kalman_mod.np.linalg, "solve", _fail_once_solve)
    z_fallback = np.array([210.0, 155.0, 42.0, 61.0], dtype=np.float64)
    m_reg, c_reg = kf.update(mean, cov, z_fallback, conf=0.8)
    assert calls["count"] == 2
    assert np.isfinite(m_reg).all()
    assert np.max(np.abs(c_reg - c_reg.T)) < 1e-8
    assert float(np.linalg.eigvalsh(c_reg).min()) >= 0.0

    def _always_fail_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        raise np.linalg.LinAlgError("simulated persistent singular S")

    monkeypatch.setattr(kalman_mod.np.linalg, "solve", _always_fail_solve)
    m_pinv, c_pinv = kf.update(mean, cov, z_fallback, conf=0.8)
    assert np.isfinite(m_pinv).all()
    assert np.max(np.abs(c_pinv - c_pinv.T)) < 1e-8
    assert float(np.linalg.eigvalsh(c_pinv).min()) >= 0.0


def test_kalman_coasting_arrests_negative_width_velocity_at_boundary() -> None:
    kf = ScaleProportionalKalman(KalmanConfig(coasting_velocity_damping=0.5))

    # Damping applied ONCE BEFORE F @ x when is_lost=True.
    mean_init = np.array([50.0, 60.0, 10.0, 12.0, 2.0, -1.0, -4.0, -2.0], dtype=np.float64)
    cov_init = np.eye(8, dtype=np.float64)
    mean_snapshot = mean_init.copy()
    cov_snapshot = cov_init.copy()

    lost_mean, _ = kf.predict(mean_init, cov_init, is_lost=True)
    assert np.array_equal(mean_init, mean_snapshot)
    assert np.array_equal(cov_init, cov_snapshot)
    assert lost_mean[6] == pytest.approx(-2.0)
    assert lost_mean[7] == pytest.approx(-1.0)
    assert lost_mean[2] == pytest.approx(8.0)  # 10.0 + (-2.0)
    assert lost_mean[3] == pytest.approx(11.0)  # 12.0 + (-1.0)
    assert lost_mean[0] == pytest.approx(52.0)
    assert lost_mean[1] == pytest.approx(59.0)

    # is_lost=False does NOT damp (vw, vh).
    active_mean, _ = kf.predict(mean_init, cov_init, is_lost=False)
    assert active_mean[6] == pytest.approx(-4.0)
    assert active_mean[7] == pytest.approx(-2.0)
    assert active_mean[2] == pytest.approx(6.0)
    assert active_mean[3] == pytest.approx(10.0)

    # Hitting boundary exactly at w == 1.0 still arrests negative vw (<= 1.0 check).
    exact_boundary_state = np.array(
        [50.0, 60.0, 2.0, 2.0, 0.0, 0.0, -1.0, -1.5],
        dtype=np.float64,
    )
    b_mean, _ = kf.predict(exact_boundary_state, cov_init, is_lost=False)
    assert b_mean[2] == 1.0
    assert b_mean[3] == 1.0
    assert b_mean[6] == 0.0
    assert b_mean[7] == 0.0

    # Positive (vw, vh) at w=1.0 is NOT cleared.
    growing_state = np.array([50.0, 60.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.25], dtype=np.float64)
    g_mean, _ = kf.predict(growing_state, cov_init, is_lost=False)
    assert g_mean[2] == pytest.approx(1.5)
    assert g_mean[3] == pytest.approx(1.25)
    assert g_mean[6] == pytest.approx(0.5)
    assert g_mean[7] == pytest.approx(0.25)

    # Over 50 lost steps with strong negative velocity, w and h never fall below 1.0 or go NaN.
    mean_50 = np.array([100.0, 100.0, 5.0, 4.0, 1.0, 1.0, -10.0, -8.0], dtype=np.float64)
    cov_50 = np.eye(8, dtype=np.float64)
    for _ in range(50):
        mean_50, cov_50 = kf.predict(mean_50, cov_50, is_lost=True)
        assert np.isfinite(mean_50).all()
        assert np.isfinite(cov_50).all()
        assert mean_50[2] >= 1.0
        assert mean_50[3] >= 1.0
        assert mean_50[6] >= 0.0
        assert mean_50[7] >= 0.0
        assert float(np.linalg.eigvalsh(cov_50).min()) >= 0.0
    assert mean_50[2] == 1.0
    assert mean_50[3] == 1.0
    assert mean_50[6] == 0.0
    assert mean_50[7] == 0.0


def test_warp_kalman_state_transforms_mean_and_covariance_and_rejects_singular() -> None:
    mean = np.array([10.0, 20.0, 40.0, 20.0, 3.0, -4.0, 2.0, -1.0], dtype=np.float64)
    cov = np.diag([2.0, 3.0, 4.0, 5.0, 0.5, 0.6, 0.7, 0.8])
    cov[0, 1] = cov[1, 0] = 0.4
    cov[0, 4] = cov[4, 0] = 0.25

    # Pure translation: shifts (xc, yc) only; leaves (w, h), velocities, and cov intact.
    warp_trans = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0]], dtype=np.float64)
    m_t, c_t = warp_kalman_state(mean, cov, warp_trans)
    assert np.allclose(m_t, [22.0, 12.0, 40.0, 20.0, 3.0, -4.0, 2.0, -1.0], rtol=1e-12)
    assert np.allclose(c_t, cov, rtol=1e-12, atol=1e-12)

    # Rotation + uniform scale + translation: A = s * R(theta).
    theta = np.deg2rad(30.0)
    scale = 1.2
    rot = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    mat_a = scale * rot
    tx, ty = 15.0, -10.0
    warp_sim = np.column_stack((mat_a, np.array([tx, ty], dtype=np.float64)))

    m_s, c_s = warp_kalman_state(mean, cov, warp_sim)
    expected_xy = mat_a @ mean[:2] + np.array([tx, ty])
    expected_wh = scale * mean[2:4]
    expected_vxy = mat_a @ mean[4:6]
    expected_vwh = scale * mean[6:8]
    expected_m = np.concatenate((expected_xy, expected_wh, expected_vxy, expected_vwh))
    assert np.allclose(m_s, expected_m, rtol=1e-12, atol=1e-12)

    g_mat = np.zeros((8, 8), dtype=np.float64)
    g_mat[0:2, 0:2] = mat_a
    g_mat[2:4, 2:4] = scale * np.eye(2)
    g_mat[4:6, 4:6] = mat_a
    g_mat[6:8, 6:8] = scale * np.eye(2)
    expected_c = g_mat @ cov @ g_mat.T
    expected_c = 0.5 * (expected_c + expected_c.T)
    assert np.allclose(c_s, expected_c, rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(c_s - c_s.T)) < 1e-12
    assert float(np.linalg.eigvalsh(c_s).min()) >= 0.0

    # Near-identity (< 1e-7) short-circuits matrix multiplication.
    near_id = np.array([[1.0 + 1e-8, 0.0, -1e-8], [0.0, 1.0 - 1e-8, 1e-8]], dtype=np.float64)
    m_nid, c_nid = warp_kalman_state(mean, cov, near_id)
    assert np.array_equal(m_nid, mean)
    assert np.array_equal(c_nid, cov)
    assert m_nid is not mean
    assert c_nid is not cov

    # Reject singular, near-singular (det <= 1e-6), reflection (det < 0), bad shape, and non-finite.
    bad_warps = [
        np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], dtype=np.float64),  # det == 0
        np.array([[1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0]], dtype=np.float64),  # det == 1e-8 <= 1e-6
        np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64),  # reflection det == -1
        np.array([[1.0, 0.0, np.nan], [0.0, 1.0, 0.0]], dtype=np.float64),
        np.array([[1.0, 0.0, np.inf], [0.0, 1.0, 0.0]], dtype=np.float64),
        np.eye(3, dtype=np.float64),
        np.eye(2, dtype=np.float64),
        np.zeros((6,), dtype=np.float64),
    ]
    for bad in bad_warps:
        with pytest.raises(ValueError):
            warp_kalman_state(mean, cov, bad)


def test_mean_conversions_to_xyxy_and_bbox_xywh_foot() -> None:
    kf = ScaleProportionalKalman()
    mean = np.array([100.0, 200.0, 30.0, 50.0, 1.0, 2.0, 0.0, 0.0], dtype=np.float64)

    xyxy = kf.mean_to_xyxy(mean)
    assert xyxy.shape == (4,)
    assert xyxy.dtype == np.float64
    assert np.allclose(xyxy, [85.0, 175.0, 115.0, 225.0], rtol=1e-12)

    bbox_xywh, foot_xy = kf.mean_to_bbox_xywh_and_foot(mean)
    assert bbox_xywh == pytest.approx((85.0, 175.0, 30.0, 50.0))
    assert foot_xy == pytest.approx((100.0, 225.0))
    assert all(type(v) is float for v in bbox_xywh)
    assert all(type(v) is float for v in foot_xy)

    with pytest.raises(ValueError):
        kf.mean_to_xyxy(np.zeros((4,), dtype=np.float64))
    with pytest.raises(ValueError):
        kf.mean_to_bbox_xywh_and_foot(np.array([np.nan, 0, 1, 1, 0, 0, 0, 0]))
    with pytest.raises(TypeError):
        kf.mean_to_xyxy(np.ones((8,), dtype=bool))


def test_clamp_uniformity_and_validation_rejects_bool_and_bad_bounds() -> None:
    kf = ScaleProportionalKalman(KalmanConfig(coasting_velocity_damping=0.5))

    # 1. initiate clamps w, h <= 1.0 -> 1.0 before computing P0.
    m_init, p0 = kf.initiate(np.array([10.0, 20.0, 0.2, -3.0], dtype=np.float64))
    assert m_init[2] == 1.0 and m_init[3] == 1.0
    _, p0_unit = kf.initiate(np.array([10.0, 20.0, 1.0, 1.0], dtype=np.float64))
    assert np.allclose(p0, p0_unit, rtol=1e-12, atol=1e-12)

    # 2. predict clamps w, h <= 1.0 -> 1.0 and zeroes negative vw, vh.
    m_pred, _ = kf.predict(
        np.array([10.0, 20.0, 1.0, 1.0, 0.0, 0.0, -0.5, -0.5], dtype=np.float64),
        np.eye(8, dtype=np.float64),
        is_lost=False,
    )
    assert m_pred[2] == 1.0 and m_pred[3] == 1.0
    assert m_pred[6] == 0.0 and m_pred[7] == 0.0

    # 3. update clamps w, h <= 1.0 -> 1.0 and zeroes negative vw, vh.
    cov_coupled = np.eye(8, dtype=np.float64)
    cov_coupled[2, 6] = cov_coupled[6, 2] = 0.8
    cov_coupled[3, 7] = cov_coupled[7, 3] = 0.8
    m_upd, _ = kf.update(
        np.array([10.0, 20.0, 1.1, 1.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        cov_coupled,
        np.array([10.0, 20.0, 0.1, 0.1], dtype=np.float64),
        conf=0.9,
    )
    assert m_upd[2] == 1.0 and m_upd[3] == 1.0
    assert m_upd[6] == 0.0 and m_upd[7] == 0.0

    # 4. warp_kalman_state clamps w, h <= 1.0 -> 1.0 and zeroes negative vw, vh (both scaled & near-id).
    warp_shrink = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=np.float64)
    m_warp, _ = warp_kalman_state(
        np.array([10.0, 20.0, 2.0, 1.5, 0.0, 0.0, -4.0, -3.0], dtype=np.float64),
        np.eye(8, dtype=np.float64),
        warp_shrink,
    )
    assert m_warp[2] == 1.0 and m_warp[3] == 1.0
    assert m_warp[6] == 0.0 and m_warp[7] == 0.0

    m_warp_id, _ = warp_kalman_state(
        np.array([10.0, 20.0, 0.8, 1.0, 0.0, 0.0, -2.0, -1.0], dtype=np.float64),
        np.eye(8, dtype=np.float64),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    )
    assert m_warp_id[2] == 1.0 and m_warp_id[3] == 1.0
    assert m_warp_id[6] == 0.0 and m_warp_id[7] == 0.0

    # Bool / np.bool_ rejection on KalmanConfig and inputs.
    for bad_bool in (True, False, np.bool_(True)):
        with pytest.raises(TypeError):
            KalmanConfig(nsa_alpha_min=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            KalmanConfig(nsa_alpha_max=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            KalmanConfig(coasting_velocity_damping=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            KalmanConfig(sigma_p=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            KalmanConfig(sigma_qv=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            kf.predict(
                np.zeros(8),
                np.eye(8),
                coasting_velocity_damping=bad_bool,  # type: ignore[arg-type]
            )

    with pytest.raises(TypeError):
        KalmanConfig(use_nsa_kalman=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        kf.initiate(np.array([True, False, True, False]))
    with pytest.raises(TypeError):
        kf.predict(np.ones(8, dtype=bool), np.eye(8))
    with pytest.raises(TypeError):
        kf.predict(np.zeros(8), np.eye(8, dtype=bool))
    with pytest.raises(TypeError):
        warp_kalman_state(np.zeros(8), np.eye(8), np.ones((2, 3), dtype=bool))

    # Bounds checks on KalmanConfig and predict kwargs.
    for bad_cfg_kwargs in (
        {"nsa_alpha_min": 0.0},
        {"nsa_alpha_min": -0.1},
        {"nsa_alpha_min": 2.0, "nsa_alpha_max": 1.0},
        {"nsa_alpha_max": float("inf")},
        {"coasting_velocity_damping": 0.0},
        {"coasting_velocity_damping": 1.1},
        {"sigma_p": 0.0},
        {"sigma_s": -0.01},
        {"sigma_qp": -0.01},
        {"sigma_qs": -0.01},
        {"sigma_qv": -0.01},
        {"sigma_qvs": float("nan")},
    ):
        with pytest.raises(ValueError):
            KalmanConfig(**bad_cfg_kwargs)  # type: ignore[arg-type]

    for bad_damp in (0.0, -0.5, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            kf.predict(np.zeros(8), np.eye(8), coasting_velocity_damping=bad_damp)

    # kalman.py depends strictly on stdlib (dataclasses, math) and numpy.
    source = (_REPO_ROOT / "tracking" / "sct" / "kalman.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots <= {"__future__", "cv_edge_sdk", "dataclasses", "math", "numpy"}


def test_kalman_hardening_bool_negative_zero_damping_override_det_and_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kf = ScaleProportionalKalman(KalmanConfig(coasting_velocity_damping=0.5))

    # 1. 0-D bool ndarray & mixed Python lists/object arrays rejected with TypeError before np.asarray.
    bad_z_inputs: list[Any] = [
        np.array(True),
        [10.0, 20.0, True, 40.0],
        [10.0, 20.0, np.bool_(False), 40.0],
        np.array([10.0, 20.0, True, 40.0], dtype=object),
    ]
    for bad_z in bad_z_inputs:
        with pytest.raises(TypeError):
            kf.initiate(bad_z)
        with pytest.raises(TypeError):
            kf.update(np.zeros(8), np.eye(8), bad_z, conf=0.8)

    bad_mean_inputs: list[Any] = [
        np.array(True),
        [10.0, 20.0, 30.0, 40.0, 0.0, 0.0, True, 0.0],
        np.array([10.0, 20.0, 30.0, 40.0, 0.0, 0.0, False, 0.0], dtype=object),
    ]
    for bad_mean in bad_mean_inputs:
        with pytest.raises(TypeError):
            kf.predict(bad_mean, np.eye(8))
        with pytest.raises(TypeError):
            warp_kalman_state(bad_mean, np.eye(8), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    with pytest.raises(TypeError):
        warp_kalman_state(
            np.zeros(8),
            np.eye(8),
            [[1.0, 0.0, True], [0.0, 1.0, 0.0]],  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        KalmanConfig(sigma_p=np.array(True))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        kf.predict(np.zeros(8), np.eye(8), coasting_velocity_damping=np.array(True))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        kf.update(
            np.zeros(8),
            np.eye(8),
            np.array([10.0, 20.0, 30.0, 40.0]),
            conf=np.array(True),  # type: ignore[arg-type]
        )

    # 2. -0.0 velocity sign normalization when clamped at w, h <= 1.0.
    neg_zero_state = np.array([10.0, 20.0, 1.0, 0.5, 0.0, 0.0, -0.0, -0.0], dtype=np.float64)
    m_nz, _ = kf.predict(neg_zero_state, np.eye(8), is_lost=False)
    assert m_nz[2] == 1.0 and m_nz[3] == 1.0
    assert m_nz[6] == 0.0 and math.copysign(1.0, float(m_nz[6])) == 1.0
    assert m_nz[7] == 0.0 and math.copysign(1.0, float(m_nz[7])) == 1.0

    # 3. Non-default coasting_velocity_damping override in predict() applies without mutating config.
    state_damp = np.array([50.0, 60.0, 20.0, 20.0, 1.0, 1.0, -4.0, -8.0], dtype=np.float64)
    m_override, _ = kf.predict(state_damp, np.eye(8), is_lost=True, coasting_velocity_damping=0.25)
    assert m_override[6] == pytest.approx(-1.0)
    assert m_override[7] == pytest.approx(-2.0)
    assert m_override[2] == pytest.approx(19.0)
    assert m_override[3] == pytest.approx(18.0)
    assert kf.config.coasting_velocity_damping == pytest.approx(0.5)

    # 4. Exact det == 1e-6 boundary vs > 1e-6 and S + 1e-6 * I regularization matrix check.
    m_base = np.array([10.0, 20.0, 40.0, 20.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c_base = np.eye(8, dtype=np.float64)
    with pytest.raises(ValueError):
        warp_kalman_state(m_base, c_base, np.array([[0.999999e-3, 0.0, 0.0], [0.0, 1e-3, 0.0]]))
    with monkeypatch.context() as mp:
        mp.setattr(kalman_mod.np.linalg, "det", lambda _mat: 1e-6)
        with pytest.raises(ValueError):
            warp_kalman_state(m_base, c_base, np.array([[1e-3, 0.0, 0.0], [0.0, 1e-3, 0.0]]))
    m_ok, _ = warp_kalman_state(
        m_base, c_base, np.array([[1e-3, 0.0, 0.0], [0.0, 1.000001e-3, 0.0]])
    )
    assert np.isfinite(m_ok).all()

    seen_a: list[np.ndarray] = []
    real_solve = np.linalg.solve

    def _capture_reg_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        seen_a.append(a.copy())
        if len(seen_a) == 1:
            raise np.linalg.LinAlgError("force regularization")
        return real_solve(a, b)

    with monkeypatch.context() as mp:
        mp.setattr(kalman_mod.np.linalg, "solve", _capture_reg_solve)
        kf.update(m_base, c_base, np.array([12.0, 22.0, 40.0, 20.0]), conf=0.5)
    assert len(seen_a) == 2
    assert np.allclose(seen_a[1] - seen_a[0], 1e-6 * np.eye(4), rtol=1e-12, atol=1e-12)

    # 5. Near-identity warp symmetrizes covariance.
    asym_cov = np.eye(8, dtype=np.float64)
    asym_cov[0, 1] = 0.4
    asym_cov[1, 0] = 0.2
    _, c_near_sym = warp_kalman_state(
        m_base, asym_cov, np.array([[1.0 + 1e-8, 0.0, 0.0], [0.0, 1.0, 0.0]])
    )
    assert np.allclose(c_near_sym, 0.5 * (asym_cov + asym_cov.T), rtol=1e-12, atol=1e-12)
    assert np.allclose(c_near_sym, c_near_sym.T, rtol=1e-12, atol=1e-12)

    # 6. Extreme w, h producing non-finite std**2 in _state_cov_diag raises ValueError cleanly.
    with pytest.raises(ValueError):
        kf.initiate(np.array([0.0, 0.0, 1e200, 1e200], dtype=np.float64))
    with pytest.raises(ValueError):
        kf.predict(
            np.array([0.0, 0.0, 1e200, 1e200, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            np.eye(8, dtype=np.float64),
        )
