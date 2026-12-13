"""Scale-proportional 8-state NSA Kalman filter and affine state warp."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from cv_edge_sdk.tracking.kalman_nsa import KalmanConfig as SdkKalmanConfig
from cv_edge_sdk.tracking.kalman_nsa import KalmanState as SdkKalmanState
from cv_edge_sdk.tracking.kalman_nsa import initiate_kalman as _sdk_initiate_kalman
from cv_edge_sdk.tracking.kalman_nsa import predict_kalman as _sdk_predict_kalman
from cv_edge_sdk.tracking.kalman_nsa import warp_kalman_state as _sdk_warp_kalman_state

_MIN_BOX_SIZE: float = 1.0
_MIN_NSA_CONF: float = 1e-3
_SOLVE_REG_EPS: float = 1e-6
_MIN_WARP_DET: float = 1e-6
_IDENTITY_WARP_ATOL: float = 1e-7

_I2: np.ndarray = np.eye(2, dtype=np.float64)
_I4: np.ndarray = np.eye(4, dtype=np.float64)
_I8: np.ndarray = np.eye(8, dtype=np.float64)
_F: np.ndarray = np.block([[_I4, _I4], [np.zeros((4, 4), dtype=np.float64), _I4]])
_H: np.ndarray = np.hstack((_I4, np.zeros((4, 4), dtype=np.float64)))
_IDENTITY_WARP: np.ndarray = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def _has_bool_element(value: object) -> bool:
    """Return True if value is or contains a bool, np.bool_, or boolean ndarray."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.bool_):
            return True
        if value.dtype == np.dtype("O"):
            return any(_has_bool_element(item) for item in value.flat)
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_bool_element(item) for item in value)
    return False


def _to_finite_float(value: float, name: str) -> float:
    """Convert a non-bool numeric scalar to a finite float."""
    if _has_bool_element(value):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_positive_float(value: float, name: str, *, allow_zero: bool = False) -> float:
    """Validate a finite float > 0.0 (or >= 0.0 when allow_zero is True)."""
    val = _to_finite_float(value, name)
    if allow_zero:
        if val < 0.0:
            raise ValueError(f"{name} must be >= 0.0, got {value!r}")
    elif val <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {value!r}")
    return val


def _validate_damping(value: float) -> float:
    """Validate that coasting velocity damping is finite and in (0.0, 1.0]."""
    val = _validate_positive_float(value, "coasting_velocity_damping")
    if val > 1.0:
        raise ValueError(f"coasting_velocity_damping must be in (0.0, 1.0], got {value!r}")
    return val


def _validate_bool(value: bool, name: str) -> bool:
    """Validate that a flag is a bool or np.bool_ and return Python bool."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__} ({value!r})")
    return bool(value)


def _validate_array(values: np.ndarray, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    """Validate shape, finiteness, and numeric dtype of an array-like input."""
    if _has_bool_element(values):
        raise TypeError(f"{name} must be numeric, got boolean element/dtype")
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _clamp_state_dimensions(state: np.ndarray) -> np.ndarray:
    """Enforce w, h >= 1.0 uniformly and arrest negative size velocity at the 1.0 boundary."""
    out = state.astype(np.float64, copy=True)
    for size_idx, vel_idx in ((2, 6), (3, 7)):
        if out[size_idx] <= _MIN_BOX_SIZE:
            out[size_idx] = _MIN_BOX_SIZE
            # Keep 0.0 first so Python max(0.0, -0.0) normalizes IEEE -0.0 to +0.0.
            out[vel_idx] = max(0.0, out[vel_idx])
    return out


def _symmetrize(cov: np.ndarray) -> np.ndarray:
    """Symmetrize a covariance matrix to suppress floating-point asymmetry."""
    return 0.5 * (cov + cov.T)


def _solve_kalman_gain(s_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve K = (P H^T) S^{-1} via S^T K^T = H P^T with LinAlgError fallbacks."""
    s_t = s_mat.T
    try:
        return np.linalg.solve(s_t, rhs).T
    except np.linalg.LinAlgError:
        s_reg_t = (s_mat + _SOLVE_REG_EPS * _I4).T
        try:
            return np.linalg.solve(s_reg_t, rhs).T
        except np.linalg.LinAlgError:
            return (np.linalg.pinv(s_t) @ rhs).T


@dataclass(slots=True)
class KalmanConfig:
    """Configuration for the scale-proportional 8-state NSA Kalman filter."""

    use_nsa_kalman: bool = True
    nsa_alpha_min: float = 0.15
    nsa_alpha_max: float = 4.0
    coasting_velocity_damping: float = 0.5
    sigma_p: float = 0.05
    sigma_s: float = 0.05
    sigma_qp: float = 0.05
    sigma_qs: float = 0.05
    sigma_qv: float = 0.00625
    sigma_qvs: float = 0.00625

    def __post_init__(self) -> None:
        self.use_nsa_kalman = _validate_bool(self.use_nsa_kalman, "use_nsa_kalman")
        self.nsa_alpha_min = _validate_positive_float(self.nsa_alpha_min, "nsa_alpha_min")
        self.nsa_alpha_max = _validate_positive_float(self.nsa_alpha_max, "nsa_alpha_max")
        if self.nsa_alpha_max < self.nsa_alpha_min:
            raise ValueError(
                f"nsa_alpha_max ({self.nsa_alpha_max}) must be >= "
                f"nsa_alpha_min ({self.nsa_alpha_min})"
            )
        self.coasting_velocity_damping = _validate_damping(self.coasting_velocity_damping)
        self.sigma_p = _validate_positive_float(self.sigma_p, "sigma_p")
        self.sigma_s = _validate_positive_float(self.sigma_s, "sigma_s")
        self.sigma_qp = _validate_positive_float(self.sigma_qp, "sigma_qp", allow_zero=True)
        self.sigma_qs = _validate_positive_float(self.sigma_qs, "sigma_qs", allow_zero=True)
        self.sigma_qv = _validate_positive_float(self.sigma_qv, "sigma_qv", allow_zero=True)
        self.sigma_qvs = _validate_positive_float(self.sigma_qvs, "sigma_qvs", allow_zero=True)


class ScaleProportionalKalman:
    """8-state [xc, yc, w, h, vx, vy, vw, vh] Kalman filter with NSA noise scaling."""

    def __init__(self, config: KalmanConfig | None = None) -> None:
        if config is None:
            config = KalmanConfig()
        elif not isinstance(config, KalmanConfig):
            raise TypeError(f"config must be KalmanConfig or None, got {type(config).__name__}")
        self._config = config
        self._sdk_config = SdkKalmanConfig(
            sigma_p=config.sigma_p,
            sigma_s=config.sigma_s,
            sigma_qp=config.sigma_qp,
            sigma_qs=config.sigma_qs,
            sigma_qv=config.sigma_qv,
            sigma_qvs=config.sigma_qvs,
            use_nsa_kalman=config.use_nsa_kalman,
            nsa_alpha_min=config.nsa_alpha_min,
            nsa_alpha_max=config.nsa_alpha_max,
            coasting_velocity_damping=config.coasting_velocity_damping,
            nsa_mode="inv_conf_var",
            damp_pos_velocity=False,
            min_box_size=_MIN_BOX_SIZE,
            init_pos_uses_qp=True,
        )

    @property
    def config(self) -> KalmanConfig:
        """Return the active Kalman configuration."""
        return self._config

    def _state_cov_diag(
        self,
        w: float,
        h: float,
        *,
        pos_scale: float,
        vel_scale: float,
    ) -> np.ndarray:
        """Build scale-proportional diagonal state covariance for P0 or Q."""
        w_safe = max(w, _MIN_BOX_SIZE)
        h_safe = max(h, _MIN_BOX_SIZE)
        cfg = self._config
        with np.errstate(over="ignore", invalid="ignore"):
            std = np.array(
                [
                    pos_scale * cfg.sigma_qp * w_safe,
                    pos_scale * cfg.sigma_qp * h_safe,
                    pos_scale * cfg.sigma_qs * w_safe,
                    pos_scale * cfg.sigma_qs * h_safe,
                    vel_scale * cfg.sigma_qv * w_safe,
                    vel_scale * cfg.sigma_qv * h_safe,
                    vel_scale * cfg.sigma_qvs * w_safe,
                    vel_scale * cfg.sigma_qvs * h_safe,
                ],
                dtype=np.float64,
            )
            diag_var = std * std
        if not np.isfinite(diag_var).all():
            raise ValueError(
                f"State covariance variance overflowed to non-finite values for w={w!r}, h={h!r}"
            )
        return np.diag(diag_var)

    def initiate(self, z_xc_yc_w_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Initialize state mean and covariance from measurement [xc, yc, w, h]."""
        z_arr = _validate_array(z_xc_yc_w_h, (4,), "z_xc_yc_w_h")
        w = max(float(z_arr[2]), _MIN_BOX_SIZE)
        h = max(float(z_arr[3]), _MIN_BOX_SIZE)
        _ = self._state_cov_diag(w, h, pos_scale=2.0, vel_scale=10.0)
        xc, yc = float(z_arr[0]), float(z_arr[1])
        half_w, half_h = 0.5 * w, 0.5 * h
        state = _sdk_initiate_kalman(
            (xc - half_w, yc - half_h, xc + half_w, yc + half_h),
            self._sdk_config,
        )
        return state.mean, state.cov

    def predict(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        *,
        is_lost: bool = False,
        coasting_velocity_damping: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance state and covariance by one constant-velocity step."""
        mean_arr = _validate_array(mean, (8,), "mean")
        cov_arr = _validate_array(cov, (8, 8), "cov")
        lost_flag = _validate_bool(is_lost, "is_lost")

        if coasting_velocity_damping is None:
            sdk_cfg = self._sdk_config
        else:
            damping = _validate_damping(coasting_velocity_damping)
            sdk_cfg = self._sdk_config.model_copy(update={"coasting_velocity_damping": damping})

        # Evaluate Q overflow check on pre-predict (w_{k-1}, h_{k-1}).
        _ = self._state_cov_diag(
            float(mean_arr[2]),
            float(mean_arr[3]),
            pos_scale=1.0,
            vel_scale=1.0,
        )
        out = _sdk_predict_kalman(
            SdkKalmanState(mean=mean_arr, cov=cov_arr),
            sdk_cfg,
            is_lost=lost_flag,
        )
        return out.mean, out.cov

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        z_xc_yc_w_h: np.ndarray,
        *,
        conf: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update state and covariance using Joseph form and optional NSA noise scaling."""
        mean_arr = _validate_array(mean, (8,), "mean")
        cov_arr = _validate_array(cov, (8, 8), "cov")
        z_arr = _validate_array(z_xc_yc_w_h, (4,), "z_xc_yc_w_h")
        conf_val = _to_finite_float(conf, "conf")

        w_prior = max(float(mean_arr[2]), _MIN_BOX_SIZE)
        h_prior = max(float(mean_arr[3]), _MIN_BOX_SIZE)
        cfg = self._config
        r_std = np.array(
            [
                cfg.sigma_p * w_prior,
                cfg.sigma_p * h_prior,
                cfg.sigma_s * w_prior,
                cfg.sigma_s * h_prior,
            ],
            dtype=np.float64,
        )
        r_diag = r_std * r_std

        if cfg.use_nsa_kalman:
            c = min(1.0, max(_MIN_NSA_CONF, conf_val))
            alpha = min(cfg.nsa_alpha_max, max(cfg.nsa_alpha_min, (1.0 - c) / c))
            r_mat = np.diag(alpha * r_diag)
        else:
            r_mat = np.diag(r_diag)

        s_mat = _H @ cov_arr @ _H.T + r_mat
        k_mat = _solve_kalman_gain(s_mat, _H @ cov_arr.T)

        x_post = _clamp_state_dimensions(mean_arr + k_mat @ (z_arr - (_H @ mean_arr)))
        i_kh = _I8 - (k_mat @ _H)
        p_post = _symmetrize(i_kh @ cov_arr @ i_kh.T + k_mat @ r_mat @ k_mat.T)
        return x_post, p_post

    @staticmethod
    def mean_to_xyxy(mean: np.ndarray) -> np.ndarray:
        """Convert 8D state mean to [x1, y1, x2, y2] float64 array."""
        arr = _validate_array(mean, (8,), "mean")
        xc = float(arr[0])
        yc = float(arr[1])
        half_w = 0.5 * float(arr[2])
        half_h = 0.5 * float(arr[3])
        return np.array([xc - half_w, yc - half_h, xc + half_w, yc + half_h], dtype=np.float64)

    @staticmethod
    def mean_to_bbox_xywh_and_foot(
        mean: np.ndarray,
    ) -> tuple[tuple[float, float, float, float], tuple[float, float]]:
        """Convert 8D state mean to TrackState (bbox_xywh, foot_xy) Python float tuples."""
        arr = _validate_array(mean, (8,), "mean")
        xc = float(arr[0])
        yc = float(arr[1])
        w = float(arr[2])
        h = float(arr[3])
        return (xc - 0.5 * w, yc - 0.5 * h, w, h), (xc, yc + 0.5 * h)


def warp_kalman_state(
    mean: np.ndarray,
    cov: np.ndarray,
    warp_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform 8D Kalman mean and covariance by a 2x3 camera-motion affine matrix."""
    mean_arr = _validate_array(mean, (8,), "mean")
    cov_arr = _validate_array(cov, (8, 8), "cov")
    warp_arr = _validate_array(warp_matrix, (2, 3), "warp_matrix")

    a_mat = warp_arr[:, :2]
    det_a = float(np.linalg.det(a_mat))
    if not math.isfinite(det_a) or det_a <= _MIN_WARP_DET:
        raise ValueError(
            f"warp_matrix linear part must have det(A) > {_MIN_WARP_DET}, got {det_a!r}"
        )

    if float(np.max(np.abs(warp_arr - _IDENTITY_WARP))) < _IDENTITY_WARP_ATOL:
        return _clamp_state_dimensions(mean_arr), _symmetrize(cov_arr.astype(np.float64, copy=True))

    return _sdk_warp_kalman_state(mean_arr, cov_arr, warp_arr, min_box_size=_MIN_BOX_SIZE)
