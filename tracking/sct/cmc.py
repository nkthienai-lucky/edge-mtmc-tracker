"""Sparse optical flow camera motion compensation (CMC) and pickle-free warp cache."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from tracking.types import CANONICAL_ID_TO_NAME, Detection

_CMC_VERSION: int = 1
_MIN_AFFINE_DET: float = 1e-6
_IDENTITY_WARP_F32: np.ndarray = np.array(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    dtype=np.float32,
)
_CMC_META_INT_FIELDS: frozenset[str] = frozenset(
    {
        "cmc_version",
        "downscale",
        "max_corners",
        "block_size",
        "mask_margin_px",
        "min_features",
        "min_inliers",
        "max_gap_ms",
    }
)
_CMC_META_FLOAT_FIELDS: frozenset[str] = frozenset(
    {
        "quality_level",
        "min_distance",
        "mask_conf_threshold",
        "ransac_reproj_threshold",
        "min_scale",
        "max_scale",
        "max_translation_ratio",
    }
)
_CMC_META_FIELDS: frozenset[str] = _CMC_META_INT_FIELDS | _CMC_META_FLOAT_FIELDS | {
    "detector_cache_key"
}


def _cv2() -> Any:
    """Lazy-import OpenCV only when frame processing is executed."""
    import cv2

    return cv2


def _identity_warp() -> np.ndarray:
    """Return a fresh copy of the 2x3 float32 identity affine matrix."""
    return _IDENTITY_WARP_F32.copy()


def _validate_int(value: Any, name: str, *, min_value: int) -> int:
    """Validate a non-boolean integer scalar >= ``min_value``."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} ({value!r})")
    if isinstance(value, (int, np.integer)):
        val = int(value)
    elif isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"{name} must be an integer, got {value!r}")
        val = int(fval)
    else:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} ({value!r})")
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return val


def _validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
    max_inclusive: bool = True,
) -> float:
    """Validate a non-boolean finite float within optional lower/upper bounds."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if min_inclusive and val < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
        if not min_inclusive and val <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {value!r}")
    if max_value is not None:
        if max_inclusive and val > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
        if not max_inclusive and val >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {value!r}")
    return val


def _has_bool_element(value: Any) -> bool:
    """Return True if value is or contains a bool, np.bool_, or boolean ndarray."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.bool_):
            return True
        if value.dtype == np.dtype("O"):
            return any(_has_bool_element(item) for item in value.flat)
        return False
    if isinstance(value, (str, bytes, bytearray, range, memoryview)):
        return False
    if isinstance(value, Sequence):
        return any(_has_bool_element(item) for item in value)
    return False


def _validate_seq_name(seq_name: str) -> str:
    """Validate sequence identifier for safe flat file naming."""
    if not isinstance(seq_name, str) or not seq_name:
        raise ValueError(f"seq_name must be a non-empty string, got {seq_name!r}")
    if "/" in seq_name or "\\" in seq_name or seq_name in (".", ".."):
        raise ValueError(f"seq_name contains invalid path characters: {seq_name!r}")
    return seq_name


@dataclass(slots=True)
class CMCConfig:
    """Validated parameters for SparseOpticalFlowCMC."""

    downscale: int = 2
    max_corners: int = 100
    quality_level: float = 0.01
    min_distance: float = 10.0
    block_size: int = 3
    mask_margin_px: int = 8
    mask_conf_threshold: float = 0.15
    min_features: int = 10
    min_inliers: int = 8
    ransac_reproj_threshold: float = 3.0
    min_scale: float = 0.85
    max_scale: float = 1.15
    max_translation_ratio: float = 0.15
    max_gap_ms: int = 1000

    def __post_init__(self) -> None:
        self.downscale = _validate_int(self.downscale, "downscale", min_value=1)
        self.max_corners = _validate_int(self.max_corners, "max_corners", min_value=2)
        self.quality_level = _validate_float(
            self.quality_level,
            "quality_level",
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=False,
        )
        self.min_distance = _validate_float(
            self.min_distance,
            "min_distance",
            min_value=0.0,
            min_inclusive=True,
        )
        self.block_size = _validate_int(self.block_size, "block_size", min_value=1)
        self.mask_margin_px = _validate_int(self.mask_margin_px, "mask_margin_px", min_value=0)
        self.mask_conf_threshold = _validate_float(
            self.mask_conf_threshold,
            "mask_conf_threshold",
            min_value=0.0,
            min_inclusive=True,
            max_value=1.0,
            max_inclusive=True,
        )
        self.min_features = _validate_int(self.min_features, "min_features", min_value=2)
        self.min_inliers = _validate_int(self.min_inliers, "min_inliers", min_value=2)
        self.ransac_reproj_threshold = _validate_float(
            self.ransac_reproj_threshold,
            "ransac_reproj_threshold",
            min_value=0.0,
            min_inclusive=False,
        )
        self.min_scale = _validate_float(
            self.min_scale,
            "min_scale",
            min_value=0.0,
            min_inclusive=False,
        )
        self.max_scale = _validate_float(
            self.max_scale,
            "max_scale",
            min_value=self.min_scale,
            min_inclusive=True,
        )
        self.max_translation_ratio = _validate_float(
            self.max_translation_ratio,
            "max_translation_ratio",
            min_value=0.0,
            min_inclusive=False,
        )
        self.max_gap_ms = _validate_int(self.max_gap_ms, "max_gap_ms", min_value=0)


_CMC_CONFIG_FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in fields(CMCConfig))


def filter_cmc_mask_boxes(detections: Detection, *, min_conf: float) -> np.ndarray:
    """Filter detections to finite, positive-area canonical boxes with ``conf >= min_conf``."""
    min_conf_val = _validate_float(
        min_conf,
        "min_conf",
        min_value=0.0,
        min_inclusive=True,
        max_value=1.0,
        max_inclusive=True,
    )
    if not isinstance(detections, Detection):
        raise TypeError(f"detections must be Detection, got {type(detections).__name__}")

    if (
        _has_bool_element(detections.xyxy)
        or _has_bool_element(detections.conf)
        or _has_bool_element(detections.cls_id)
    ):
        raise TypeError("detections arrays must be numeric, not boolean")

    xyxy_raw = np.asarray(detections.xyxy)
    conf_raw = np.asarray(detections.conf)
    cls_raw = np.asarray(detections.cls_id)

    if xyxy_raw.ndim != 2 or xyxy_raw.shape[1] != 4:
        raise ValueError(f"detections.xyxy must have shape (N, 4), got {xyxy_raw.shape}")
    if conf_raw.ndim != 1 or cls_raw.ndim != 1:
        raise ValueError("detections.conf and detections.cls_id must be 1D arrays")
    if len(conf_raw) != len(xyxy_raw) or len(cls_raw) != len(xyxy_raw):
        raise ValueError("detections arrays must have identical leading length")

    if len(xyxy_raw) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    xyxy = xyxy_raw.astype(np.float64, copy=False)
    conf = conf_raw.astype(np.float64, copy=False)

    finite_mask = np.isfinite(xyxy).all(axis=1) & np.isfinite(conf)
    positive_area = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
    conf_ok = conf >= min_conf_val

    if np.issubdtype(cls_raw.dtype, np.floating) or cls_raw.dtype == np.dtype("O"):
        cls_ok = np.array(
            [
                math.isfinite(float(c))
                and float(c).is_integer()
                and int(c) in CANONICAL_ID_TO_NAME
                for c in cls_raw
            ],
            dtype=bool,
        )
    else:
        cls_ok = np.array([int(c) in CANONICAL_ID_TO_NAME for c in cls_raw], dtype=bool)

    keep = finite_mask & positive_area & conf_ok & cls_ok
    if not np.any(keep):
        return np.zeros((0, 4), dtype=np.float32)
    return np.ascontiguousarray(xyxy[keep], dtype=np.float32)


def _is_valid_frame(frame_bgr: Any) -> bool:
    """Return True if ``frame_bgr`` is a non-empty uint8 gray/BGR/BGRA ndarray."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8:
        return False
    if frame_bgr.ndim == 2:
        return frame_bgr.shape[0] > 0 and frame_bgr.shape[1] > 0
    if frame_bgr.ndim == 3 and frame_bgr.shape[2] in (3, 4):
        return frame_bgr.shape[0] > 0 and frame_bgr.shape[1] > 0
    return False


def _filter_lk_points(
    pts_prev: np.ndarray,
    pts_curr: np.ndarray,
    status: np.ndarray,
    curr_bg_mask: np.ndarray,
    new_w: int,
    new_h: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Keep finite tracked points whose rounded endpoints land in background mask > 0."""
    p0 = np.asarray(pts_prev, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(pts_curr, dtype=np.float64).reshape(-1, 2)
    st = np.asarray(status).reshape(-1)
    if len(p1) != len(p0) or len(st) != len(p0):
        return None

    valid_prev_rows: list[list[float]] = []
    valid_curr_rows: list[list[float]] = []
    for idx in range(len(p0)):
        if int(st[idx]) != 1:
            continue
        x0, y0 = float(p0[idx, 0]), float(p0[idx, 1])
        x1, y1 = float(p1[idx, 0]), float(p1[idx, 1])
        if not (
            math.isfinite(x0)
            and math.isfinite(y0)
            and math.isfinite(x1)
            and math.isfinite(y1)
        ):
            continue
        rx = round(x1)
        ry = round(y1)
        if 0 <= rx < new_w and 0 <= ry < new_h and curr_bg_mask[ry, rx] > 0:
            valid_prev_rows.append([x0, y0])
            valid_curr_rows.append([x1, y1])

    if not valid_prev_rows:
        return None
    return np.asarray(valid_prev_rows, dtype=np.float64), np.asarray(
        valid_curr_rows, dtype=np.float64
    )


class SparseOpticalFlowCMC:
    """Background-masked 4-DoF sparse optical flow camera motion compensator."""

    def __init__(
        self,
        config: CMCConfig | None = None,
        *,
        downscale: int | None = None,
        max_corners: int | None = None,
        quality_level: float | None = None,
        min_distance: float | None = None,
        block_size: int | None = None,
        mask_margin_px: int | None = None,
        mask_conf_threshold: float | None = None,
        min_features: int | None = None,
        min_inliers: int | None = None,
        ransac_reproj_threshold: float | None = None,
        min_scale: float | None = None,
        max_scale: float | None = None,
        max_translation_ratio: float | None = None,
        max_gap_ms: int | None = None,
    ) -> None:
        overrides = {
            "downscale": downscale,
            "max_corners": max_corners,
            "quality_level": quality_level,
            "min_distance": min_distance,
            "block_size": block_size,
            "mask_margin_px": mask_margin_px,
            "mask_conf_threshold": mask_conf_threshold,
            "min_features": min_features,
            "min_inliers": min_inliers,
            "ransac_reproj_threshold": ransac_reproj_threshold,
            "min_scale": min_scale,
            "max_scale": max_scale,
            "max_translation_ratio": max_translation_ratio,
            "max_gap_ms": max_gap_ms,
        }
        provided = {k: v for k, v in overrides.items() if v is not None}
        if config is not None:
            if not isinstance(config, CMCConfig):
                raise TypeError(f"config must be CMCConfig or None, got {type(config).__name__}")
            if provided:
                raise ValueError("Cannot pass both config and individual CMC parameters")
            self._config = config
        else:
            self._config = CMCConfig(**provided)

        self._prev_gray: np.ndarray | None = None
        self._prev_bg_mask: np.ndarray | None = None
        self._prev_shape: tuple[int, int] | None = None
        self._prev_frame_id: int | None = None
        self._prev_ts_ms: int | None = None
        self._last_fallback_reason: str | None = None

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> SparseOpticalFlowCMC:
        """Construct ``SparseOpticalFlowCMC`` from a config mapping or None."""
        if cfg is None:
            return cls()
        if not isinstance(cfg, Mapping):
            raise TypeError(f"cmc config must be a mapping or None, got {type(cfg).__name__}")
        unknown = set(cfg.keys()) - set(_CMC_CONFIG_FIELD_NAMES)
        if unknown:
            raise ValueError(f"Unknown CMC config keys: {sorted(unknown)}")
        return cls(CMCConfig(**dict(cfg)))

    @property
    def config(self) -> CMCConfig:
        """Return the active validated CMC configuration."""
        return self._config

    @property
    def mask_conf_threshold(self) -> float:
        """Minimum detection confidence masked out as foreground."""
        return self._config.mask_conf_threshold

    @property
    def last_fallback_reason(self) -> str | None:
        """Reason string for the latest identity fallback, or None if nominal/init."""
        return self._last_fallback_reason

    def reset(self) -> None:
        """Clear previous frame state and fallback status."""
        self._prev_gray = None
        self._prev_bg_mask = None
        self._prev_shape = None
        self._prev_frame_id = None
        self._prev_ts_ms = None
        self._last_fallback_reason = None

    def meta_dict(self, detector_cache_key: str) -> dict[str, Any]:
        """Build canonical 16-field cache metadata dictionary for ``detector_cache_key``."""
        if not isinstance(detector_cache_key, str) or not detector_cache_key:
            raise ValueError("detector_cache_key must be a non-empty string")
        cfg = self._config
        return {
            "cmc_version": _CMC_VERSION,
            "detector_cache_key": detector_cache_key,
            "downscale": cfg.downscale,
            "max_corners": cfg.max_corners,
            "quality_level": cfg.quality_level,
            "min_distance": cfg.min_distance,
            "block_size": cfg.block_size,
            "mask_margin_px": cfg.mask_margin_px,
            "mask_conf_threshold": cfg.mask_conf_threshold,
            "min_features": cfg.min_features,
            "min_inliers": cfg.min_inliers,
            "ransac_reproj_threshold": cfg.ransac_reproj_threshold,
            "min_scale": cfg.min_scale,
            "max_scale": cfg.max_scale,
            "max_translation_ratio": cfg.max_translation_ratio,
            "max_gap_ms": cfg.max_gap_ms,
        }

    def _build_bg_mask(
        self,
        dets_xyxy: np.ndarray | None,
        w_orig: int,
        h_orig: int,
        new_w: int,
        new_h: int,
    ) -> np.ndarray:
        """Build uint8 background mask (255=background, 0=foreground) at downscaled size."""
        mask = np.full((new_h, new_w), 255, dtype=np.uint8)
        if dets_xyxy is None:
            return mask

        if _has_bool_element(dets_xyxy):
            raise TypeError("dets_xyxy must be numeric, not boolean")
        boxes = np.asarray(dets_xyxy)
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f"dets_xyxy must have shape (N, 4), got {boxes.shape}")
        if len(boxes) == 0:
            return mask

        inv_sx = new_w / float(w_orig)
        inv_sy = new_h / float(h_orig)
        margin_small = max(0, round(self._config.mask_margin_px / self._config.downscale))

        for row in boxes.astype(np.float64, copy=False):
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            ix1 = max(0, min(new_w, math.floor(x1 * inv_sx) - margin_small))
            iy1 = max(0, min(new_h, math.floor(y1 * inv_sy) - margin_small))
            ix2 = max(0, min(new_w, math.ceil(x2 * inv_sx) + margin_small))
            iy2 = max(0, min(new_h, math.ceil(y2 * inv_sy) + margin_small))
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
        return mask

    def _update_prev(
        self,
        curr_small: np.ndarray,
        curr_bg_mask: np.ndarray,
        orig_shape: tuple[int, int],
        frame_id: int | None,
        ts_ms: int | None,
    ) -> None:
        """Advance stored previous-frame buffers to the current frame."""
        self._prev_gray = curr_small
        self._prev_bg_mask = curr_bg_mask
        self._prev_shape = orig_shape
        self._prev_frame_id = frame_id
        self._prev_ts_ms = ts_ms

    def _fallback_with_prev(
        self,
        reason: str | None,
        curr_small: np.ndarray,
        curr_bg_mask: np.ndarray,
        orig_shape: tuple[int, int],
        frame_id: int | None,
        ts_ms: int | None,
    ) -> np.ndarray:
        """Update previous-frame state, record fallback reason, and return identity warp."""
        self._last_fallback_reason = reason
        self._update_prev(curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms)
        return _identity_warp()

    def estimate(
        self,
        frame_bgr: np.ndarray,
        dets_xyxy: np.ndarray | None = None,
        *,
        frame_id: int | None = None,
        ts_ms: int | None = None,
    ) -> np.ndarray:
        """Estimate 2x3 float32 camera motion affine from frame ``t-1`` to frame ``t``."""
        if not _is_valid_frame(frame_bgr):
            self._last_fallback_reason = "empty_frame"
            return _identity_warp()

        cv2 = _cv2()
        cfg = self._config
        h_orig, w_orig = frame_bgr.shape[:2]
        if frame_bgr.ndim == 2:
            gray = frame_bgr
        elif frame_bgr.shape[2] == 3:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2GRAY)

        new_w = max(1, w_orig // cfg.downscale)
        new_h = max(1, h_orig // cfg.downscale)
        if cfg.downscale > 1 and (new_w, new_h) != (w_orig, h_orig):
            curr_small = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        elif frame_bgr.ndim == 2:
            curr_small = gray.copy()
        else:
            curr_small = gray

        curr_bg_mask = self._build_bg_mask(dets_xyxy, w_orig, h_orig, new_w, new_h)
        orig_shape = (h_orig, w_orig)

        if self._prev_gray is None:
            return self._fallback_with_prev(
                None, curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )
        if self._prev_shape != orig_shape or curr_small.shape != self._prev_gray.shape:
            return self._fallback_with_prev(
                "resolution_changed", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )
        if (
            frame_id is not None
            and self._prev_frame_id is not None
            and frame_id <= self._prev_frame_id
        ):
            return self._fallback_with_prev(
                "non_monotonic_frame", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )
        if (
            ts_ms is not None
            and self._prev_ts_ms is not None
            and (ts_ms < self._prev_ts_ms or (ts_ms - self._prev_ts_ms) > cfg.max_gap_ms)
        ):
            return self._fallback_with_prev(
                "timestamp_gap", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        pts_prev = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=cfg.max_corners,
            qualityLevel=cfg.quality_level,
            minDistance=cfg.min_distance,
            blockSize=cfg.block_size,
            mask=self._prev_bg_mask,
        )
        if pts_prev is None or len(pts_prev) < cfg.min_features:
            return self._fallback_with_prev(
                "insufficient_features", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, curr_small, pts_prev, None
        )
        if pts_curr is None or status is None:
            return self._fallback_with_prev(
                "insufficient_inliers", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        filtered_pts = _filter_lk_points(
            pts_prev, pts_curr, status, curr_bg_mask, new_w, new_h
        )
        min_inliers_req = max(2, cfg.min_inliers)
        if filtered_pts is None or len(filtered_pts[0]) < min_inliers_req:
            return self._fallback_with_prev(
                "insufficient_inliers", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        valid_prev_small, valid_curr_small = filtered_pts
        sx = w_orig / float(new_w)
        sy = h_orig / float(new_h)
        scale_xy = np.array([sx, sy], dtype=np.float64)
        valid_prev_orig = valid_prev_small * scale_xy
        valid_curr_orig = valid_curr_small * scale_xy

        m_orig, inliers = cv2.estimateAffinePartial2D(
            valid_prev_orig,
            valid_curr_orig,
            method=cv2.RANSAC,
            ransacReprojThreshold=cfg.ransac_reproj_threshold * 0.5 * (sx + sy),
        )
        if m_orig is None or inliers is None or np.count_nonzero(inliers) < min_inliers_req:
            return self._fallback_with_prev(
                "insufficient_inliers", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        m_arr = np.asarray(m_orig, dtype=np.float64)
        if m_arr.shape != (2, 3) or not np.isfinite(m_arr).all():
            return self._fallback_with_prev(
                "invalid_affine", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        det_a = float(np.linalg.det(m_arr[:, :2]))
        if not math.isfinite(det_a) or det_a <= _MIN_AFFINE_DET:
            return self._fallback_with_prev(
                "invalid_affine", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        scale = math.sqrt(det_a)
        if scale < cfg.min_scale or scale > cfg.max_scale:
            return self._fallback_with_prev(
                "invalid_affine", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        tx = float(m_arr[0, 2])
        ty = float(m_arr[1, 2])
        if math.hypot(tx, ty) > cfg.max_translation_ratio * max(w_orig, h_orig):
            return self._fallback_with_prev(
                "invalid_affine", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        m_out = np.ascontiguousarray(m_arr, dtype=np.float32)
        if not np.isfinite(m_out).all():
            return self._fallback_with_prev(
                "invalid_affine", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )
        det_out = float(np.linalg.det(m_out[:, :2].astype(np.float64)))
        if not math.isfinite(det_out) or det_out <= _MIN_AFFINE_DET:
            return self._fallback_with_prev(
                "invalid_affine", curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms
            )

        self._last_fallback_reason = None
        self._update_prev(curr_small, curr_bg_mask, orig_shape, frame_id, ts_ms)
        return m_out


def compute_cmc_cache_key(meta: Mapping[str, Any]) -> str:
    """Compute deterministic 16-char SHA-256 cache key from CMC metadata."""
    canonical = json.dumps(dict(meta), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _validate_cmc_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Validate exact 16-field CMC metadata structure and scalar types."""
    if not isinstance(meta, Mapping):
        raise TypeError(f"CMC metadata must be a mapping, got {type(meta).__name__}")
    if set(meta.keys()) != _CMC_META_FIELDS:
        raise ValueError(
            f"CMC metadata keys mismatch: expected {sorted(_CMC_META_FIELDS)}, "
            f"got {sorted(meta.keys())}"
        )

    out: dict[str, Any] = {}
    cmc_version = meta["cmc_version"]
    if isinstance(cmc_version, bool) or not isinstance(cmc_version, int):
        raise TypeError(f"Invalid cmc_version type in metadata: {cmc_version!r}")
    if cmc_version != _CMC_VERSION:
        raise ValueError(f"Invalid cmc_version in metadata: {cmc_version!r}")
    out["cmc_version"] = cmc_version

    det_key = meta["detector_cache_key"]
    if not isinstance(det_key, str):
        raise TypeError(f"Invalid detector_cache_key type in metadata: {det_key!r}")
    if not det_key:
        raise ValueError("detector_cache_key in metadata must be non-empty")
    out["detector_cache_key"] = det_key

    for key in _CMC_META_INT_FIELDS - {"cmc_version"}:
        val = meta[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"CMC metadata field {key!r} must be an int, got {val!r}")
        out[key] = val

    for key in _CMC_META_FLOAT_FIELDS:
        val = meta[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"CMC metadata field {key!r} must be numeric, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"CMC metadata field {key!r} must be finite, got {val!r}")
        out[key] = fval

    # Cross-check parameter bounds via CMCConfig.
    CMCConfig(**{k: out[k] for k in _CMC_CONFIG_FIELD_NAMES})
    return out


class SparseOpticalFlowCMCCache:
    """Pickle-free flat-array cache storing per-sequence ``(N, 2, 3)`` float32 warps."""

    def __init__(
        self,
        cache_dir: Path | str,
        expected_meta: Mapping[str, Any],
        *,
        cache_key: str | None = None,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._expected_meta = _validate_cmc_meta(expected_meta)
        if cache_key is not None:
            if (
                not isinstance(cache_key, str)
                or not cache_key
                or "/" in cache_key
                or "\\" in cache_key
                or ".." in cache_key
                or cache_key == "."
            ):
                raise ValueError(
                    f"cache_key must be a safe non-empty identifier without path separators, got {cache_key!r}"
                )
            self._cache_key = cache_key
        else:
            self._cache_key = compute_cmc_cache_key(self._expected_meta)

    @property
    def cache_key(self) -> str:
        """Return the 16-char SHA-256 key scoping this cache directory."""
        return self._cache_key

    def _seq_path(self, seq_name: str) -> Path:
        safe_seq = _validate_seq_name(seq_name)
        return self._cache_dir / f"cmc_{self._cache_key}" / f"{safe_seq}.npz"

    def exists(self, seq_name: str) -> bool:
        """Return True if a cached ``.npz`` warp file exists for ``seq_name``."""
        return self._seq_path(seq_name).is_file()

    def save_sequence(
        self,
        seq_name: str,
        warps: np.ndarray,
        metadata: Mapping[str, Any],
    ) -> Path:
        """Atomically persist ``(N, 2, 3)`` float32 warps and metadata without pickle."""
        target_path = self._seq_path(seq_name)
        validated_meta = _validate_cmc_meta(metadata)
        if (
            validated_meta != self._expected_meta
            or compute_cmc_cache_key(validated_meta) != compute_cmc_cache_key(self._expected_meta)
        ):
            raise ValueError(
                f"CMC metadata mismatch on save for {seq_name!r}: "
                f"expected {self._expected_meta!r}, got {validated_meta!r}"
            )

        warps_arr = np.asarray(warps)
        if warps_arr.dtype != np.float32:
            raise ValueError(f"warps must have dtype float32, got {warps_arr.dtype}")
        if warps_arr.ndim != 3 or warps_arr.shape[1:] != (2, 3):
            raise ValueError(f"warps must have shape (N, 2, 3), got {warps_arr.shape}")
        if not np.isfinite(warps_arr).all():
            raise ValueError("warps must contain only finite values")

        target_path.parent.mkdir(parents=True, exist_ok=True)
        meta_bytes = json.dumps(validated_meta, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        meta_json = np.frombuffer(meta_bytes, dtype=np.uint8).copy()
        tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp.npz")
        try:
            with tmp_path.open("wb") as fh:
                np.savez(
                    fh,
                    warps=np.ascontiguousarray(warps_arr),
                    meta_json=meta_json,
                )
            os.replace(tmp_path, target_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return target_path

    def load_sequence(
        self,
        seq_name: str,
        *,
        expected_seq_length: int | None = None,
    ) -> np.ndarray:
        """Load cached ``(N, 2, 3)`` float32 warps with ``allow_pickle=False`` validation."""
        expected_len: int | None = None
        if expected_seq_length is not None:
            expected_len = _validate_int(
                expected_seq_length, "expected_seq_length", min_value=0
            )

        target_path = self._seq_path(seq_name)
        if not target_path.is_file():
            raise FileNotFoundError(f"Cached CMC file not found: {target_path}")

        with np.load(target_path, allow_pickle=False) as archive:
            required = {"warps", "meta_json"}
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(f"Missing keys in CMC cache {target_path}: {sorted(missing)}")

            raw_meta = archive["meta_json"]
            if raw_meta.dtype != np.uint8 or raw_meta.ndim != 1:
                raise ValueError(f"Invalid meta_json array in CMC cache {target_path}")
            try:
                stored_meta = json.loads(raw_meta.tobytes().decode("utf-8"))
                validated_stored = _validate_cmc_meta(stored_meta)
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid meta_json in CMC cache {target_path}: {exc}") from exc
            if (
                validated_stored != self._expected_meta
                or compute_cmc_cache_key(validated_stored)
                != compute_cmc_cache_key(self._expected_meta)
            ):
                raise ValueError(
                    f"CMC cache metadata mismatch for {seq_name!r}: "
                    f"expected {self._expected_meta!r}, got {validated_stored!r}"
                )

            raw_warps = archive["warps"]
            if raw_warps.dtype != np.float32:
                raise ValueError(
                    f"Cached CMC warps must be float32, got {raw_warps.dtype} in {target_path}"
                )
            if raw_warps.ndim != 3 or raw_warps.shape[1:] != (2, 3):
                raise ValueError(
                    f"Invalid cached CMC warps shape {raw_warps.shape} in {target_path}"
                )
            if expected_len is not None and raw_warps.shape[0] != expected_len:
                raise ValueError(
                    f"Cached CMC length {raw_warps.shape[0]} != expected {expected_len} "
                    f"for {seq_name!r}"
                )
            if not np.isfinite(raw_warps).all():
                raise ValueError(f"Non-finite values in cached CMC warps at {target_path}")
            return raw_warps.copy()
