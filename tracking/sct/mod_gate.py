"""MOG2 background-subtraction motion gate for skipping detector inference on static frames."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

_MOD_GATE_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "downscale_width",
        "history",
        "var_threshold",
        "detect_shadows",
        "learning_rate",
        "motion_ratio_threshold",
        "warmup_frames",
        "min_quiet_frames",
        "max_skip_frames",
    }
)


def _cv2() -> Any:
    """Lazy-import OpenCV only when active motion gating executes."""
    import cv2

    return cv2


def _validate_bool(value: Any, name: str) -> bool:
    """Validate that ``value`` is a Python or NumPy bool."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__} ({value!r})")
    return bool(value)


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


def _validate_float(value: Any, name: str) -> float:
    """Validate a non-boolean finite float."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _is_valid_gate_frame(frame_bgr: Any) -> bool:
    """Return True if ``frame_bgr`` is a non-empty uint8 2D/3D array suitable for MOG2."""
    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.dtype != np.uint8
        or frame_bgr.size == 0
    ):
        return False
    if frame_bgr.ndim == 2:
        return frame_bgr.shape[0] > 0 and frame_bgr.shape[1] > 0
    if frame_bgr.ndim == 3 and frame_bgr.shape[2] in (1, 3, 4):
        return frame_bgr.shape[0] > 0 and frame_bgr.shape[1] > 0
    return False


class MOG2MotionGate:
    """Per-camera MOG2 motion gate that skips detection on quiet empty scenes."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        downscale_width: int = 320,
        history: int = 500,
        var_threshold: float = 16.0,
        detect_shadows: bool = True,
        learning_rate: float = -1.0,
        motion_ratio_threshold: float = 0.005,
        warmup_frames: int = 30,
        min_quiet_frames: int = 5,
        max_skip_frames: int = 15,
    ) -> None:
        self._enabled = _validate_bool(enabled, "enabled")
        self._downscale_width = _validate_int(downscale_width, "downscale_width", min_value=16)
        self._history = _validate_int(history, "history", min_value=1)

        var_thr = _validate_float(var_threshold, "var_threshold")
        if var_thr <= 0.0:
            raise ValueError(f"var_threshold must be > 0.0, got {var_threshold!r}")
        self._var_threshold = var_thr

        self._detect_shadows = _validate_bool(detect_shadows, "detect_shadows")

        lr = _validate_float(learning_rate, "learning_rate")
        if lr != -1.0 and not (0.0 <= lr <= 1.0):
            raise ValueError(
                f"learning_rate must be -1.0 or in [0.0, 1.0], got {learning_rate!r}"
            )
        self._learning_rate = lr

        ratio_thr = _validate_float(motion_ratio_threshold, "motion_ratio_threshold")
        if not (0.0 <= ratio_thr <= 1.0):
            raise ValueError(
                f"motion_ratio_threshold must be in [0.0, 1.0], got {motion_ratio_threshold!r}"
            )
        self._motion_ratio_threshold = ratio_thr

        self._warmup_frames = _validate_int(warmup_frames, "warmup_frames", min_value=0)
        self._min_quiet_frames = _validate_int(min_quiet_frames, "min_quiet_frames", min_value=1)
        self._max_skip_frames = _validate_int(max_skip_frames, "max_skip_frames", min_value=0)

        self._subtractor: Any = None
        self._frame_count: int = 0
        self._quiet_streak: int = 0
        self._skipped_streak: int = 0

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> MOG2MotionGate:
        """Construct ``MOG2MotionGate`` from a config mapping or None."""
        if cfg is None:
            return cls()
        if not isinstance(cfg, Mapping):
            raise TypeError(f"mod_gate config must be a mapping or None, got {type(cfg).__name__}")
        unknown = set(cfg.keys()) - _MOD_GATE_CONFIG_KEYS
        if unknown:
            raise ValueError(f"Unknown mod_gate config keys: {sorted(unknown)}")
        return cls(**dict(cfg))

    @property
    def enabled(self) -> bool:
        """Return whether motion gating is enabled."""
        return self._enabled

    @property
    def in_warmup(self) -> bool:
        """Return True while the MOG2 background model is still in warmup."""
        return self._enabled and self._warmup_frames > 0 and self._frame_count <= self._warmup_frames

    @property
    def motion_ratio_threshold(self) -> float:
        """Minimum foreground pixel ratio considered active motion."""
        return self._motion_ratio_threshold

    def _ensure_subtractor(self) -> Any:
        """Create the MOG2 background subtractor lazily on first active frame."""
        if self._subtractor is None:
            cv2 = _cv2()
            self._subtractor = cv2.createBackgroundSubtractorMOG2(
                history=self._history,
                varThreshold=self._var_threshold,
                detectShadows=self._detect_shadows,
            )
        return self._subtractor

    def reset(self) -> None:
        """Reset MOG2 background model and frame/streak counters."""
        self._subtractor = None
        self._frame_count = 0
        self._quiet_streak = 0
        self._skipped_streak = 0

    def should_detect(
        self,
        frame_bgr: np.ndarray,
        *,
        live_track_count: int,
    ) -> tuple[bool, float]:
        """Decide whether detector inference should run on ``frame_bgr``.

        Returns ``(should_detect, motion_ratio)``.
        """
        tracks = _validate_int(live_track_count, "live_track_count", min_value=0)
        if not self._enabled:
            return True, 1.0
        if not _is_valid_gate_frame(frame_bgr):
            return True, 1.0

        cv2 = _cv2()
        h_orig, w_orig = frame_bgr.shape[:2]
        if w_orig > self._downscale_width:
            new_h = max(1, round(h_orig * self._downscale_width / w_orig))
            small_bgr = cv2.resize(
                frame_bgr,
                (self._downscale_width, new_h),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small_bgr = frame_bgr

        subtractor = self._ensure_subtractor()
        fg_mask = subtractor.apply(small_bgr, learningRate=self._learning_rate)
        if fg_mask is None or fg_mask.size == 0:
            motion_ratio = 1.0
        elif self._detect_shadows:
            motion_ratio = float(np.count_nonzero(fg_mask == 255) / fg_mask.size)
        else:
            motion_ratio = float(np.count_nonzero(fg_mask > 0) / fg_mask.size)

        self._frame_count += 1
        if self._frame_count <= self._warmup_frames:
            self._quiet_streak = 0
            self._skipped_streak = 0
            return True, motion_ratio

        if motion_ratio >= self._motion_ratio_threshold or tracks > 0:
            self._quiet_streak = 0
            self._skipped_streak = 0
            return True, motion_ratio

        self._quiet_streak += 1
        if self._quiet_streak < self._min_quiet_frames:
            return True, motion_ratio

        if self._skipped_streak >= self._max_skip_frames:
            self._skipped_streak = 0
            return True, motion_ratio

        self._skipped_streak += 1
        return False, motion_ratio
