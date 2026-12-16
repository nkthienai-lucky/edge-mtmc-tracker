"""FPS-invariant improved single-camera tracker delegating to cv_edge_sdk.UnifiedTracker."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from cv_edge_sdk.tracking import KalmanConfig as SdkKalmanConfig
from cv_edge_sdk.tracking import RawDetection, UnifiedTracker, UnifiedTrackerConfig

from tracking.sct.base import BaseTracker
from tracking.types import CANONICAL_ID_TO_NAME, ClosedTrackEvent, Detection, TrackState

if TYPE_CHECKING:
    from tracking.sct.cmc import SparseOpticalFlowCMC

_MIN_WARP_DET: float = 1e-6
_VALID_BACKENDS: frozenset[str] = frozenset({"python", "rust", "auto"})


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


def _validate_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
    max_inclusive: bool = True,
) -> float:
    """Validate a non-boolean finite float within optional bounds."""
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


def _validate_size_ratio_max(size_ratio_max: float | None) -> float | None:
    """Validate size_ratio_max: None or <= 0 disables guard; otherwise >= 1.0."""
    if size_ratio_max is None:
        return None
    val = _validate_float(size_ratio_max, "size_ratio_max")
    if val <= 0.0:
        return None
    if val < 1.0:
        raise ValueError(
            f"size_ratio_max must be None, <= 0.0, or >= 1.0, got {size_ratio_max!r}"
        )
    return val


def _validate_backend(backend: Any) -> Literal["python", "rust", "auto"]:
    """Validate tracker backend selector ('python', 'rust', or 'auto')."""
    if not isinstance(backend, str):
        raise TypeError(f"backend must be a string, got {type(backend).__name__} ({backend!r})")
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"Unsupported tracker backend: {backend!r}; expected one of ('python', 'rust', 'auto')"
        )
    return backend  # type: ignore[return-value]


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


def _ensure_numeric_array(raw: Any, name: str) -> np.ndarray:
    """Convert array-like input to ndarray while rejecting boolean dtypes/elements."""
    if _has_bool_element(raw):
        raise TypeError(f"{name} must be numeric, got boolean element/dtype")
    return np.asarray(raw)


def _validate_warp_matrix(warp_matrix: Any) -> np.ndarray:
    """Validate an explicit 2x3 affine matrix atomically before mutating state."""
    raw = _ensure_numeric_array(warp_matrix, "warp_matrix")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"warp_matrix must be a numeric (2, 3) array: {exc}") from exc
    if arr.shape != (2, 3):
        raise ValueError(f"warp_matrix must have shape (2, 3), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("warp_matrix must contain only finite values")
    det_a = float(np.linalg.det(arr[:, :2]))
    if not math.isfinite(det_a) or det_a <= _MIN_WARP_DET:
        raise ValueError(f"warp_matrix linear part must have det(A) > {_MIN_WARP_DET}, got {det_a!r}")
    return arr


def _validate_detections_atomic(
    detections: Detection,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Validate Detection container shapes and finiteness even when empty."""
    if not isinstance(detections, Detection):
        raise TypeError(f"detections must be Detection, got {type(detections).__name__}")

    xyxy_raw = _ensure_numeric_array(detections.xyxy, "detections.xyxy")
    conf_raw = _ensure_numeric_array(detections.conf, "detections.conf")
    cls_raw = _ensure_numeric_array(detections.cls_id, "detections.cls_id")

    if xyxy_raw.ndim != 2 or xyxy_raw.shape[1] != 4:
        raise ValueError(f"detections.xyxy must have shape (N, 4), got {xyxy_raw.shape}")
    if conf_raw.ndim != 1 or cls_raw.ndim != 1:
        raise ValueError("detections.conf and detections.cls_id must be 1D arrays")

    n_boxes = len(xyxy_raw)
    if len(conf_raw) != n_boxes or len(cls_raw) != n_boxes:
        raise ValueError(
            "Detection arrays must have equal length: "
            f"xyxy={n_boxes}, conf={len(conf_raw)}, cls_id={len(cls_raw)}"
        )

    xyxy = np.asarray(xyxy_raw, dtype=np.float64)
    conf = np.asarray(conf_raw, dtype=np.float64)
    cls_is_float = bool(np.issubdtype(cls_raw.dtype, np.floating) or cls_raw.dtype == np.dtype("O"))
    cls_float = np.asarray(cls_raw, dtype=np.float64)

    if (
        not np.isfinite(xyxy).all()
        or not np.isfinite(conf).all()
        or not np.isfinite(cls_float).all()
    ):
        raise ValueError("Detection xyxy, conf, and cls_id must contain finite values only")

    return xyxy, conf, cls_raw, cls_is_float


def _resolve_canonical_cls_id(raw_cls: Any, *, cls_is_float: bool) -> int | None:
    """Return canonical class ID if valid integer in CANONICAL_ID_TO_NAME, else None."""
    if cls_is_float:
        fval = float(raw_cls)
        if not fval.is_integer():
            return None
        cid = int(fval)
    else:
        cid = int(raw_cls)
    return cid if cid in CANONICAL_ID_TO_NAME else None


class ImprovedSCTTracker(BaseTracker):
    """Per-class C-BIoU + NSA Kalman single-camera tracker delegating to cv_edge_sdk."""

    def __init__(
        self,
        conf_low: float = 0.15,
        track_activation_threshold: float = 0.55,
        high_conf_det_threshold: float = 0.55,
        minimum_consecutive_frames: int = 3,
        frame_rate: float = 30.0,
        lost_track_buffer: int | None = None,
        buffer_seconds: float | None = None,
        cbiou_beta1: float = 0.50,
        cbiou_beta2: float = 0.85,
        size_ratio_max: float | None = 2.5,
        stage1_iou_threshold: float = 0.20,
        stage2_iou_threshold: float = 0.15,
        stage3_iou_threshold: float = 0.20,
        tentative_iou_threshold: float = 0.20,
        occlusion_iou_threshold: float = 0.30,
        use_nsa_kalman: bool = True,
        nsa_alpha_min: float = 0.15,
        nsa_alpha_max: float = 4.0,
        coasting_velocity_damping: float = 0.5,
        use_cmc: bool = False,
        cmc: SparseOpticalFlowCMC | Mapping[str, Any] | None = None,
        backend: Literal["python", "rust", "auto"] = "python",
        stage4_low_include_lost: bool = False,
    ) -> None:
        requested_backend = _validate_backend(backend)
        include_lost_low = _validate_bool(stage4_low_include_lost, "stage4_low_include_lost")
        self._conf_low = _validate_float(
            conf_low, "conf_low", min_value=0.0, min_inclusive=True, max_value=1.0, max_inclusive=True
        )
        self._high_conf_det_threshold = _validate_float(
            high_conf_det_threshold,
            "high_conf_det_threshold",
            min_value=0.0,
            min_inclusive=True,
            max_value=1.0,
            max_inclusive=True,
        )
        self._track_activation_threshold = _validate_float(
            track_activation_threshold,
            "track_activation_threshold",
            min_value=0.0,
            min_inclusive=True,
            max_value=1.0,
            max_inclusive=True,
        )
        if not (
            self._conf_low <= self._high_conf_det_threshold <= self._track_activation_threshold
        ):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= conf_low <= high_conf_det_threshold <= "
                f"track_activation_threshold <= 1.0, got ({self._conf_low}, "
                f"{self._high_conf_det_threshold}, {self._track_activation_threshold})"
            )

        self._minimum_consecutive_frames = _validate_int(
            minimum_consecutive_frames, "minimum_consecutive_frames", min_value=1
        )
        self._frame_rate = _validate_float(
            frame_rate, "frame_rate", min_value=0.0, min_inclusive=False
        )

        if lost_track_buffer is not None and buffer_seconds is not None:
            raise ValueError("Cannot specify both lost_track_buffer and buffer_seconds")
        if lost_track_buffer is not None:
            self._lost_track_buffer = _validate_int(
                lost_track_buffer, "lost_track_buffer", min_value=0
            )
            self._buffer_seconds: float | None = None
            min_lost_frames = 0
            sdk_lost_frames: int | None = self._lost_track_buffer
        else:
            buf_sec = (
                2.0
                if buffer_seconds is None
                else _validate_float(
                    buffer_seconds, "buffer_seconds", min_value=0.0, min_inclusive=False
                )
            )
            buf_frames_raw = buf_sec * self._frame_rate
            if not math.isfinite(buf_frames_raw) or buf_frames_raw > float(1 << 50):
                raise ValueError(
                    "buffer_seconds * frame_rate must be finite and within range, got "
                    f"{buf_sec!r} * {self._frame_rate!r}"
                )
            self._buffer_seconds = buf_sec
            self._lost_track_buffer = max(5, round(buf_frames_raw))
            min_lost_frames = 5
            sdk_lost_frames = None

        self._cbiou_beta1 = _validate_float(
            cbiou_beta1, "cbiou_beta1", min_value=0.0, min_inclusive=True
        )
        self._cbiou_beta2 = _validate_float(
            cbiou_beta2, "cbiou_beta2", min_value=0.0, min_inclusive=True
        )
        self._size_ratio_max = _validate_size_ratio_max(size_ratio_max)

        self._stage1_iou_threshold = _validate_float(
            stage1_iou_threshold,
            "stage1_iou_threshold",
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=True,
        )
        self._stage2_iou_threshold = _validate_float(
            stage2_iou_threshold,
            "stage2_iou_threshold",
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=True,
        )
        self._stage3_iou_threshold = _validate_float(
            stage3_iou_threshold,
            "stage3_iou_threshold",
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=True,
        )
        self._tentative_iou_threshold = _validate_float(
            tentative_iou_threshold,
            "tentative_iou_threshold",
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=True,
        )
        self._occlusion_iou_threshold = _validate_float(
            occlusion_iou_threshold,
            "occlusion_iou_threshold",
            min_value=0.0,
            min_inclusive=True,
            max_value=1.0,
            max_inclusive=True,
        )

        use_nsa_flag = _validate_bool(use_nsa_kalman, "use_nsa_kalman")
        alpha_min = _validate_float(nsa_alpha_min, "nsa_alpha_min", min_value=0.0, min_inclusive=False)
        alpha_max = _validate_float(nsa_alpha_max, "nsa_alpha_max", min_value=0.0, min_inclusive=False)
        if alpha_max < alpha_min:
            raise ValueError(f"nsa_alpha_max ({alpha_max}) must be >= nsa_alpha_min ({alpha_min})")
        damp = _validate_float(
            coasting_velocity_damping,
            "coasting_velocity_damping",
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=True,
        )

        self._use_cmc = _validate_bool(use_cmc, "use_cmc")
        self._cmc: SparseOpticalFlowCMC | None = None
        if self._use_cmc:
            from tracking.sct.cmc import SparseOpticalFlowCMC

            if cmc is None:
                self._cmc = SparseOpticalFlowCMC()
            elif isinstance(cmc, SparseOpticalFlowCMC):
                self._cmc = cmc
            elif isinstance(cmc, Mapping):
                self._cmc = SparseOpticalFlowCMC.from_config(cmc)
            else:
                raise TypeError(
                    f"cmc must be SparseOpticalFlowCMC, Mapping, or None, got {type(cmc).__name__}"
                )
        elif cmc is not None:
            from tracking.sct.cmc import SparseOpticalFlowCMC

            if isinstance(cmc, Mapping):
                SparseOpticalFlowCMC.from_config(cmc)
            elif not isinstance(cmc, SparseOpticalFlowCMC):
                raise TypeError(
                    f"cmc must be SparseOpticalFlowCMC, Mapping, or None, got {type(cmc).__name__}"
                )

        self._last_cmc_fallback_reason: str | None = None

        sdk_cfg = UnifiedTrackerConfig.p1_cmc_preset(
            high_conf=self._high_conf_det_threshold,
            conf_low=self._conf_low,
            activation_thres=self._track_activation_threshold,
            min_consecutive_frames=self._minimum_consecutive_frames,
            frame_rate=self._frame_rate,
            lost_track_buffer_frames=sdk_lost_frames if sdk_lost_frames is not None else 0,
            buffer_seconds=self._buffer_seconds,
            min_lost_buffer_frames=min_lost_frames,
            biou_expand_mode="half",
            beta_1=self._cbiou_beta1,
            b_base=self._cbiou_beta2,
            tentative_beta=self._cbiou_beta1,
            size_ratio_max=self._size_ratio_max,
            min_biou_s1=self._stage1_iou_threshold,
            min_biou_s2=self._stage2_iou_threshold,
            min_biou_low=self._stage3_iou_threshold,
            tentative_iou_threshold=self._tentative_iou_threshold,
            occlusion_iou_threshold=self._occlusion_iou_threshold,
            lost_vel_damping=damp,
            stage4_low_include_lost=include_lost_low,
            kalman=SdkKalmanConfig(
                use_nsa_kalman=use_nsa_flag,
                nsa_alpha_min=alpha_min,
                nsa_alpha_max=alpha_max,
                coasting_velocity_damping=damp,
                nsa_mode="inv_conf_var",
                damp_pos_velocity=False,
                min_box_size=1.0,
                init_pos_uses_qp=True,
            ),
        )
        self._backend_fallback_reason: str | None = None
        if requested_backend == "rust":
            from tracking.sct.rust_backend import load_rust_sct_module

            load_rust_sct_module()
        try:
            self._sdk = UnifiedTracker(sdk_cfg, backend=requested_backend)
        except Exception as exc:
            if requested_backend == "auto":
                # The wheel imported but cannot build a tracker (e.g. built from another SDK).
                # This package does not log; the owner of the tracker reports the reason.
                self._backend_fallback_reason = f"{type(exc).__name__}: {exc}"
                self._sdk = UnifiedTracker(sdk_cfg, backend="python")
            elif isinstance(exc, ImportError):
                raise RuntimeError(
                    "Rust SCT backend requested ('cv_edge_sdk_rs'), but the extension could not be "
                    "imported."
                ) from exc
            else:
                raise
        self._backend_name: Literal["python", "rust"] = (
            "rust" if self._sdk.backend_name == "rust" else "python"
        )

    @property
    def backend(self) -> Literal["python", "rust"]:
        """Resolved execution backend ('python' or 'rust')."""
        return self._backend_name

    @property
    def backend_fallback_reason(self) -> str | None:
        """Why ``backend='auto'`` fell back to python after a Rust init error, else None."""
        return self._backend_fallback_reason

    @property
    def frame_rate(self) -> float:
        """Configured frame rate in frames per second."""
        return self._frame_rate

    @property
    def lost_track_buffer(self) -> int:
        """Maximum missed frames before an active LOST track expires."""
        return self._lost_track_buffer

    @property
    def requires_frame_bgr(self) -> bool:
        """Whether update() consumes raw BGR frames for online CMC."""
        return self._use_cmc

    @property
    def alive_track_count(self) -> int:
        """Number of confirmed tracks currently alive (TRACKED + LOST)."""
        return self._sdk.alive_track_count

    @property
    def pending_track_count(self) -> int:
        """Number of unconfirmed TENTATIVE tracks awaiting confirmation."""
        return self._sdk.pending_track_count

    @property
    def last_cmc_fallback_reason(self) -> str | None:
        """Fallback reason from the last frame's online CMC call, or None."""
        return self._last_cmc_fallback_reason

    def _resolve_warp_matrix(
        self,
        detections: Detection,
        frame_id: int,
        ts_ms: int,
        *,
        frame_bgr: np.ndarray | None,
        validated_warp: np.ndarray | None,
    ) -> np.ndarray | None:
        """Resolve camera motion affine warp (explicit warp > online CMC > identity)."""
        if validated_warp is not None:
            self._last_cmc_fallback_reason = None
            return validated_warp
        if self._use_cmc and self._cmc is not None and frame_bgr is not None:
            from tracking.sct.cmc import filter_cmc_mask_boxes

            mask_boxes = filter_cmc_mask_boxes(
                detections,
                min_conf=self._cmc.mask_conf_threshold,
            )
            est_warp = self._cmc.estimate(
                frame_bgr,
                mask_boxes,
                frame_id=frame_id,
                ts_ms=ts_ms,
            )
            self._last_cmc_fallback_reason = self._cmc.last_fallback_reason
            return np.asarray(est_warp, dtype=np.float64)
        self._last_cmc_fallback_reason = None
        return None

    def update(
        self,
        detections: Detection,
        frame_id: int,
        ts_ms: int,
        *,
        frame_bgr: np.ndarray | None = None,
        warp_matrix: np.ndarray | None = None,
    ) -> tuple[list[TrackState], list[ClosedTrackEvent]]:
        """Advance tracking by one frame across all canonical classes."""
        frame_id_val = _validate_int(frame_id, "frame_id", min_value=-2**63)
        ts_ms_val = _validate_int(ts_ms, "ts_ms", min_value=0)
        validated_warp = _validate_warp_matrix(warp_matrix) if warp_matrix is not None else None
        xyxy, conf, cls_raw, cls_is_float = _validate_detections_atomic(detections)

        warp = self._resolve_warp_matrix(
            detections,
            frame_id_val,
            ts_ms_val,
            frame_bgr=frame_bgr,
            validated_warp=validated_warp,
        )

        raw_dets: list[RawDetection] = []
        for idx in range(len(xyxy)):
            x1, y1, x2, y2 = (
                float(xyxy[idx, 0]),
                float(xyxy[idx, 1]),
                float(xyxy[idx, 2]),
                float(xyxy[idx, 3]),
            )
            if x2 <= x1 or y2 <= y1:
                continue
            det_conf = float(conf[idx])
            if det_conf < self._conf_low:
                continue
            cid = _resolve_canonical_cls_id(cls_raw[idx], cls_is_float=cls_is_float)
            if cid is None:
                continue
            raw_dets.append(RawDetection(xyxy=(x1, y1, x2, y2), conf=det_conf, class_id=cid))

        outputs = self._sdk.update(
            raw_dets,
            frame_idx=frame_id_val,
            ts_ms=ts_ms_val,
            affine_warp=warp,
        )
        closed_recs = self._sdk.pop_closed_tracks()

        active_tracks = [
            TrackState(
                local_id=int(out.track_id),
                bbox_xywh=(
                    float(out.xyxy[0]),
                    float(out.xyxy[1]),
                    float(out.xyxy[2] - out.xyxy[0]),
                    float(out.xyxy[3] - out.xyxy[1]),
                ),
                foot_xy=(float(out.foot_xy[0]), float(out.foot_xy[1])),
                conf=min(1.0, max(0.0, float(out.conf))),
                cls_id=int(out.class_id),
                cls_name=CANONICAL_ID_TO_NAME[int(out.class_id)],
                is_occluded=bool(out.is_occluded),
            )
            for out in outputs
        ]
        closed_events = [
            ClosedTrackEvent(
                local_id=int(rec.track_id),
                start_ts_ms=int(rec.start_ts_ms),
                end_ts_ms=int(rec.end_ts_ms),
                total_frames=int(rec.total_frames),
            )
            for rec in closed_recs
        ]
        closed_events.sort(key=lambda ev: ev.local_id)
        return active_tracks, closed_events

    def flush_closed(self) -> list[ClosedTrackEvent]:
        """Emit ClosedTrackEvent for confirmed TRACKED/LOST tracks, excluding TENTATIVE."""
        flushed = [
            ClosedTrackEvent(
                local_id=int(rec.track_id),
                start_ts_ms=int(rec.start_ts_ms),
                end_ts_ms=int(rec.end_ts_ms),
                total_frames=int(rec.total_frames),
            )
            for rec in self._sdk.flush_closed()
        ]
        flushed.sort(key=lambda ev: ev.local_id)
        self._last_cmc_fallback_reason = None
        if self._cmc is not None:
            self._cmc.reset()
        return flushed

    def reset(self) -> None:
        """Clear all tracks, reset CMC, and restart 1-based local_id allocation."""
        self._sdk.reset()
        self._last_cmc_fallback_reason = None
        if self._cmc is not None:
            self._cmc.reset()
