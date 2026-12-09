"""FPS-invariant improved single-camera tracker with C-BIoU, NSA Kalman, and optional CMC."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from tracking.sct.base import BaseTracker
from tracking.sct.cbiou import compute_iou_matrix, linear_match
from tracking.sct.kalman import KalmanConfig, ScaleProportionalKalman, warp_kalman_state
from tracking.types import CANONICAL_ID_TO_NAME, ClosedTrackEvent, Detection, TrackState

if TYPE_CHECKING:
    from tracking.sct.cmc import SparseOpticalFlowCMC
    from tracking.sct.rust_backend import RustSCTCoreAdapter

_MIN_WARP_DET: float = 1e-6
_IDENTITY_WARP_ATOL: float = 1e-7
_IDENTITY_WARP: np.ndarray = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
_VALID_BACKENDS: frozenset[str] = frozenset({"python", "rust", "auto"})


class TrackLifecycle(str, Enum):
    """Lifecycle states for a managed single-camera tracklet."""

    TENTATIVE = "tentative"
    TRACKED = "tracked"
    LOST = "lost"


@dataclass(slots=True)
class _FilteredDet:
    """Validated, canonical-class detection ready for cascade association."""

    xyxy: np.ndarray
    z_xc_yc_w_h: np.ndarray
    conf: float


@dataclass(slots=True)
class _Tracklet:
    """Internal per-object Kalman state and lifecycle metadata."""

    cls_id: int
    state: TrackLifecycle
    mean: np.ndarray
    cov: np.ndarray
    hits: int
    time_since_update: int
    last_matched_conf: float
    local_id: int | None = None
    start_ts_ms: int = 0
    end_ts_ms: int = 0
    total_frames: int = 0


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


def _is_non_identity_warp(warp: np.ndarray | None) -> bool:
    """Return True if warp matrix differs materially from 2x3 identity."""
    if warp is None:
        return False
    return float(np.max(np.abs(warp - _IDENTITY_WARP))) >= _IDENTITY_WARP_ATOL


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


def _tracks_to_xyxy(tracks: list[_Tracklet]) -> np.ndarray:
    """Extract (N, 4) predicted XYXY boxes from tracklets."""
    if not tracks:
        return np.zeros((0, 4), dtype=np.float64)
    return np.vstack([ScaleProportionalKalman.mean_to_xyxy(trk.mean) for trk in tracks])


def _dets_to_xyxy(dets: list[_FilteredDet]) -> np.ndarray:
    """Extract (M, 4) XYXY boxes from filtered detections."""
    if not dets:
        return np.zeros((0, 4), dtype=np.float64)
    return np.vstack([det.xyxy for det in dets])


class ImprovedSCTTracker(BaseTracker):
    """Per-class C-BIoU + NSA Kalman single-camera tracker with FPS-invariant buffering."""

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
    ) -> None:
        requested_backend = _validate_backend(backend)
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
        else:
            buf_sec = (
                2.0
                if buffer_seconds is None
                else _validate_float(
                    buffer_seconds, "buffer_seconds", min_value=0.0, min_inclusive=False
                )
            )
            buf_frames_raw = buf_sec * self._frame_rate
            if not math.isfinite(buf_frames_raw):
                raise ValueError(
                    "buffer_seconds * frame_rate must be finite, got "
                    f"{buf_sec!r} * {self._frame_rate!r}"
                )
            self._buffer_seconds = buf_sec
            self._lost_track_buffer = max(5, round(buf_frames_raw))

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

        kalman_cfg = KalmanConfig(
            use_nsa_kalman=use_nsa_kalman,
            nsa_alpha_min=nsa_alpha_min,
            nsa_alpha_max=nsa_alpha_max,
            coasting_velocity_damping=coasting_velocity_damping,
        )
        self._kalman = ScaleProportionalKalman(kalman_cfg)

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

        self._tracks: dict[int, list[_Tracklet]] = {cls_id: [] for cls_id in CANONICAL_ID_TO_NAME}
        self._next_local_id: int = 1
        self._last_cmc_fallback_reason: str | None = None

        self._rust_core: RustSCTCoreAdapter | None = None
        if requested_backend == "python":
            self._backend_name: Literal["python", "rust"] = "python"
        else:
            from tracking.sct.rust_backend import RustSCTCoreAdapter, is_rust_sct_available

            if requested_backend == "rust" or is_rust_sct_available():
                self._rust_core = RustSCTCoreAdapter(
                    conf_low=self._conf_low,
                    track_activation_threshold=self._track_activation_threshold,
                    high_conf_det_threshold=self._high_conf_det_threshold,
                    minimum_consecutive_frames=self._minimum_consecutive_frames,
                    frame_rate=self._frame_rate,
                    lost_track_buffer=(
                        None if self._buffer_seconds is not None else self._lost_track_buffer
                    ),
                    buffer_seconds=self._buffer_seconds,
                    cbiou_beta1=self._cbiou_beta1,
                    cbiou_beta2=self._cbiou_beta2,
                    size_ratio_max=self._size_ratio_max,
                    stage1_iou_threshold=self._stage1_iou_threshold,
                    stage2_iou_threshold=self._stage2_iou_threshold,
                    stage3_iou_threshold=self._stage3_iou_threshold,
                    tentative_iou_threshold=self._tentative_iou_threshold,
                    occlusion_iou_threshold=self._occlusion_iou_threshold,
                    use_nsa_kalman=kalman_cfg.use_nsa_kalman,
                    nsa_alpha_min=kalman_cfg.nsa_alpha_min,
                    nsa_alpha_max=kalman_cfg.nsa_alpha_max,
                    coasting_velocity_damping=kalman_cfg.coasting_velocity_damping,
                    sigma_p=kalman_cfg.sigma_p,
                    sigma_s=kalman_cfg.sigma_s,
                    sigma_qp=kalman_cfg.sigma_qp,
                    sigma_qs=kalman_cfg.sigma_qs,
                    sigma_qv=kalman_cfg.sigma_qv,
                    sigma_qvs=kalman_cfg.sigma_qvs,
                )
                self._backend_name = "rust"
            else:
                self._backend_name = "python"

    @property
    def backend(self) -> Literal["python", "rust"]:
        """Resolved execution backend ('python' or 'rust')."""
        return self._backend_name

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
        if self._rust_core is not None:
            return self._rust_core.alive_track_count
        return sum(
            1
            for cls_tracks in self._tracks.values()
            for trk in cls_tracks
            if trk.state in (TrackLifecycle.TRACKED, TrackLifecycle.LOST)
        )

    @property
    def pending_track_count(self) -> int:
        """Number of unconfirmed TENTATIVE tracks awaiting confirmation."""
        if self._rust_core is not None:
            return self._rust_core.pending_track_count
        return sum(
            1
            for cls_tracks in self._tracks.values()
            for trk in cls_tracks
            if trk.state == TrackLifecycle.TENTATIVE
        )

    @property
    def last_cmc_fallback_reason(self) -> str | None:
        """Fallback reason from the last frame's online CMC call, or None."""
        return self._last_cmc_fallback_reason

    def _allocate_local_id(self) -> int:
        local_id = self._next_local_id
        self._next_local_id += 1
        return local_id

    def _filter_per_class_detections(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls_raw: np.ndarray,
        *,
        cls_is_float: bool,
    ) -> dict[int, tuple[list[_FilteredDet], list[_FilteredDet]]]:
        """Filter degenerate/unknown boxes (CV_TRACK_002) and split high/low confidence per class."""
        per_class: dict[int, tuple[list[_FilteredDet], list[_FilteredDet]]] = {
            cid: ([], []) for cid in CANONICAL_ID_TO_NAME
        }
        for idx in range(len(xyxy)):
            x1, y1, x2, y2 = (
                float(xyxy[idx, 0]),
                float(xyxy[idx, 1]),
                float(xyxy[idx, 2]),
                float(xyxy[idx, 3]),
            )
            w = x2 - x1
            h = y2 - y1
            if w <= 0.0 or h <= 0.0:
                continue
            det_conf = float(conf[idx])
            if det_conf < self._conf_low:
                continue
            cid = _resolve_canonical_cls_id(cls_raw[idx], cls_is_float=cls_is_float)
            if cid is None:
                continue
            det = _FilteredDet(
                xyxy=np.array([x1, y1, x2, y2], dtype=np.float64),
                z_xc_yc_w_h=np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2), w, h], dtype=np.float64),
                conf=det_conf,
            )
            high_list, low_list = per_class[cid]
            if det_conf >= self._high_conf_det_threshold:
                high_list.append(det)
            else:
                low_list.append(det)
        return per_class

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

    def _match_stage(
        self,
        tracks: list[_Tracklet],
        dets: list[_FilteredDet],
        beta: float,
        min_biou: float,
    ) -> tuple[list[tuple[_Tracklet, _FilteredDet]], list[_Tracklet], list[_FilteredDet]]:
        """Run one finite C-BIoU Hungarian association stage."""
        if not tracks or not dets:
            return [], list(tracks), list(dets)
        matched_idx, unmatched_r, unmatched_c = linear_match(
            _tracks_to_xyxy(tracks),
            _dets_to_xyxy(dets),
            beta=beta,
            min_biou=min_biou,
            size_ratio_max=self._size_ratio_max,
        )
        matched = [(tracks[r], dets[c]) for r, c in matched_idx]
        unmatched_tracks = [tracks[r] for r in unmatched_r]
        unmatched_dets = [dets[c] for c in unmatched_c]
        return matched, unmatched_tracks, unmatched_dets

    def _update_matched_track(self, track: _Tracklet, det: _FilteredDet, ts_ms: int) -> None:
        """Update a matched tracklet's Kalman posterior and lifecycle metadata."""
        clamped_conf = min(1.0, max(0.0, det.conf))
        track.mean, track.cov = self._kalman.update(
            track.mean,
            track.cov,
            det.z_xc_yc_w_h,
            conf=clamped_conf,
        )
        track.time_since_update = 0
        track.last_matched_conf = clamped_conf
        track.hits += 1

        if track.state in (TrackLifecycle.TRACKED, TrackLifecycle.LOST):
            track.state = TrackLifecycle.TRACKED
            track.end_ts_ms = max(track.end_ts_ms, ts_ms)
            track.total_frames += 1
            return

        if track.hits >= self._minimum_consecutive_frames:
            track.state = TrackLifecycle.TRACKED
            track.local_id = self._allocate_local_id()
            track.start_ts_ms = ts_ms
            track.end_ts_ms = ts_ms
            track.total_frames = 1

    def _spawn_track(self, cls_id: int, det: _FilteredDet, ts_ms: int) -> _Tracklet:
        """Create a new tracklet (immediately TRACKED if minimum_consecutive_frames <= 1)."""
        mean, cov = self._kalman.initiate(det.z_xc_yc_w_h)
        clamped_conf = min(1.0, max(0.0, det.conf))
        if self._minimum_consecutive_frames <= 1:
            return _Tracklet(
                cls_id=cls_id,
                state=TrackLifecycle.TRACKED,
                mean=mean,
                cov=cov,
                hits=1,
                time_since_update=0,
                last_matched_conf=clamped_conf,
                local_id=self._allocate_local_id(),
                start_ts_ms=ts_ms,
                end_ts_ms=ts_ms,
                total_frames=1,
            )
        return _Tracklet(
            cls_id=cls_id,
            state=TrackLifecycle.TENTATIVE,
            mean=mean,
            cov=cov,
            hits=1,
            time_since_update=0,
            last_matched_conf=clamped_conf,
        )

    def _apply_occlusion_flags(
        self,
        active_tracks: list[TrackState],
        emitted_xyxy: list[np.ndarray],
    ) -> None:
        """Mark emitted TrackStates with standard unbuffered (beta=0.0) cross-class IoU."""
        if len(active_tracks) < 2:
            return
        boxes = np.vstack(emitted_xyxy)
        iou_mat = compute_iou_matrix(boxes, boxes)
        np.fill_diagonal(iou_mat, 0.0)
        occluded = np.any(iou_mat > self._occlusion_iou_threshold, axis=1)
        for idx, track_state in enumerate(active_tracks):
            track_state.is_occluded = bool(occluded[idx])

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
        # Step 0: Atomic pre-check before touching CMC or any Kalman state.
        frame_id_val = _validate_int(frame_id, "frame_id", min_value=-2**63)
        ts_ms_val = _validate_int(ts_ms, "ts_ms", min_value=0)
        validated_warp = _validate_warp_matrix(warp_matrix) if warp_matrix is not None else None
        xyxy, conf, cls_raw, cls_is_float = _validate_detections_atomic(detections)

        # Step 1: Resolve camera-wide affine warp once per frame.
        warp = self._resolve_warp_matrix(
            detections,
            frame_id_val,
            ts_ms_val,
            frame_bgr=frame_bgr,
            validated_warp=validated_warp,
        )
        if self._rust_core is not None:
            return self._rust_core.step(
                xyxy,
                conf,
                cls_raw,
                frame_id=frame_id_val,
                ts_ms=ts_ms_val,
                warp_matrix=warp,
            )

        per_class_dets = self._filter_per_class_detections(
            xyxy, conf, cls_raw, cls_is_float=cls_is_float
        )
        apply_warp = _is_non_identity_warp(warp)

        active_tracks: list[TrackState] = []
        emitted_xyxy: list[np.ndarray] = []
        closed_events: list[ClosedTrackEvent] = []

        for cls_id in CANONICAL_ID_TO_NAME:
            cls_tracks = self._tracks[cls_id]
            high_dets, low_dets = per_class_dets[cls_id]

            # Step 2: Predict & CMC-warp every track (TRACKED, LOST, TENTATIVE).
            for trk in cls_tracks:
                trk.mean, trk.cov = self._kalman.predict(
                    trk.mean,
                    trk.cov,
                    is_lost=(trk.state == TrackLifecycle.LOST),
                )
                if apply_warp and warp is not None:
                    trk.mean, trk.cov = warp_kalman_state(trk.mean, trk.cov, warp)

            # Step 3: Deterministic 4-stage C-BIoU cascade matching.
            confirmed_active = [t for t in cls_tracks if t.state == TrackLifecycle.TRACKED]
            lost_tracks = [t for t in cls_tracks if t.state == TrackLifecycle.LOST]
            unconfirmed_tracks = [t for t in cls_tracks if t.state == TrackLifecycle.TENTATIVE]

            matched_s1, unmatched_active_s1, high_after_s1 = self._match_stage(
                confirmed_active,
                high_dets,
                self._cbiou_beta1,
                self._stage1_iou_threshold,
            )
            matched_s2, unmatched_s2, high_after_s2 = self._match_stage(
                unmatched_active_s1 + lost_tracks,
                high_after_s1,
                self._cbiou_beta2,
                self._stage2_iou_threshold,
            )
            unmatched_active_s2 = [t for t in unmatched_s2 if t.state == TrackLifecycle.TRACKED]
            unmatched_lost_s2 = [t for t in unmatched_s2 if t.state == TrackLifecycle.LOST]

            matched_s3, unmatched_active_s3, _ = self._match_stage(
                unmatched_active_s2,
                low_dets,
                self._cbiou_beta1,
                self._stage3_iou_threshold,
            )
            matched_s4, _unmatched_tentative_s4, high_after_s4 = self._match_stage(
                unconfirmed_tracks,
                high_after_s2,
                self._cbiou_beta1,
                self._tentative_iou_threshold,
            )

            # Step 4: Update matched pairs.
            surviving_tracks: list[_Tracklet] = []
            for trk, det in matched_s1 + matched_s2 + matched_s3 + matched_s4:
                self._update_matched_track(trk, det, ts_ms_val)
                surviving_tracks.append(trk)

            # Step 5: Drop unmatched TENTATIVE tracks silently; coast/expire confirmed tracks; spawn new.
            for trk in unmatched_active_s3 + unmatched_lost_s2:
                trk.state = TrackLifecycle.LOST
                trk.time_since_update += 1
                if trk.time_since_update > self._lost_track_buffer:
                    assert trk.local_id is not None
                    closed_events.append(
                        ClosedTrackEvent(
                            local_id=trk.local_id,
                            start_ts_ms=trk.start_ts_ms,
                            end_ts_ms=trk.end_ts_ms,
                            total_frames=trk.total_frames,
                        )
                    )
                else:
                    surviving_tracks.append(trk)

            for det in high_after_s4:
                if det.conf >= self._track_activation_threshold:
                    surviving_tracks.append(self._spawn_track(cls_id, det, ts_ms_val))

            self._tracks[cls_id] = surviving_tracks

            # Step 6 (per class collection): Emit only matched TRACKED tracks (time_since_update == 0).
            for trk in surviving_tracks:
                if trk.state != TrackLifecycle.TRACKED or trk.time_since_update != 0:
                    continue
                assert trk.local_id is not None
                bbox_xywh, foot_xy = ScaleProportionalKalman.mean_to_bbox_xywh_and_foot(trk.mean)
                active_tracks.append(
                    TrackState(
                        local_id=trk.local_id,
                        bbox_xywh=bbox_xywh,
                        foot_xy=foot_xy,
                        conf=min(1.0, max(0.0, trk.last_matched_conf)),
                        cls_id=cls_id,
                        cls_name=CANONICAL_ID_TO_NAME[cls_id],
                        is_occluded=False,
                    )
                )
                emitted_xyxy.append(ScaleProportionalKalman.mean_to_xyxy(trk.mean))

        self._apply_occlusion_flags(active_tracks, emitted_xyxy)
        closed_events.sort(key=lambda ev: ev.local_id)
        return active_tracks, closed_events

    def flush_closed(self) -> list[ClosedTrackEvent]:
        """Emit ClosedTrackEvent for confirmed TRACKED/LOST tracks, excluding TENTATIVE."""
        if self._rust_core is not None:
            flushed = self._rust_core.flush_closed()
        else:
            flushed = []
            for cls_tracks in self._tracks.values():
                for trk in cls_tracks:
                    if trk.state not in (TrackLifecycle.TRACKED, TrackLifecycle.LOST):
                        continue
                    assert trk.local_id is not None
                    flushed.append(
                        ClosedTrackEvent(
                            local_id=trk.local_id,
                            start_ts_ms=trk.start_ts_ms,
                            end_ts_ms=trk.end_ts_ms,
                            total_frames=trk.total_frames,
                        )
                    )
                cls_tracks.clear()
            flushed.sort(key=lambda ev: ev.local_id)
        self._last_cmc_fallback_reason = None
        if self._cmc is not None:
            self._cmc.reset()
        return flushed

    def reset(self) -> None:
        """Clear all tracks, reset CMC, and restart 1-based local_id allocation."""
        if self._rust_core is not None:
            self._rust_core.reset()
        self._next_local_id = 1
        for cls_tracks in self._tracks.values():
            cls_tracks.clear()
        self._last_cmc_fallback_reason = None
        if self._cmc is not None:
            self._cmc.reset()
