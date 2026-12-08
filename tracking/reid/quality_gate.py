"""Lazy quality-aware keyframe gate for Edge Re-ID extraction."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from tracking.types import ClosedTrackEvent, TrackState

TriggerReason = Literal["TRACK_BIRTH", "OCCLUSION_RECOVERY", "QUALITY_REFRESH", "EXIT_ROI"]

_VALID_TRIGGERS: frozenset[str] = frozenset(
    {"TRACK_BIRTH", "OCCLUSION_RECOVERY", "QUALITY_REFRESH", "EXIT_ROI"}
)
_DEFAULT_AREA_REF_PX_BY_CLASS: dict[int, float] = {
    0: 4608.0,
    1: 3072.0,
    2: 4096.0,
    3: 4096.0,
    4: 4096.0,
    5: 4096.0,
}


def _to_non_bool_int(value: Any, name: str) -> int:
    """Validate and return an integer rejecting booleans and floats."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__} ({value!r})")
    return int(value)


def _to_finite_float(value: Any, name: str) -> float:
    """Validate and return a finite float rejecting booleans and non-finite values."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_unit_float(value: Any, name: str) -> float:
    """Validate a finite float in [0.0, 1.0]."""
    val = _to_finite_float(value, name)
    if val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return val


def _validate_positive_float(value: Any, name: str) -> float:
    """Validate a finite float strictly > 0.0."""
    val = _to_finite_float(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {value!r}")
    return val


@dataclass(frozen=True, slots=True)
class QualityGateConfig:
    """Configuration for LazyQualityGate."""

    enabled: bool = True
    min_quality: float = 0.45
    min_area_px: float = 400.0
    max_occlusion_iou: float = 0.45
    weights: tuple[float, float, float, float] = (0.40, 0.35, 0.25, 0.00)
    area_ref_px_by_class: Mapping[int, float] = field(
        default_factory=lambda: dict(_DEFAULT_AREA_REF_PX_BY_CLASS)
    )
    default_area_ref_px: float = 4096.0
    occlusion_high_iou: float = 0.35
    occlusion_clear_iou: float = 0.15
    quality_improve_delta: float = 0.10
    refresh_interval_ms: int = 2000
    max_keyframes_per_track: int = 8
    exit_rois: Sequence[Sequence[tuple[float, float]]] = ()
    exit_rois_normalized: bool = True
    sharpness_ref: float = 500.0

    def __post_init__(self) -> None:
        """Strictly validate configuration types, bounds, weights, and polygons."""
        if not isinstance(self.enabled, bool):
            raise TypeError(f"enabled must be a bool, got {type(self.enabled).__name__}")
        if not isinstance(self.exit_rois_normalized, bool):
            raise TypeError(
                f"exit_rois_normalized must be a bool, got {type(self.exit_rois_normalized).__name__}"
            )

        object.__setattr__(self, "min_quality", _validate_unit_float(self.min_quality, "min_quality"))
        object.__setattr__(self, "min_area_px", _validate_positive_float(self.min_area_px, "min_area_px"))
        object.__setattr__(
            self,
            "max_occlusion_iou",
            _validate_unit_float(self.max_occlusion_iou, "max_occlusion_iou"),
        )
        occ_clear = _validate_unit_float(self.occlusion_clear_iou, "occlusion_clear_iou")
        occ_high = _validate_unit_float(self.occlusion_high_iou, "occlusion_high_iou")
        if occ_clear > occ_high:
            raise ValueError(
                f"occlusion_clear_iou ({occ_clear}) must be <= occlusion_high_iou ({occ_high})"
            )
        object.__setattr__(self, "occlusion_clear_iou", occ_clear)
        object.__setattr__(self, "occlusion_high_iou", occ_high)
        object.__setattr__(
            self,
            "quality_improve_delta",
            _validate_unit_float(self.quality_improve_delta, "quality_improve_delta"),
        )
        object.__setattr__(
            self,
            "default_area_ref_px",
            _validate_positive_float(self.default_area_ref_px, "default_area_ref_px"),
        )
        object.__setattr__(
            self, "sharpness_ref", _validate_positive_float(self.sharpness_ref, "sharpness_ref")
        )

        refresh_ms = _to_non_bool_int(self.refresh_interval_ms, "refresh_interval_ms")
        if refresh_ms < 0:
            raise ValueError(f"refresh_interval_ms must be >= 0, got {refresh_ms}")
        object.__setattr__(self, "refresh_interval_ms", refresh_ms)

        max_kf = _to_non_bool_int(self.max_keyframes_per_track, "max_keyframes_per_track")
        if max_kf < 1:
            raise ValueError(f"max_keyframes_per_track must be >= 1, got {max_kf}")
        object.__setattr__(self, "max_keyframes_per_track", max_kf)

        if not isinstance(self.weights, Sequence) or len(self.weights) != 4:
            raise ValueError("weights must be a 4-tuple (w_conf, w_occ, w_area, w_sharp)")
        parsed_weights = tuple(
            _validate_unit_float(w, f"weights[{idx}]") for idx, w in enumerate(self.weights)
        )
        if abs(sum(parsed_weights) - 1.0) >= 1e-6:
            raise ValueError(f"sum(weights) must equal 1.0, got {sum(parsed_weights)}")
        object.__setattr__(self, "weights", parsed_weights)

        if not isinstance(self.area_ref_px_by_class, Mapping):
            raise TypeError("area_ref_px_by_class must be a mapping")
        parsed_area_refs: dict[int, float] = {}
        for k, v in self.area_ref_px_by_class.items():
            cls_id = _to_non_bool_int(k, "area_ref_px_by_class key")
            parsed_area_refs[cls_id] = _validate_positive_float(
                v, f"area_ref_px_by_class[{cls_id}]"
            )
        object.__setattr__(self, "area_ref_px_by_class", parsed_area_refs)

        parsed_rois: list[tuple[tuple[float, float], ...]] = []
        for poly_idx, poly in enumerate(self.exit_rois):
            if not isinstance(poly, Sequence) or len(poly) < 3:
                raise ValueError(f"exit_rois[{poly_idx}] must have at least 3 vertices")
            pts: list[tuple[float, float]] = []
            for pt_idx, pt in enumerate(poly):
                if not isinstance(pt, Sequence) or len(pt) != 2:
                    raise ValueError(f"exit_rois[{poly_idx}][{pt_idx}] must be a (x, y) pair")
                px = _to_finite_float(pt[0], f"exit_rois[{poly_idx}][{pt_idx}][0]")
                py = _to_finite_float(pt[1], f"exit_rois[{poly_idx}][{pt_idx}][1]")
                pts.append((px, py))
            parsed_rois.append(tuple(pts))
        object.__setattr__(self, "exit_rois", tuple(parsed_rois))


@dataclass(frozen=True, slots=True)
class KeyframeCandidate:
    """Triggered keyframe candidate returned by LazyQualityGate.evaluate()."""

    local_id: int
    cls_id: int
    cls_name: str
    bbox_xywh: tuple[float, float, float, float]
    foot_xy: tuple[float, float]
    frame_id: int
    ts_ms: int
    trigger_reason: TriggerReason
    quality_score: float
    occlusion_iou: float
    needs_crop_cache: bool


@dataclass(frozen=True, slots=True)
class FallbackKeyframeCandidate:
    """Best sub-threshold (or uncommitted) candidate retained for zero-keyframe close."""

    local_id: int
    cls_id: int
    cls_name: str
    bbox_xywh: tuple[float, float, float, float]
    foot_xy: tuple[float, float]
    frame_id: int
    ts_ms: int
    trigger_reason: TriggerReason
    quality_score: float
    occlusion_iou: float


@dataclass(slots=True)
class _TrackGateState:
    """Mutable per-track gating lifecycle state."""

    keyframes_sent: int = 0
    best_sent_quality: float = -1.0
    last_sent_ts_ms: int | None = None
    last_seen_frame_id: int | None = None
    was_occluded_or_lost: bool = False
    exit_roi_sent: bool = False
    best_fallback: FallbackKeyframeCandidate | None = None
    last_evaluated_occ_iou: float = 0.0
    last_evaluated_is_occluded: bool = False


def _compute_pairwise_max_iou(boxes_xywh: np.ndarray) -> np.ndarray:
    """Compute max_{j != i} pairwise IoU for (N, 4) XYWH boxes."""
    n = boxes_xywh.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    x1 = boxes_xywh[:, 0]
    y1 = boxes_xywh[:, 1]
    w = np.maximum(boxes_xywh[:, 2], 0.0)
    h = np.maximum(boxes_xywh[:, 3], 0.0)
    x2 = x1 + w
    y2 = y1 + h
    areas = w * h

    inter_w = np.maximum(np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :]), 0.0)
    inter_h = np.maximum(np.minimum(y2[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :]), 0.0)
    inter = inter_w * inter_h
    union = areas[:, None] + areas[None, :] - inter
    iou_mat = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
    np.fill_diagonal(iou_mat, 0.0)
    return iou_mat.max(axis=1)


def _compute_crop_sharpness(
    frame_bgr: np.ndarray,
    bbox_xywh: tuple[float, float, float, float],
    sharpness_ref: float,
) -> float:
    """Lazily import cv2 and score Laplacian variance sharpness normalized to [0, 1]."""
    import cv2

    if frame_bgr.ndim < 2:
        raise ValueError(f"frame_bgr must have at least 2 dimensions, got {frame_bgr.ndim}")
    img_h, img_w = frame_bgr.shape[:2]
    x, y, w, h = bbox_xywh
    x1 = max(0, math.floor(x))
    y1 = max(0, math.floor(y))
    x2 = min(img_w, math.ceil(x + w))
    y2 = min(img_h, math.ceil(y + h))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0

    crop = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    var = float(lap.var())
    if not math.isfinite(var) or var <= 0.0:
        return 0.0
    return min(1.0, var / sharpness_ref)


def _point_on_segment(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    eps: float = 1e-9,
) -> bool:
    """Return True if point (px, py) lies on segment (x1, y1)-(x2, y2)."""
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > eps * max(1.0, abs(x2 - x1) + abs(y2 - y1)):
        return False
    dot = (px - x1) * (px - x2) + (py - y1) * (py - y2)
    return dot <= eps


def _point_in_polygon(px: float, py: float, poly: tuple[tuple[float, float], ...]) -> bool:
    """Ray-casting point-in-polygon check inclusive of polygon boundary."""
    n = len(poly)
    inside = False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if _point_on_segment(px, py, x1, y1, x2, y2):
            return True
        if (y1 > py) != (y2 > py):
            x_intersect = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px <= x_intersect:
                inside = not inside
    return inside


class LazyQualityGate:
    """Quality-aware lazy trigger gate for Edge Re-ID keyframe selection."""

    def __init__(self, config: QualityGateConfig | None = None) -> None:
        self._config: QualityGateConfig = config if config is not None else QualityGateConfig()
        self._states: dict[int, _TrackGateState] = {}
        self._last_fallback_updates: dict[int, FallbackKeyframeCandidate] = {}

    @property
    def config(self) -> QualityGateConfig:
        """Return immutable gate configuration."""
        return self._config

    def _in_exit_roi(
        self, foot_xy: tuple[float, float], frame_wh: tuple[float, float] | None
    ) -> bool:
        if not self._config.exit_rois:
            return False
        px, py = foot_xy
        if self._config.exit_rois_normalized:
            assert frame_wh is not None
            px = px / frame_wh[0]
            py = py / frame_wh[1]
        return any(_point_in_polygon(px, py, poly) for poly in self._config.exit_rois)

    def _select_trigger(
        self,
        state: _TrackGateState,
        *,
        occ_iou: float,
        is_occluded: bool,
        quality_score: float,
        foot_xy: tuple[float, float],
        frame_wh: tuple[float, float] | None,
        ts_ms: int,
    ) -> TriggerReason | None:
        cfg = self._config
        in_exit_roi = self._in_exit_roi(foot_xy, frame_wh)
        recovered = state.was_occluded_or_lost and not is_occluded and occ_iou <= cfg.occlusion_clear_iou

        if not cfg.enabled:
            # M-Base Every-frame Re-ID: emit all valid tracks above min_area_px without M_max cap.
            if state.keyframes_sent == 0:
                return "TRACK_BIRTH"
            if recovered:
                return "OCCLUSION_RECOVERY"
            if in_exit_roi and not state.exit_roi_sent:
                return "EXIT_ROI"
            return "QUALITY_REFRESH"

        if quality_score < cfg.min_quality:
            return None
        if state.keyframes_sent >= cfg.max_keyframes_per_track:
            return None

        # Reserve the final slot (max_keyframes_per_track - 1) for EXIT_ROI when configured and unsent.
        reserve_final_for_exit = (
            bool(cfg.exit_rois)
            and not state.exit_roi_sent
            and cfg.max_keyframes_per_track >= 2
        )
        non_exit_limit = (
            cfg.max_keyframes_per_track - 1 if reserve_final_for_exit else cfg.max_keyframes_per_track
        )

        # Priority 1: TRACK_BIRTH
        if state.keyframes_sent == 0:
            return "TRACK_BIRTH"
        # Priority 2: OCCLUSION_RECOVERY
        if recovered and state.keyframes_sent < non_exit_limit:
            return "OCCLUSION_RECOVERY"
        # Priority 3: EXIT_ROI (allowed up to max_keyframes_per_track)
        if in_exit_roi and not state.exit_roi_sent:
            return "EXIT_ROI"
        # Priority 4: QUALITY_REFRESH
        if state.keyframes_sent < non_exit_limit:
            improved = quality_score >= state.best_sent_quality + cfg.quality_improve_delta
            refreshed = (
                state.last_sent_ts_ms is not None
                and (ts_ms - state.last_sent_ts_ms) >= cfg.refresh_interval_ms
            )
            if improved or refreshed:
                return "QUALITY_REFRESH"

        return None

    def evaluate(
        self,
        tracks: Sequence[TrackState],
        *,
        frame_id: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        frame_bgr: np.ndarray | None = None,
    ) -> list[KeyframeCandidate]:
        """Evaluate current frame tracks and emit keyframe candidates without committing counts."""
        cfg = self._config
        fid = _to_non_bool_int(frame_id, "frame_id")
        if fid < 0:
            raise ValueError(f"frame_id must be >= 0, got {fid}")
        ts = _to_non_bool_int(ts_ms, "ts_ms")
        if ts < 0:
            raise ValueError(f"ts_ms must be >= 0, got {ts}")

        w_c, w_o, w_a, w_s = cfg.weights
        if w_s > 0.0 and frame_bgr is None:
            raise ValueError("frame_bgr is required when weights[3] (w_sharp) > 0.0")
        frame_wh_f: tuple[float, float] | None = None
        if frame_wh is not None:
            if not isinstance(frame_wh, Sequence) or len(frame_wh) != 2:
                raise ValueError("frame_wh must be a (width, height) pair")
            fw = _validate_positive_float(frame_wh[0], "frame_wh[0]")
            fh = _validate_positive_float(frame_wh[1], "frame_wh[1]")
            frame_wh_f = (fw, fh)
        if cfg.exit_rois and cfg.exit_rois_normalized and frame_wh_f is None:
            raise ValueError("frame_wh is required when exit_rois is non-empty and normalized=True")

        self._last_fallback_updates.clear()
        if not tracks:
            return []

        boxes_list: list[tuple[float, float, float, float]] = []
        seen_ids: set[int] = set()
        for trk in tracks:
            lid = _to_non_bool_int(trk.local_id, "track.local_id")
            if lid in seen_ids:
                raise ValueError(f"Duplicate local_id {lid} in single evaluate() frame")
            seen_ids.add(lid)
            bx, by, bw, bh = trk.bbox_xywh
            x = _to_finite_float(bx, "bbox_xywh[0]")
            y = _to_finite_float(by, "bbox_xywh[1]")
            w = _to_finite_float(bw, "bbox_xywh[2]")
            h = _to_finite_float(bh, "bbox_xywh[3]")
            if w < 0.0 or h < 0.0:
                raise ValueError(f"bbox_xywh width and height must be >= 0, got ({w}, {h})")
            boxes_list.append((x, y, w, h))

        boxes_arr = np.asarray(boxes_list, dtype=np.float64)
        occ_ious = _compute_pairwise_max_iou(boxes_arr)

        candidates: list[KeyframeCandidate] = []
        for idx, trk in enumerate(tracks):
            lid = int(trk.local_id)
            bbox_xywh = boxes_list[idx]
            _, _, bw, bh = bbox_xywh
            area = bw * bh
            occ_iou = float(min(1.0, max(0.0, occ_ious[idx])))

            state = self._states.get(lid)
            if state is None:
                state = _TrackGateState()
                self._states[lid] = state

            if state.last_seen_frame_id is not None and fid < state.last_seen_frame_id:
                raise ValueError(
                    f"frame_id ({fid}) must be >= last_seen_frame_id ({state.last_seen_frame_id})"
                )

            was_lost = state.last_seen_frame_id is not None and (fid - state.last_seen_frame_id) > 1
            state.last_seen_frame_id = fid

            # Update occlusion/lost flag BEFORE early area / max_occlusion_iou skip.
            if occ_iou > cfg.occlusion_high_iou or trk.is_occluded or was_lost:
                state.was_occluded_or_lost = True

            # Hard filters: always enforce min_area_px; enforce max_occlusion_iou when enabled=True.
            if area < cfg.min_area_px:
                continue
            if cfg.enabled and occ_iou > cfg.max_occlusion_iou:
                continue

            conf_val = float(min(1.0, max(0.0, _to_finite_float(trk.conf, "track.conf"))))
            fx = _to_finite_float(trk.foot_xy[0], "foot_xy[0]")
            fy = _to_finite_float(trk.foot_xy[1], "foot_xy[1]")
            foot_xy = (fx, fy)

            area_ref = cfg.area_ref_px_by_class.get(int(trk.cls_id), cfg.default_area_ref_px)
            s_area = min(1.0, area / area_ref)
            s_sharp = (
                _compute_crop_sharpness(frame_bgr, bbox_xywh, cfg.sharpness_ref)
                if w_s > 0.0 and frame_bgr is not None
                else 0.0
            )
            quality_score = float(
                min(
                    1.0,
                    max(
                        0.0,
                        w_c * conf_val + w_o * (1.0 - occ_iou) + w_a * s_area + w_s * s_sharp,
                    ),
                )
            )

            state.last_evaluated_occ_iou = occ_iou
            state.last_evaluated_is_occluded = bool(trk.is_occluded)

            # Track best sub-threshold / uncommitted fallback while keyframes_sent == 0.
            if state.keyframes_sent == 0 and (
                state.best_fallback is None or quality_score > state.best_fallback.quality_score
            ):
                fb = FallbackKeyframeCandidate(
                    local_id=lid,
                    cls_id=int(trk.cls_id),
                    cls_name=str(trk.cls_name),
                    bbox_xywh=bbox_xywh,
                    foot_xy=foot_xy,
                    frame_id=fid,
                    ts_ms=ts,
                    trigger_reason="QUALITY_REFRESH",
                    quality_score=quality_score,
                    occlusion_iou=occ_iou,
                )
                state.best_fallback = fb
                self._last_fallback_updates[lid] = fb

            reason = self._select_trigger(
                state,
                occ_iou=occ_iou,
                is_occluded=bool(trk.is_occluded),
                quality_score=quality_score,
                foot_xy=foot_xy,
                frame_wh=frame_wh_f,
                ts_ms=ts,
            )
            if reason is None:
                continue

            candidates.append(
                KeyframeCandidate(
                    local_id=lid,
                    cls_id=int(trk.cls_id),
                    cls_name=str(trk.cls_name),
                    bbox_xywh=bbox_xywh,
                    foot_xy=foot_xy,
                    frame_id=fid,
                    ts_ms=ts,
                    trigger_reason=reason,
                    quality_score=quality_score,
                    occlusion_iou=occ_iou,
                    needs_crop_cache=(state.keyframes_sent == 0),
                )
            )

        return candidates

    def commit_keyframe(
        self,
        local_id: int,
        *,
        ts_ms: int,
        quality_score: float,
        trigger_reason: TriggerReason,
    ) -> None:
        """Commit a validated keyframe after Re-ID extraction succeeds."""
        lid = _to_non_bool_int(local_id, "local_id")
        ts = _to_non_bool_int(ts_ms, "ts_ms")
        if ts < 0:
            raise ValueError(f"ts_ms must be >= 0, got {ts}")
        q = _validate_unit_float(quality_score, "quality_score")
        if trigger_reason not in _VALID_TRIGGERS:
            raise ValueError(
                f"trigger_reason must be one of {sorted(_VALID_TRIGGERS)}, got {trigger_reason!r}"
            )

        state = self._states.get(lid)
        if state is None:
            state = _TrackGateState()
            self._states[lid] = state

        state.keyframes_sent += 1
        state.best_sent_quality = max(state.best_sent_quality, q)
        state.last_sent_ts_ms = ts
        state.best_fallback = None
        self._last_fallback_updates.pop(lid, None)

        if trigger_reason == "OCCLUSION_RECOVERY" or (
            trigger_reason == "TRACK_BIRTH"
            and not state.last_evaluated_is_occluded
            and state.last_evaluated_occ_iou <= self._config.occlusion_clear_iou
        ):
            state.was_occluded_or_lost = False
        elif trigger_reason == "EXIT_ROI":
            state.exit_roi_sent = True

    def keyframes_sent(self, local_id: int) -> int:
        """Return committed keyframe count for local_id (0 if unknown or closed)."""
        lid = _to_non_bool_int(local_id, "local_id")
        state = self._states.get(lid)
        return state.keyframes_sent if state is not None else 0

    def consume_fallback_updates(self) -> list[FallbackKeyframeCandidate]:
        """Return and clear fallback candidates updated during the latest evaluate() call."""
        updates = list(self._last_fallback_updates.values())
        self._last_fallback_updates.clear()
        return updates

    def on_tracks_closed(
        self, closed_events: Sequence[ClosedTrackEvent]
    ) -> tuple[list[FallbackKeyframeCandidate], dict[int, int]]:
        """Emit best sub-threshold fallbacks for 0-keyframe tracks and purge closed track state."""
        fallbacks: list[FallbackKeyframeCandidate] = []
        sent_counts: dict[int, int] = {}
        for ev in closed_events:
            lid = _to_non_bool_int(ev.local_id, "closed_event.local_id")
            self._last_fallback_updates.pop(lid, None)
            state = self._states.pop(lid, None)
            if state is None:
                sent_counts[lid] = 0
                continue
            sent_counts[lid] = state.keyframes_sent
            if state.keyframes_sent == 0 and state.best_fallback is not None:
                fallbacks.append(state.best_fallback)
        return fallbacks, sent_counts

    def reset(self) -> None:
        """Clear all per-track state."""
        self._states.clear()
        self._last_fallback_updates.clear()
