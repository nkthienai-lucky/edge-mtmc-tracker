"""Per-class Vanilla ByteTrack adapter wrapping roboflow/trackers 2.7.1."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from tracking.sct.base import BaseTracker
from tracking.types import CANONICAL_ID_TO_NAME, ClosedTrackEvent, Detection, TrackState


@dataclass(slots=True)
class _TrackMeta:
    """Lifecycle metadata accumulated for a confirmed track."""

    local_id: int
    start_ts_ms: int
    end_ts_ms: int
    total_frames: int


class VanillaByteTrackAdapter(BaseTracker):
    """Per-class ByteTrackTracker wrapper with 1-based camera-local IDs."""

    def __init__(
        self,
        conf_low: float = 0.15,
        track_activation_threshold: float = 0.55,
        high_conf_det_threshold: float = 0.55,
        minimum_iou_threshold: float = 0.20,
        lost_track_buffer: int = 60,
        frame_rate: float = 30.0,
        minimum_consecutive_frames: int = 3,
    ) -> None:
        """Initialize one ByteTrackTracker per canonical class."""
        self._conf_low = float(conf_low)
        self._track_activation_threshold = float(track_activation_threshold)
        self._high_conf_det_threshold = float(high_conf_det_threshold)
        self._minimum_iou_threshold = float(minimum_iou_threshold)
        self._lost_track_buffer = int(lost_track_buffer)
        self._frame_rate = float(frame_rate)
        self._minimum_consecutive_frames = int(minimum_consecutive_frames)

        self._trackers: dict[int, ByteTrackTracker] = {
            cls_id: self._create_tracker() for cls_id in CANONICAL_ID_TO_NAME
        }
        self._next_local_id = 1
        self._id_map: dict[tuple[int, int], int] = {}
        self._track_meta: dict[tuple[int, int], _TrackMeta] = {}
        self._prev_alive_ids: dict[int, set[int]] = {cls_id: set() for cls_id in CANONICAL_ID_TO_NAME}

    @property
    def alive_track_count(self) -> int:
        """Number of confirmed tracks currently alive (tracked + lost)."""
        return len(self._track_meta)

    @property
    def pending_track_count(self) -> int:
        """Number of unconfirmed tentative tracks awaiting confirmation."""
        return sum(
            1
            for tracker in self._trackers.values()
            for trk in getattr(tracker, "tracks", ())
            if int(trk.tracker_id) < 0
        )

    def _create_tracker(self) -> ByteTrackTracker:
        return ByteTrackTracker(
            lost_track_buffer=self._lost_track_buffer,
            frame_rate=self._frame_rate,
            track_activation_threshold=self._track_activation_threshold,
            minimum_consecutive_frames=self._minimum_consecutive_frames,
            minimum_iou_threshold=self._minimum_iou_threshold,
            high_conf_det_threshold=self._high_conf_det_threshold,
        )

    def _to_sv_detections(self, detections: Detection, cls_id: int) -> sv.Detections:
        if len(detections.xyxy) == 0:
            return sv.Detections.empty()
        mask = (detections.cls_id == cls_id) & (detections.conf >= self._conf_low)
        if not np.any(mask):
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.asarray(detections.xyxy[mask], dtype=np.float32),
            confidence=np.asarray(detections.conf[mask], dtype=np.float32),
        )

    def _get_or_create_local_id(self, cls_id: int, internal_id: int, ts_ms: int) -> int:
        key = (cls_id, internal_id)
        local_id = self._id_map.get(key)
        if local_id is None:
            local_id = self._next_local_id
            self._next_local_id += 1
            self._id_map[key] = local_id
            self._track_meta[key] = _TrackMeta(
                local_id=local_id,
                start_ts_ms=ts_ms,
                end_ts_ms=ts_ms,
                total_frames=1,
            )
            return local_id

        meta = self._track_meta[key]
        meta.end_ts_ms = ts_ms
        meta.total_frames += 1
        return local_id

    def update(
        self,
        detections: Detection,
        frame_id: int,
        ts_ms: int,
        *,
        frame_bgr: np.ndarray | None = None,
        warp_matrix: np.ndarray | None = None,
    ) -> tuple[list[TrackState], list[ClosedTrackEvent]]:
        """Update all per-class trackers in fixed-rate mode and emit closed tracks."""
        del frame_id, frame_bgr, warp_matrix  # Fixed-rate ByteTrack mode uses sequential update calls.
        n_boxes = len(detections.xyxy)
        if len(detections.conf) != n_boxes or len(detections.cls_id) != n_boxes:
            raise ValueError(
                "Detection arrays must have equal length: "
                f"xyxy={n_boxes}, conf={len(detections.conf)}, cls_id={len(detections.cls_id)}"
            )
        if n_boxes > 0:
            xyxy_arr = np.asarray(detections.xyxy)
            conf_arr = np.asarray(detections.conf)
            cls_arr = np.asarray(detections.cls_id)
            if xyxy_arr.ndim != 2 or xyxy_arr.shape[1] != 4:
                raise ValueError(f"detections.xyxy must have shape (N, 4), got {xyxy_arr.shape}")
            if conf_arr.ndim != 1 or cls_arr.ndim != 1:
                raise ValueError("detections.conf and detections.cls_id must be 1D arrays")
            if not np.isfinite(xyxy_arr).all() or not np.isfinite(conf_arr).all():
                raise ValueError("Detection xyxy and conf must contain finite values only")

        active_tracks: list[TrackState] = []
        closed_events: list[ClosedTrackEvent] = []

        for cls_id, tracker in self._trackers.items():
            sv_dets = self._to_sv_detections(detections, cls_id)
            result = tracker.update(sv_dets)

            if result.tracker_id is not None and len(result.tracker_id) > 0:
                confs = result.confidence
                for idx, internal_id in enumerate(result.tracker_id):
                    iid = int(internal_id)
                    if iid < 0:
                        continue
                    x1, y1, x2, y2 = (float(v) for v in result.xyxy[idx])
                    if not (
                        math.isfinite(x1)
                        and math.isfinite(y1)
                        and math.isfinite(x2)
                        and math.isfinite(y2)
                    ):
                        continue
                    width = x2 - x1
                    height = y2 - y1
                    if width <= 0.0 or height <= 0.0:
                        continue
                    local_id = self._get_or_create_local_id(cls_id, iid, ts_ms)
                    conf_val = float(confs[idx]) if confs is not None else 0.0
                    if not math.isfinite(conf_val):
                        conf_val = 0.0
                    conf_val = min(1.0, max(0.0, conf_val))
                    active_tracks.append(
                        TrackState(
                            local_id=local_id,
                            bbox_xywh=(x1, y1, width, height),
                            foot_xy=(x1 + width / 2.0, y1 + height),
                            conf=conf_val,
                            cls_id=cls_id,
                            cls_name=CANONICAL_ID_TO_NAME[cls_id],
                            is_occluded=False,
                        )
                    )

            tracked_ids = tracker.tracked_objects.tracker_id
            current_alive = (
                {int(tid) for tid in tracked_ids if int(tid) >= 0}
                if tracked_ids is not None
                else set()
            )
            expired_iids = self._prev_alive_ids[cls_id] - current_alive
            for iid in sorted(expired_iids):
                key = (cls_id, iid)
                meta = self._track_meta.pop(key, None)
                self._id_map.pop(key, None)
                if meta is not None:
                    closed_events.append(
                        ClosedTrackEvent(
                            local_id=meta.local_id,
                            start_ts_ms=meta.start_ts_ms,
                            end_ts_ms=meta.end_ts_ms,
                            total_frames=meta.total_frames,
                        )
                    )
            self._prev_alive_ids[cls_id] = current_alive

        return active_tracks, closed_events

    def _clear_trackers_and_maps(self) -> None:
        self._id_map.clear()
        self._track_meta.clear()
        for cls_id, tracker in self._trackers.items():
            tracker.reset()
            self._prev_alive_ids[cls_id] = set()

    def flush_closed(self) -> list[ClosedTrackEvent]:
        """Emit ClosedTrackEvent for all tracks still alive when the stream closes."""
        flushed = [
            ClosedTrackEvent(
                local_id=meta.local_id,
                start_ts_ms=meta.start_ts_ms,
                end_ts_ms=meta.end_ts_ms,
                total_frames=meta.total_frames,
            )
            for meta in sorted(self._track_meta.values(), key=lambda m: m.local_id)
        ]
        self._clear_trackers_and_maps()
        return flushed

    def reset(self) -> None:
        """Reset all per-class trackers, metadata, and 1-based local ID allocation."""
        self._next_local_id = 1
        self._clear_trackers_and_maps()
