"""Canonical tracking data structures shared across edge, eval, and sct."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Kept local to tracking/ so tracking has zero dependency on eval/.
CANONICAL_ID_TO_NAME: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "truck",
    4: "bus",
    5: "motorcycle",
}


@dataclass(slots=True)
class Detection:
    """Per-frame detector output in canonical class space (0..5)."""

    xyxy: np.ndarray
    conf: np.ndarray
    cls_id: np.ndarray


@dataclass(slots=True)
class TrackState:
    """Active confirmed track state emitted by BaseTracker for the current frame."""

    local_id: int
    bbox_xywh: tuple[float, float, float, float]
    foot_xy: tuple[float, float]
    conf: float
    cls_id: int
    cls_name: str
    is_occluded: bool = False


@dataclass(slots=True)
class ClosedTrackEvent:
    """Lifecycle termination record for a track that aged out or was flushed."""

    local_id: int
    start_ts_ms: int
    end_ts_ms: int
    total_frames: int
    keyframes_sent: int = 0


@dataclass(slots=True)
class FramePacket:
    """Single decoded video frame with monotonic camera timing metadata."""

    cam_id: str
    frame_id: int
    ts_ms: int
    fps: float
    image_bgr: np.ndarray
