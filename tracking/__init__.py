"""Shared single-camera and multi-camera tracking interfaces and types."""

from tracking.types import (
    CANONICAL_ID_TO_NAME,
    ClosedTrackEvent,
    Detection,
    FramePacket,
    TrackState,
)

__all__ = [
    "CANONICAL_ID_TO_NAME",
    "ClosedTrackEvent",
    "Detection",
    "FramePacket",
    "TrackState",
]
