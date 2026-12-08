"""Abstract single-camera tracker interface shared by offline eval and online edge."""

from __future__ import annotations

from abc import ABC, abstractmethod

from tracking.types import ClosedTrackEvent, Detection, TrackState


class BaseTracker(ABC):
    """Stateful per-camera multi-object tracker interface."""

    @abstractmethod
    def update(
        self,
        detections: Detection,
        frame_id: int,
        ts_ms: int,
    ) -> tuple[list[TrackState], list[ClosedTrackEvent]]:
        """Advance tracking by one frame and return active tracks and closed events."""

    @abstractmethod
    def flush_closed(self) -> list[ClosedTrackEvent]:
        """Emit ClosedTrackEvent for all remaining alive tracks on stream shutdown."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all internal tracker state and restart ID allocation."""
