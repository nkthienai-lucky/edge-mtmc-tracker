"""Abstract single-camera tracker interface shared by offline eval and online edge."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from tracking.types import ClosedTrackEvent, Detection, TrackState


class BaseTracker(ABC):
    """Stateful per-camera multi-object tracker interface."""

    @property
    def requires_frame_bgr(self) -> bool:
        """Whether update() consumes raw BGR frames (e.g., online CMC)."""
        return False

    @property
    def alive_track_count(self) -> int:
        """Number of confirmed tracks currently alive (TRACKED + LOST)."""
        return 0

    @property
    def pending_track_count(self) -> int:
        """Number of unconfirmed TENTATIVE tracks awaiting activation."""
        return 0

    @property
    def last_cmc_fallback_reason(self) -> str | None:
        """Optional reason string when CMC fell back to identity on the last update."""
        return None

    @abstractmethod
    def update(
        self,
        detections: Detection,
        frame_id: int,
        ts_ms: int,
        *,
        frame_bgr: np.ndarray | None = None,
        warp_matrix: np.ndarray | None = None,
    ) -> tuple[list[TrackState], list[ClosedTrackEvent]]:
        """Advance tracking by one frame and return active tracks and closed events."""

    @abstractmethod
    def flush_closed(self) -> list[ClosedTrackEvent]:
        """Emit ClosedTrackEvent for all remaining alive tracks on stream shutdown."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all internal tracker state and restart ID allocation."""
