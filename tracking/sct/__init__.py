"""Single-camera tracking (SCT) abstractions and tracker adapters."""

from tracking.sct.base import BaseTracker
from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter

__all__ = ["BaseTracker", "VanillaByteTrackAdapter"]
