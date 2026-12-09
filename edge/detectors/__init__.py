"""Detector abstractions and implementations for online edge and offline eval."""

from __future__ import annotations

from typing import TYPE_CHECKING

from edge.detectors.base import BaseDetector, empty_detection
from edge.detectors.cached_detector import CachedDetector, compute_cache_key
from edge.detectors.color_box_detector import ColorBoxDetector

if TYPE_CHECKING:
    from edge.detectors.trt_detector import TrtDetector
    from edge.detectors.ultralytics_detector import UltralyticsDetector

__all__ = [
    "BaseDetector",
    "CachedDetector",
    "ColorBoxDetector",
    "TrtDetector",
    "UltralyticsDetector",
    "compute_cache_key",
    "empty_detection",
]


def __getattr__(name: str) -> object:
    if name == "UltralyticsDetector":
        from edge.detectors.ultralytics_detector import UltralyticsDetector

        return UltralyticsDetector
    if name == "TrtDetector":
        from edge.detectors.trt_detector import TrtDetector

        return TrtDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
