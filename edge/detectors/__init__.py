"""Detector abstractions and implementations for online edge and offline eval."""

from edge.detectors.base import BaseDetector, empty_detection
from edge.detectors.cached_detector import CachedDetector, compute_cache_key
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.detectors.ultralytics_detector import UltralyticsDetector

__all__ = [
    "BaseDetector",
    "CachedDetector",
    "ColorBoxDetector",
    "UltralyticsDetector",
    "compute_cache_key",
    "empty_detection",
]
