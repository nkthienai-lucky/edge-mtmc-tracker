"""Deterministic HSV bright-box contour detector for CPU integration tests."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from edge.detectors.base import BaseDetector, empty_detection
from tracking.types import Detection


class ColorBoxDetector(BaseDetector):
    """Detects bright saturated rectangles on dark backgrounds via HSV contours."""

    def __init__(
        self,
        s_min: int = 80,
        v_min: int = 80,
        min_area: float = 100.0,
        conf: float = 0.90,
        cls_id: int = 2,
    ) -> None:
        """Configure HSV saturation/value floors and fixed canonical class output."""
        self._lower_hsv = np.array([0, int(s_min), int(v_min)], dtype=np.uint8)
        self._upper_hsv = np.array([179, 255, 255], dtype=np.uint8)
        self._min_area = float(min_area)
        self._conf = float(conf)
        self._cls_id = int(cls_id)

    def warmup(self) -> None:
        """No-op warmup for deterministic OpenCV contour detector."""
        return

    def _detect_frame(self, frame_bgr: np.ndarray) -> Detection:
        if frame_bgr.size == 0:
            return empty_detection()
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self._lower_hsv, self._upper_hsv)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: list[list[float]] = []
        for contour in contours:
            if cv2.contourArea(contour) < self._min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w <= 0 or h <= 0:
                continue
            boxes.append([float(x), float(y), float(x + w), float(y + h)])

        if not boxes:
            return empty_detection()

        count = len(boxes)
        return Detection(
            xyxy=np.asarray(boxes, dtype=np.float32),
            conf=np.full((count,), self._conf, dtype=np.float32),
            cls_id=np.full((count,), self._cls_id, dtype=np.int32),
        )

    def predict_batch(self, frames: Sequence[np.ndarray]) -> list[Detection]:
        """Detect bright colored boxes across a sequence of BGR frames."""
        return [self._detect_frame(frame) for frame in frames]
