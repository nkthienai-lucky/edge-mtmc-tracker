"""Abstract detector interface shared by live edge workers and offline evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from tracking.types import Detection


def empty_detection() -> Detection:
    """Return an empty Detection with canonical shapes and dtypes."""
    return Detection(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        conf=np.zeros((0,), dtype=np.float32),
        cls_id=np.zeros((0,), dtype=np.int32),
    )


class BaseDetector(ABC):
    """Batch-capable object detector emitting canonical 6-class detections."""

    @abstractmethod
    def warmup(self) -> None:
        """Load underlying weights and warm up inference kernels if needed."""

    @abstractmethod
    def predict_batch(self, frames: Sequence[np.ndarray]) -> list[Detection]:
        """Run detection on a sequence of BGR frames and return one Detection per frame."""
