"""Abstract detector interface shared by live edge workers and offline evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from tracking.types import Detection


def extract_detector_common_kwargs(det_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Extract common detector kwargs from config, treating None as unset while preserving 0.0 and ''."""
    raw_conf = det_cfg.get("conf_floor")
    if raw_conf is None:
        raw_conf = det_cfg.get("conf_thres")
    conf_floor = float(0.10 if raw_conf is None else raw_conf)

    raw_device = det_cfg.get("device")
    device = str("cuda:0" if raw_device is None else raw_device)

    raw_imgsz = det_cfg.get("imgsz")
    raw_iou = det_cfg.get("iou")
    raw_max_det = det_cfg.get("max_det")
    raw_agnostic_nms = det_cfg.get("agnostic_nms")

    return {
        "imgsz": int(640 if raw_imgsz is None else raw_imgsz),
        "conf_floor": conf_floor,
        "iou": float(0.70 if raw_iou is None else raw_iou),
        "max_det": int(500 if raw_max_det is None else raw_max_det),
        "agnostic_nms": bool(True if raw_agnostic_nms is None else raw_agnostic_nms),
        "device": device,
    }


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
