"""Abstract detector interface shared by live edge workers and offline evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from tracking.types import Detection


def _parse_int_field(raw: Any, default: int, name: str) -> int:
    if raw is None:
        return default
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(raw).__name__} ({raw!r})")
    return int(raw)


def _parse_float_field(raw: Any, default: float, name: str) -> float:
    if raw is None:
        return default
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.number)):
        raise TypeError(f"{name} must be a numeric float, got {type(raw).__name__} ({raw!r})")
    return float(raw)


def _parse_bool_field(raw: Any, default: bool, name: str) -> bool:
    if raw is None:
        return default
    if not isinstance(raw, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(raw).__name__} ({raw!r})")
    return bool(raw)


def extract_detector_common_kwargs(det_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Extract common detector kwargs from config, treating None as unset while preserving 0.0 and ''."""
    raw_conf = det_cfg.get("conf_floor")
    if raw_conf is None:
        raw_conf = det_cfg.get("conf_thres")
    conf_floor = _parse_float_field(raw_conf, 0.10, "conf_floor")

    raw_device = det_cfg.get("device")
    if raw_device is not None and not isinstance(raw_device, str):
        raise TypeError(f"device must be a str or None, got {type(raw_device).__name__}")
    device = "cuda:0" if raw_device is None else raw_device

    return {
        "imgsz": _parse_int_field(det_cfg.get("imgsz"), 640, "imgsz"),
        "conf_floor": conf_floor,
        "iou": _parse_float_field(det_cfg.get("iou"), 0.70, "iou"),
        "max_det": _parse_int_field(det_cfg.get("max_det"), 500, "max_det"),
        "agnostic_nms": _parse_bool_field(det_cfg.get("agnostic_nms"), True, "agnostic_nms"),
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
