"""Ultralytics YOLO detector wrapper using predict() only (never track())."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from common.optional_deps import ultralytics_missing_error
from edge.detectors.base import BaseDetector, empty_detection
from edge.detectors.cached_detector import compute_cache_key
from eval.class_mapping import CLASS_MAP_VERSION, COCO_TARGET_CLASSES, coco_to_canonical
from tracking.types import Detection

# `ultralytics` is AGPL-3.0 and ships only in the optional `yolo` extra. The import is
# guarded so the rest of the package (edge.main, eval.*) loads without it; the failure is
# raised, with an actionable message, as soon as weights would be loaded.
try:
    import ultralytics
    from ultralytics import YOLO
except ImportError as _import_exc:  # exercised via a simulated missing package in tests
    ultralytics = None
    YOLO = None
    _IMPORT_ERROR: ImportError | None = _import_exc
else:
    _IMPORT_ERROR = None


def _to_numpy(tensor_or_array: Any, dtype: np.dtype[Any] | type[Any]) -> np.ndarray:
    if hasattr(tensor_or_array, "detach"):
        tensor_or_array = tensor_or_array.detach()
    if hasattr(tensor_or_array, "cpu"):
        tensor_or_array = tensor_or_array.cpu()
    if hasattr(tensor_or_array, "numpy"):
        tensor_or_array = tensor_or_array.numpy()
    return np.asarray(tensor_or_array, dtype=dtype)


def _sha256_prefix(path: Path, length: int = 16) -> str:
    if not path.is_file():
        return "unhashed"
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


class UltralyticsDetector(BaseDetector):
    """Decoupled Ultralytics detector mapping COCO target classes to canonical 0..5."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11s.pt",
        imgsz: int = 640,
        conf_floor: float = 0.10,
        iou: float = 0.70,
        max_det: int = 500,
        agnostic_nms: bool = True,
        device: str = "cuda:0",
        use_half: bool = True,
    ) -> None:
        """Configure detector parameters without loading weights until needed."""
        self._model_path = Path(model_path)
        self._imgsz = int(imgsz)
        self._conf_floor = float(conf_floor)
        self._iou = float(iou)
        self._max_det = int(max_det)
        self._agnostic_nms = bool(agnostic_nms)
        self._device = str(device)
        self._use_half = bool(use_half)
        self._model: Any = None

    @property
    def _effective_half(self) -> bool:
        return self._use_half and self._device.startswith("cuda")

    def _ensure_model(self) -> Any:
        if self._model is None:
            if YOLO is None:
                raise ultralytics_missing_error() from _IMPORT_ERROR
            self._model = YOLO(str(self._model_path))
        return self._model

    def cache_metadata(self) -> dict[str, Any]:
        """Return full cache-invalidating metadata dictionary for this detector."""
        return {
            "model_name": self._model_path.name,
            "weights_sha256_prefix": _sha256_prefix(self._model_path),
            "ultralytics_version": (
                "not-installed" if ultralytics is None else str(ultralytics.__version__)
            ),
            "imgsz": self._imgsz,
            "conf_floor": self._conf_floor,
            "iou": self._iou,
            "max_det": self._max_det,
            "agnostic_nms": self._agnostic_nms,
            "half": self._effective_half,
            "class_map_version": CLASS_MAP_VERSION,
        }

    def cache_key(self) -> str:
        """Compute deterministic cache key for this detector configuration."""
        return compute_cache_key(self.cache_metadata())

    def warmup(self) -> None:
        """Load weights and execute a single dummy inference to warm kernels."""
        self._ensure_model()
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        self.predict_batch([dummy])

    def _convert_result(self, result: Any) -> Detection:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return empty_detection()

        raw_xyxy = _to_numpy(boxes.xyxy, np.float32)
        raw_conf = _to_numpy(boxes.conf, np.float32).reshape(-1)
        raw_cls_f = _to_numpy(boxes.cls, np.float32).reshape(-1)

        if raw_xyxy.ndim != 2 or raw_xyxy.shape[1] != 4:
            raise ValueError(f"Expected boxes.xyxy shape (N, 4), got {raw_xyxy.shape}")
        n_boxes = len(raw_xyxy)
        if len(raw_conf) != n_boxes or len(raw_cls_f) != n_boxes:
            raise ValueError(
                f"Mismatched YOLO box tensor lengths: xyxy={n_boxes}, "
                f"conf={len(raw_conf)}, cls={len(raw_cls_f)}"
            )

        valid_indices: list[int] = []
        mapped_cls: list[int] = []
        finite_mask = (
            np.isfinite(raw_xyxy).all(axis=1)
            & np.isfinite(raw_conf)
            & np.isfinite(raw_cls_f)
        )
        for idx in range(n_boxes):
            if not finite_mask[idx]:
                continue
            canonical_cls = coco_to_canonical(int(raw_cls_f[idx]))
            if canonical_cls is None:
                continue
            valid_indices.append(idx)
            mapped_cls.append(canonical_cls)

        if not valid_indices:
            return empty_detection()

        sel = np.asarray(valid_indices, dtype=np.intp)
        return Detection(
            xyxy=np.ascontiguousarray(raw_xyxy[sel], dtype=np.float32),
            conf=np.ascontiguousarray(raw_conf[sel], dtype=np.float32),
            cls_id=np.asarray(mapped_cls, dtype=np.int32),
        )

    def predict_batch(self, frames: Sequence[np.ndarray]) -> list[Detection]:
        """Run YOLO predict() on a batch of BGR frames and map COCO classes to 0..5."""
        if not frames:
            return []
        model = self._ensure_model()
        results = model.predict(
            list(frames),
            imgsz=self._imgsz,
            conf=self._conf_floor,
            iou=self._iou,
            max_det=self._max_det,
            classes=COCO_TARGET_CLASSES,
            agnostic_nms=self._agnostic_nms,
            device=self._device,
            half=self._effective_half,
            verbose=False,
        )
        return [self._convert_result(res) for res in results]
