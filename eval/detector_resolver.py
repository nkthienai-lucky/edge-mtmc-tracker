"""Shared detector resolution and cache-key helper for evaluation runners."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from edge.detectors.base import BaseDetector, extract_detector_common_kwargs
from edge.detectors.cached_detector import compute_cache_key
from eval.class_mapping import CLASS_MAP_VERSION


def resolve_eval_detector(
    cfg: Mapping[str, Any],
    detector: BaseDetector | None,
    *,
    ultralytics_cls: Callable[..., BaseDetector] | None = None,
    trt_cls: Callable[..., BaseDetector] | None = None,
) -> tuple[BaseDetector, dict[str, Any], str]:
    """Instantiate an eval detector from config (if None) and return ``(detector, meta, key)``."""
    det_cfg = dict(cfg.get("detector") or {})
    if detector is None:
        raw_type = det_cfg.get("type")
        det_type = str("ultralytics" if raw_type is None else raw_type).strip().lower()
        common_kwargs = extract_detector_common_kwargs(det_cfg)

        if det_type == "ultralytics":
            if ultralytics_cls is None:
                from edge.detectors.ultralytics_detector import UltralyticsDetector

                ultralytics_cls = UltralyticsDetector
            raw_model = det_cfg.get("model_path")
            raw_half = det_cfg.get("use_half")
            detector = ultralytics_cls(
                model_path="models/yolo11s.pt" if raw_model is None else raw_model,
                **common_kwargs,
                use_half=bool(True if raw_half is None else raw_half),
            )
        elif det_type == "trt":
            if trt_cls is None:
                from edge.detectors.trt_detector import TrtDetector

                trt_cls = TrtDetector
            raw_preprocess = det_cfg.get("preprocess_mode")
            detector = trt_cls(
                model_path=det_cfg.get("model_path"),
                engine_path=det_cfg.get("engine_path"),
                **common_kwargs,
                preprocess_mode="cpu" if raw_preprocess is None else raw_preprocess,
            )
        else:
            raise ValueError(f"Unsupported detector type: {det_type!r}")

    if callable(getattr(detector, "cache_metadata", None)):
        cache_meta = dict(detector.cache_metadata())  # type: ignore[attr-defined]
    else:
        cache_meta = {
            **det_cfg,
            "detector_class": type(detector).__name__,
            "class_map_version": CLASS_MAP_VERSION,
        }

    if callable(getattr(detector, "cache_key", None)):
        cache_key = str(detector.cache_key())  # type: ignore[attr-defined]
    else:
        cache_key = compute_cache_key(cache_meta)

    return detector, cache_meta, cache_key
