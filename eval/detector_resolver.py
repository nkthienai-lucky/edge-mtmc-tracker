"""Shared detector resolution and cache-key helper for evaluation runners."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from edge.detectors.base import BaseDetector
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
    det_cfg = dict(cfg.get("detector", {}))
    if detector is None:
        det_type = str(det_cfg.get("type", "ultralytics")).strip().lower()
        raw_conf = det_cfg.get("conf_floor")
        if raw_conf is None:
            raw_conf = det_cfg.get("conf_thres")
        conf_floor = float(0.10 if raw_conf is None else raw_conf)

        raw_device = det_cfg.get("device")
        device = str("cuda:0" if raw_device is None else raw_device)

        common_kwargs: dict[str, Any] = {
            "imgsz": int(det_cfg.get("imgsz", 640)),
            "conf_floor": conf_floor,
            "iou": float(det_cfg.get("iou", 0.70)),
            "max_det": int(det_cfg.get("max_det", 500)),
            "agnostic_nms": bool(det_cfg.get("agnostic_nms", True)),
            "device": device,
        }

        if det_type == "ultralytics":
            if ultralytics_cls is None:
                from edge.detectors.ultralytics_detector import UltralyticsDetector

                ultralytics_cls = UltralyticsDetector
            detector = ultralytics_cls(
                model_path=det_cfg.get("model_path", "models/yolo11s.pt"),
                **common_kwargs,
                use_half=bool(det_cfg.get("use_half", True)),
            )
        elif det_type == "trt":
            if trt_cls is None:
                from edge.detectors.trt_detector import TrtDetector

                trt_cls = TrtDetector
            detector = trt_cls(
                model_path=det_cfg.get("model_path"),
                engine_path=det_cfg.get("engine_path"),
                **common_kwargs,
                preprocess_mode=det_cfg.get("preprocess_mode", "cpu"),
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
