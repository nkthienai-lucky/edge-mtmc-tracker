"""Unified tracker factory shared by offline eval and online EdgeWorker."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from tracking.sct.base import BaseTracker
from tracking.sct.improved_tracker import (
    ImprovedSCTTracker,
    _validate_backend,
    _validate_bool,
    _validate_float,
    _validate_int,
)

_BYTETRACK_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "conf_low",
        "track_activation_threshold",
        "high_conf_det_threshold",
        "minimum_iou_threshold",
        "lost_track_buffer",
        "frame_rate",
        "minimum_consecutive_frames",
    }
)

_IMPROVED_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "backend",
        "conf_low",
        "track_activation_threshold",
        "high_conf_det_threshold",
        "minimum_consecutive_frames",
        "frame_rate",
        "lost_track_buffer",
        "buffer_seconds",
        "cbiou_beta1",
        "cbiou_beta2",
        "size_ratio_max",
        "stage1_iou_threshold",
        "stage2_iou_threshold",
        "stage3_iou_threshold",
        "tentative_iou_threshold",
        "occlusion_iou_threshold",
        "stage4_low_include_lost",
        "use_nsa_kalman",
        "nsa_alpha_min",
        "nsa_alpha_max",
        "coasting_velocity_damping",
        "use_cmc",
        "cmc",
    }
)

_IMPROVED_TYPE_ALIASES: frozenset[str] = frozenset({"improved", "cbiou", "nsa_kalman"})


def _validate_allowed_keys(
    cfg: Mapping[str, Any],
    allowed: frozenset[str],
    tracker_type: str,
) -> None:
    """Reject unknown or cross-type configuration keys strictly."""
    unknown = set(cfg.keys()) - allowed
    if unknown:
        raise ValueError(
            f"Unknown config keys for tracker type {tracker_type!r}: {sorted(unknown)}"
        )


def _build_bytetrack(cfg: dict[str, Any], fps_val: float) -> BaseTracker:
    """Validate ByteTrack config and lazy-construct VanillaByteTrackAdapter."""
    _validate_allowed_keys(cfg, _BYTETRACK_ALLOWED_KEYS, "bytetrack")

    conf_low = _validate_float(
        cfg.get("conf_low", 0.15),
        "conf_low",
        min_value=0.0,
        min_inclusive=True,
        max_value=1.0,
        max_inclusive=True,
    )
    track_activation_threshold = _validate_float(
        cfg.get("track_activation_threshold", 0.55),
        "track_activation_threshold",
        min_value=0.0,
        min_inclusive=True,
        max_value=1.0,
        max_inclusive=True,
    )
    high_conf_det_threshold = _validate_float(
        cfg.get("high_conf_det_threshold", 0.55),
        "high_conf_det_threshold",
        min_value=0.0,
        min_inclusive=True,
        max_value=1.0,
        max_inclusive=True,
    )
    minimum_iou_threshold = _validate_float(
        cfg.get("minimum_iou_threshold", 0.20),
        "minimum_iou_threshold",
        min_value=0.0,
        min_inclusive=False,
        max_value=1.0,
        max_inclusive=True,
    )
    lost_track_buffer = _validate_int(
        cfg.get("lost_track_buffer", 60),
        "lost_track_buffer",
        min_value=0,
    )
    minimum_consecutive_frames = _validate_int(
        cfg.get("minimum_consecutive_frames", 3),
        "minimum_consecutive_frames",
        min_value=1,
    )

    from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter

    return VanillaByteTrackAdapter(
        conf_low=conf_low,
        track_activation_threshold=track_activation_threshold,
        high_conf_det_threshold=high_conf_det_threshold,
        minimum_iou_threshold=minimum_iou_threshold,
        lost_track_buffer=lost_track_buffer,
        frame_rate=fps_val,
        minimum_consecutive_frames=minimum_consecutive_frames,
    )


def _build_improved(
    cfg: dict[str, Any],
    tracker_type: str,
    fps_val: float,
    *,
    backend_override: str | None = None,
) -> BaseTracker:
    """Validate ImprovedSCTTracker config and construct instance."""
    _validate_allowed_keys(cfg, _IMPROVED_ALLOWED_KEYS, tracker_type)

    use_cmc = _validate_bool(cfg.get("use_cmc", False), "use_cmc")
    cmc_cfg = cfg.get("cmc")
    cmc_obj = None
    if cmc_cfg is not None or use_cmc:
        from tracking.sct.cmc import SparseOpticalFlowCMC

        validated_cmc = SparseOpticalFlowCMC.from_config(cmc_cfg)
        cmc_obj = validated_cmc if use_cmc else None

    if "backend" in cfg:
        _validate_backend(cfg["backend"])

    kwargs = {
        k: v
        for k, v in cfg.items()
        if k not in {"type", "frame_rate", "use_cmc", "cmc"}
    }
    if backend_override is not None:
        kwargs["backend"] = backend_override
    return ImprovedSCTTracker(
        frame_rate=fps_val,
        use_cmc=use_cmc,
        cmc=cmc_obj,
        **kwargs,
    )


def create_tracker(
    tracker_cfg: Mapping[str, Any] | None,
    *,
    fps: float,
    tracker_backend_override: str | None = None,
    backend: str | None = None,
) -> BaseTracker:
    """Create a validated single-camera tracker from YAML-style config and authoritative fps."""
    fps_val = _validate_float(fps, "fps", min_value=0.0, min_inclusive=False)

    if tracker_backend_override is not None and backend is not None:
        raise ValueError("Cannot specify both tracker_backend_override and backend")
    raw_override = tracker_backend_override if tracker_backend_override is not None else backend
    override_backend = _validate_backend(raw_override) if raw_override is not None else None

    if tracker_cfg is None:
        cfg: dict[str, Any] = {}
    elif isinstance(tracker_cfg, Mapping):
        cfg = dict(tracker_cfg)
    else:
        raise TypeError(
            f"tracker_cfg must be a Mapping or None, got {type(tracker_cfg).__name__}"
        )

    raw_type = cfg.get("type", "bytetrack")
    if not isinstance(raw_type, str):
        raise TypeError(f"tracker.type must be a string, got {type(raw_type).__name__}")

    if cfg.get("frame_rate") is not None:
        cfg_fps = _validate_float(
            cfg["frame_rate"], "frame_rate", min_value=0.0, min_inclusive=False
        )
        if not math.isclose(cfg_fps, fps_val, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                f"tracker.frame_rate ({cfg_fps}) must match authoritative fps ({fps_val})"
            )

    if raw_type == "bytetrack":
        if override_backend == "rust" or cfg.get("backend") == "rust":
            raise ValueError(
                "Tracker backend 'rust' is only supported for improved/cbiou/nsa_kalman trackers, "
                "not 'bytetrack'"
            )
        return _build_bytetrack(cfg, fps_val)
    if raw_type in _IMPROVED_TYPE_ALIASES:
        return _build_improved(cfg, raw_type, fps_val, backend_override=override_backend)
    raise ValueError(f"Unsupported tracker type: {raw_type!r}")
