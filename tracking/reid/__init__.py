"""Edge lazy quality-aware Re-ID gating and embedding interfaces."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tracking.reid.quality_gate import (
        FallbackKeyframeCandidate,
        KeyframeCandidate,
        LazyQualityGate,
        QualityGateConfig,
        TriggerReason,
    )

__all__ = [
    "FallbackKeyframeCandidate",
    "KeyframeCandidate",
    "LazyQualityGate",
    "QualityGateConfig",
    "TriggerReason",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "TriggerReason": ("tracking.reid.quality_gate", "TriggerReason"),
    "QualityGateConfig": ("tracking.reid.quality_gate", "QualityGateConfig"),
    "KeyframeCandidate": ("tracking.reid.quality_gate", "KeyframeCandidate"),
    "FallbackKeyframeCandidate": ("tracking.reid.quality_gate", "FallbackKeyframeCandidate"),
    "LazyQualityGate": ("tracking.reid.quality_gate", "LazyQualityGate"),
}


def __getattr__(name: str) -> object:
    """Lazy-load Re-ID modules without eager cv2/torch/onnxruntime imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def __dir__() -> list[str]:
    """Expose lazy exports for interactive inspection."""
    return sorted(__all__)
