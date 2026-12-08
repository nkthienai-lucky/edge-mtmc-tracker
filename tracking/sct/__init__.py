"""Single-camera tracking (SCT) abstractions, implementations, and factory."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from tracking.sct.base import BaseTracker

if TYPE_CHECKING:
    from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter
    from tracking.sct.cmc import SparseOpticalFlowCMC
    from tracking.sct.factory import create_tracker
    from tracking.sct.improved_tracker import ImprovedSCTTracker
    from tracking.sct.mod_gate import MOG2MotionGate

__all__ = [
    "BaseTracker",
    "ImprovedSCTTracker",
    "MOG2MotionGate",
    "SparseOpticalFlowCMC",
    "VanillaByteTrackAdapter",
    "create_tracker",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "VanillaByteTrackAdapter": ("tracking.sct.bytetrack_adapter", "VanillaByteTrackAdapter"),
    "ImprovedSCTTracker": ("tracking.sct.improved_tracker", "ImprovedSCTTracker"),
    "SparseOpticalFlowCMC": ("tracking.sct.cmc", "SparseOpticalFlowCMC"),
    "MOG2MotionGate": ("tracking.sct.mod_gate", "MOG2MotionGate"),
    "create_tracker": ("tracking.sct.factory", "create_tracker"),
}


def __getattr__(name: str) -> object:
    """Lazy-load optional/heavy SCT components without eager cv2/supervision imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def __dir__() -> list[str]:
    """Expose lazy exports for interactive inspection."""
    return sorted(__all__)
