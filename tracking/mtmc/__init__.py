"""Central Multi-Target Multi-Camera (MTMC) pooling, topology, and association engine."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tracking.mtmc.pooling import QualityWeightedPooler
    from tracking.mtmc.topology import (
        CameraCalib,
        CameraTopology,
        SpatioTemporalGraph,
        STCheckResult,
        TrackletSummary,
        TransitionEdge,
    )

__all__ = [
    "CameraCalib",
    "CameraTopology",
    "QualityWeightedPooler",
    "STCheckResult",
    "SpatioTemporalGraph",
    "TrackletSummary",
    "TransitionEdge",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "QualityWeightedPooler": ("tracking.mtmc.pooling", "QualityWeightedPooler"),
    "CameraCalib": ("tracking.mtmc.topology", "CameraCalib"),
    "TransitionEdge": ("tracking.mtmc.topology", "TransitionEdge"),
    "TrackletSummary": ("tracking.mtmc.topology", "TrackletSummary"),
    "STCheckResult": ("tracking.mtmc.topology", "STCheckResult"),
    "CameraTopology": ("tracking.mtmc.topology", "CameraTopology"),
    "SpatioTemporalGraph": ("tracking.mtmc.topology", "SpatioTemporalGraph"),
}


def __getattr__(name: str) -> object:
    """Lazy-load MTMC modules without eager heavy dependency imports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def __dir__() -> list[str]:
    """Expose lazy exports for interactive inspection."""
    return sorted(__all__)
