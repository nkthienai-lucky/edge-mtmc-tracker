"""Central Multi-Target Multi-Camera (MTMC) pooling, topology, and association engine."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tracking.mtmc.gallery import (
        GalleryEntry,
        GalleryHit,
        InMemoryVectorGallery,
        QdrantVectorGallery,
        VectorGallery,
    )
    from tracking.mtmc.offline_associator import (
        OfflineAssociatorConfig,
        OfflineDistanceMatrices,
        OfflineMTMCAssociator,
    )
    from tracking.mtmc.online_associator import (
        AmbiguousMTMCCandidate,
        ClosedTrackletSummary,
        KeyframeInput,
        OnlineAssociatorConfig,
        OnlineMTMCAssociator,
    )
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
    "AmbiguousMTMCCandidate",
    "CameraCalib",
    "CameraTopology",
    "ClosedTrackletSummary",
    "GalleryEntry",
    "GalleryHit",
    "InMemoryVectorGallery",
    "KeyframeInput",
    "OfflineAssociatorConfig",
    "OfflineDistanceMatrices",
    "OfflineMTMCAssociator",
    "OnlineAssociatorConfig",
    "OnlineMTMCAssociator",
    "QdrantVectorGallery",
    "QualityWeightedPooler",
    "STCheckResult",
    "SpatioTemporalGraph",
    "TrackletSummary",
    "TransitionEdge",
    "VectorGallery",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "QualityWeightedPooler": ("tracking.mtmc.pooling", "QualityWeightedPooler"),
    "CameraCalib": ("tracking.mtmc.topology", "CameraCalib"),
    "TransitionEdge": ("tracking.mtmc.topology", "TransitionEdge"),
    "TrackletSummary": ("tracking.mtmc.topology", "TrackletSummary"),
    "STCheckResult": ("tracking.mtmc.topology", "STCheckResult"),
    "CameraTopology": ("tracking.mtmc.topology", "CameraTopology"),
    "SpatioTemporalGraph": ("tracking.mtmc.topology", "SpatioTemporalGraph"),
    "GalleryEntry": ("tracking.mtmc.gallery", "GalleryEntry"),
    "GalleryHit": ("tracking.mtmc.gallery", "GalleryHit"),
    "VectorGallery": ("tracking.mtmc.gallery", "VectorGallery"),
    "InMemoryVectorGallery": ("tracking.mtmc.gallery", "InMemoryVectorGallery"),
    "QdrantVectorGallery": ("tracking.mtmc.gallery", "QdrantVectorGallery"),
    "OnlineAssociatorConfig": ("tracking.mtmc.online_associator", "OnlineAssociatorConfig"),
    "OnlineMTMCAssociator": ("tracking.mtmc.online_associator", "OnlineMTMCAssociator"),
    "AmbiguousMTMCCandidate": ("tracking.mtmc.online_associator", "AmbiguousMTMCCandidate"),
    "ClosedTrackletSummary": ("tracking.mtmc.online_associator", "ClosedTrackletSummary"),
    "KeyframeInput": ("tracking.mtmc.online_associator", "KeyframeInput"),
    "OfflineAssociatorConfig": ("tracking.mtmc.offline_associator", "OfflineAssociatorConfig"),
    "OfflineDistanceMatrices": ("tracking.mtmc.offline_associator", "OfflineDistanceMatrices"),
    "OfflineMTMCAssociator": ("tracking.mtmc.offline_associator", "OfflineMTMCAssociator"),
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
