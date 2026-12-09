"""Edge lazy quality-aware Re-ID gating and embedding interfaces."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tracking.reid.cache import ReIDEmbeddingCache, compute_reid_cache_key
    from tracking.reid.embedder import (
        BaseReIDEmbedder,
        OnnxReIDEmbedder,
        TorchReIDEmbedder,
        TrtReIDEmbedder,
        create_reid_embedder,
        decode_embedding_f16_b64,
        detect_embedding_collapse,
        encode_embedding_f16_b64,
        extract_bbox_crop,
        normalize_and_validate_embeddings,
        preprocess_crops_nchw,
    )
    from tracking.reid.quality_gate import (
        FallbackKeyframeCandidate,
        KeyframeCandidate,
        LazyQualityGate,
        QualityGateConfig,
        TriggerReason,
    )

__all__ = [
    "BaseReIDEmbedder",
    "FallbackKeyframeCandidate",
    "KeyframeCandidate",
    "LazyQualityGate",
    "OnnxReIDEmbedder",
    "QualityGateConfig",
    "ReIDEmbeddingCache",
    "TorchReIDEmbedder",
    "TriggerReason",
    "TrtReIDEmbedder",
    "compute_reid_cache_key",
    "create_reid_embedder",
    "decode_embedding_f16_b64",
    "detect_embedding_collapse",
    "encode_embedding_f16_b64",
    "extract_bbox_crop",
    "normalize_and_validate_embeddings",
    "preprocess_crops_nchw",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "TriggerReason": ("tracking.reid.quality_gate", "TriggerReason"),
    "QualityGateConfig": ("tracking.reid.quality_gate", "QualityGateConfig"),
    "KeyframeCandidate": ("tracking.reid.quality_gate", "KeyframeCandidate"),
    "FallbackKeyframeCandidate": ("tracking.reid.quality_gate", "FallbackKeyframeCandidate"),
    "LazyQualityGate": ("tracking.reid.quality_gate", "LazyQualityGate"),
    "BaseReIDEmbedder": ("tracking.reid.embedder", "BaseReIDEmbedder"),
    "OnnxReIDEmbedder": ("tracking.reid.embedder", "OnnxReIDEmbedder"),
    "TorchReIDEmbedder": ("tracking.reid.embedder", "TorchReIDEmbedder"),
    "TrtReIDEmbedder": ("tracking.reid.embedder", "TrtReIDEmbedder"),
    "create_reid_embedder": ("tracking.reid.embedder", "create_reid_embedder"),
    "extract_bbox_crop": ("tracking.reid.embedder", "extract_bbox_crop"),
    "preprocess_crops_nchw": ("tracking.reid.embedder", "preprocess_crops_nchw"),
    "normalize_and_validate_embeddings": (
        "tracking.reid.embedder",
        "normalize_and_validate_embeddings",
    ),
    "encode_embedding_f16_b64": ("tracking.reid.embedder", "encode_embedding_f16_b64"),
    "decode_embedding_f16_b64": ("tracking.reid.embedder", "decode_embedding_f16_b64"),
    "detect_embedding_collapse": ("tracking.reid.embedder", "detect_embedding_collapse"),
    "ReIDEmbeddingCache": ("tracking.reid.cache", "ReIDEmbeddingCache"),
    "compute_reid_cache_key": ("tracking.reid.cache", "compute_reid_cache_key"),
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
