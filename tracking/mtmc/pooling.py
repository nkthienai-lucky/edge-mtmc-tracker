"""Tracklet embedding pooling delegating to cv_edge_sdk.reid.pooling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from cv_edge_sdk.observability import AppError as SdkAppError
from cv_edge_sdk.reid.pooling import WeightedQualityPooler

from common.errors import P1_ERROR_REGISTRY, wrap_sdk_error


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__}")
    val = int(value)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return val


def _validate_nonneg_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return val


class QualityWeightedPooler:
    """Pool a tracklet's Re-ID embeddings into a single L2-normalized float32 vector."""

    def __init__(
        self,
        mode: Literal["quality_weighted", "uniform_mean"] = "quality_weighted",
        gamma: float = 3.0,
        expected_dim: int = 512,
        max_samples: int | None = None,
    ) -> None:
        if mode not in ("quality_weighted", "uniform_mean"):
            raise ValueError(
                f"mode must be 'quality_weighted' or 'uniform_mean', got {mode!r}"
            )
        self.mode: Literal["quality_weighted", "uniform_mean"] = mode
        self.gamma: float = _validate_nonneg_float(gamma, "gamma")
        self.expected_dim: int = _validate_positive_int(expected_dim, "expected_dim")
        self.max_samples: int | None = (
            None if max_samples is None else _validate_positive_int(max_samples, "max_samples")
        )

    def pool(
        self,
        embeddings: Sequence[np.ndarray] | np.ndarray,
        qualities: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Pool ``(N, D)`` embeddings into a single L2-normalized ``float32`` vector."""
        try:
            return WeightedQualityPooler.pool(
                embeddings,
                qualities,
                mode=self.mode,
                gamma=self.gamma,
                expected_dim=self.expected_dim,
                max_samples=self.max_samples,
                registry=P1_ERROR_REGISTRY,
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
