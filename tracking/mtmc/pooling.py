"""Tracklet embedding pooling with numerically stable quality-weighted softmax."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from common.errors import AppError, ErrorCode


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

    def _coerce_inputs(
        self,
        embeddings: Sequence[np.ndarray] | np.ndarray,
        qualities: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(embeddings, np.ndarray):
            if embeddings.dtype == bool or embeddings.ndim != 2:
                raise AppError(
                    ErrorCode.CV_MTMC_001,
                    f"Expected 2D numeric embeddings (N, {self.expected_dim}), "
                    f"got shape {embeddings.shape} dtype={embeddings.dtype}",
                )
            emb_arr = embeddings.astype(np.float64, copy=False)
        else:
            if len(embeddings) == 0:
                raise AppError(
                    ErrorCode.CV_MTMC_001,
                    "Cannot pool an empty sequence of embeddings.",
                )
            rows: list[np.ndarray] = []
            for idx, item in enumerate(embeddings):
                arr = np.asarray(item)
                if arr.dtype == bool or arr.ndim != 1 or arr.shape[0] != self.expected_dim:
                    raise AppError(
                        ErrorCode.CV_MTMC_001,
                        f"Embedding at index {idx} has invalid shape {arr.shape} "
                        f"(expected ({self.expected_dim},))",
                    )
                rows.append(arr.astype(np.float64, copy=False))
            emb_arr = np.stack(rows, axis=0)

        n_samples = emb_arr.shape[0]
        if n_samples == 0 or emb_arr.shape[1] != self.expected_dim:
            raise AppError(
                ErrorCode.CV_MTMC_001,
                f"Expected embeddings of shape (N>=1, {self.expected_dim}), got {emb_arr.shape}",
            )

        if isinstance(qualities, np.ndarray):
            qual_raw = qualities
        elif isinstance(qualities, Sequence) and not isinstance(qualities, (str, bytes)):
            if any(isinstance(q, (bool, np.bool_)) for q in qualities):
                raise AppError(ErrorCode.CV_MTMC_001, "Qualities must not contain bool values.")
            qual_raw = np.asarray(qualities)
        else:
            raise AppError(
                ErrorCode.CV_MTMC_001,
                f"Qualities must be a sequence or ndarray, got {type(qualities).__name__}",
            )
        if qual_raw.dtype == bool or not np.issubdtype(qual_raw.dtype, np.number):
            raise AppError(
                ErrorCode.CV_MTMC_001,
                f"Qualities must be numeric, got dtype {qual_raw.dtype}",
            )
        qual_arr = qual_raw.astype(np.float64, copy=False)
        if qual_arr.ndim != 1 or qual_arr.shape[0] != n_samples:
            raise AppError(
                ErrorCode.CV_MTMC_001,
                f"Expected {n_samples} scalar quality scores, got shape {qual_arr.shape}",
            )

        if not np.isfinite(emb_arr).all():
            raise AppError(ErrorCode.CV_MTMC_001, "Embeddings contain NaN or Inf values.")
        if not np.isfinite(qual_arr).all():
            raise AppError(ErrorCode.CV_MTMC_001, "Quality scores contain NaN or Inf values.")

        return emb_arr, qual_arr

    def pool(
        self,
        embeddings: Sequence[np.ndarray] | np.ndarray,
        qualities: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Pool ``(N, D)`` embeddings into a single L2-normalized ``float32`` vector."""
        emb_arr, qual_arr = self._coerce_inputs(embeddings, qualities)

        if self.max_samples is not None and emb_arr.shape[0] > self.max_samples:
            if self.mode == "quality_weighted":
                keep_idx = np.argsort(qual_arr, kind="stable")[-self.max_samples :]
                emb_arr = emb_arr[keep_idx]
                qual_arr = qual_arr[keep_idx]
            else:
                emb_arr = emb_arr[-self.max_samples :]
                qual_arr = qual_arr[-self.max_samples :]

        if self.mode == "uniform_mean":
            pooled_raw = np.mean(emb_arr, axis=0)
        else:
            q_max = float(np.max(qual_arr))
            exp_weights = np.exp(self.gamma * (qual_arr - q_max))
            denom = float(np.sum(exp_weights))
            if not math.isfinite(denom) or denom <= 0.0:
                raise AppError(
                    ErrorCode.CV_MTMC_001,
                    f"Invalid softmax denominator {denom!r} during embedding pooling.",
                )
            weights = exp_weights / denom
            pooled_raw = weights @ emb_arr

        if not np.isfinite(pooled_raw).all():
            raise AppError(ErrorCode.CV_MTMC_001, "Pooled embedding contains NaN or Inf.")

        norm = float(np.linalg.norm(pooled_raw))
        if not math.isfinite(norm) or norm < 1e-6:
            raise AppError(
                ErrorCode.CV_MTMC_001,
                f"Pooled embedding norm {norm!r} is below 1e-6 (zero/canceling vectors).",
            )

        unit = (pooled_raw / norm).astype(np.float32)
        if not np.isfinite(unit).all():
            raise AppError(ErrorCode.CV_MTMC_001, "Normalized float32 embedding is non-finite.")
        return unit
