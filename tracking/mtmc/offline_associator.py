"""Offline MTMC associator using masked k-reciprocal re-ranking and constrained HAC."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from common.errors import AppError, ErrorCode
from tracking.mtmc.topology import SpatioTemporalGraph, TrackletSummary

_MIN_VECTOR_NORM = 1e-6
_MIN_JACCARD_DENOM = 1e-12


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__}")
    val = int(value)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {val}")
    return val


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float = 0.0,
    max_value: float | None = None,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val < min_value:
        raise ValueError(f"{name} must be finite and >= {min_value}, got {value!r}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return val


@dataclass(frozen=True, slots=True)
class OfflineAssociatorConfig:
    """Configuration for ``OfflineMTMCAssociator``."""

    use_spatio_temporal: bool = True
    use_reranking: bool = True
    rerank_k1: int = 20
    rerank_k2: int = 6
    rerank_lambda: float = 0.3
    alpha_st: float = 0.25
    tau_cluster: float = 0.55
    m_block: float = 10_000.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "use_spatio_temporal",
            _validate_bool(self.use_spatio_temporal, "use_spatio_temporal"),
        )
        object.__setattr__(
            self,
            "use_reranking",
            _validate_bool(self.use_reranking, "use_reranking"),
        )
        object.__setattr__(
            self, "rerank_k1", _validate_positive_int(self.rerank_k1, "rerank_k1")
        )
        object.__setattr__(
            self, "rerank_k2", _validate_positive_int(self.rerank_k2, "rerank_k2")
        )
        object.__setattr__(
            self,
            "rerank_lambda",
            _validate_finite_float(self.rerank_lambda, "rerank_lambda", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self, "alpha_st", _validate_finite_float(self.alpha_st, "alpha_st", min_value=0.0)
        )
        tau = _validate_finite_float(self.tau_cluster, "tau_cluster", min_value=0.0)
        m_block = _validate_finite_float(self.m_block, "m_block", min_value=0.0)
        if m_block <= tau:
            raise ValueError(f"m_block ({m_block}) must be > tau_cluster ({tau}).")
        object.__setattr__(self, "tau_cluster", tau)
        object.__setattr__(self, "m_block", m_block)


@dataclass(frozen=True, slots=True)
class OfflineDistanceMatrices:
    """Intermediate and final pairwise distance matrices produced by offline association."""

    d_app: np.ndarray
    d_jaccard: np.ndarray
    p_st: np.ndarray
    cannot_link: np.ndarray
    d_final: np.ndarray


class OfflineMTMCAssociator:
    """Batch MTMC associator with cannot-link-masked re-ranking and Complete-Linkage HAC."""

    def __init__(
        self,
        *,
        st_graph: SpatioTemporalGraph,
        config: OfflineAssociatorConfig | None = None,
    ) -> None:
        self.st_graph = st_graph
        self.config = config if config is not None else OfflineAssociatorConfig()

    @property
    def use_spatio_temporal(self) -> bool:
        """Return whether cross-camera spatio-temporal constraints are active."""
        return self.config.use_spatio_temporal

    @staticmethod
    def _extract_unit_embeddings(tracklets: Sequence[TrackletSummary]) -> np.ndarray:
        seen_uids: set[str] = set()
        rows: list[np.ndarray] = []
        expected_dim: int | None = None

        for idx, trk in enumerate(tracklets):
            if trk.tracklet_instance_uid in seen_uids:
                raise ValueError(
                    f"Duplicate tracklet_instance_uid {trk.tracklet_instance_uid!r} at index {idx}."
                )
            seen_uids.add(trk.tracklet_instance_uid)

            if trk.pooled_embedding is None:
                raise AppError(
                    ErrorCode.CV_MTMC_001,
                    f"Tracklet {trk.tracklet_instance_uid!r} has pooled_embedding=None.",
                )
            arr = np.asarray(trk.pooled_embedding)
            if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number) or arr.ndim != 1:
                raise AppError(
                    ErrorCode.CV_MTMC_001,
                    f"Tracklet {trk.tracklet_instance_uid!r} embedding must be 1D numeric.",
                )
            if expected_dim is None:
                expected_dim = arr.shape[0]
            elif arr.shape[0] != expected_dim:
                raise AppError(
                    ErrorCode.CV_MTMC_001,
                    f"Embedding dimension mismatch for {trk.tracklet_instance_uid!r}: "
                    f"expected {expected_dim}, got {arr.shape[0]}.",
                )
            vec = arr.astype(np.float64, copy=False)
            if not np.isfinite(vec).all():
                raise AppError(
                    ErrorCode.CV_MTMC_001,
                    f"Tracklet {trk.tracklet_instance_uid!r} embedding contains NaN or Inf.",
                )
            norm = float(np.linalg.norm(vec))
            if not math.isfinite(norm) or norm < _MIN_VECTOR_NORM:
                raise AppError(
                    ErrorCode.CV_MTMC_001,
                    f"Tracklet {trk.tracklet_instance_uid!r} embedding norm {norm!r} < {_MIN_VECTOR_NORM}.",
                )
            rows.append(vec / norm)

        return np.stack(rows, axis=0)

    def _compute_masked_jaccard(
        self,
        d_app: np.ndarray,
        cannot_link: np.ndarray,
    ) -> np.ndarray:
        n = d_app.shape[0]
        k1 = self.config.rerank_k1
        k2 = self.config.rerank_k2
        k1_half = max(1, round(k1 / 2.0))

        # Pre-filter ~cannot_link BEFORE k1/k2 slicing so blocked pairs never enter R(u, k1) or QE.
        allowed_neighbors: list[list[int]] = []
        for i in range(n):
            order = np.argsort(d_app[i], kind="stable")
            filtered = [i] + [int(j) for j in order if int(j) != i and not cannot_link[i, int(j)]]
            allowed_neighbors.append(filtered)

        forward_k1 = [nbrs[: k1 + 1] for nbrs in allowed_neighbors]
        forward_k1_sets = [set(nbrs) for nbrs in forward_k1]
        forward_half = [nbrs[: k1_half + 1] for nbrs in allowed_neighbors]
        forward_half_sets = [set(nbrs) for nbrs in forward_half]

        r_k1: list[set[int]] = [
            {m for m in forward_k1[i] if i in forward_k1_sets[m]} for i in range(n)
        ]
        r_half: list[set[int]] = [
            {m for m in forward_half[i] if i in forward_half_sets[m]} for i in range(n)
        ]

        v_mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            expanded = set(r_k1[i])
            for cand in r_k1[i]:
                cand_half = r_half[cand]
                if cand_half and len(cand_half & r_k1[i]) > (2.0 / 3.0) * len(cand_half):
                    expanded.update(x for x in cand_half if not cannot_link[i, x])

            for j in expanded:
                v_mat[i, j] = math.exp(-float(d_app[i, j]))

            row_sum = float(v_mat[i].sum())
            if row_sum > _MIN_JACCARD_DENOM:
                v_mat[i] /= row_sum
            else:
                v_mat[i, i] = 1.0

        v_qe = np.zeros_like(v_mat)
        for i in range(n):
            qe_idx = allowed_neighbors[i][:k2]
            v_qe[i] = np.mean(v_mat[qe_idx], axis=0)

        d_jaccard = np.zeros((n, n), dtype=np.float64)
        row_sums = v_qe.sum(axis=1)
        for i in range(n):
            nz = np.flatnonzero(v_qe[i] > 0.0)
            if nz.size == 0:
                mins = np.zeros(n, dtype=np.float64)
            else:
                mins = np.minimum(v_qe[i, nz], v_qe[:, nz]).sum(axis=1)
            maxs = np.maximum(_MIN_JACCARD_DENOM, row_sums[i] + row_sums - mins)
            d_jaccard[i] = np.clip(1.0 - (mins / maxs), 0.0, 1.0)

        np.fill_diagonal(d_jaccard, 0.0)
        d_jaccard = 0.5 * (d_jaccard + d_jaccard.T)
        np.fill_diagonal(d_jaccard, 0.0)
        return d_jaccard

    def compute_distance_matrices(
        self, tracklets: Sequence[TrackletSummary]
    ) -> OfflineDistanceMatrices:
        """Compute finite ``D_app``, ``D_jaccard``, ``P_st``, ``cannot_link``, and ``D_final``."""
        n = len(tracklets)
        if n == 0:
            empty_f = np.zeros((0, 0), dtype=np.float64)
            empty_b = np.zeros((0, 0), dtype=bool)
            return OfflineDistanceMatrices(
                d_app=empty_f,
                d_jaccard=empty_f,
                p_st=empty_f,
                cannot_link=empty_b,
                d_final=empty_f,
            )

        unit_emb = self._extract_unit_embeddings(tracklets)
        d_app = np.clip(1.0 - (unit_emb @ unit_emb.T), 0.0, 2.0)
        np.fill_diagonal(d_app, 0.0)
        d_app = 0.5 * (d_app + d_app.T)
        np.fill_diagonal(d_app, 0.0)

        cannot_link = np.zeros((n, n), dtype=bool)
        p_st = np.zeros((n, n), dtype=np.float64)

        for i in range(n):
            for j in range(i + 1, n):
                res = self.st_graph.check_pair(
                    tracklets[i],
                    tracklets[j],
                    use_cross_cam_st=self.use_spatio_temporal,
                )
                if not res.allowed:
                    cannot_link[i, j] = True
                    cannot_link[j, i] = True
                    p_st[i, j] = 1.0
                    p_st[j, i] = 1.0
                else:
                    pen = float(res.penalty)
                    p_st[i, j] = pen
                    p_st[j, i] = pen

        if self.config.use_reranking:
            d_jaccard = self._compute_masked_jaccard(d_app, cannot_link)
            lam = self.config.rerank_lambda
            d_final = ((1.0 - lam) * d_app) + (lam * d_jaccard) + (self.config.alpha_st * p_st)
        else:
            d_jaccard = np.zeros((n, n), dtype=np.float64)
            d_final = d_app + (self.config.alpha_st * p_st)

        d_final[cannot_link] = self.config.m_block
        np.fill_diagonal(d_final, 0.0)
        d_final = 0.5 * (d_final + d_final.T)
        np.fill_diagonal(d_final, 0.0)

        if not np.isfinite(d_final).all():
            raise AppError(
                ErrorCode.CV_MTMC_001,
                "Offline MTMC distance matrix contains NaN or Inf values.",
            )

        return OfflineDistanceMatrices(
            d_app=d_app,
            d_jaccard=d_jaccard,
            p_st=p_st,
            cannot_link=cannot_link,
            d_final=d_final,
        )

    def associate(self, tracklets: Sequence[TrackletSummary]) -> dict[str, str]:
        """Cluster tracklets via constrained Complete-Linkage HAC and return ``uid -> global_id``."""
        if not tracklets:
            return {}
        if len(tracklets) == 1:
            self._extract_unit_embeddings(tracklets)
            return {tracklets[0].tracklet_instance_uid: "G000001"}

        mats = self.compute_distance_matrices(tracklets)
        condensed = squareform(mats.d_final, checks=True)
        linkage_mat = linkage(condensed, method="complete")
        raw_labels = fcluster(linkage_mat, t=self.config.tau_cluster, criterion="distance")

        gid_by_label: dict[int, str] = {}
        result: dict[str, str] = {}
        next_seq = 1
        for trk, raw_lbl in zip(tracklets, raw_labels, strict=True):
            lbl = int(raw_lbl)
            gid = gid_by_label.get(lbl)
            if gid is None:
                gid = f"G{next_seq:06d}"
                gid_by_label[lbl] = gid
                next_seq += 1
            result[trk.tracklet_instance_uid] = gid
        return result
