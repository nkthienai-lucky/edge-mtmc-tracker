"""Online sliding-window MTMC associator backed by VectorGallery and SpatioTemporalGraph."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from common.errors import AppError, ErrorCode
from common.logging import StructuredLogger
from tracking.mtmc.gallery import GalleryEntry, GalleryHit, InMemoryVectorGallery, VectorGallery
from tracking.mtmc.pooling import QualityWeightedPooler
from tracking.mtmc.topology import (
    _VEHICLE_COMPATIBLE_GROUP,
    SpatioTemporalGraph,
    STCheckResult,
    TrackletSummary,
)

_DISALLOWED_COST = 1e6


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _validate_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__}")
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _validate_nonneg_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return val


@dataclass(frozen=True, slots=True)
class OnlineAssociatorConfig:
    """Configuration parameters for ``OnlineMTMCAssociator``."""

    tau_online: float = 0.45
    alpha_st: float = 0.25
    top_k: int = 50
    delta_window_ms: int = 120_000
    trajectory_sample_interval_ms: int = 200
    max_trajectory_points: int = 200
    clock_skew_slack_ms: int = 0
    allow_same_cam_relink: bool = False
    use_cross_cam_st: bool = True
    vehicle_group_compatible: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "tau_online", _validate_nonneg_float(self.tau_online, "tau_online"))
        object.__setattr__(self, "alpha_st", _validate_nonneg_float(self.alpha_st, "alpha_st"))
        object.__setattr__(self, "top_k", _validate_int(self.top_k, "top_k", min_value=1))
        object.__setattr__(
            self,
            "delta_window_ms",
            _validate_int(self.delta_window_ms, "delta_window_ms", min_value=0),
        )
        object.__setattr__(
            self,
            "trajectory_sample_interval_ms",
            _validate_int(
                self.trajectory_sample_interval_ms,
                "trajectory_sample_interval_ms",
                min_value=0,
            ),
        )
        object.__setattr__(
            self,
            "max_trajectory_points",
            _validate_int(self.max_trajectory_points, "max_trajectory_points", min_value=1),
        )
        object.__setattr__(
            self,
            "clock_skew_slack_ms",
            _validate_int(self.clock_skew_slack_ms, "clock_skew_slack_ms", min_value=0),
        )
        object.__setattr__(
            self,
            "allow_same_cam_relink",
            _validate_bool(self.allow_same_cam_relink, "allow_same_cam_relink"),
        )
        object.__setattr__(
            self,
            "use_cross_cam_st",
            _validate_bool(self.use_cross_cam_st, "use_cross_cam_st"),
        )
        object.__setattr__(
            self,
            "vehicle_group_compatible",
            _validate_bool(self.vehicle_group_compatible, "vehicle_group_compatible"),
        )


@dataclass(slots=True)
class _TrackletInstanceState:
    tracklet_instance_uid: str
    cam_id: str
    local_id: int
    cls_id: int | None
    cls_name: str
    start_ts_ms: int
    end_ts_ms: int
    last_received_ms: int
    is_occluded: bool = False
    is_closed: bool = False
    embeddings: list[np.ndarray] = field(default_factory=list)
    qualities: list[float] = field(default_factory=list)
    pooled_embedding: np.ndarray | None = None
    best_quality: float = 0.0
    world_trajectory: list[tuple[int, float, float]] = field(default_factory=list)
    start_world_xy: tuple[float, float] | None = None
    end_world_xy: tuple[float, float] | None = None
    last_traj_ts_ms: int | None = None
    global_id: str | None = None

    def record_world_point(
        self,
        ts_ms: int,
        world_xy: tuple[float, float] | None,
        *,
        sample_interval_ms: int,
        max_points: int,
    ) -> None:
        if world_xy is None:
            return
        wx, wy = float(world_xy[0]), float(world_xy[1])
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return
        if self.start_world_xy is None:
            self.start_world_xy = (wx, wy)
        self.end_world_xy = (wx, wy)
        if self.last_traj_ts_ms is None or abs(ts_ms - self.last_traj_ts_ms) >= sample_interval_ms:
            self.world_trajectory.append((int(ts_ms), wx, wy))
            if len(self.world_trajectory) > max_points:
                del self.world_trajectory[: len(self.world_trajectory) - max_points]
            self.last_traj_ts_ms = int(ts_ms)

    def to_summary(self) -> TrackletSummary:
        return TrackletSummary(
            tracklet_instance_uid=self.tracklet_instance_uid,
            cam_id=self.cam_id,
            local_id=self.local_id,
            cls_id=self.cls_id,
            cls_name=self.cls_name,
            start_ts_ms=self.start_ts_ms,
            end_ts_ms=self.end_ts_ms,
            pooled_embedding=self.pooled_embedding,
            best_quality=self.best_quality,
            is_occluded=self.is_occluded,
            world_trajectory=tuple(self.world_trajectory),
            start_world_xy=self.start_world_xy,
            end_world_xy=self.end_world_xy,
            global_id=self.global_id,
        )

    def to_gallery_entry(self) -> GalleryEntry:
        if self.pooled_embedding is None or self.global_id is None:
            raise AppError(
                ErrorCode.CV_MTMC_001,
                f"Cannot create GalleryEntry for unassigned instance {self.tracklet_instance_uid}.",
            )
        return GalleryEntry(
            tracklet_instance_uid=self.tracklet_instance_uid,
            tracklet_key=f"{self.cam_id}:{self.local_id}",
            global_id=self.global_id,
            cam_id=self.cam_id,
            local_id=self.local_id,
            cls_name=self.cls_name,
            start_ts_ms=self.start_ts_ms,
            end_ts_ms=self.end_ts_ms,
            received_ms=self.last_received_ms,
            best_quality=self.best_quality,
            is_occluded=self.is_occluded,
            embedding=self.pooled_embedding,
        )


class OnlineMTMCAssociator:
    """Real-time sliding-window MTMC associator with transitive ST & Hungarian matching."""

    def __init__(
        self,
        *,
        st_graph: SpatioTemporalGraph,
        pooler: QualityWeightedPooler | None = None,
        gallery: VectorGallery | None = None,
        config: OnlineAssociatorConfig | None = None,
        logger: StructuredLogger | None = None,
        clock_ms: Callable[[], int] | None = None,
        max_generation_entries: int = 10_000,
        generation_cooldown_ms: int = 300_000,
    ) -> None:
        self.st_graph = st_graph
        self.pooler = pooler if pooler is not None else QualityWeightedPooler()
        self.gallery: VectorGallery = (
            gallery
            if gallery is not None
            else InMemoryVectorGallery(embedding_dim=self.pooler.expected_dim)
        )
        self.config = config if config is not None else OnlineAssociatorConfig()
        self._logger = logger
        self._clock_ms: Callable[[], int] = (
            clock_ms if clock_ms is not None else (lambda: int(time.time() * 1000))
        )
        self._max_generation_entries = _validate_int(
            max_generation_entries, "max_generation_entries", min_value=1
        )
        self._generation_cooldown_ms = _validate_int(
            generation_cooldown_ms, "generation_cooldown_ms", min_value=0
        )

        self._lock = threading.RLock()
        self._generation: OrderedDict[tuple[str, int], int] = OrderedDict()
        self._generation_last_ms: dict[tuple[str, int], int] = {}
        self._active_uid: dict[tuple[str, int], str] = {}
        self._instances: dict[str, _TrackletInstanceState] = {}
        self._global_to_instances: dict[str, set[str]] = {}
        self._next_global_seq: int = 1

    @property
    def gallery_size(self) -> int:
        """Return current number of active instances in the gallery."""
        return self.gallery.size()

    @property
    def gallery_healthy(self) -> bool:
        """Return whether the backing vector gallery is healthy."""
        return self.gallery.is_healthy

    def reconcile_gallery(self) -> bool:
        """Trigger gallery reconciliation if supported by the backing store."""
        reconcile_fn = getattr(self.gallery, "reconcile_from_shadow", None)
        if callable(reconcile_fn):
            return bool(reconcile_fn())
        return self.gallery.is_healthy

    def _get_or_create_instance_unlocked(
        self,
        *,
        cam_id: str,
        local_id: int,
        cls_id: int | None,
        cls_name: str,
        ts_ms: int,
        received_ms: int,
    ) -> _TrackletInstanceState:
        key = (cam_id, int(local_id))
        uid = self._active_uid.get(key)
        if uid is not None:
            inst = self._instances.get(uid)
            if inst is not None and not inst.is_closed:
                return inst

        gen = self._generation.get(key, 0) + 1
        self._generation[key] = gen
        self._generation.move_to_end(key)
        self._generation_last_ms[key] = int(received_ms)
        uid = f"{cam_id}:{int(local_id)}#{gen}"
        inst = _TrackletInstanceState(
            tracklet_instance_uid=uid,
            cam_id=cam_id,
            local_id=int(local_id),
            cls_id=cls_id,
            cls_name=cls_name.strip().lower(),
            start_ts_ms=int(ts_ms),
            end_ts_ms=int(ts_ms),
            last_received_ms=int(received_ms),
        )
        self._active_uid[key] = uid
        self._instances[uid] = inst
        return inst

    def observe_tracklet_state(
        self,
        cam_id: str,
        local_id: int,
        cls_id: int,
        cls_name: str,
        ts_ms: int,
        world_xy: tuple[float, float] | None,
        is_occluded: bool,
        *,
        received_ms: int | None = None,
    ) -> None:
        """Update lightweight tracklet temporal & trajectory state in RAM without gallery I/O."""
        ts_val = _validate_int(ts_ms, "ts_ms", min_value=0)
        recv_val = (
            self._clock_ms()
            if received_ms is None
            else _validate_int(received_ms, "received_ms", min_value=0)
        )
        with self._lock:
            inst = self._get_or_create_instance_unlocked(
                cam_id=cam_id,
                local_id=local_id,
                cls_id=cls_id,
                cls_name=cls_name,
                ts_ms=ts_val,
                received_ms=recv_val,
            )
            inst.start_ts_ms = min(inst.start_ts_ms, ts_val)
            inst.end_ts_ms = max(inst.end_ts_ms, ts_val)
            inst.last_received_ms = max(inst.last_received_ms, recv_val)
            if cls_id is not None:
                inst.cls_id = int(cls_id)
            if cls_name and cls_name.strip():
                inst.cls_name = cls_name.strip().lower()
            inst.is_occluded = bool(is_occluded)
            inst.record_world_point(
                ts_val,
                world_xy,
                sample_interval_ms=self.config.trajectory_sample_interval_ms,
                max_points=self.config.max_trajectory_points,
            )

    def _effective_cross_cam_st(self) -> bool:
        return self.st_graph.use_cross_cam_st and self.config.use_cross_cam_st

    def _effective_same_cam_relink(self) -> bool:
        return self.st_graph.allow_same_cam_relink or self.config.allow_same_cam_relink

    def _effective_vehicle_group_compatible(self) -> bool:
        return self.st_graph.vehicle_group_compatible and self.config.vehicle_group_compatible

    def _allowed_query_cameras(self, cam_id: str) -> list[str] | None:
        topology = self.st_graph.topology
        if (
            not self._effective_cross_cam_st()
            or topology is None
            or not self.st_graph.reject_unconnected_cameras
        ):
            return None
        neighbors: set[str] = {v for u, v in topology.overlap_pairs if u == cam_id}
        for edge in topology.transition_edges.values():
            if edge.from_cam == cam_id:
                neighbors.add(edge.to_cam)
            elif edge.to_cam == cam_id:
                neighbors.add(edge.from_cam)
        if self._effective_same_cam_relink():
            neighbors.add(cam_id)
        return sorted(neighbors)

    def _allowed_query_classes(self, cls_name: str) -> list[str] | None:
        norm = cls_name.strip().lower()
        if not norm:
            return None
        if self._effective_vehicle_group_compatible() and norm in _VEHICLE_COMPATIBLE_GROUP:
            return sorted(_VEHICLE_COMPATIBLE_GROUP)
        return [norm]

    def _evaluate_candidate_costs(
        self,
        inst: _TrackletInstanceState,
        hits: Sequence[GalleryHit],
        *,
        clock_skew_slack_ms: int,
    ) -> dict[str, float]:
        if not hits:
            return {}

        curr_summary = inst.to_summary()
        use_cross_cam_st = self._effective_cross_cam_st()
        allow_same_cam_relink = self._effective_same_cam_relink()
        vehicle_group_compat = self._effective_vehicle_group_compatible()

        hits_by_gid: dict[str, list[GalleryHit]] = {}
        for hit in hits:
            if hit.tracklet_instance_uid == inst.tracklet_instance_uid:
                continue
            hits_by_gid.setdefault(hit.global_id, []).append(hit)

        candidate_costs: dict[str, float] = {}
        for cand_gid, gid_hits in hits_by_gid.items():
            member_uids = self._global_to_instances.get(cand_gid)
            if not member_uids:
                continue

            member_results: dict[str, STCheckResult] = {}
            all_allowed = True
            for member_uid in member_uids:
                member_inst = self._instances.get(member_uid)
                if member_inst is None:
                    continue
                if (
                    not vehicle_group_compat
                    and curr_summary.cls_name
                    and member_inst.cls_name
                    and curr_summary.cls_name != member_inst.cls_name
                ):
                    all_allowed = False
                    break
                st_res = self.st_graph.check_pair(
                    curr_summary,
                    member_inst.to_summary(),
                    clock_skew_slack_ms=clock_skew_slack_ms,
                    use_cross_cam_st=use_cross_cam_st,
                )
                if (
                    not st_res.allowed
                    and allow_same_cam_relink
                    and st_res.reason == "same_cam_exceeds_gap"
                    and st_res.dt_ms is not None
                    and st_res.dt_ms <= self.st_graph.same_cam_max_gap_ms
                ):
                    st_res = STCheckResult(
                        allowed=True,
                        penalty=0.0,
                        reason="same_cam_relink",
                        dt_ms=st_res.dt_ms,
                    )
                if not st_res.allowed:
                    all_allowed = False
                    break
                member_results[member_uid] = st_res

            if not all_allowed or not member_results:
                continue

            best_cost: float | None = None
            for hit in gid_hits:
                st_res = member_results.get(hit.tracklet_instance_uid)
                if st_res is None:
                    continue
                d_app = min(2.0, max(0.0, 1.0 - float(hit.score)))
                cost = d_app + self.config.alpha_st * st_res.penalty
                if best_cost is None or cost < best_cost:
                    best_cost = cost

            if best_cost is not None and best_cost <= self.config.tau_online:
                candidate_costs[cand_gid] = best_cost

        return candidate_costs

    def process_keyframe(
        self,
        *,
        cam_id: str,
        local_id: int,
        cls_name: str,
        ts_ms: int,
        embedding: np.ndarray,
        quality_score: float,
        is_occluded: bool = False,
        world_xy: tuple[float, float] | None = None,
        cls_id: int | None = None,
        received_ms: int | None = None,
        clock_skew_slack_ms: int = 0,
    ) -> str:
        """Process a single keyframe event and return its assigned ``global_id``."""
        return self.process_keyframes_batch(
            [
                {
                    "cam_id": cam_id,
                    "local_id": local_id,
                    "cls_name": cls_name,
                    "ts_ms": ts_ms,
                    "embedding": embedding,
                    "quality_score": quality_score,
                    "is_occluded": is_occluded,
                    "world_xy": world_xy,
                    "cls_id": cls_id,
                    "received_ms": received_ms,
                    "clock_skew_slack_ms": clock_skew_slack_ms,
                }
            ]
        )[0]

    def process_keyframes_batch(
        self,
        keyframes: Sequence[Mapping[str, Any]],
    ) -> list[str]:
        """Process a micro-batch of keyframes using 1-1 Hungarian assignment."""
        if not keyframes:
            return []

        batch_uids: list[str] = []
        unassigned_map: dict[str, tuple[_TrackletInstanceState, int]] = {}
        assigned_update_uids: list[str] = []

        with self._lock:
            for item in keyframes:
                cam_id = str(item["cam_id"])
                local_id = _validate_int(item["local_id"], "local_id", min_value=1)
                cls_name = str(item["cls_name"])
                ts_val = _validate_int(item["ts_ms"], "ts_ms", min_value=0)
                emb = np.asarray(item["embedding"])
                q_raw = item["quality_score"]
                if isinstance(q_raw, (bool, np.bool_)) or not isinstance(
                    q_raw, (int, float, np.number)
                ):
                    raise AppError(
                        ErrorCode.CV_MTMC_001,
                        f"quality_score must be a finite float, got {type(q_raw).__name__}.",
                    )
                q_score = float(q_raw)
                if not math.isfinite(q_score):
                    raise AppError(ErrorCode.CV_MTMC_001, f"Non-finite quality_score {q_score!r}.")
                is_occ = bool(item.get("is_occluded", False))
                world_xy = item.get("world_xy")
                cls_id_raw = item.get("cls_id")
                cls_id = None if cls_id_raw is None else int(cls_id_raw)
                recv_raw = item.get("received_ms")
                recv_val = (
                    self._clock_ms()
                    if recv_raw is None
                    else _validate_int(recv_raw, "received_ms", min_value=0)
                )
                skew_slack = _validate_int(
                    item.get("clock_skew_slack_ms", self.config.clock_skew_slack_ms),
                    "clock_skew_slack_ms",
                    min_value=0,
                )

                inst = self._get_or_create_instance_unlocked(
                    cam_id=cam_id,
                    local_id=local_id,
                    cls_id=cls_id,
                    cls_name=cls_name,
                    ts_ms=ts_val,
                    received_ms=recv_val,
                )

                # Validate and pool before mutating inst embeddings so CV_MTMC_001 leaves state clean.
                pooled = self.pooler.pool(
                    [*inst.embeddings, emb],
                    [*inst.qualities, q_score],
                )
                inst.embeddings.append(emb.astype(np.float32, copy=False))
                inst.qualities.append(q_score)
                inst.pooled_embedding = pooled
                inst.best_quality = max(inst.best_quality, q_score)
                inst.start_ts_ms = min(inst.start_ts_ms, ts_val)
                inst.end_ts_ms = max(inst.end_ts_ms, ts_val)
                inst.last_received_ms = max(inst.last_received_ms, recv_val)
                if cls_id is not None:
                    inst.cls_id = cls_id
                if cls_name and cls_name.strip():
                    inst.cls_name = cls_name.strip().lower()
                inst.is_occluded = is_occ
                inst.record_world_point(
                    ts_val,
                    world_xy,
                    sample_interval_ms=self.config.trajectory_sample_interval_ms,
                    max_points=self.config.max_trajectory_points,
                )

                batch_uids.append(inst.tracklet_instance_uid)
                if inst.global_id is not None:
                    assigned_update_uids.append(inst.tracklet_instance_uid)
                else:
                    unassigned_map[inst.tracklet_instance_uid] = (inst, skew_slack)

            # Upsert already-assigned tracklets with refreshed pooled embeddings.
            for uid in dict.fromkeys(assigned_update_uids):
                self.gallery.upsert(self._instances[uid].to_gallery_entry())

            # Associate unassigned instances via gallery query + transitive ST + 1-1 Hungarian.
            if unassigned_map:
                unassigned_items = list(unassigned_map.values())
                candidate_cost_rows: list[dict[str, float]] = []
                all_cand_gids: set[str] = set()

                for inst, skew_slack in unassigned_items:
                    assert inst.pooled_embedding is not None
                    hits = self.gallery.search(
                        inst.pooled_embedding,
                        top_k=self.config.top_k,
                        cls_names=self._allowed_query_classes(inst.cls_name),
                        cam_ids=self._allowed_query_cameras(inst.cam_id),
                        exclude_instance_uids=(inst.tracklet_instance_uid,),
                    )
                    costs = self._evaluate_candidate_costs(
                        inst,
                        hits,
                        clock_skew_slack_ms=skew_slack,
                    )
                    candidate_cost_rows.append(costs)
                    all_cand_gids.update(costs.keys())

                if all_cand_gids:
                    cand_list = sorted(all_cand_gids)
                    cand_index = {gid: col for col, gid in enumerate(cand_list)}
                    cost_mat = np.full(
                        (len(unassigned_items), len(cand_list)),
                        _DISALLOWED_COST,
                        dtype=np.float64,
                    )
                    for row_idx, costs in enumerate(candidate_cost_rows):
                        for gid, cost_val in costs.items():
                            cost_mat[row_idx, cand_index[gid]] = cost_val

                    if not np.isfinite(cost_mat).all():
                        raise AppError(
                            ErrorCode.CV_MTMC_001,
                            "Online assignment cost matrix contains non-finite values.",
                        )
                    row_ind, col_ind = linear_sum_assignment(cost_mat)
                    for r, c in zip(row_ind, col_ind, strict=True):
                        if cost_mat[r, c] <= self.config.tau_online:
                            unassigned_items[r][0].global_id = cand_list[c]

                for inst, _ in unassigned_items:
                    if inst.global_id is None:
                        inst.global_id = f"G{self._next_global_seq:06d}"
                        self._next_global_seq += 1
                    self._global_to_instances.setdefault(inst.global_id, set()).add(
                        inst.tracklet_instance_uid
                    )
                    self.gallery.upsert(inst.to_gallery_entry())

            return [str(self._instances[uid].global_id) for uid in batch_uids]

    def mark_closed(
        self,
        cam_id: str,
        local_id: int,
        *,
        end_ts_ms: int | None = None,
    ) -> None:
        """Detach active ``(cam_id, local_id)`` so future reuse gets a fresh instance UID."""
        key = (cam_id, int(local_id))
        with self._lock:
            uid = self._active_uid.pop(key, None)
            if uid is None:
                return
            inst = self._instances.get(uid)
            if inst is None:
                return
            inst.is_closed = True
            if end_ts_ms is not None:
                end_val = _validate_int(end_ts_ms, "end_ts_ms", min_value=0)
                inst.end_ts_ms = max(inst.end_ts_ms, end_val)
            if inst.pooled_embedding is not None and inst.global_id is not None:
                self.gallery.upsert(inst.to_gallery_entry())

    def _evict_uids_unlocked(
        self, expired_uids: list[str], *, now_ms: int | None = None
    ) -> list[str]:
        if expired_uids:
            for uid in expired_uids:
                inst = self._instances.pop(uid, None)
                if inst is None:
                    continue
                key = (inst.cam_id, inst.local_id)
                if self._active_uid.get(key) == uid:
                    self._active_uid.pop(key, None)
                if inst.global_id is not None:
                    members = self._global_to_instances.get(inst.global_id)
                    if members is not None:
                        members.discard(uid)
                        if not members:
                            self._global_to_instances.pop(inst.global_id, None)
            self.gallery.delete_by_instance_uids(expired_uids)

        self._prune_generation_unlocked(now_ms=now_ms)
        return sorted(expired_uids)

    def _prune_generation_unlocked(self, *, now_ms: int | None = None) -> None:
        protected_keys = set(self._active_uid.keys()) | {
            (inst.cam_id, inst.local_id) for inst in self._instances.values()
        }
        if now_ms is not None:
            for gkey in [
                k
                for k in self._generation
                if k not in protected_keys
                and (now_ms - self._generation_last_ms.get(k, now_ms) > self._generation_cooldown_ms)
            ]:
                self._generation.pop(gkey, None)
                self._generation_last_ms.pop(gkey, None)

        if len(self._generation) > self._max_generation_entries:
            for gkey in list(self._generation.keys()):
                if len(self._generation) <= self._max_generation_entries:
                    break
                if gkey not in protected_keys:
                    self._generation.pop(gkey, None)
                    self._generation_last_ms.pop(gkey, None)

    def evict_expired_by_received(self, now_received_ms: int, ttl_ms: int) -> list[str]:
        """Evict tracklet instances whose wall-clock ``received_ms`` age exceeds ``ttl_ms``."""
        now_val = _validate_int(now_received_ms, "now_received_ms", min_value=0)
        ttl_val = _validate_int(ttl_ms, "ttl_ms", min_value=0)
        with self._lock:
            expired = [
                uid
                for uid, inst in self._instances.items()
                if now_val - inst.last_received_ms > ttl_val
            ]
            return self._evict_uids_unlocked(expired, now_ms=now_val)

    def evict_expired_by_event_time(self, now_event_ts_ms: int) -> list[str]:
        """Evict tracklet instances whose event-time ``end_ts_ms`` exceeds ``delta_window_ms``."""
        now_val = _validate_int(now_event_ts_ms, "now_event_ts_ms", min_value=0)
        with self._lock:
            expired = [
                uid
                for uid, inst in self._instances.items()
                if now_val - inst.end_ts_ms > self.config.delta_window_ms
            ]
            return self._evict_uids_unlocked(expired)

    def search_by_embedding(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 5,
        cls_names: Sequence[str] | None = None,
        cam_ids: Sequence[str] | None = None,
        since_ms: int | None = None,
        until_ms: int | None = None,
    ) -> list[GalleryHit]:
        """Query the vector gallery by embedding similarity and optional metadata filters."""
        return self.gallery.search(
            query_vec,
            top_k=top_k,
            cls_names=cls_names,
            cam_ids=cam_ids,
            since_ms=since_ms,
            until_ms=until_ms,
        )

    def get_global_id(self, cam_id: str, local_id: int) -> str | None:
        """Return the current active ``global_id`` for ``(cam_id, local_id)``, if any."""
        key = (cam_id, int(local_id))
        with self._lock:
            uid = self._active_uid.get(key)
            if uid is None:
                return None
            inst = self._instances.get(uid)
            return None if inst is None else inst.global_id

    def snapshot_tracklet_summary(self, cam_id: str, local_id: int) -> TrackletSummary | None:
        """Return an immutable ``TrackletSummary`` snapshot for active ``(cam_id, local_id)``."""
        key = (cam_id, int(local_id))
        with self._lock:
            uid = self._active_uid.get(key)
            if uid is None:
                return None
            inst = self._instances.get(uid)
            return None if inst is None else inst.to_summary()
