"""In-memory sliding-window track store with MTMC aggregation, tombstones, and TTL eviction."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from analytics.geometry import ZoneROI
from analytics.state_machine import AlertRecord, RuleObservation
from common.errors import AppError, ErrorCode
from common.schemas import (
    AlertAction,
    AlertItem,
    AlertRuleType,
    AlertState,
    CoordSpace,
    EdgeHeartbeatEvent,
    GlobalIDMergedEvent,
    GlobalTrackDetailResponse,
    GlobalTrackItem,
    LiveMapSnapshot,
    LiveMapTrackItem,
    LocalTrackletSummary,
    ReIDSearchHit,
    ReIDSearchRequest,
    ReIDSearchResponse,
    TopologyCameraItem,
    TopologyEdgeItem,
    TopologyResponse,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletUpdateEvent,
    ZoneROISchema,
)

if TYPE_CHECKING:
    from analytics.rules import RuleEngine
    from central.db import WarmDatabase
    from tracking.mtmc.online_associator import (
        AmbiguousMTMCCandidate,
        ClosedTrackletSummary,
        OnlineMTMCAssociator,
    )
    from tracking.mtmc.topology import CameraTopology, SpatioTemporalGraph

MAX_TRAIL_POINTS = 30
_MAX_DETAIL_POINTS = 200


def _default_clock_ms() -> int:
    return time.time_ns() // 1_000_000


def _dedup_consecutive(items: list[str]) -> list[str]:
    result: list[str] = []
    for item in items:
        if not result or result[-1] != item:
            result.append(item)
    return result


def _zone_roi_to_schema(zone: ZoneROI) -> ZoneROISchema:
    return ZoneROISchema(
        zone_id=zone.zone_id,
        zone_type=zone.zone_type,
        coord_space=zone.coord_space,
        vertices=[[float(pt[0]), float(pt[1])] for pt in zone.vertices],
        target_classes=list(zone.target_classes) if zone.target_classes is not None else None,
        enabled=zone.enabled,
        params=dict(zone.params),
    )


def _alert_record_to_item(rec: AlertRecord) -> AlertItem:
    return AlertItem(
        alert_id=rec.alert_id,
        rule_type=rec.rule_type,
        severity=rec.severity,
        global_id=rec.global_id,
        cam_id=rec.cam_id,
        zone_id=rec.zone_id,
        state=rec.state,
        triggered_ts_ms=rec.triggered_ts_ms,
        confirmed_ts_ms=rec.confirmed_ts_ms,
        dwell_sec=rec.dwell_sec,
        evidence_meta=dict(rec.evidence_meta),
    )


def _snapshot_global_row(grec: GlobalTrackRecord, last_cam_id: str) -> dict[str, Any]:
    return {
        "global_id": grec.global_id,
        "cls_name": grec.cls_name,
        "first_seen_ms": grec.first_seen_ms,
        "last_seen_ms": grec.last_seen_ms,
        "last_cam_id": last_cam_id,
        "attributes": {},
        "status": grec.status,
    }


def _snapshot_local_row(lrec: LocalTrackletRecord) -> dict[str, Any]:
    return {
        "tracklet_uid": lrec.tracklet_instance_uid,
        "cam_id": lrec.cam_id,
        "local_id": lrec.local_id,
        "global_id": lrec.global_id,
        "cls_name": lrec.cls_name,
        "start_ts_ms": lrec.start_ts_ms,
        "end_ts_ms": lrec.end_ts_ms,
        "keyframe_count": lrec.keyframe_count,
        "best_quality_score": lrec.best_quality_score,
        "status": lrec.status,
    }


@dataclass(slots=True)
class CentralTrackRecord:
    """In-memory state for an active per-camera tracklet in TrackStore."""

    global_id: str
    cam_id: str
    local_id: int
    cls_id: int
    cls_name: str
    status: str
    cam_history: list[str]
    trail: deque[list[float]]
    coord_space: CoordSpace
    last_seen_ms: int
    received_ms: int
    timed_trail: deque[tuple[int, list[float]]] = field(
        default_factory=lambda: deque(maxlen=MAX_TRAIL_POINTS)
    )
    latest_frame_id: int | None = None


@dataclass(slots=True)
class LocalTrackletRecord:
    """Detailed per-camera tracklet segment tracked for GlobalTrackDetailResponse."""

    tracklet_instance_uid: str
    cam_id: str
    local_id: int
    global_id: str
    cls_id: int | None
    cls_name: str
    start_ts_ms: int
    end_ts_ms: int
    received_ms: int
    keyframe_count: int = 0
    best_quality_score: float = 0.0
    status: str = "active"
    coord_space: CoordSpace = "pixel"
    timed_points: list[tuple[int, list[float]]] = field(default_factory=list)

    def append_point(self, ts_ms: int, point: list[float], *, avoid_dup_ts: bool = False) -> None:
        """Append a timestamped 2D point, capping memory at _MAX_DETAIL_POINTS."""
        if avoid_dup_ts and any(existing_ts == ts_ms for existing_ts, _ in self.timed_points):
            return
        self.timed_points.append((ts_ms, [float(point[0]), float(point[1])]))
        if len(self.timed_points) > _MAX_DETAIL_POINTS:
            del self.timed_points[: len(self.timed_points) - _MAX_DETAIL_POINTS]


@dataclass(slots=True)
class GlobalTrackRecord:
    """Global track history record aggregating one or more LocalTrackletRecords."""

    global_id: str
    cls_name: str
    status: str
    first_seen_ms: int
    last_seen_ms: int
    received_ms: int
    local_uids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _AggregatedView:
    global_id: str
    cls_name: str
    cam_id: str
    status: str
    cam_history: list[str]
    world_path: list[list[float]]
    coord_space: CoordSpace
    last_seen_ms: int


class TrackStore:
    """Thread-safe RAM sliding-window store with MTMC aggregation and lock-free gallery I/O."""

    def __init__(
        self,
        track_ttl_ms: int = 60_000,
        clock_ms: Callable[[], int] | None = None,
        associator: OnlineMTMCAssociator | None = None,
        topology: CameraTopology | None = None,
        rule_engine: RuleEngine | None = None,
        db: WarmDatabase | None = None,
        on_alerts: Callable[[list[AlertRecord]], None] | None = None,
        on_storm_muted: Callable[[str], None] | None = None,
        max_recent_alerts: int = 512,
        max_aliases: int = 10_000,
        max_instance_gen: int = 10_000,
        gen_cooldown_ms: int = 300_000,
    ) -> None:
        if track_ttl_ms < 0:
            raise ValueError(f"track_ttl_ms must be >= 0, got {track_ttl_ms}")
        if max_recent_alerts < 1:
            raise ValueError(f"max_recent_alerts must be >= 1, got {max_recent_alerts}")
        if max_aliases < 1:
            raise ValueError(f"max_aliases must be >= 1, got {max_aliases}")
        if max_instance_gen < 1:
            raise ValueError(f"max_instance_gen must be >= 1, got {max_instance_gen}")
        if gen_cooldown_ms < 0:
            raise ValueError(f"gen_cooldown_ms must be >= 0, got {gen_cooldown_ms}")
        self._track_ttl_ms = track_ttl_ms
        self._clock_ms = clock_ms if clock_ms is not None else _default_clock_ms
        self._associator = associator
        self._topology = topology
        self._rule_engine = rule_engine
        self._db = db
        self._on_alerts = on_alerts
        self._on_storm_muted = on_storm_muted
        self._max_aliases = int(max_aliases)
        self._max_instance_gen = int(max_instance_gen)
        self._gen_cooldown_ms = int(gen_cooldown_ms)
        if rule_engine is not None and on_storm_muted is not None:
            existing_cb = rule_engine.on_storm_muted
            if existing_cb is None:
                rule_engine.set_on_storm_muted(on_storm_muted)
            elif existing_cb is not on_storm_muted:
                def _chained_storm_cb(cam_id: str) -> None:
                    existing_cb(cam_id)
                    on_storm_muted(cam_id)

                rule_engine.set_on_storm_muted(_chained_storm_cb)
        self._lock = threading.RLock()
        self._merge_lock = threading.Lock()

        self.active_tracks: dict[tuple[str, int], CentralTrackRecord] = {}
        self.closed_tombstones: dict[tuple[str, int], int] = {}
        self._tombstone_recorded_ms: dict[tuple[str, int], int] = {}
        self.last_heartbeat_by_edge: dict[str, EdgeHeartbeatEvent] = {}
        self.last_heartbeat_skew_ms: dict[str, int] = {}

        self.local_to_global: dict[tuple[str, int], str] = {}
        self._active_instance_uid: dict[tuple[str, int], str] = {}
        self._instance_gen: OrderedDict[tuple[str, int], int] = OrderedDict()
        self._instance_gen_last_ms: dict[tuple[str, int], int] = {}
        self._local_tracklets: dict[str, LocalTrackletRecord] = {}
        self._global_tracks: dict[str, GlobalTrackRecord] = {}
        self._last_closed_global_id: dict[tuple[str, int], str] = {}
        self._rebound_aliases: OrderedDict[str, tuple[str, int]] = OrderedDict()
        self._emitted_merge_keys: OrderedDict[tuple[str, str], None] = OrderedDict()

        self._recent_alerts: deque[tuple[int, dict[str, Any]]] = deque(maxlen=max_recent_alerts)
        self._recent_merges: deque[tuple[int, GlobalIDMergedEvent]] = deque(
            maxlen=max_recent_alerts
        )
        self._ws_seq: int = 0
        self._pending_tier2_alerts: deque[AlertItem] = deque(maxlen=max_recent_alerts)
        self._tier2_wake_cb: Callable[[], None] | None = None
        self._on_cloud_alert: Callable[[AlertItem], None] | None = None
        self._on_cloud_track_closed: Callable[[dict[str, Any]], None] | None = None
        self._on_cloud_track_merged: Callable[[dict[str, Any]], None] | None = None
        self._on_cloud_topology: Callable[[TopologyResponse], None] | None = None

    @property
    def active_count(self) -> int:
        """Return the number of currently active global tracks (aggregated by global_id)."""
        with self._lock:
            return len({rec.global_id for rec in self.active_tracks.values()})

    @property
    def gallery_size(self) -> int:
        """Return active vector gallery size without holding TrackStore._lock."""
        if self._associator is None:
            return 0
        return self._associator.gallery_size

    @property
    def gallery_healthy(self) -> bool:
        """Return True when MTMC is disabled or the vector gallery is healthy."""
        if self._associator is None:
            return True
        return self._associator.gallery_healthy

    def gallery_status(self) -> tuple[int, bool]:
        """Return ``(gallery_size, gallery_healthy)`` without holding TrackStore._lock."""
        if self._associator is None:
            return (0, True)
        return (self._associator.gallery_size, self._associator.gallery_healthy)

    @property
    def st_graph(self) -> SpatioTemporalGraph | None:
        """Return the active MTMC SpatioTemporalGraph if an associator is attached."""
        return self._associator.st_graph if self._associator is not None else None

    def get_st_graph(self) -> SpatioTemporalGraph | None:
        """Return the active MTMC SpatioTemporalGraph if an associator is attached."""
        return self.st_graph

    def consume_ambiguous_mtmc_candidates(self) -> list[AmbiguousMTMCCandidate]:
        """Drain and return queued ambiguous MTMC pairs awaiting Tier-2 tie-breaking."""
        if self._associator is None:
            return []
        return self._associator.consume_ambiguous_candidates()

    def reconcile_gallery(self) -> bool:
        """Reconcile the backing vector gallery from shadow RAM if unhealthy."""
        if self._associator is None:
            return True
        return self._associator.reconcile_gallery()

    def _next_uid_unlocked(self, key: tuple[str, int]) -> str:
        gen = self._instance_gen.get(key, 0) + 1
        self._instance_gen[key] = gen
        self._instance_gen.move_to_end(key)
        self._instance_gen_last_ms[key] = self._clock_ms()
        uid = f"{key[0]}:{key[1]}#{gen}"
        self._active_instance_uid[key] = uid
        return uid

    def _resolve_alias_unlocked(self, global_id: str) -> str:
        curr = global_id
        seen: set[str] = set()
        while curr in self._rebound_aliases and curr not in seen:
            seen.add(curr)
            self._rebound_aliases.move_to_end(curr)
            curr = self._rebound_aliases[curr][0]
        return curr

    def _record_alias_unlocked(self, old_gid: str, new_gid: str, now_ms: int) -> None:
        target_gid = self._resolve_alias_unlocked(new_gid)
        if old_gid == target_gid:
            return
        self._rebound_aliases[old_gid] = (target_gid, now_ms)
        self._rebound_aliases.move_to_end(old_gid)
        for src, (dst, alias_ts) in list(self._rebound_aliases.items()):
            if dst == old_gid:
                self._rebound_aliases[src] = (target_gid, max(alias_ts, now_ms))
        while len(self._rebound_aliases) > self._max_aliases:
            self._rebound_aliases.popitem(last=False)

    def _has_remaining_refs_unlocked(self, candidate_olds: set[str]) -> bool:
        if not candidate_olds:
            return False
        if any(rec.global_id in candidate_olds for rec in self.active_tracks.values()):
            return True
        if any(gid in candidate_olds for gid in self.local_to_global.values()):
            return True
        if any(gid in candidate_olds for gid in self._last_closed_global_id.values()):
            return True
        if any(lrec.global_id in candidate_olds for lrec in self._local_tracklets.values()):
            return True
        if any(old_gid in self._global_tracks for old_gid in candidate_olds):
            return True
        for _, payload in self._recent_alerts:
            if payload.get("global_id") in candidate_olds:
                return True
            ev_meta = payload.get("evidence_meta")
            if isinstance(ev_meta, dict) and ev_meta.get("owner_global_id") in candidate_olds:
                return True
        for item in self._pending_tier2_alerts:
            if item.global_id in candidate_olds:
                return True
            ev_meta = item.evidence_meta
            if isinstance(ev_meta, dict) and ev_meta.get("owner_global_id") in candidate_olds:
                return True
        return False

    def _record_emitted_merge_key_unlocked(
        self, candidate_olds: set[str], resolved_dst: str
    ) -> None:
        for src, dst in list(self._emitted_merge_keys):
            if dst in candidate_olds:
                self._emitted_merge_keys.pop((src, dst), None)
                if src != resolved_dst:
                    self._emitted_merge_keys[(src, resolved_dst)] = None
        for old_gid in candidate_olds:
            if old_gid != resolved_dst:
                key = (old_gid, resolved_dst)
                self._emitted_merge_keys[key] = None
                self._emitted_merge_keys.move_to_end(key)
        while len(self._emitted_merge_keys) > self._max_aliases:
            self._emitted_merge_keys.popitem(last=False)

    def _push_recent_alert_unlocked(self, payload: dict[str, Any]) -> None:
        alert_id = payload.get("alert_id")
        if alert_id is not None:
            filtered = [entry for entry in self._recent_alerts if entry[1].get("alert_id") != alert_id]
            if len(filtered) != len(self._recent_alerts):
                self._recent_alerts.clear()
                self._recent_alerts.extend(filtered)
        self._ws_seq += 1
        self._recent_alerts.append((self._ws_seq, payload))

    def _push_recent_merge_unlocked(self, event: GlobalIDMergedEvent) -> None:
        self._ws_seq += 1
        self._recent_merges.append((self._ws_seq, event))

    def _rebind_recent_alerts_unlocked(self, old_set: set[str], target_gid: str) -> None:
        if not old_set:
            return
        rebound_payloads: list[dict[str, Any]] = []
        for _, payload in self._recent_alerts:
            changed = False
            updated_payload = dict(payload)
            if updated_payload.get("global_id") in old_set:
                updated_payload["global_id"] = target_gid
                changed = True
            ev_meta = updated_payload.get("evidence_meta")
            if isinstance(ev_meta, dict) and ev_meta.get("owner_global_id") in old_set:
                new_meta = dict(ev_meta)
                new_meta["owner_global_id"] = target_gid
                updated_payload["evidence_meta"] = new_meta
                changed = True
            if changed:
                rebound_payloads.append(updated_payload)
        for updated_payload in rebound_payloads:
            self._push_recent_alert_unlocked(updated_payload)

        if self._pending_tier2_alerts:
            updated_pending: deque[AlertItem] = deque(maxlen=self._pending_tier2_alerts.maxlen)
            for item in self._pending_tier2_alerts:
                new_gid = target_gid if item.global_id in old_set else item.global_id
                ev_meta = item.evidence_meta
                if isinstance(ev_meta, dict) and ev_meta.get("owner_global_id") in old_set:
                    new_meta = dict(ev_meta)
                    new_meta["owner_global_id"] = target_gid
                    item = item.model_copy(update={"global_id": new_gid, "evidence_meta": new_meta})
                elif new_gid != item.global_id:
                    item = item.model_copy(update={"global_id": new_gid})
                updated_pending.append(item)
            self._pending_tier2_alerts = updated_pending

    def resolve_global_id(self, global_id: str) -> str:
        """Resolve any merged/rebound global_id through the alias chain."""
        with self._lock:
            return self._resolve_alias_unlocked(global_id)

    def set_tier2_wake_callback(self, callback: Callable[[], None] | None) -> None:
        """Register or clear a non-blocking wake callback for Tier-2 DecisionVerifier."""
        with self._lock:
            self._tier2_wake_cb = callback

    def set_cloud_callbacks(
        self,
        *,
        on_alert: Callable[[AlertItem], None] | None = None,
        on_track_closed: Callable[[dict[str, Any]], None] | None = None,
        on_track_merged: Callable[[dict[str, Any]], None] | None = None,
        on_topology: Callable[[TopologyResponse], None] | None = None,
    ) -> None:
        """Register or clear lock-free event-driven CloudSyncBridge callbacks."""
        with self._lock:
            self._on_cloud_alert = on_alert
            self._on_cloud_track_closed = on_track_closed
            self._on_cloud_track_merged = on_track_merged
            self._on_cloud_topology = on_topology

    def consume_pending_tier2_alerts(self) -> list[AlertItem]:
        """Drain and return newly emitted CONFIRMED alerts awaiting Tier-2 verification."""
        with self._lock:
            out = list(self._pending_tier2_alerts)
            self._pending_tier2_alerts.clear()
            return out

    def find_tracklet_ref_for_global_id(
        self, global_id: str, cam_id: str | None = None
    ) -> tuple[str, int, int | None] | None:
        """Look up ``(cam_id, local_id, latest_frame_id)`` for an active/recent tracklet of ``global_id``."""
        with self._lock:
            resolved_gid = self._resolve_alias_unlocked(global_id)
            active_matches = [
                rec for rec in self.active_tracks.values() if rec.global_id == resolved_gid
            ]
            if active_matches:
                if cam_id is not None:
                    same_cam = [r for r in active_matches if r.cam_id == cam_id]
                    if same_cam:
                        active_matches = same_cam
                best = max(active_matches, key=lambda r: (r.last_seen_ms, r.received_ms))
                return (best.cam_id, best.local_id, best.latest_frame_id)

            local_matches = [
                lrec
                for lrec in self._local_tracklets.values()
                if lrec.global_id == resolved_gid
            ]
            if local_matches:
                if cam_id is not None:
                    same_cam_local = [r for r in local_matches if r.cam_id == cam_id]
                    if same_cam_local:
                        local_matches = same_cam_local
                best_l = max(local_matches, key=lambda r: (r.end_ts_ms, r.received_ms))
                return (best_l.cam_id, best_l.local_id, None)
            return None

    def _resolve_point_and_space(
        self,
        cam_id: str,
        coord_space: CoordSpace,
        foot_xy: list[float],
        world_xy: list[float] | None,
    ) -> tuple[list[float] | None, CoordSpace, tuple[float, float] | None]:
        """Resolve 2D point and coordinate space without mixing pixel coords into world trails."""
        if world_xy is not None:
            wx, wy = float(world_xy[0]), float(world_xy[1])
            return [wx, wy], "world", (wx, wy)
        if coord_space == "world":
            # Edge attempted projection and point was OOB: never mix pixel foot_xy into world trail.
            return None, "world", None
        if self._topology is not None and self._topology.has_homography(cam_id):
            projected = self._topology.project_foot_to_world(
                cam_id, (float(foot_xy[0]), float(foot_xy[1]))
            )
            if projected is None:
                return None, "world", None
            wx, wy = float(projected[0]), float(projected[1])
            return [wx, wy], "world", (wx, wy)
        return [float(foot_xy[0]), float(foot_xy[1])], "pixel", None

    def _sorted_local_tracklets_unlocked(
        self, grec: GlobalTrackRecord
    ) -> list[LocalTrackletRecord]:
        return sorted(
            (
                self._local_tracklets[uid]
                for uid in grec.local_uids
                if uid in self._local_tracklets
            ),
            key=lambda r: (r.start_ts_ms, r.end_ts_ms, r.cam_id, r.local_id),
        )

    def _refresh_global_record_unlocked(self, grec: GlobalTrackRecord) -> None:
        lrecs = self._sorted_local_tracklets_unlocked(grec)
        if not lrecs:
            return
        grec.first_seen_ms = min(r.start_ts_ms for r in lrecs)
        grec.last_seen_ms = max(r.end_ts_ms for r in lrecs)
        grec.received_ms = max(r.received_ms for r in lrecs)
        latest = max(lrecs, key=lambda r: (r.end_ts_ms, r.received_ms, r.cam_id, r.local_id))
        grec.cls_name = latest.cls_name
        grec.status = "active" if any(r.status == "active" for r in lrecs) else "closed"

    def _attach_local_to_global_unlocked(
        self, local_rec: LocalTrackletRecord, target_gid: str
    ) -> None:
        old_gid = local_rec.global_id
        if old_gid != target_gid:
            old_grec = self._global_tracks.get(old_gid)
            if old_grec is not None:
                if local_rec.tracklet_instance_uid in old_grec.local_uids:
                    old_grec.local_uids.remove(local_rec.tracklet_instance_uid)
                if not old_grec.local_uids:
                    del self._global_tracks[old_gid]
                else:
                    self._refresh_global_record_unlocked(old_grec)
            local_rec.global_id = target_gid

        grec = self._global_tracks.get(target_gid)
        if grec is None:
            self._global_tracks[target_gid] = GlobalTrackRecord(
                global_id=target_gid,
                cls_name=local_rec.cls_name,
                status=local_rec.status,
                first_seen_ms=local_rec.start_ts_ms,
                last_seen_ms=local_rec.end_ts_ms,
                received_ms=local_rec.received_ms,
                local_uids=[local_rec.tracklet_instance_uid],
            )
        else:
            if local_rec.tracklet_instance_uid not in grec.local_uids:
                grec.local_uids.append(local_rec.tracklet_instance_uid)
            self._refresh_global_record_unlocked(grec)

    def _snapshot_global_merge_meta_unlocked(self, resolved_gid: str) -> dict[str, Any]:
        grec = self._global_tracks.get(resolved_gid)
        if grec is None:
            return {}
        view = self._build_closed_view_unlocked(grec)
        return {
            "cls_name": view.cls_name,
            "last_cam_id": view.cam_id,
            "cam_history": list(view.cam_history),
            "world_path": [list(pt) for pt in view.world_path],
        }

    def _snapshot_track_closed_meta_unlocked(
        self,
        *,
        uid: str | None,
        gid: str | None,
        cam_id: str,
        default_start_ms: int,
        default_end_ms: int,
    ) -> dict[str, Any]:
        local_rec = self._local_tracklets.get(uid) if uid is not None else None
        grec = self._global_tracks.get(gid) if gid is not None else None
        cam_history: list[str] = [cam_id]
        world_path: list[list[float]] = []
        coord_space: CoordSpace = local_rec.coord_space if local_rec is not None else "pixel"
        if grec is not None and grec.local_uids:
            view = self._build_closed_view_unlocked(grec)
            if view.cam_history:
                cam_history = list(view.cam_history)
            world_path = [list(pt) for pt in view.world_path]
            coord_space = view.coord_space
        elif local_rec is not None:
            world_path = [
                list(pt)
                for _, pt in sorted(local_rec.timed_points, key=lambda item: item[0])[-MAX_TRAIL_POINTS:]
            ]
        return {
            "cls_name": local_rec.cls_name if local_rec is not None else "unknown",
            "start_ts_ms": local_rec.start_ts_ms if local_rec is not None else int(default_start_ms),
            "end_ts_ms": local_rec.end_ts_ms if local_rec is not None else int(default_end_ms),
            "best_quality_score": local_rec.best_quality_score if local_rec is not None else 0.0,
            "cam_history": cam_history,
            "world_path": world_path,
            "coord_space": coord_space,
        }

    @staticmethod
    def _build_track_closed_payload(
        *,
        summary: ClosedTrackletSummary | None,
        uid: str | None,
        gid: str | None,
        cam_id: str,
        local_id: int,
        meta: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        tracklet_uid = summary.tracklet_instance_uid if summary is not None else uid
        resolved_gid = (
            summary.global_id
            if summary is not None and summary.global_id is not None
            else gid
        )
        if not tracklet_uid or not resolved_gid:
            return None
        return {
            "tracklet_uid": tracklet_uid,
            "global_id": resolved_gid,
            "cam_id": summary.cam_id if summary is not None else cam_id,
            "local_id": summary.local_id if summary is not None else local_id,
            "cls_name": (
                summary.cls_name
                if summary is not None
                else str(meta.get("cls_name") or "unknown")
            ),
            "start_ts_ms": (
                summary.start_ts_ms
                if summary is not None
                else int(meta["start_ts_ms"])
            ),
            "end_ts_ms": (
                summary.end_ts_ms
                if summary is not None
                else int(meta["end_ts_ms"])
            ),
            "best_quality_score": (
                summary.best_quality_score
                if summary is not None
                else float(meta.get("best_quality_score", 0.0))
            ),
            "pooled_embedding": summary.pooled_embedding if summary is not None else None,
            "status": "closed",
            "cam_history": list(meta.get("cam_history") or [cam_id]),
            "world_path": list(meta.get("world_path") or []),
            "coord_space": meta.get("coord_space", "pixel"),
        }

    def _sync_resolved_alerts_off_lock(self, ts_ms: int) -> None:
        """Drain RuleEngine resolved alerts and update DB/WS buffer outside TrackStore._lock."""
        if self._rule_engine is None:
            return
        resolved_ids = self._rule_engine.consume_resolved_alerts()
        if not resolved_ids:
            return
        db_items: dict[str, AlertItem] = {}
        if self._db is not None:
            for alert_id in resolved_ids:
                self._db.mark_alert_resolved(alert_id, ts_ms)
                fetched = self._db.get_alert(alert_id)
                if fetched is not None:
                    db_items[alert_id] = fetched
        resolved_cloud_items: list[AlertItem] = []
        cloud_alert_cb: Callable[[AlertItem], None] | None = None
        with self._lock:
            cloud_alert_cb = self._on_cloud_alert
            by_id = {
                payload.get("alert_id"): dict(payload)
                for _, payload in self._recent_alerts
                if payload.get("alert_id") is not None
            }
            for alert_id in resolved_ids:
                payload = by_id.get(alert_id)
                if payload is not None and payload.get("state") == "CONFIRMED":
                    payload["state"] = "RESOLVED"
                    self._push_recent_alert_unlocked(payload)
                    if cloud_alert_cb is not None:
                        db_item = db_items.get(alert_id)
                        resolved_cloud_items.append(
                            db_item if db_item is not None else AlertItem.model_validate(payload)
                        )
                elif payload is None:
                    db_item = db_items.get(alert_id)
                    if db_item is not None and db_item.state == "RESOLVED":
                        self._push_recent_alert_unlocked(db_item.model_dump(mode="json"))
                        if cloud_alert_cb is not None:
                            resolved_cloud_items.append(db_item)
        if cloud_alert_cb is not None:
            for item in resolved_cloud_items:
                cloud_alert_cb(item)

    def _handle_emitted_alerts_off_lock(self, alerts: list[AlertRecord]) -> list[AlertItem]:
        """Persist confirmed alerts to DB, append to WS ring buffer, and trigger callbacks."""
        if not alerts:
            return []
        raw_items: list[AlertItem] = []
        for rec in alerts:
            if self._db is not None:
                item = self._db.insert_alert(rec)
                rec.global_id = item.global_id
                if "owner_global_id" in item.evidence_meta:
                    rec.evidence_meta["owner_global_id"] = item.evidence_meta["owner_global_id"]
            else:
                item = _alert_record_to_item(rec)
            raw_items.append(item)

        resolved_items: list[AlertItem] = []
        wake_cb: Callable[[], None] | None = None
        cloud_alert_cb: Callable[[AlertItem], None] | None = None
        with self._lock:
            for rec, item in zip(alerts, raw_items, strict=True):
                resolved_gid = self._resolve_alias_unlocked(item.global_id)
                updated_meta = dict(item.evidence_meta)
                raw_owner = updated_meta.get("owner_global_id")
                meta_changed = False
                if isinstance(raw_owner, str) and raw_owner:
                    resolved_owner = self._resolve_alias_unlocked(raw_owner)
                    if resolved_owner != raw_owner:
                        updated_meta["owner_global_id"] = resolved_owner
                        rec.evidence_meta["owner_global_id"] = resolved_owner
                        meta_changed = True
                if resolved_gid != item.global_id or meta_changed:
                    item = item.model_copy(
                        update={"global_id": resolved_gid, "evidence_meta": updated_meta}
                    )
                rec.global_id = item.global_id
                resolved_items.append(item)
                self._push_recent_alert_unlocked(item.model_dump(mode="json"))
                if item.state == "CONFIRMED":
                    self._pending_tier2_alerts.append(item)
            wake_cb = self._tier2_wake_cb
            cloud_alert_cb = self._on_cloud_alert

        if self._on_alerts is not None:
            self._on_alerts(alerts)
        if wake_cb is not None and resolved_items:
            wake_cb()
        if cloud_alert_cb is not None:
            for item in resolved_items:
                cloud_alert_cb(item)
        return resolved_items

    def _persist_track_snapshots_off_lock(
        self,
        global_rows: Sequence[dict[str, Any]],
        local_rows: Sequence[dict[str, Any]],
    ) -> None:
        """Upsert captured global/local track snapshots into WarmDatabase outside _lock."""
        if self._db is None:
            return
        for grow in global_rows:
            self._db.upsert_global_track(grow)
        for lrow in local_rows:
            self._db.upsert_local_tracklet(lrow)

    def apply_update(self, ev: TrackletUpdateEvent) -> None:
        """Insert or update active tracklets, dropping updates blocked by closed tombstones."""
        if not ev.objects:
            if self._rule_engine is not None:
                self._rule_engine.tick_camera(ev.cam_id, ev.ts_ms)
                self._sync_resolved_alerts_off_lock(ev.ts_ms)
            return

        pending_updates: list[
            tuple[
                tuple[str, int],
                object,
                list[float] | None,
                CoordSpace,
                tuple[float, float] | None,
                int,
            ]
        ] = []

        with self._lock:
            now_ms = self._clock_ms()
            for obj in ev.objects:
                key = (ev.cam_id, obj.local_id)
                tombstone_end = self.closed_tombstones.get(key)
                if tombstone_end is not None:
                    if ev.ts_ms <= tombstone_end:
                        continue
                    del self.closed_tombstones[key]
                    self._tombstone_recorded_ms.pop(key, None)

                rec = self.active_tracks.get(key)
                if rec is not None and ev.ts_ms < rec.last_seen_ms:
                    continue

                point, coord_space, world_xy_tuple = self._resolve_point_and_space(
                    ev.cam_id, ev.coord_space, obj.foot_xy, obj.world_xy
                )
                pending_updates.append((key, obj, point, coord_space, world_xy_tuple, now_ms))

        if not pending_updates:
            if self._rule_engine is not None:
                self._rule_engine.tick_camera(ev.cam_id, ev.ts_ms)
                self._sync_resolved_alerts_off_lock(ev.ts_ms)
            return

        assoc_snapshots: dict[tuple[str, int], tuple[str | None, str | None]] = {}
        if self._associator is not None:
            for key, obj, _, _, world_xy_tuple, now_ms in pending_updates:
                self._associator.observe_tracklet_state(
                    ev.cam_id,
                    obj.local_id,  # type: ignore[attr-defined]
                    obj.cls_id,  # type: ignore[attr-defined]
                    obj.cls_name,  # type: ignore[attr-defined]
                    ev.ts_ms,
                    world_xy_tuple,
                    obj.is_occluded,  # type: ignore[attr-defined]
                    received_ms=now_ms,
                    frame_id=ev.frame_id,
                )
                summary = self._associator.snapshot_tracklet_summary(ev.cam_id, obj.local_id)  # type: ignore[attr-defined]
                if summary is not None:
                    assoc_snapshots[key] = (summary.tracklet_instance_uid, summary.global_id)

        observations: list[RuleObservation] = []
        global_rows_map: dict[str, dict[str, Any]] = {}
        local_rows: list[dict[str, Any]] = []

        with self._lock:
            for key, obj, point, coord_space, world_xy_tuple, now_ms in pending_updates:
                tombstone_end = self.closed_tombstones.get(key)
                if tombstone_end is not None and ev.ts_ms <= tombstone_end:
                    continue

                assoc_uid, assoc_gid = assoc_snapshots.get(key, (None, None))
                raw_gid = (
                    self.local_to_global.get(key)
                    or assoc_gid
                    or f"{ev.cam_id}:{obj.local_id}"  # type: ignore[attr-defined]
                )
                gid = self._resolve_alias_unlocked(raw_gid)
                self.local_to_global[key] = gid

                uid = self._active_instance_uid.get(key) or assoc_uid
                if uid is None:
                    uid = self._next_uid_unlocked(key)
                else:
                    self._active_instance_uid[key] = uid

                rec = self.active_tracks.get(key)
                if rec is None:
                    trail: deque[list[float]] = deque(maxlen=MAX_TRAIL_POINTS)
                    timed_trail: deque[tuple[int, list[float]]] = deque(maxlen=MAX_TRAIL_POINTS)
                    if point is not None:
                        trail.append(point)
                        timed_trail.append((ev.ts_ms, point))
                    self.active_tracks[key] = CentralTrackRecord(
                        global_id=gid,
                        cam_id=ev.cam_id,
                        local_id=obj.local_id,  # type: ignore[attr-defined]
                        cls_id=obj.cls_id,  # type: ignore[attr-defined]
                        cls_name=obj.cls_name,  # type: ignore[attr-defined]
                        status="active",
                        cam_history=[ev.cam_id],
                        trail=trail,
                        coord_space=coord_space,
                        last_seen_ms=ev.ts_ms,
                        received_ms=now_ms,
                        timed_trail=timed_trail,
                        latest_frame_id=int(ev.frame_id) if ev.frame_id is not None else None,
                    )
                else:
                    if ev.ts_ms < rec.last_seen_ms:
                        continue
                    rec.global_id = gid
                    rec.cls_id = obj.cls_id  # type: ignore[attr-defined]
                    rec.cls_name = obj.cls_name  # type: ignore[attr-defined]
                    rec.coord_space = coord_space
                    if ev.frame_id is not None and (
                        rec.latest_frame_id is None or ev.ts_ms >= rec.last_seen_ms
                    ):
                        rec.latest_frame_id = int(ev.frame_id)
                    rec.last_seen_ms = ev.ts_ms
                    rec.received_ms = now_ms
                    if not rec.cam_history or rec.cam_history[-1] != ev.cam_id:
                        rec.cam_history.append(ev.cam_id)
                    if point is not None:
                        rec.trail.append(point)
                        rec.timed_trail.append((ev.ts_ms, point))

                local_rec = self._local_tracklets.get(uid)
                if local_rec is None:
                    local_rec = LocalTrackletRecord(
                        tracklet_instance_uid=uid,
                        cam_id=ev.cam_id,
                        local_id=obj.local_id,  # type: ignore[attr-defined]
                        global_id=gid,
                        cls_id=obj.cls_id,  # type: ignore[attr-defined]
                        cls_name=obj.cls_name,  # type: ignore[attr-defined]
                        start_ts_ms=ev.ts_ms,
                        end_ts_ms=ev.ts_ms,
                        received_ms=now_ms,
                        status="active",
                        coord_space=coord_space,
                    )
                    self._local_tracklets[uid] = local_rec
                else:
                    local_rec.cls_id = obj.cls_id  # type: ignore[attr-defined]
                    local_rec.cls_name = obj.cls_name  # type: ignore[attr-defined]
                    local_rec.start_ts_ms = min(local_rec.start_ts_ms, ev.ts_ms)
                    local_rec.end_ts_ms = max(local_rec.end_ts_ms, ev.ts_ms)
                    local_rec.received_ms = max(local_rec.received_ms, now_ms)
                    local_rec.status = "active"
                    local_rec.coord_space = coord_space
                if point is not None:
                    local_rec.append_point(ev.ts_ms, point, avoid_dup_ts=True)

                self._attach_local_to_global_unlocked(local_rec, gid)

                if self._rule_engine is not None:
                    raw_foot = obj.foot_xy  # type: ignore[attr-defined]
                    raw_bbox = obj.bbox_xywh  # type: ignore[attr-defined]
                    active_rec = self.active_tracks[key]
                    observations.append(
                        RuleObservation(
                            global_id=gid,
                            cam_id=ev.cam_id,
                            local_id=obj.local_id,  # type: ignore[attr-defined]
                            cls_name=obj.cls_name,  # type: ignore[attr-defined]
                            ts_ms=ev.ts_ms,
                            foot_xy=(float(raw_foot[0]), float(raw_foot[1])),
                            world_xy=world_xy_tuple,
                            coord_space=coord_space,
                            bbox_xywh=(
                                float(raw_bbox[0]),
                                float(raw_bbox[1]),
                                float(raw_bbox[2]),
                                float(raw_bbox[3]),
                            ),
                            is_occluded=bool(obj.is_occluded),  # type: ignore[attr-defined]
                            frame_id=active_rec.latest_frame_id,
                        )
                    )
                if self._db is not None:
                    grec = self._global_tracks.get(gid)
                    if grec is not None:
                        global_rows_map[gid] = _snapshot_global_row(grec, ev.cam_id)
                    local_rows.append(_snapshot_local_row(local_rec))

        self._persist_track_snapshots_off_lock(list(global_rows_map.values()), local_rows)
        if self._rule_engine is not None:
            if observations:
                emitted = self._rule_engine.process_observations(ev.cam_id, ev.ts_ms, observations)
                self._sync_resolved_alerts_off_lock(ev.ts_ms)
                self._handle_emitted_alerts_off_lock(emitted)
            else:
                self._rule_engine.tick_camera(ev.cam_id, ev.ts_ms)
                self._sync_resolved_alerts_off_lock(ev.ts_ms)

    def apply_keyframe(
        self,
        ev: TrackletKeyframeEvent,
        *,
        recv_ts_ms: int | None = None,
    ) -> str:
        """Associate/update a quality-gated keyframe without holding TrackStore._lock across I/O."""
        emb = ev.get_embedding()
        key = (ev.cam_id, ev.local_id)
        world_xy_tuple = (
            (float(ev.world_xy[0]), float(ev.world_xy[1])) if ev.world_xy is not None else None
        )

        with self._lock:
            now_ms = recv_ts_ms if recv_ts_ms is not None else self._clock_ms()
            tombstone_end = self.closed_tombstones.get(key)
            if tombstone_end is not None:
                if ev.ts_ms <= tombstone_end:
                    return self._resolve_alias_unlocked(
                        self._last_closed_global_id.get(key, f"{ev.cam_id}:{ev.local_id}")
                    )
                del self.closed_tombstones[key]
                self._tombstone_recorded_ms.pop(key, None)

            rec = self.active_tracks.get(key)
            cls_id = rec.cls_id if rec is not None else None
            prev_gid = self.local_to_global.get(key)
            pre_rec_snapshot = (
                (
                    rec.cls_id,
                    rec.cls_name,
                    list(rec.cam_history),
                    deque(rec.trail, maxlen=MAX_TRAIL_POINTS),
                    rec.coord_space,
                    rec.last_seen_ms,
                    rec.received_ms,
                    deque(rec.timed_trail, maxlen=MAX_TRAIL_POINTS),
                    rec.latest_frame_id,
                )
                if rec is not None
                else None
            )

        uid: str | None = None
        if self._associator is not None:
            prior_summary = self._associator.snapshot_tracklet_summary(ev.cam_id, ev.local_id)
            is_occ = (
                bool(prior_summary.is_occluded) if prior_summary is not None else False
            ) or (ev.occlusion_iou > 0.3)
            assigned_gid = self._associator.process_keyframe(
                cam_id=ev.cam_id,
                local_id=ev.local_id,
                cls_name=ev.cls_name,
                ts_ms=ev.ts_ms,
                embedding=emb,
                quality_score=ev.quality_score,
                is_occluded=is_occ,
                world_xy=world_xy_tuple,
                cls_id=cls_id,
                received_ms=now_ms,
                frame_id=ev.frame_id,
            )
            summary = self._associator.snapshot_tracklet_summary(ev.cam_id, ev.local_id)
            if summary is not None:
                uid = summary.tracklet_instance_uid
        else:
            assigned_gid = prev_gid or f"{ev.cam_id}:{ev.local_id}"

        old_gids_to_rebind: list[str] = []
        global_row: dict[str, Any] | None = None
        local_row: dict[str, Any] | None = None
        cloud_merge_cb: Callable[[dict[str, Any]], None] | None = None
        rebind_merge_meta: dict[str, Any] = {}

        with self._lock:
            tombstone_end = self.closed_tombstones.get(key)
            if tombstone_end is not None and ev.ts_ms <= tombstone_end:
                return self._resolve_alias_unlocked(
                    self._last_closed_global_id.get(key, assigned_gid)
                )

            assigned_gid = self._resolve_alias_unlocked(assigned_gid)
            curr_gid = self.local_to_global.get(key)
            for cand_old in (prev_gid, curr_gid):
                if cand_old is None:
                    continue
                resolved_cand = self._resolve_alias_unlocked(cand_old)
                if resolved_cand != assigned_gid:
                    if cand_old not in old_gids_to_rebind:
                        old_gids_to_rebind.append(cand_old)
                    if resolved_cand not in old_gids_to_rebind:
                        old_gids_to_rebind.append(resolved_cand)

            if old_gids_to_rebind:
                for cand_old in old_gids_to_rebind:
                    self._record_alias_unlocked(cand_old, assigned_gid, now_ms)
                self._rebind_recent_alerts_unlocked(set(old_gids_to_rebind), assigned_gid)

            self.local_to_global[key] = assigned_gid
            if uid is None:
                uid = self._active_instance_uid.get(key) or self._next_uid_unlocked(key)
            else:
                self._active_instance_uid[key] = uid

            rec = self.active_tracks.get(key)
            if rec is None and pre_rec_snapshot is not None:
                (
                    snap_cls_id,
                    snap_cls_name,
                    snap_cam_history,
                    snap_trail,
                    snap_coord_space,
                    snap_last_seen_ms,
                    snap_received_ms,
                    snap_timed_trail,
                    snap_latest_frame_id,
                ) = pre_rec_snapshot
                latest_frame_id = snap_latest_frame_id
                if ev.frame_id is not None and (
                    latest_frame_id is None or ev.ts_ms >= snap_last_seen_ms
                ):
                    latest_frame_id = int(ev.frame_id)
                rec = CentralTrackRecord(
                    global_id=assigned_gid,
                    cam_id=ev.cam_id,
                    local_id=ev.local_id,
                    cls_id=snap_cls_id,
                    cls_name=ev.cls_name or snap_cls_name,
                    status="active",
                    cam_history=snap_cam_history,
                    trail=snap_trail,
                    coord_space=snap_coord_space,
                    last_seen_ms=max(snap_last_seen_ms, ev.ts_ms),
                    received_ms=max(snap_received_ms, now_ms),
                    timed_trail=snap_timed_trail,
                    latest_frame_id=latest_frame_id,
                )
                if world_xy_tuple is not None:
                    wpt = [world_xy_tuple[0], world_xy_tuple[1]]
                    if rec.coord_space != "world":
                        rec.coord_space = "world"
                        rec.trail.clear()
                        rec.timed_trail.clear()
                    rec.trail.append(wpt)
                    rec.timed_trail.append((ev.ts_ms, list(wpt)))
                self.active_tracks[key] = rec
            elif rec is not None:
                rec.global_id = assigned_gid
                rec.received_ms = max(rec.received_ms, now_ms)
                if ev.frame_id is not None and (
                    rec.latest_frame_id is None or ev.ts_ms >= rec.last_seen_ms
                ):
                    rec.latest_frame_id = int(ev.frame_id)
                rec.last_seen_ms = max(rec.last_seen_ms, ev.ts_ms)
                if ev.cls_name:
                    rec.cls_name = ev.cls_name

            local_rec = self._local_tracklets.get(uid)
            if local_rec is None:
                local_rec = LocalTrackletRecord(
                    tracklet_instance_uid=uid,
                    cam_id=ev.cam_id,
                    local_id=ev.local_id,
                    global_id=assigned_gid,
                    cls_id=cls_id,
                    cls_name=ev.cls_name,
                    start_ts_ms=ev.ts_ms,
                    end_ts_ms=ev.ts_ms,
                    received_ms=now_ms,
                    keyframe_count=1,
                    best_quality_score=float(ev.quality_score),
                    status="active",
                    coord_space="world" if world_xy_tuple is not None else "pixel",
                )
                self._local_tracklets[uid] = local_rec
            else:
                local_rec.keyframe_count += 1
                local_rec.best_quality_score = max(
                    local_rec.best_quality_score, float(ev.quality_score)
                )
                local_rec.start_ts_ms = min(local_rec.start_ts_ms, ev.ts_ms)
                local_rec.end_ts_ms = max(local_rec.end_ts_ms, ev.ts_ms)
                local_rec.received_ms = max(local_rec.received_ms, now_ms)
                local_rec.status = "active"
                if world_xy_tuple is not None and local_rec.coord_space != "world":
                    local_rec.coord_space = "world"

            if world_xy_tuple is not None:
                local_rec.append_point(
                    ev.ts_ms, [world_xy_tuple[0], world_xy_tuple[1]], avoid_dup_ts=True
                )

            self._attach_local_to_global_unlocked(local_rec, assigned_gid)
            rebind_specs = [
                (old_gid, old_gid in self._global_tracks) for old_gid in old_gids_to_rebind
            ]
            cloud_merge_cb = self._on_cloud_track_merged
            if rebind_specs and cloud_merge_cb is not None:
                rebind_merge_meta = self._snapshot_global_merge_meta_unlocked(assigned_gid)
            if self._db is not None:
                grec = self._global_tracks.get(assigned_gid)
                if grec is not None:
                    global_row = _snapshot_global_row(grec, ev.cam_id)
                local_row = _snapshot_local_row(local_rec)

        for old_gid, keep_old in rebind_specs:
            if self._rule_engine is not None:
                self._rule_engine.rebind_global_id(old_gid, assigned_gid, ts_ms=ev.ts_ms)
            if self._db is not None and global_row is not None:
                self._db.merge_global_track(
                    old_gid,
                    global_row,
                    tracklet_uids=[uid] if (keep_old and uid is not None) else None,
                )

        if self._db is not None:
            if not old_gids_to_rebind and global_row is not None:
                self._db.upsert_global_track(global_row)
            if local_row is not None:
                self._db.upsert_local_tracklet(local_row)

        if cloud_merge_cb is not None and rebind_specs:
            for old_gid, keep_old in rebind_specs:
                merge_payload: dict[str, Any] = {
                    "schema_version": "1.0",
                    "event_type": "global_id.merged",
                    "source_global_id": old_gid,
                    "target_global_id": assigned_gid,
                    "confidence": 1.0,
                    "ts_ms": ev.ts_ms,
                    **rebind_merge_meta,
                }
                if keep_old and uid is not None:
                    merge_payload["tracklet_uids"] = [uid]
                cloud_merge_cb(merge_payload)

        if self._associator is not None and getattr(self._associator, "_ambiguous_candidates", None):
            with self._lock:
                wake_cb = self._tier2_wake_cb
            if wake_cb is not None:
                wake_cb()

        return assigned_gid

    def apply_closed(self, ev: TrackletClosedEvent) -> None:
        """Close active tracklet, record tombstone, and notify associator/rules/DB outside _lock."""
        gid: str | None = None
        uid: str | None = None
        global_row: dict[str, Any] | None = None
        local_row: dict[str, Any] | None = None
        cloud_closed_cb: Callable[[dict[str, Any]], None] | None = None
        closed_meta: dict[str, Any] = {}

        with self._lock:
            key = (ev.cam_id, ev.local_id)
            rec = self.active_tracks.get(key)
            if rec is not None:
                if rec.last_seen_ms > ev.end_ts_ms:
                    return
                del self.active_tracks[key]

            now_ms = self._clock_ms()
            prev_end = self.closed_tombstones.get(key)
            self.closed_tombstones[key] = (
                ev.end_ts_ms if prev_end is None else max(prev_end, ev.end_ts_ms)
            )
            self._tombstone_recorded_ms[key] = now_ms
            if key in self._instance_gen:
                self._instance_gen_last_ms[key] = now_ms

            gid = self.local_to_global.pop(key, None)
            if gid is not None:
                gid = self._resolve_alias_unlocked(gid)
                self._last_closed_global_id[key] = gid
            else:
                raw_closed_gid = self._last_closed_global_id.get(key)
                gid = self._resolve_alias_unlocked(raw_closed_gid) if raw_closed_gid is not None else None
            uid = self._active_instance_uid.pop(key, None)
            if uid is not None:
                local_rec = self._local_tracklets.get(uid)
                if local_rec is not None:
                    local_rec.status = "closed"
                    local_rec.start_ts_ms = min(local_rec.start_ts_ms, ev.start_ts_ms)
                    local_rec.end_ts_ms = max(local_rec.end_ts_ms, ev.end_ts_ms)
                    local_rec.received_ms = now_ms
                    grec = self._global_tracks.get(local_rec.global_id)
                    if grec is not None:
                        self._refresh_global_record_unlocked(grec)
                        if self._db is not None:
                            global_row = _snapshot_global_row(grec, ev.cam_id)
                    if self._db is not None:
                        local_row = _snapshot_local_row(local_rec)

            cloud_closed_cb = self._on_cloud_track_closed
            if cloud_closed_cb is not None:
                closed_meta = self._snapshot_track_closed_meta_unlocked(
                    uid=uid,
                    gid=gid,
                    cam_id=ev.cam_id,
                    default_start_ms=ev.start_ts_ms,
                    default_end_ms=ev.end_ts_ms,
                )

        closed_summary: ClosedTrackletSummary | None = None
        if self._associator is not None:
            closed_summary = self._associator.mark_closed(
                ev.cam_id, ev.local_id, end_ts_ms=ev.end_ts_ms, expected_uid=uid
            )

        self._persist_track_snapshots_off_lock(
            [global_row] if global_row is not None else [],
            [local_row] if local_row is not None else [],
        )
        if self._rule_engine is not None:
            self._rule_engine.on_track_closed(
                ev.cam_id, ev.local_id, global_id=gid, ts_ms=ev.end_ts_ms
            )
            self._sync_resolved_alerts_off_lock(ev.end_ts_ms)

        if cloud_closed_cb is not None:
            payload = self._build_track_closed_payload(
                summary=closed_summary,
                uid=uid,
                gid=gid,
                cam_id=ev.cam_id,
                local_id=ev.local_id,
                meta=closed_meta,
            )
            if payload is not None:
                cloud_closed_cb(payload)

    def record_heartbeat(
        self,
        ev: EdgeHeartbeatEvent,
        recv_ts_ms: int | None = None,
    ) -> int:
        """Record latest edge worker heartbeat and return absolute clock skew in ms."""
        with self._lock:
            recv_ms = recv_ts_ms if recv_ts_ms is not None else self._clock_ms()
            skew_ms = abs(recv_ms - ev.ts_ms)
            self.last_heartbeat_by_edge[ev.edge_node_id] = ev
            self.last_heartbeat_skew_ms[ev.edge_node_id] = skew_ms
            return skew_ms

    def evict_expired(self) -> int:
        """Evict expired active tracks, tombstones, closed global records, and associator entries."""
        closed_tracks: list[tuple[str, int, str, int, str | None, dict[str, Any]]] = []
        global_rows_map: dict[str, dict[str, Any]] = {}
        local_rows: list[dict[str, Any]] = []
        cloud_closed_cb: Callable[[dict[str, Any]], None] | None = None

        with self._lock:
            now_ms = self._clock_ms()
            cloud_closed_cb = self._on_cloud_track_closed
            expired_tracks = [
                key
                for key, rec in self.active_tracks.items()
                if now_ms - rec.received_ms > self._track_ttl_ms
            ]
            for key in expired_tracks:
                rec = self.active_tracks.pop(key)
                self.local_to_global.pop(key, None)
                uid = self._active_instance_uid.pop(key, None)
                if uid is not None and uid in self._local_tracklets:
                    lrec = self._local_tracklets[uid]
                    lrec.status = "closed"
                    grec = self._global_tracks.get(lrec.global_id)
                    if grec is not None:
                        self._refresh_global_record_unlocked(grec)
                        if self._db is not None:
                            global_rows_map[grec.global_id] = _snapshot_global_row(grec, key[0])
                    if self._db is not None:
                        local_rows.append(_snapshot_local_row(lrec))
                closed_meta = (
                    self._snapshot_track_closed_meta_unlocked(
                        uid=uid,
                        gid=rec.global_id,
                        cam_id=key[0],
                        default_start_ms=rec.last_seen_ms,
                        default_end_ms=rec.last_seen_ms,
                    )
                    if cloud_closed_cb is not None
                    else {}
                )
                closed_tracks.append(
                    (key[0], key[1], rec.global_id, rec.last_seen_ms, uid, closed_meta)
                )

            expired_tombstones = [
                key
                for key, rec_ms in self._tombstone_recorded_ms.items()
                if now_ms - rec_ms > self._track_ttl_ms
            ]
            for key in expired_tombstones:
                self.closed_tombstones.pop(key, None)
                self._tombstone_recorded_ms.pop(key, None)
                self._last_closed_global_id.pop(key, None)

            active_gids = {rec.global_id for rec in self.active_tracks.values()}
            expired_gids = [
                gid
                for gid, grec in self._global_tracks.items()
                if gid not in active_gids
                and (not grec.local_uids or now_ms - grec.received_ms > self._track_ttl_ms)
            ]
            for gid in expired_gids:
                grec = self._global_tracks.pop(gid)
                for uid in grec.local_uids:
                    lrec = self._local_tracklets.pop(uid, None)
                    if lrec is not None:
                        lkey = (lrec.cam_id, lrec.local_id)
                        if self._active_instance_uid.get(lkey) == uid:
                            self._active_instance_uid.pop(lkey, None)
                            self.local_to_global.pop(lkey, None)

            # Prune expired/overflow rebound aliases
            alias_ttl_ms = max(self._track_ttl_ms * 10, 600_000)
            for old_gid in [
                k
                for k, (tgt_gid, alias_ts) in self._rebound_aliases.items()
                if (tgt_gid not in self._global_tracks and now_ms - alias_ts > self._track_ttl_ms)
                or (now_ms - alias_ts > alias_ttl_ms)
            ]:
                self._rebound_aliases.pop(old_gid, None)
            while len(self._rebound_aliases) > self._max_aliases:
                self._rebound_aliases.popitem(last=False)

            # Prune expired/overflow _instance_gen ONLY for idle keys (not active/tombstoned/live)
            live_local_keys = {(r.cam_id, r.local_id) for r in self._local_tracklets.values()}
            protected_gen_keys = (
                set(self.active_tracks.keys())
                | set(self.closed_tombstones.keys())
                | set(self._active_instance_uid.keys())
                | live_local_keys
            )
            gen_ttl_ms = max(self._track_ttl_ms, self._gen_cooldown_ms)
            for gkey in [
                k
                for k in self._instance_gen
                if k not in protected_gen_keys
                and (now_ms - self._instance_gen_last_ms.get(k, now_ms) > gen_ttl_ms)
            ]:
                self._instance_gen.pop(gkey, None)
                self._instance_gen_last_ms.pop(gkey, None)

            if len(self._instance_gen) > self._max_instance_gen:
                for gkey in list(self._instance_gen.keys()):
                    if len(self._instance_gen) <= self._max_instance_gen:
                        break
                    if gkey not in protected_gen_keys:
                        self._instance_gen.pop(gkey, None)
                        self._instance_gen_last_ms.pop(gkey, None)

        closed_summaries: list[ClosedTrackletSummary | None] = []
        if self._associator is not None:
            for cam_id, local_id, _, last_seen_ms, uid, _ in closed_tracks:
                closed_summaries.append(
                    self._associator.mark_closed(
                        cam_id, local_id, end_ts_ms=last_seen_ms, expected_uid=uid
                    )
                )
            self._associator.evict_expired_by_received(now_ms, self._track_ttl_ms)
        else:
            closed_summaries = [None] * len(closed_tracks)

        self._persist_track_snapshots_off_lock(list(global_rows_map.values()), local_rows)
        if self._rule_engine is not None and closed_tracks:
            for cam_id, local_id, gid, last_seen_ms, _, _ in closed_tracks:
                self._rule_engine.on_track_closed(
                    cam_id, local_id, global_id=gid, ts_ms=last_seen_ms
                )
            self._sync_resolved_alerts_off_lock(now_ms)

        if cloud_closed_cb is not None and closed_tracks:
            for (cam_id, local_id, gid, _, uid, closed_meta), summary in zip(
                closed_tracks, closed_summaries, strict=True
            ):
                payload = self._build_track_closed_payload(
                    summary=summary,
                    uid=uid,
                    gid=gid,
                    cam_id=cam_id,
                    local_id=local_id,
                    meta=closed_meta,
                )
                if payload is not None:
                    cloud_closed_cb(payload)

        return len(expired_tracks)

    def _aggregate_active_groups_unlocked(self) -> list[_AggregatedView]:
        grouped: dict[str, list[CentralTrackRecord]] = {}
        for rec in self.active_tracks.values():
            grouped.setdefault(rec.global_id, []).append(rec)

        views: list[_AggregatedView] = []
        for gid in sorted(grouped):
            recs = grouped[gid]
            latest_rec = max(
                recs, key=lambda r: (r.last_seen_ms, r.received_ms, r.cam_id, r.local_id)
            )

            grec = self._global_tracks.get(gid)
            if grec is not None and grec.local_uids:
                lrecs = self._sorted_local_tracklets_unlocked(grec)
                cam_history = _dedup_consecutive([r.cam_id for r in lrecs]) if lrecs else []
            else:
                cam_history = []
            if not cam_history:
                ordered_recs = sorted(
                    recs, key=lambda r: (r.last_seen_ms, r.received_ms, r.cam_id, r.local_id)
                )
                cam_history = _dedup_consecutive([c for r in ordered_recs for c in r.cam_history])

            if len(recs) == 1:
                world_path = [list(pt) for pt in latest_rec.trail]
            else:
                merged_pts: list[tuple[int, str, list[float]]] = []
                for rec in recs:
                    if rec.coord_space != latest_rec.coord_space:
                        continue
                    for ts_pt, pt in rec.timed_trail:
                        merged_pts.append((ts_pt, rec.cam_id, list(pt)))
                merged_pts.sort(key=lambda item: (item[0], item[1]))
                world_path = [pt for _, _, pt in merged_pts[-MAX_TRAIL_POINTS:]]

            views.append(
                _AggregatedView(
                    global_id=gid,
                    cls_name=latest_rec.cls_name,
                    cam_id=latest_rec.cam_id,
                    status=latest_rec.status,
                    cam_history=cam_history,
                    world_path=world_path,
                    coord_space=latest_rec.coord_space,
                    last_seen_ms=latest_rec.last_seen_ms,
                )
            )
        return views

    def _build_closed_view_unlocked(self, grec: GlobalTrackRecord) -> _AggregatedView:
        lrecs = self._sorted_local_tracklets_unlocked(grec)
        latest = (
            max(lrecs, key=lambda r: (r.end_ts_ms, r.received_ms, r.cam_id, r.local_id))
            if lrecs
            else None
        )
        coord_space: CoordSpace = latest.coord_space if latest is not None else "pixel"
        cam_history = _dedup_consecutive([r.cam_id for r in lrecs])
        merged_pts: list[tuple[int, str, list[float]]] = []
        for lrec in lrecs:
            if lrec.coord_space != coord_space:
                continue
            for ts_pt, pt in lrec.timed_points:
                merged_pts.append((ts_pt, lrec.cam_id, list(pt)))
        merged_pts.sort(key=lambda item: (item[0], item[1]))
        world_path = [pt for _, _, pt in merged_pts[-MAX_TRAIL_POINTS:]]
        return _AggregatedView(
            global_id=grec.global_id,
            cls_name=grec.cls_name,
            cam_id=latest.cam_id if latest is not None else "",
            status=grec.status,
            cam_history=cam_history,
            world_path=world_path,
            coord_space=coord_space,
            last_seen_ms=grec.last_seen_ms,
        )

    def query_tracks(
        self,
        status: str = "active",
        cls: str | None = None,
        since_ms: int | None = None,
    ) -> list[GlobalTrackItem]:
        """Query global tracks matching status, class, and timestamp filters."""
        if status not in ("active", "closed", "all"):
            raise AppError(
                ErrorCode.CV_API_001,
                f"Unsupported status filter {status!r}; expected 'active', 'closed', or 'all'",
                details={"status": status},
            )

        with self._lock:
            now_ms = self._clock_ms()
            views: list[_AggregatedView] = []
            if status in ("active", "all"):
                views.extend(self._aggregate_active_groups_unlocked())
            if status in ("closed", "all"):
                active_gids = {v.global_id for v in views}
                for gid in sorted(self._global_tracks):
                    if gid in active_gids:
                        continue
                    grec = self._global_tracks[gid]
                    if grec.status != "closed":
                        continue
                    if now_ms - grec.received_ms > self._track_ttl_ms:
                        continue
                    views.append(self._build_closed_view_unlocked(grec))
                views.sort(key=lambda v: v.global_id)

            items: list[GlobalTrackItem] = []
            for view in views:
                if cls is not None and view.cls_name != cls:
                    continue
                if since_ms is not None and view.last_seen_ms < since_ms:
                    continue
                items.append(
                    GlobalTrackItem(
                        global_id=view.global_id,
                        cls_name=view.cls_name,
                        status=view.status,
                        cam_history=view.cam_history,
                        world_path=view.world_path,
                        coord_space=view.coord_space,
                        last_seen_ms=view.last_seen_ms,
                    )
                )
            return items

    def get_global_track_detail(self, global_id: str) -> GlobalTrackDetailResponse:
        """Return detailed cross-camera journey for ``global_id`` or raise CV_API_002."""
        with self._lock:
            now_ms = self._clock_ms()
            resolved_gid = self._resolve_alias_unlocked(global_id)
            grec = self._global_tracks.get(resolved_gid)
            if grec is None:
                raise AppError(
                    ErrorCode.CV_API_002,
                    f"Global track {global_id!r} not found",
                    details={"global_id": global_id},
                )
            active_gids = {rec.global_id for rec in self.active_tracks.values()}
            if (
                resolved_gid not in active_gids
                and grec.status == "closed"
                and now_ms - grec.received_ms > self._track_ttl_ms
            ):
                raise AppError(
                    ErrorCode.CV_API_002,
                    f"Global track {global_id!r} has expired",
                    details={"global_id": global_id},
                )

            lrecs = self._sorted_local_tracklets_unlocked(grec)
            if not lrecs:
                raise AppError(
                    ErrorCode.CV_API_002,
                    f"Global track {global_id!r} not found",
                    details={"global_id": global_id},
                )

            latest = max(lrecs, key=lambda r: (r.end_ts_ms, r.received_ms, r.cam_id, r.local_id))
            coord_space: CoordSpace = latest.coord_space
            cam_history = _dedup_consecutive([r.cam_id for r in lrecs])

            merged_pts: list[tuple[int, str, list[float]]] = []
            local_summaries: list[LocalTrackletSummary] = []
            for lrec in lrecs:
                sorted_local_pts = sorted(lrec.timed_points, key=lambda item: item[0])
                local_summaries.append(
                    LocalTrackletSummary(
                        tracklet_instance_uid=lrec.tracklet_instance_uid,
                        cam_id=lrec.cam_id,
                        local_id=lrec.local_id,
                        cls_id=lrec.cls_id,
                        cls_name=lrec.cls_name,
                        start_ts_ms=lrec.start_ts_ms,
                        end_ts_ms=lrec.end_ts_ms,
                        keyframe_count=lrec.keyframe_count,
                        best_quality_score=lrec.best_quality_score,
                        status=lrec.status,
                        world_path=[list(pt) for _, pt in sorted_local_pts[-MAX_TRAIL_POINTS:]],
                        coord_space=lrec.coord_space,
                    )
                )
                if lrec.coord_space == coord_space:
                    for ts_pt, pt in sorted_local_pts:
                        merged_pts.append((ts_pt, lrec.cam_id, list(pt)))

            merged_pts.sort(key=lambda item: (item[0], item[1]))
            world_path = [pt for _, _, pt in merged_pts[-_MAX_DETAIL_POINTS:]]
            return GlobalTrackDetailResponse(
                global_id=grec.global_id,
                cls_name=latest.cls_name,
                status=grec.status,
                cam_history=cam_history,
                world_path=world_path,
                coord_space=coord_space,
                first_seen_ms=min(r.start_ts_ms for r in lrecs),
                last_seen_ms=max(r.end_ts_ms for r in lrecs),
                local_tracklets=local_summaries,
            )

    def search_reid(self, req: ReIDSearchRequest) -> ReIDSearchResponse:
        """Query the vector gallery by embedding similarity outside TrackStore._lock."""
        if self._associator is None:
            raise AppError(
                ErrorCode.CV_MTMC_002,
                "MTMC vector gallery is not enabled",
            )
        if not self._associator.gallery_healthy:
            raise AppError(
                ErrorCode.CV_MTMC_002,
                "Vector gallery is currently unavailable",
            )

        query_vec = req.get_embedding()
        cls_names = [req.cls_name] if req.cls_name is not None else None
        try:
            hits = self._associator.search_by_embedding(
                query_vec,
                top_k=req.top_k,
                cls_names=cls_names,
                cam_ids=req.cam_ids,
                since_ms=req.since_ms,
                until_ms=req.until_ms,
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MTMC_002,
                f"Vector gallery search failed: {exc}",
            ) from exc

        if not self._associator.gallery_healthy:
            raise AppError(
                ErrorCode.CV_MTMC_002,
                "Vector gallery search degraded",
            )

        with self._lock:
            result_hits: list[ReIDSearchHit] = []
            for hit in hits:
                grec = self._global_tracks.get(hit.global_id)
                if grec is not None and grec.local_uids:
                    lrecs = self._sorted_local_tracklets_unlocked(grec)
                    cam_history = _dedup_consecutive([r.cam_id for r in lrecs]) or [hit.cam_id]
                else:
                    cam_history = [hit.cam_id]
                result_hits.append(
                    ReIDSearchHit(
                        global_id=hit.global_id,
                        cam_id=hit.cam_id,
                        local_id=hit.local_id,
                        cls_name=hit.cls_name,
                        score=hit.score,
                        start_ts_ms=hit.start_ts_ms,
                        end_ts_ms=hit.end_ts_ms,
                        cam_history=cam_history,
                    )
                )
            return ReIDSearchResponse(hits=result_hits)

    def set_camera_rois(
        self, cam_id: str, rois: Sequence[ZoneROI | ZoneROISchema]
    ) -> list[ZoneROISchema]:
        """Validate, apply to RuleEngine, and persist ROIs for cam_id outside TrackStore._lock."""
        if self._rule_engine is None:
            raise AppError(ErrorCode.CV_API_004, "Rule engine is disabled")
        if self._topology is not None and cam_id not in self._topology.cameras:
            raise AppError(
                ErrorCode.CV_API_002,
                f"Camera {cam_id!r} not found in topology",
                details={"cam_id": cam_id},
            )

        validated = self._rule_engine.set_camera_rois(cam_id, rois)
        schemas = [_zone_roi_to_schema(z) for z in validated]
        if self._db is not None:
            h_3x3: list[list[float]] | None = None
            if self._topology is not None and cam_id in self._topology.cameras:
                calib = self._topology.cameras[cam_id]
                if calib.homography_3x3 is not None:
                    h_3x3 = calib.homography_3x3.tolist()
            self._db.upsert_camera_rois(cam_id, schemas, homography_3x3=h_3x3)
        with self._lock:
            cloud_topo_cb = self._on_cloud_topology
        if cloud_topo_cb is not None:
            cloud_topo_cb(self.get_topology_response())
        return schemas

    def list_alerts(
        self,
        *,
        rule_type: AlertRuleType | None = None,
        state: AlertState | None = None,
        cam_id: str | None = None,
        global_id: str | None = None,
        since_ms: int | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> tuple[list[AlertItem], int]:
        """Query persisted alerts from WarmDatabase or fall back to recent RAM alerts."""
        if self._db is not None:
            return self._db.list_alerts(
                rule_type=rule_type,
                state=state,
                cam_id=cam_id,
                global_id=global_id,
                since_ms=since_ms,
                limit=limit,
                offset=offset,
            )

        with self._lock:
            resolved_filter_gid = (
                self._resolve_alias_unlocked(global_id) if global_id is not None else None
            )
            items = [AlertItem.model_validate(payload) for _, payload in self._recent_alerts]
        filtered: list[AlertItem] = []
        for item in reversed(items):
            if rule_type is not None and item.rule_type != rule_type:
                continue
            if state is not None and item.state != state:
                continue
            if cam_id is not None and item.cam_id != cam_id:
                continue
            if resolved_filter_gid is not None and item.global_id != resolved_filter_gid:
                continue
            if since_ms is not None and item.confirmed_ts_ms < since_ms:
                continue
            filtered.append(item)
        return (filtered[offset : offset + limit], len(filtered))

    def patch_alert(
        self,
        alert_id: str,
        action: AlertAction,
        note: str | None = None,
        ts_ms: int | None = None,
    ) -> tuple[AlertItem, AlertState]:
        """Update an alert's operator state in WarmDatabase and sync WS ring buffer."""
        if self._db is None:
            raise AppError(ErrorCode.CV_API_004, "Alert database is not configured")
        new_state: AlertState = "ACKED" if action == "ack" else "FALSE_POSITIVE"
        result = self._db.patch_alert(alert_id, new_state, note=note, ts_ms=ts_ms)
        if result is None:
            raise AppError(
                ErrorCode.CV_API_002,
                f"Alert {alert_id!r} not found",
                details={"alert_id": alert_id},
            )
        updated_item, prev_state = result
        with self._lock:
            self._push_recent_alert_unlocked(updated_item.model_dump(mode="json"))
            cloud_alert_cb = self._on_cloud_alert
        if cloud_alert_cb is not None:
            cloud_alert_cb(updated_item)
        return (updated_item, prev_state)

    def evaluate_abandoned_candidates(
        self,
        cam_id: str,
        ts_ms: int,
        candidates: Sequence[Any],
    ) -> list[AlertItem]:
        """Evaluate DualRateMOD static foreground candidates outside TrackStore._lock."""
        if self._rule_engine is None:
            raise AppError(ErrorCode.CV_API_004, "Rule engine is disabled")
        if self._topology is not None and cam_id not in self._topology.cameras:
            raise AppError(
                ErrorCode.CV_API_002,
                f"Camera {cam_id!r} not found in topology",
                details={"cam_id": cam_id},
            )

        emitted = self._rule_engine.evaluate_abandoned_candidates(
            cam_id, ts_ms, candidates, topology=self._topology
        )
        self._sync_resolved_alerts_off_lock(ts_ms)
        return self._handle_emitted_alerts_off_lock(emitted)

    def _check_merge_st_allowed(
        self,
        source_gid: str,
        target_gid: str,
        st_graph: SpatioTemporalGraph,
    ) -> bool:
        """Re-check spatio-temporal feasibility between source and target summaries off Store._lock."""
        if self._associator is None:
            return True
        with self._associator._lock:
            r_src = self._associator._resolve_alias_unlocked(source_gid)
            r_dst = self._associator._resolve_alias_unlocked(target_gid)
            if r_src == r_dst:
                return True
            src_uids = set(self._associator._global_to_instances.get(r_src, ()))
            dst_uids = set(self._associator._global_to_instances.get(r_dst, ()))
            src_sums = [
                self._associator._instances[u].to_summary()
                for u in src_uids
                if u in self._associator._instances
            ]
            dst_sums = [
                self._associator._instances[u].to_summary()
                for u in dst_uids
                if u in self._associator._instances
            ]
            skew_slack = self._associator.config.clock_skew_slack_ms
            use_cross_cam_st = bool(
                st_graph.use_cross_cam_st and self._associator.config.use_cross_cam_st
            )
            allow_same_cam_relink = bool(
                st_graph.allow_same_cam_relink or self._associator.config.allow_same_cam_relink
            )

        if not src_sums or not dst_sums:
            return False

        for u_sum in src_sums:
            for v_sum in dst_sums:
                st_res = st_graph.check_pair(
                    u_sum,
                    v_sum,
                    clock_skew_slack_ms=skew_slack,
                    use_cross_cam_st=use_cross_cam_st,
                )
                if (
                    not st_res.allowed
                    and allow_same_cam_relink
                    and st_res.reason == "same_cam_exceeds_gap"
                    and st_res.dt_ms is not None
                    and st_res.dt_ms <= st_graph.same_cam_max_gap_ms
                ):
                    continue
                if not st_res.allowed:
                    return False
        return True

    def apply_retroactive_merge(
        self,
        source_global_id: str,
        target_global_id: str,
        confidence: float = 1.0,
        ts_ms: int | None = None,
        st_graph: SpatioTemporalGraph | None = None,
    ) -> GlobalIDMergedEvent | None:
        """Atomically merge source_global_id -> target_global_id using strict lock ordering."""
        if not source_global_id or not target_global_id:
            return None
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise TypeError(f"confidence must be a finite float in [0.0, 1.0], got {confidence!r}")
        conf_val = float(confidence)
        if not math.isfinite(conf_val) or not (0.0 <= conf_val <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {confidence!r}")

        merge_event: GlobalIDMergedEvent | None = None
        merge_payload: dict[str, Any] | None = None
        cloud_merge_cb: Callable[[dict[str, Any]], None] | None = None

        with self._merge_lock:
            if st_graph is not None and not self._check_merge_st_allowed(
                source_global_id, target_global_id, st_graph
            ):
                return None

            if self._associator is not None:
                self._associator.merge_global_ids_off_hot_path(source_global_id, target_global_id)

            global_row: dict[str, Any] | None = None
            merge_meta: dict[str, Any] = {}
            with self._lock:
                now_ms = int(ts_ms) if ts_ms is not None else self._clock_ms()
                resolved_src = self._resolve_alias_unlocked(source_global_id)
                resolved_dst = self._resolve_alias_unlocked(target_global_id)
                if source_global_id == resolved_dst:
                    return None

                candidate_olds = {source_global_id, resolved_src} - {resolved_dst}
                if (
                    (source_global_id, resolved_dst) in self._emitted_merge_keys
                    and not self._has_remaining_refs_unlocked(candidate_olds)
                ):
                    return None

                for old_gid in candidate_olds:
                    self._record_alias_unlocked(old_gid, resolved_dst, now_ms)

                for rec in self.active_tracks.values():
                    if rec.global_id in candidate_olds:
                        rec.global_id = resolved_dst

                for key, gid in list(self.local_to_global.items()):
                    if gid in candidate_olds:
                        self.local_to_global[key] = resolved_dst

                for key, gid in list(self._last_closed_global_id.items()):
                    if gid in candidate_olds:
                        self._last_closed_global_id[key] = resolved_dst

                for old_gid in candidate_olds:
                    src_grec = self._global_tracks.get(old_gid)
                    if src_grec is not None:
                        for uid in list(src_grec.local_uids):
                            lrec = self._local_tracklets.get(uid)
                            if lrec is not None:
                                self._attach_local_to_global_unlocked(lrec, resolved_dst)

                for lrec in list(self._local_tracklets.values()):
                    if lrec.global_id in candidate_olds:
                        self._attach_local_to_global_unlocked(lrec, resolved_dst)

                for old_gid in candidate_olds:
                    rem_src = self._global_tracks.get(old_gid)
                    if rem_src is not None and not rem_src.local_uids:
                        del self._global_tracks[old_gid]

                self._rebind_recent_alerts_unlocked(candidate_olds, resolved_dst)

                event_src = resolved_src if resolved_src != resolved_dst else source_global_id
                merge_event = GlobalIDMergedEvent(
                    source_global_id=event_src,
                    target_global_id=resolved_dst,
                    confidence=conf_val,
                    ts_ms=now_ms,
                )
                self._push_recent_merge_unlocked(merge_event)
                self._record_emitted_merge_key_unlocked(candidate_olds, resolved_dst)
                cloud_merge_cb = self._on_cloud_track_merged
                if cloud_merge_cb is not None:
                    merge_meta = self._snapshot_global_merge_meta_unlocked(resolved_dst)

                if self._db is not None:
                    dst_grec = self._global_tracks.get(resolved_dst)
                    if dst_grec is not None:
                        lrecs = self._sorted_local_tracklets_unlocked(dst_grec)
                        last_cam_id = lrecs[-1].cam_id if lrecs else ""
                        global_row = _snapshot_global_row(dst_grec, last_cam_id)

            ordered_olds = [event_src, *(g for g in sorted(candidate_olds) if g != event_src)]
            if self._rule_engine is not None:
                for old_gid in ordered_olds:
                    self._rule_engine.rebind_global_id(old_gid, resolved_dst)

            if self._db is not None:
                if global_row is None:
                    db_dst_row = self._db.get_global_track(resolved_dst)
                    if db_dst_row is not None:
                        global_row = db_dst_row
                    else:
                        db_src_row = None
                        for old_gid in ordered_olds:
                            db_src_row = self._db.get_global_track(old_gid)
                            if db_src_row is not None:
                                break
                        global_row = {
                            "global_id": resolved_dst,
                            "cls_name": db_src_row["cls_name"] if db_src_row else "unknown",
                            "first_seen_ms": db_src_row["first_seen_ms"] if db_src_row else now_ms,
                            "last_seen_ms": (
                                max(db_src_row["last_seen_ms"], now_ms)
                                if db_src_row
                                else now_ms
                            ),
                            "last_cam_id": db_src_row["last_cam_id"] if db_src_row else "",
                            "attributes": db_src_row["attributes"] if db_src_row else {},
                            "status": db_src_row["status"] if db_src_row else "closed",
                        }
                for old_gid in ordered_olds:
                    self._db.merge_global_track(old_gid, global_row)

            if cloud_merge_cb is not None:
                merge_payload = {
                    "schema_version": "1.0",
                    "event_type": "global_id.merged",
                    "source_global_id": merge_event.source_global_id,
                    "target_global_id": merge_event.target_global_id,
                    "confidence": merge_event.confidence,
                    "ts_ms": merge_event.ts_ms,
                    **merge_meta,
                }

        if cloud_merge_cb is not None and merge_payload is not None:
            cloud_merge_cb(merge_payload)
        return merge_event

    def apply_tier2_alert_verdict(
        self,
        alert_id: str,
        *,
        suppressed: bool,
        verdict_meta: Mapping[str, Any],
        ts_ms: int | None = None,
    ) -> AlertItem | None:
        """Apply Tier-2 verification verdict to DB (off-lock) and recent WS alerts (under _lock)."""
        verdict_dict = dict(verdict_meta)
        if ts_ms is not None and "checked_ts_ms" not in verdict_dict:
            verdict_dict["checked_ts_ms"] = int(ts_ms)

        db_item: AlertItem | None = None
        if self._db is not None:
            db_item = self._db.apply_tier2_alert_verdict(
                alert_id, suppressed, verdict_dict, ts_ms=ts_ms
            )

        result_item: AlertItem | None = None
        cloud_alert_cb: Callable[[AlertItem], None] | None = None
        with self._lock:
            cloud_alert_cb = self._on_cloud_alert
            if db_item is not None:
                resolved_gid = self._resolve_alias_unlocked(db_item.global_id)
                updated_meta = dict(db_item.evidence_meta)
                raw_owner = updated_meta.get("owner_global_id")
                meta_changed = False
                if isinstance(raw_owner, str) and raw_owner:
                    resolved_owner = self._resolve_alias_unlocked(raw_owner)
                    if resolved_owner != raw_owner:
                        updated_meta["owner_global_id"] = resolved_owner
                        meta_changed = True
                if resolved_gid != db_item.global_id or meta_changed:
                    db_item = db_item.model_copy(
                        update={"global_id": resolved_gid, "evidence_meta": updated_meta}
                    )
                self._push_recent_alert_unlocked(db_item.model_dump(mode="json"))
                result_item = db_item
            else:
                for _, payload in reversed(self._recent_alerts):
                    if payload.get("alert_id") == alert_id:
                        updated = dict(payload)
                        raw_gid = updated.get("global_id")
                        if isinstance(raw_gid, str) and raw_gid:
                            updated["global_id"] = self._resolve_alias_unlocked(raw_gid)
                        ev_meta = dict(updated.get("evidence_meta") or {})
                        raw_owner = ev_meta.get("owner_global_id")
                        if isinstance(raw_owner, str) and raw_owner:
                            ev_meta["owner_global_id"] = self._resolve_alias_unlocked(raw_owner)
                        ev_meta["tier2_verdict"] = verdict_dict
                        updated["evidence_meta"] = ev_meta
                        if suppressed and updated.get("state") == "CONFIRMED":
                            updated["state"] = "FALSE_POSITIVE"
                        self._push_recent_alert_unlocked(updated)
                        result_item = AlertItem.model_validate(updated)
                        break

        if result_item is not None and cloud_alert_cb is not None:
            cloud_alert_cb(result_item)
        return result_item

    def latest_alert_seq(self) -> int:
        """Return the latest monotonic WS sequence number (shared across alerts and merges)."""
        with self._lock:
            return self._ws_seq

    def list_recent_merges(self, since_seq: int = 0) -> list[GlobalIDMergedEvent]:
        """Return GlobalIDMergedEvent items strictly after since_seq."""
        with self._lock:
            return [ev.model_copy() for seq, ev in self._recent_merges if seq > since_seq]

    def get_topology_response(self) -> TopologyResponse:
        """Return configured topology schema merged with ROIs, or empty if unconfigured."""
        roi_map: dict[str, list[ZoneROISchema]] = {}
        if self._rule_engine is not None:
            for cid, zones in self._rule_engine.get_all_rois().items():
                roi_map[cid] = [_zone_roi_to_schema(z) for z in zones]
        elif self._db is not None:
            roi_map = self._db.load_all_camera_rois()

        if self._topology is None:
            if not roi_map:
                return TopologyResponse(cameras=[], overlap_pairs=[], transition_edges=[])
            cameras_only = [
                TopologyCameraItem(cam_id=cid, rois=roi_map[cid])
                for cid in sorted(roi_map)
            ]
            return TopologyResponse(cameras=cameras_only, overlap_pairs=[], transition_edges=[])

        all_cam_ids = sorted(set(self._topology.cameras.keys()) | set(roi_map.keys()))
        cameras_out: list[TopologyCameraItem] = []
        for cid in all_cam_ids:
            calib = self._topology.cameras.get(cid)
            if calib is not None:
                cameras_out.append(
                    TopologyCameraItem(
                        cam_id=calib.cam_id,
                        homography_3x3=(
                            calib.homography_3x3.tolist()
                            if calib.homography_3x3 is not None
                            else None
                        ),
                        ground_z0=calib.ground_z0,
                        cam_origin_xyz=(
                            list(calib.cam_origin_xyz)
                            if calib.cam_origin_xyz is not None
                            else None
                        ),
                        rois=roi_map.get(cid, []),
                    )
                )
            else:
                cameras_out.append(TopologyCameraItem(cam_id=cid, rois=roi_map.get(cid, [])))

        canonical_pairs = sorted(
            {
                (u, v) if u <= v else (v, u)
                for u, v in self._topology.overlap_pairs
            }
        )
        overlaps_out = [[u, v] for u, v in canonical_pairs]
        edges_out = [
            TopologyEdgeItem(
                from_cam=edge.from_cam,
                to_cam=edge.to_cam,
                t_min_ms=edge.t_min_ms,
                t_max_ms=edge.t_max_ms,
                mu_ms=edge.mu_ms,
                sigma_ms=edge.sigma_ms,
                distance_m=edge.distance_m,
            )
            for _, edge in sorted(self._topology.transition_edges.items())
        ]
        return TopologyResponse(
            cameras=cameras_out,
            overlap_pairs=overlaps_out,
            transition_edges=edges_out,
        )

    def _build_active_map_items_unlocked(self) -> list[LiveMapTrackItem]:
        views = self._aggregate_active_groups_unlocked()
        return [
            LiveMapTrackItem(
                global_id=view.global_id,
                cls_name=view.cls_name,
                cam_id=view.cam_id,
                world_xy=list(view.world_path[-1]) if view.world_path else None,
                trail=view.world_path,
                coord_space=view.coord_space,
            )
            for view in views
        ]

    def build_ws_snapshot_with_cursor(self, since_seq: int = 0) -> tuple[LiveMapSnapshot, int]:
        """Build a 2D tactical map snapshot plus new_alerts and merged_events strictly after since_seq."""
        with self._lock:
            now_ms = self._clock_ms()
            active_items = self._build_active_map_items_unlocked()
            new_alerts = [
                dict(payload)
                for seq, payload in self._recent_alerts
                if seq > since_seq
            ]
            merged_events = [
                ev.model_copy()
                for seq, ev in self._recent_merges
                if seq > since_seq
            ]
            return (
                LiveMapSnapshot(
                    ts_ms=now_ms,
                    active_tracks=active_items,
                    new_alerts=new_alerts,
                    merged_events=merged_events,
                ),
                self._ws_seq,
            )

    def build_ws_snapshot(self) -> LiveMapSnapshot:
        """Build a real-time 2D tactical map snapshot aggregated by global_id."""
        with self._lock:
            return LiveMapSnapshot(
                ts_ms=self._clock_ms(),
                active_tracks=self._build_active_map_items_unlocked(),
                new_alerts=[],
                merged_events=[],
            )
