"""Smart City RuleEngine implementing 4 anti-false-alarm rules and YAML loader."""

from __future__ import annotations

import math
import statistics
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from analytics.geometry import (
    ZoneROI,
    _point_to_segment_distance,
    _segments_intersect,
    point_in_polygon,
    validate_zone_geometry,
)
from analytics.state_machine import (
    AlertRecord,
    FSMKey,
    GlobalDedupFSM,
    MemberKey,
    MemberProgress,
    PersistenceTracker,
    RuleEngineConfig,
    RuleObservation,
)
from common.errors import AppError, ErrorCode
from common.logging import get_logger
from common.schemas import CoordSpace, ZoneROISchema

if TYPE_CHECKING:
    from tracking.mtmc.topology import CameraTopology

_LOGGER = get_logger("analytics.rules")
_EPS = 1e-9


@dataclass(slots=True)
class _TrackletKinematics:
    cls_name: str
    last_global_id: str
    last_ts_ms: int
    world_hist: deque[tuple[int, float, float]] = field(default_factory=deque)
    pixel_hist: deque[tuple[int, float, float]] = field(default_factory=deque)
    latest_world_xy: tuple[float, float] | None = None
    latest_foot_xy: tuple[float, float] | None = None
    last_moved_ts_ms: int = 0
    anchor_move_world_xy: tuple[float, float] | None = None
    anchor_move_foot_xy: tuple[float, float] | None = None

    def record(
        self,
        ts_ms: int,
        cls_name: str,
        global_id: str,
        world_xy: tuple[float, float] | None,
        foot_xy: tuple[float, float] | None,
        max_window_ms: int,
    ) -> None:
        self.cls_name = cls_name.lower()
        self.last_global_id = global_id
        self.last_ts_ms = ts_ms
        if self.last_moved_ts_ms <= 0:
            self.last_moved_ts_ms = ts_ms
        cutoff = ts_ms - max(max_window_ms, 6000)
        if world_xy is not None and math.isfinite(world_xy[0]) and math.isfinite(world_xy[1]):
            pt_w = (float(world_xy[0]), float(world_xy[1]))
            self.latest_world_xy = pt_w
            if self.anchor_move_world_xy is None or (
                math.hypot(
                    pt_w[0] - self.anchor_move_world_xy[0],
                    pt_w[1] - self.anchor_move_world_xy[1],
                )
                > 0.8
            ):
                self.anchor_move_world_xy = pt_w
                self.last_moved_ts_ms = ts_ms
            self.world_hist.append((ts_ms, pt_w[0], pt_w[1]))
            while len(self.world_hist) > 2 and self.world_hist[0][0] < cutoff:
                self.world_hist.popleft()
        if foot_xy is not None and math.isfinite(foot_xy[0]) and math.isfinite(foot_xy[1]):
            pt_p = (float(foot_xy[0]), float(foot_xy[1]))
            self.latest_foot_xy = pt_p
            if self.anchor_move_foot_xy is None or (
                math.hypot(
                    pt_p[0] - self.anchor_move_foot_xy[0],
                    pt_p[1] - self.anchor_move_foot_xy[1],
                )
                > 15.0
            ):
                self.anchor_move_foot_xy = pt_p
                self.last_moved_ts_ms = ts_ms
            self.pixel_hist.append((ts_ms, pt_p[0], pt_p[1]))
            while len(self.pixel_hist) > 2 and self.pixel_hist[0][0] < cutoff:
                self.pixel_hist.popleft()

    def stationary_age_ms(self, ts_ms: int) -> int:
        """Elapsed time since this tracklet last moved significantly."""
        return max(0, ts_ms - self.last_moved_ts_ms)

    def speed(self, coord_space: CoordSpace, min_history_ms: int) -> float | None:
        hist = self.world_hist if coord_space == "world" else self.pixel_hist
        if len(hist) < 2:
            return None
        t_new, x_new, y_new = hist[-1]
        if t_new - hist[0][0] < min_history_ms:
            return None
        ref = hist[0]
        target_t = t_new - 2000
        for item in hist:
            if item[0] >= target_t and (t_new - item[0]) >= min_history_ms:
                ref = item
                break
        dt_ms = t_new - ref[0]
        if dt_ms < min_history_ms or dt_ms <= 0:
            return None
        return math.hypot(x_new - ref[1], y_new - ref[2]) / (dt_ms / 1000.0)


@dataclass(slots=True)
class _ParkingMemberState:
    window: deque[tuple[int, float, float]] = field(default_factory=deque)
    long_window: deque[tuple[int, float, float]] = field(default_factory=deque)
    anchor_xy: tuple[float, float] | None = None
    stationary_since_ms: int | None = None
    enter_streak: int = 0
    exit_streak: int = 0
    active: bool = False


@dataclass(slots=True)
class _PolygonIntrusionState:
    enter_streak: int = 0
    exit_streak: int = 0
    entered_since_ms: int | None = None
    active: bool = False


@dataclass(slots=True)
class _FenceLatchState:
    prev_pt: tuple[float, float] | None = None
    prev_nonzero_side: int | None = None
    latched_since_ms: int | None = None
    protected_sign: int = 0
    exit_streak: int = 0
    active: bool = False


@dataclass(slots=True)
class _LoiteringMemberState:
    last_obs_ts_ms: int | None = None
    last_in_zone_ts_ms: int | None = None
    first_entered_ts_ms: int | None = None
    was_outside: bool = False
    cumulative_dwell_ms: int = 0
    active: bool = False


@dataclass(slots=True)
class _AbandonedMemberState:
    owner_global_id: str | None = None
    owner_checked: bool = False
    separated_since_ms: int | None = None
    absent_streak: int = 0
    last_seen_ts_ms: int = 0
    active: bool = False
    coord_space: CoordSpace = "world"
    world_xy: tuple[float, float] | None = None
    foot_xy: tuple[float, float] | None = None
    required_sep: float = 3.0
    fsm_key: FSMKey | None = None


@dataclass(slots=True)
class _OwnerHistorySample:
    ts_ms: int
    global_id: str
    world_xy: tuple[float, float] | None
    foot_xy: tuple[float, float] | None


def _build_obs_evidence_meta(
    zone: ZoneROI, obs: RuleObservation, **extra: Any
) -> dict[str, Any]:
    """Build standardized AlertRecord evidence_meta preserving int local_id and optional frame_id."""
    meta: dict[str, Any] = {
        "zone_type": zone.zone_type,
        "coord_space": zone.coord_space,
        "world_xy": list(obs.world_xy) if obs.world_xy is not None else None,
        "foot_xy": list(obs.foot_xy) if obs.foot_xy is not None else None,
    }
    if isinstance(obs.local_id, int) and not isinstance(obs.local_id, bool):
        meta["local_id"] = int(obs.local_id)
    if obs.frame_id is not None and not isinstance(obs.frame_id, bool):
        meta["frame_id"] = int(obs.frame_id)
    meta.update(extra)
    return meta


def _fence_crossing_with_side(
    prev_pt: tuple[float, float],
    curr_pt: tuple[float, float],
    fence_vertices: Sequence[tuple[float, float]],
    direction: str,
) -> tuple[int, int, bool]:
    """Return (crossing_int, expected_protected_sign, curr_strictly_inside_protected)."""
    move_len = math.hypot(curr_pt[0] - prev_pt[0], curr_pt[1] - prev_pt[1])
    if move_len <= _EPS or len(fence_vertices) < 2:
        return (0, 0, False)

    for i in range(len(fence_vertices) - 1):
        a = fence_vertices[i]
        b = fence_vertices[i + 1]
        if not _segments_intersect(prev_pt, curr_pt, a, b):
            continue
        fx = b[0] - a[0]
        fy = b[1] - a[1]
        seg_len = math.hypot(fx, fy)
        mx = curr_pt[0] - prev_pt[0]
        my = curr_pt[1] - prev_pt[1]
        delta_side = fx * my - fy * mx
        if abs(delta_side) <= _EPS * max(1.0, seg_len * move_len):
            continue

        crossing_dir = "right_to_left" if delta_side > 0.0 else "left_to_right"
        crossing_int = 1 if (direction == "any" or direction == crossing_dir) else -1
        expected_sign = 1 if delta_side > 0.0 else -1
        curr_side_val = fx * (curr_pt[1] - a[1]) - fy * (curr_pt[0] - a[0])
        side_eps = _EPS * max(1.0, seg_len)
        strictly_on_protected = (curr_side_val * expected_sign) > side_eps
        return (crossing_int, expected_sign, strictly_on_protected)

    return (0, 0, False)


def _fence_point_side_sign(
    pt: tuple[float, float], fence_vertices: Sequence[tuple[float, float]]
) -> int:
    """Return signed side (+1 left, -1 right, 0 on segment) relative to nearest fence edge."""
    if len(fence_vertices) < 2:
        return 0
    best_dist = math.inf
    best_a = fence_vertices[0]
    best_b = fence_vertices[1]
    for i in range(len(fence_vertices) - 1):
        a = fence_vertices[i]
        b = fence_vertices[i + 1]
        d = _point_to_segment_distance(pt, a, b)
        if d < best_dist:
            best_dist = d
            best_a = a
            best_b = b
    fx = best_b[0] - best_a[0]
    fy = best_b[1] - best_a[1]
    seg_len = math.hypot(fx, fy)
    side_val = fx * (pt[1] - best_a[1]) - fy * (pt[0] - best_a[0])
    side_eps = _EPS * max(1.0, seg_len)
    if side_val > side_eps:
        return 1
    if side_val < -side_eps:
        return -1
    return 0


class RuleEngine:
    """Thread-safe 2-tier / 3-layer Smart City rule evaluation engine."""

    def __init__(
        self,
        config: RuleEngineConfig | None = None,
        *,
        on_storm_muted: Callable[[str], None] | None = None,
    ) -> None:
        self._config = config if config is not None else RuleEngineConfig()
        self._on_storm_muted = on_storm_muted
        self._lock = threading.RLock()

        self._camera_rois: dict[str, list[ZoneROI]] = {}
        self._persistence = PersistenceTracker(
            min_frames=self._config.min_persist_frames,
            min_ms=self._config.min_persist_ms,
        )
        self._fsms: dict[FSMKey, GlobalDedupFSM] = {}
        self._fsm_last_cam: dict[FSMKey, str] = {}
        self._fsm_confirm_ms: dict[FSMKey, int] = {}

        # Per-(cam_id, local_id) monotonic & closed guards + kinematics
        self._tracklet_last_ts: dict[tuple[str, int], int] = {}
        self._closed_ts: dict[tuple[str, int], int] = {}
        self._kinematics: dict[tuple[str, int], _TrackletKinematics] = {}

        # Per-tracklet / per-zone rule states
        self._parking_states: dict[tuple[str, int, str], _ParkingMemberState] = {}
        self._intrusion_poly_states: dict[tuple[str, int, str], _PolygonIntrusionState] = {}
        self._fence_states: dict[tuple[str, int, str], _FenceLatchState] = {}
        self._loitering_states: dict[tuple[str, int, str], _LoiteringMemberState] = {}
        self._abandoned_states: dict[tuple[str, int | str, str], _AbandonedMemberState] = {}

        # Owner tracking for AbandonedObject
        self._owner_history: dict[str, deque[_OwnerHistorySample]] = {}
        self._latest_owner_state: dict[str, dict[str, _OwnerHistorySample]] = {}

        # MTMC alias forwarding, resolved alert queue, storm mute windows
        self._rebound_aliases: dict[str, tuple[str, int]] = {}
        self._resolved_alert_ids: list[str] = []
        self._cam_alert_times: dict[str, deque[int]] = {}
        self._muted_until_ms: dict[str, int] = {}
        self._cam_last_ts: dict[str, int] = {}
        self._latest_ts_ms: int = 0

        for cam_id, rois in self._config.cameras.items():
            self.set_camera_rois(cam_id, rois)

    def set_on_storm_muted(self, callback: Callable[[str], None] | None) -> None:
        """Register or replace the callback invoked when storm auto-mute activates."""
        with self._lock:
            self._on_storm_muted = callback

    @property
    def on_storm_muted(self) -> Callable[[str], None] | None:
        """Return the currently registered storm auto-mute callback."""
        with self._lock:
            return self._on_storm_muted

    def set_camera_rois(
        self, cam_id: str, rois: Sequence[ZoneROI | ZoneROISchema]
    ) -> list[ZoneROI]:
        """Validate and atomically replace ROIs configured for a camera."""
        validated: list[ZoneROI] = []
        seen_ids: set[str] = set()
        for roi in rois:
            zone = (
                roi
                if isinstance(roi, ZoneROI)
                else ZoneROI.from_schema(roi)
            )
            validate_zone_geometry(zone)
            if zone.zone_id in seen_ids:
                raise AppError(
                    ErrorCode.CV_RULE_002,
                    f"Duplicate zone_id {zone.zone_id!r} for camera {cam_id!r}",
                    details={"cam_id": cam_id, "zone_id": zone.zone_id, "reason": "duplicate_zone_id"},
                )
            seen_ids.add(zone.zone_id)
            validated.append(
                ZoneROI(
                    zone_id=zone.zone_id,
                    zone_type=zone.zone_type,
                    coord_space=zone.coord_space,
                    vertices=list(zone.vertices),
                    target_classes=list(zone.target_classes)
                    if zone.target_classes is not None
                    else None,
                    enabled=zone.enabled,
                    params=dict(zone.params),
                )
            )

        with self._lock:
            old_zones = {z.zone_id: z for z in self._camera_rois.get(cam_id, [])}
            new_zones = {z.zone_id: z for z in validated}
            self._camera_rois[cam_id] = validated
            stale_zone_ids: set[str] = set(old_zones.keys()) - set(new_zones.keys())
            for zid, new_z in new_zones.items():
                if not new_z.enabled:
                    stale_zone_ids.add(zid)
                    continue
                old_z = old_zones.get(zid)
                if old_z is not None and (
                    old_z.zone_type != new_z.zone_type
                    or old_z.coord_space != new_z.coord_space
                    or old_z.vertices != new_z.vertices
                    or old_z.target_classes != new_z.target_classes
                    or old_z.params != new_z.params
                    or not old_z.enabled
                ):
                    stale_zone_ids.add(zid)
            if stale_zone_ids:
                self._cleanup_removed_zones(cam_id, stale_zone_ids)
            return list(validated)

    def get_camera_rois(self, cam_id: str) -> list[ZoneROI]:
        """Return a shallow copy of configured ROIs for cam_id."""
        with self._lock:
            return list(self._camera_rois.get(cam_id, []))

    def get_all_rois(self) -> dict[str, list[ZoneROI]]:
        """Return a copy of all camera -> ROI list mappings."""
        with self._lock:
            return {cam: list(rois) for cam, rois in self._camera_rois.items()}

    def consume_resolved_alerts(self) -> list[str]:
        """Drain and return alert IDs that transitioned COOLDOWN -> RESOLVED."""
        with self._lock:
            out = list(self._resolved_alert_ids)
            self._resolved_alert_ids.clear()
            return out

    def is_camera_muted(self, cam_id: str, ts_ms: int) -> bool:
        """Return True if cam_id is currently under CV_RULE_001 storm auto-mute."""
        with self._lock:
            return self._is_camera_muted_unlocked(cam_id, ts_ms)

    def rebind_global_id(
        self, old_gid: str, new_gid: str, *, ts_ms: int | None = None
    ) -> None:
        """Migrate active/pending FSMs and install stale-ID forwarding alias."""
        if not old_gid or not new_gid or old_gid == new_gid:
            return
        with self._lock:
            now_ms = self._latest_ts_ms if ts_ms is None else max(self._latest_ts_ms, int(ts_ms))
            target_gid = self._resolve_gid_unlocked(new_gid, now_ms)
            if target_gid == old_gid:
                return

            self._rebound_aliases[old_gid] = (target_gid, now_ms)
            for alias_k, (alias_v, alias_ts) in list(self._rebound_aliases.items()):
                if alias_v == old_gid:
                    self._rebound_aliases[alias_k] = (target_gid, max(alias_ts, now_ms))

            for kin in self._kinematics.values():
                if kin.last_global_id == old_gid:
                    kin.last_global_id = target_gid

            for hist in self._owner_history.values():
                for sample in hist:
                    if sample.global_id == old_gid:
                        sample.global_id = target_gid
            for owner_map in self._latest_owner_state.values():
                if old_gid in owner_map:
                    old_sample = owner_map.pop(old_gid)
                    old_sample.global_id = target_gid
                    existing_sample = owner_map.get(target_gid)
                    if existing_sample is None or old_sample.ts_ms > existing_sample.ts_ms:
                        owner_map[target_gid] = old_sample

            for ab_state in self._abandoned_states.values():
                if ab_state.owner_global_id == old_gid:
                    ab_state.owner_global_id = target_gid

            # Migrate GlobalDedupFSMs keyed by old_gid & update owner_global_id metadata
            for fsm_key in list(self._fsms.keys()):
                is_dedup, subj, rule_type, zone_key = fsm_key
                fsm = self._fsms[fsm_key]
                if fsm.global_id == old_gid:
                    fsm.global_id = target_gid
                for member in fsm.members.values():
                    if member.evidence_meta.get("owner_global_id") == old_gid:
                        member.evidence_meta["owner_global_id"] = target_gid
                if is_dedup and subj == old_gid:
                    new_key: FSMKey = (True, target_gid, rule_type, zone_key)
                    del self._fsms[fsm_key]
                    last_cam = self._fsm_last_cam.pop(fsm_key, None)
                    conf_ms = self._fsm_confirm_ms.pop(fsm_key, None)
                    target_fsm = self._fsms.get(new_key)
                    if target_fsm is not None:
                        target_fsm.merge_from(fsm)
                    else:
                        fsm.fsm_key = new_key
                        fsm.global_id = target_gid
                        self._fsms[new_key] = fsm
                        if last_cam is not None:
                            self._fsm_last_cam[new_key] = last_cam
                        if conf_ms is not None:
                            self._fsm_confirm_ms[new_key] = conf_ms

            self._prune_rebound_aliases_unlocked(now_ms)

    def on_track_closed(
        self,
        cam_id: str,
        local_id: int,
        global_id: str | None = None,
        ts_ms: int | None = None,
    ) -> None:
        """Clear per-tracklet kinematics/persistence and detach member from GlobalDedupFSMs."""
        with self._lock:
            track_key = (cam_id, local_id)
            kin = self._kinematics.pop(track_key, None)
            last_ts = self._tracklet_last_ts.pop(track_key, None)
            eff_ts = (
                int(ts_ms)
                if ts_ms is not None
                else (last_ts if last_ts is not None else self._cam_last_ts.get(cam_id, self._latest_ts_ms))
            )
            prev_closed = self._closed_ts.get(track_key, -1)
            self._closed_ts[track_key] = max(prev_closed, eff_ts)
            self._persistence.remove(cam_id, local_id)

            resolved_gid = (
                self._resolve_gid_unlocked(global_id, eff_ts)
                if global_id
                else (kin.last_global_id if kin is not None else None)
            )
            if resolved_gid is not None:
                owner_map = self._latest_owner_state.get(cam_id)
                if owner_map is not None:
                    owner_map.pop(resolved_gid, None)

            for state_map in (
                self._parking_states,
                self._intrusion_poly_states,
                self._fence_states,
                self._loitering_states,
            ):
                for key in [k for k in state_map if k[0] == cam_id and k[1] == local_id]:
                    del state_map[key]

            for key in [
                k for k in self._abandoned_states if k[0] == cam_id and k[1] == local_id
            ]:
                del self._abandoned_states[key]

            member_key: MemberKey = (cam_id, local_id)
            for fsm_key in list(self._fsms.keys()):
                fsm = self._fsms[fsm_key]
                if member_key in fsm.members:
                    del fsm.members[member_key]
                    conf_ms = self._fsm_confirm_ms.get(fsm_key, 0)
                    _, resolved_id = fsm.evaluate(
                        eff_ts,
                        conf_ms,
                        self._config.cooldown_ms,
                        is_cam_muted=self._is_camera_muted_unlocked,
                    )
                    if resolved_id is not None:
                        self._record_resolved_from_fsm_unlocked(fsm, resolved_id)
                    if fsm.state == "IDLE" and not fsm.members:
                        del self._fsms[fsm_key]
                        self._fsm_last_cam.pop(fsm_key, None)
                        self._fsm_confirm_ms.pop(fsm_key, None)

    def tick_camera(self, cam_id: str, ts_ms: int) -> None:
        """Advance absent tracklets, stale candidates, cooldowns, and TTL pruning for cam_id."""
        with self._lock:
            self._latest_ts_ms = max(self._latest_ts_ms, ts_ms)
            prev_cam_ts = self._cam_last_ts.get(cam_id)
            if prev_cam_ts is not None and ts_ms <= prev_cam_ts:
                return
            self._cam_last_ts[cam_id] = ts_ms
            self._tick_absent_tracklets_unlocked(cam_id, ts_ms, present_local_ids=set())
            self._tick_stale_abandoned_blobs_unlocked(cam_id, ts_ms, seen_keys=set())
            self._evaluate_cam_cooldowns_unlocked(cam_id, ts_ms)
            self._prune_cam_ttl_state_unlocked(cam_id, ts_ms)
            self._prune_rebound_aliases_unlocked(self._latest_ts_ms)

    def process_observations(
        self,
        cam_id: str,
        ts_ms: int,
        observations: Sequence[RuleObservation],
    ) -> list[AlertRecord]:
        """Process a frame batch of tracklet observations for cam_id and emit confirmed alerts."""
        if not observations:
            self.tick_camera(cam_id, ts_ms)
            return []

        emitted: list[AlertRecord] = []
        muted_cams_to_notify: list[str] = []

        with self._lock:
            self._latest_ts_ms = max(self._latest_ts_ms, ts_ms)
            self._cam_last_ts[cam_id] = max(self._cam_last_ts.get(cam_id, ts_ms), ts_ms)

            valid_entries: list[tuple[RuleObservation, str]] = []
            present_local_ids: set[int] = set()
            max_kin_window_ms = round(self._config.parking_displacement_window_sec * 1000.0)

            # Pass 1: monotonic + closed-ts guards, persistence, kinematics & owner history
            for obs in observations:
                track_key = (obs.cam_id, obs.local_id)
                if obs.ts_ms <= self._closed_ts.get(track_key, -1):
                    continue
                if obs.ts_ms <= self._tracklet_last_ts.get(track_key, -1):
                    continue

                self._tracklet_last_ts[track_key] = obs.ts_ms
                if obs.cam_id == cam_id:
                    present_local_ids.add(obs.local_id)

                resolved_gid = self._resolve_gid_unlocked(obs.global_id, obs.ts_ms)
                self._persistence.update(obs.cam_id, obs.local_id, obs.ts_ms)

                kin = self._kinematics.get(track_key)
                if kin is None:
                    kin = _TrackletKinematics(
                        cls_name=obs.cls_name.lower(),
                        last_global_id=resolved_gid,
                        last_ts_ms=obs.ts_ms,
                    )
                    self._kinematics[track_key] = kin
                kin.record(
                    obs.ts_ms,
                    obs.cls_name,
                    resolved_gid,
                    obs.world_xy,
                    obs.foot_xy,
                    max_kin_window_ms,
                )

                if obs.cls_name.lower() in self._owner_class_set():
                    self._record_owner_sample_unlocked(
                        obs.cam_id,
                        obs.ts_ms,
                        resolved_gid,
                        kin.latest_world_xy,
                        kin.latest_foot_xy,
                    )

                valid_entries.append((obs, resolved_gid))

            # Pass 2: evaluate all enabled ROIs per observation (ambient speeds are fresh!)
            for obs, resolved_gid in valid_entries:
                rois = self._camera_rois.get(obs.cam_id, [])
                persistent = self._persistence.is_persistent(obs.cam_id, obs.local_id, obs.ts_ms)
                cls_lower = obs.cls_name.lower()

                for zone in rois:
                    if not zone.enabled:
                        continue
                    if not self._zone_accepts_class(zone, cls_lower):
                        continue

                    if zone.zone_type == "no_parking":
                        alert = self._eval_illegal_parking_obs_unlocked(
                            obs, resolved_gid, zone, persistent
                        )
                    elif zone.zone_type == "restricted_zone":
                        alert = self._eval_restricted_zone_obs_unlocked(
                            obs, resolved_gid, zone, persistent
                        )
                    elif zone.zone_type == "virtual_fence":
                        alert = self._eval_virtual_fence_obs_unlocked(
                            obs, resolved_gid, zone, persistent
                        )
                    elif zone.zone_type == "sensitive_zone":
                        alert = self._eval_loitering_obs_unlocked(
                            obs, resolved_gid, zone, persistent
                        )
                    elif zone.zone_type == "abandon_zone":
                        alert = self._eval_abandoned_tracklet_obs_unlocked(
                            obs, resolved_gid, zone, persistent
                        )
                    else:
                        alert = None

                    if alert is not None:
                        emitted.append(alert)
                        if self._record_alert_for_storm_unlocked(alert.cam_id, alert.confirmed_ts_ms):
                            muted_cams_to_notify.append(alert.cam_id)

            self._tick_absent_tracklets_unlocked(cam_id, ts_ms, present_local_ids)
            self._tick_stale_abandoned_blobs_unlocked(cam_id, ts_ms, seen_keys=set())
            self._evaluate_cam_cooldowns_unlocked(cam_id, ts_ms)
            self._prune_cam_ttl_state_unlocked(cam_id, ts_ms)

        for muted_cam in muted_cams_to_notify:
            if self._on_storm_muted is not None:
                self._on_storm_muted(muted_cam)

        return emitted

    def evaluate_abandoned_candidates(
        self,
        cam_id: str,
        ts_ms: int,
        candidates: Sequence[Any],
        *,
        topology: CameraTopology | None = None,
    ) -> list[AlertRecord]:
        """Evaluate DualRateMOD / AbandonedCandidateItem static blobs against abandon_zones."""
        emitted: list[AlertRecord] = []
        muted_cams_to_notify: list[str] = []

        with self._lock:
            self._latest_ts_ms = max(self._latest_ts_ms, ts_ms)
            self._cam_last_ts[cam_id] = max(self._cam_last_ts.get(cam_id, ts_ms), ts_ms)

            abandon_zones = [
                z
                for z in self._camera_rois.get(cam_id, [])
                if z.enabled and z.zone_type == "abandon_zone"
            ]
            seen_member_zone_keys: set[tuple[str, str | int, str]] = set()

            for cand in candidates:
                parsed = self._parse_candidate(cam_id, cand, topology)
                if parsed is None:
                    continue
                blob_id, bbox_xyxy, foot_xy, world_xy, world_size_m = parsed
                member_id = f"blob:{blob_id}"

                for zone in abandon_zones:
                    pt = world_xy if zone.coord_space == "world" else foot_xy
                    if pt is None or not point_in_polygon(pt, zone.vertices):
                        continue

                    seen_member_zone_keys.add((cam_id, member_id, zone.zone_id))
                    required_sep = self._abandoned_required_sep(
                        zone.coord_space, bbox_xyxy, world_size_m
                    )
                    confirm_ms = self._zone_confirm_ms(
                        zone, self._config.abandoned_confirm_sec
                    )
                    cand_frame_id = getattr(cand, "frame_id", None)
                    if isinstance(cand_frame_id, bool) or not isinstance(cand_frame_id, int):
                        cand_frame_id = None
                    alert = self._eval_abandoned_item_unlocked(
                        cam_id=cam_id,
                        member_id=member_id,
                        default_global_id=f"mod:{cam_id}:{blob_id}",
                        ts_ms=ts_ms,
                        zone=zone,
                        pt=pt,
                        world_xy=world_xy,
                        foot_xy=foot_xy,
                        required_sep=required_sep,
                        confirm_ms=confirm_ms,
                        blob_id=blob_id,
                        frame_id=cand_frame_id,
                    )
                    if alert is not None:
                        emitted.append(alert)
                        if self._record_alert_for_storm_unlocked(alert.cam_id, alert.confirmed_ts_ms):
                            muted_cams_to_notify.append(alert.cam_id)

            # Advance absent MOD blob candidates on this camera
            self._tick_stale_abandoned_blobs_unlocked(
                cam_id, ts_ms, seen_keys=seen_member_zone_keys, increment_absent=True
            )
            self._evaluate_cam_cooldowns_unlocked(cam_id, ts_ms)
            self._prune_cam_ttl_state_unlocked(cam_id, ts_ms)

        for muted_cam in muted_cams_to_notify:
            if self._on_storm_muted is not None:
                self._on_storm_muted(muted_cam)

        return emitted

    # ------------------------------------------------------------------
    # Rule 1: IllegalParking
    # ------------------------------------------------------------------

    def _eval_illegal_parking_obs_unlocked(
        self,
        obs: RuleObservation,
        resolved_gid: str,
        zone: ZoneROI,
        persistent: bool,
    ) -> AlertRecord | None:
        state_key = (obs.cam_id, obs.local_id, zone.zone_id)
        st = self._parking_states.get(state_key)
        if st is None:
            st = _ParkingMemberState()
            self._parking_states[state_key] = st

        pt = obs.point_for_zone(zone)
        in_zone = pt is not None and point_in_polygon(pt, zone.vertices)

        disp_win_ms = max(
            1000,
            round(
                float(
                    zone.params.get(
                        "displacement_window_sec",
                        self._config.parking_displacement_window_sec,
                    )
                )
                * 1000.0
            ),
        )
        max_disp = (
            self._config.parking_max_displacement_m
            if zone.coord_space == "world"
            else self._config.parking_max_displacement_px
        )
        max_drift = (
            self._config.parking_max_anchor_drift_m
            if zone.coord_space == "world"
            else self._config.parking_max_anchor_drift_px
        )
        confirm_ms = self._zone_confirm_ms(zone, self._config.parking_confirm_sec)

        fsm_key = self._make_fsm_key(
            resolved_gid, obs.cam_id, obs.local_id, "ILLEGAL_PARKING", zone.zone_id
        )
        fsm = self._fsms.get(fsm_key)
        already_confirmed = fsm is not None and fsm.state == "CONFIRMED"

        reset_requested = False
        progress_ms = 0
        triggered_ts_ms: int | None = None

        if not in_zone or pt is None:
            st.enter_streak = 0
            if st.active:
                st.exit_streak += 1
                if st.exit_streak >= self._config.exit_hysteresis:
                    st.active = False
                    st.anchor_xy = None
                    st.stationary_since_ms = None
                    st.window.clear()
                    st.long_window.clear()
                    reset_requested = True
            else:
                st.anchor_xy = None
                st.stationary_since_ms = None
                st.window.clear()
                st.long_window.clear()
                reset_requested = True
        else:
            st.window.append((obs.ts_ms, pt[0], pt[1]))
            cutoff = obs.ts_ms - disp_win_ms
            while len(st.window) > 1 and st.window[0][0] < cutoff:
                st.window.popleft()

            long_win_ms = max(disp_win_ms * 4, 20_000)
            st.long_window.append((obs.ts_ms, pt[0], pt[1]))
            long_cutoff = obs.ts_ms - long_win_ms
            while len(st.long_window) > 1 and st.long_window[0][0] < long_cutoff:
                st.long_window.popleft()

            span_ms = st.window[-1][0] - st.window[0][0]
            net_disp = math.hypot(pt[0] - st.window[0][1], pt[1] - st.window[0][2])
            is_stationary = (span_ms >= int(0.8 * disp_win_ms)) and (net_disp <= max_disp)

            long_span_ms = st.long_window[-1][0] - st.long_window[0][0]
            long_net_disp = math.hypot(
                pt[0] - st.long_window[0][1], pt[1] - st.long_window[0][2]
            )
            long_creep_drifted = (long_span_ms >= int(0.8 * long_win_ms)) and (
                long_net_disp > max_disp * 1.1
            )

            anchor_drifted = long_creep_drifted
            if st.anchor_xy is not None:
                drift = math.hypot(pt[0] - st.anchor_xy[0], pt[1] - st.anchor_xy[1])
                if drift > max_drift:
                    anchor_drifted = True

            if already_confirmed and st.active and not anchor_drifted:
                # Confirmed parked car stays CONFIRMED across transient congestion
                st.exit_streak = 0
                if st.stationary_since_ms is None:
                    st.stationary_since_ms = st.window[0][0]
                triggered_ts_ms = st.stationary_since_ms
                progress_ms = max(0, obs.ts_ms - st.stationary_since_ms)
            elif already_confirmed and st.active and anchor_drifted:
                st.enter_streak = 0
                st.exit_streak += 1
                if st.exit_streak >= self._config.exit_hysteresis:
                    st.active = False
                    st.exit_streak = 0
                    st.anchor_xy = None
                    st.stationary_since_ms = None
                    st.window.clear()
                    st.long_window.clear()
                    reset_requested = True
                else:
                    if st.stationary_since_ms is None:
                        st.stationary_since_ms = st.window[0][0]
                    triggered_ts_ms = st.stationary_since_ms
                    progress_ms = max(0, obs.ts_ms - st.stationary_since_ms)
            elif anchor_drifted:
                st.active = False
                st.enter_streak = 0
                st.exit_streak = 0
                st.anchor_xy = None
                st.stationary_since_ms = None
                st.window.clear()
                st.window.append((obs.ts_ms, pt[0], pt[1]))
                st.long_window.clear()
                st.long_window.append((obs.ts_ms, pt[0], pt[1]))
                reset_requested = True
            elif not is_stationary:
                st.enter_streak = 0
                if st.active:
                    st.exit_streak += 1
                    if st.exit_streak >= self._config.exit_hysteresis:
                        st.active = False
                        st.anchor_xy = None
                        st.stationary_since_ms = None
                        st.long_window.clear()
                        reset_requested = True
                else:
                    st.anchor_xy = None
                    st.stationary_since_ms = None
                    st.long_window.clear()
                    reset_requested = True
            else:
                # Stationary inside zone without drift; check local ambient flow gate
                congested = self._is_ambient_traffic_congested_unlocked(
                    obs.cam_id, obs.local_id, obs.ts_ms, pt, zone
                )
                if congested or not persistent:
                    st.active = False
                    st.enter_streak = 0
                    st.exit_streak = 0
                    st.anchor_xy = None
                    st.stationary_since_ms = None
                    st.window.clear()
                    st.long_window.clear()
                    reset_requested = True
                else:
                    st.exit_streak = 0
                    st.enter_streak += 1
                    if st.anchor_xy is None:
                        st.anchor_xy = pt
                        st.stationary_since_ms = st.window[0][0]
                    if st.enter_streak >= self._config.enter_hysteresis:
                        st.active = True
                        triggered_ts_ms = st.stationary_since_ms
                        since_ms = (
                            obs.ts_ms if st.stationary_since_ms is None else st.stationary_since_ms
                        )
                        progress_ms = max(0, obs.ts_ms - since_ms)

        meta = _build_obs_evidence_meta(zone, obs)
        return self._update_fsm_member_unlocked(
            fsm_key=fsm_key,
            rule_type="ILLEGAL_PARKING",
            severity="medium",
            global_id=resolved_gid,
            cam_id=obs.cam_id,
            local_id=obs.local_id,
            zone_id=zone.zone_id,
            ts_ms=obs.ts_ms,
            confirm_ms=confirm_ms,
            active=st.active,
            progress_ms=progress_ms,
            triggered_ts_ms=triggered_ts_ms,
            reset_requested=reset_requested,
            evidence_meta=meta,
        )

    def _is_ambient_traffic_congested_unlocked(
        self,
        cam_id: str,
        subject_local_id: int,
        ts_ms: int,
        subject_pt: tuple[float, float],
        zone: ZoneROI,
    ) -> bool:
        if zone.coord_space == "world":
            ambient_r = self._config.parking_ambient_radius_m
            stopped_r = self._config.parking_stopped_neighbor_radius_m
            congestion_spd = self._config.parking_congestion_speed_mps
            stopped_spd = self._config.parking_stopped_speed_mps
        else:
            ambient_r = self._config.parking_ambient_radius_px
            stopped_r = self._config.parking_stopped_neighbor_radius_px
            congestion_spd = self._config.parking_congestion_speed_pxps
            stopped_spd = self._config.parking_stopped_speed_pxps

        vehicle_classes = self._parking_class_set(zone)
        min_hist_ms = self._config.parking_neighbor_min_history_ms
        max_queue_stop_ms = max(
            60_000, self._zone_confirm_ms(zone, self._config.parking_confirm_sec) * 2
        )

        ambient_speeds: list[float] = []
        stopped_count = 0

        for (other_cam, other_lid), kin in self._kinematics.items():
            if other_cam != cam_id or other_lid == subject_local_id:
                continue
            if ts_ms - kin.last_ts_ms > 2000:
                continue
            if kin.cls_name not in vehicle_classes:
                continue
            other_pt = kin.latest_world_xy if zone.coord_space == "world" else kin.latest_foot_xy
            if other_pt is None:
                continue
            # Exclude vehicles inside the same no_parking zone so parked cars don't self-suppress!
            if point_in_polygon(other_pt, zone.vertices):
                continue

            spd = kin.speed(zone.coord_space, min_hist_ms)
            if spd is None:
                continue
            # Exclude forever-parked props in adjacent bays (>60s without moving) from queue suppression
            if spd < stopped_spd and kin.stationary_age_ms(ts_ms) > max_queue_stop_ms:
                continue
            dist = math.hypot(other_pt[0] - subject_pt[0], other_pt[1] - subject_pt[1])
            if dist <= ambient_r:
                ambient_speeds.append(spd)
            if dist <= stopped_r and spd < stopped_spd:
                stopped_count += 1

        if stopped_count >= self._config.parking_min_stopped_neighbors:
            return True
        if len(ambient_speeds) >= self._config.parking_min_ambient_tracks:
            return statistics.median(ambient_speeds) < congestion_spd
        return False

    # ------------------------------------------------------------------
    # Rule 2: Intrusion (restricted_zone & virtual_fence)
    # ------------------------------------------------------------------

    def _eval_restricted_zone_obs_unlocked(
        self,
        obs: RuleObservation,
        resolved_gid: str,
        zone: ZoneROI,
        persistent: bool,
    ) -> AlertRecord | None:
        state_key = (obs.cam_id, obs.local_id, zone.zone_id)
        st = self._intrusion_poly_states.get(state_key)
        if st is None:
            st = _PolygonIntrusionState()
            self._intrusion_poly_states[state_key] = st

        pt = obs.point_for_zone(zone)
        in_zone = pt is not None and point_in_polygon(pt, zone.vertices)
        confirm_ms = self._zone_confirm_ms(zone, self._config.intrusion_confirm_sec)
        reset_requested = False
        progress_ms = 0

        if persistent and in_zone:
            st.exit_streak = 0
            st.enter_streak += 1
            if st.entered_since_ms is None:
                st.entered_since_ms = obs.ts_ms
            if st.enter_streak >= self._config.enter_hysteresis:
                st.active = True
                progress_ms = max(0, obs.ts_ms - st.entered_since_ms)
        else:
            if not st.active:
                st.enter_streak = 0
                st.entered_since_ms = None
                reset_requested = True
            else:
                st.exit_streak += 1
                if st.exit_streak >= self._config.exit_hysteresis:
                    st.active = False
                    st.enter_streak = 0
                    st.entered_since_ms = None
                    reset_requested = True
                elif st.entered_since_ms is not None:
                    progress_ms = max(0, obs.ts_ms - st.entered_since_ms)

        fsm_key = self._make_fsm_key(
            resolved_gid, obs.cam_id, obs.local_id, "INTRUSION", zone.zone_id
        )
        meta = _build_obs_evidence_meta(zone, obs)
        return self._update_fsm_member_unlocked(
            fsm_key=fsm_key,
            rule_type="INTRUSION",
            severity="high",
            global_id=resolved_gid,
            cam_id=obs.cam_id,
            local_id=obs.local_id,
            zone_id=zone.zone_id,
            ts_ms=obs.ts_ms,
            confirm_ms=confirm_ms,
            active=st.active,
            progress_ms=progress_ms,
            triggered_ts_ms=st.entered_since_ms,
            reset_requested=reset_requested,
            evidence_meta=meta,
        )

    def _eval_virtual_fence_obs_unlocked(
        self,
        obs: RuleObservation,
        resolved_gid: str,
        zone: ZoneROI,
        persistent: bool,
    ) -> AlertRecord | None:
        state_key = (obs.cam_id, obs.local_id, zone.zone_id)
        st = self._fence_states.get(state_key)
        if st is None:
            st = _FenceLatchState()
            self._fence_states[state_key] = st

        pt = obs.point_for_zone(zone)
        direction = str(zone.params.get("direction", "any"))
        confirm_ms = self._zone_confirm_ms(zone, self._config.intrusion_confirm_sec)
        reset_requested = False

        if pt is None:
            st.prev_pt = None
            st.prev_nonzero_side = None
            if st.latched_since_ms is not None:
                st.exit_streak += 1
                if st.exit_streak >= self._config.exit_hysteresis:
                    st.latched_since_ms = None
                    st.protected_sign = 0
                    st.active = False
                    reset_requested = True
            else:
                reset_requested = True
        else:
            pt_side = _fence_point_side_sign(pt, zone.vertices)
            if st.prev_pt is not None:
                crossing, expected_sign, strictly_protected = _fence_crossing_with_side(
                    st.prev_pt, pt, zone.vertices, direction
                )
            else:
                crossing, expected_sign, strictly_protected = (0, 0, False)

            if st.latched_since_ms is None:
                crossed_from_opposite = (
                    st.prev_nonzero_side in (None, 0) or st.prev_nonzero_side == -expected_sign
                )
                if crossing == 1 and strictly_protected and crossed_from_opposite:
                    st.latched_since_ms = obs.ts_ms
                    st.protected_sign = expected_sign
                    st.exit_streak = 0
                else:
                    reset_requested = True
            else:
                if crossing == -1:
                    st.latched_since_ms = None
                    st.protected_sign = 0
                    st.exit_streak = 0
                    st.active = False
                    reset_requested = True
                elif pt_side == st.protected_sign:
                    st.exit_streak = 0
                elif crossing != 0 and pt_side == -st.protected_sign:
                    # Reverse bounce across direction="any" fence cancels immediately
                    st.latched_since_ms = None
                    st.protected_sign = 0
                    st.exit_streak = 0
                    st.active = False
                    reset_requested = True
                else:
                    st.exit_streak += 1
                    if st.exit_streak >= self._config.exit_hysteresis:
                        st.latched_since_ms = None
                        st.protected_sign = 0
                        st.exit_streak = 0
                        st.active = False
                        reset_requested = True

            if pt_side != 0:
                st.prev_pt = pt
                st.prev_nonzero_side = pt_side

        st.active = st.latched_since_ms is not None and persistent
        progress_ms = (
            max(0, obs.ts_ms - st.latched_since_ms)
            if (st.active and st.latched_since_ms is not None)
            else 0
        )

        fsm_key = self._make_fsm_key(
            resolved_gid, obs.cam_id, obs.local_id, "INTRUSION", zone.zone_id
        )
        meta = _build_obs_evidence_meta(zone, obs, direction=direction)
        return self._update_fsm_member_unlocked(
            fsm_key=fsm_key,
            rule_type="INTRUSION",
            severity="high",
            global_id=resolved_gid,
            cam_id=obs.cam_id,
            local_id=obs.local_id,
            zone_id=zone.zone_id,
            ts_ms=obs.ts_ms,
            confirm_ms=confirm_ms,
            active=st.active,
            progress_ms=progress_ms,
            triggered_ts_ms=st.latched_since_ms,
            reset_requested=reset_requested,
            evidence_meta=meta,
        )

    # ------------------------------------------------------------------
    # Rule 3: Loitering (sensitive_zone)
    # ------------------------------------------------------------------

    def _eval_loitering_obs_unlocked(
        self,
        obs: RuleObservation,
        resolved_gid: str,
        zone: ZoneROI,
        persistent: bool,
    ) -> AlertRecord | None:
        state_key = (obs.cam_id, obs.local_id, zone.zone_id)
        st = self._loitering_states.get(state_key)
        if st is None:
            st = _LoiteringMemberState()
            self._loitering_states[state_key] = st

        if st.last_obs_ts_ms is not None and obs.ts_ms <= st.last_obs_ts_ms:
            return None
        st.last_obs_ts_ms = obs.ts_ms

        max_gap_ms = max(
            0,
            round(
                float(zone.params.get("max_gap_sec", self._config.loitering_max_gap_sec))
                * 1000.0
            ),
        )
        confirm_ms = self._zone_confirm_ms(zone, self._config.loitering_confirm_sec)

        pt = obs.point_for_zone(zone)
        in_zone = pt is not None and point_in_polygon(pt, zone.vertices)
        reset_requested = False

        fsm_key = self._make_fsm_key(
            resolved_gid, obs.cam_id, obs.local_id, "LOITERING", zone.zone_id
        )

        # Check gap on EVERY observation (both outside and on re-entry frame!)
        if st.last_in_zone_ts_ms is not None and (obs.ts_ms - st.last_in_zone_ts_ms) > max_gap_ms:
            st.cumulative_dwell_ms = 0
            st.last_in_zone_ts_ms = None
            st.first_entered_ts_ms = None
            st.was_outside = False
            st.active = False
            reset_requested = True
            if fsm_key in self._fsms:
                self._update_fsm_member_unlocked(
                    fsm_key=fsm_key,
                    rule_type="LOITERING",
                    severity="medium",
                    global_id=resolved_gid,
                    cam_id=obs.cam_id,
                    local_id=obs.local_id,
                    zone_id=zone.zone_id,
                    ts_ms=obs.ts_ms,
                    confirm_ms=confirm_ms,
                    active=False,
                    progress_ms=0,
                    triggered_ts_ms=None,
                    reset_requested=True,
                    evidence_meta={},
                )

        if in_zone:
            if st.last_in_zone_ts_ms is None or st.was_outside:
                # Re-entry or first entry: dt_ms MUST be 0 (never count outside time!)
                st.was_outside = False
                st.last_in_zone_ts_ms = obs.ts_ms
                if st.first_entered_ts_ms is None:
                    st.first_entered_ts_ms = obs.ts_ms
            else:
                dt_ms = min(
                    self._config.loitering_max_step_dt_ms,
                    max(0, obs.ts_ms - st.last_in_zone_ts_ms),
                )
                st.cumulative_dwell_ms += dt_ms
                st.last_in_zone_ts_ms = obs.ts_ms

            if persistent:
                st.active = True
                reset_requested = False
            else:
                st.active = False
        else:
            st.was_outside = True
            st.active = False
            if st.last_in_zone_ts_ms is None:
                reset_requested = True

        meta = _build_obs_evidence_meta(zone, obs)
        return self._update_fsm_member_unlocked(
            fsm_key=fsm_key,
            rule_type="LOITERING",
            severity="medium",
            global_id=resolved_gid,
            cam_id=obs.cam_id,
            local_id=obs.local_id,
            zone_id=zone.zone_id,
            ts_ms=obs.ts_ms,
            confirm_ms=confirm_ms,
            active=st.active,
            progress_ms=st.cumulative_dwell_ms,
            triggered_ts_ms=st.first_entered_ts_ms,
            reset_requested=reset_requested,
            evidence_meta=meta,
        )

    # ------------------------------------------------------------------
    # Rule 4: AbandonedObject (abandon_zone)
    # ------------------------------------------------------------------

    def _eval_abandoned_tracklet_obs_unlocked(
        self,
        obs: RuleObservation,
        resolved_gid: str,
        zone: ZoneROI,
        persistent: bool,
    ) -> AlertRecord | None:
        if obs.cls_name.lower() not in self._abandoned_target_class_set(zone):
            return None
        pt = obs.point_for_zone(zone)
        if pt is None or not point_in_polygon(pt, zone.vertices):
            self._deactivate_abandoned_member_unlocked(
                (obs.cam_id, obs.local_id, zone.zone_id), obs.ts_ms
            )
            return None
        if not persistent:
            return None

        bbox_xyxy: tuple[float, float, float, float] | None = None
        if obs.bbox_xywh is not None:
            x, y, w, h = obs.bbox_xywh
            bbox_xyxy = (x, y, x + w, y + h)
        required_sep = self._abandoned_required_sep(zone.coord_space, bbox_xyxy, None)
        confirm_ms = self._zone_confirm_ms(zone, self._config.abandoned_confirm_sec)
        return self._eval_abandoned_item_unlocked(
            cam_id=obs.cam_id,
            member_id=obs.local_id,
            default_global_id=resolved_gid,
            ts_ms=obs.ts_ms,
            zone=zone,
            pt=pt,
            world_xy=obs.world_xy,
            foot_xy=obs.foot_xy,
            required_sep=required_sep,
            confirm_ms=confirm_ms,
            blob_id=None,
            frame_id=obs.frame_id,
        )

    def _eval_abandoned_item_unlocked(
        self,
        *,
        cam_id: str,
        member_id: int | str,
        default_global_id: str,
        ts_ms: int,
        zone: ZoneROI,
        pt: tuple[float, float],
        world_xy: tuple[float, float] | None,
        foot_xy: tuple[float, float] | None,
        required_sep: float,
        confirm_ms: int,
        blob_id: str | None,
        frame_id: int | None = None,
    ) -> AlertRecord | None:
        state_key = (cam_id, member_id, zone.zone_id)
        ab_state = self._abandoned_states.get(state_key)
        if ab_state is None:
            ab_state = _AbandonedMemberState(
                coord_space=zone.coord_space,
                required_sep=required_sep,
            )
            self._abandoned_states[state_key] = ab_state

        ab_state.absent_streak = 0
        ab_state.last_seen_ts_ms = ts_ms
        ab_state.world_xy = world_xy
        ab_state.foot_xy = foot_xy
        ab_state.required_sep = required_sep

        # Resolve candidate FSM key without pinning before owner_checked and active separation
        candidate_fsm_key = (
            ab_state.fsm_key
            if (ab_state.fsm_key is not None and ab_state.fsm_key in self._fsms)
            else self._resolve_abandoned_fsm_key_unlocked(
                cam_id=cam_id,
                member_id=member_id,
                default_global_id=default_global_id,
                zone=zone,
                world_xy=world_xy,
            )
        )
        existing_fsm = self._fsms.get(candidate_fsm_key)

        if not ab_state.owner_checked:
            owner_gid = self._find_prior_owner_unlocked(cam_id, ts_ms, pt, zone.coord_space)
            if owner_gid is None and existing_fsm is not None:
                # Inherit owner from overlapping camera member in the shared dedup FSM
                for other_member in existing_fsm.members.values():
                    other_owner = other_member.evidence_meta.get("owner_global_id")
                    if other_owner:
                        owner_gid = self._resolve_gid_unlocked(str(other_owner), ts_ms)
                        break
            if owner_gid is not None:
                ab_state.owner_global_id = owner_gid
                ab_state.owner_checked = True
            elif not self._config.abandoned_require_prior_owner:
                ab_state.owner_checked = True
            else:
                # Missing prior owner -> keep IDLE without pinning fsm_key yet
                return None

        fsm_key = candidate_fsm_key

        owner_near = self._is_owner_within_sep_unlocked(
            cam_id=cam_id,
            owner_global_id=ab_state.owner_global_id,
            ts_ms=ts_ms,
            cand_pt=pt,
            coord_space=zone.coord_space,
            required_sep=required_sep,
        )

        reset_requested = False
        progress_ms = 0
        if owner_near:
            ab_state.separated_since_ms = None
            ab_state.active = False
            reset_requested = True
        else:
            if ab_state.separated_since_ms is None:
                ab_state.separated_since_ms = ts_ms
            ab_state.active = True
            progress_ms = max(0, ts_ms - ab_state.separated_since_ms)

        meta: dict[str, Any] = {
            "zone_type": zone.zone_type,
            "coord_space": zone.coord_space,
            "owner_global_id": ab_state.owner_global_id,
            "world_xy": list(world_xy) if world_xy is not None else None,
            "foot_xy": list(foot_xy) if foot_xy is not None else None,
        }
        if blob_id is not None:
            meta["blob_id"] = blob_id
        elif isinstance(member_id, int) and not isinstance(member_id, bool):
            meta["local_id"] = member_id
        if frame_id is not None and not isinstance(frame_id, bool):
            meta["frame_id"] = int(frame_id)

        subject_gid = existing_fsm.global_id if existing_fsm is not None else default_global_id
        alert = self._update_fsm_member_unlocked(
            fsm_key=fsm_key,
            rule_type="ABANDONED_OBJECT",
            severity="high",
            global_id=subject_gid,
            cam_id=cam_id,
            local_id=member_id,
            zone_id=zone.zone_id,
            ts_ms=ts_ms,
            confirm_ms=confirm_ms,
            active=ab_state.active,
            progress_ms=progress_ms,
            triggered_ts_ms=ab_state.separated_since_ms,
            reset_requested=reset_requested,
            evidence_meta=meta,
            anchor_world_xy=world_xy,
        )
        if not owner_near and fsm_key in self._fsms:
            ab_state.fsm_key = fsm_key
        elif fsm_key not in self._fsms:
            ab_state.fsm_key = None
        return alert

    def _resolve_abandoned_fsm_key_unlocked(
        self,
        *,
        cam_id: str,
        member_id: int | str,
        default_global_id: str,
        zone: ZoneROI,
        world_xy: tuple[float, float] | None,
    ) -> FSMKey:
        if (
            isinstance(member_id, str)
            and self._config.dedup_cross_cam
            and zone.coord_space == "world"
            and world_xy is not None
        ):
            dedup_r = self._config.abandoned_cross_cam_dedup_radius_m
            for key, fsm in self._fsms.items():
                if key[0] and key[2] == "ABANDONED_OBJECT" and fsm.anchor_world_xy is not None:
                    if fsm.state == "IDLE" and not fsm.members:
                        continue
                    if any(m_cam == cam_id for m_cam, _ in fsm.members) and key[3] != zone.zone_id:
                        continue
                    dist = math.hypot(
                        world_xy[0] - fsm.anchor_world_xy[0],
                        world_xy[1] - fsm.anchor_world_xy[1],
                    )
                    if dist <= dedup_r:
                        return key
        subject_key = (
            default_global_id if self._config.dedup_cross_cam else f"{cam_id}:{member_id}"
        )
        return (self._config.dedup_cross_cam, subject_key, "ABANDONED_OBJECT", zone.zone_id)

    def _deactivate_abandoned_member_unlocked(
        self, state_key: tuple[str, int | str, str], ts_ms: int
    ) -> None:
        ab_state = self._abandoned_states.pop(state_key, None)
        if ab_state is None or ab_state.fsm_key is None:
            return
        cam_id, member_id, zone_id = state_key
        fsm = self._fsms.get(ab_state.fsm_key)
        if fsm is None:
            return
        confirm_ms = self._fsm_confirm_ms.get(
            ab_state.fsm_key, round(self._config.abandoned_confirm_sec * 1000.0)
        )
        self._update_fsm_member_unlocked(
            fsm_key=ab_state.fsm_key,
            rule_type="ABANDONED_OBJECT",
            severity="high",
            global_id=fsm.global_id,
            cam_id=cam_id,
            local_id=member_id,
            zone_id=zone_id,
            ts_ms=ts_ms,
            confirm_ms=confirm_ms,
            active=False,
            progress_ms=0,
            triggered_ts_ms=None,
            reset_requested=True,
            evidence_meta={},
        )

    def _find_prior_owner_unlocked(
        self,
        cam_id: str,
        t0_ms: int,
        cand_pt: tuple[float, float],
        coord_space: CoordSpace,
    ) -> str | None:
        win_ms = round(self._config.abandoned_owner_history_window_sec * 1000.0)
        attach_dist = (
            self._config.abandoned_owner_attach_dist_m
            if coord_space == "world"
            else self._config.abandoned_owner_attach_dist_px
        )
        min_ts = t0_ms - win_ms

        def _search_cam_hist(search_cam: str) -> tuple[str | None, float]:
            hist = self._owner_history.get(search_cam)
            if not hist:
                return (None, math.inf)
            best_gid_local: str | None = None
            best_dist_local = math.inf
            for sample in hist:
                if sample.ts_ms < min_ts or sample.ts_ms > t0_ms:
                    continue
                owner_pt = sample.world_xy if coord_space == "world" else sample.foot_xy
                if owner_pt is None:
                    continue
                dist = math.hypot(owner_pt[0] - cand_pt[0], owner_pt[1] - cand_pt[1])
                if dist <= attach_dist and dist < best_dist_local:
                    best_dist_local = dist
                    best_gid_local = self._resolve_gid_unlocked(sample.global_id, t0_ms)
            return (best_gid_local, best_dist_local)

        best_gid, best_dist = _search_cam_hist(cam_id)
        if best_gid is None and coord_space == "world" and self._config.dedup_cross_cam:
            for other_cam in self._owner_history:
                if other_cam == cam_id:
                    continue
                cand_gid, cand_dist = _search_cam_hist(other_cam)
                if cand_gid is not None and cand_dist < best_dist:
                    best_gid = cand_gid
                    best_dist = cand_dist
        return best_gid

    def _is_owner_within_sep_unlocked(
        self,
        *,
        cam_id: str,
        owner_global_id: str | None,
        ts_ms: int,
        cand_pt: tuple[float, float],
        coord_space: CoordSpace,
        required_sep: float,
    ) -> bool:
        resolved_owner_gid = (
            self._resolve_gid_unlocked(owner_global_id, ts_ms)
            if owner_global_id is not None
            else None
        )
        stale_ms = self._config.abandoned_candidate_stale_ms

        if coord_space == "world":
            for owner_map in self._latest_owner_state.values():
                for gid, sample in owner_map.items():
                    if ts_ms - sample.ts_ms > stale_ms or sample.ts_ms - ts_ms > stale_ms:
                        continue
                    if (
                        resolved_owner_gid is not None
                        and self._resolve_gid_unlocked(gid, ts_ms) != resolved_owner_gid
                    ):
                        continue
                    if sample.world_xy is None:
                        continue
                    if (
                        math.hypot(sample.world_xy[0] - cand_pt[0], sample.world_xy[1] - cand_pt[1])
                        <= required_sep
                    ):
                        return True
            return False

        owner_map = self._latest_owner_state.get(cam_id)
        if not owner_map:
            return False
        for gid, sample in owner_map.items():
            if ts_ms - sample.ts_ms > stale_ms or sample.ts_ms - ts_ms > stale_ms:
                continue
            if (
                resolved_owner_gid is not None
                and self._resolve_gid_unlocked(gid, ts_ms) != resolved_owner_gid
            ):
                continue
            if sample.foot_xy is None:
                continue
            if (
                math.hypot(sample.foot_xy[0] - cand_pt[0], sample.foot_xy[1] - cand_pt[1])
                <= required_sep
            ):
                return True
        return False

    def _abandoned_required_sep(
        self,
        coord_space: CoordSpace,
        bbox_xyxy: tuple[float, float, float, float] | None,
        world_size_m: float | None,
    ) -> float:
        if coord_space == "world":
            size_m = float(world_size_m) if world_size_m is not None else 0.0
            return max(self._config.abandoned_min_separation_m, 2.5 * max(0.0, size_m))
        if bbox_xyxy is None:
            return self._config.abandoned_min_separation_px
        w_px = max(0.0, bbox_xyxy[2] - bbox_xyxy[0])
        h_px = max(0.0, bbox_xyxy[3] - bbox_xyxy[1])
        return max(self._config.abandoned_min_separation_px, 2.5 * max(w_px, h_px))

    def _parse_candidate(
        self,
        cam_id: str,
        cand: Any,
        topology: CameraTopology | None,
    ) -> tuple[
        str,
        tuple[float, float, float, float],
        tuple[float, float],
        tuple[float, float] | None,
        float | None,
    ] | None:
        blob_id = str(getattr(cand, "blob_id", "")).strip()
        raw_bbox = getattr(cand, "bbox_xyxy", None)
        if not blob_id or raw_bbox is None or len(raw_bbox) != 4:
            return None
        bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
        if not all(math.isfinite(v) for v in bbox) or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None

        raw_foot = getattr(cand, "foot_xy", None)
        if raw_foot is not None and len(raw_foot) == 2:
            foot_xy = (float(raw_foot[0]), float(raw_foot[1]))
        else:
            foot_xy = ((bbox[0] + bbox[2]) * 0.5, bbox[3])
        if not (math.isfinite(foot_xy[0]) and math.isfinite(foot_xy[1])):
            return None

        world_xy: tuple[float, float] | None = None
        raw_world = getattr(cand, "world_xy", None)
        if raw_world is not None and len(raw_world) == 2:
            wx, wy = float(raw_world[0]), float(raw_world[1])
            if math.isfinite(wx) and math.isfinite(wy):
                world_xy = (wx, wy)
        elif topology is not None:
            world_xy = topology.project_foot_to_world(cam_id, foot_xy)

        raw_world_size = getattr(cand, "world_size_m", None)
        world_size_m = float(raw_world_size) if raw_world_size is not None else None
        return (blob_id, bbox, foot_xy, world_xy, world_size_m)

    # ------------------------------------------------------------------
    # Shared FSM, Absent Ticks, Storm Mute & Cleanup Helpers
    # ------------------------------------------------------------------

    def _update_fsm_member_unlocked(
        self,
        *,
        fsm_key: FSMKey,
        rule_type: Any,
        severity: str,
        global_id: str,
        cam_id: str,
        local_id: int | str,
        zone_id: str,
        ts_ms: int,
        confirm_ms: int,
        active: bool,
        progress_ms: int,
        triggered_ts_ms: int | None,
        reset_requested: bool,
        evidence_meta: dict[str, Any],
        anchor_world_xy: tuple[float, float] | None = None,
    ) -> AlertRecord | None:
        fsm = self._fsms.get(fsm_key)
        if fsm is None:
            if not active and reset_requested:
                return None
            fsm = GlobalDedupFSM(
                fsm_key=fsm_key,
                rule_type=rule_type,
                severity=severity,
                global_id=global_id,
                zone_id=zone_id,
                anchor_world_xy=anchor_world_xy,
            )
            self._fsms[fsm_key] = fsm
        elif fsm.anchor_world_xy is None and anchor_world_xy is not None:
            fsm.anchor_world_xy = anchor_world_xy

        self._fsm_last_cam[fsm_key] = cam_id
        self._fsm_confirm_ms[fsm_key] = confirm_ms

        member_key: MemberKey = (cam_id, local_id)
        fsm.members[member_key] = MemberProgress(
            cam_id=cam_id,
            local_id=local_id,
            active=active,
            progress_ms=progress_ms,
            triggered_ts_ms=triggered_ts_ms,
            reset_requested=reset_requested,
            last_ts_ms=ts_ms,
            evidence_meta=evidence_meta,
        )

        alert, resolved_id = fsm.evaluate(
            ts_ms,
            confirm_ms,
            self._config.cooldown_ms,
            is_cam_muted=self._is_camera_muted_unlocked,
        )
        if resolved_id is not None:
            self._record_resolved_from_fsm_unlocked(fsm, resolved_id)
        if fsm.state == "IDLE" and not fsm.members:
            del self._fsms[fsm_key]
            self._fsm_last_cam.pop(fsm_key, None)
            self._fsm_confirm_ms.pop(fsm_key, None)
        return alert

    def _record_resolved_from_fsm_unlocked(
        self, fsm: GlobalDedupFSM, resolved_id: str | None
    ) -> None:
        if resolved_id is not None:
            self._resolved_alert_ids.append(resolved_id)
        while fsm.superseded_alert_ids:
            sid = fsm.superseded_alert_ids.pop(0)
            if sid and sid != resolved_id:
                self._resolved_alert_ids.append(sid)

    def _tick_stale_abandoned_blobs_unlocked(
        self,
        cam_id: str,
        ts_ms: int,
        seen_keys: set[tuple[str, str | int, str]],
        *,
        increment_absent: bool = False,
    ) -> None:
        for state_key in [
            k
            for k in self._abandoned_states
            if k[0] == cam_id and isinstance(k[1], str) and k not in seen_keys
        ]:
            ab_state = self._abandoned_states[state_key]
            if increment_absent:
                ab_state.absent_streak += 1
            stale_elapsed = ts_ms - ab_state.last_seen_ts_ms
            if (
                (increment_absent and ab_state.absent_streak >= self._config.exit_hysteresis)
                or stale_elapsed >= self._config.abandoned_candidate_stale_ms
            ):
                self._deactivate_abandoned_member_unlocked(state_key, ts_ms)

    def _prune_cam_ttl_state_unlocked(self, cam_id: str, ts_ms: int) -> None:
        closed_ttl_ms = max(
            600_000,
            self._config.rebound_alias_ttl_ms,
            self._config.cooldown_ms,
        )
        for key in [
            k
            for k, cts in self._closed_ts.items()
            if k[0] == cam_id and ts_ms - cts > closed_ttl_ms
        ]:
            del self._closed_ts[key]

        owner_ttl_ms = max(
            self._config.abandoned_candidate_stale_ms,
            round(self._config.abandoned_owner_history_window_sec * 1000.0) * 2,
            60_000,
        )
        owner_map = self._latest_owner_state.get(cam_id)
        if owner_map:
            for gid in [g for g, sample in owner_map.items() if ts_ms - sample.ts_ms > owner_ttl_ms]:
                del owner_map[gid]
            if not owner_map:
                del self._latest_owner_state[cam_id]

    def _tick_absent_tracklets_unlocked(
        self, cam_id: str, ts_ms: int, present_local_ids: set[int]
    ) -> None:
        zones_by_id = {z.zone_id: z for z in self._camera_rois.get(cam_id, [])}

        # Parking absent exit hysteresis
        for key in [
            k
            for k in self._parking_states
            if k[0] == cam_id and k[1] not in present_local_ids
        ]:
            st = self._parking_states[key]
            kin = self._kinematics.get((cam_id, key[1]))
            if kin is None or ts_ms <= kin.last_ts_ms:
                continue
            st.enter_streak = 0
            reset_req = False
            if st.active:
                st.exit_streak += 1
                if st.exit_streak >= self._config.exit_hysteresis:
                    st.active = False
                    st.anchor_xy = None
                    st.stationary_since_ms = None
                    st.window.clear()
                    reset_req = True
            else:
                reset_req = True
            if reset_req:
                zone = zones_by_id.get(key[2])
                confirm_ms = (
                    self._zone_confirm_ms(zone, self._config.parking_confirm_sec)
                    if zone is not None
                    else round(self._config.parking_confirm_sec * 1000.0)
                )
                fsm_key = self._make_fsm_key(
                    kin.last_global_id, cam_id, key[1], "ILLEGAL_PARKING", key[2]
                )
                if fsm_key in self._fsms:
                    self._update_fsm_member_unlocked(
                        fsm_key=fsm_key,
                        rule_type="ILLEGAL_PARKING",
                        severity="medium",
                        global_id=kin.last_global_id,
                        cam_id=cam_id,
                        local_id=key[1],
                        zone_id=key[2],
                        ts_ms=ts_ms,
                        confirm_ms=confirm_ms,
                        active=False,
                        progress_ms=0,
                        triggered_ts_ms=None,
                        reset_requested=True,
                        evidence_meta={},
                    )

        # Intrusion polygon absent exit hysteresis
        for key in [
            k
            for k in self._intrusion_poly_states
            if k[0] == cam_id and k[1] not in present_local_ids
        ]:
            st = self._intrusion_poly_states[key]
            kin = self._kinematics.get((cam_id, key[1]))
            if kin is None or ts_ms <= kin.last_ts_ms:
                continue
            st.enter_streak = 0
            reset_req = False
            if st.active:
                st.exit_streak += 1
                if st.exit_streak >= self._config.exit_hysteresis:
                    st.active = False
                    st.entered_since_ms = None
                    reset_req = True
            else:
                st.entered_since_ms = None
                reset_req = True
            if reset_req:
                fsm_key = self._make_fsm_key(
                    kin.last_global_id, cam_id, key[1], "INTRUSION", key[2]
                )
                if fsm_key in self._fsms:
                    self._update_fsm_member_unlocked(
                        fsm_key=fsm_key,
                        rule_type="INTRUSION",
                        severity="high",
                        global_id=kin.last_global_id,
                        cam_id=cam_id,
                        local_id=key[1],
                        zone_id=key[2],
                        ts_ms=ts_ms,
                        confirm_ms=self._fsm_confirm_ms.get(fsm_key, 1500),
                        active=False,
                        progress_ms=0,
                        triggered_ts_ms=None,
                        reset_requested=True,
                        evidence_meta={},
                    )

        # Virtual fence absent exit hysteresis
        for key in [
            k
            for k in self._fence_states
            if k[0] == cam_id and k[1] not in present_local_ids
        ]:
            st = self._fence_states[key]
            kin = self._kinematics.get((cam_id, key[1]))
            if kin is None or ts_ms <= kin.last_ts_ms:
                continue
            if st.latched_since_ms is not None:
                st.exit_streak += 1
                if st.exit_streak >= self._config.exit_hysteresis:
                    st.latched_since_ms = None
                    st.protected_sign = 0
                    st.active = False
                    fsm_key = self._make_fsm_key(
                        kin.last_global_id, cam_id, key[1], "INTRUSION", key[2]
                    )
                    if fsm_key in self._fsms:
                        self._update_fsm_member_unlocked(
                            fsm_key=fsm_key,
                            rule_type="INTRUSION",
                            severity="high",
                            global_id=kin.last_global_id,
                            cam_id=cam_id,
                            local_id=key[1],
                            zone_id=key[2],
                            ts_ms=ts_ms,
                            confirm_ms=self._fsm_confirm_ms.get(fsm_key, 1500),
                            active=False,
                            progress_ms=0,
                            triggered_ts_ms=None,
                            reset_requested=True,
                            evidence_meta={},
                        )

        # Loitering absent gap expiry
        for key in [
            k
            for k in self._loitering_states
            if k[0] == cam_id and k[1] not in present_local_ids
        ]:
            st = self._loitering_states[key]
            kin = self._kinematics.get((cam_id, key[1]))
            if kin is None or (st.last_obs_ts_ms is not None and ts_ms <= st.last_obs_ts_ms):
                continue
            zone = zones_by_id.get(key[2])
            max_gap_ms = round(
                float(
                    zone.params.get("max_gap_sec", self._config.loitering_max_gap_sec)
                    if zone is not None
                    else self._config.loitering_max_gap_sec
                )
                * 1000.0
            )
            if st.last_in_zone_ts_ms is not None and (ts_ms - st.last_in_zone_ts_ms) > max_gap_ms:
                st.cumulative_dwell_ms = 0
                st.last_in_zone_ts_ms = None
                st.first_entered_ts_ms = None
                st.was_outside = False
                st.active = False
                fsm_key = self._make_fsm_key(
                    kin.last_global_id, cam_id, key[1], "LOITERING", key[2]
                )
                if fsm_key in self._fsms:
                    self._update_fsm_member_unlocked(
                        fsm_key=fsm_key,
                        rule_type="LOITERING",
                        severity="medium",
                        global_id=kin.last_global_id,
                        cam_id=cam_id,
                        local_id=key[1],
                        zone_id=key[2],
                        ts_ms=ts_ms,
                        confirm_ms=self._fsm_confirm_ms.get(fsm_key, 45000),
                        active=False,
                        progress_ms=0,
                        triggered_ts_ms=None,
                        reset_requested=True,
                        evidence_meta={},
                    )

        # Absent tracklet-based (int) abandoned states exit/stale cleanup
        for key in [
            k
            for k in self._abandoned_states
            if k[0] == cam_id and isinstance(k[1], int) and k[1] not in present_local_ids
        ]:
            ab_state = self._abandoned_states[key]
            if ts_ms <= ab_state.last_seen_ts_ms:
                continue
            ab_state.absent_streak += 1
            if (
                ab_state.absent_streak >= self._config.exit_hysteresis
                or (ts_ms - ab_state.last_seen_ts_ms) >= self._config.abandoned_candidate_stale_ms
            ):
                self._deactivate_abandoned_member_unlocked(key, ts_ms)

    def _evaluate_cam_cooldowns_unlocked(self, cam_id: str, ts_ms: int) -> None:
        for fsm_key in list(self._fsms.keys()):
            fsm = self._fsms[fsm_key]
            if fsm.state != "COOLDOWN":
                continue
            assoc_cam = fsm.primary_cam_id or self._fsm_last_cam.get(fsm_key)
            if assoc_cam != cam_id and not any(m_cam == cam_id for m_cam, _ in fsm.members):
                continue
            conf_ms = self._fsm_confirm_ms.get(fsm_key, 0)
            _, resolved_id = fsm.evaluate(
                ts_ms,
                conf_ms,
                self._config.cooldown_ms,
                is_cam_muted=self._is_camera_muted_unlocked,
            )
            if resolved_id is not None:
                self._record_resolved_from_fsm_unlocked(fsm, resolved_id)
            if fsm.state == "IDLE" and not fsm.members:
                del self._fsms[fsm_key]
                self._fsm_last_cam.pop(fsm_key, None)
                self._fsm_confirm_ms.pop(fsm_key, None)

    def _cleanup_removed_zones(self, cam_id: str, removed_zone_ids: set[str]) -> None:
        for state_map in (
            self._parking_states,
            self._intrusion_poly_states,
            self._fence_states,
            self._loitering_states,
            self._abandoned_states,
        ):
            for key in [k for k in state_map if k[0] == cam_id and k[2] in removed_zone_ids]:
                del state_map[key]

        for fsm_key in list(self._fsms.keys()):
            if fsm_key[3] in removed_zone_ids:
                fsm = self._fsms[fsm_key]
                for m_key in [mk for mk in fsm.members if mk[0] == cam_id]:
                    del fsm.members[m_key]
                if not fsm.members:
                    zone_active_elsewhere = any(
                        z.zone_id == fsm_key[3] and z.enabled
                        for zones in self._camera_rois.values()
                        for z in zones
                    )
                    if fsm.state in ("IDLE", "PENDING") or not zone_active_elsewhere:
                        if fsm.alert_id is not None or fsm.superseded_alert_ids:
                            self._record_resolved_from_fsm_unlocked(fsm, fsm.alert_id)
                        del self._fsms[fsm_key]
                        self._fsm_last_cam.pop(fsm_key, None)
                        self._fsm_confirm_ms.pop(fsm_key, None)
                    elif fsm.state == "CONFIRMED":
                        conf_ms = self._fsm_confirm_ms.get(fsm_key, 0)
                        _, resolved_id = fsm.evaluate(
                            self._latest_ts_ms,
                            conf_ms,
                            self._config.cooldown_ms,
                            is_cam_muted=self._is_camera_muted_unlocked,
                        )
                        if resolved_id is not None:
                            self._record_resolved_from_fsm_unlocked(fsm, resolved_id)

    def _record_owner_sample_unlocked(
        self,
        cam_id: str,
        ts_ms: int,
        global_id: str,
        world_xy: tuple[float, float] | None,
        foot_xy: tuple[float, float] | None,
    ) -> None:
        win_ms = max(
            10_000,
            round(self._config.abandoned_owner_history_window_sec * 1000.0) * 2,
        )
        hist = self._owner_history.setdefault(cam_id, deque())
        sample = _OwnerHistorySample(
            ts_ms=ts_ms,
            global_id=global_id,
            world_xy=world_xy,
            foot_xy=foot_xy,
        )
        hist.append(sample)
        cutoff = ts_ms - win_ms
        while hist and hist[0].ts_ms < cutoff:
            hist.popleft()
        self._latest_owner_state.setdefault(cam_id, {})[global_id] = sample

    def _record_alert_for_storm_unlocked(self, cam_id: str, ts_ms: int) -> bool:
        times = self._cam_alert_times.setdefault(cam_id, deque())
        times.append(ts_ms)
        cutoff = ts_ms - 60_000
        while times and times[0] < cutoff:
            times.popleft()

        if len(times) >= self._config.max_alerts_per_min_per_cam:
            already_muted = self._is_camera_muted_unlocked(cam_id, ts_ms)
            self._muted_until_ms[cam_id] = ts_ms + self._config.auto_mute_cooldown_ms
            if not already_muted:
                _LOGGER.warning(
                    "Alert storm auto-mute activated for camera",
                    cam_id=cam_id,
                    error_code=ErrorCode.CV_RULE_001,
                    context={
                        "alerts_in_window": len(times),
                        "max_alerts_per_min_per_cam": self._config.max_alerts_per_min_per_cam,
                        "muted_until_ms": self._muted_until_ms[cam_id],
                    },
                )
                return True
        return False

    def _is_camera_muted_unlocked(self, cam_id: str, ts_ms: int) -> bool:
        muted_until = self._muted_until_ms.get(cam_id)
        if muted_until is None:
            return False
        if ts_ms < muted_until:
            return True
        del self._muted_until_ms[cam_id]
        return False

    def _resolve_gid_unlocked(self, gid: str, now_ms: int) -> str:
        cur = gid
        visited: list[str] = []
        seen: set[str] = set()
        while cur in self._rebound_aliases:
            if cur in seen:
                break
            seen.add(cur)
            nxt, alias_ts = self._rebound_aliases[cur]
            if now_ms - alias_ts > self._config.rebound_alias_ttl_ms:
                del self._rebound_aliases[cur]
                break
            visited.append(cur)
            cur = nxt
        for alias in visited:
            if alias in self._rebound_aliases:
                _, alias_ts = self._rebound_aliases[alias]
                self._rebound_aliases[alias] = (cur, alias_ts)
        return cur

    def _prune_rebound_aliases_unlocked(self, now_ms: int) -> None:
        ttl = self._config.rebound_alias_ttl_ms
        expired = [k for k, (_, ts) in self._rebound_aliases.items() if now_ms - ts > ttl]
        for k in expired:
            del self._rebound_aliases[k]

    def _make_fsm_key(
        self,
        global_id: str,
        cam_id: str,
        local_id: int | str,
        rule_type: Any,
        zone_id: str,
    ) -> FSMKey:
        subject_key = global_id if self._config.dedup_cross_cam else f"{cam_id}:{local_id}"
        return (self._config.dedup_cross_cam, subject_key, rule_type, zone_id)

    def _zone_confirm_ms(self, zone: ZoneROI, default_sec: float) -> int:
        val = float(zone.params.get("confirm_sec", default_sec))
        return max(0, round(val * 1000.0))

    def _zone_accepts_class(self, zone: ZoneROI, cls_lower: str) -> bool:
        if zone.target_classes is not None:
            return cls_lower in {c.lower() for c in zone.target_classes}
        if zone.zone_type == "no_parking":
            return cls_lower in {c.lower() for c in self._config.parking_target_classes}
        if zone.zone_type in ("restricted_zone", "virtual_fence"):
            return cls_lower in {c.lower() for c in self._config.intrusion_target_classes}
        if zone.zone_type == "sensitive_zone":
            return cls_lower in {c.lower() for c in self._config.loitering_target_classes}
        if zone.zone_type == "abandon_zone":
            return cls_lower in {c.lower() for c in self._config.abandoned_target_classes}
        return True

    def _parking_class_set(self, zone: ZoneROI) -> set[str]:
        if zone.target_classes is not None:
            return {c.lower() for c in zone.target_classes}
        return {c.lower() for c in self._config.parking_target_classes}

    def _abandoned_target_class_set(self, zone: ZoneROI) -> set[str]:
        if zone.target_classes is not None:
            return {c.lower() for c in zone.target_classes}
        return {c.lower() for c in self._config.abandoned_target_classes}

    def _owner_class_set(self) -> set[str]:
        return {c.lower() for c in self._config.abandoned_owner_classes}


def load_rule_config(path: Path | str) -> RuleEngineConfig:
    """Load RuleEngineConfig and validated camera ZoneROIs from a YAML file."""
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Rule config YAML not found: {yaml_path}")

    try:
        parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise AppError(
            ErrorCode.CV_RULE_002,
            f"Failed to parse rule config YAML {yaml_path}: {exc}",
            details={"path": str(yaml_path)},
        ) from exc

    if not isinstance(parsed, Mapping):
        raise AppError(
            ErrorCode.CV_RULE_002,
            f"Rule config root must be a mapping, got {type(parsed).__name__}",
            details={"path": str(yaml_path)},
        )

    persistence = parsed.get("persistence", {}) or {}
    hysteresis = parsed.get("hysteresis", {}) or {}
    dedup = parsed.get("dedup_and_storm", {}) or {}
    rules = parsed.get("rules", {}) or {}
    ip_cfg = rules.get("illegal_parking", {}) or {}
    intr_cfg = rules.get("intrusion", {}) or {}
    loit_cfg = rules.get("loitering", {}) or {}
    ab_cfg = rules.get("abandoned_object", {}) or {}

    cameras_raw = parsed.get("cameras", {}) or {}
    if not isinstance(cameras_raw, Mapping):
        raise AppError(
            ErrorCode.CV_RULE_002,
            "'cameras' in rule config must be a mapping",
            details={"path": str(yaml_path)},
        )

    cameras: dict[str, list[ZoneROI]] = {}
    for cam_id, raw_cam_entry in cameras_raw.items():
        if isinstance(raw_cam_entry, Mapping):
            raw_rois = raw_cam_entry.get("rois", [])
        elif isinstance(raw_cam_entry, Sequence) and not isinstance(raw_cam_entry, (str, bytes)):
            raw_rois = raw_cam_entry
        else:
            raise AppError(
                ErrorCode.CV_RULE_002,
                f"Camera ROI list for {cam_id!r} must be a list or mapping with 'rois'",
                details={"cam_id": str(cam_id)},
            )

        rois_out: list[ZoneROI] = []
        seen_ids: set[str] = set()
        for raw_roi in raw_rois:
            if not isinstance(raw_roi, Mapping):
                raise AppError(
                    ErrorCode.CV_RULE_002,
                    f"ROI entry for {cam_id!r} must be a mapping",
                    details={"cam_id": str(cam_id)},
                )
            schema = ZoneROISchema.model_validate(raw_roi)
            zone = ZoneROI.from_schema(schema)
            if zone.zone_id in seen_ids:
                raise AppError(
                    ErrorCode.CV_RULE_002,
                    f"Duplicate zone_id {zone.zone_id!r} for camera {cam_id!r}",
                    details={"cam_id": str(cam_id), "zone_id": zone.zone_id},
                )
            seen_ids.add(zone.zone_id)
            rois_out.append(zone)
        cameras[str(cam_id)] = rois_out

    return RuleEngineConfig(
        min_persist_frames=int(persistence.get("min_persist_frames", 10)),
        min_persist_ms=int(persistence.get("min_persist_ms", 800)),
        enter_hysteresis=int(hysteresis.get("enter_hysteresis", 2)),
        exit_hysteresis=int(hysteresis.get("exit_hysteresis", 3)),
        cooldown_sec=float(hysteresis.get("cooldown_sec", 30.0)),
        dedup_cross_cam=bool(dedup.get("dedup_cross_cam", True)),
        max_alerts_per_min_per_cam=int(dedup.get("max_alerts_per_min_per_cam", 20)),
        auto_mute_cooldown_sec=float(dedup.get("auto_mute_cooldown_sec", 60.0)),
        rebound_alias_ttl_sec=float(dedup.get("rebound_alias_ttl_sec", 600.0)),
        parking_confirm_sec=float(ip_cfg.get("confirm_sec", 30.0)),
        parking_displacement_window_sec=float(ip_cfg.get("displacement_window_sec", 5.0)),
        parking_max_displacement_m=float(ip_cfg.get("max_displacement_m", 0.8)),
        parking_max_displacement_px=float(ip_cfg.get("max_displacement_px", 15.0)),
        parking_max_anchor_drift_m=float(ip_cfg.get("max_anchor_drift_m", 2.0)),
        parking_max_anchor_drift_px=float(ip_cfg.get("max_anchor_drift_px", 40.0)),
        parking_ambient_radius_m=float(ip_cfg.get("ambient_radius_m", 25.0)),
        parking_ambient_radius_px=float(ip_cfg.get("ambient_radius_px", 350.0)),
        parking_stopped_neighbor_radius_m=float(ip_cfg.get("stopped_neighbor_radius_m", 20.0)),
        parking_stopped_neighbor_radius_px=float(ip_cfg.get("stopped_neighbor_radius_px", 280.0)),
        parking_min_ambient_tracks=int(ip_cfg.get("min_ambient_tracks", 2)),
        parking_min_stopped_neighbors=int(ip_cfg.get("min_stopped_neighbors", 2)),
        parking_congestion_speed_mps=float(ip_cfg.get("congestion_speed_mps", 1.0)),
        parking_congestion_speed_pxps=float(ip_cfg.get("congestion_speed_pxps", 12.0)),
        parking_stopped_speed_mps=float(ip_cfg.get("stopped_speed_mps", 0.5)),
        parking_stopped_speed_pxps=float(ip_cfg.get("stopped_speed_pxps", 6.0)),
        parking_neighbor_min_history_ms=int(ip_cfg.get("neighbor_min_history_ms", 1000)),
        parking_target_classes=tuple(
            str(c) for c in ip_cfg.get("target_classes", ("car", "truck", "bus", "motorcycle"))
        ),
        intrusion_confirm_sec=float(intr_cfg.get("confirm_sec", 1.5)),
        intrusion_target_classes=tuple(
            str(c) for c in intr_cfg.get("target_classes", ("person",))
        ),
        loitering_confirm_sec=float(loit_cfg.get("confirm_sec", 45.0)),
        loitering_max_gap_sec=float(loit_cfg.get("max_gap_sec", 5.0)),
        loitering_max_step_dt_ms=int(loit_cfg.get("max_step_dt_ms", 2000)),
        loitering_target_classes=tuple(
            str(c) for c in loit_cfg.get("target_classes", ("person",))
        ),
        abandoned_confirm_sec=float(ab_cfg.get("confirm_sec", 20.0)),
        abandoned_min_separation_m=float(ab_cfg.get("min_separation_m", 3.0)),
        abandoned_min_separation_px=float(ab_cfg.get("min_separation_px", 60.0)),
        abandoned_owner_attach_dist_m=float(ab_cfg.get("owner_attach_dist_m", 2.5)),
        abandoned_owner_attach_dist_px=float(ab_cfg.get("owner_attach_dist_px", 90.0)),
        abandoned_owner_history_window_sec=float(ab_cfg.get("owner_history_window_sec", 10.0)),
        abandoned_require_prior_owner=bool(ab_cfg.get("require_prior_owner", True)),
        abandoned_owner_classes=tuple(
            str(c) for c in ab_cfg.get("owner_classes", ("person",))
        ),
        abandoned_target_classes=tuple(
            str(c)
            for c in ab_cfg.get(
                "target_classes", ("suitcase", "backpack", "handbag", "box", "package")
            )
        ),
        abandoned_cross_cam_dedup_radius_m=float(ab_cfg.get("cross_cam_dedup_radius_m", 2.5)),
        abandoned_candidate_stale_ms=int(ab_cfg.get("candidate_stale_ms", 5000)),
        cameras=cameras,
    )
