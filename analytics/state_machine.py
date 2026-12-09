"""2-tier anti-false-alarm state machine primitives for Smart City analytics."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from analytics.geometry import ZoneROI
from common.schemas import AlertRuleType, AlertState, CoordSpace

FSMState = Literal["IDLE", "PENDING", "CONFIRMED", "COOLDOWN", "RESOLVED"]
MemberKey = tuple[str, int | str]
FSMKey = tuple[bool, str, AlertRuleType, str]

_FSM_STATE_PRIORITY: dict[FSMState, int] = {
    "IDLE": 0,
    "RESOLVED": 1,
    "PENDING": 2,
    "COOLDOWN": 3,
    "CONFIRMED": 4,
}


def _finite_point(pt: tuple[float, float] | None) -> tuple[float, float] | None:
    if pt is None:
        return None
    x, y = float(pt[0]), float(pt[1])
    if math.isfinite(x) and math.isfinite(y):
        return (x, y)
    return None


@dataclass(slots=True)
class RuleObservation:
    """Normalized per-frame tracklet observation consumed by RuleEngine."""

    global_id: str
    cam_id: str
    local_id: int
    cls_name: str
    ts_ms: int
    foot_xy: tuple[float, float] | None = None
    world_xy: tuple[float, float] | None = None
    coord_space: CoordSpace = "pixel"
    bbox_xywh: tuple[float, float, float, float] | None = None
    is_occluded: bool = False
    frame_id: int | None = None

    def point_for_zone(self, zone: ZoneROI) -> tuple[float, float] | None:
        """Select coordinates strictly matching the ROI's coordinate space (no mixing)."""
        if zone.coord_space == "world":
            return _finite_point(self.world_xy)
        return _finite_point(self.foot_xy)


@dataclass(slots=True)
class AlertRecord:
    """Confirmed Smart City rule alert emitted by RuleEngine."""

    alert_id: str
    rule_type: AlertRuleType
    severity: str
    global_id: str
    cam_id: str
    zone_id: str
    state: AlertState = "CONFIRMED"
    triggered_ts_ms: int = 0
    confirmed_ts_ms: int = 0
    dwell_sec: float | None = None
    evidence_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RuleEngineConfig:
    """Configuration thresholds and camera ROIs for the 3-layer RuleEngine."""

    # Layer 1: Track Persistence Gate
    min_persist_frames: int = 10
    min_persist_ms: int = 800

    # Layer 2: Temporal Hysteresis & Cooldown
    enter_hysteresis: int = 2
    exit_hysteresis: int = 3
    cooldown_sec: float = 30.0

    # Layer 3: Cross-Cam Dedup & Storm Protection (CV_RULE_001)
    dedup_cross_cam: bool = True
    max_alerts_per_min_per_cam: int = 20
    auto_mute_cooldown_sec: float = 60.0
    rebound_alias_ttl_sec: float = 600.0

    # Rule 1: IllegalParking
    parking_confirm_sec: float = 30.0
    parking_displacement_window_sec: float = 5.0
    parking_max_displacement_m: float = 0.8
    parking_max_displacement_px: float = 15.0
    parking_max_anchor_drift_m: float = 2.0
    parking_max_anchor_drift_px: float = 40.0
    parking_ambient_radius_m: float = 25.0
    parking_ambient_radius_px: float = 350.0
    parking_stopped_neighbor_radius_m: float = 20.0
    parking_stopped_neighbor_radius_px: float = 280.0
    parking_min_ambient_tracks: int = 2
    parking_min_stopped_neighbors: int = 2
    parking_congestion_speed_mps: float = 1.0
    parking_congestion_speed_pxps: float = 12.0
    parking_stopped_speed_mps: float = 0.5
    parking_stopped_speed_pxps: float = 6.0
    parking_neighbor_min_history_ms: int = 1000
    parking_target_classes: tuple[str, ...] = ("car", "truck", "bus", "motorcycle")

    # Rule 2: Intrusion (restricted_zone & virtual_fence)
    intrusion_confirm_sec: float = 1.5
    intrusion_target_classes: tuple[str, ...] = ("person",)

    # Rule 3: Loitering (sensitive_zone)
    loitering_confirm_sec: float = 45.0
    loitering_max_gap_sec: float = 5.0
    loitering_max_step_dt_ms: int = 2000
    loitering_target_classes: tuple[str, ...] = ("person",)

    # Rule 4: AbandonedObject (abandon_zone)
    abandoned_confirm_sec: float = 20.0
    abandoned_min_separation_m: float = 3.0
    abandoned_min_separation_px: float = 60.0
    abandoned_owner_attach_dist_m: float = 2.5
    abandoned_owner_attach_dist_px: float = 90.0
    abandoned_owner_history_window_sec: float = 10.0
    abandoned_require_prior_owner: bool = True
    abandoned_owner_classes: tuple[str, ...] = ("person",)
    abandoned_target_classes: tuple[str, ...] = (
        "suitcase",
        "backpack",
        "handbag",
        "box",
        "package",
    )
    abandoned_cross_cam_dedup_radius_m: float = 2.5
    abandoned_candidate_stale_ms: int = 5000

    # Loaded ROIs per cam_id
    cameras: dict[str, list[ZoneROI]] = field(default_factory=dict)

    @property
    def cooldown_ms(self) -> int:
        """Cooldown duration in milliseconds."""
        return max(0, round(self.cooldown_sec * 1000.0))

    @property
    def auto_mute_cooldown_ms(self) -> int:
        """Storm auto-mute cooldown in milliseconds."""
        return max(0, round(self.auto_mute_cooldown_sec * 1000.0))

    @property
    def rebound_alias_ttl_ms(self) -> int:
        """Retention window for rebound global_id aliases in milliseconds."""
        return max(0, round(self.rebound_alias_ttl_sec * 1000.0))


@dataclass(slots=True)
class _TrackPersistenceState:
    first_seen_ms: int
    last_ts_ms: int
    obs_count: int


class PersistenceTracker:
    """Layer-1 persistence gate keyed strictly per (cam_id, local_id)."""

    def __init__(self, min_frames: int = 10, min_ms: int = 800) -> None:
        self.min_frames = max(1, int(min_frames))
        self.min_ms = max(0, int(min_ms))
        self._tracks: dict[tuple[str, int], _TrackPersistenceState] = {}

    def update(self, cam_id: str, local_id: int, ts_ms: int) -> bool:
        """Record an observation for (cam_id, local_id) and return persistence status."""
        key = (cam_id, local_id)
        entry = self._tracks.get(key)
        if entry is None:
            self._tracks[key] = _TrackPersistenceState(
                first_seen_ms=ts_ms,
                last_ts_ms=ts_ms,
                obs_count=1,
            )
        elif ts_ms > entry.last_ts_ms:
            entry.last_ts_ms = ts_ms
            entry.obs_count += 1
        return self.is_persistent(cam_id, local_id, ts_ms)

    def is_persistent(self, cam_id: str, local_id: int, ts_ms: int | None = None) -> bool:
        """Return True iff the single-camera tracklet meets frame count OR age criteria."""
        entry = self._tracks.get((cam_id, local_id))
        if entry is None:
            return False
        ref_ts = entry.last_ts_ms if ts_ms is None else max(entry.last_ts_ms, ts_ms)
        return entry.obs_count >= self.min_frames or (ref_ts - entry.first_seen_ms) >= self.min_ms

    def remove(self, cam_id: str, local_id: int) -> None:
        """Clear persistence state when a tracklet closes so reused IDs start fresh."""
        self._tracks.pop((cam_id, local_id), None)

    def clear(self) -> None:
        """Remove all tracked persistence records."""
        self._tracks.clear()


@dataclass(slots=True)
class MemberProgress:
    """Per-tracklet rule contribution inside a GlobalDedupFSM."""

    cam_id: str
    local_id: int | str
    active: bool = False
    progress_ms: int = 0
    triggered_ts_ms: int | None = None
    reset_requested: bool = False
    last_ts_ms: int = 0
    evidence_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GlobalDedupFSM:
    """Layer-2/3 cross-camera deduplicated alert FSM aggregating tracklet members."""

    fsm_key: FSMKey
    rule_type: AlertRuleType
    severity: str
    global_id: str
    zone_id: str
    state: FSMState = "IDLE"
    members: dict[MemberKey, MemberProgress] = field(default_factory=dict)
    triggered_ts_ms: int | None = None
    confirmed_ts_ms: int | None = None
    cooldown_until_ms: int | None = None
    alert_id: str | None = None
    superseded_alert_ids: list[str] = field(default_factory=list)
    primary_cam_id: str | None = None
    anchor_world_xy: tuple[float, float] | None = None

    @property
    def global_condition(self) -> bool:
        """Return True when at least one camera tracklet member is actively violating."""
        return any(member.active for member in self.members.values())

    def evaluate(
        self,
        ts_ms: int,
        confirm_threshold_ms: int,
        cooldown_ms: int,
        *,
        is_cam_muted: Callable[[str, int], bool] | None = None,
    ) -> tuple[AlertRecord | None, str | None]:
        """Advance FSM state at ts_ms, returning (new_alert, resolved_alert_id)."""
        active_members = [m for m in self.members.values() if m.active]
        any_active = bool(active_members)
        resolved_alert_id: str | None = None

        if self.state == "IDLE" and any_active:
            self.state = "PENDING"
            triggers = [m.triggered_ts_ms for m in active_members if m.triggered_ts_ms is not None]
            self.triggered_ts_ms = min(triggers) if triggers else ts_ms

        if self.state == "PENDING":
            if not any_active:
                if not self.members or all(m.reset_requested for m in self.members.values()):
                    self.state = "IDLE"
                    self.triggered_ts_ms = None
                    self._prune_reset_members()
                return (None, None)

            triggers = [m.triggered_ts_ms for m in active_members if m.triggered_ts_ms is not None]
            if triggers:
                cand_trig = min(triggers)
                self.triggered_ts_ms = (
                    cand_trig if self.triggered_ts_ms is None else min(self.triggered_ts_ms, cand_trig)
                )

            best = max(active_members, key=lambda m: (m.progress_ms, -m.last_ts_ms))
            if best.progress_ms >= confirm_threshold_ms:
                if is_cam_muted is not None and is_cam_muted(best.cam_id, ts_ms):
                    return (None, None)
                self.state = "CONFIRMED"
                self.confirmed_ts_ms = ts_ms
                self.primary_cam_id = best.cam_id
                self.alert_id = f"alt_{uuid4().hex[:16]}"
                trig_ts = self.triggered_ts_ms if self.triggered_ts_ms is not None else ts_ms
                dwell_sec = round(max(0, best.progress_ms) / 1000.0, 3)
                meta = dict(best.evidence_meta)
                meta.setdefault("dwell_sec", dwell_sec)
                alert = AlertRecord(
                    alert_id=self.alert_id,
                    rule_type=self.rule_type,
                    severity=self.severity,
                    global_id=self.global_id,
                    cam_id=best.cam_id,
                    zone_id=self.zone_id,
                    state="CONFIRMED",
                    triggered_ts_ms=trig_ts,
                    confirmed_ts_ms=ts_ms,
                    dwell_sec=dwell_sec,
                    evidence_meta=meta,
                )
                return (alert, None)
            return (None, None)

        if self.state == "CONFIRMED":
            if not any_active:
                self.state = "COOLDOWN"
                self.cooldown_until_ms = ts_ms + cooldown_ms
            return (None, None)

        if self.state == "COOLDOWN":
            if self.cooldown_until_ms is not None and ts_ms >= self.cooldown_until_ms:
                resolved_alert_id = self.alert_id
                self.alert_id = None
                self.confirmed_ts_ms = None
                self.cooldown_until_ms = None
                self.triggered_ts_ms = None
                if any_active:
                    self.state = "PENDING"
                    triggers = [
                        m.triggered_ts_ms for m in active_members if m.triggered_ts_ms is not None
                    ]
                    self.triggered_ts_ms = min(triggers) if triggers else ts_ms
                else:
                    self.state = "IDLE"
                    self._prune_reset_members()
                return (None, resolved_alert_id)
            return (None, None)

        self._prune_reset_members()
        return (None, None)

    def _prune_reset_members(self) -> None:
        stale_keys = [
            key
            for key, member in self.members.items()
            if not member.active and member.reset_requested
        ]
        for key in stale_keys:
            del self.members[key]

    def merge_from(self, other: GlobalDedupFSM) -> None:
        """Merge another FSM into this one during MTMC global_id rebinding without duplicates."""
        for m_key, m_prog in other.members.items():
            existing = self.members.get(m_key)
            if (
                existing is None
                or (m_prog.active and not existing.active)
                or (
                    m_prog.active == existing.active and m_prog.progress_ms > existing.progress_ms
                )
            ):
                self.members[m_key] = m_prog

        if _FSM_STATE_PRIORITY[other.state] > _FSM_STATE_PRIORITY[self.state]:
            self.state = other.state

        if other.triggered_ts_ms is not None:
            self.triggered_ts_ms = (
                other.triggered_ts_ms
                if self.triggered_ts_ms is None
                else min(self.triggered_ts_ms, other.triggered_ts_ms)
            )
        if other.confirmed_ts_ms is not None:
            self.confirmed_ts_ms = (
                other.confirmed_ts_ms
                if self.confirmed_ts_ms is None
                else min(self.confirmed_ts_ms, other.confirmed_ts_ms)
            )
        if other.cooldown_until_ms is not None:
            self.cooldown_until_ms = (
                other.cooldown_until_ms
                if self.cooldown_until_ms is None
                else max(self.cooldown_until_ms, other.cooldown_until_ms)
            )
        for sid in other.superseded_alert_ids:
            if sid != self.alert_id and sid not in self.superseded_alert_ids:
                self.superseded_alert_ids.append(sid)
        if other.alert_id is not None:
            if self.alert_id is None:
                self.alert_id = other.alert_id
            elif other.alert_id != self.alert_id and other.alert_id not in self.superseded_alert_ids:
                self.superseded_alert_ids.append(other.alert_id)
        if self.primary_cam_id is None and other.primary_cam_id is not None:
            self.primary_cam_id = other.primary_cam_id
        if self.anchor_world_xy is None and other.anchor_world_xy is not None:
            self.anchor_world_xy = other.anchor_world_xy
