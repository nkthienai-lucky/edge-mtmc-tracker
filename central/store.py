"""In-memory sliding-window track store with closed-track tombstones and TTL eviction."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from common.errors import AppError, ErrorCode
from common.schemas import (
    CoordSpace,
    EdgeHeartbeatEvent,
    GlobalTrackItem,
    LiveMapSnapshot,
    LiveMapTrackItem,
    TrackletClosedEvent,
    TrackletUpdateEvent,
)

MAX_TRAIL_POINTS = 30


def _default_clock_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass(slots=True)
class CentralTrackRecord:
    """In-memory state for a single active global track in M1."""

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


class TrackStore:
    """Thread-safe RAM sliding-window store with tombstone protection against late updates."""

    def __init__(
        self,
        track_ttl_ms: int = 60_000,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        if track_ttl_ms < 0:
            raise ValueError(f"track_ttl_ms must be >= 0, got {track_ttl_ms}")
        self._track_ttl_ms = track_ttl_ms
        self._clock_ms = clock_ms if clock_ms is not None else _default_clock_ms
        self._lock = threading.RLock()

        self.active_tracks: dict[tuple[str, int], CentralTrackRecord] = {}
        self.closed_tombstones: dict[tuple[str, int], int] = {}
        self._tombstone_recorded_ms: dict[tuple[str, int], int] = {}
        self.last_heartbeat_by_edge: dict[str, EdgeHeartbeatEvent] = {}
        self.last_heartbeat_skew_ms: dict[str, int] = {}

    @property
    def active_count(self) -> int:
        """Return the number of currently active global tracks."""
        with self._lock:
            return len(self.active_tracks)

    def apply_update(self, ev: TrackletUpdateEvent) -> None:
        """Insert or update active tracklets, dropping updates blocked by closed tombstones."""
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

                if obj.world_xy is not None:
                    point = [float(obj.world_xy[0]), float(obj.world_xy[1])]
                    coord_space: CoordSpace = "world"
                else:
                    point = [float(obj.foot_xy[0]), float(obj.foot_xy[1])]
                    coord_space = "pixel"

                rec = self.active_tracks.get(key)
                if rec is None:
                    trail: deque[list[float]] = deque(maxlen=MAX_TRAIL_POINTS)
                    trail.append(point)
                    self.active_tracks[key] = CentralTrackRecord(
                        global_id=f"{ev.cam_id}:{obj.local_id}",
                        cam_id=ev.cam_id,
                        local_id=obj.local_id,
                        cls_id=obj.cls_id,
                        cls_name=obj.cls_name,
                        status="active",
                        cam_history=[ev.cam_id],
                        trail=trail,
                        coord_space=coord_space,
                        last_seen_ms=ev.ts_ms,
                        received_ms=now_ms,
                    )
                    continue

                if ev.ts_ms < rec.last_seen_ms:
                    continue

                rec.cls_id = obj.cls_id
                rec.cls_name = obj.cls_name
                rec.coord_space = coord_space
                rec.last_seen_ms = ev.ts_ms
                rec.received_ms = now_ms
                if not rec.cam_history or rec.cam_history[-1] != ev.cam_id:
                    rec.cam_history.append(ev.cam_id)
                rec.trail.append(point)

    def apply_closed(self, ev: TrackletClosedEvent) -> None:
        """Remove an active tracklet and record a tombstone blocking late updates."""
        with self._lock:
            key = (ev.cam_id, ev.local_id)
            rec = self.active_tracks.get(key)
            if rec is not None:
                if rec.last_seen_ms > ev.end_ts_ms:
                    return
                del self.active_tracks[key]
            prev_end = self.closed_tombstones.get(key)
            self.closed_tombstones[key] = (
                ev.end_ts_ms if prev_end is None else max(prev_end, ev.end_ts_ms)
            )
            self._tombstone_recorded_ms[key] = self._clock_ms()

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
        """Evict active tracks and closed tombstones that exceeded track_ttl_ms."""
        with self._lock:
            now_ms = self._clock_ms()
            expired_tracks = [
                key
                for key, rec in self.active_tracks.items()
                if now_ms - rec.received_ms > self._track_ttl_ms
            ]
            for key in expired_tracks:
                del self.active_tracks[key]

            expired_tombstones = [
                key
                for key, rec_ms in self._tombstone_recorded_ms.items()
                if now_ms - rec_ms > self._track_ttl_ms
            ]
            for key in expired_tombstones:
                self.closed_tombstones.pop(key, None)
                self._tombstone_recorded_ms.pop(key, None)

            return len(expired_tracks)

    def query_tracks(
        self,
        status: str = "active",
        cls: str | None = None,
        since_ms: int | None = None,
    ) -> list[GlobalTrackItem]:
        """Query tracks matching optional class and timestamp filters."""
        if status != "active":
            raise AppError(
                ErrorCode.CV_API_001,
                f"Unsupported status filter {status!r}; only 'active' is supported in M1",
                details={"status": status},
            )

        with self._lock:
            records = sorted(self.active_tracks.values(), key=lambda r: r.global_id)
            items: list[GlobalTrackItem] = []
            for rec in records:
                if cls is not None and rec.cls_name != cls:
                    continue
                if since_ms is not None and rec.last_seen_ms < since_ms:
                    continue
                items.append(
                    GlobalTrackItem(
                        global_id=rec.global_id,
                        cls_name=rec.cls_name,
                        status=rec.status,
                        cam_history=list(rec.cam_history),
                        world_path=[list(pt) for pt in rec.trail],
                        coord_space=rec.coord_space,
                        last_seen_ms=rec.last_seen_ms,
                    )
                )
            return items

    def build_ws_snapshot(self) -> LiveMapSnapshot:
        """Build a real-time 2D tactical map snapshot of all active tracks."""
        with self._lock:
            now_ms = self._clock_ms()
            records = sorted(self.active_tracks.values(), key=lambda r: r.global_id)
            active_items = [
                LiveMapTrackItem(
                    global_id=rec.global_id,
                    cls_name=rec.cls_name,
                    cam_id=rec.cam_id,
                    world_xy=list(rec.trail[-1]) if rec.trail else None,
                    trail=[list(pt) for pt in rec.trail],
                    coord_space=rec.coord_space,
                )
                for rec in records
            ]
            return LiveMapSnapshot(
                ts_ms=now_ms,
                active_tracks=active_items,
                new_alerts=[],
            )
