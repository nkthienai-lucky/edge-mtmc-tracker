"""Warm SQLite WAL persistence layer for cameras/ROIs, global tracks, tracklets, and alerts."""

from __future__ import annotations

import json
import sqlite3
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cv_edge_sdk.observability import AppError as SdkAppError
from cv_edge_sdk.runtime import SQLiteWalConnection

from common.errors import P1_ERROR_REGISTRY, AppError, ErrorCode, wrap_sdk_error
from common.schemas import AlertItem, AlertState, ZoneROISchema

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cameras (
    cam_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    zone_type TEXT NOT NULL,
    homography_3x3 TEXT,
    rois_polygon TEXT NOT NULL,
    target_fps REAL NOT NULL,
    updated_ts_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS global_tracks (
    global_id TEXT PRIMARY KEY,
    cls_name TEXT NOT NULL,
    first_seen_ms INTEGER NOT NULL,
    last_seen_ms INTEGER NOT NULL,
    last_cam_id TEXT NOT NULL,
    attributes TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS local_tracklets (
    tracklet_uid TEXT PRIMARY KEY,
    cam_id TEXT NOT NULL,
    local_id INTEGER NOT NULL,
    global_id TEXT NOT NULL REFERENCES global_tracks(global_id),
    cls_name TEXT NOT NULL,
    start_ts_ms INTEGER NOT NULL,
    end_ts_ms INTEGER NOT NULL,
    keyframe_count INTEGER NOT NULL,
    best_quality_score REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_local_tracklets_global_id
    ON local_tracklets (global_id);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    rule_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    global_id TEXT NOT NULL REFERENCES global_tracks(global_id),
    cam_id TEXT NOT NULL,
    zone_id TEXT NOT NULL,
    state TEXT NOT NULL,
    triggered_ts_ms INTEGER NOT NULL,
    confirmed_ts_ms INTEGER NOT NULL,
    acked_ts_ms INTEGER,
    ack_note TEXT,
    dwell_sec REAL,
    evidence_meta TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_alerts_rule_state_ts
    ON alerts (rule_type, state, confirmed_ts_ms DESC);

CREATE INDEX IF NOT EXISTS idx_alerts_cam_id
    ON alerts (cam_id);

CREATE INDEX IF NOT EXISTS idx_alerts_global_id
    ON alerts (global_id);
"""


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _read_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _serialize_roi(roi: Any) -> dict[str, Any]:
    if isinstance(roi, ZoneROISchema):
        return roi.model_dump(mode="json")
    if isinstance(roi, Mapping):
        return ZoneROISchema.model_validate(roi).model_dump(mode="json")
    schema = ZoneROISchema(
        zone_id=str(roi.zone_id),
        zone_type=roi.zone_type,
        coord_space=getattr(roi, "coord_space", "world"),
        vertices=[[float(pt[0]), float(pt[1])] for pt in roi.vertices],
        target_classes=list(roi.target_classes) if roi.target_classes is not None else None,
        enabled=bool(getattr(roi, "enabled", True)),
        params=dict(getattr(roi, "params", {})),
    )
    return schema.model_dump(mode="json")


def _encode_json_dict(value: Any) -> str:
    if value is None:
        return "{}"
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return json.dumps(dict(value))
    return json.dumps(value)


def _normalize_global_track_row(
    row: Any = None,
    *,
    global_id: str | None = None,
    cls_name: str | None = None,
    first_seen_ms: int | None = None,
    last_seen_ms: int | None = None,
    last_cam_id: str | None = None,
    attributes: dict[str, Any] | str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    if isinstance(row, str):
        gid = global_id or row
        row = None
    else:
        gid = global_id if global_id is not None else _read_field(row, "global_id")

    if not gid:
        raise ValueError("global_id is required")

    resolved_first = (
        first_seen_ms if first_seen_ms is not None else _read_field(row, "first_seen_ms", 0)
    )
    resolved_last = (
        last_seen_ms
        if last_seen_ms is not None
        else _read_field(row, "last_seen_ms", resolved_first)
    )
    resolved_cls = cls_name if cls_name is not None else _read_field(row, "cls_name", "unknown")
    resolved_cam = last_cam_id if last_cam_id is not None else _read_field(row, "last_cam_id", "")
    resolved_attrs = attributes if attributes is not None else _read_field(row, "attributes", {})
    resolved_status = status if status is not None else _read_field(row, "status", "active")

    return {
        "global_id": str(gid),
        "cls_name": str(resolved_cls or "unknown"),
        "first_seen_ms": int(resolved_first),
        "last_seen_ms": max(int(resolved_first), int(resolved_last)),
        "last_cam_id": str(resolved_cam or ""),
        "attributes": _encode_json_dict(resolved_attrs),
        "status": str(resolved_status or "active"),
    }


def _normalize_local_tracklet_row(
    row: Any = None,
    *,
    tracklet_uid: str | None = None,
    cam_id: str | None = None,
    local_id: int | None = None,
    global_id: str | None = None,
    cls_name: str | None = None,
    start_ts_ms: int | None = None,
    end_ts_ms: int | None = None,
    keyframe_count: int | None = None,
    best_quality_score: float | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    uid = (
        tracklet_uid
        if tracklet_uid is not None
        else _read_field(row, "tracklet_uid") or _read_field(row, "tracklet_instance_uid")
    )
    if not uid:
        raise ValueError("tracklet_uid is required")

    resolved_cam = cam_id if cam_id is not None else _read_field(row, "cam_id")
    resolved_local = local_id if local_id is not None else _read_field(row, "local_id")
    resolved_gid = global_id if global_id is not None else _read_field(row, "global_id")
    if not resolved_cam or resolved_local is None or not resolved_gid:
        raise ValueError("cam_id, local_id, and global_id are required for local_tracklets")

    resolved_start = start_ts_ms if start_ts_ms is not None else _read_field(row, "start_ts_ms", 0)
    resolved_end = (
        end_ts_ms if end_ts_ms is not None else _read_field(row, "end_ts_ms", resolved_start)
    )
    resolved_cls = cls_name if cls_name is not None else _read_field(row, "cls_name", "unknown")
    resolved_kf = (
        keyframe_count if keyframe_count is not None else _read_field(row, "keyframe_count", 0)
    )
    resolved_qual = (
        best_quality_score
        if best_quality_score is not None
        else _read_field(row, "best_quality_score", 0.0)
    )
    resolved_status = status if status is not None else _read_field(row, "status", "active")

    return {
        "tracklet_uid": str(uid),
        "cam_id": str(resolved_cam),
        "local_id": int(resolved_local),
        "global_id": str(resolved_gid),
        "cls_name": str(resolved_cls or "unknown"),
        "start_ts_ms": int(resolved_start),
        "end_ts_ms": max(int(resolved_start), int(resolved_end)),
        "keyframe_count": int(resolved_kf),
        "best_quality_score": float(resolved_qual),
        "status": str(resolved_status or "active"),
    }


def _normalize_alert_item(alert: AlertItem | Mapping[str, Any] | Any) -> AlertItem:
    if isinstance(alert, AlertItem):
        return alert
    if isinstance(alert, Mapping):
        return AlertItem.model_validate(alert)
    evidence_meta = _read_field(alert, "evidence_meta", {})
    return AlertItem(
        alert_id=str(_read_field(alert, "alert_id")),
        rule_type=_read_field(alert, "rule_type"),
        severity=str(_read_field(alert, "severity")),
        global_id=str(_read_field(alert, "global_id")),
        cam_id=str(_read_field(alert, "cam_id")),
        zone_id=str(_read_field(alert, "zone_id")),
        state=_read_field(alert, "state", "CONFIRMED"),
        triggered_ts_ms=int(_read_field(alert, "triggered_ts_ms", 0)),
        confirmed_ts_ms=int(_read_field(alert, "confirmed_ts_ms", 0)),
        acked_ts_ms=_read_field(alert, "acked_ts_ms", None),
        ack_note=_read_field(alert, "ack_note", None),
        dwell_sec=_read_field(alert, "dwell_sec", None),
        evidence_meta=dict(evidence_meta) if isinstance(evidence_meta, Mapping) else {},
    )


def _row_to_alert_item(row: sqlite3.Row) -> AlertItem:
    raw_meta = row["evidence_meta"]
    parsed_meta = json.loads(raw_meta) if raw_meta else {}
    return AlertItem(
        alert_id=row["alert_id"],
        rule_type=row["rule_type"],
        severity=row["severity"],
        global_id=row["global_id"],
        cam_id=row["cam_id"],
        zone_id=row["zone_id"],
        state=row["state"],
        triggered_ts_ms=row["triggered_ts_ms"],
        confirmed_ts_ms=row["confirmed_ts_ms"],
        acked_ts_ms=row["acked_ts_ms"],
        ack_note=row["ack_note"],
        dwell_sec=row["dwell_sec"],
        evidence_meta=parsed_meta if isinstance(parsed_meta, dict) else {},
    )


class WarmDatabase:
    """Thread-safe SQLite WAL warm store for cameras, MTMC tracks, and Smart City alerts."""

    def __init__(self, db_path: str | Path = ":memory:", *, max_aliases: int = 10_000) -> None:
        if max_aliases < 1:
            raise ValueError(f"max_aliases must be >= 1, got {max_aliases}")
        raw_path = str(db_path)
        self.db_path = raw_path
        try:
            self._wal = SQLiteWalConnection(
                raw_path,
                busy_timeout_ms=5000,
                synchronous="NORMAL",
                foreign_keys=True,
                row_factory=sqlite3.Row,
                registry=P1_ERROR_REGISTRY,
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc

        self._lock = self._wal.lock
        self._closed = False
        self._max_aliases = int(max_aliases)
        self._rebound_aliases: OrderedDict[str, str] = OrderedDict()
        self._conn = self._wal.connection
        # Restore DEFERRED transactions so `with self._conn:` atomic blocks remain transactional.
        self._conn.isolation_level = "DEFERRED"
        with self._lock:
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def _require_open_unlocked(self) -> None:
        if self._closed:
            raise AppError(ErrorCode.CV_API_004, "WarmDatabase is closed")

    @property
    def rebound_aliases(self) -> dict[str, str]:
        """Return a snapshot of global_id merge aliases."""
        with self._lock:
            self._require_open_unlocked()
            return dict(self._rebound_aliases)

    def resolve_global_id(self, global_id: str) -> str:
        """Resolve any rebound old global_id through the alias chain."""
        with self._lock:
            self._require_open_unlocked()
            return self._resolve_global_id_unlocked(global_id)

    def _resolve_global_id_unlocked(self, global_id: str) -> str:
        curr = global_id
        seen: set[str] = set()
        while curr in self._rebound_aliases and curr not in seen:
            seen.add(curr)
            self._rebound_aliases.move_to_end(curr)
            curr = self._rebound_aliases[curr]
        return curr

    def _record_alias_unlocked(self, old_gid: str, new_gid: str) -> None:
        if old_gid == new_gid:
            return
        self._rebound_aliases[old_gid] = new_gid
        self._rebound_aliases.move_to_end(old_gid)
        for src, dst in list(self._rebound_aliases.items()):
            if dst == old_gid:
                self._rebound_aliases[src] = new_gid
        while len(self._rebound_aliases) > self._max_aliases:
            self._rebound_aliases.popitem(last=False)

    def _ensure_global_track_unlocked(
        self,
        global_id: str,
        *,
        cls_name: str,
        first_seen_ms: int,
        last_seen_ms: int,
        last_cam_id: str,
        status: str = "active",
    ) -> None:
        self._conn.execute(
            """
            INSERT OR IGNORE INTO global_tracks (
                global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id, attributes, status
            ) VALUES (?, ?, ?, ?, ?, '{}', ?)
            """,
            (
                global_id,
                cls_name,
                first_seen_ms,
                max(first_seen_ms, last_seen_ms),
                last_cam_id,
                status,
            ),
        )

    def _upsert_global_track_unlocked(self, fields: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT INTO global_tracks (
                global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id, attributes, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(global_id) DO UPDATE SET
                cls_name = CASE
                    WHEN excluded.cls_name != 'unknown' THEN excluded.cls_name
                    ELSE global_tracks.cls_name
                END,
                first_seen_ms = MIN(global_tracks.first_seen_ms, excluded.first_seen_ms),
                last_seen_ms = MAX(global_tracks.last_seen_ms, excluded.last_seen_ms),
                last_cam_id = CASE
                    WHEN excluded.last_seen_ms >= global_tracks.last_seen_ms
                         AND excluded.last_cam_id != ''
                        THEN excluded.last_cam_id
                    ELSE global_tracks.last_cam_id
                END,
                attributes = CASE
                    WHEN excluded.attributes != '{}' AND excluded.last_seen_ms >= global_tracks.last_seen_ms
                        THEN excluded.attributes
                    ELSE global_tracks.attributes
                END,
                status = CASE
                    WHEN global_tracks.status = 'closed'
                         AND excluded.status = 'active'
                         AND excluded.last_seen_ms <= global_tracks.last_seen_ms
                        THEN 'closed'
                    WHEN global_tracks.status = 'active'
                         AND excluded.status = 'closed'
                         AND excluded.last_seen_ms < global_tracks.last_seen_ms
                        THEN 'active'
                    ELSE excluded.status
                END
            """,
            (
                fields["global_id"],
                fields["cls_name"],
                fields["first_seen_ms"],
                fields["last_seen_ms"],
                fields["last_cam_id"],
                fields["attributes"],
                fields["status"],
            ),
        )

    def upsert_camera_rois(
        self,
        cam_id: str,
        rois: Sequence[ZoneROISchema | Mapping[str, Any] | Any],
        *,
        name: str | None = None,
        zone_type: str | None = None,
        homography_3x3: list[list[float]] | None = None,
        target_fps: float = 0.0,
        updated_ts_ms: int | None = None,
    ) -> None:
        """Persist the full ROI list (including empty []) for a camera."""
        serialized = [_serialize_roi(roi) for roi in rois]
        rois_json = json.dumps(serialized)
        h_json = json.dumps(homography_3x3) if homography_3x3 is not None else None
        ts_ms = _now_ms() if updated_ts_ms is None else int(updated_ts_ms)
        insert_name = name if name is not None else cam_id
        insert_zone_type = zone_type if zone_type is not None else "mixed"

        with self._lock:
            self._require_open_unlocked()
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO cameras (
                        cam_id, name, zone_type, homography_3x3, rois_polygon, target_fps, updated_ts_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cam_id) DO UPDATE SET
                        name = COALESCE(?, cameras.name),
                        zone_type = COALESCE(?, cameras.zone_type),
                        homography_3x3 = COALESCE(excluded.homography_3x3, cameras.homography_3x3),
                        rois_polygon = excluded.rois_polygon,
                        target_fps = CASE
                            WHEN excluded.target_fps > 0 THEN excluded.target_fps
                            ELSE cameras.target_fps
                        END,
                        updated_ts_ms = excluded.updated_ts_ms
                    """,
                    (
                        cam_id,
                        insert_name,
                        insert_zone_type,
                        h_json,
                        rois_json,
                        float(target_fps),
                        ts_ms,
                        name,
                        zone_type,
                    ),
                )

    def load_all_camera_rois(self) -> dict[str, list[ZoneROISchema]]:
        """Load persisted ROIs per cam_id, preserving explicit empty [] overrides."""
        with self._lock:
            self._require_open_unlocked()
            rows = self._conn.execute(
                "SELECT cam_id, rois_polygon FROM cameras ORDER BY cam_id ASC"
            ).fetchall()

        result: dict[str, list[ZoneROISchema]] = {}
        for row in rows:
            raw_list = json.loads(row["rois_polygon"])
            result[row["cam_id"]] = [ZoneROISchema.model_validate(item) for item in raw_list]
        return result

    def get_global_track(self, global_id: str) -> dict[str, Any] | None:
        """Fetch a persisted global_tracks row (resolving aliases), or return None."""
        with self._lock:
            self._require_open_unlocked()
            resolved_gid = self._resolve_global_id_unlocked(global_id)
            row = self._conn.execute(
                """
                SELECT global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id, attributes, status
                FROM global_tracks
                WHERE global_id = ?
                """,
                (resolved_gid,),
            ).fetchone()
        if row is None:
            return None
        raw_attrs = row["attributes"]
        parsed_attrs = json.loads(raw_attrs) if raw_attrs else {}
        return {
            "global_id": row["global_id"],
            "cls_name": row["cls_name"],
            "first_seen_ms": int(row["first_seen_ms"]),
            "last_seen_ms": int(row["last_seen_ms"]),
            "last_cam_id": row["last_cam_id"],
            "attributes": parsed_attrs if isinstance(parsed_attrs, dict) else {},
            "status": row["status"],
        }

    def upsert_global_track(
        self,
        row: Any = None,
        *,
        global_id: str | None = None,
        cls_name: str | None = None,
        first_seen_ms: int | None = None,
        last_seen_ms: int | None = None,
        last_cam_id: str | None = None,
        attributes: dict[str, Any] | str | None = None,
        status: str | None = None,
    ) -> str:
        """Upsert a global track monotonically, resolving any rebound alias first."""
        fields = _normalize_global_track_row(
            row,
            global_id=global_id,
            cls_name=cls_name,
            first_seen_ms=first_seen_ms,
            last_seen_ms=last_seen_ms,
            last_cam_id=last_cam_id,
            attributes=attributes,
            status=status,
        )
        with self._lock:
            self._require_open_unlocked()
            resolved_gid = self._resolve_global_id_unlocked(fields["global_id"])
            fields["global_id"] = resolved_gid
            with self._conn:
                self._upsert_global_track_unlocked(fields)
            return resolved_gid

    def upsert_local_tracklet(
        self,
        row: Any = None,
        *,
        tracklet_uid: str | None = None,
        cam_id: str | None = None,
        local_id: int | None = None,
        global_id: str | None = None,
        cls_name: str | None = None,
        start_ts_ms: int | None = None,
        end_ts_ms: int | None = None,
        keyframe_count: int | None = None,
        best_quality_score: float | None = None,
        status: str | None = None,
    ) -> None:
        """Upsert a local tracklet with monotonicity guard preventing active from overwriting closed."""
        fields = _normalize_local_tracklet_row(
            row,
            tracklet_uid=tracklet_uid,
            cam_id=cam_id,
            local_id=local_id,
            global_id=global_id,
            cls_name=cls_name,
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            keyframe_count=keyframe_count,
            best_quality_score=best_quality_score,
            status=status,
        )
        with self._lock:
            self._require_open_unlocked()
            resolved_gid = self._resolve_global_id_unlocked(fields["global_id"])
            fields["global_id"] = resolved_gid
            with self._conn:
                self._ensure_global_track_unlocked(
                    resolved_gid,
                    cls_name=fields["cls_name"],
                    first_seen_ms=fields["start_ts_ms"],
                    last_seen_ms=fields["end_ts_ms"],
                    last_cam_id=fields["cam_id"],
                    status=fields["status"],
                )
                self._conn.execute(
                    """
                    INSERT INTO local_tracklets (
                        tracklet_uid, cam_id, local_id, global_id, cls_name,
                        start_ts_ms, end_ts_ms, keyframe_count, best_quality_score, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tracklet_uid) DO UPDATE SET
                        global_id = excluded.global_id,
                        cls_name = CASE
                            WHEN excluded.end_ts_ms >= local_tracklets.end_ts_ms
                                 AND excluded.cls_name != 'unknown'
                                THEN excluded.cls_name
                            ELSE local_tracklets.cls_name
                        END,
                        start_ts_ms = MIN(local_tracklets.start_ts_ms, excluded.start_ts_ms),
                        end_ts_ms = MAX(local_tracklets.end_ts_ms, excluded.end_ts_ms),
                        keyframe_count = MAX(local_tracklets.keyframe_count, excluded.keyframe_count),
                        best_quality_score = MAX(
                            local_tracklets.best_quality_score, excluded.best_quality_score
                        ),
                        status = CASE
                            WHEN local_tracklets.status = 'closed'
                                 AND excluded.status = 'active'
                                 AND excluded.end_ts_ms <= local_tracklets.end_ts_ms
                                THEN 'closed'
                            WHEN local_tracklets.status = 'active'
                                 AND excluded.status = 'closed'
                                 AND excluded.end_ts_ms < local_tracklets.end_ts_ms
                                THEN 'active'
                            ELSE excluded.status
                        END
                    """,
                    (
                        fields["tracklet_uid"],
                        fields["cam_id"],
                        fields["local_id"],
                        fields["global_id"],
                        fields["cls_name"],
                        fields["start_ts_ms"],
                        fields["end_ts_ms"],
                        fields["keyframe_count"],
                        fields["best_quality_score"],
                        fields["status"],
                    ),
                )

    def merge_global_track(
        self,
        old_gid: str,
        new_global_row: Any,
        tracklet_uids: Sequence[str] | None = None,
    ) -> str:
        """Atomically rebind old_gid tracklets and alerts to new_gid in one transaction."""
        new_fields = _normalize_global_track_row(new_global_row)
        with self._lock:
            self._require_open_unlocked()
            resolved_old = self._resolve_global_id_unlocked(old_gid)
            resolved_new = self._resolve_global_id_unlocked(new_fields["global_id"])
            new_fields["global_id"] = resolved_new

            remaining_tracklets: sqlite3.Row | None = None
            with self._conn:
                self._upsert_global_track_unlocked(new_fields)
                if resolved_old == resolved_new:
                    if old_gid != resolved_new:
                        self._record_alias_unlocked(old_gid, resolved_new)
                    return resolved_new

                candidate_olds = tuple({old_gid, resolved_old})
                placeholders_old = ", ".join("?" for _ in candidate_olds)

                if tracklet_uids:
                    uid_list = list(tracklet_uids)
                    uid_placeholders = ", ".join("?" for _ in uid_list)
                    self._conn.execute(
                        f"UPDATE local_tracklets SET global_id = ? WHERE tracklet_uid IN ({uid_placeholders})",
                        [resolved_new, *uid_list],
                    )
                else:
                    self._conn.execute(
                        f"UPDATE local_tracklets SET global_id = ? WHERE global_id IN ({placeholders_old})",
                        [resolved_new, *candidate_olds],
                    )

                remaining_tracklets = self._conn.execute(
                    f"SELECT 1 FROM local_tracklets WHERE global_id IN ({placeholders_old}) LIMIT 1",
                    list(candidate_olds),
                ).fetchone()

                if remaining_tracklets is None:
                    self._conn.execute(
                        f"UPDATE alerts SET global_id = ? WHERE global_id IN ({placeholders_old})",
                        [resolved_new, *candidate_olds],
                    )
                    self._conn.execute(
                        f"""
                        UPDATE alerts
                        SET evidence_meta = json_set(evidence_meta, '$.owner_global_id', ?)
                        WHERE json_extract(evidence_meta, '$.owner_global_id') IN ({placeholders_old})
                        """,
                        [resolved_new, *candidate_olds],
                    )
                    remaining_alerts = self._conn.execute(
                        f"SELECT 1 FROM alerts WHERE global_id IN ({placeholders_old}) LIMIT 1",
                        list(candidate_olds),
                    ).fetchone()
                    if remaining_alerts is None:
                        self._conn.execute(
                            f"DELETE FROM global_tracks WHERE global_id IN ({placeholders_old})",
                            list(candidate_olds),
                        )

            if remaining_tracklets is None:
                self._record_alias_unlocked(old_gid, resolved_new)
                if resolved_old != old_gid:
                    self._record_alias_unlocked(resolved_old, resolved_new)
            return resolved_new

    def insert_alert(self, alert: AlertItem | Mapping[str, Any] | Any) -> AlertItem:
        """Persist an AlertItem or AlertRecord, ensuring parent global_tracks row exists."""
        item = _normalize_alert_item(alert)
        with self._lock:
            self._require_open_unlocked()
            resolved_gid = self._resolve_global_id_unlocked(item.global_id)
            updated_meta = dict(item.evidence_meta)
            raw_owner = updated_meta.get("owner_global_id")
            meta_changed = False
            if isinstance(raw_owner, str) and raw_owner:
                resolved_owner = self._resolve_global_id_unlocked(raw_owner)
                if resolved_owner != raw_owner:
                    updated_meta["owner_global_id"] = resolved_owner
                    meta_changed = True
            if resolved_gid != item.global_id or meta_changed:
                item = item.model_copy(
                    update={"global_id": resolved_gid, "evidence_meta": updated_meta}
                )
            cls_name = str(item.evidence_meta.get("cls_name") or "unknown")
            evidence_json = json.dumps(item.evidence_meta)

            with self._conn:
                self._ensure_global_track_unlocked(
                    item.global_id,
                    cls_name=cls_name,
                    first_seen_ms=item.triggered_ts_ms,
                    last_seen_ms=item.confirmed_ts_ms,
                    last_cam_id=item.cam_id,
                    status="active",
                )
                self._conn.execute(
                    """
                    INSERT INTO alerts (
                        alert_id, rule_type, severity, global_id, cam_id, zone_id, state,
                        triggered_ts_ms, confirmed_ts_ms, acked_ts_ms, ack_note, dwell_sec,
                        evidence_meta
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(alert_id) DO UPDATE SET
                        state = CASE
                            WHEN alerts.state = 'CONFIRMED' THEN excluded.state
                            ELSE alerts.state
                        END,
                        acked_ts_ms = COALESCE(excluded.acked_ts_ms, alerts.acked_ts_ms),
                        ack_note = COALESCE(excluded.ack_note, alerts.ack_note),
                        dwell_sec = COALESCE(excluded.dwell_sec, alerts.dwell_sec),
                        evidence_meta = excluded.evidence_meta
                    """,
                    (
                        item.alert_id,
                        item.rule_type,
                        item.severity,
                        item.global_id,
                        item.cam_id,
                        item.zone_id,
                        item.state,
                        item.triggered_ts_ms,
                        item.confirmed_ts_ms,
                        item.acked_ts_ms,
                        item.ack_note,
                        item.dwell_sec,
                        evidence_json,
                    ),
                )
            persisted = self._conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (item.alert_id,)
            ).fetchone()
            return _row_to_alert_item(persisted) if persisted is not None else item

    def get_alert(self, alert_id: str) -> AlertItem | None:
        """Fetch a single alert by alert_id, or return None."""
        with self._lock:
            self._require_open_unlocked()
            row = self._conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
        return _row_to_alert_item(row) if row is not None else None

    def list_alerts(
        self,
        *,
        rule_type: str | None = None,
        state: str | None = None,
        cam_id: str | None = None,
        global_id: str | None = None,
        since_ms: int | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> tuple[list[AlertItem], int]:
        """Query persisted alerts ordered by confirmed_ts_ms DESC along with total match count."""
        clauses: list[str] = []
        params: list[Any] = []
        if rule_type is not None:
            clauses.append("rule_type = ?")
            params.append(rule_type)
        if state is not None:
            clauses.append("state = ?")
            params.append(state)
        if cam_id is not None:
            clauses.append("cam_id = ?")
            params.append(cam_id)
        if since_ms is not None:
            clauses.append("confirmed_ts_ms >= ?")
            params.append(int(since_ms))

        with self._lock:
            self._require_open_unlocked()
            if global_id is not None:
                clauses.append("global_id = ?")
                params.append(self._resolve_global_id_unlocked(global_id))

            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            count_row = self._conn.execute(
                f"SELECT COUNT(*) FROM alerts {where_sql}", params
            ).fetchone()
            total_count = int(count_row[0]) if count_row is not None else 0
            sql = (
                f"SELECT * FROM alerts {where_sql} "
                "ORDER BY confirmed_ts_ms DESC, alert_id ASC LIMIT ? OFFSET ?"
            )
            rows = self._conn.execute(sql, [*params, int(limit), max(0, int(offset))]).fetchall()

        return ([_row_to_alert_item(row) for row in rows], total_count)

    def patch_alert(
        self,
        alert_id: str,
        new_state: AlertState,
        note: str | None = None,
        ts_ms: int | None = None,
    ) -> tuple[AlertItem, AlertState] | None:
        """Update an alert's operator state/note and return (updated_alert, prev_state)."""
        action_ts = _now_ms() if ts_ms is None else int(ts_ms)
        with self._lock:
            self._require_open_unlocked()
            with self._conn:
                existing = self._conn.execute(
                    "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
                ).fetchone()
                if existing is None:
                    return None

                prev_state: AlertState = existing["state"]
                self._conn.execute(
                    """
                    UPDATE alerts
                    SET state = ?,
                        acked_ts_ms = ?,
                        ack_note = COALESCE(?, ack_note)
                    WHERE alert_id = ?
                    """,
                    (new_state, action_ts, note, alert_id),
                )
                updated_row = self._conn.execute(
                    "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
                ).fetchone()

        assert updated_row is not None
        return (_row_to_alert_item(updated_row), prev_state)

    def mark_alert_resolved(self, alert_id: str, ts_ms: int | None = None) -> bool:
        """Transition an alert from CONFIRMED -> RESOLVED without overwriting ACKED/FALSE_POSITIVE."""
        _ = ts_ms  # Reserved for audit/future resolved_ts column without altering schema.
        with self._lock:
            self._require_open_unlocked()
            with self._conn:
                cur = self._conn.execute(
                    "UPDATE alerts SET state = 'RESOLVED' WHERE alert_id = ? AND state = 'CONFIRMED'",
                    (alert_id,),
                )
                return cur.rowcount > 0

    def apply_tier2_alert_verdict(
        self,
        alert_id: str,
        suppressed: bool,
        verdict_meta: Mapping[str, Any],
        ts_ms: int | None = None,
    ) -> AlertItem | None:
        """Attach Tier-2 verdict metadata and suppress CONFIRMED->FALSE_POSITIVE without overwriting ACKED."""
        with self._lock:
            self._require_open_unlocked()
            with self._conn:
                existing = self._conn.execute(
                    "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
                ).fetchone()
                if existing is None:
                    return None

                raw_meta = existing["evidence_meta"]
                parsed_meta = json.loads(raw_meta) if raw_meta else {}
                updated_meta = dict(parsed_meta) if isinstance(parsed_meta, dict) else {}
                verdict_dict = dict(verdict_meta)
                if ts_ms is not None and "checked_ts_ms" not in verdict_dict:
                    verdict_dict["checked_ts_ms"] = int(ts_ms)
                updated_meta["tier2_verdict"] = verdict_dict
                evidence_json = json.dumps(updated_meta)

                if suppressed:
                    cur = self._conn.execute(
                        """
                        UPDATE alerts
                        SET state = 'FALSE_POSITIVE',
                            evidence_meta = ?
                        WHERE alert_id = ? AND state = 'CONFIRMED'
                        """,
                        (evidence_json, alert_id),
                    )
                    if cur.rowcount == 0:
                        # Operator ACKED/FALSE_POSITIVE/RESOLVED won race; preserve state, keep metadata.
                        self._conn.execute(
                            "UPDATE alerts SET evidence_meta = ? WHERE alert_id = ?",
                            (evidence_json, alert_id),
                        )
                else:
                    self._conn.execute(
                        "UPDATE alerts SET evidence_meta = ? WHERE alert_id = ?",
                        (evidence_json, alert_id),
                    )

                updated_row = self._conn.execute(
                    "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
                ).fetchone()
        assert updated_row is not None
        return _row_to_alert_item(updated_row)

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._wal.close()
