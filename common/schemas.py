"""Pydantic v2 wire and REST/WS API contracts shared across edge and central."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from common.errors import ErrorCode, Severity

CoordSpace = Literal["world", "pixel"]


class TrackletObject(BaseModel):
    """Single tracked object state inside a TrackletUpdateEvent."""

    local_id: int
    cls_id: int
    cls_name: str
    conf: float
    bbox_xywh: list[float] = Field(min_length=4, max_length=4)
    foot_xy: list[float] = Field(min_length=2, max_length=2)
    world_xy: list[float] | None = Field(default=None, min_length=2, max_length=2)
    is_occluded: bool = False


class TrackletUpdateEvent(BaseModel):
    """Periodic tracklet update published to mtmc.updates."""

    schema_version: Literal["1.0"] = "1.0"
    event_type: Literal["tracklet.update"] = "tracklet.update"
    cam_id: str
    edge_node_id: str
    frame_id: int
    ts_ms: int
    fps: float
    coord_space: CoordSpace = "pixel"
    objects: list[TrackletObject] = Field(default_factory=list)


class TrackletClosedEvent(BaseModel):
    """Tracklet termination event published to mtmc.lifecycle."""

    schema_version: Literal["1.0"] = "1.0"
    event_type: Literal["tracklet.closed"] = "tracklet.closed"
    cam_id: str
    local_id: int
    start_ts_ms: int
    end_ts_ms: int
    total_frames: int
    keyframes_sent: int = 0


class EdgeHeartbeatEvent(BaseModel):
    """Edge worker liveness heartbeat published to mtmc.lifecycle."""

    schema_version: Literal["1.0"] = "1.0"
    event_type: Literal["edge.heartbeat"] = "edge.heartbeat"
    edge_node_id: str
    cam_ids: list[str]
    ts_ms: int
    motion_active: bool = True
    fps: float
    vram_mb: float


class HealthResponse(BaseModel):
    """Central server GET /health payload."""

    schema_version: Literal["1.0"] = "1.0"
    status: str
    nats_connected: bool = True
    active_global_tracks: int = 0
    gallery_size: int = 0


class GlobalTrackItem(BaseModel):
    """Single track entry returned by GET /api/v1/tracks/global."""

    global_id: str
    cls_name: str
    status: str = "active"
    cam_history: list[str] = Field(default_factory=list)
    world_path: list[list[float]] = Field(default_factory=list)
    coord_space: CoordSpace = "pixel"
    last_seen_ms: int


class GlobalTracksResponse(BaseModel):
    """Response envelope for GET /api/v1/tracks/global."""

    schema_version: Literal["1.0"] = "1.0"
    tracks: list[GlobalTrackItem] = Field(default_factory=list)


class LiveMapTrackItem(BaseModel):
    """Track representation in WS /ws/live-map snapshots."""

    global_id: str
    cls_name: str
    cam_id: str
    world_xy: list[float] | None = Field(default=None, min_length=2, max_length=2)
    trail: list[list[float]] = Field(default_factory=list)
    coord_space: CoordSpace = "pixel"


class LiveMapSnapshot(BaseModel):
    """Real-time 2D tactical map WebSocket payload."""

    schema_version: Literal["1.0"] = "1.0"
    ts_ms: int
    active_tracks: list[LiveMapTrackItem] = Field(default_factory=list)
    new_alerts: list[dict[str, Any]] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    """Inner error object following docs/09 error response conventions."""

    code: ErrorCode | str
    message: str
    severity: Severity | str
    retryable: bool
    trace_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(BaseModel):
    """Top-level JSON error envelope returned by FastAPI exception handlers."""

    schema_version: Literal["1.0"] = "1.0"
    error: ErrorDetail
