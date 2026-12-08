"""Pydantic v2 wire and REST/WS API contracts shared across edge and central."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator

from common.errors import ErrorCode, Severity

CoordSpace = Literal["world", "pixel"]


def _reject_bool(value: Any) -> Any:
    """Reject boolean inputs on numeric fields while keeping int-to-float coercion."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for a numeric field")  # noqa: TRY004
    return value


NonBoolInt = Annotated[int, BeforeValidator(_reject_bool)]
FiniteFloat = Annotated[float, BeforeValidator(_reject_bool), Field(allow_inf_nan=False)]
Point2D = Annotated[list[FiniteFloat], Field(min_length=2, max_length=2)]


class TrackletObject(BaseModel):
    """Single tracked object state inside a TrackletUpdateEvent."""

    local_id: NonBoolInt = Field(ge=1)
    cls_id: NonBoolInt = Field(ge=0)
    cls_name: str = Field(min_length=1)
    conf: FiniteFloat = Field(ge=0.0, le=1.0)
    bbox_xywh: list[FiniteFloat] = Field(min_length=4, max_length=4)
    foot_xy: Point2D
    world_xy: Point2D | None = None
    is_occluded: bool = False

    @field_validator("bbox_xywh")
    @classmethod
    def _validate_positive_bbox_dims(cls, value: list[float]) -> list[float]:
        if value[2] <= 0.0 or value[3] <= 0.0:
            raise ValueError("bbox_xywh width and height must be > 0")
        return value


class TrackletUpdateEvent(BaseModel):
    """Periodic tracklet update published to mtmc.updates."""

    schema_version: Literal["1.0"] = "1.0"
    event_type: Literal["tracklet.update"] = "tracklet.update"
    cam_id: str = Field(min_length=1)
    edge_node_id: str = Field(min_length=1)
    frame_id: NonBoolInt = Field(ge=1)
    ts_ms: NonBoolInt = Field(ge=0)
    fps: FiniteFloat = Field(gt=0.0)
    coord_space: CoordSpace = "pixel"
    objects: list[TrackletObject] = Field(default_factory=list)


class TrackletClosedEvent(BaseModel):
    """Tracklet termination event published to mtmc.lifecycle."""

    schema_version: Literal["1.0"] = "1.0"
    event_type: Literal["tracklet.closed"] = "tracklet.closed"
    cam_id: str = Field(min_length=1)
    local_id: NonBoolInt = Field(ge=1)
    start_ts_ms: NonBoolInt = Field(ge=0)
    end_ts_ms: NonBoolInt = Field(ge=0)
    total_frames: NonBoolInt = Field(ge=1)
    keyframes_sent: NonBoolInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_time_range(self) -> TrackletClosedEvent:
        if self.end_ts_ms < self.start_ts_ms:
            raise ValueError("end_ts_ms must be >= start_ts_ms")
        return self


class EdgeHeartbeatEvent(BaseModel):
    """Edge worker liveness heartbeat published to mtmc.lifecycle."""

    schema_version: Literal["1.0"] = "1.0"
    event_type: Literal["edge.heartbeat"] = "edge.heartbeat"
    edge_node_id: str = Field(min_length=1)
    cam_ids: list[str]
    ts_ms: NonBoolInt = Field(ge=0)
    motion_active: bool = True
    fps: FiniteFloat = Field(ge=0.0)
    vram_mb: FiniteFloat = Field(ge=0.0)


class HealthResponse(BaseModel):
    """Central server GET /health payload."""

    schema_version: Literal["1.0"] = "1.0"
    status: Literal["ok", "degraded"]
    nats_connected: bool = True
    active_global_tracks: NonBoolInt = Field(default=0, ge=0)
    gallery_size: NonBoolInt = Field(default=0, ge=0)


class GlobalTrackItem(BaseModel):
    """Single track entry returned by GET /api/v1/tracks/global."""

    global_id: str = Field(min_length=1)
    cls_name: str = Field(min_length=1)
    status: str = "active"
    cam_history: list[str] = Field(default_factory=list)
    world_path: list[Point2D] = Field(default_factory=list)
    coord_space: CoordSpace = "pixel"
    last_seen_ms: NonBoolInt = Field(ge=0)


class GlobalTracksResponse(BaseModel):
    """Response envelope for GET /api/v1/tracks/global."""

    schema_version: Literal["1.0"] = "1.0"
    tracks: list[GlobalTrackItem] = Field(default_factory=list)


class LiveMapTrackItem(BaseModel):
    """Track representation in WS /ws/live-map snapshots."""

    global_id: str = Field(min_length=1)
    cls_name: str = Field(min_length=1)
    cam_id: str = Field(min_length=1)
    world_xy: Point2D | None = None
    trail: list[Point2D] = Field(default_factory=list)
    coord_space: CoordSpace = "pixel"


class LiveMapSnapshot(BaseModel):
    """Real-time 2D tactical map WebSocket payload."""

    schema_version: Literal["1.0"] = "1.0"
    ts_ms: NonBoolInt = Field(ge=0)
    active_tracks: list[LiveMapTrackItem] = Field(default_factory=list)
    new_alerts: list[dict[str, Any]] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    """Inner error object following docs/09 error response conventions."""

    code: ErrorCode
    message: str
    severity: Severity
    retryable: bool
    trace_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(BaseModel):
    """Top-level JSON error envelope returned by FastAPI exception handlers."""

    schema_version: Literal["1.0"] = "1.0"
    error: ErrorDetail
