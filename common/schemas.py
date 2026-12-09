"""Pydantic v2 wire and REST/WS API contracts shared across edge and central."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from common.errors import AppError, ErrorCode, Severity
from tracking.reid.embedder import decode_embedding_f16_b64

if TYPE_CHECKING:
    import numpy as np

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
    central_rss_mb: FiniteFloat | None = Field(default=None, ge=0.0)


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


class GlobalIDMergedEvent(BaseModel):
    """Retroactive MTMC identity merge notification pushed over WS /ws/live-map."""

    schema_version: Literal["1.0"] = "1.0"
    event_type: Literal["global_id.merged"] = "global_id.merged"
    source_global_id: str = Field(min_length=1)
    target_global_id: str = Field(min_length=1)
    confidence: FiniteFloat = Field(ge=0.0, le=1.0)
    ts_ms: NonBoolInt = Field(ge=0)


class LiveMapSnapshot(BaseModel):
    """Real-time 2D tactical map WebSocket payload."""

    schema_version: Literal["1.0"] = "1.0"
    ts_ms: NonBoolInt = Field(ge=0)
    active_tracks: list[LiveMapTrackItem] = Field(default_factory=list)
    new_alerts: list[dict[str, Any]] = Field(default_factory=list)
    merged_events: list[GlobalIDMergedEvent] = Field(default_factory=list)


class Tier2VerdictSchema(BaseModel):
    """Structured Tier-2 semantic verification verdict attached to alert evidence_meta."""

    provider: Literal["gemini_decisions", "openai_compat"]
    decision: Literal["confirmed", "suppressed", "fallback_local"]
    model: str = Field(min_length=1)
    noul: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    confidence: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    severity_choice: str | None = None
    is_authorized_noul: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    is_artifact_noul: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    reason: str | None = None
    checked_ts_ms: NonBoolInt = Field(ge=0)


class UIConfigResponse(BaseModel):
    """Runtime UI configuration served by GET /api/v1/ui/config."""

    schema_version: Literal["1.0"] = "1.0"
    go2rtc_url: str = Field(default="/go2rtc", min_length=1)
    tier2_verifier_enabled: bool = False
    tier2_provider: Literal["gemini_decisions", "openai_compat"] | None = None
    privacy_mode: Literal["strict", "balanced"] = "strict"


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


class TrackletKeyframeEvent(BaseModel):
    """Quality-gated keyframe event carrying a 512-dim float16 Base64 embedding."""

    schema_version: Literal["1.0"] = "1.0"
    event_type: Literal["tracklet.keyframe"] = "tracklet.keyframe"
    cam_id: str = Field(min_length=1)
    local_id: NonBoolInt = Field(ge=1)
    cls_name: str = Field(min_length=1)
    frame_id: NonBoolInt = Field(ge=1)
    ts_ms: NonBoolInt = Field(ge=0)
    trigger_reason: Literal[
        "TRACK_BIRTH", "OCCLUSION_RECOVERY", "QUALITY_REFRESH", "EXIT_ROI"
    ]
    quality_score: FiniteFloat = Field(ge=0.0, le=1.0)
    occlusion_iou: FiniteFloat = Field(ge=0.0, le=1.0)
    world_xy: Point2D | None = None
    emb_dim: NonBoolInt = Field(default=512, ge=1)
    emb_dtype: Literal["float16"] = "float16"
    emb_norm: Literal["l2"] = "l2"
    emb_b64: str
    _decoded_embedding: Any = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _validate_embedding(self) -> TrackletKeyframeEvent:
        if self.emb_dim != 512:
            raise AppError(
                ErrorCode.CV_MTMC_001,
                f"Unsupported embedding dimension {self.emb_dim}; expected 512",
                details={
                    "cam_id": self.cam_id,
                    "local_id": self.local_id,
                    "frame_id": self.frame_id,
                    "emb_dim": self.emb_dim,
                },
            )
        try:
            self._decoded_embedding = decode_embedding_f16_b64(
                self.emb_b64, expected_dim=self.emb_dim
            )
        except ValueError as exc:
            raise AppError(
                ErrorCode.CV_MTMC_001,
                str(exc),
                details={
                    "cam_id": self.cam_id,
                    "local_id": self.local_id,
                    "frame_id": self.frame_id,
                },
            ) from exc
        return self

    def get_embedding(self) -> np.ndarray:
        """Return cached float32 unit embedding vector, decoding lazily if needed."""
        if self._decoded_embedding is None:
            self._validate_embedding()
        return self._decoded_embedding


class LocalTrackletSummary(BaseModel):
    """Per-camera tracklet segment belonging to a GlobalTrackDetailResponse."""

    tracklet_instance_uid: str = Field(min_length=1)
    cam_id: str = Field(min_length=1)
    local_id: NonBoolInt = Field(ge=1)
    cls_id: NonBoolInt | None = Field(default=None, ge=0)
    cls_name: str = Field(min_length=1)
    start_ts_ms: NonBoolInt = Field(ge=0)
    end_ts_ms: NonBoolInt = Field(ge=0)
    keyframe_count: NonBoolInt = Field(default=0, ge=0)
    best_quality_score: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    status: str = "active"
    world_path: list[Point2D] = Field(default_factory=list)
    coord_space: CoordSpace = "pixel"

    @model_validator(mode="after")
    def _validate_time_range(self) -> LocalTrackletSummary:
        if self.end_ts_ms < self.start_ts_ms:
            raise ValueError("end_ts_ms must be >= start_ts_ms")
        return self


class GlobalTrackDetailResponse(BaseModel):
    """Detailed cross-camera journey response for GET /api/v1/tracks/global/{global_id}."""

    schema_version: Literal["1.0"] = "1.0"
    global_id: str = Field(min_length=1)
    cls_name: str = Field(min_length=1)
    status: str = "active"
    cam_history: list[str] = Field(default_factory=list)
    world_path: list[Point2D] = Field(default_factory=list)
    coord_space: CoordSpace = "pixel"
    first_seen_ms: NonBoolInt = Field(ge=0)
    last_seen_ms: NonBoolInt = Field(ge=0)
    local_tracklets: list[LocalTrackletSummary] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_time_range(self) -> GlobalTrackDetailResponse:
        if self.last_seen_ms < self.first_seen_ms:
            raise ValueError("last_seen_ms must be >= first_seen_ms")
        return self


class ReIDSearchRequest(BaseModel):
    """Request payload for POST /api/v1/search/reid."""

    emb_b64: str = Field(min_length=1)
    emb_dim: NonBoolInt = Field(default=512, ge=1)
    top_k: NonBoolInt = Field(default=10, ge=1, le=100)
    since_ms: NonBoolInt | None = Field(default=None, ge=0)
    until_ms: NonBoolInt | None = Field(default=None, ge=0)
    cam_ids: list[str] | None = None
    cls_name: str | None = None
    _decoded_embedding: Any = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _validate_request(self) -> ReIDSearchRequest:
        if self.since_ms is not None and self.until_ms is not None and self.until_ms < self.since_ms:
            raise ValueError("until_ms must be >= since_ms")
        if self.emb_dim != 512:
            raise ValueError(f"Unsupported embedding dimension {self.emb_dim}; expected 512")
        self._decoded_embedding = decode_embedding_f16_b64(
            self.emb_b64, expected_dim=self.emb_dim
        )
        return self

    def get_embedding(self) -> np.ndarray:
        """Return cached float32 unit query vector, decoding lazily if needed."""
        if self._decoded_embedding is None:
            self._validate_request()
        return self._decoded_embedding


class ReIDSearchHit(BaseModel):
    """Single tracklet match returned by POST /api/v1/search/reid."""

    global_id: str = Field(min_length=1)
    cam_id: str = Field(min_length=1)
    local_id: NonBoolInt = Field(ge=1)
    cls_name: str = Field(min_length=1)
    score: FiniteFloat
    start_ts_ms: NonBoolInt = Field(ge=0)
    end_ts_ms: NonBoolInt = Field(ge=0)
    cam_history: list[str] = Field(default_factory=list)


class ReIDSearchResponse(BaseModel):
    """Response envelope for POST /api/v1/search/reid."""

    schema_version: Literal["1.0"] = "1.0"
    hits: list[ReIDSearchHit] = Field(default_factory=list)


ZoneType = Literal[
    "no_parking",
    "restricted_zone",
    "virtual_fence",
    "sensitive_zone",
    "abandon_zone",
]
AlertRuleType = Literal[
    "ILLEGAL_PARKING",
    "INTRUSION",
    "LOITERING",
    "ABANDONED_OBJECT",
]
AlertState = Literal["CONFIRMED", "ACKED", "FALSE_POSITIVE", "RESOLVED"]
AlertAction = Literal["ack", "false_positive"]


class ZoneROISchema(BaseModel):
    """Structural schema for a configured Smart City ROI polygon or virtual fence."""

    zone_id: str = Field(min_length=1)
    zone_type: ZoneType
    coord_space: CoordSpace = "world"
    vertices: list[Point2D]
    target_classes: list[str] | None = None
    enabled: bool = True
    params: dict[str, str | NonBoolInt | FiniteFloat | bool] = Field(default_factory=dict)


class CameraROIsUpdateRequest(BaseModel):
    """Request payload for PUT /api/v1/cameras/{cam_id}/rois."""

    rois: list[ZoneROISchema] = Field(default_factory=list)


class CameraROIsUpdateResponse(BaseModel):
    """Response envelope for PUT /api/v1/cameras/{cam_id}/rois."""

    schema_version: Literal["1.0"] = "1.0"
    cam_id: str = Field(min_length=1)
    rois: list[ZoneROISchema] = Field(default_factory=list)


class TopologyCameraItem(BaseModel):
    """Camera calibration entry returned by GET /api/v1/cameras/topology."""

    cam_id: str = Field(min_length=1)
    homography_3x3: list[list[FiniteFloat]] | None = None
    ground_z0: FiniteFloat = 0.0
    cam_origin_xyz: list[FiniteFloat] | None = None
    rois: list[ZoneROISchema] = Field(default_factory=list)


class TopologyEdgeItem(BaseModel):
    """Directed spatio-temporal transition edge between two cameras."""

    from_cam: str = Field(min_length=1)
    to_cam: str = Field(min_length=1)
    t_min_ms: NonBoolInt = Field(ge=0)
    t_max_ms: NonBoolInt = Field(ge=0)
    mu_ms: FiniteFloat
    sigma_ms: FiniteFloat = Field(gt=0.0)
    distance_m: FiniteFloat | None = Field(default=None, ge=0.0)


class TopologyResponse(BaseModel):
    """Response envelope for GET /api/v1/cameras/topology."""

    schema_version: Literal["1.0"] = "1.0"
    cameras: list[TopologyCameraItem] = Field(default_factory=list)
    overlap_pairs: list[list[str]] = Field(default_factory=list)
    transition_edges: list[TopologyEdgeItem] = Field(default_factory=list)


class AlertItem(BaseModel):
    """Smart City rule alert returned by GET /api/v1/alerts and PATCH responses."""

    alert_id: str = Field(min_length=1)
    rule_type: AlertRuleType
    severity: str = Field(min_length=1)
    global_id: str = Field(min_length=1)
    cam_id: str = Field(min_length=1)
    zone_id: str = Field(min_length=1)
    state: AlertState
    triggered_ts_ms: NonBoolInt = Field(ge=0)
    confirmed_ts_ms: NonBoolInt = Field(ge=0)
    acked_ts_ms: NonBoolInt | None = Field(default=None, ge=0)
    ack_note: str | None = None
    dwell_sec: FiniteFloat | None = Field(default=None, ge=0.0)
    evidence_meta: dict[str, Any] = Field(default_factory=dict)


class AlertsListResponse(BaseModel):
    """Response envelope for GET /api/v1/alerts and candidate evaluations."""

    schema_version: Literal["1.0"] = "1.0"
    alerts: list[AlertItem] = Field(default_factory=list)
    total: NonBoolInt = Field(ge=0)


class AlertPatchRequest(BaseModel):
    """Operator acknowledgement / false-positive mark request."""

    action: AlertAction
    note: str | None = Field(default=None, max_length=500)


class AbandonedCandidateItem(BaseModel):
    """Static foreground blob candidate submitted to POST /api/v1/analytics/candidates."""

    blob_id: str = Field(min_length=1)
    bbox_xyxy: list[FiniteFloat] = Field(min_length=4, max_length=4)
    centroid_xy: Point2D
    foot_xy: Point2D | None = None
    world_xy: Point2D | None = None
    coord_space: CoordSpace = "pixel"
    area_px: FiniteFloat = Field(gt=0.0)

    @field_validator("bbox_xyxy")
    @classmethod
    def _validate_bbox_xyxy(cls, value: list[float]) -> list[float]:
        if value[2] <= value[0] or value[3] <= value[1]:
            raise ValueError("bbox_xyxy requires x2 > x1 and y2 > y1")
        return value


class AbandonedCandidateBatchRequest(BaseModel):
    """Batch of static foreground candidates for a camera frame."""

    cam_id: str = Field(min_length=1)
    ts_ms: NonBoolInt = Field(ge=0)
    candidates: list[AbandonedCandidateItem] = Field(default_factory=list)
