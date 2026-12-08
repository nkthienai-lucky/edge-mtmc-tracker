import pytest
from pydantic import ValidationError

from common.errors import ERROR_META, AppError, ErrorCode
from common.schemas import (
    EdgeHeartbeatEvent,
    ErrorDetail,
    ErrorEnvelope,
    GlobalTrackItem,
    GlobalTracksResponse,
    HealthResponse,
    LiveMapSnapshot,
    TrackletClosedEvent,
    TrackletUpdateEvent,
)


def test_wire_schemas_require_valid_bbox_and_schema_version():
    ev = TrackletUpdateEvent(
        cam_id="cam_01",
        edge_node_id="edge-01",
        frame_id=1,
        ts_ms=1000,
        fps=15.0,
        objects=[
            {
                "local_id": 1,
                "cls_id": 2,
                "cls_name": "car",
                "conf": 0.9,
                "bbox_xywh": [10.0, 20.0, 30.0, 40.0],
                "foot_xy": [25.0, 60.0],
            }
        ],
    )
    assert ev.schema_version == "1.0" and ev.coord_space == "pixel"
    assert (
        TrackletClosedEvent(
            cam_id="cam_01", local_id=1, start_ts_ms=10, end_ts_ms=20, total_frames=5
        ).schema_version
        == "1.0"
    )
    assert (
        EdgeHeartbeatEvent(
            edge_node_id="edge-01", cam_ids=["cam_01"], ts_ms=100, fps=15.0, vram_mb=500.0
        ).schema_version
        == "1.0"
    )
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01",
            edge_node_id="e",
            frame_id=1,
            ts_ms=1,
            fps=15.0,
            objects=[
                {
                    "local_id": 1,
                    "cls_id": 2,
                    "cls_name": "car",
                    "conf": 0.9,
                    "bbox_xywh": [1.0, 2.0],
                    "foot_xy": [1.0, 2.0],
                }
            ],
        )


def test_optional_world_xy_and_api_envelopes():
    ev = TrackletUpdateEvent(
        cam_id="cam_01",
        edge_node_id="edge-01",
        frame_id=2,
        ts_ms=1066,
        fps=15.0,
        coord_space="world",
        objects=[
            {
                "local_id": 1,
                "cls_id": 0,
                "cls_name": "person",
                "conf": 0.85,
                "bbox_xywh": [10.0, 20.0, 30.0, 80.0],
                "foot_xy": [25.0, 100.0],
                "world_xy": [12.4, 8.3],
            }
        ],
    )
    assert ev.objects[0].world_xy == [12.4, 8.3]

    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01",
            edge_node_id="e",
            frame_id=1,
            ts_ms=1,
            fps=15.0,
            objects=[
                {
                    "local_id": 1,
                    "cls_id": 0,
                    "cls_name": "person",
                    "conf": 0.9,
                    "bbox_xywh": [1.0, 2.0, 3.0, 4.0],
                    "foot_xy": [1.0, 2.0],
                    "world_xy": [1.0],
                }
            ],
        )

    health = HealthResponse(
        status="ok", nats_connected=True, active_global_tracks=2, gallery_size=0
    )
    assert health.schema_version == "1.0"

    item = GlobalTrackItem(
        global_id="cam_01:1",
        cls_name="person",
        status="active",
        cam_history=["cam_01"],
        world_path=[[12.4, 8.3]],
        coord_space="pixel",
        last_seen_ms=1066,
    )
    tracks_resp = GlobalTracksResponse(tracks=[item])
    assert tracks_resp.schema_version == "1.0"
    assert tracks_resp.tracks[0].world_path == [[12.4, 8.3]]

    snap = LiveMapSnapshot(
        ts_ms=1066,
        active_tracks=[
            {
                "global_id": "cam_01:1",
                "cls_name": "person",
                "cam_id": "cam_01",
                "world_xy": [12.4, 8.3],
                "trail": [[12.4, 8.3]],
                "coord_space": "pixel",
            }
        ],
    )
    assert snap.schema_version == "1.0"
    assert snap.new_alerts == []

    err = AppError(ErrorCode.CV_API_002, "Global track G999 not found", details={"global_id": "G999"})
    env = ErrorEnvelope(
        error=ErrorDetail(
            code=err.code,
            message=err.message,
            severity=err.meta.severity,
            retryable=err.meta.retryable,
            trace_id="tr_8f3a1c02",
            details=err.details,
        )
    )
    assert env.schema_version == "1.0"
    assert env.error.code == ErrorCode.CV_API_002
    assert env.error.severity == "P3"


def test_all_docs09_error_codes_have_metadata():
    expected_codes = {
        "CV_INGEST_001",
        "CV_INGEST_002",
        "CV_INGEST_003",
        "CV_INGEST_004",
        "CV_MODEL_001",
        "CV_MODEL_002",
        "CV_MODEL_003",
        "CV_MODEL_004",
        "CV_MODEL_005",
        "CV_TRACK_001",
        "CV_TRACK_002",
        "CV_TRACK_003",
        "CV_TRACK_004",
        "CV_MTMC_001",
        "CV_MTMC_002",
        "CV_MTMC_003",
        "CV_MTMC_004",
        "CV_MTMC_005",
        "CV_BUS_001",
        "CV_BUS_002",
        "CV_BUS_003",
        "CV_RULE_001",
        "CV_RULE_002",
        "CV_RULE_003",
        "CV_API_001",
        "CV_API_002",
        "CV_API_003",
        "CV_API_004",
        "CV_CLOUD_001",
    }
    assert {c.value for c in ErrorCode} == expected_codes
    assert set(ERROR_META.keys()) == set(ErrorCode)
    assert ERROR_META[ErrorCode.CV_API_001].http_status == 400
    assert ERROR_META[ErrorCode.CV_API_002].http_status == 404
    assert ERROR_META[ErrorCode.CV_API_003].http_status == 429
    assert ERROR_META[ErrorCode.CV_API_004].http_status == 503
    assert ERROR_META[ErrorCode.CV_MODEL_001].severity == "P0"
    assert ERROR_META[ErrorCode.CV_MODEL_001].retryable is False
