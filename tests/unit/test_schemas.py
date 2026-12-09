import numpy as np
import pytest
from pydantic import ValidationError

from common.errors import ERROR_META, AppError, ErrorCode
from common.schemas import (
    EdgeHeartbeatEvent,
    ErrorDetail,
    ErrorEnvelope,
    GlobalTrackDetailResponse,
    GlobalTrackItem,
    GlobalTracksResponse,
    HealthResponse,
    LiveMapSnapshot,
    LocalTrackletSummary,
    ReIDSearchHit,
    ReIDSearchRequest,
    ReIDSearchResponse,
    TopologyCameraItem,
    TopologyResponse,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletUpdateEvent,
)
from tracking.reid.embedder import encode_embedding_f16_b64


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


def test_schemas_reject_bool_nan_inf_and_enforce_domain_bounds() -> None:
    # Int -> float coercion still works on coordinates and scalar floats
    ev = TrackletUpdateEvent(
        cam_id="cam_01",
        edge_node_id="edge-01",
        frame_id=1,
        ts_ms=0,
        fps=15,
        objects=[
            {
                "local_id": 1,
                "cls_id": 0,
                "cls_name": "person",
                "conf": 1,
                "bbox_xywh": [10, 20, 30, 40],
                "foot_xy": [25, 60],
                "world_xy": [1, 2],
            }
        ],
    )
    assert isinstance(ev.fps, float) and ev.fps == 15.0
    assert isinstance(ev.objects[0].conf, float) and ev.objects[0].conf == 1.0
    assert ev.objects[0].bbox_xywh == [10.0, 20.0, 30.0, 40.0]

    # Zero fps / vram is valid on heartbeat
    hb = EdgeHeartbeatEvent(
        edge_node_id="edge-01", cam_ids=[], ts_ms=0, fps=0.0, vram_mb=0.0
    )
    assert hb.fps == 0.0 and hb.vram_mb == 0.0

    # Equal start_ts_ms and end_ts_ms is valid on TrackletClosedEvent
    closed_eq = TrackletClosedEvent(
        cam_id="cam_01", local_id=1, start_ts_ms=100, end_ts_ms=100, total_frames=1
    )
    assert closed_eq.end_ts_ms == 100

    # Bool rejected on numeric fields
    bad_bool_payloads = [
        {"local_id": True, "cls_id": 0, "cls_name": "person", "conf": 0.5, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": False, "cls_name": "person", "conf": 0.5, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "person", "conf": True, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "person", "conf": 0.5, "bbox_xywh": [False, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "person", "conf": 0.5, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [True, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "person", "conf": 0.5, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2], "world_xy": [1, False]},
    ]
    for obj in bad_bool_payloads:
        with pytest.raises(ValidationError):
            TrackletUpdateEvent(
                cam_id="cam_01", edge_node_id="e1", frame_id=1, ts_ms=10, fps=15.0, objects=[obj]
            )

    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01", edge_node_id="e1", frame_id=True, ts_ms=10, fps=15.0
        )
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01", edge_node_id="e1", frame_id=1, ts_ms=False, fps=15.0
        )
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01", edge_node_id="e1", frame_id=1, ts_ms=10, fps=True
        )

    # NaN / Inf rejected on FiniteFloat fields and Point2D
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            TrackletUpdateEvent(
                cam_id="cam_01",
                edge_node_id="e1",
                frame_id=1,
                ts_ms=10,
                fps=15.0,
                objects=[
                    {
                        "local_id": 1,
                        "cls_id": 0,
                        "cls_name": "person",
                        "conf": bad_float,
                        "bbox_xywh": [1, 2, 3, 4],
                        "foot_xy": [1, 2],
                    }
                ],
            )
        with pytest.raises(ValidationError):
            TrackletUpdateEvent(
                cam_id="cam_01", edge_node_id="e1", frame_id=1, ts_ms=10, fps=bad_float
            )
        with pytest.raises(ValidationError):
            EdgeHeartbeatEvent(
                edge_node_id="e1", cam_ids=["cam_01"], ts_ms=10, fps=10.0, vram_mb=bad_float
            )
        with pytest.raises(ValidationError):
            GlobalTrackItem(
                global_id="cam_01:1",
                cls_name="car",
                world_path=[[1.0, bad_float]],
                last_seen_ms=100,
            )
        with pytest.raises(ValidationError):
            LiveMapSnapshot(
                ts_ms=100,
                active_tracks=[
                    {
                        "global_id": "cam_01:1",
                        "cls_name": "car",
                        "cam_id": "cam_01",
                        "trail": [[bad_float, 2.0]],
                    }
                ],
            )

    # Point2D length != 2 rejected in world_path and trail
    with pytest.raises(ValidationError):
        GlobalTrackItem(
            global_id="cam_01:1", cls_name="car", world_path=[[1.0]], last_seen_ms=100
        )
    with pytest.raises(ValidationError):
        LiveMapSnapshot(
            ts_ms=100,
            active_tracks=[
                {
                    "global_id": "cam_01:1",
                    "cls_name": "car",
                    "cam_id": "cam_01",
                    "trail": [[1.0, 2.0, 3.0]],
                }
            ],
        )

    # Domain bounds: negative/zero IDs, timestamps, conf, bbox w/h, fps, strings
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01",
            edge_node_id="e1",
            frame_id=0,
            ts_ms=10,
            fps=15.0,
        )
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01",
            edge_node_id="e1",
            frame_id=1,
            ts_ms=-1,
            fps=15.0,
        )
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01",
            edge_node_id="e1",
            frame_id=1,
            ts_ms=10,
            fps=0.0,
        )
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="",
            edge_node_id="e1",
            frame_id=1,
            ts_ms=10,
            fps=15.0,
        )
    with pytest.raises(ValidationError):
        TrackletUpdateEvent(
            cam_id="cam_01",
            edge_node_id="",
            frame_id=1,
            ts_ms=10,
            fps=15.0,
        )
    for bad_obj in (
        {"local_id": 0, "cls_id": 0, "cls_name": "person", "conf": 0.5, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": -1, "cls_name": "person", "conf": 0.5, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "", "conf": 0.5, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "person", "conf": 1.1, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "person", "conf": -0.1, "bbox_xywh": [1, 2, 3, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "person", "conf": 0.5, "bbox_xywh": [1, 2, 0, 4], "foot_xy": [1, 2]},
        {"local_id": 1, "cls_id": 0, "cls_name": "person", "conf": 0.5, "bbox_xywh": [1, 2, 3, -1], "foot_xy": [1, 2]},
    ):
        with pytest.raises(ValidationError):
            TrackletUpdateEvent(
                cam_id="cam_01", edge_node_id="e1", frame_id=1, ts_ms=10, fps=15.0, objects=[bad_obj]
            )

    # TrackletClosedEvent bounds & cross-field end_ts_ms >= start_ts_ms
    with pytest.raises(ValidationError):
        TrackletClosedEvent(
            cam_id="cam_01", local_id=1, start_ts_ms=200, end_ts_ms=100, total_frames=2
        )
    with pytest.raises(ValidationError):
        TrackletClosedEvent(
            cam_id="cam_01", local_id=1, start_ts_ms=10, end_ts_ms=20, total_frames=0
        )
    with pytest.raises(ValidationError):
        TrackletClosedEvent(
            cam_id="cam_01", local_id=1, start_ts_ms=10, end_ts_ms=20, total_frames=1, keyframes_sent=-1
        )

    # HealthResponse and ErrorDetail tightening
    with pytest.raises(ValidationError):
        HealthResponse(status="healthy")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        HealthResponse(status="ok", active_global_tracks=-1)
    with pytest.raises(ValidationError):
        HealthResponse(status="ok", gallery_size=-1)
    with pytest.raises(ValidationError):
        ErrorDetail(code="UNKNOWN_CODE", message="bad", severity="P3", retryable=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ErrorDetail(code=ErrorCode.CV_API_001, message="bad", severity="CRITICAL", retryable=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        GlobalTrackItem(global_id="", cls_name="car", last_seen_ms=10)
    with pytest.raises(ValidationError):
        LiveMapSnapshot(
            ts_ms=10,
            active_tracks=[{"global_id": "g1", "cls_name": "car", "cam_id": ""}],
        )


def _valid_emb_b64(seed: int = 1, dim: int = 512) -> str:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=(dim,)).astype(np.float32)
    return encode_embedding_f16_b64(vec, expected_dim=dim)


def test_tracklet_keyframe_event_valid_and_raises_app_error_directly_on_bad_embedding() -> None:
    import base64
    import json

    b64 = _valid_emb_b64(seed=7, dim=512)
    for reason in ("TRACK_BIRTH", "OCCLUSION_RECOVERY", "QUALITY_REFRESH", "EXIT_ROI"):
        ev = TrackletKeyframeEvent(
            cam_id="C01",
            local_id=12,
            cls_name="car",
            frame_id=100,
            ts_ms=10000,
            trigger_reason=reason,  # type: ignore[arg-type]
            quality_score=0.87,
            occlusion_iou=0.02,
            world_xy=[12.4, -3.5],
            emb_b64=b64,
        )
        assert ev.schema_version == "1.0"
        assert ev.event_type == "tracklet.keyframe"
        assert ev.emb_dim == 512
        assert ev.emb_dtype == "float16"
        assert ev.emb_norm == "l2"
        vec = ev.get_embedding()
        assert vec.shape == (512,)
        assert vec.dtype == np.float32
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-3)
        # Cached vector should be reused without re-decoding and omitted from serialized JSON
        assert ev.get_embedding() is vec
        dumped = json.loads(ev.model_dump_json())
        assert set(dumped.keys()) >= {
            "schema_version",
            "event_type",
            "cam_id",
            "local_id",
            "cls_name",
            "frame_id",
            "ts_ms",
            "trigger_reason",
            "quality_score",
            "occlusion_iou",
            "world_xy",
            "emb_dim",
            "emb_dtype",
            "emb_norm",
            "emb_b64",
        }
        assert "_decoded_embedding" not in dumped

    # Embedding failures MUST raise AppError(CV_MTMC_001) directly (not wrapped in ValidationError)
    nan_bytes = np.full((512,), np.float16("nan"), dtype=np.dtype("<f2")).tobytes()
    zero_bytes = np.zeros((512,), dtype=np.dtype("<f2")).tobytes()
    bad_embedding_cases = [
        {"emb_dim": 256, "emb_b64": _valid_emb_b64(seed=1, dim=256)},
        {"emb_dim": 512, "emb_b64": _valid_emb_b64(seed=1, dim=256)},
        {"emb_dim": 512, "emb_b64": "!!!not-base64!!!"},
        {"emb_dim": 512, "emb_b64": ""},
        {"emb_dim": 512, "emb_b64": base64.b64encode(nan_bytes).decode("ascii")},
        {"emb_dim": 512, "emb_b64": base64.b64encode(zero_bytes).decode("ascii")},
    ]
    for override in bad_embedding_cases:
        payload = {
            "cam_id": "C01",
            "local_id": 1,
            "cls_name": "car",
            "frame_id": 1,
            "ts_ms": 0,
            "trigger_reason": "TRACK_BIRTH",
            "quality_score": 0.9,
            "occlusion_iou": 0.0,
            **override,
        }
        with pytest.raises(AppError) as exc_info:
            TrackletKeyframeEvent(**payload)
        assert exc_info.value.code == ErrorCode.CV_MTMC_001

    # Structural errors MUST still raise Pydantic ValidationError
    structural_bad_cases = [
        {"local_id": 0},
        {"local_id": True},
        {"frame_id": 0},
        {"ts_ms": -1},
        {"cam_id": ""},
        {"cls_name": ""},
        {"trigger_reason": "MANUAL"},
        {"quality_score": 1.2},
        {"quality_score": float("nan")},
        {"occlusion_iou": -0.1},
        {"emb_dtype": "float32"},
        {"emb_norm": "none"},
        {"emb_dim": True},
        {"world_xy": [1.0]},
    ]
    for override in structural_bad_cases:
        payload = {
            "cam_id": "C01",
            "local_id": 1,
            "cls_name": "car",
            "frame_id": 1,
            "ts_ms": 0,
            "trigger_reason": "TRACK_BIRTH",
            "quality_score": 0.9,
            "occlusion_iou": 0.0,
            "emb_b64": b64,
            **override,
        }
        with pytest.raises(ValidationError):
            TrackletKeyframeEvent(**payload)


def test_reid_search_and_m3_rest_response_schemas() -> None:
    b64 = _valid_emb_b64(seed=3, dim=512)
    req = ReIDSearchRequest(
        emb_b64=b64,
        top_k=5,
        since_ms=1000,
        until_ms=2000,
        cam_ids=["C01", "C02"],
        cls_name="car",
    )
    assert req.top_k == 5
    assert req.get_embedding().shape == (512,)

    # Equal since_ms == until_ms is valid
    req_eq = ReIDSearchRequest(emb_b64=b64, since_ms=1000, until_ms=1000)
    assert req_eq.until_ms == 1000

    # until_ms < since_ms or bad emb_b64 must raise ValidationError (for HTTP 400 CV_API_001)
    with pytest.raises(ValidationError):
        ReIDSearchRequest(emb_b64=b64, since_ms=2000, until_ms=1000)
    with pytest.raises(ValidationError):
        ReIDSearchRequest(emb_b64="bad-b64!")
    with pytest.raises(ValidationError):
        ReIDSearchRequest(emb_b64=_valid_emb_b64(seed=1, dim=256), emb_dim=256)

    summary = LocalTrackletSummary(
        tracklet_instance_uid="C01:1#1",
        cam_id="C01",
        local_id=1,
        cls_id=None,
        cls_name="car",
        start_ts_ms=100,
        end_ts_ms=500,
        keyframe_count=2,
        best_quality_score=0.9,
        status="active",
        world_path=[[1.0, 2.0]],
        coord_space="world",
    )
    assert summary.cls_id is None
    with pytest.raises(ValidationError):
        LocalTrackletSummary(
            tracklet_instance_uid="C01:1#1",
            cam_id="C01",
            local_id=1,
            cls_name="car",
            start_ts_ms=500,
            end_ts_ms=100,
        )

    detail = GlobalTrackDetailResponse(
        global_id="G000001",
        cls_name="car",
        status="active",
        cam_history=["C01"],
        world_path=[[1.0, 2.0]],
        coord_space="world",
        first_seen_ms=100,
        last_seen_ms=500,
        local_tracklets=[summary],
    )
    assert detail.schema_version == "1.0"
    assert len(detail.local_tracklets) == 1

    search_resp = ReIDSearchResponse(
        hits=[
            ReIDSearchHit(
                global_id="G000001",
                cam_id="C01",
                local_id=1,
                cls_name="car",
                score=0.94,
                start_ts_ms=100,
                end_ts_ms=500,
                cam_history=["C01", "C02"],
            )
        ]
    )
    assert search_resp.schema_version == "1.0"
    assert search_resp.hits[0].score == pytest.approx(0.94)

    topo_empty = TopologyResponse(cameras=[], overlap_pairs=[], transition_edges=[])
    assert topo_empty.schema_version == "1.0"
    topo_pop = TopologyResponse(
        cameras=[
            TopologyCameraItem(
                cam_id="C01",
                homography_3x3=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                ground_z0=0.0,
                cam_origin_xyz=[0.0, 0.0, 5.0],
            )
        ],
        overlap_pairs=[["C01", "C02"]],
        transition_edges=[
            {
                "from_cam": "C01",
                "to_cam": "C02",
                "t_min_ms": 0,
                "t_max_ms": 15000,
                "mu_ms": 5000.0,
                "sigma_ms": 3750.0,
                "distance_m": 50.0,
            }
        ],
    )
    assert topo_pop.cameras[0].cam_id == "C01"
    assert topo_pop.transition_edges[0].t_max_ms == 15000


def test_health_response_central_rss_mb_optional_and_finite() -> None:
    h_default = HealthResponse(status="ok")
    assert h_default.central_rss_mb is None

    h_val = HealthResponse(status="ok", central_rss_mb=128.5)
    assert h_val.central_rss_mb == pytest.approx(128.5)

    h_zero = HealthResponse(status="ok", central_rss_mb=0)
    assert isinstance(h_zero.central_rss_mb, float) and h_zero.central_rss_mb == 0.0

    for bad_rss in (float("nan"), float("inf"), float("-inf"), -0.1, True, False):
        with pytest.raises(ValidationError):
            HealthResponse(status="ok", central_rss_mb=bad_rss)  # type: ignore[arg-type]
