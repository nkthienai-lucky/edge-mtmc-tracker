"""Unit tests for M5 geometry validation, 2D primitives, and Pydantic schema contracts."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
from pydantic import ValidationError

from common.errors import AppError, ErrorCode
from common.schemas import (
    AbandonedCandidateBatchRequest,
    AbandonedCandidateItem,
    AlertItem,
    AlertPatchRequest,
    AlertsListResponse,
    CameraROIsUpdateRequest,
    CameraROIsUpdateResponse,
    TopologyCameraItem,
    ZoneROISchema,
)


def test_analytics_lazy_import_purity() -> None:
    """Importing analytics and analytics.geometry must not eagerly load cv2 or torch."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, analytics, analytics.geometry; "
                "assert 'cv2' not in sys.modules, 'cv2 loaded eagerly'; "
                "assert 'torch' not in sys.modules, 'torch loaded eagerly'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"


def test_validate_zone_geometry_accepts_valid_polygons_and_fences() -> None:
    from analytics.geometry import ZoneROI, validate_zone_geometry

    # Rectangle polygon
    rect = ZoneROI(
        zone_id="np_1",
        zone_type="no_parking",
        coord_space="world",
        vertices=[(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)],
    )
    pts = validate_zone_geometry(rect)
    assert pts == [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)]

    # Concave L-polygon
    l_poly = ZoneROISchema(
        zone_id="rz_1",
        zone_type="restricted_zone",
        coord_space="world",
        vertices=[[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [4.0, 5.0], [4.0, 10.0], [0.0, 10.0]],
    )
    l_pts = validate_zone_geometry(l_poly)
    assert len(l_pts) == 6

    # Strips closing duplicate vertex on 4-item triangle [a, b, c, a]
    closed_tri = ZoneROI(
        zone_id="tri_1",
        zone_type="sensitive_zone",
        coord_space="world",
        vertices=[(0.0, 0.0), (4.0, 0.0), (2.0, 3.0), (0.0, 0.0)],
    )
    assert validate_zone_geometry(closed_tri) == [(0.0, 0.0), (4.0, 0.0), (2.0, 3.0)]

    # Monotonic straight 3-vertex virtual fence is allowed
    straight_fence = ZoneROI(
        zone_id="vf_straight",
        zone_type="virtual_fence",
        coord_space="world",
        vertices=[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)],
    )
    assert validate_zone_geometry(straight_fence) == [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]

    # 2-vertex virtual fence is allowed
    two_pt_fence = ZoneROI(
        zone_id="vf_2pt",
        zone_type="virtual_fence",
        coord_space="pixel",
        vertices=[(10.0, 20.0), (110.0, 20.0)],
    )
    assert validate_zone_geometry(two_pt_fence) == [(10.0, 20.0), (110.0, 20.0)]


@pytest.mark.parametrize(
    "zone_type,vertices",
    [
        # 3-item [a, b, a] becomes 2 vertices after stripping closing vertex -> < 3
        ("no_parking", [(0.0, 0.0), (5.0, 0.0), (0.0, 0.0)]),
        # Too few vertices
        ("restricted_zone", [(0.0, 0.0), (5.0, 0.0)]),
        ("virtual_fence", [(0.0, 0.0)]),
        # Zero-area collinear polygon
        ("no_parking", [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]),
        # Self-intersecting bowtie polygon
        ("restricted_zone", [(0.0, 0.0), (10.0, 10.0), (10.0, 0.0), (0.0, 10.0)]),
        # Figure-8 shared vertex polygon
        (
            "sensitive_zone",
            [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0), (10.0, 10.0), (0.0, 10.0), (5.0, 5.0)],
        ),
        # Duplicate consecutive vertex
        ("abandon_zone", [(0.0, 0.0), (0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]),
        # 3-vertex 180-deg foldback virtual_fence
        ("virtual_fence", [(0.0, 0.0), (10.0, 0.0), (5.0, 0.0)]),
        # Self-intersecting virtual_fence
        ("virtual_fence", [(0.0, 0.0), (10.0, 10.0), (10.0, 0.0), (0.0, 10.0)]),
        # Zero-length virtual_fence
        ("virtual_fence", [(1.0, 1.0), (1.0, 1.0)]),
        # Non-finite / bool vertex values
        ("no_parking", [(0.0, 0.0), (math.nan, 0.0), (5.0, 5.0)]),
        ("no_parking", [(0.0, 0.0), (math.inf, 0.0), (5.0, 5.0)]),
        ("no_parking", [(True, 0.0), (5.0, 0.0), (5.0, 5.0)]),
    ],
)
def test_validate_zone_geometry_rejects_invalid_geometries(
    zone_type: str, vertices: list[tuple[float, float]]
) -> None:
    from analytics.geometry import ZoneROI, validate_zone_geometry

    zone = ZoneROI(
        zone_id="bad_zone",
        zone_type=zone_type,  # type: ignore[arg-type]
        coord_space="world",
        vertices=vertices,  # type: ignore[arg-type]
    )
    with pytest.raises(AppError) as exc_info:
        validate_zone_geometry(zone)
    assert exc_info.value.code == ErrorCode.CV_RULE_002
    assert exc_info.value.meta.http_status == 400


def test_point_in_polygon_and_distance() -> None:
    from analytics.geometry import point_in_polygon, point_to_polygon_distance

    # Concave L-shape
    l_poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (4.0, 5.0), (4.0, 10.0), (0.0, 10.0)]
    # Interior
    assert point_in_polygon((2.0, 2.0), l_poly) is True
    assert point_in_polygon((2.0, 8.0), l_poly) is True
    assert point_to_polygon_distance((2.0, 2.0), l_poly) == 0.0
    # Edge boundary & vertex
    assert point_in_polygon((5.0, 0.0), l_poly) is True
    assert point_in_polygon((4.0, 5.0), l_poly) is True
    assert point_to_polygon_distance((5.0, 0.0), l_poly) == 0.0
    # Exterior (in the L cutout and outside)
    assert point_in_polygon((7.0, 8.0), l_poly) is False
    assert point_to_polygon_distance((7.0, 8.0), l_poly) == pytest.approx(3.0)
    assert point_in_polygon((-2.0, 5.0), l_poly) is False
    assert point_to_polygon_distance((-2.0, 5.0), l_poly) == pytest.approx(2.0)


def test_segments_cross() -> None:
    from analytics.geometry import segments_cross

    # Crossing X
    assert segments_cross((0.0, 0.0), (10.0, 10.0), (0.0, 10.0), (10.0, 0.0)) is True
    # Parallel / disjoint
    assert segments_cross((0.0, 0.0), (10.0, 0.0), (0.0, 1.0), (10.0, 1.0)) is False
    # T-junction touching
    assert segments_cross((0.0, 0.0), (10.0, 0.0), (5.0, 0.0), (5.0, 5.0)) is True
    # Collinear overlapping
    assert segments_cross((0.0, 0.0), (10.0, 0.0), (5.0, 0.0), (15.0, 0.0)) is True
    # Collinear disjoint
    assert segments_cross((0.0, 0.0), (4.0, 0.0), (5.0, 0.0), (10.0, 0.0)) is False


def test_polyline_crossed_directed() -> None:
    from analytics.geometry import polyline_crossed_directed

    # Fence from (0, 0) to (10, 0):
    # left side is y > 0 (+), right side is y < 0 (-)
    fence = [(0.0, 0.0), (10.0, 0.0)]

    # Stationary returns 0
    assert polyline_crossed_directed((5.0, 1.0), (5.0, 1.0), fence, direction="any") == 0
    # Non-crossing returns 0
    assert polyline_crossed_directed((5.0, 2.0), (5.0, 1.0), fence, direction="any") == 0

    # Moving from y=-1 (right) to y=+1 (left) is right_to_left
    assert polyline_crossed_directed((5.0, -1.0), (5.0, 1.0), fence, direction="right_to_left") == 1
    assert polyline_crossed_directed((5.0, -1.0), (5.0, 1.0), fence, direction="left_to_right") == -1
    assert polyline_crossed_directed((5.0, -1.0), (5.0, 1.0), fence, direction="any") == 1

    # Moving from y=+1 (left) to y=-1 (right) is left_to_right
    assert polyline_crossed_directed((5.0, 1.0), (5.0, -1.0), fence, direction="left_to_right") == 1
    assert polyline_crossed_directed((5.0, 1.0), (5.0, -1.0), fence, direction="right_to_left") == -1
    assert polyline_crossed_directed((5.0, 1.0), (5.0, -1.0), fence, direction="any") == 1


def test_m5_schemas_validation_and_defaults() -> None:
    # Valid ZoneROISchema (kept structural, e.g., empty vertices allowed at schema level
    # so API handler can check 404 cam_id before 400 CV_RULE_002)
    roi = ZoneROISchema(
        zone_id="z1",
        zone_type="no_parking",
        coord_space="world",
        vertices=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
        target_classes=["car"],
        params={"confirm_sec": 30.0, "require_prior_owner": True, "direction": "any"},
    )
    assert roi.enabled is True
    req = CameraROIsUpdateRequest(rois=[roi])
    resp = CameraROIsUpdateResponse(cam_id="C01", rois=req.rois)
    assert resp.schema_version == "1.0"

    # TopologyCameraItem defaults rois=[]
    topo_cam = TopologyCameraItem(cam_id="C01")
    assert topo_cam.rois == []

    # ZoneROISchema stays structural for empty vertices; validate_zone_geometry rejects it
    from analytics.geometry import ZoneROI, validate_zone_geometry

    empty_roi = ZoneROISchema(zone_id="z_empty", zone_type="no_parking", vertices=[])
    with pytest.raises(AppError) as exc_info:
        validate_zone_geometry(empty_roi)
    assert exc_info.value.code == ErrorCode.CV_RULE_002
    assert ZoneROI.from_schema(roi).vertices == [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]

    # Reject bool/NaN/Inf in ZoneROISchema vertices & params
    for bad in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            ZoneROISchema(
                zone_id="z_bad",
                zone_type="no_parking",
                vertices=[[bad, 0.0], [1.0, 0.0], [1.0, 1.0]],  # type: ignore[list-item]
            )
    for bad_num in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            ZoneROISchema(
                zone_id="z_bad_param",
                zone_type="no_parking",
                vertices=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                params={"confirm_sec": bad_num},
            )

    # AlertItem & AlertsListResponse & AlertPatchRequest
    alert = AlertItem(
        alert_id="alt_1",
        rule_type="LOITERING",
        severity="medium",
        global_id="G0001",
        cam_id="C01",
        zone_id="z1",
        state="CONFIRMED",
        triggered_ts_ms=1000,
        confirmed_ts_ms=46000,
        dwell_sec=45.0,
        evidence_meta={"owner_global_id": "G0002"},
    )
    alerts_resp = AlertsListResponse(alerts=[alert], total=1)
    assert alerts_resp.schema_version == "1.0"

    for bad_val in (True, False, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            AlertItem(
                alert_id="alt_bad",
                rule_type="LOITERING",
                severity="medium",
                global_id="G0001",
                cam_id="C01",
                zone_id="z1",
                state="CONFIRMED",
                triggered_ts_ms=1000,
                confirmed_ts_ms=46000,
                dwell_sec=bad_val,  # type: ignore[arg-type]
            )
    with pytest.raises(ValidationError):
        AlertItem(
            alert_id="alt_bad_ts",
            rule_type="LOITERING",
            severity="medium",
            global_id="G0001",
            cam_id="C01",
            zone_id="z1",
            state="CONFIRMED",
            triggered_ts_ms=True,  # type: ignore[arg-type]
            confirmed_ts_ms=46000,
        )

    patch = AlertPatchRequest(action="false_positive", note="false alarm test")
    assert patch.action == "false_positive"
    with pytest.raises(ValidationError):
        AlertPatchRequest(action="invalid")  # type: ignore[arg-type]

    # AbandonedCandidateItem & batch request
    cand = AbandonedCandidateItem(
        blob_id="b1",
        bbox_xyxy=[10.0, 20.0, 50.0, 60.0],
        centroid_xy=[30.0, 40.0],
        foot_xy=[30.0, 60.0],
        coord_space="pixel",
        area_px=1600.0,
    )
    batch = AbandonedCandidateBatchRequest(cam_id="C01", ts_ms=2000, candidates=[cand])
    assert len(batch.candidates) == 1

    # Inverted bbox x2 <= x1 or y2 <= y1
    for bad_box in (
        [50.0, 20.0, 50.0, 60.0],
        [55.0, 20.0, 50.0, 60.0],
        [10.0, 60.0, 50.0, 60.0],
        [10.0, 65.0, 50.0, 60.0],
        [True, 20.0, 50.0, 60.0],
        [10.0, 20.0, float("nan"), 60.0],
    ):
        with pytest.raises(ValidationError):
            AbandonedCandidateItem(
                blob_id="b_bad",
                bbox_xyxy=bad_box,  # type: ignore[arg-type]
                centroid_xy=[30.0, 40.0],
                area_px=100.0,
            )


def test_validate_zone_geometry_params_validation() -> None:
    from analytics.geometry import ZoneROI, validate_zone_geometry

    valid_verts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    bad_param_cases = [
        ("no_parking", {"confirm_sec": -1.0}),
        ("no_parking", {"confirm_sec": True}),
        ("no_parking", {"confirm_sec": float("nan")}),
        ("no_parking", {"confirm_sec": 1e308}),
        ("no_parking", {"displacement_window_sec": 0.0}),
        ("no_parking", {"displacement_window_sec": -2.0}),
        ("no_parking", {"displacement_window_sec": False}),
        ("sensitive_zone", {"max_gap_sec": -0.5}),
        ("sensitive_zone", {"max_gap_sec": True}),
        ("virtual_fence", {"direction": "diagonal"}),
        ("virtual_fence", {"direction": 123}),
    ]
    for ztype, bad_params in bad_param_cases:
        verts = [(0.0, 0.0), (10.0, 0.0)] if ztype == "virtual_fence" else valid_verts
        zone = ZoneROI(
            zone_id="z_bad_p",
            zone_type=ztype,  # type: ignore[arg-type]
            coord_space="world",
            vertices=verts,
            params=bad_params,
        )
        with pytest.raises(AppError) as exc_info:
            validate_zone_geometry(zone)
        assert exc_info.value.code == ErrorCode.CV_RULE_002
        assert exc_info.value.meta.http_status == 400

    # Valid params succeed
    ok_fence = ZoneROI(
        zone_id="vf_ok",
        zone_type="virtual_fence",
        coord_space="world",
        vertices=[(0.0, 0.0), (10.0, 0.0)],
        params={"direction": "left_to_right", "confirm_sec": 0.0},
    )
    assert len(validate_zone_geometry(ok_fence)) == 2
