"""Unit tests for QualityWeightedPooler, CameraTopology, and SpatioTemporalGraph."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from common.errors import AppError, ErrorCode
from eval.prepare_synthehicle import (
    build_geometry_topology,
    compute_carla_projection_and_homography,
    project_foot_to_world_carla,
)
from tracking.mtmc import (
    CameraTopology,
    QualityWeightedPooler,
    SpatioTemporalGraph,
    TrackletSummary,
)


def _unit_vec(dim: int, index: int) -> np.ndarray:
    vec = np.zeros((dim,), dtype=np.float32)
    vec[index] = 1.0
    return vec


def _make_carla_cam_info(
    cam_xyz: tuple[float, float, float],
    yaw_deg: float = 0.0,
    pitch_deg: float = -15.0,
    width: int = 1920,
    height: int = 1080,
    fov_deg: float = 90.0,
) -> dict[str, object]:
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx
    k_mat = [
        [fx, 0.0, width / 2.0],
        [0.0, fy, height / 2.0],
        [0.0, 0.0, 1.0],
    ]
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rz_inv = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry_inv = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    r_w2c = ry_inv @ rz_inv
    c_w = np.array(cam_xyz, dtype=np.float64)
    t_w2c = -r_w2c @ c_w
    e_mat = np.eye(4, dtype=np.float64)
    e_mat[:3, :3] = r_w2c
    e_mat[:3, 3] = t_w2c
    return {
        "x": float(cam_xyz[0]),
        "y": float(cam_xyz[1]),
        "z": float(cam_xyz[2]),
        "intrinsic_matrix": k_mat,
        "extrinsic_matrix": e_mat.tolist(),
    }


def _make_summary(
    *,
    uid: str,
    cam_id: str,
    local_id: int = 1,
    cls_id: int | None = 2,
    cls_name: str = "car",
    start_ts_ms: int = 0,
    end_ts_ms: int = 1000,
    is_occluded: bool = False,
    world_trajectory: tuple[tuple[int, float, float], ...] = (),
) -> TrackletSummary:
    return TrackletSummary(
        tracklet_instance_uid=uid,
        cam_id=cam_id,
        local_id=local_id,
        cls_id=cls_id,
        cls_name=cls_name,
        start_ts_ms=start_ts_ms,
        end_ts_ms=end_ts_ms,
        pooled_embedding=_unit_vec(512, 0),
        best_quality=0.8,
        is_occluded=is_occluded,
        world_trajectory=world_trajectory,
    )


def _base_topology_dict() -> dict[str, object]:
    eye3 = np.eye(3, dtype=float).tolist()
    return {
        "cameras": {
            "C01": {"homography_3x3": eye3},
            "C02": {"homography_3x3": eye3},
            "C03": {"homography_3x3": eye3},
            "C04": {"homography_3x3": None},
        },
        "overlap_pairs": [["C01", "C02"]],
        "transition_edges": [
            {
                "from_cam": "C01",
                "to_cam": "C03",
                "t_min_ms": 2000,
                "t_max_ms": 10000,
                "mu_ms": 6000.0,
                "sigma_ms": 2000.0,
            },
            {
                "from_cam": "C01",
                "to_cam": "C02",
                "t_min_ms": 0,
                "t_max_ms": 8000,
                "mu_ms": 2000.0,
                "sigma_ms": 2000.0,
            },
        ],
    }


def test_quality_weighted_pooler_dominance_uniform_mean_unbounded_and_cv_mtmc_001() -> None:
    noisy = _unit_vec(512, 0)
    sharp = _unit_vec(512, 1)

    qw_pooler = QualityWeightedPooler(mode="quality_weighted", gamma=3.0, expected_dim=512)
    assert qw_pooler.max_samples is None

    pooled_qw = qw_pooler.pool([noisy, sharp], [0.15, 0.92])
    assert pooled_qw.shape == (512,)
    assert pooled_qw.dtype == np.float32
    assert math.isclose(float(np.linalg.norm(pooled_qw)), 1.0, rel_tol=1e-5, abs_tol=1e-5)
    cos_sharp = float(np.dot(pooled_qw, sharp))
    cos_noisy = float(np.dot(pooled_qw, noisy))
    assert cos_sharp > 0.99
    assert cos_sharp > cos_noisy * 5.0

    # Uniform mean must NOT truncate at M_max=8 when max_samples=None (default).
    mean_pooler = QualityWeightedPooler(mode="uniform_mean", expected_dim=512)
    assert mean_pooler.max_samples is None
    samples = [_unit_vec(512, 0) for _ in range(99)] + [_unit_vec(512, 1)]
    qualities = [0.5] * 100
    pooled_100 = mean_pooler.pool(samples, qualities)
    expected_raw = np.zeros((512,), dtype=np.float64)
    expected_raw[0] = 99.0
    expected_raw[1] = 1.0
    expected_unit = (expected_raw / np.linalg.norm(expected_raw)).astype(np.float32)
    np.testing.assert_allclose(pooled_100, expected_unit, atol=1e-6)

    # Explicit max_samples caps samples when configured.
    capped_pooler = QualityWeightedPooler(mode="uniform_mean", expected_dim=512, max_samples=8)
    pooled_capped = capped_pooler.pool(samples, qualities)
    assert float(np.dot(pooled_capped, _unit_vec(512, 1))) > float(
        np.dot(pooled_100, _unit_vec(512, 1))
    )

    # Numerically stable softmax on large qualities.
    pooled_shifted = qw_pooler.pool([noisy, sharp], [1000.0 + 0.15, 1000.0 + 0.92])
    np.testing.assert_allclose(pooled_shifted, pooled_qw, atol=1e-6)

    # Error cases -> AppError(ErrorCode.CV_MTMC_001)
    nan_vec = _unit_vec(512, 0).copy()
    nan_vec[5] = np.nan
    inf_vec = _unit_vec(512, 0).copy()
    inf_vec[5] = np.inf
    bad_cases = [
        ([noisy, -noisy], [0.8, 0.8]),  # canceling vectors
        ([np.zeros((512,), dtype=np.float32)], [0.9]),  # zero norm
        ([nan_vec, sharp], [0.5, 0.5]),  # NaN embedding
        ([inf_vec, sharp], [0.5, 0.5]),  # Inf embedding
        ([noisy, sharp], [0.5, float("nan")]),  # NaN quality
        ([], []),  # empty
        ([_unit_vec(256, 0)], [0.9]),  # wrong dim
        ([noisy, sharp], [0.5]),  # mismatched length
    ]
    for embs, quals in bad_cases:
        with pytest.raises(AppError) as exc_info:
            qw_pooler.pool(embs, quals)
        assert exc_info.value.code == ErrorCode.CV_MTMC_001


def test_camera_topology_fail_closed_cv_mtmc_004(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(AppError) as exc_info:
        CameraTopology.from_yaml(tmp_path / "does_not_exist.yaml")
    assert exc_info.value.code == ErrorCode.CV_MTMC_004

    # Invalid YAML syntax
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("cameras:\n  C01: [unclosed\n", encoding="utf-8")
    with pytest.raises(AppError) as exc_info:
        CameraTopology.from_yaml(bad_yaml)
    assert exc_info.value.code == ErrorCode.CV_MTMC_004

    # Empty YAML
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("", encoding="utf-8")
    with pytest.raises(AppError) as exc_info:
        CameraTopology.from_yaml(empty_yaml)
    assert exc_info.value.code == ErrorCode.CV_MTMC_004

    # Invalid field cases in from_dict
    def _mutated(fn) -> dict[str, object]:
        d = _base_topology_dict()
        fn(d)
        return d

    invalid_dicts = [
        _mutated(lambda d: d["transition_edges"][0].update({"t_min_ms": -1})),
        _mutated(lambda d: d["transition_edges"][0].update({"t_min_ms": 5000, "t_max_ms": 4000})),
        _mutated(lambda d: d["transition_edges"][0].update({"sigma_ms": 0.0})),
        _mutated(lambda d: d["transition_edges"][0].update({"sigma_ms": -10.0})),
        _mutated(lambda d: d["transition_edges"][0].update({"t_min_ms": True})),
        _mutated(lambda d: d["transition_edges"][0].update({"mu_ms": float("nan")})),
        _mutated(lambda d: d["transition_edges"][0].update({"from_cam": "C99"})),
        _mutated(lambda d: d["transition_edges"][0].update({"to_cam": "C99"})),
        _mutated(lambda d: d["overlap_pairs"].append(["C01", "C99"])),
        _mutated(lambda d: d["overlap_pairs"].append(["C01", "C01"])),
        _mutated(
            lambda d: d["cameras"]["C01"].update(
                {"homography_3x3": [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]]}
            )
        ),
        _mutated(lambda d: d["cameras"]["C01"].update({"homography_3x3": [[True, 0, 0], [0, 1, 0], [0, 0, 1]]})),
        _mutated(lambda d: d.update({"cameras": {}})),
    ]
    for bad in invalid_dicts:
        with pytest.raises(AppError) as exc_info:
            CameraTopology.from_dict(bad)
        assert exc_info.value.code == ErrorCode.CV_MTMC_004

    # Valid round-trip & symmetric overlap normalization
    valid_yaml = tmp_path / "valid.yaml"
    valid_yaml.write_text(yaml.safe_dump(_base_topology_dict()), encoding="utf-8")
    topo = CameraTopology.from_yaml(valid_yaml)
    assert topo.has_homography("C01") is True
    assert topo.has_homography("C04") is False
    assert topo.has_homography("UNKNOWN") is False
    assert ("C01", "C02") in topo.overlap_pairs
    assert ("C02", "C01") in topo.overlap_pairs
    assert topo.allowed_next_cameras("C01", use_cross_cam_st=True) == ["C02", "C03"]
    assert topo.allowed_next_cameras("C01", use_cross_cam_st=False) is None

    round_trip = CameraTopology.from_dict(topo.to_dict())
    assert round_trip.overlap_pairs == topo.overlap_pairs


def test_st_graph_same_cam_invariant_and_relink_early_return() -> None:
    topo = CameraTopology.from_dict(_base_topology_dict())

    # 1) Class compatibility runs BEFORE use_cross_cam_st=False bypass
    st_disabled = SpatioTemporalGraph(topo, use_cross_cam_st=False)
    car_c01 = _make_summary(uid="C01:1#1", cam_id="C01", cls_id=2, cls_name="car", start_ts_ms=0, end_ts_ms=2000)
    person_c03 = _make_summary(
        uid="C03:2#1", cam_id="C03", cls_id=0, cls_name="person", start_ts_ms=5000, end_ts_ms=7000
    )
    moto_c03 = _make_summary(
        uid="C03:3#1", cam_id="C03", cls_id=5, cls_name="motorcycle", start_ts_ms=5000, end_ts_ms=7000
    )
    truck_c03 = _make_summary(
        uid="C03:4#1", cam_id="C03", cls_id=3, cls_name="truck", start_ts_ms=5000, end_ts_ms=7000
    )

    res_person = st_disabled.check_pair(car_c01, person_c03)
    assert res_person.allowed is False
    assert res_person.reason == "class_mismatch"

    res_moto = st_disabled.check_pair(car_c01, moto_c03)
    assert res_moto.allowed is False
    assert res_moto.reason == "class_mismatch"

    # vehicle_group_compatible=True allows car <-> truck even with cross-cam ST disabled or enabled
    res_truck_bypass = st_disabled.check_pair(car_c01, truck_c03)
    assert res_truck_bypass.allowed is True
    assert res_truck_bypass.penalty == 0.0

    st_strict_cls = SpatioTemporalGraph(topo, use_cross_cam_st=True, vehicle_group_compatible=False)
    assert st_strict_cls.check_pair(car_c01, truck_c03).reason == "class_mismatch"

    # 2) same_cam_overlap ALWAYS blocked even when use_cross_cam_st=False
    car_c01_overlap = _make_summary(
        uid="C01:9#1", cam_id="C01", local_id=9, cls_id=2, cls_name="car", start_ts_ms=1500, end_ts_ms=3000
    )
    res_same_overlap = st_disabled.check_pair(car_c01, car_c01_overlap)
    assert res_same_overlap.allowed is False
    assert res_same_overlap.reason == "same_cam_overlap"

    # 3) same_cam_relink early return when allowed and within same_cam_max_gap_ms
    car_c01_later = _make_summary(
        uid="C01:10#1", cam_id="C01", local_id=10, cls_id=2, cls_name="car", start_ts_ms=3200, end_ts_ms=4500
    )
    # Disabled by default -> same_cam_exceeds_gap
    assert st_disabled.check_pair(car_c01, car_c01_later).reason == "same_cam_exceeds_gap"

    st_relink = SpatioTemporalGraph(
        topo, use_cross_cam_st=True, allow_same_cam_relink=True, same_cam_max_gap_ms=2000
    )
    res_relink = st_relink.check_pair(car_c01, car_c01_later)
    assert res_relink.allowed is True
    assert res_relink.penalty == 0.0
    assert res_relink.reason == "same_cam_relink"

    car_c01_too_late = _make_summary(
        uid="C01:11#1", cam_id="C01", local_id=11, cls_id=2, cls_name="car", start_ts_ms=5000, end_ts_ms=6000
    )
    res_too_late = st_relink.check_pair(car_c01, car_c01_too_late)
    assert res_too_late.allowed is False
    assert res_too_late.reason == "same_cam_exceeds_gap"


def test_st_graph_overlapping_sync_trajectory_and_non_overlapping_window() -> None:
    topo = CameraTopology.from_dict(_base_topology_dict())
    st = SpatioTemporalGraph(
        topo,
        use_cross_cam_st=True,
        max_sync_diff_ms=500,
        d_max_nominal_m=2.5,
        d_max_occluded_m=4.5,
        overlap_tolerance_ms=500,
    )

    # 1) Overlapping pair: synchronous world_trajectory (|dt| <= 500 ms)
    u_ov = _make_summary(
        uid="C01:1#1",
        cam_id="C01",
        start_ts_ms=1000,
        end_ts_ms=3000,
        world_trajectory=((1000, 0.0, 0.0), (2000, 1.0, 0.0)),
    )
    v_close = _make_summary(
        uid="C02:2#1",
        cam_id="C02",
        start_ts_ms=1200,
        end_ts_ms=3200,
        world_trajectory=((1200, 0.0, 2.0), (2200, 1.0, 2.0)),
    )
    res_close = st.check_pair(u_ov, v_close)
    assert res_close.allowed is True
    assert math.isclose(res_close.penalty, (2.0 / 2.5) ** 2, rel_tol=1e-6)

    # 3.5m rejected when nominal (2.5m), accepted when occluded (4.5m)
    v_mid = _make_summary(
        uid="C02:3#1",
        cam_id="C02",
        start_ts_ms=1200,
        end_ts_ms=3200,
        is_occluded=False,
        world_trajectory=((1200, 0.0, 3.5), (2200, 1.0, 3.5)),
    )
    assert st.check_pair(u_ov, v_mid).allowed is False
    assert st.check_pair(u_ov, v_mid).reason == "overlap_ground_distance_exceeded"

    v_mid_occ = _make_summary(
        uid="C02:4#1",
        cam_id="C02",
        start_ts_ms=1200,
        end_ts_ms=3200,
        is_occluded=True,
        world_trajectory=((1200, 0.0, 3.5), (2200, 1.0, 3.5)),
    )
    res_occ = st.check_pair(u_ov, v_mid_occ)
    assert res_occ.allowed is True
    assert math.isclose(res_occ.penalty, (3.5 / 4.5) ** 2, rel_tol=1e-6)

    # Missing world_xy (horizon None) during concurrent overlap -> safe neutral pass
    v_missing_xy = _make_summary(
        uid="C02:5#1",
        cam_id="C02",
        start_ts_ms=1100,
        end_ts_ms=2500,
        world_trajectory=(),
    )
    res_neutral = st.check_pair(u_ov, v_missing_xy)
    assert res_neutral.allowed is True
    assert res_neutral.penalty == 0.0

    # Overlapping cameras passing non-concurrently -> falls through to transition edge (t_min=0, early_slack=500)
    v_later_disjoint = _make_summary(
        uid="C02:6#1",
        cam_id="C02",
        start_ts_ms=5000,
        end_ts_ms=7000,
        world_trajectory=((5000, 10.0, 10.0),),
    )
    res_fallthrough = st.check_pair(u_ov, v_later_disjoint)
    assert res_fallthrough.allowed is True
    assert res_fallthrough.dt_ms == 2000
    assert math.isclose(res_fallthrough.penalty, 0.0, abs_tol=1e-9)  # dt == mu_ms == 2000

    # Slightly overlapping within early_slack (-500ms when t_min_ms == 0)
    v_handover = _make_summary(
        uid="C02:7#1",
        cam_id="C02",
        start_ts_ms=2700,
        end_ts_ms=4500,
        world_trajectory=(),  # non-nested: u=[1000,3000], v=[2700,4500]
    )
    # Since intervals overlap [2700,3000] and world_xy missing on v -> neutral pass
    assert st.check_pair(u_ov, v_handover).allowed is True

    # 2) Non-overlapping pair (C01 -> C03: t_min=2000, t_max=10000, mu=6000, sigma=2000)
    u_src = _make_summary(uid="C01:1#1", cam_id="C01", start_ts_ms=1000, end_ts_ms=9000)
    # Fully nested interval -> rejected
    v_nested = _make_summary(uid="C03:2#1", cam_id="C03", start_ts_ms=2000, end_ts_ms=8000)
    res_nested = st.check_pair(u_src, v_nested)
    assert res_nested.allowed is False
    assert res_nested.reason == "non_overlapping_concurrent_interval"

    # Also nested with equal start
    u_short = _make_summary(uid="C01:2#1", cam_id="C01", start_ts_ms=1000, end_ts_ms=3000)
    v_superset = _make_summary(uid="C03:3#1", cam_id="C03", start_ts_ms=1000, end_ts_ms=4000)
    assert st.check_pair(u_short, v_superset).reason == "non_overlapping_concurrent_interval"

    # Transition window & clock_skew_slack_ms
    u_exit = _make_summary(uid="C01:3#1", cam_id="C01", start_ts_ms=0, end_ts_ms=1000)
    v_too_fast = _make_summary(uid="C03:4#1", cam_id="C03", start_ts_ms=2500, end_ts_ms=4000)  # dt=1500 < 2000
    assert st.check_pair(u_exit, v_too_fast).reason == "transition_window_violation"
    # With clock_skew_slack_ms=600 -> [1400, 10600] allows dt=1500!
    res_skew = st.check_pair(u_exit, v_too_fast, clock_skew_slack_ms=600)
    assert res_skew.allowed is True
    assert 0.0 <= res_skew.penalty <= 1.0

    # At mu_ms (dt = 6000) -> P_time == 0.0
    v_nominal = _make_summary(uid="C03:5#1", cam_id="C03", start_ts_ms=7000, end_ts_ms=8500)
    res_nom = st.check_pair(u_exit, v_nominal)
    assert res_nom.allowed is True
    assert math.isclose(res_nom.penalty, 0.0, abs_tol=1e-9)

    # Off-mean (dt = 8000, z = 1.0) -> 1 - exp(-0.5)
    v_off = _make_summary(uid="C03:6#1", cam_id="C03", start_ts_ms=9000, end_ts_ms=10000)
    res_off = st.check_pair(u_exit, v_off)
    assert res_off.allowed is True
    assert math.isclose(res_off.penalty, 1.0 - math.exp(-0.5), rel_tol=1e-6)

    # Missing edge (C03 -> C01 does not exist)
    v_before = _make_summary(uid="C03:7#1", cam_id="C03", start_ts_ms=0, end_ts_ms=500)
    u_after = _make_summary(uid="C01:4#1", cam_id="C01", start_ts_ms=4000, end_ts_ms=5000)
    res_no_edge = st.check_pair(v_before, u_after)
    assert res_no_edge.allowed is False
    assert res_no_edge.reason == "no_topology_edge"


def test_carla_projection_in_topology_guards_horizon() -> None:
    cam_info = _make_carla_cam_info((10.0, -5.0, 6.0), yaw_deg=10.0, pitch_deg=-15.0)
    calib = compute_carla_projection_and_homography(cam_info, ground_z0=0.0)
    topo_dict = build_geometry_topology({"C01": calib}, (1920, 1080))
    topo = CameraTopology.from_dict(topo_dict)

    h_i2w = np.asarray(calib["H_img_to_world"], dtype=np.float64)
    e_mat = np.asarray(calib["extrinsic_matrix"], dtype=np.float64)
    p_mat = np.asarray(calib["projection_matrix"], dtype=np.float64)
    cam_xy = (float(calib["cam_origin_xyz"][0]), float(calib["cam_origin_xyz"][1]))

    # Valid point in front of camera
    xw = np.array([32.0, -1.5, 0.0, 1.0], dtype=np.float64)
    uv_hom = p_mat @ xw
    uv = (float(uv_hom[0] / uv_hom[2]), float(uv_hom[1] / uv_hom[2]))
    pt_topo = topo.project_foot_to_world("C01", uv)
    pt_eval = project_foot_to_world_carla(uv, h_i2w, e_mat, cam_xy, ground_z0=0.0, max_world_dist_m=200.0)
    assert pt_topo is not None and pt_eval is not None
    assert math.isclose(pt_topo[0], pt_eval[0], abs_tol=1e-9)
    assert math.isclose(pt_topo[1], pt_eval[1], abs_tol=1e-9)

    # Above horizon (x_fwd <= 0.0) -> None
    assert topo.project_foot_to_world("C01", (960.0, 20.0)) is None

    # Distance > 200m -> None
    far_hom = p_mat @ np.array([300.0, 40.0, 0.0, 1.0], dtype=np.float64)
    far_uv = (float(far_hom[0] / far_hom[2]), float(far_hom[1] / far_hom[2]))
    assert topo.project_foot_to_world("C01", far_uv) is None

    # |w_hom| < 1e-6 -> None
    topo_small_w = CameraTopology.from_dict(
        {
            "cameras": {
                "C01": {
                    "homography_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1e-8]],
                    "extrinsic_matrix": e_mat.tolist(),
                }
            }
        }
    )
    assert topo_small_w.project_foot_to_world("C01", (500.0, 300.0)) is None

    # Non-finite pixel -> None
    assert topo.project_foot_to_world("C01", (float("nan"), 500.0)) is None


def test_mtmc_package_lazy_import_has_no_heavy_deps() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; import tracking.mtmc; "
        "import tracking.mtmc.pooling; import tracking.mtmc.topology; "
        "forbidden = {'cv2', 'torch', 'onnxruntime', 'qdrant_client', 'eval', 'edge', 'central', 'ultralytics', 'nats', 'fastapi'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Unexpected imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
