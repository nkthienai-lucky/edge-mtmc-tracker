"""Unit tests for VideoFileSource, Synthehicle class mapping, and CARLA geometry prep."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from edge.ingest import VideoFileSource
from eval.class_mapping import (
    SYNTHEHICLE_TO_CANONICAL,
    VEHICLE_CANONICAL_CLS_IDS,
    filter_detections_by_class,
)
from eval.prepare_synthehicle import (
    build_geometry_topology,
    compute_carla_projection_and_homography,
    prepare_synthehicle_scene,
    project_foot_to_world_carla,
    sanitize_hf_conflict_text,
)
from tracking.types import Detection


def _make_carla_cam_info(
    cam_xyz: tuple[float, float, float],
    yaw_deg: float = 0.0,
    pitch_deg: float = -15.0,
    width: int = 1920,
    height: int = 1080,
    fov_deg: float = 90.0,
) -> dict[str, object]:
    """Build a valid CARLA-convention camera_info dict (x_fwd, y_right, z_up)."""
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx
    k_mat = [
        [fx, 0.0, width / 2.0],
        [0.0, fy, height / 2.0],
        [0.0, 0.0, 1.0],
    ]

    # World-to-camera rotation: pitch around Y (right), yaw around Z (up).
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    rz_inv = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # In CARLA left-handed (x_fwd, y_right, z_up), nose-down pitch raises ground in camera frame.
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


def _write_mp4(path: Path, num_frames: int = 6, fps: float = 25.0, wh: tuple[int, int] = (64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, wh)
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for idx in range(num_frames):
            frame = np.full((wh[1], wh[0], 3), (idx * 30) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_sanitize_hf_conflict_text_strips_git_lfs_markers_and_rejects_malformed() -> None:
    cam_json = json.dumps({"x": 1.0, "y": 2.0, "z": 5.0})
    wrapped_json = (
        "<<<<<<< HEAD\n"
        "version https://git-lfs.github.com/spec/v1\n"
        "=======\n"
        f"{cam_json}\n"
        ">>>>>>> origin/main\n"
    )
    cleaned_json = sanitize_hf_conflict_text(wrapped_json)
    assert json.loads(cleaned_json) == {"x": 1.0, "y": 2.0, "z": 5.0}

    ini_body = "[Sequence]\nname=C01\nframeRate=10\nseqLength=1800\n"
    wrapped_ini = (
        "<<<<<<< HEAD\n"
        "[Sequence]\nframeRate=30\n"
        "=======\n"
        f"{ini_body}"
        ">>>>>>> 1234567890abcdef\n"
    )
    cleaned_ini = sanitize_hf_conflict_text(wrapped_ini)
    assert "frameRate=10" in cleaned_ini
    assert "frameRate=30" not in cleaned_ini

    # Clean inputs also pass
    assert json.loads(sanitize_hf_conflict_text(cam_json)) == {"x": 1.0, "y": 2.0, "z": 5.0}
    assert "frameRate=10" in sanitize_hf_conflict_text(ini_body)

    # Malformed conflict markers or unparseable body must raise ValueError
    for bad in (
        "<<<<<<< HEAD\n{}\n",
        "=======\n{}\n>>>>>>> branch\n",
        "<<<<<<< HEAD\n{}\n=======\n{}\n",
        "<<<<<<< HEAD\n<<<<<<< nested\n=======\n{}\n>>>>>>> b\n",
        "<<<<<<< HEAD\na\n=======\nnot valid json or ini\n>>>>>>> b\n",
    ):
        with pytest.raises(ValueError):
            sanitize_hf_conflict_text(bad)


def test_carla_projection_matches_gt_and_rejects_horizon_and_behind_camera() -> None:
    cam_info = _make_carla_cam_info((10.0, -5.0, 6.0), yaw_deg=10.0, pitch_deg=-15.0)
    calib = compute_carla_projection_and_homography(cam_info, ground_z0=0.0)

    k_mat = np.asarray(calib["intrinsic_matrix"], dtype=np.float64)
    e_mat = np.asarray(calib["extrinsic_matrix"], dtype=np.float64)
    h_i2w = np.asarray(calib["H_img_to_world"], dtype=np.float64)
    s_mat = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    p_expected = k_mat @ s_mat @ e_mat[:3, :]
    np.testing.assert_allclose(np.asarray(calib["projection_matrix"]), p_expected, atol=1e-9)

    # Known ground point in front of camera
    xw = np.array([32.0, -1.5, 0.0, 1.0], dtype=np.float64)
    uv_hom = p_expected @ xw
    u, v = float(uv_hom[0] / uv_hom[2]), float(uv_hom[1] / uv_hom[2])

    recovered = project_foot_to_world_carla(
        (u, v),
        h_i2w,
        e_mat,
        (float(cam_info["x"]), float(cam_info["y"])),  # type: ignore[arg-type]
        ground_z0=0.0,
        max_world_dist_m=200.0,
    )
    assert recovered is not None
    reproj_hom = p_expected @ np.array([recovered[0], recovered[1], 0.0, 1.0], dtype=np.float64)
    reproj_uv = (float(reproj_hom[0] / reproj_hom[2]), float(reproj_hom[1] / reproj_hom[2]))
    assert math.hypot(reproj_uv[0] - u, reproj_uv[1] - v) < 1e-2

    # 1) |w_hom| < 1e-6 (horizon / parallel ray) -> None
    h_singular_w = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1e-8]], dtype=np.float64)
    assert (
        project_foot_to_world_carla((500.0, 300.0), h_singular_w, e_mat, (10.0, -5.0))
        is None
    )

    # 2) Above-horizon pixel: |w_hom| >= 1e-6, but intersection lies behind camera (x_fwd <= 0.0)
    above_horizon_px = (960.0, 20.0)
    raw_hom = h_i2w @ np.array([above_horizon_px[0], above_horizon_px[1], 1.0], dtype=np.float64)
    assert abs(float(raw_hom[2])) >= 1e-6
    assert (
        project_foot_to_world_carla(above_horizon_px, h_i2w, e_mat, (10.0, -5.0))
        is None
    )

    # 3) Point far in front of camera (> 200 m) -> None
    far_xw = np.array([300.0, 40.0, 0.0, 1.0], dtype=np.float64)
    far_hom = p_expected @ far_xw
    far_uv = (float(far_hom[0] / far_hom[2]), float(far_hom[1] / far_hom[2]))
    assert (
        project_foot_to_world_carla(
            far_uv, h_i2w, e_mat, (10.0, -5.0), max_world_dist_m=200.0
        )
        is None
    )


def test_prepare_synthehicle_scene_preserves_gt_and_builds_zero_leakage_topology(
    tmp_path: Path,
) -> None:
    def _build_raw_scene(root: Path, gt_lines_c01: list[str], gt_lines_c02: list[str]) -> Path:
        c01_info = _make_carla_cam_info((0.0, 0.0, 6.0), yaw_deg=0.0, pitch_deg=-15.0)
        c02_info = _make_carla_cam_info((28.0, 2.0, 6.0), yaw_deg=180.0, pitch_deg=-15.0)

        for cam_id, info, gt_lines in (
            ("C01", c01_info, gt_lines_c01),
            ("C02", c02_info, gt_lines_c02),
        ):
            cam_dir = root / cam_id
            _write_mp4(cam_dir / "out_rgb" / "video.mp4", num_frames=4, fps=10.0, wh=(1920, 1080))
            (cam_dir / "gt").mkdir(parents=True, exist_ok=True)
            (cam_dir / "gt" / "gt.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
            (cam_dir / "camera_info.txt").write_text(
                f"<<<<<<< HEAD\n{{}}\n=======\n{json.dumps(info)}\n>>>>>>> main\n",
                encoding="utf-8",
            )
            (cam_dir / "seqinfo.ini").write_text(
                "<<<<<<< HEAD\n[Sequence]\nframeRate=99\n=======\n"
                f"[Sequence]\nname={cam_id}\nimDir=out_rgb\nframeRate=10\nseqLength=4\n"
                "imWidth=1920\nimHeight=1080\nimExt=.mp4\n>>>>>>> main\n",
                encoding="utf-8",
            )
        return root

    gt_c01_a = [
        "1,10,900,600,120,80,1,3,1,1",  # ground vehicle -> projectable
        "2,10,900,5,100,15,1,7,1,1",  # above horizon (foot_y = 20) -> nan,nan but preserved!
    ]
    gt_c02_a = ["1,10,850,620,110,70,1,3,1,1"]

    raw_a = _build_raw_scene(tmp_path / "raw_a", gt_c01_a, gt_c02_a)
    out_a = prepare_synthehicle_scene(raw_a, tmp_path / "out_a")

    gt_mtmc_lines = [
        line for line in (out_a / "gt_mtmc.txt").read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(gt_mtmc_lines) == 3
    parsed_rows = [line.split(",") for line in gt_mtmc_lines]
    assert all(len(cols) == 10 for cols in parsed_rows)

    horizon_row = next(cols for cols in parsed_rows if cols[0] == "C01" and cols[2] == "2")
    assert horizon_row[7] == "nan" and horizon_row[8] == "nan"
    assert int(horizon_row[9]) == 3  # Synthehicle 7 -> canonical truck (3)

    topo = yaml.safe_load((out_a / "topology.yaml").read_text(encoding="utf-8"))
    assert set(topo["cameras"]) == {"C01", "C02"}
    for cam_id in ("C01", "C02"):
        cam_entry = topo["cameras"][cam_id]
        assert len(cam_entry["homography_3x3"]) == 3
        assert len(cam_entry["extrinsic_matrix"]) == 4
        assert "ground_z0" in cam_entry
        assert len(cam_entry["cam_origin_xyz"]) == 3

    assert len(topo["transition_edges"]) == 2
    for edge in topo["transition_edges"]:
        assert 0 <= edge["t_min_ms"] <= edge["t_max_ms"]
        assert edge["sigma_ms"] > 0

    # Overlapping pair symmetry check
    assert ["C01", "C02"] in topo["overlap_pairs"]
    assert ["C02", "C01"] in topo["overlap_pairs"]

    # Altering GT IDs and frames must produce byte-identical topology.yaml (zero GT leakage)
    gt_c01_b = ["1,999,100,700,80,60,1,2,1,1", "4,888,200,720,90,70,1,8,1,1"]
    gt_c02_b = ["3,777,400,650,100,90,1,4,1,1"]
    raw_b = _build_raw_scene(tmp_path / "raw_b", gt_c01_b, gt_c02_b)
    out_b = prepare_synthehicle_scene(raw_b, tmp_path / "out_b")
    assert (out_a / "topology.yaml").read_bytes() == (out_b / "topology.yaml").read_bytes()

    # Unknown Synthehicle class ID must fail fast
    raw_bad = _build_raw_scene(tmp_path / "raw_bad", ["1,1,100,600,50,50,1,99,1,1"], gt_c02_a)
    with pytest.raises(ValueError):
        prepare_synthehicle_scene(raw_bad, tmp_path / "out_bad")


def test_build_geometry_topology_respects_max_direct_edge_distance() -> None:
    c01 = compute_carla_projection_and_homography(_make_carla_cam_info((0.0, 0.0, 6.0)))
    c03 = compute_carla_projection_and_homography(_make_carla_cam_info((400.0, 0.0, 6.0)))
    topo = build_geometry_topology(
        {"C01": c01, "C03": c03},
        image_size_wh=(1920, 1080),
        max_direct_edge_distance_m=250.0,
    )
    assert topo["overlap_pairs"] == []
    assert topo["transition_edges"] == []


def test_video_file_source_lifecycle_and_timestamps(tmp_path: Path, monkeypatch) -> None:
    video_path = tmp_path / "C01" / "out_rgb" / "video.mp4"
    _write_mp4(video_path, num_frames=6, fps=25.0, wh=(64, 48))

    seqinfo_path = tmp_path / "C01" / "seqinfo.ini"
    seqinfo_path.write_text(
        "<<<<<<< HEAD\n[Sequence]\nframeRate=60\n=======\n"
        "[Sequence]\nname=C01\nframeRate=10\nseqLength=6\n>>>>>>> main\n",
        encoding="utf-8",
    )

    src = VideoFileSource(video_path, cam_id="C01")
    assert src.cam_id == "C01"
    assert src.fps == pytest.approx(10.0)  # auto-discovered parent.parent/seqinfo.ini precedence
    assert src.read() is None  # None before open()

    with src:
        pkts = []
        while (pkt := src.read()) is not None:
            pkts.append(pkt)
        assert src.read() is None  # EOF stays None

    # Idempotent close() and read() after close()
    src.close()
    assert src.read() is None

    assert [p.frame_id for p in pkts] == [1, 2, 3, 4, 5, 6]
    assert [p.ts_ms for p in pkts] == [round((fid - 1) * 1000.0 / 10.0) for fid in range(1, 7)]
    assert all(p.cam_id == "C01" and p.fps == pytest.approx(10.0) for p in pkts)
    assert pkts[0].image_bgr.shape == (48, 64, 3)

    # fps_override takes precedence over seqinfo.ini
    src_override = VideoFileSource(video_path, cam_id="C01", fps_override=15.0, seqinfo_path=seqinfo_path)
    assert src_override.fps == pytest.approx(15.0)
    src_override.close()

    # Corrupt frame handling logs CV_INGEST_002 and increments corrupt_frames_count
    from common.logging import get_logger

    buf = io.StringIO()
    logger = get_logger("edge.ingest", stream=buf)
    valid_img = np.full((48, 64, 3), 120, dtype=np.uint8)
    empty_img = np.empty((0, 0, 3), dtype=np.uint8)

    class FakeCap:
        def __init__(self, *_args, **_kwargs) -> None:
            self._step = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 20.0 if prop_id == cv2.CAP_PROP_FPS else 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            self._step += 1
            if self._step == 1:
                return True, valid_img
            if self._step == 2:
                return True, empty_img
            if self._step == 3:
                return True, valid_img
            return False, None

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    src_corrupt = VideoFileSource(video_path, cam_id="C01", fps_override=20.0, logger=logger)
    with src_corrupt:
        p1 = src_corrupt.read()
        p2 = src_corrupt.read()
        p3 = src_corrupt.read()
    assert p1 is not None and p1.frame_id == 1 and p1.ts_ms == 0
    assert p2 is not None and p2.frame_id == 3 and p2.ts_ms == 100
    assert p3 is None
    assert src_corrupt.corrupt_frames_count == 1
    assert "CV_INGEST_002" in buf.getvalue()

    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "missing.mp4", cam_id="C01")


def test_filter_detections_by_class_keeps_vehicle_classes_only() -> None:
    assert VEHICLE_CANONICAL_CLS_IDS == frozenset({2, 3, 4, 5})
    assert set(SYNTHEHICLE_TO_CANONICAL.values()) == set(VEHICLE_CANONICAL_CLS_IDS)

    det_mixed = Detection(
        xyxy=np.array(
            [
                [10.0, 10.0, 30.0, 50.0],  # person (0) -> drop
                [40.0, 20.0, 60.0, 60.0],  # bicycle (1) -> drop
                [100.0, 100.0, 200.0, 180.0],  # car (2) -> keep
                [220.0, 110.0, 350.0, 220.0],  # truck (3) -> keep
                [400.0, 120.0, 560.0, 260.0],  # bus (4) -> keep
                [600.0, 130.0, 650.0, 190.0],  # motorcycle (5) -> keep
            ],
            dtype=np.float32,
        ),
        conf=np.array([0.9, 0.85, 0.92, 0.88, 0.81, 0.77], dtype=np.float32),
        cls_id=np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),
    )
    det_only_non_vehicle = Detection(
        xyxy=np.array([[0.0, 0.0, 20.0, 40.0]], dtype=np.float32),
        conf=np.array([0.95], dtype=np.float32),
        cls_id=np.array([0], dtype=np.int32),
    )

    out = filter_detections_by_class([det_mixed, det_only_non_vehicle], VEHICLE_CANONICAL_CLS_IDS)
    assert len(out) == 2
    assert out[0].cls_id.tolist() == [2, 3, 4, 5]
    assert out[0].xyxy.shape == (4, 4)
    np.testing.assert_allclose(out[0].conf, [0.92, 0.88, 0.81, 0.77], rtol=1e-6)
    assert out[1].xyxy.shape == (0, 4)
    assert out[1].conf.shape == (0,)
    assert out[1].cls_id.shape == (0,)
