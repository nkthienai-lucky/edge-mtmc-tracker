"""Download, clean, calibrate, and prepare Synthehicle multi-camera scenes for MTMC."""

from __future__ import annotations

import argparse
import configparser
import json
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from eval.class_mapping import SYNTHEHICLE_TO_CANONICAL

_DEFAULT_DATASET_CONFIG = Path("configs/datasets/synthehicle_val.yaml")
_CARLA_PINHOLE_SWAP = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
_GRID_COLS = 16
_GRID_ROWS = 12
_FOOTPRINT_MAX_DIST_M = 120.0
_OVERLAP_MIN_DIST_M = 10.0
_V_MIN_MPS = 2.0
_V_MAX_MPS = 22.0
_V_NOM_MPS = 10.0
_MIN_T_MAX_MS = 15_000
_MIN_SIGMA_MS = 3000.0


def _strip_conflict_blocks(raw: str) -> str:
    """Strip git conflict markers, keeping lines outside blocks and in the incoming branch."""
    lines = raw.splitlines(keepends=True)
    if not any(line.startswith(("<<<<<<<", "=======", ">>>>>>>")) for line in lines):
        return raw

    out: list[str] = []
    state = "normal"
    for line in lines:
        if line.startswith("<<<<<<<"):
            if state != "normal":
                raise ValueError("Nested or unexpected '<<<<<<<' git conflict marker.")
            state = "ours"
        elif line.startswith("======="):
            if state != "ours":
                raise ValueError("Unexpected '=======' git conflict marker without '<<<<<<<'.")
            state = "theirs"
        elif line.startswith(">>>>>>>"):
            if state != "theirs":
                raise ValueError("Unexpected '>>>>>>>' git conflict marker without '======='.")
            state = "normal"
        elif state in ("normal", "theirs"):
            out.append(line)

    if state != "normal":
        raise ValueError("Unclosed git conflict marker in HuggingFace file.")
    return "".join(out)


def sanitize_hf_conflict_text(raw: str) -> str:
    """Strip HuggingFace git conflict markers and validate JSON or [Sequence] INI content."""
    cleaned = _strip_conflict_blocks(raw)
    stripped = cleaned.strip()
    if not stripped:
        raise ValueError("Sanitized HuggingFace text is empty.")

    try:
        parsed_json = json.loads(stripped)
        if isinstance(parsed_json, (dict, list)):
            return cleaned
    except json.JSONDecodeError:
        pass

    parser = configparser.ConfigParser()
    try:
        parser.read_string(cleaned)
    except configparser.Error as exc:
        raise ValueError(f"Sanitized text is neither valid JSON nor valid INI: {exc}") from exc

    if parser.has_section("Sequence"):
        return cleaned

    raise ValueError("Sanitized text is neither valid JSON object/array nor [Sequence] INI.")


def _validate_numeric_matrix(
    value: Any, expected_shape: tuple[int, int], field_name: str
) -> np.ndarray:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be a numeric matrix, got bool.")
    arr = np.asarray(value)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{field_name} must contain numeric values.")
    mat = arr.astype(np.float64)
    if mat.shape != expected_shape:
        raise ValueError(f"{field_name} must have shape {expected_shape}, got {mat.shape}.")
    if not np.isfinite(mat).all():
        raise ValueError(f"{field_name} contains non-finite values.")
    return mat


def compute_carla_projection_and_homography(
    cam_info: Mapping[str, Any],
    *,
    ground_z0: float = 0.0,
) -> dict[str, Any]:
    """Compute CARLA 3D projection matrix P and ground-plane homographies at Z_w = ground_z0."""
    if isinstance(ground_z0, bool) or not math.isfinite(float(ground_z0)):
        raise ValueError(f"ground_z0 must be a finite float, got {ground_z0!r}")
    z0 = float(ground_z0)

    k_mat = _validate_numeric_matrix(
        cam_info.get("intrinsic_matrix"), (3, 3), "intrinsic_matrix"
    )
    e_mat = _validate_numeric_matrix(
        cam_info.get("extrinsic_matrix"), (4, 4), "extrinsic_matrix"
    )

    if "cam_origin_xyz" in cam_info:
        origin_arr = np.asarray(cam_info["cam_origin_xyz"], dtype=np.float64)
        if origin_arr.shape != (3,) or not np.isfinite(origin_arr).all():
            raise ValueError("cam_origin_xyz must be a finite 3-element sequence.")
        cam_origin_xyz = [float(origin_arr[0]), float(origin_arr[1]), float(origin_arr[2])]
    elif all(axis in cam_info for axis in ("x", "y", "z")):
        coords = [cam_info["x"], cam_info["y"], cam_info["z"]]
        if any(isinstance(c, bool) or not math.isfinite(float(c)) for c in coords):
            raise ValueError("Camera x/y/z origin coordinates must be finite numbers.")
        cam_origin_xyz = [float(coords[0]), float(coords[1]), float(coords[2])]
    else:
        e_inv = np.linalg.inv(e_mat)
        cam_origin_xyz = [float(e_inv[0, 3]), float(e_inv[1, 3]), float(e_inv[2, 3])]

    p_mat = k_mat @ _CARLA_PINHOLE_SWAP @ e_mat[:3, :]
    h_world_to_img = np.column_stack([p_mat[:, 0], p_mat[:, 1], p_mat[:, 3] + z0 * p_mat[:, 2]])
    det = float(np.linalg.det(h_world_to_img))
    if not math.isfinite(det) or abs(det) <= 1e-12:
        raise ValueError(f"Singular ground-plane homography H_world_to_img (det={det!r}).")

    h_img_to_world = np.linalg.inv(h_world_to_img)
    return {
        "intrinsic_matrix": k_mat.tolist(),
        "extrinsic_matrix": e_mat.tolist(),
        "projection_matrix": p_mat.tolist(),
        "H_world_to_img": h_world_to_img.tolist(),
        "H_img_to_world": h_img_to_world.tolist(),
        "ground_z0": z0,
        "cam_origin_xyz": cam_origin_xyz,
    }


def project_foot_to_world_carla(
    foot_xy: tuple[float, float],
    h_img_to_world: np.ndarray,
    extrinsic_matrix: np.ndarray,
    cam_origin_xy: tuple[float, float],
    *,
    ground_z0: float = 0.0,
    max_world_dist_m: float = 200.0,
) -> tuple[float, float] | None:
    """Project image foot point onto CARLA ground plane with horizon and behind-camera guards."""
    u, v = float(foot_xy[0]), float(foot_xy[1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None

    h_i2w = np.asarray(h_img_to_world, dtype=np.float64)
    e_mat = np.asarray(extrinsic_matrix, dtype=np.float64)
    hom = h_i2w @ np.array([u, v, 1.0], dtype=np.float64)
    x_hom, y_hom, w_hom = float(hom[0]), float(hom[1]), float(hom[2])

    if not math.isfinite(w_hom) or abs(w_hom) < 1e-6:
        return None

    x_w = x_hom / w_hom
    y_w = y_hom / w_hom
    if not (math.isfinite(x_w) and math.isfinite(y_w)):
        return None

    x_fwd = float(
        (e_mat[0, 0] * x_w)
        + (e_mat[0, 1] * y_w)
        + (e_mat[0, 2] * float(ground_z0))
        + e_mat[0, 3]
    )
    if not math.isfinite(x_fwd) or x_fwd <= 0.0:
        return None

    dist = math.hypot(x_w - float(cam_origin_xy[0]), y_w - float(cam_origin_xy[1]))
    if not math.isfinite(dist) or dist > float(max_world_dist_m):
        return None

    return (x_w, y_w)


def _sample_camera_ground_footprint(
    calib: Mapping[str, Any],
    image_size_wh: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, float]:
    width, height = image_size_wh
    h_raw = calib.get("H_img_to_world")
    if h_raw is None:
        h_raw = calib.get("homography_3x3")
    h_i2w = _validate_numeric_matrix(h_raw, (3, 3), "H_img_to_world")
    e_mat = _validate_numeric_matrix(calib.get("extrinsic_matrix"), (4, 4), "extrinsic_matrix")
    origin = calib["cam_origin_xyz"]
    cam_xy = (float(origin[0]), float(origin[1]))
    z0 = float(calib.get("ground_z0", 0.0))

    us = np.linspace(0.0, float(max(1, width - 1)), _GRID_COLS)
    vs = np.linspace(0.0, float(max(1, height - 1)), _GRID_ROWS)
    pts: list[tuple[float, float]] = []
    for v in vs:
        for u in us:
            world_pt = project_foot_to_world_carla(
                (float(u), float(v)),
                h_i2w,
                e_mat,
                cam_xy,
                ground_z0=z0,
                max_world_dist_m=_FOOTPRINT_MAX_DIST_M,
            )
            if world_pt is not None:
                pts.append(world_pt)

    if not pts:
        centroid = np.array(cam_xy, dtype=np.float64)
        return np.empty((0, 2), dtype=np.float64), centroid, 0.0

    cloud = np.asarray(pts, dtype=np.float64)
    centroid = np.mean(cloud, axis=0)
    radius = float(np.max(np.linalg.norm(cloud - centroid, axis=1)))
    return cloud, centroid, radius


def build_geometry_topology(
    cam_calibs: Mapping[str, Mapping[str, Any]],
    image_size_wh: tuple[int, int],
    *,
    max_direct_edge_distance_m: float = 250.0,
) -> dict[str, Any]:
    """Build purely geometric camera topology (zero GT leakage) compatible with CameraTopology."""
    width, height = int(image_size_wh[0]), int(image_size_wh[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"image_size_wh must be positive, got {image_size_wh!r}")
    if not cam_calibs:
        raise ValueError("cam_calibs must not be empty.")

    cam_ids = sorted(cam_calibs)
    footprints: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    cameras_section: dict[str, dict[str, Any]] = {}

    for cam_id in cam_ids:
        calib = cam_calibs[cam_id]
        h_raw = calib.get("H_img_to_world")
        if h_raw is None:
            h_raw = calib.get("homography_3x3")
        h_i2w = _validate_numeric_matrix(h_raw, (3, 3), f"cameras.{cam_id}.homography_3x3")
        e_mat = _validate_numeric_matrix(
            calib.get("extrinsic_matrix"), (4, 4), f"cameras.{cam_id}.extrinsic_matrix"
        )
        z0 = float(calib.get("ground_z0", 0.0))
        origin = [float(x) for x in calib["cam_origin_xyz"]]
        cameras_section[cam_id] = {
            "homography_3x3": h_i2w.tolist(),
            "extrinsic_matrix": e_mat.tolist(),
            "ground_z0": z0,
            "cam_origin_xyz": origin,
        }
        footprints[cam_id] = _sample_camera_ground_footprint(calib, (width, height))

    overlap_pairs: list[list[str]] = []
    for idx, cam_u in enumerate(cam_ids):
        cloud_u = footprints[cam_u][0]
        if cloud_u.shape[0] == 0:
            continue
        for cam_v in cam_ids[idx + 1 :]:
            cloud_v = footprints[cam_v][0]
            if cloud_v.shape[0] == 0:
                continue
            diffs = cloud_u[:, None, :] - cloud_v[None, :, :]
            min_dist = float(np.min(np.linalg.norm(diffs, axis=-1)))
            if min_dist < _OVERLAP_MIN_DIST_M:
                overlap_pairs.append([cam_u, cam_v])
                overlap_pairs.append([cam_v, cam_u])

    transition_edges: list[dict[str, Any]] = []
    for cam_u in cam_ids:
        _, mean_u, rad_u = footprints[cam_u]
        for cam_v in cam_ids:
            if cam_u == cam_v:
                continue
            _, mean_v, rad_v = footprints[cam_v]
            d_uv = float(np.linalg.norm(mean_v - mean_u))
            if d_uv > float(max_direct_edge_distance_m):
                continue

            d_lo = max(0.0, d_uv - rad_u - rad_v)
            d_hi = d_uv + rad_u + rad_v
            t_min_ms = 0 if d_lo == 0.0 else math.floor(1000.0 * d_lo / _V_MAX_MPS)
            t_max_ms = max(_MIN_T_MAX_MS, math.ceil(1000.0 * d_hi / _V_MIN_MPS))
            t_max_ms = max(t_max_ms, t_min_ms)
            mu_ms = 1000.0 * d_uv / _V_NOM_MPS
            sigma_ms = max(_MIN_SIGMA_MS, float(t_max_ms - t_min_ms) / 4.0)
            transition_edges.append(
                {
                    "from_cam": cam_u,
                    "to_cam": cam_v,
                    "t_min_ms": t_min_ms,
                    "t_max_ms": t_max_ms,
                    "mu_ms": round(mu_ms, 3),
                    "sigma_ms": round(sigma_ms, 3),
                    "distance_m": round(d_uv, 3),
                }
            )

    return {
        "cameras": cameras_section,
        "overlap_pairs": overlap_pairs,
        "transition_edges": transition_edges,
    }


def _camera_numeric_suffix(cam_id: str) -> int | None:
    if len(cam_id) >= 2 and cam_id[0] in ("C", "c") and cam_id[1:].isdigit():
        return int(cam_id[1:])
    return None


def _find_camera_calib_file(
    raw_scene_dir: Path,
    cam_id: str,
    calib_dir: Path | None = None,
) -> Path:
    cam_num = _camera_numeric_suffix(cam_id)
    filenames: list[str] = ["camera_info.txt", "camera_info.json", f"{cam_id}.txt", f"{cam_id}.json"]
    if cam_num is not None:
        filenames.extend([f"camera_{cam_num}.txt", f"camera_{cam_num}.json"])
    filenames.append("camera.txt")

    search_dirs: list[Path] = []
    if calib_dir is not None:
        search_dirs.append(calib_dir)
    search_dirs.extend(
        [
            raw_scene_dir / cam_id,
            raw_scene_dir / "calibration",
            raw_scene_dir.parent.parent / "calibration" / raw_scene_dir.name,
        ]
    )

    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in filenames:
            candidate = directory / name
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"Missing calibration file for camera {cam_id} under {raw_scene_dir}"
    )


def _find_seqinfo_file(
    raw_scene_dir: Path,
    cam_id: str,
    seqinfos_dir: Path | None = None,
) -> Path | None:
    candidates: list[Path] = []
    if seqinfos_dir is not None:
        candidates.append(seqinfos_dir / cam_id / "seqinfo.ini")
    candidates.extend(
        [
            raw_scene_dir / cam_id / "seqinfo.ini",
            raw_scene_dir.parent.parent / "seqinfos" / raw_scene_dir.name / cam_id / "seqinfo.ini",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _find_video_file(raw_scene_dir: Path, cam_id: str) -> Path:
    for candidate in (
        raw_scene_dir / cam_id / "out_rgb" / "video.mp4",
        raw_scene_dir / cam_id / "video.mp4",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing video.mp4 for camera {cam_id} under {raw_scene_dir}")


def _probe_video_metadata(video_path: Path, default_fps: float) -> tuple[int, int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video file {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = default_fps
        return width, height, frame_count, fps
    finally:
        cap.release()


def _parse_and_project_gt_rows(
    gt_path: Path,
    cam_id: str,
    calib: Mapping[str, Any],
) -> list[str]:
    h_i2w = np.asarray(calib["H_img_to_world"], dtype=np.float64)
    e_mat = np.asarray(calib["extrinsic_matrix"], dtype=np.float64)
    origin = calib["cam_origin_xyz"]
    cam_xy = (float(origin[0]), float(origin[1]))
    z0 = float(calib.get("ground_z0", 0.0))

    mtmc_rows: list[str] = []
    for row_idx, raw_line in enumerate(gt_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 8:
            raise ValueError(
                f"Expected >= 8 columns in {gt_path} line {row_idx}, got {len(parts)}."
            )

        frame_id = int(float(parts[0]))
        global_id = int(float(parts[1]))
        x, y, w, h = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"Non-finite bbox in {gt_path} line {row_idx}.")

        raw_cls = int(float(parts[7]))
        if raw_cls not in SYNTHEHICLE_TO_CANONICAL:
            raise ValueError(
                f"Unmapped Synthehicle class id {raw_cls} in {gt_path} line {row_idx}."
            )
        canonical_cls = SYNTHEHICLE_TO_CANONICAL[raw_cls]

        foot_xy = (x + w * 0.5, y + h)
        world_xy = project_foot_to_world_carla(
            foot_xy, h_i2w, e_mat, cam_xy, ground_z0=z0
        )
        if world_xy is None:
            wx_str, wy_str = "nan", "nan"
        else:
            wx_str, wy_str = f"{world_xy[0]:.4f}", f"{world_xy[1]:.4f}"

        mtmc_rows.append(
            f"{cam_id},{global_id},{frame_id},{parts[2]},{parts[3]},{parts[4]},{parts[5]},"
            f"{wx_str},{wy_str},{canonical_cls}"
        )
    return mtmc_rows


def prepare_synthehicle_scene(
    raw_scene_dir: Path | str,
    out_scene_dir: Path | str,
    *,
    cameras: Sequence[str] | None = None,
    calib_dir: Path | str | None = None,
    seqinfos_dir: Path | str | None = None,
    ground_z0: float = 0.0,
    max_direct_edge_distance_m: float = 250.0,
    fps_default: float = 10.0,
    copy_video: bool = True,
) -> Path:
    """Normalize a Synthehicle scene into prepared layout, gt_mtmc.txt, and topology.yaml."""
    raw_root = Path(raw_scene_dir)
    out_root = Path(out_scene_dir)
    calib_root = Path(calib_dir) if calib_dir is not None else None
    seqinfos_root = Path(seqinfos_dir) if seqinfos_dir is not None else None

    if cameras is not None:
        cam_ids = list(cameras)
    else:
        cam_ids = sorted(
            p.name
            for p in raw_root.iterdir()
            if p.is_dir() and ((p / "gt" / "gt.txt").is_file() or (p / "video.mp4").is_file())
        )
    if not cam_ids:
        raise ValueError(f"No camera directories found in {raw_root}")

    out_root.mkdir(parents=True, exist_ok=True)
    calibs_out_dir = out_root / "calibrations"
    calibs_out_dir.mkdir(parents=True, exist_ok=True)

    cam_calibs: dict[str, dict[str, Any]] = {}
    all_gt_rows: list[str] = []
    image_size_wh: tuple[int, int] | None = None

    for cam_id in cam_ids:
        calib_src = _find_camera_calib_file(raw_root, cam_id, calib_root)
        cleaned_calib_text = sanitize_hf_conflict_text(calib_src.read_text(encoding="utf-8"))
        cam_info = json.loads(cleaned_calib_text)
        calib = compute_carla_projection_and_homography(cam_info, ground_z0=ground_z0)
        cam_calibs[cam_id] = calib
        (calibs_out_dir / f"{cam_id}.json").write_text(
            json.dumps(calib, indent=2) + "\n", encoding="utf-8"
        )

        dst_cam_dir = out_root / cam_id
        dst_gt_dir = dst_cam_dir / "gt"
        dst_cam_dir.mkdir(parents=True, exist_ok=True)
        dst_gt_dir.mkdir(parents=True, exist_ok=True)

        video_src = _find_video_file(raw_root, cam_id)
        video_dst = dst_cam_dir / "video.mp4"
        if copy_video:
            shutil.copy2(video_src, video_dst)
        elif not video_dst.exists():
            os.symlink(video_src.resolve(), video_dst)

        vid_w, vid_h, vid_len, vid_fps = _probe_video_metadata(video_src, fps_default)
        if image_size_wh is None and vid_w > 0 and vid_h > 0:
            image_size_wh = (vid_w, vid_h)

        seqinfo_src = _find_seqinfo_file(raw_root, cam_id, seqinfos_root)
        if seqinfo_src is not None:
            cleaned_ini = sanitize_hf_conflict_text(seqinfo_src.read_text(encoding="utf-8"))
            (dst_cam_dir / "seqinfo.ini").write_text(
                cleaned_ini.rstrip() + "\n", encoding="utf-8"
            )
            parser = configparser.ConfigParser()
            parser.read_string(cleaned_ini)
            if image_size_wh is None and parser.has_option("Sequence", "imWidth"):
                image_size_wh = (
                    int(parser["Sequence"]["imWidth"]),
                    int(parser["Sequence"]["imHeight"]),
                )
        else:
            ini_text = (
                "[Sequence]\n"
                f"name={cam_id}\n"
                "imDir=.\n"
                f"frameRate={round(vid_fps)}\n"
                f"seqLength={vid_len}\n"
                f"imWidth={vid_w}\n"
                f"imHeight={vid_h}\n"
                "imExt=.mp4\n"
            )
            (dst_cam_dir / "seqinfo.ini").write_text(ini_text, encoding="utf-8")

        gt_src = raw_root / cam_id / "gt" / "gt.txt"
        if not gt_src.is_file():
            raise FileNotFoundError(f"Missing GT file at {gt_src}")
        shutil.copy2(gt_src, dst_gt_dir / "gt.txt")
        all_gt_rows.extend(_parse_and_project_gt_rows(gt_src, cam_id, calib))

    if image_size_wh is None:
        image_size_wh = (1920, 1080)

    (out_root / "gt_mtmc.txt").write_text(
        "\n".join(all_gt_rows) + ("\n" if all_gt_rows else ""), encoding="utf-8"
    )

    topology_dict = build_geometry_topology(
        cam_calibs,
        image_size_wh=image_size_wh,
        max_direct_edge_distance_m=max_direct_edge_distance_m,
    )
    (out_root / "topology.yaml").write_text(
        yaml.safe_dump(topology_dict, sort_keys=False), encoding="utf-8"
    )
    return out_root


def _stream_download_file(url: str, dest_path: Path) -> Path:
    import httpx

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(f"{dest_path}.part")
    part_path.unlink(missing_ok=True)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with part_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    fh.write(chunk)
        os.replace(part_path, dest_path)
        return dest_path
    finally:
        part_path.unlink(missing_ok=True)


def _calibration_remote_path(scene_name: str, cam_num: int) -> str:
    parts = scene_name.split("-")
    town = parts[0] if parts else scene_name
    overlap_kind = (
        "overlapping" if len(parts) >= 2 and parts[1].strip().upper() == "O" else "non_overlapping"
    )
    return f"calibration/{overlap_kind}/{town}/camera_info/camera_{cam_num}.txt"


def download_synthehicle_scene(
    hf_repo_url: str,
    split: str,
    scene_name: str,
    cameras: Sequence[str],
    raw_root: Path | str,
) -> Path:
    """Download required Synthehicle scene files from HuggingFace via httpx atomic writes."""
    base_url = hf_repo_url.rstrip("/")
    raw_dir = Path(raw_root)
    scene_dir = raw_dir / split / scene_name
    calib_dir = raw_dir / "calibration" / scene_name
    seqinfo_root = raw_dir / "seqinfos" / scene_name

    for cam_id in cameras:
        cam_num = _camera_numeric_suffix(cam_id)
        rel_targets: list[tuple[str, Path]] = [
            (f"{split}/{scene_name}/{cam_id}/gt/gt.txt", scene_dir / cam_id / "gt" / "gt.txt"),
            (
                f"{split}/{scene_name}/{cam_id}/out_rgb/video.mp4",
                scene_dir / cam_id / "out_rgb" / "video.mp4",
            ),
            (
                f"seqinfos/{scene_name}/{scene_name}-{cam_id}/seqinfo.ini",
                seqinfo_root / cam_id / "seqinfo.ini",
            ),
        ]
        if cam_num is not None:
            rel_targets.append(
                (
                    _calibration_remote_path(scene_name, cam_num),
                    calib_dir / f"camera_{cam_num}.txt",
                )
            )

        for rel_path, dst_path in rel_targets:
            if dst_path.is_file():
                continue
            url = f"{base_url}/resolve/main/{rel_path}"
            _stream_download_file(url, dst_path)

    return scene_dir


def _load_dataset_config(config_path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for preparing Synthehicle scenes."""
    parser = argparse.ArgumentParser(description="Prepare Synthehicle scenes for M3 MTMC.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_DATASET_CONFIG,
        help="Dataset YAML config path.",
    )
    parser.add_argument("--source-dir", type=Path, default=None, help="Raw Synthehicle root dir.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download configured scenes from fubel/synthehicle via httpx.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Prepared output root directory (overrides config prepared_dir).",
    )
    args = parser.parse_args(argv)

    cfg = _load_dataset_config(args.config)
    out_root = args.out_dir if args.out_dir is not None else Path(cfg["prepared_dir"])
    raw_root = args.source_dir if args.source_dir is not None else Path(cfg["raw_dir"])
    split = str(cfg.get("split", "train"))
    hf_repo_url = str(cfg.get("hf_repo_url", "https://huggingface.co/datasets/fubel/synthehicle"))
    default_z0 = float(cfg.get("ground_z0", 0.0))
    max_edge_dist = float(cfg.get("max_direct_edge_distance_m", 250.0))
    default_fps = float(cfg.get("frame_rate", 10.0))

    scenes_cfg = cfg.get("scenes", {})
    if not isinstance(scenes_cfg, Mapping) or not scenes_cfg:
        raise ValueError(f"No scenes configured in {args.config}")

    prepared_paths: list[Path] = []
    for scene_name, scene_meta in scenes_cfg.items():
        meta = dict(scene_meta or {})
        cameras = list(meta.get("cameras", []))
        z0 = float(meta.get("ground_z0", default_z0))

        if args.download:
            raw_scene_dir = download_synthehicle_scene(
                hf_repo_url=hf_repo_url,
                split=split,
                scene_name=str(scene_name),
                cameras=cameras,
                raw_root=raw_root,
            )
        else:
            candidate = raw_root / split / str(scene_name)
            raw_scene_dir = candidate if candidate.is_dir() else raw_root / str(scene_name)

        calib_dir = raw_root / "calibration" / str(scene_name)
        seqinfos_dir = raw_root / "seqinfos" / str(scene_name)
        prepared_paths.append(
            prepare_synthehicle_scene(
                raw_scene_dir=raw_scene_dir,
                out_scene_dir=out_root / str(scene_name),
                cameras=cameras or None,
                calib_dir=calib_dir if calib_dir.is_dir() else None,
                seqinfos_dir=seqinfos_dir if seqinfos_dir.is_dir() else None,
                ground_z0=z0,
                max_direct_edge_distance_m=max_edge_dist,
                fps_default=default_fps,
            )
        )

    print(f"Prepared {len(prepared_paths)} Synthehicle scenes under {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
