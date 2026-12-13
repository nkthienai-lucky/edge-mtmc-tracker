"""Camera calibration topology (fail-closed) and Spatio-Temporal Graph constraints."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from cv_edge_sdk.reid.topology import CameraCalib as SdkCameraCalib
from cv_edge_sdk.reid.topology import CameraProjector

from common.errors import P1_ERROR_REGISTRY, AppError, ErrorCode
from tracking.types import CANONICAL_ID_TO_NAME

_VEHICLE_COMPATIBLE_GROUP: frozenset[str] = frozenset({"car", "truck", "bus"})
_MIN_HOMOGRAPHY_DET = 1e-12
_MIN_W_HOM = 1e-6


def _fail_topology(message: str, **details: Any) -> AppError:
    return AppError(ErrorCode.CV_MTMC_004, message, details=details or None)


def _parse_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail_topology(f"{field_name} must be a non-empty string, got {value!r}")
    return value.strip()


def _parse_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise _fail_topology(f"{field_name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise _fail_topology(f"{field_name} must be finite, got {value!r}")
    if min_value is not None and val < min_value:
        raise _fail_topology(f"{field_name} must be >= {min_value}, got {val!r}")
    if strictly_greater_than is not None and val <= strictly_greater_than:
        raise _fail_topology(f"{field_name} must be > {strictly_greater_than}, got {val!r}")
    return val


def _parse_non_bool_int(
    value: Any,
    field_name: str,
    *,
    min_value: int | None = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise _fail_topology(f"{field_name} must be a non-bool integer, got {value!r}")
    val = int(value)
    if min_value is not None and val < min_value:
        raise _fail_topology(f"{field_name} must be >= {min_value}, got {val!r}")
    return val


def _contains_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype == bool
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_bool(item) for item in value)
    return False


def _parse_numeric_matrix(
    value: Any,
    expected_shape: tuple[int, int],
    field_name: str,
) -> np.ndarray:
    if _contains_bool(value) or not isinstance(value, (Sequence, np.ndarray)):
        raise _fail_topology(f"{field_name} must be a {expected_shape} numeric matrix.")
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise _fail_topology(f"{field_name} could not be parsed as matrix: {exc}") from exc

    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise _fail_topology(f"{field_name} must contain numeric values (no bool/str).")
    mat = arr.astype(np.float64)
    if mat.shape != expected_shape:
        raise _fail_topology(
            f"{field_name} must have shape {expected_shape}, got {mat.shape}."
        )
    if not np.isfinite(mat).all():
        raise _fail_topology(f"{field_name} contains NaN or Inf values.")
    return mat


def _validate_st_param_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def _validate_st_param_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__}")
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _validate_st_param_float(value: Any, name: str, *, min_exclusive: float = 0.0) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= min_exclusive:
        raise ValueError(f"{name} must be finite and > {min_exclusive}, got {val!r}")
    return val


@dataclass(frozen=True, slots=True)
class CameraCalib:
    """Geometric calibration parameters for a single camera."""

    cam_id: str
    homography_3x3: np.ndarray | None = None
    extrinsic_matrix: np.ndarray | None = None
    ground_z0: float = 0.0
    cam_origin_xyz: tuple[float, float, float] | None = None
    max_world_dist_m: float = 200.0


@dataclass(frozen=True, slots=True)
class TransitionEdge:
    """Directed cross-camera temporal transition window."""

    from_cam: str
    to_cam: str
    t_min_ms: int
    t_max_ms: int
    mu_ms: float
    sigma_ms: float
    distance_m: float | None = None


@dataclass(frozen=True, slots=True)
class TrackletSummary:
    """Compact summary of a single-camera tracklet used by Central MTMC."""

    tracklet_instance_uid: str
    cam_id: str
    local_id: int
    cls_id: int | None
    cls_name: str
    start_ts_ms: int
    end_ts_ms: int
    pooled_embedding: np.ndarray | None = None
    best_quality: float = 0.0
    is_occluded: bool = False
    world_trajectory: tuple[tuple[int, float, float], ...] = ()
    start_world_xy: tuple[float, float] | None = None
    end_world_xy: tuple[float, float] | None = None
    global_id: str | None = None


@dataclass(frozen=True, slots=True)
class STCheckResult:
    """Outcome of SpatioTemporalGraph.check_pair()."""

    allowed: bool
    penalty: float = 0.0
    reason: str = "ok"
    dt_ms: int | None = None
    world_distance_m: float | None = None


class CameraTopology:
    """Fail-closed camera calibration and transition topology graph."""

    def __init__(
        self,
        cameras: Mapping[str, CameraCalib],
        overlap_pairs: Sequence[tuple[str, str]] | frozenset[tuple[str, str]] = (),
        transition_edges: Sequence[TransitionEdge] = (),
    ) -> None:
        self._cameras: dict[str, CameraCalib] = dict(cameras)
        normalized_overlaps: set[tuple[str, str]] = set()
        for u, v in overlap_pairs:
            normalized_overlaps.add((u, v))
            normalized_overlaps.add((v, u))
        self._overlap_pairs: frozenset[tuple[str, str]] = frozenset(normalized_overlaps)
        self._edges: dict[tuple[str, str], TransitionEdge] = {
            (edge.from_cam, edge.to_cam): edge for edge in transition_edges
        }
        self._projectors: dict[str, CameraProjector] = {}

    @property
    def cameras(self) -> Mapping[str, CameraCalib]:
        """Return camera calibrations keyed by ``cam_id``."""
        return self._cameras

    @property
    def overlap_pairs(self) -> frozenset[tuple[str, str]]:
        """Return symmetric overlapping camera pairs ``{(u, v), (v, u)}``."""
        return self._overlap_pairs

    @property
    def transition_edges(self) -> Mapping[tuple[str, str], TransitionEdge]:
        """Return directed transition edges keyed by ``(from_cam, to_cam)``."""
        return self._edges

    @classmethod
    def from_yaml(cls, path: Path | str) -> CameraTopology:
        """Load and strictly validate a topology YAML file (fail-closed CV_MTMC_004)."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise _fail_topology(f"Topology YAML file not found: {yaml_path}", path=str(yaml_path))
        try:
            raw_text = yaml_path.read_text(encoding="utf-8")
            parsed = yaml.safe_load(raw_text)
        except (OSError, yaml.YAMLError) as exc:
            raise _fail_topology(
                f"Failed to parse topology YAML {yaml_path}: {exc}",
                path=str(yaml_path),
            ) from exc

        if not isinstance(parsed, Mapping):
            raise _fail_topology(
                f"Topology YAML root must be a mapping, got {type(parsed).__name__}",
                path=str(yaml_path),
            )
        return cls.from_dict(parsed)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CameraTopology:
        """Validate a parsed topology mapping and construct ``CameraTopology``."""
        if not isinstance(data, Mapping):
            raise _fail_topology(f"Topology data must be a mapping, got {type(data).__name__}")

        raw_cameras = data.get("cameras")
        if not isinstance(raw_cameras, Mapping) or len(raw_cameras) == 0:
            raise _fail_topology("Topology must contain a non-empty 'cameras' mapping.")

        cameras = cls._parse_cameras(raw_cameras)
        overlap_pairs = cls._parse_overlap_pairs(data.get("overlap_pairs"), cameras)
        transition_edges = cls._parse_transition_edges(data.get("transition_edges"), cameras)
        return cls(cameras=cameras, overlap_pairs=overlap_pairs, transition_edges=transition_edges)

    @classmethod
    def _parse_cameras(cls, raw_cameras: Mapping[str, Any]) -> dict[str, CameraCalib]:
        cameras: dict[str, CameraCalib] = {}
        for raw_cam_id, raw_cfg in raw_cameras.items():
            cam_id = _parse_non_empty_str(raw_cam_id, "cameras key")
            if cam_id in cameras:
                raise _fail_topology(f"Duplicate camera id {cam_id!r}")
            if not isinstance(raw_cfg, Mapping):
                raise _fail_topology(
                    f"Camera config for {cam_id!r} must be a mapping, got {type(raw_cfg).__name__}"
                )

            h_raw = (
                raw_cfg["homography_3x3"]
                if "homography_3x3" in raw_cfg
                else raw_cfg.get("H_img_to_world")
            )
            h_mat: np.ndarray | None = None
            if h_raw is not None:
                h_mat = _parse_numeric_matrix(h_raw, (3, 3), f"cameras.{cam_id}.homography_3x3")
                det = float(np.linalg.det(h_mat))
                if not math.isfinite(det) or abs(det) <= _MIN_HOMOGRAPHY_DET:
                    raise _fail_topology(
                        f"Non-invertible 3x3 homography for {cam_id!r} (det={det!r}).",
                        cam_id=cam_id,
                    )

            e_raw = raw_cfg.get("extrinsic_matrix")
            e_mat: np.ndarray | None = None
            if e_raw is not None:
                e_mat = _parse_numeric_matrix(e_raw, (4, 4), f"cameras.{cam_id}.extrinsic_matrix")

            ground_z0 = _parse_finite_float(
                raw_cfg.get("ground_z0", 0.0), f"cameras.{cam_id}.ground_z0"
            )
            max_world_dist_m = _parse_finite_float(
                raw_cfg.get("max_world_dist_m", 200.0),
                f"cameras.{cam_id}.max_world_dist_m",
                strictly_greater_than=0.0,
            )

            origin_raw = raw_cfg.get("cam_origin_xyz")
            origin_xyz: tuple[float, float, float] | None = None
            if origin_raw is not None:
                if (
                    isinstance(origin_raw, (str, bytes, Mapping))
                    or not isinstance(origin_raw, Sequence)
                    or len(origin_raw) != 3
                ):
                    raise _fail_topology(
                        f"cameras.{cam_id}.cam_origin_xyz must be a 3-element sequence."
                    )
                origin_xyz = (
                    _parse_finite_float(origin_raw[0], f"cameras.{cam_id}.cam_origin_xyz[0]"),
                    _parse_finite_float(origin_raw[1], f"cameras.{cam_id}.cam_origin_xyz[1]"),
                    _parse_finite_float(origin_raw[2], f"cameras.{cam_id}.cam_origin_xyz[2]"),
                )
            elif e_mat is not None:
                try:
                    e_inv = np.linalg.inv(e_mat)
                except np.linalg.LinAlgError as exc:
                    raise _fail_topology(
                        f"Singular extrinsic_matrix for {cam_id!r}: {exc}", cam_id=cam_id
                    ) from exc
                if not np.isfinite(e_inv).all():
                    raise _fail_topology(f"Non-finite inverse extrinsic_matrix for {cam_id!r}.")
                origin_xyz = (float(e_inv[0, 3]), float(e_inv[1, 3]), float(e_inv[2, 3]))

            cameras[cam_id] = CameraCalib(
                cam_id=cam_id,
                homography_3x3=h_mat,
                extrinsic_matrix=e_mat,
                ground_z0=ground_z0,
                cam_origin_xyz=origin_xyz,
                max_world_dist_m=max_world_dist_m,
            )
        return cameras

    @classmethod
    def _parse_overlap_pairs(
        cls,
        raw_overlaps: Any,
        cameras: Mapping[str, CameraCalib],
    ) -> list[tuple[str, str]]:
        if raw_overlaps is None:
            return []
        if isinstance(raw_overlaps, (str, bytes, Mapping)) or not isinstance(
            raw_overlaps, Sequence
        ):
            raise _fail_topology("'overlap_pairs' must be a sequence of [cam_u, cam_v] pairs.")

        pairs: list[tuple[str, str]] = []
        for idx, pair in enumerate(raw_overlaps):
            if isinstance(pair, (str, bytes, Mapping)) or not isinstance(pair, Sequence):
                raise _fail_topology(f"overlap_pairs[{idx}] must be a 2-element sequence.")
            if len(pair) != 2:
                raise _fail_topology(f"overlap_pairs[{idx}] must have length 2, got {len(pair)}.")
            cam_u = _parse_non_empty_str(pair[0], f"overlap_pairs[{idx}][0]")
            cam_v = _parse_non_empty_str(pair[1], f"overlap_pairs[{idx}][1]")
            if cam_u not in cameras or cam_v not in cameras:
                raise _fail_topology(
                    f"overlap_pairs[{idx}] references unknown camera ({cam_u!r}, {cam_v!r})."
                )
            if cam_u == cam_v:
                raise _fail_topology(f"overlap_pairs[{idx}] cannot pair camera {cam_u!r} with itself.")
            pairs.append((cam_u, cam_v))
            pairs.append((cam_v, cam_u))
        return pairs

    @classmethod
    def _parse_transition_edges(
        cls,
        raw_edges: Any,
        cameras: Mapping[str, CameraCalib],
    ) -> list[TransitionEdge]:
        if raw_edges is None:
            return []
        if isinstance(raw_edges, (str, bytes, Mapping)) or not isinstance(raw_edges, Sequence):
            raise _fail_topology("'transition_edges' must be a sequence of edge mappings.")

        edges: list[TransitionEdge] = []
        seen_keys: set[tuple[str, str]] = set()
        for idx, raw_edge in enumerate(raw_edges):
            if not isinstance(raw_edge, Mapping):
                raise _fail_topology(
                    f"transition_edges[{idx}] must be a mapping, got {type(raw_edge).__name__}."
                )
            from_cam = _parse_non_empty_str(
                raw_edge.get("from_cam"), f"transition_edges[{idx}].from_cam"
            )
            to_cam = _parse_non_empty_str(
                raw_edge.get("to_cam"), f"transition_edges[{idx}].to_cam"
            )
            if from_cam not in cameras or to_cam not in cameras:
                raise _fail_topology(
                    f"transition_edges[{idx}] references unknown camera ({from_cam!r} -> {to_cam!r})."
                )
            if from_cam == to_cam:
                raise _fail_topology(
                    f"transition_edges[{idx}] self-loop {from_cam!r} -> {to_cam!r} is invalid."
                )
            if (from_cam, to_cam) in seen_keys:
                raise _fail_topology(
                    f"Duplicate transition edge ({from_cam!r} -> {to_cam!r})."
                )
            seen_keys.add((from_cam, to_cam))

            t_min_ms = _parse_non_bool_int(
                raw_edge.get("t_min_ms"),
                f"transition_edges[{idx}].t_min_ms",
                min_value=0,
            )
            t_max_ms = _parse_non_bool_int(
                raw_edge.get("t_max_ms"),
                f"transition_edges[{idx}].t_max_ms",
                min_value=0,
            )
            if t_max_ms < t_min_ms:
                raise _fail_topology(
                    f"transition_edges[{idx}] has t_max_ms ({t_max_ms}) < t_min_ms ({t_min_ms})."
                )

            if "mu_ms" in raw_edge:
                mu_ms = _parse_finite_float(
                    raw_edge["mu_ms"], f"transition_edges[{idx}].mu_ms"
                )
            else:
                mu_ms = 0.5 * float(t_min_ms + t_max_ms)

            if "sigma_ms" in raw_edge:
                sigma_ms = _parse_finite_float(
                    raw_edge["sigma_ms"],
                    f"transition_edges[{idx}].sigma_ms",
                    strictly_greater_than=0.0,
                )
            else:
                sigma_ms = max(1000.0, float(t_max_ms - t_min_ms) / 4.0)

            distance_m: float | None = None
            if raw_edge.get("distance_m") is not None:
                distance_m = _parse_finite_float(
                    raw_edge["distance_m"],
                    f"transition_edges[{idx}].distance_m",
                    min_value=0.0,
                )

            edges.append(
                TransitionEdge(
                    from_cam=from_cam,
                    to_cam=to_cam,
                    t_min_ms=t_min_ms,
                    t_max_ms=t_max_ms,
                    mu_ms=mu_ms,
                    sigma_ms=sigma_ms,
                    distance_m=distance_m,
                )
            )
        return edges

    def to_dict(self) -> dict[str, Any]:
        """Serialize topology back into a YAML/JSON-compatible dictionary."""
        cameras_out: dict[str, dict[str, Any]] = {}
        for cam_id in sorted(self._cameras):
            calib = self._cameras[cam_id]
            entry: dict[str, Any] = {
                "homography_3x3": (
                    calib.homography_3x3.tolist() if calib.homography_3x3 is not None else None
                ),
                "ground_z0": calib.ground_z0,
            }
            if calib.extrinsic_matrix is not None:
                entry["extrinsic_matrix"] = calib.extrinsic_matrix.tolist()
            if calib.cam_origin_xyz is not None:
                entry["cam_origin_xyz"] = list(calib.cam_origin_xyz)
            cameras_out[cam_id] = entry

        overlaps_out = [[u, v] for u, v in sorted(self._overlap_pairs)]
        edges_out = [
            {
                "from_cam": edge.from_cam,
                "to_cam": edge.to_cam,
                "t_min_ms": edge.t_min_ms,
                "t_max_ms": edge.t_max_ms,
                "mu_ms": edge.mu_ms,
                "sigma_ms": edge.sigma_ms,
                **({"distance_m": edge.distance_m} if edge.distance_m is not None else {}),
            }
            for _, edge in sorted(self._edges.items())
        ]
        return {
            "cameras": cameras_out,
            "overlap_pairs": overlaps_out,
            "transition_edges": edges_out,
        }

    def has_homography(self, cam_id: str) -> bool:
        """Return ``True`` if ``cam_id`` exists and has a valid 3x3 homography."""
        calib = self._cameras.get(cam_id)
        return calib is not None and calib.homography_3x3 is not None

    def is_overlap_pair(self, cam_u: str, cam_v: str) -> bool:
        """Return ``True`` if ``(cam_u, cam_v)`` is in the symmetric overlap set."""
        return (cam_u, cam_v) in self._overlap_pairs

    def get_edge(self, from_cam: str, to_cam: str) -> TransitionEdge | None:
        """Return the directed transition edge ``from_cam -> to_cam`` if present."""
        return self._edges.get((from_cam, to_cam))

    def project_foot_to_world(
        self,
        cam_id: str,
        foot_xy: tuple[float, float],
    ) -> tuple[float, float] | None:
        """Project image foot point to ground plane with 3-step CARLA/horizon guards."""
        calib = self._cameras.get(cam_id)
        if calib is None or calib.homography_3x3 is None:
            return None

        u, v = float(foot_xy[0]), float(foot_xy[1])
        if not (math.isfinite(u) and math.isfinite(v)):
            return None

        hom = calib.homography_3x3 @ np.array([u, v, 1.0], dtype=np.float64)
        w_hom = float(hom[2])
        # Step 1: preserve exact P1 raw _MIN_W_HOM parallel/horizon check before CameraProjector.
        if not math.isfinite(w_hom) or abs(w_hom) < _MIN_W_HOM:
            return None

        projector = self._projectors.get(cam_id)
        if projector is None:
            sdk_calib = SdkCameraCalib(
                camera_id=cam_id,
                image_wh=(0, 0),
                homography_3x3=calib.homography_3x3,
                extrinsic_matrix=calib.extrinsic_matrix,
                ground_z0=calib.ground_z0,
                cam_origin_xyz=calib.cam_origin_xyz,
                max_world_dist_m=(
                    calib.max_world_dist_m if calib.cam_origin_xyz is not None else float("inf")
                ),
                max_meters_per_pixel=None,
                distance_2d=True,
            )
            projector = CameraProjector(sdk_calib, registry=P1_ERROR_REGISTRY)
            self._projectors[cam_id] = projector

        return projector.project_point((u, v))

    def allowed_next_cameras(
        self,
        cam_id: str,
        *,
        use_cross_cam_st: bool = True,
    ) -> list[str] | None:
        """Return sorted candidate target camera IDs from ``cam_id``, or ``None`` if unfiltered."""
        if not use_cross_cam_st:
            return None
        neighbors: set[str] = {v for u, v in self._overlap_pairs if u == cam_id}
        neighbors.update(edge.to_cam for (src, _), edge in self._edges.items() if src == cam_id)
        return sorted(neighbors)


def _resolve_cls_name(summary: TrackletSummary) -> str:
    name = summary.cls_name.strip().lower()
    if name:
        return name
    if summary.cls_id is not None:
        return CANONICAL_ID_TO_NAME.get(summary.cls_id, "")
    return ""


def _effective_trajectory(summary: TrackletSummary) -> tuple[tuple[int, float, float], ...]:
    valid_pts = [
        (int(ts), float(x), float(y))
        for ts, x, y in summary.world_trajectory
        if math.isfinite(x) and math.isfinite(y)
    ]
    if valid_pts:
        return tuple(valid_pts)

    fallback: list[tuple[int, float, float]] = []
    if summary.start_world_xy is not None:
        sx, sy = float(summary.start_world_xy[0]), float(summary.start_world_xy[1])
        if math.isfinite(sx) and math.isfinite(sy):
            fallback.append((int(summary.start_ts_ms), sx, sy))
    if summary.end_world_xy is not None:
        ex, ey = float(summary.end_world_xy[0]), float(summary.end_world_xy[1])
        if math.isfinite(ex) and math.isfinite(ey):
            fallback.append((int(summary.end_ts_ms), ex, ey))
    return tuple(fallback)


class SpatioTemporalGraph:
    """Enforce class, same-camera temporal exclusion, overlap distance, and transition bounds."""

    def __init__(
        self,
        topology: CameraTopology | None,
        *,
        use_cross_cam_st: bool = True,
        allow_same_cam_relink: bool = False,
        same_cam_max_gap_ms: int = 2000,
        max_sync_diff_ms: int = 500,
        d_max_nominal_m: float = 2.5,
        d_max_occluded_m: float = 4.5,
        overlap_tolerance_ms: int = 500,
        vehicle_group_compatible: bool = True,
        reject_unconnected_cameras: bool = True,
    ) -> None:
        self.topology = topology
        self.use_cross_cam_st = _validate_st_param_bool(use_cross_cam_st, "use_cross_cam_st")
        self.allow_same_cam_relink = _validate_st_param_bool(
            allow_same_cam_relink, "allow_same_cam_relink"
        )
        self.same_cam_max_gap_ms = _validate_st_param_int(
            same_cam_max_gap_ms, "same_cam_max_gap_ms", min_value=0
        )
        self.max_sync_diff_ms = _validate_st_param_int(
            max_sync_diff_ms, "max_sync_diff_ms", min_value=0
        )
        self.d_max_nominal_m = _validate_st_param_float(
            d_max_nominal_m, "d_max_nominal_m", min_exclusive=0.0
        )
        self.d_max_occluded_m = _validate_st_param_float(
            d_max_occluded_m, "d_max_occluded_m", min_exclusive=0.0
        )
        self.overlap_tolerance_ms = _validate_st_param_int(
            overlap_tolerance_ms, "overlap_tolerance_ms", min_value=0
        )
        self.vehicle_group_compatible = _validate_st_param_bool(
            vehicle_group_compatible, "vehicle_group_compatible"
        )
        self.reject_unconnected_cameras = _validate_st_param_bool(
            reject_unconnected_cameras, "reject_unconnected_cameras"
        )

    def _classes_compatible(self, u: TrackletSummary, v: TrackletSummary) -> bool:
        cls_u = _resolve_cls_name(u)
        cls_v = _resolve_cls_name(v)
        if (
            self.vehicle_group_compatible
            and cls_u in _VEHICLE_COMPATIBLE_GROUP
            and cls_v in _VEHICLE_COMPATIBLE_GROUP
        ):
            return True
        if cls_u and cls_v:
            return cls_u == cls_v
        if u.cls_id is not None and v.cls_id is not None:
            return u.cls_id == v.cls_id
        return cls_u == cls_v

    def _check_overlapping_pair(
        self, u: TrackletSummary, v: TrackletSummary
    ) -> STCheckResult | None:
        traj_u = _effective_trajectory(u)
        traj_v = _effective_trajectory(v)

        sync_dists: list[float] = []
        if traj_u and traj_v:
            for ts_u, x_u, y_u in traj_u:
                best_dt: int | None = None
                best_dist = 0.0
                for ts_v, x_v, y_v in traj_v:
                    dt = abs(ts_u - ts_v)
                    if dt <= self.max_sync_diff_ms and (best_dt is None or dt < best_dt):
                        best_dt = dt
                        best_dist = math.hypot(x_u - x_v, y_u - y_v)
                if best_dt is not None:
                    sync_dists.append(best_dist)

        if sync_dists:
            d_world = float(np.median(sync_dists))
            d_max = (
                self.d_max_occluded_m if (u.is_occluded or v.is_occluded) else self.d_max_nominal_m
            )
            if d_world > d_max:
                return STCheckResult(
                    allowed=False,
                    penalty=1.0,
                    reason="overlap_ground_distance_exceeded",
                    world_distance_m=d_world,
                )
            penalty = min(1.0, max(0.0, (d_world / d_max) ** 2))
            return STCheckResult(
                allowed=True,
                penalty=penalty,
                reason="overlap_ground_distance_ok",
                world_distance_m=d_world,
            )

        # No synchronous distance available: check if intervals are concurrent/close in time.
        intervals_overlap = max(u.start_ts_ms, v.start_ts_ms) <= min(u.end_ts_ms, v.end_ts_ms)
        if intervals_overlap:
            return STCheckResult(allowed=True, penalty=0.0, reason="overlap_missing_world_xy")

        gap_ms = max(u.start_ts_ms, v.start_ts_ms) - min(u.end_ts_ms, v.end_ts_ms)
        if gap_ms <= self.max_sync_diff_ms:
            return STCheckResult(allowed=True, penalty=0.0, reason="overlap_missing_world_xy")

        # Disjoint in time beyond max_sync_diff_ms: fall through to transition edge check.
        return None

    def check_pair(
        self,
        u: TrackletSummary,
        v: TrackletSummary,
        *,
        clock_skew_slack_ms: int = 0,
        use_cross_cam_st: bool | None = None,
    ) -> STCheckResult:
        """Check whether two tracklets can belong to the same physical object."""
        skew_slack = _validate_st_param_int(clock_skew_slack_ms, "clock_skew_slack_ms", min_value=0)
        cross_cam_st = (
            self.use_cross_cam_st
            if use_cross_cam_st is None
            else _validate_st_param_bool(use_cross_cam_st, "use_cross_cam_st")
        )

        # 1. Class compatibility runs first regardless of cross-camera ST flag.
        if not self._classes_compatible(u, v):
            return STCheckResult(allowed=False, penalty=1.0, reason="class_mismatch")

        # 2. Same-camera temporal exclusion (always active even when cross-cam ST is disabled).
        if u.cam_id == v.cam_id:
            if max(u.start_ts_ms, v.start_ts_ms) <= min(u.end_ts_ms, v.end_ts_ms):
                return STCheckResult(allowed=False, penalty=1.0, reason="same_cam_overlap")

            earlier, later = (
                (u, v) if (u.start_ts_ms, u.end_ts_ms) <= (v.start_ts_ms, v.end_ts_ms) else (v, u)
            )
            gap_ms = later.start_ts_ms - earlier.end_ts_ms
            if self.allow_same_cam_relink and gap_ms <= self.same_cam_max_gap_ms:
                return STCheckResult(
                    allowed=True, penalty=0.0, reason="same_cam_relink", dt_ms=gap_ms
                )
            return STCheckResult(
                allowed=False, penalty=1.0, reason="same_cam_exceeds_gap", dt_ms=gap_ms
            )

        # 3. Cross-camera ST bypass for appearance-only baselines (M-Base / E3).
        if not cross_cam_st:
            return STCheckResult(allowed=True, penalty=0.0, reason="cross_cam_st_disabled")

        if self.topology is None:
            return STCheckResult(allowed=True, penalty=0.0, reason="no_topology")

        # 4. Overlapping camera pair ground-plane sync check.
        if self.topology.is_overlap_pair(u.cam_id, v.cam_id):
            overlap_result = self._check_overlapping_pair(u, v)
            if overlap_result is not None:
                return overlap_result

        # 5. Non-overlapping directed transition edge check.
        key_u = (u.start_ts_ms, u.end_ts_ms, u.cam_id)
        key_v = (v.start_ts_ms, v.end_ts_ms, v.cam_id)
        earlier, later = (u, v) if key_u <= key_v else (v, u)
        dt_ms = later.start_ts_ms - earlier.end_ts_ms

        u_in_v = v.start_ts_ms <= u.start_ts_ms and u.end_ts_ms <= v.end_ts_ms
        v_in_u = u.start_ts_ms <= v.start_ts_ms and v.end_ts_ms <= u.end_ts_ms
        if u_in_v or v_in_u:
            return STCheckResult(
                allowed=False,
                penalty=1.0,
                reason="non_overlapping_concurrent_interval",
                dt_ms=dt_ms,
            )

        edge = self.topology.get_edge(earlier.cam_id, later.cam_id)
        if edge is None:
            if self.reject_unconnected_cameras:
                return STCheckResult(
                    allowed=False,
                    penalty=1.0,
                    reason="no_topology_edge",
                    dt_ms=dt_ms,
                )
            return STCheckResult(
                allowed=True,
                penalty=0.0,
                reason="unconnected_allowed",
                dt_ms=dt_ms,
            )

        early_slack = (self.overlap_tolerance_ms if edge.t_min_ms == 0 else 0) + skew_slack
        low_ms = edge.t_min_ms - early_slack
        high_ms = edge.t_max_ms + skew_slack
        if dt_ms < low_ms or dt_ms > high_ms:
            return STCheckResult(
                allowed=False,
                penalty=1.0,
                reason="transition_window_violation",
                dt_ms=dt_ms,
            )

        z = (float(dt_ms) - edge.mu_ms) / edge.sigma_ms
        p_time = min(1.0, max(0.0, 1.0 - math.exp(-0.5 * z * z)))
        return STCheckResult(
            allowed=True,
            penalty=p_time,
            reason="transition_window_ok",
            dt_ms=dt_ms,
        )
