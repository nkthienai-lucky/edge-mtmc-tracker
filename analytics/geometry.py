"""2D polygon/polyline ROI geometry validation and intersection primitives."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from common.errors import AppError, ErrorCode
from common.schemas import CoordSpace, ZoneROISchema, ZoneType

FenceDirection = Literal["left_to_right", "right_to_left", "any"]
PointLike = Sequence[float]

_EPS = 1e-9
_AREA_EPS = 1e-6
_VALID_ZONE_TYPES: frozenset[str] = frozenset(get_args(ZoneType))
_VALID_FENCE_DIRECTIONS: frozenset[str] = frozenset(get_args(FenceDirection))
_NON_NEGATIVE_PARAM_KEYS: tuple[str, ...] = ("confirm_sec", "max_gap_sec")
_POSITIVE_PARAM_KEYS: tuple[str, ...] = ("displacement_window_sec",)
_MAX_DURATION_PARAM_SEC = 1e9


@dataclass(slots=True)
class ZoneROI:
    """In-memory representation of a validated Smart City ROI or virtual fence."""

    zone_id: str
    zone_type: ZoneType
    coord_space: CoordSpace = "world"
    vertices: list[tuple[float, float]] = field(default_factory=list)
    target_classes: list[str] | None = None
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_schema(cls, schema: ZoneROISchema) -> ZoneROI:
        """Convert a structural ZoneROISchema into a validated ZoneROI."""
        pts = validate_zone_geometry(schema)
        return cls(
            zone_id=schema.zone_id,
            zone_type=schema.zone_type,
            coord_space=schema.coord_space,
            vertices=pts,
            target_classes=(
                list(schema.target_classes) if schema.target_classes is not None else None
            ),
            enabled=schema.enabled,
            params=dict(schema.params),
        )


def _rule_geom_error(zone_id: str, reason: str, message: str) -> AppError:
    return AppError(
        ErrorCode.CV_RULE_002,
        message,
        details={"zone_id": zone_id, "reason": reason},
    )


def _parse_finite_points(
    raw_vertices: Sequence[PointLike], zone_id: str
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for idx, pt in enumerate(raw_vertices):
        if len(pt) != 2:
            raise _rule_geom_error(
                zone_id, "invalid_vertex", f"Vertex {idx} must have exactly 2 coordinates"
            )
        x_raw, y_raw = pt[0], pt[1]
        if (
            isinstance(x_raw, bool)
            or isinstance(y_raw, bool)
            or not isinstance(x_raw, (int, float))
            or not isinstance(y_raw, (int, float))
        ):
            raise _rule_geom_error(
                zone_id, "invalid_vertex", f"Vertex {idx} contains non-numeric or boolean value"
            )
        x = float(x_raw)
        y = float(y_raw)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise _rule_geom_error(
                zone_id, "non_finite_vertex", f"Vertex {idx} contains NaN or Inf"
            )
        pts.append((x, y))
    return pts


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _point_to_segment_distance(
    pt: PointLike, a: tuple[float, float], b: tuple[float, float]
) -> float:
    px, py = float(pt[0]), float(pt[1])
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-18:
        return math.hypot(px - a[0], py - a[1])
    t = ((px - a[0]) * dx + (py - a[1]) * dy) / len_sq
    t = max(0.0, min(1.0, t))
    proj_x = a[0] + t * dx
    proj_y = a[1] + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _orientation(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> int:
    """Scale-normalized orientation of ordered triplet (a, b, c): 1 CCW, -1 CW, 0 collinear."""
    abx = b[0] - a[0]
    aby = b[1] - a[1]
    acx = c[0] - a[0]
    acy = c[1] - a[1]
    cross = abx * acy - aby * acx
    eps = _EPS * max(1.0, math.hypot(abx, aby) * math.hypot(acx, acy))
    if abs(cross) <= eps:
        return 0
    return 1 if cross > 0.0 else -1


def _on_segment(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> bool:
    """Check whether collinear point c lies within segment [a, b] bounds."""
    return (
        min(a[0], b[0]) - _EPS <= c[0] <= max(a[0], b[0]) + _EPS
        and min(a[1], b[1]) - _EPS <= c[1] <= max(a[1], b[1]) + _EPS
    )


def _segments_intersect(
    p0: tuple[float, float],
    p1: tuple[float, float],
    q0: tuple[float, float],
    q1: tuple[float, float],
) -> bool:
    """Return True if closed segments [p0, p1] and [q0, q1] intersect or overlap."""
    o1 = _orientation(p0, p1, q0)
    o2 = _orientation(p0, p1, q1)
    o3 = _orientation(q0, q1, p0)
    o4 = _orientation(q0, q1, p1)

    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if o1 == 0 and _on_segment(p0, p1, q0):
        return True
    if o2 == 0 and _on_segment(p0, p1, q1):
        return True
    if o3 == 0 and _on_segment(q0, q1, p0):
        return True
    return bool(o4 == 0 and _on_segment(q0, q1, p1))


def segments_cross(
    p0: PointLike, p1: PointLike, q0: PointLike, q1: PointLike
) -> bool:
    """Return True if segments (p0, p1) and (q0, q1) intersect (including touching/collinear)."""
    return _segments_intersect(
        (float(p0[0]), float(p0[1])),
        (float(p1[0]), float(p1[1])),
        (float(q0[0]), float(q0[1])),
        (float(q1[0]), float(q1[1])),
    )


def _check_adjacent_foldbacks(
    pts: list[tuple[float, float]], is_polygon: bool, zone_id: str
) -> None:
    n = len(pts)
    if n < 3:
        return
    indices = range(n) if is_polygon else range(1, n - 1)
    for i in indices:
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        ux = p_curr[0] - p_prev[0]
        uy = p_curr[1] - p_prev[1]
        vx = p_next[0] - p_curr[0]
        vy = p_next[1] - p_curr[1]
        u_len = math.hypot(ux, uy)
        v_len = math.hypot(vx, vy)
        if u_len <= _EPS or v_len <= _EPS:
            raise _rule_geom_error(
                zone_id, "zero_length_edge", f"Zero-length edge adjacent to vertex {i}"
            )
        ux_n, uy_n = ux / u_len, uy / u_len
        vx_n, vy_n = vx / v_len, vy / v_len
        cross = ux_n * vy_n - uy_n * vx_n
        dot = ux_n * vx_n + uy_n * vy_n
        if abs(cross) <= _EPS and dot < 0.0:
            raise _rule_geom_error(
                zone_id,
                "collinear_foldback",
                f"180-degree collinear foldback at vertex {i}",
            )


def _check_non_adjacent_intersections(
    pts: list[tuple[float, float]], is_polygon: bool, zone_id: str
) -> None:
    n = len(pts)
    edges = (
        [(pts[i], pts[(i + 1) % n]) for i in range(n)]
        if is_polygon
        else [(pts[i], pts[i + 1]) for i in range(n - 1)]
    )
    num_edges = len(edges)
    kind = "Polygon" if is_polygon else "Polyline"
    for i in range(num_edges):
        for j in range(i + 2, num_edges):
            if is_polygon and i == 0 and j == num_edges - 1:
                continue
            if _segments_intersect(edges[i][0], edges[i][1], edges[j][0], edges[j][1]):
                raise _rule_geom_error(
                    zone_id,
                    "self_intersection",
                    f"{kind} edges {i} and {j} intersect",
                )


def _validate_zone_params(zone: ZoneROI | ZoneROISchema, zone_id: str, zone_type: str) -> None:
    params = getattr(zone, "params", None)
    if params is None:
        return
    if not isinstance(params, Mapping):
        raise _rule_geom_error(zone_id, "invalid_params", "Zone params must be a mapping")

    numeric_specs = [
        *((k, False) for k in _NON_NEGATIVE_PARAM_KEYS),
        *((k, True) for k in _POSITIVE_PARAM_KEYS),
    ]
    for key, strictly_positive in numeric_specs:
        if key not in params:
            continue
        raw = params[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise _rule_geom_error(
                zone_id, "invalid_params", f"Param {key!r} must be a finite number"
            )
        val = float(raw)
        too_small = val <= 0.0 if strictly_positive else val < 0.0
        if not math.isfinite(val) or too_small or val > _MAX_DURATION_PARAM_SEC:
            op = "(" if strictly_positive else "["
            raise _rule_geom_error(
                zone_id,
                "invalid_params",
                f"Param {key!r} must be finite in {op}0, {_MAX_DURATION_PARAM_SEC:g}]",
            )

    if "direction" in params:
        direction = params["direction"]
        if not isinstance(direction, str) or direction not in _VALID_FENCE_DIRECTIONS:
            raise _rule_geom_error(
                zone_id,
                "invalid_params",
                f"Param 'direction' for {zone_type} must be one of {sorted(_VALID_FENCE_DIRECTIONS)}",
            )


def validate_zone_geometry(zone: ZoneROI | ZoneROISchema) -> list[tuple[float, float]]:
    """Validate ROI polygon or virtual_fence polyline, raising AppError(CV_RULE_002) if invalid."""
    zone_id = str(getattr(zone, "zone_id", "")).strip()
    if not zone_id:
        raise _rule_geom_error("", "invalid_zone_id", "zone_id must be non-empty")
    zone_type = getattr(zone, "zone_type", "")
    if zone_type not in _VALID_ZONE_TYPES:
        raise _rule_geom_error(
            zone_id, "invalid_zone_type", f"Unsupported zone_type: {zone_type!r}"
        )

    pts = _parse_finite_points(zone.vertices, zone_id)
    is_polygon = zone_type != "virtual_fence"

    if is_polygon:
        # Strip closing duplicate vertex if present before checking vertex count.
        if len(pts) >= 2 and _dist(pts[0], pts[-1]) <= _EPS:
            pts = pts[:-1]
        if len(pts) < 3:
            raise _rule_geom_error(
                zone_id,
                "too_few_vertices",
                f"Polygon requires at least 3 distinct vertices, got {len(pts)}",
            )
    else:
        if len(pts) < 2:
            raise _rule_geom_error(
                zone_id,
                "too_few_vertices",
                f"virtual_fence requires at least 2 vertices, got {len(pts)}",
            )

    # Reject any duplicate vertex pair (catches zero-length edges and figure-8 shared vertices).
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            if _dist(pts[i], pts[j]) <= _EPS:
                raise _rule_geom_error(
                    zone_id,
                    "duplicate_vertex",
                    f"Duplicate or coincident vertices at indices {i} and {j}",
                )

    if not is_polygon:
        total_len = sum(_dist(pts[i], pts[i + 1]) for i in range(n - 1))
        if total_len <= _AREA_EPS:
            raise _rule_geom_error(
                zone_id,
                "zero_length_fence",
                f"virtual_fence total length {total_len:.3e} must be > {_AREA_EPS}",
            )

    _check_adjacent_foldbacks(pts, is_polygon=is_polygon, zone_id=zone_id)

    if is_polygon:
        # Origin-shifted shoelace area for floating-point stability.
        x0, y0 = pts[0]
        twice_area = sum(
            (pts[i][0] - x0) * (pts[i + 1][1] - y0)
            - (pts[i + 1][0] - x0) * (pts[i][1] - y0)
            for i in range(1, n - 1)
        )
        area = abs(twice_area) * 0.5
        if area <= _AREA_EPS:
            raise _rule_geom_error(
                zone_id,
                "zero_area",
                f"Polygon area {area:.3e} must be > {_AREA_EPS}",
            )

    _check_non_adjacent_intersections(pts, is_polygon=is_polygon, zone_id=zone_id)
    _validate_zone_params(zone, zone_id, str(zone_type))
    return pts


def _strip_closing_vertex(vertices: Sequence[PointLike]) -> list[tuple[float, float]]:
    pts = [(float(p[0]), float(p[1])) for p in vertices]
    if len(pts) >= 2 and _dist(pts[0], pts[-1]) <= _EPS:
        pts = pts[:-1]
    return pts


def point_in_polygon(pt: PointLike, vertices: Sequence[PointLike]) -> bool:
    """Return True if pt is inside or on the boundary (<= 1e-9) of the polygon."""
    pts = _strip_closing_vertex(vertices)
    n = len(pts)
    if n < 3:
        return False

    px, py = float(pt[0]), float(pt[1])
    for i in range(n):
        if _point_to_segment_distance((px, py), pts[i], pts[(i + 1) % n]) <= _EPS:
            return True

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > py) != (yj > py):
            x_intersect = xi + (py - yi) * (xj - xi) / (yj - yi)
            if px < x_intersect:
                inside = not inside
        j = i
    return inside


def point_to_polygon_distance(pt: PointLike, vertices: Sequence[PointLike]) -> float:
    """Return 0.0 if pt is inside/on the polygon, else minimum Euclidean distance to its edges."""
    if point_in_polygon(pt, vertices):
        return 0.0
    pts = _strip_closing_vertex(vertices)
    n = len(pts)
    if n == 0:
        return math.inf
    if n == 1:
        return math.hypot(float(pt[0]) - pts[0][0], float(pt[1]) - pts[0][1])
    return min(_point_to_segment_distance(pt, pts[i], pts[(i + 1) % n]) for i in range(n))


def polyline_crossed_directed(
    prev_pt: PointLike,
    curr_pt: PointLike,
    fence_vertices: Sequence[PointLike],
    direction: FenceDirection = "any",
) -> int:
    """Detect directed crossing of a virtual_fence polyline.

    Returns:
        +1 if crossing matches ``direction`` (or any non-collinear crossing for ``"any"``),
        -1 if crossing occurs in the opposite direction to ``direction``,
         0 if stationary, non-crossing, or collinear with the fence segment.
    """
    if direction not in ("any", "left_to_right", "right_to_left"):
        raise ValueError(f"Unsupported fence direction: {direction!r}")

    p0 = (float(prev_pt[0]), float(prev_pt[1]))
    p1 = (float(curr_pt[0]), float(curr_pt[1]))
    move_len = _dist(p0, p1)
    if move_len <= _EPS or len(fence_vertices) < 2:
        return 0

    pts = [(float(p[0]), float(p[1])) for p in fence_vertices]
    for i in range(len(pts) - 1):
        a = pts[i]
        b = pts[i + 1]
        if not _segments_intersect(p0, p1, a, b):
            continue

        fx = b[0] - a[0]
        fy = b[1] - a[1]
        seg_len = math.hypot(fx, fy)
        mx = p1[0] - p0[0]
        my = p1[1] - p0[1]
        # Change in signed side relative to oriented segment a -> b:
        # side(p) = fx*(py - ay) - fy*(px - ax); positive = left, negative = right.
        delta_side = fx * my - fy * mx
        if abs(delta_side) <= _EPS * max(1.0, seg_len * move_len):
            continue

        crossing_dir: FenceDirection = "right_to_left" if delta_side > 0.0 else "left_to_right"
        if direction == "any" or direction == crossing_dir:
            return 1
        return -1

    return 0
