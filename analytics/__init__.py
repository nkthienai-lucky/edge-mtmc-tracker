"""Smart City analytics package (pure-Python geometry, FSM, and rules; no eager cv2/torch)."""

from analytics.geometry import (
    ZoneROI,
    point_in_polygon,
    point_to_polygon_distance,
    polyline_crossed_directed,
    segments_cross,
    validate_zone_geometry,
)

__all__ = [
    "ZoneROI",
    "point_in_polygon",
    "point_to_polygon_distance",
    "polyline_crossed_directed",
    "segments_cross",
    "validate_zone_geometry",
]
