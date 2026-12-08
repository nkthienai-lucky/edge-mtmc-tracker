"""Canonical 6-class mapping between COCO, VisDrone2019-MOT, and MOTChallenge GT format."""

from __future__ import annotations

from collections.abc import Iterable

from tracking.types import CANONICAL_ID_TO_NAME

CLASS_MAP_VERSION = "visdrone-coco-6cls-v1"

# COCO class IDs for: person(0), bicycle(1), car(2), motorcycle(3), bus(5), truck(7)
COCO_TARGET_CLASSES: list[int] = [0, 1, 2, 3, 5, 7]

COCO_TO_CANONICAL: dict[int, int] = {
    0: 0,  # person -> person
    1: 1,  # bicycle -> bicycle
    2: 2,  # car -> car
    3: 5,  # motorcycle -> motorcycle
    5: 4,  # bus -> bus
    7: 3,  # truck -> truck
}

VISDRONE_TO_CANONICAL: dict[int, int] = {
    1: 0,  # pedestrian -> person
    2: 0,  # people -> person
    3: 1,  # bicycle -> bicycle
    4: 2,  # car -> car
    5: 2,  # van -> car
    6: 3,  # truck -> truck
    9: 4,  # bus -> bus
    10: 5,  # motor -> motorcycle
}

VISDRONE_IGNORED_REGION_CAT = 0
VISDRONE_DISTRACTOR_CATS: frozenset[int] = frozenset({7, 8, 11})
SYNTHETIC_DISTRACTOR_ID_OFFSET = 10_000_000

assert set(COCO_TO_CANONICAL.values()) == set(CANONICAL_ID_TO_NAME)
assert set(VISDRONE_TO_CANONICAL.values()) == set(CANONICAL_ID_TO_NAME)


def coco_to_canonical(coco_id: int) -> int | None:
    """Map a COCO category ID to canonical class ID (0..5), or ``None`` if out of scope."""
    return COCO_TO_CANONICAL.get(int(coco_id))


def _convert_visdrone_gt_row(raw_line: str, row_idx: int) -> str:
    """Convert a single VisDrone2019-MOT annotation row to VisDroneMot2DBox GT format."""
    parts = [part.strip() for part in raw_line.strip().split(",")]
    if len(parts) < 8:
        raise ValueError(
            f"Expected at least 8 comma-separated fields at VisDrone GT row {row_idx}, "
            f"got {len(parts)}."
        )

    frame = int(float(parts[0]))
    if frame < 1:
        raise ValueError(f"VisDrone GT row {row_idx} must have frame >= 1, got {frame}.")
    target_id = int(float(parts[1]))
    # Validate bbox fields parse cleanly as numbers while preserving original formatting.
    for coord in parts[2:6]:
        float(coord)
    bbox = ",".join(parts[2:6])
    score = float(parts[6])
    category = int(float(parts[7]))

    if category == VISDRONE_IGNORED_REGION_CAT:
        return f"{frame},-1,{bbox},0,13,1"

    if category in VISDRONE_TO_CANONICAL and score > 0:
        if target_id < 1:
            raise ValueError(
                f"Valid VisDrone GT row {row_idx} (category={category}, score={score}) "
                f"must have target_id >= 1, got {target_id}."
            )
        return f"{frame},{target_id},{bbox},1,1,1"

    if category in VISDRONE_TO_CANONICAL or category in VISDRONE_DISTRACTOR_CATS:
        # Assign unique synthetic IDs when source ID <= 0 so TrackEval _check_unique_ids passes.
        out_id = target_id if target_id > 0 else SYNTHETIC_DISTRACTOR_ID_OFFSET + row_idx
        return f"{frame},{out_id},{bbox},0,8,1"

    raise ValueError(f"Unknown VisDrone object category {category} at row {row_idx}.")


def convert_visdrone_gt_lines(lines: Iterable[str]) -> list[str]:
    """Convert VisDrone2019-MOT GT lines into MOTChallenge-compatible VisDroneMot2DBox lines."""
    converted: list[str] = []
    for row_idx, raw_line in enumerate(lines):
        if not raw_line.strip():
            continue
        converted.append(_convert_visdrone_gt_row(raw_line, row_idx))
    return converted
