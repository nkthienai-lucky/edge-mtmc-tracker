"""Canonical 6-class mapping between COCO, VisDrone2019-MOT, and MOTChallenge GT format."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from tracking.types import CANONICAL_ID_TO_NAME, Detection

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

VEHICLE_CANONICAL_CLS_IDS: frozenset[int] = frozenset({2, 3, 4, 5})

SYNTHEHICLE_TO_CANONICAL: dict[int, int] = {
    1: 2,  # car
    2: 2,  # car / van
    3: 2,  # car
    4: 5,  # motorcycle
    6: 3,  # truck
    7: 3,  # truck
    8: 4,  # bus
}

assert set(COCO_TO_CANONICAL.values()) == set(CANONICAL_ID_TO_NAME)
assert set(VISDRONE_TO_CANONICAL.values()) == set(CANONICAL_ID_TO_NAME)
assert set(SYNTHEHICLE_TO_CANONICAL.values()) == set(VEHICLE_CANONICAL_CLS_IDS)


def coco_to_canonical(coco_id: int) -> int | None:
    """Map a COCO category ID to canonical class ID (0..5), or ``None`` if out of scope."""
    return COCO_TO_CANONICAL.get(int(coco_id))


def filter_detections_by_class(
    detections: Sequence[Detection],
    allowed_cls_ids: frozenset[int] = VEHICLE_CANONICAL_CLS_IDS,
) -> list[Detection]:
    """Filter each Detection to retain only boxes whose cls_id belongs to allowed_cls_ids."""
    allowed = np.array(sorted(allowed_cls_ids), dtype=np.int64)
    filtered: list[Detection] = []
    for det in detections:
        cls_arr = np.asarray(det.cls_id)
        if cls_arr.size == 0 or allowed.size == 0:
            mask = np.zeros((cls_arr.shape[0],), dtype=bool)
        else:
            mask = np.isin(cls_arr.astype(np.int64, copy=False), allowed)
        filtered.append(
            Detection(
                xyxy=np.asarray(det.xyxy)[mask],
                conf=np.asarray(det.conf)[mask],
                cls_id=cls_arr[mask],
            )
        )
    return filtered


def _parse_visdrone_gt_row(raw_line: str, row_idx: int) -> tuple[int, int, str, float, int]:
    """Parse and validate a single VisDrone2019-MOT annotation row."""
    parts = [part.strip() for part in raw_line.strip().split(",")]
    if len(parts) < 8:
        raise ValueError(
            f"Expected at least 8 comma-separated fields at VisDrone GT row {row_idx}, "
            f"got {len(parts)}."
        )

    frame_f = float(parts[0])
    target_f = float(parts[1])
    if not (math.isfinite(frame_f) and math.isfinite(target_f)):
        raise ValueError(f"Non-finite frame or target_id at VisDrone GT row {row_idx}.")
    frame = int(frame_f)
    if frame < 1:
        raise ValueError(f"VisDrone GT row {row_idx} must have frame >= 1, got {frame}.")
    target_id = int(target_f)
    # Validate bbox fields parse cleanly as finite numbers while preserving original formatting.
    for coord in parts[2:6]:
        if not math.isfinite(float(coord)):
            raise ValueError(f"Non-finite bbox coordinate {coord!r} at VisDrone GT row {row_idx}.")
    bbox = ",".join(parts[2:6])
    score = float(parts[6])
    if not math.isfinite(score):
        raise ValueError(f"Non-finite score {parts[6]!r} at VisDrone GT row {row_idx}.")
    cat_f = float(parts[7])
    if not math.isfinite(cat_f):
        raise ValueError(f"Non-finite category {parts[7]!r} at VisDrone GT row {row_idx}.")
    category = int(cat_f)

    if category == VISDRONE_IGNORED_REGION_CAT:
        return frame, target_id, bbox, score, category

    if category in VISDRONE_TO_CANONICAL and score > 0:
        if target_id < 0:
            raise ValueError(
                f"Valid VisDrone GT row {row_idx} (category={category}, score={score}) "
                f"must have target_id >= 0, got {target_id}."
            )
        return frame, target_id, bbox, score, category

    if category in VISDRONE_TO_CANONICAL or category in VISDRONE_DISTRACTOR_CATS:
        return frame, target_id, bbox, score, category

    raise ValueError(f"Unknown VisDrone object category {category} at row {row_idx}.")


def _format_visdrone_gt_row(
    row_idx: int,
    frame: int,
    target_id: int,
    bbox: str,
    score: float,
    category: int,
    id_offset: int,
    synthetic_base: int,
) -> str:
    """Format a parsed VisDrone2019-MOT row into a 1-indexed VisDroneMot2DBox GT line."""
    if category == VISDRONE_IGNORED_REGION_CAT:
        return f"{frame},-1,{bbox},0,13,1"

    if category in VISDRONE_TO_CANONICAL and score > 0:
        return f"{frame},{target_id + id_offset},{bbox},1,1,1"

    # Assign unique synthetic IDs when source ID <= 0 so TrackEval _check_unique_ids passes.
    out_id = (target_id + id_offset) if target_id > 0 else synthetic_base + row_idx
    return f"{frame},{out_id},{bbox},0,8,1"


def convert_visdrone_gt_lines(lines: Iterable[str]) -> list[str]:
    """Convert VisDrone2019-MOT GT lines into 1-indexed ``VisDroneMot2DBox`` lines.

    Accepts 0-indexed valid ``target_id >= 0`` from raw VisDrone2019-MOT annotations; when any
    valid mapped row uses ``target_id == 0``, all valid IDs and positive distractor IDs in the
    sequence are bijectively shifted by ``+1`` so emitted non-ignored IDs are always ``>= 1``.
    """
    parsed: list[tuple[int, int, int, str, float, int]] = []
    uses_zero_based_ids = False
    max_pos_id = 0
    for row_idx, raw_line in enumerate(lines):
        if not raw_line.strip():
            continue
        frame, target_id, bbox, score, category = _parse_visdrone_gt_row(raw_line, row_idx)
        if category in VISDRONE_TO_CANONICAL and score > 0 and target_id == 0:
            uses_zero_based_ids = True
        if category != VISDRONE_IGNORED_REGION_CAT and target_id > max_pos_id:
            max_pos_id = target_id
        parsed.append((row_idx, frame, target_id, bbox, score, category))

    id_offset = 1 if uses_zero_based_ids else 0
    synthetic_base = max(SYNTHETIC_DISTRACTOR_ID_OFFSET, max_pos_id + id_offset + 1)
    return [
        _format_visdrone_gt_row(
            row_idx,
            frame,
            target_id,
            bbox,
            score,
            category,
            id_offset,
            synthetic_base,
        )
        for row_idx, frame, target_id, bbox, score, category in parsed
    ]
