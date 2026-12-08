"""Unit tests for VisDrone/COCO class mapping and VisDrone GT conversion."""

from __future__ import annotations

import pytest

from eval.class_mapping import (
    CLASS_MAP_VERSION,
    COCO_TARGET_CLASSES,
    coco_to_canonical,
    convert_visdrone_gt_lines,
)
from tracking.types import CANONICAL_ID_TO_NAME


def test_visdrone_gt_conversion_and_coco_mapping() -> None:
    assert coco_to_canonical(7) == 3 and coco_to_canonical(15) is None
    raw = [
        "1,0,100,100,400,200,0,0,0,0",  # ignored_region -> class 13
        "1,0,10,10,20,20,1,7,0,0",  # tricycle (id=0) -> synthetic unique id, score=0, class=8
        "1,0,40,40,20,20,1,11,0,0",  # others (id=0) -> distinct synthetic unique id, score=0, class=8
        "1,5,50,50,30,30,1,4,0,0",  # valid car -> score=1, class=1
    ]
    out = convert_visdrone_gt_lines(raw)
    assert out[0] == "1,-1,100,100,400,200,0,13,1"
    assert out[0].endswith(",0,13,1")
    assert out[1].split(",")[1] != out[2].split(",")[1]
    assert int(out[1].split(",")[1]) >= 10_000_000
    assert int(out[2].split(",")[1]) >= 10_000_000
    assert out[1].endswith(",0,8,1") and out[3] == "1,5,50,50,30,30,1,1,1"


def test_coco_mapping_covers_canonical_ids() -> None:
    assert isinstance(CLASS_MAP_VERSION, str) and len(CLASS_MAP_VERSION) > 0
    assert COCO_TARGET_CLASSES == [0, 1, 2, 3, 5, 7]
    expected = {0: 0, 1: 1, 2: 2, 3: 5, 5: 4, 7: 3}
    for coco_id, canonical_id in expected.items():
        mapped = coco_to_canonical(coco_id)
        assert mapped == canonical_id
        assert mapped in CANONICAL_ID_TO_NAME


def test_convert_visdrone_gt_lines_handles_all_valid_categories_and_score_zero() -> None:
    raw = [
        "",
        "1,1,10,10,20,20,1,1,0,0",  # pedestrian -> valid
        "1,2,10,10,20,20,1,2,0,0",  # people -> valid
        "1,3,10,10,20,20,1,3,0,0",  # bicycle -> valid
        "1,4,10,10,20,20,1,5,0,0",  # van -> valid
        "1,5,10,10,20,20,1,6,0,0",  # truck -> valid
        "1,6,10,10,20,20,1,9,0,0",  # bus -> valid
        "1,7,10,10,20,20,1,10,0,0",  # motor -> valid
        "1,8,10,10,20,20,0,4,0,0",  # car with score=0 -> distractor
        "1,9,10,10,20,20,1,8,0,0",  # awning-tricycle with positive id -> keeps id 9, distractor
        "1,-1,10,10,20,20,0,11,0,0",  # others with id=-1 -> synthetic unique id, distractor
    ]
    out = convert_visdrone_gt_lines(raw)
    assert len(out) == 10
    for idx in range(7):
        assert out[idx].endswith(",1,1,1")
    assert out[7] == "1,8,10,10,20,20,0,8,1"
    assert out[8] == "1,9,10,10,20,20,0,8,1"
    assert out[9].endswith(",0,8,1")
    assert int(out[9].split(",")[1]) >= 10_000_000


def test_convert_visdrone_gt_lines_accepts_zero_indexed_valid_target_id() -> None:
    raw = [
        "1,1,40,40,20,30,1,1,0,0",  # valid id=1 appears before id=0 -> must still shift to 2
        "1,2,100,100,25,25,1,7,0,0",  # positive-ID distractor -> shifted to 3 (no collision)
        "1,0,200,200,30,30,1,11,0,0",  # distractor with id=0 -> distinct synthetic ID >= 10_000_000
        "2,0,10,10,20,20,1,4,0,0",  # 0-indexed valid track -> remapped to 1
        "2,1,42,40,20,30,1,1,0,0",  # consistent across frames -> remapped to 2
    ]
    out = convert_visdrone_gt_lines(raw)
    assert out[0] == "1,2,40,40,20,30,1,1,1"
    assert out[1] == "1,3,100,100,25,25,0,8,1"
    assert out[2].endswith(",0,8,1")
    assert int(out[2].split(",")[1]) >= 10_000_000
    assert out[3] == "2,1,10,10,20,20,1,1,1"
    assert out[4] == "2,2,42,40,20,30,1,1,1"
    for line in out:
        assert int(line.split(",")[1]) >= 1


def test_convert_visdrone_gt_lines_rejects_invalid_id_or_category() -> None:
    with pytest.raises(ValueError):
        convert_visdrone_gt_lines(["1,-1,10,10,20,20,1,1,0,0"])

    with pytest.raises(ValueError):
        convert_visdrone_gt_lines(["1,-5,10,10,20,20,1,4,0,0"])

    with pytest.raises(ValueError):
        convert_visdrone_gt_lines(["1,1,10,10,20,20,1,99,0,0"])

    with pytest.raises(ValueError):
        convert_visdrone_gt_lines(["1,1,10,10,20"])


def test_convert_visdrone_gt_lines_avoids_high_id_collision_and_rejects_nonfinite() -> None:
    # Real/positive ID >= SYNTHETIC_DISTRACTOR_ID_OFFSET must NOT collide with id=0 distractors
    raw = [
        "1,0,10,10,20,20,1,7,0,0",  # distractor at row 0
        "1,10000000,50,50,30,30,1,4,0,0",  # valid car with ID == 10_000_000
        "1,0,90,90,25,25,1,1,0,0",  # 0-indexed valid pedestrian -> id_offset=1 shifts car to 10_000_001!
        "1,10000001,130,130,20,20,1,8,0,0",  # positive distractor -> shifted to 10_000_002
    ]
    out = convert_visdrone_gt_lines(raw)
    ids = [int(line.split(",")[1]) for line in out]
    assert len(set(ids)) == len(ids)
    assert all(obj_id >= 1 for obj_id in ids)

    for bad_line in (
        "1,1,nan,10,20,20,1,4,0,0",
        "1,1,10,inf,20,20,1,4,0,0",
        "1,1,10,10,20,20,nan,4,0,0",
    ):
        with pytest.raises(ValueError):
            convert_visdrone_gt_lines([bad_line])
