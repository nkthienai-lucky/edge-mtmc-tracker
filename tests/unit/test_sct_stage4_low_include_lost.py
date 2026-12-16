"""Config switch that lets LOST tracks take part in the low-confidence association stage."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tracking.sct.factory import create_tracker
from tracking.types import Detection

_BOX = [100.0, 100.0, 160.0, 160.0]


def _det(conf: float | None) -> Detection:
    if conf is None:
        return Detection(
            xyxy=np.zeros((0, 4), np.float32),
            conf=np.zeros((0,), np.float32),
            cls_id=np.zeros((0,), np.int32),
        )
    return Detection(
        xyxy=np.asarray([_BOX], np.float32),
        conf=np.asarray([conf], np.float32),
        cls_id=np.asarray([2], np.int32),
    )


def _ids_after_low_conf_return(backend: str, **overrides: Any) -> list[int]:
    """Confirm one track, hide it for two frames (LOST), then show it again at conf 0.30."""
    cfg = {
        "type": "improved",
        "backend": backend,
        "conf_low": 0.15,
        "high_conf_det_threshold": 0.55,
        "track_activation_threshold": 0.55,
        "minimum_consecutive_frames": 3,
        **overrides,
    }
    tracker = create_tracker(cfg, fps=30.0)
    confs = [0.9, 0.9, 0.9, 0.9, None, None, 0.30]
    active: list[Any] = []
    for idx, conf in enumerate(confs):
        active, _ = tracker.update(_det(conf), frame_id=idx + 1, ts_ms=idx * 33)
        if idx == 3:
            assert [trk.local_id for trk in active] == [1]
    return [trk.local_id for trk in active]


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_lost_track_is_not_recovered_by_a_low_conf_detection_by_default(backend: str) -> None:
    assert _ids_after_low_conf_return(backend) == []


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_lost_track_is_recovered_by_a_low_conf_detection_when_enabled(backend: str) -> None:
    assert _ids_after_low_conf_return(backend, stage4_low_include_lost=True) == [1]


@pytest.mark.parametrize("bad", [1, "true", None])
def test_stage4_low_include_lost_must_be_a_bool(bad: Any) -> None:
    with pytest.raises(TypeError, match="stage4_low_include_lost must be a bool"):
        create_tracker({"type": "improved", "stage4_low_include_lost": bad}, fps=30.0)
