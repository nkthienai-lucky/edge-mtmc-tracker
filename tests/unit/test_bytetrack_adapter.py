"""Unit tests for tracking core types and VanillaByteTrackAdapter."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from common.schemas import TrackletObject
from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter
from tracking.types import CANONICAL_ID_TO_NAME, Detection


def _empty_det() -> Detection:
    return Detection(
        xyxy=np.zeros((0, 4), np.float32),
        conf=np.zeros((0,), np.float32),
        cls_id=np.zeros((0,), np.int32),
    )


def test_bytetrack_filters_negative_one_isolates_classes_and_emits_closed_on_zero_dets() -> None:
    adapter = VanillaByteTrackAdapter(
        lost_track_buffer=4,
        frame_rate=30.0,
        minimum_consecutive_frames=3,
    )
    # 5 frames with overlapping boxes of cls 0 (person) and cls 2 (car) -> independent tracks
    seen_ids: set[tuple[int, int]] = set()
    for f in range(1, 6):
        det = Detection(
            xyxy=np.array([[10 + f, 10, 50 + f, 80], [12 + f, 12, 52 + f, 82]], np.float32),
            conf=np.array([0.85, 0.85], np.float32),
            cls_id=np.array([0, 2], np.int32),
        )
        tracks, closed = adapter.update(det, frame_id=f, ts_ms=f * 33)
        assert all(t.local_id >= 1 for t in tracks)
        assert closed == []
        for t in tracks:
            seen_ids.add((t.cls_id, t.local_id))
            assert t.cls_name == CANONICAL_ID_TO_NAME[t.cls_id]
    assert len(seen_ids) == 2 and len({lid for _, lid in seen_ids}) == 2

    # Review Focus #2: Feed zero-detection frames until lost_track_buffer expires -> emit ClosedTrackEvent
    all_closed = []
    for f in range(6, 15):
        tracks, closed = adapter.update(_empty_det(), frame_id=f, ts_ms=f * 33)
        assert tracks == []
        all_closed.extend(closed)
    assert len(all_closed) == 2
    assert all(c.total_frames >= 3 and c.end_ts_ms >= c.start_ts_ms for c in all_closed)


def test_bytetrack_flush_closed_and_reset_and_geometry() -> None:
    adapter = VanillaByteTrackAdapter(
        lost_track_buffer=60,
        frame_rate=30.0,
        minimum_consecutive_frames=3,
    )
    last_tracks = []
    for f in range(1, 5):
        det = Detection(
            xyxy=np.array([[100.0, 200.0, 140.0, 260.0]], np.float32),
            conf=np.array([0.90], np.float32),
            cls_id=np.array([2], np.int32),
        )
        last_tracks, closed = adapter.update(det, frame_id=f, ts_ms=f * 33)
        assert closed == []

    assert len(last_tracks) == 1
    track = last_tracks[0]
    assert track.local_id == 1
    assert track.cls_id == 2
    assert track.cls_name == "car"
    assert track.bbox_xywh == (100.0, 200.0, 40.0, 60.0)
    assert track.foot_xy == (120.0, 260.0)
    assert track.is_occluded is False

    flushed = adapter.flush_closed()
    assert len(flushed) == 1
    assert flushed[0].local_id == 1
    assert flushed[0].start_ts_ms == 99
    assert flushed[0].end_ts_ms == 132
    assert flushed[0].total_frames == 2
    assert adapter.flush_closed() == []

    adapter.reset()
    for f in range(1, 4):
        det = Detection(
            xyxy=np.array([[100.0, 200.0, 140.0, 260.0]], np.float32),
            conf=np.array([0.90], np.float32),
            cls_id=np.array([0], np.int32),
        )
        tracks, _ = adapter.update(det, frame_id=f, ts_ms=f * 33)
    assert len(tracks) == 1
    assert tracks[0].local_id == 1
    assert tracks[0].cls_name == "person"


def test_bytetrack_filters_below_conf_low() -> None:
    adapter = VanillaByteTrackAdapter(
        conf_low=0.25,
        track_activation_threshold=0.55,
        high_conf_det_threshold=0.55,
        minimum_consecutive_frames=3,
    )
    # 5 frames below conf_low should never spawn or confirm any track
    for f in range(1, 6):
        det = Detection(
            xyxy=np.array([[10.0, 10.0, 50.0, 80.0]], np.float32),
            conf=np.array([0.20], np.float32),
            cls_id=np.array([0], np.int32),
        )
        tracks, closed = adapter.update(det, frame_id=f, ts_ms=f * 33)
        assert tracks == []
        assert closed == []


def test_bytetrack_update_atomic_validation_and_skips_degenerate_boxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = VanillaByteTrackAdapter(
        lost_track_buffer=10,
        frame_rate=30.0,
        minimum_consecutive_frames=2,
    )
    valid_det = Detection(
        xyxy=np.array([[10.0, 20.0, 50.0, 80.0]], np.float32),
        conf=np.array([0.90], np.float32),
        cls_id=np.array([0], np.int32),
    )
    _tracks1, _ = adapter.update(valid_det, frame_id=1, ts_ms=33)
    tracks2, _ = adapter.update(valid_det, frame_id=2, ts_ms=66)
    assert len(tracks2) == 1 and tracks2[0].local_id == 1

    # Mismatched array lengths must raise BEFORE mutating any per-class tracker
    bad_len = Detection(
        xyxy=np.array([[10.0, 20.0, 50.0, 80.0]], np.float32),
        conf=np.array([0.90, 0.80], np.float32),
        cls_id=np.array([0], np.int32),
    )
    with pytest.raises(ValueError):
        adapter.update(bad_len, frame_id=3, ts_ms=99)

    # Non-finite xyxy (even on class 2 after class 0!) must not mutate class 0 tracker either
    bad_nan = Detection(
        xyxy=np.array([[10.0, 20.0, 50.0, 80.0], [10.0, np.nan, 50.0, 80.0]], np.float32),
        conf=np.array([0.90, 0.90], np.float32),
        cls_id=np.array([0, 2], np.int32),
    )
    with pytest.raises(ValueError):
        adapter.update(bad_nan, frame_id=3, ts_ms=99)

    # Track 1 survived untouched without lost-frame advance or duplicate IDs
    tracks3, closed3 = adapter.update(valid_det, frame_id=3, ts_ms=99)
    assert len(tracks3) == 1 and tracks3[0].local_id == 1 and closed3 == []

    # Degenerate zero/negative width or height output boxes from tracker must be skipped
    class FakeDegenerateTracker:
        tracked_objects = SimpleNamespace(tracker_id=np.array([10, 11], dtype=int))

        def update(self, sv_dets: object) -> SimpleNamespace:
            return SimpleNamespace(
                tracker_id=np.array([10, 11], dtype=int),
                xyxy=np.array([[10.0, 10.0, 10.0, 50.0], [10.0, 10.0, 50.0, 50.0]], np.float32),
                confidence=np.array([0.8, 0.9], np.float32),
            )

        def reset(self) -> None:
            return None

    monkeypatch.setitem(adapter._trackers, 2, FakeDegenerateTracker())  # type: ignore[arg-type]
    tracks4, _ = adapter.update(_empty_det(), frame_id=4, ts_ms=132)
    assert len(tracks4) == 1
    assert tracks4[0].cls_id == 2
    assert tracks4[0].bbox_xywh == (10.0, 10.0, 40.0, 40.0)
    # Schema validation must succeed cleanly on emitted TrackState
    TrackletObject(
        local_id=tracks4[0].local_id,
        cls_id=tracks4[0].cls_id,
        cls_name=tracks4[0].cls_name,
        conf=tracks4[0].conf,
        bbox_xywh=list(tracks4[0].bbox_xywh),
        foot_xy=list(tracks4[0].foot_xy),
    )
