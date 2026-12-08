"""Unit tests for tracking core types and VanillaByteTrackAdapter."""

from __future__ import annotations

import numpy as np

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
