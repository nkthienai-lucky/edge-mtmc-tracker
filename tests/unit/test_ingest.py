"""Unit tests for edge.ingest FrameSource implementations."""

from __future__ import annotations

import io
import json
import os
import threading
import time

import cv2
import numpy as np
import pytest

from common.logging import get_logger
from edge.ingest import FrameSource, ImageSequenceSource, RTSPThreadedSource


def test_image_sequence_source_handles_7digit_names_and_1based_frames(tmp_path) -> None:
    seq = tmp_path / "uav001"
    (seq / "img1").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\n"
        "name=uav001\n"
        "imDir=img1\n"
        "frameRate=30\n"
        "seqLength=2\n"
        "imWidth=64\n"
        "imHeight=48\n"
        "imExt=.jpg\n",
        encoding="utf-8",
    )
    for idx in (1, 2):
        cv2.imwrite(str(seq / "img1" / f"{idx:07d}.jpg"), np.zeros((48, 64, 3), np.uint8))

    with ImageSequenceSource(seq, cam_id="uav001") as src:
        pkts = [src.read(), src.read(), src.read()]

    assert pkts[0] is not None
    assert pkts[1] is not None
    assert pkts[0].frame_id == 1
    assert pkts[1].frame_id == 2
    assert pkts[2] is None
    assert pkts[0].ts_ms == 0
    assert pkts[1].ts_ms == round(1000.0 / 30.0)
    assert pkts[0].cam_id == "uav001"
    assert pkts[0].fps == pytest.approx(30.0)
    assert pkts[0].image_bgr.shape == (48, 64, 3)


def test_rtsp_source_pop_and_clean_close_on_unreachable_url() -> None:
    # Fast timeout verifies stop_event interrupts backoff and close() does not hang or segfault.
    src = RTSPThreadedSource("cam_01", "rtsp://127.0.0.1:59999/dead", read_timeout_ms=300)
    start = time.monotonic()
    src.open()
    assert src.read() is None
    src.close()
    elapsed = time.monotonic() - start
    assert elapsed < 2.5


def test_frame_source_is_abstract() -> None:
    with pytest.raises(TypeError):
        FrameSource()  # type: ignore[abstract]


def test_ffmpeg_env_option_set_once_without_stimeout() -> None:
    opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
    assert "rtsp_transport;tcp" in opts
    assert "timeout;5000000" in opts
    assert "stimeout" not in opts


def test_image_sequence_source_6digit_and_corrupt_frame_skips_with_log(tmp_path) -> None:
    seq = tmp_path / "uav002"
    (seq / "img1").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\n"
        "name=uav002\n"
        "imDir=img1\n"
        "frameRate=25\n"
        "seqLength=3\n"
        "imWidth=32\n"
        "imHeight=24\n"
        "imExt=.jpg\n",
        encoding="utf-8",
    )
    cv2.imwrite(str(seq / "img1" / "000001.jpg"), np.zeros((24, 32, 3), np.uint8))
    (seq / "img1" / "000002.jpg").write_bytes(b"")  # corrupt 0-byte frame
    cv2.imwrite(str(seq / "img1" / "000003.jpg"), np.zeros((24, 32, 3), np.uint8))

    buf = io.StringIO()
    logger = get_logger("edge.ingest", stream=buf)
    with ImageSequenceSource(seq, cam_id="uav002", logger=logger) as src:
        pkt1 = src.read()
        pkt2 = src.read()
        pkt3 = src.read()
        corrupt_count = src.corrupt_frames_count

    assert pkt1 is not None and pkt1.frame_id == 1 and pkt1.ts_ms == 0
    assert pkt2 is not None and pkt2.frame_id == 3 and pkt2.ts_ms == 80
    assert pkt3 is None
    assert corrupt_count == 1
    log_record = json.loads(buf.getvalue().strip().splitlines()[0])
    assert log_record["error_code"] == "CV_INGEST_002"
    assert log_record["cam_id"] == "uav002"


def test_image_sequence_source_missing_seqinfo_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        ImageSequenceSource(tmp_path / "missing", cam_id="uav_missing")


def test_rtsp_source_pop_clears_slot_and_owns_cap_on_capture_thread(monkeypatch) -> None:
    main_tid = threading.get_ident()
    created_calls: list[tuple[str, int, list[int]]] = []
    release_tids: list[int] = []
    open_tids: list[int] = []
    first_frame_event = threading.Event()
    second_frame_gate = threading.Event()
    disconnect_done_event = threading.Event()
    release_done_event = threading.Event()

    valid_img = np.full((16, 16, 3), 127, dtype=np.uint8)
    empty_img = np.empty((0, 0, 3), dtype=np.uint8)

    class FakeCapture:
        def __init__(self, url: str, backend: int, params: list[int]) -> None:
            open_tids.append(threading.get_ident())
            created_calls.append((url, backend, list(params)))
            self._step = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FPS:
                return 25.0
            return 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            self._step += 1
            if self._step == 1:
                return True, valid_img
            if self._step == 2:
                first_frame_event.set()
                second_frame_gate.wait(timeout=2.0)
                return True, empty_img  # corrupt frame -> CV_INGEST_002
            if self._step == 3:
                return True, valid_img  # unread frame before disconnect
            disconnect_done_event.set()
            return False, None  # disconnect -> should clear unread frame and log CV_INGEST_001

        def release(self) -> None:
            release_tids.append(threading.get_ident())
            release_done_event.set()

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)

    buf = io.StringIO()
    logger = get_logger("edge.ingest", stream=buf)
    src = RTSPThreadedSource(
        cam_id="cam_02",
        rtsp_url="rtsp://admin:supersecret@10.0.0.5:554/stream1",
        read_timeout_ms=1500,
        logger=logger,
    )
    src.open()
    try:
        assert first_frame_event.wait(timeout=2.0)
        pkt = src.read()
        assert pkt is not None
        assert pkt.cam_id == "cam_02"
        assert pkt.frame_id == 1
        assert pkt.fps == pytest.approx(25.0)
        assert pkt.image_bgr.shape == (16, 16, 3)

        # Pop semantics: immediate second read returns None
        assert src.read() is None

        # Let corrupt frame and disconnect happen; release_done_event fires after _consume_stream exits
        second_frame_gate.set()
        assert disconnect_done_event.wait(timeout=2.0)
        assert release_done_event.wait(timeout=2.0)
        assert src.read() is None
        assert src.corrupt_frames_count == 1
    finally:
        src.close()

    assert len(created_calls) >= 1
    assert created_calls[0][1] == cv2.CAP_FFMPEG
    assert created_calls[0][2] == [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        1500,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        1500,
    ]
    assert all(tid != main_tid for tid in open_tids)
    assert len(release_tids) >= 1
    assert all(tid != main_tid for tid in release_tids)

    logs = [json.loads(line) for line in buf.getvalue().strip().splitlines() if line.strip()]
    error_codes = {entry["error_code"] for entry in logs}
    assert "CV_INGEST_002" in error_codes
    assert "CV_INGEST_001" in error_codes
    assert "supersecret" not in buf.getvalue()


def test_rtsp_source_exponential_backoff_caps_at_30s(monkeypatch) -> None:
    wait_calls: list[float] = []

    class ClosedCapture:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", ClosedCapture)

    buf = io.StringIO()
    src = RTSPThreadedSource(
        cam_id="cam_backoff",
        rtsp_url="rtsp://127.0.0.1:59999/dead",
        read_timeout_ms=100,
        logger=get_logger("edge.ingest", stream=buf),
    )

    done = threading.Event()
    original_wait = src._stop_event.wait

    def fake_wait(timeout: float | None = None) -> bool:
        if timeout is not None:
            wait_calls.append(timeout)
            if len(wait_calls) >= 7:
                src._stop_event.set()
                done.set()
                return True
        return original_wait(0.0)

    monkeypatch.setattr(src._stop_event, "wait", fake_wait)
    src.open()
    try:
        assert done.wait(timeout=2.0)
    finally:
        src.close()

    assert wait_calls[:7] == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
    assert src.reconnect_count >= 7
    assert not src.is_connected


def test_rtsp_source_close_preserves_alive_thread_on_timeout_and_blocks_overlapping_open(
    monkeypatch,
) -> None:
    import edge.ingest as edge_ingest

    reading_started = threading.Event()
    allow_read_exit = threading.Event()
    open_calls = 0

    class SlowCapture:
        def __init__(self, *args, **kwargs) -> None:
            nonlocal open_calls
            open_calls += 1

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 15.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            reading_started.set()
            allow_read_exit.wait(timeout=5.0)
            return False, None

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", SlowCapture)
    monkeypatch.setattr(edge_ingest, "_JOIN_TIMEOUT_SEC", 0.05)

    buf = io.StringIO()
    src = RTSPThreadedSource(
        cam_id="cam_slow",
        rtsp_url="rtsp://127.0.0.1:59999/slow",
        read_timeout_ms=5000,
        logger=get_logger("edge.ingest", stream=buf),
    )
    src.open()
    try:
        assert reading_started.wait(timeout=2.0)
        first_thread = src._thread
        assert first_thread is not None and first_thread.is_alive()

        # Calling open() while already running (before close) remains idempotent
        src.open()
        assert src._thread is first_thread
        assert open_calls == 1

        # close() times out while capture thread is still blocked in read() -> must preserve _thread
        src.close()
        assert src._thread is first_thread
        assert first_thread.is_alive()
        assert "CV_INGEST_001" in buf.getvalue()

        # Reopening while previous thread is still alive must NOT spawn a concurrent capture thread
        with pytest.raises(RuntimeError):
            src.open()
        assert src._thread is first_thread
        assert open_calls == 1

        # Once stalled thread finishes, open() can cleanly start a new capture thread
        allow_read_exit.set()
        first_thread.join(timeout=2.0)
        assert not first_thread.is_alive()
        src.open()
        second_thread = src._thread
        assert second_thread is not None and second_thread is not first_thread
        assert open_calls == 2
    finally:
        allow_read_exit.set()
        src.close()

    assert src._thread is None


def test_image_sequence_source_im_ext_normalization_and_numeric_sorting(tmp_path) -> None:
    # 1. Missing leading dot + whitespace on imExt + unpadded numeric sorting 1..10 + subdirs ignored
    seq = tmp_path / "seq_num"
    (seq / "img1").mkdir(parents=True)
    (seq / "img1" / "99.jpg").mkdir()  # directory matching *.jpg must be ignored via is_file()
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\n"
        "name=seq_num\n"
        "imDir=img1\n"
        "frameRate=10\n"
        "seqLength=10\n"
        "imWidth=16\n"
        "imHeight=16\n"
        "imExt= jpg \n",
        encoding="utf-8",
    )
    for idx in range(1, 11):
        img = np.full((16, 16, 3), idx * 10, dtype=np.uint8)
        cv2.imwrite(str(seq / "img1" / f"{idx}.jpg"), img)

    observed_names: list[str] = []
    with ImageSequenceSource(seq, cam_id="seq_num") as src:
        observed_names = [p.name for p in src._paths]
        pkts = []
        while (pkt := src.read()) is not None:
            pkts.append(pkt)

    assert observed_names == [f"{idx}.jpg" for idx in range(1, 11)]
    assert [p.frame_id for p in pkts] == list(range(1, 11))

    # 2. Empty imExt raises ValueError
    seq_bad = tmp_path / "seq_empty_ext"
    (seq_bad / "img1").mkdir(parents=True)
    (seq_bad / "seqinfo.ini").write_text(
        "[Sequence]\nimDir=img1\nframeRate=10\nseqLength=1\nimExt=   \n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        ImageSequenceSource(seq_bad, cam_id="seq_bad")


def test_rtsp_source_checks_stop_event_right_after_read_unblocks(monkeypatch) -> None:
    reading = threading.Event()
    unblock_read = threading.Event()
    valid_img = np.full((16, 16, 3), 55, dtype=np.uint8)

    class BlockingCapture:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 15.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            reading.set()
            unblock_read.wait(timeout=2.0)
            return True, valid_img

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", BlockingCapture)
    buf = io.StringIO()
    src = RTSPThreadedSource("cam_stop", "rtsp://127.0.0.1/s", logger=get_logger("edge.ingest", stream=buf))
    # Direct _consume_stream verification ensures _latest_frame is never written after stop_event
    cap = BlockingCapture()

    def stopper() -> None:
        assert reading.wait(timeout=2.0)
        src._stop_event.set()
        unblock_read.set()

    t = threading.Thread(target=stopper)
    t.start()
    try:
        received = src._consume_stream(cap)  # type: ignore[arg-type]
    finally:
        t.join(timeout=2.0)
    assert received is False
    assert src.read() is None
    assert buf.getvalue() == ""
