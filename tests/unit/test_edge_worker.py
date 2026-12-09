"""Unit tests for EdgeWorker.run() scheduling and cleanup."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import edge.main as edge_main
from edge.detectors.base import BaseDetector, empty_detection
from edge.main import EdgeWorker
from tracking.types import FramePacket


class _DummyDetector(BaseDetector):
    def warmup(self) -> None:
        return None

    def predict_batch(self, frames: list[np.ndarray]) -> list[Any]:
        return [empty_detection() for _ in frames]


class _DummyTracker:
    def update(self, _det: Any, _frame_id: int, _ts_ms: int) -> tuple[list[Any], list[Any]]:
        return [], []

    def flush_closed(self) -> list[Any]:
        return []


class _CountingSource:
    def __init__(self, cam_id: str) -> None:
        self.cam_id = cam_id
        self.opened = False
        self.closed = False
        self._frame_idx = 0

    def open(self) -> None:
        self.opened = True

    def read(self) -> FramePacket | None:
        self._frame_idx += 1
        return FramePacket(
            cam_id=self.cam_id,
            frame_id=self._frame_idx,
            ts_ms=self._frame_idx * 20,
            fps=50.0,
            image_bgr=np.zeros((32, 32, 3), dtype=np.uint8),
        )

    def close(self) -> None:
        self.closed = True


def _patch_fake_nats(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeJS:
        async def stream_info(self, name: str) -> SimpleNamespace:
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def publish(self, _subject: str, _payload: bytes) -> SimpleNamespace:
            return SimpleNamespace(seq=1)

    class _FakeNC:
        is_connected = True

        def jetstream(self) -> _FakeJS:
            return _FakeJS()

        async def close(self) -> None:
            return None

    async def _fake_connect(**_kwargs: Any) -> _FakeNC:
        return _FakeNC()

    monkeypatch.setattr("edge.publisher.nats.connect", _fake_connect)


def test_edge_worker_run_does_not_quantize_sleep_when_batch_exceeds_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When _process_batch_sync takes 1.15x tick_interval, run() sustains ~1/batch_time without 2x tick sleep."""
    _patch_fake_nats(monkeypatch)
    monkeypatch.setattr(edge_main, "read_process_vram_mb", lambda: 100.0)

    sources: list[_CountingSource] = []

    def _source_factory(cam_id: str, _url: str, _timeout: int, _log: Any) -> _CountingSource:
        src = _CountingSource(cam_id)
        sources.append(src)
        return src

    worker = EdgeWorker(
        cameras=[{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}],
        detector=_DummyDetector(),
        tracker_factory=lambda _fps: _DummyTracker(),
        source_factory=_source_factory,  # type: ignore[arg-type]
        metrics_port=None,
        target_fps=50.0,  # tick_interval = 0.020s
        publish_hz=1.0,
        heartbeat_interval_sec=5.0,
    )

    target_batches = 10
    batch_sleep_sec = 0.023  # 1.15 * tick_interval
    batches_seen = 0
    first_batch_start: float | None = None
    last_batch_end: float | None = None
    stop_event = asyncio.Event()

    def _slow_batch_sync(packets: list[FramePacket]) -> list[tuple[FramePacket, int, list[Any], list[Any]]]:
        nonlocal batches_seen, first_batch_start, last_batch_end
        if first_batch_start is None:
            first_batch_start = time.monotonic()
        time.sleep(batch_sleep_sec)
        batches_seen += 1
        last_batch_end = time.monotonic()
        if batches_seen >= target_batches:
            stop_event.set()
        return [(pkt, pkt.ts_ms, [], []) for pkt in packets]

    monkeypatch.setattr(worker, "_process_batch_sync", _slow_batch_sync)

    wait_for_timeouts: list[float] = []
    orig_wait_for = edge_main.asyncio.wait_for

    async def _spy_wait_for(aw: Any, timeout: float | None = None) -> Any:
        if timeout is not None and not stop_event.is_set():
            wait_for_timeouts.append(float(timeout))
        return await orig_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(edge_main.asyncio, "wait_for", _spy_wait_for)

    asyncio.run(worker.run(stop_event=stop_event))

    assert batches_seen == target_batches
    assert first_batch_start is not None and last_batch_end is not None
    loop_elapsed = last_batch_end - first_batch_start
    achieved_fps = batches_seen / loop_elapsed
    # Old quantized _advance_deadline sleeps ~0.017s after every 0.023s batch -> <= 25 fps.
    # Fixed pacing sustains near 1 / 0.023 ~= 43.5 fps (no >5ms wait_for sleeps between batches).
    assert achieved_fps > 35.0, f"Throughput collapsed to {achieved_fps:.2f} fps (loop_elapsed={loop_elapsed:.3f}s)"
    assert [t for t in wait_for_timeouts if t >= 0.005] == []
    assert sources and all(src.opened and src.closed for src in sources)
    assert worker._gpu_executor is None
    assert worker._started is False


def test_edge_worker_run_uses_short_idle_poll_when_no_packets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty source reads poll with <=2ms idle sleep rather than jumping a full tick_interval."""
    _patch_fake_nats(monkeypatch)

    class _EmptySource(_CountingSource):
        def read(self) -> FramePacket | None:
            return None

    sources: list[_EmptySource] = []

    def _source_factory(cam_id: str, _url: str, _timeout: int, _log: Any) -> _EmptySource:
        src = _EmptySource(cam_id)
        sources.append(src)
        return src

    worker = EdgeWorker(
        cameras=[{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}],
        detector=_DummyDetector(),
        tracker_factory=lambda _fps: _DummyTracker(),
        source_factory=_source_factory,  # type: ignore[arg-type]
        metrics_port=None,
        target_fps=10.0,  # tick_interval = 0.100s
        publish_hz=1.0,
        heartbeat_interval_sec=5.0,
    )

    wait_for_timeouts: list[float] = []
    orig_wait_for = edge_main.asyncio.wait_for
    stop_event = asyncio.Event()

    async def _spy_wait_for(aw: Any, timeout: float | None = None) -> Any:
        if timeout is not None and not stop_event.is_set():
            wait_for_timeouts.append(float(timeout))
        if len(wait_for_timeouts) >= 4:
            stop_event.set()
        return await orig_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(edge_main.asyncio, "wait_for", _spy_wait_for)

    asyncio.run(worker.run(stop_event=stop_event))

    assert len(wait_for_timeouts) >= 4
    assert all(t <= 0.0025 for t in wait_for_timeouts), f"Expected <=2ms idle polls, got {wait_for_timeouts}"
    assert sources and all(src.closed for src in sources)
    assert worker._gpu_executor is None


def test_edge_worker_batch_coalesce_window_and_offline_camera_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Micro-batch coalescing merges staggered connected cameras in cam_ids order without waiting for offline ones."""
    _patch_fake_nats(monkeypatch)
    monkeypatch.setattr(edge_main, "read_process_vram_mb", lambda: 100.0)

    # Default disables coalescing (even at high FPS / multi-camera) so RTSP loops never stall.
    low_fps_worker = EdgeWorker(
        cameras=[
            {"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"},
            {"cam_id": "C02", "rtsp_url": "rtsp://unused/C02"},
        ],
        detector=_DummyDetector(),
        tracker_factory=lambda _fps: _DummyTracker(),
        source_factory=lambda cid, _u, _t, _l: _CountingSource(cid),  # type: ignore[arg-type]
        metrics_port=None,
        target_fps=10.0,
    )
    assert low_fps_worker._batch_coalesce_sec == 0.0

    default_high_fps_worker = EdgeWorker(
        cameras=[
            {"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"},
            {"cam_id": "C02", "rtsp_url": "rtsp://unused/C02"},
        ],
        detector=_DummyDetector(),
        tracker_factory=lambda _fps: _DummyTracker(),
        source_factory=lambda cid, _u, _t, _l: _CountingSource(cid),  # type: ignore[arg-type]
        metrics_port=None,
        target_fps=30.0,
    )
    assert default_high_fps_worker._batch_coalesce_sec == 0.0

    # 1. Staggered connected cameras: C02 arrives at t=0ms, C01 arrives at t=4ms inside 15ms window.
    class _StaggeredSource(_CountingSource):
        def __init__(self, cam_id: str, delay_sec: float, marker: int, *, connected: bool = True) -> None:
            super().__init__(cam_id)
            self._delay_sec = delay_sec
            self._marker = marker
            self.is_connected = connected
            self._open_t = 0.0

        def open(self) -> None:
            super().open()
            self._open_t = time.monotonic()

        def read(self) -> FramePacket | None:
            if not self.is_connected or self._frame_idx >= 1:
                return None
            if time.monotonic() - self._open_t < self._delay_sec:
                return None
            self._frame_idx += 1
            return FramePacket(
                cam_id=self.cam_id,
                frame_id=self._frame_idx,
                ts_ms=20,
                fps=30.0,
                image_bgr=np.full((16, 16, 3), self._marker, dtype=np.uint8),
            )

    seen_batches: list[list[int]] = []
    stop_event = asyncio.Event()

    class _SpyDetector(BaseDetector):
        def warmup(self) -> None:
            return None

        def predict_batch(self, frames: list[np.ndarray]) -> list[Any]:
            seen_batches.append([int(f[0, 0, 0]) for f in frames])
            stop_event.set()
            return [empty_detection() for _ in frames]

    stagger_sources = {
        "C01": _StaggeredSource("C01", delay_sec=0.004, marker=11, connected=True),
        "C02": _StaggeredSource("C02", delay_sec=0.0, marker=22, connected=True),
    }
    w_stagger = EdgeWorker(
        cameras=[
            {"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"},
            {"cam_id": "C02", "rtsp_url": "rtsp://unused/C02"},
        ],
        detector=_SpyDetector(),
        tracker_factory=lambda _fps: _DummyTracker(),
        source_factory=lambda cid, _u, _t, _l: stagger_sources[cid],  # type: ignore[arg-type]
        metrics_port=None,
        target_fps=30.0,
        batch_coalesce_ms=15.0,
    )
    asyncio.run(w_stagger.run(stop_event=stop_event))
    # Both coalesced into ONE predict_batch call, preserving self._cam_ids order [C01, C02].
    assert seen_batches == [[11, 22]]

    # 2. Offline camera (is_connected=False) does NOT delay coalescing for the full 200ms window.
    seen_batches.clear()
    stop_offline = asyncio.Event()

    class _SpyStopDetector(BaseDetector):
        def warmup(self) -> None:
            return None

        def predict_batch(self, frames: list[np.ndarray]) -> list[Any]:
            seen_batches.append([int(f[0, 0, 0]) for f in frames])
            stop_offline.set()
            return [empty_detection() for _ in frames]

    offline_sources = {
        "C01": _StaggeredSource("C01", delay_sec=0.003, marker=31, connected=True),
        "C02": _StaggeredSource("C02", delay_sec=0.0, marker=32, connected=True),
        "C03": _StaggeredSource("C03", delay_sec=0.0, marker=33, connected=False),
    }
    w_offline = EdgeWorker(
        cameras=[
            {"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"},
            {"cam_id": "C02", "rtsp_url": "rtsp://unused/C02"},
            {"cam_id": "C03", "rtsp_url": "rtsp://unused/C03"},
        ],
        detector=_SpyStopDetector(),
        tracker_factory=lambda _fps: _DummyTracker(),
        source_factory=lambda cid, _u, _t, _l: offline_sources[cid],  # type: ignore[arg-type]
        metrics_port=None,
        target_fps=30.0,
        batch_coalesce_ms=200.0,
    )
    t0 = time.monotonic()
    asyncio.run(w_offline.run(stop_event=stop_offline))
    elapsed = time.monotonic() - t0
    assert seen_batches == [[31, 32]]
    assert elapsed < 0.12, f"Offline camera delayed coalescing ({elapsed:.3f}s >= 0.12s)"


def test_edge_worker_run_uses_event_driven_rtsp_when_all_uses_monotonic_ts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live monotonic RTSP sources run event-driven (next_tick=now), while synthetic sources retain target_fps pacing."""
    _patch_fake_nats(monkeypatch)
    monkeypatch.setattr(edge_main, "read_process_vram_mb", lambda: 100.0)

    class _MonotonicSource(_CountingSource):
        uses_monotonic_ts = True

    def _run_case(monotonic_flags: list[bool], *, target_batches: int) -> tuple[float, list[float]]:
        stop_event = asyncio.Event()
        batches_seen = 0

        def _source_factory(cam_id: str, _url: str, _timeout: int, _log: Any) -> _CountingSource:
            idx = int(cam_id[1:]) - 1
            if monotonic_flags[idx]:
                return _MonotonicSource(cam_id)
            return _CountingSource(cam_id)

        worker = EdgeWorker(
            cameras=[
                {"cam_id": f"C{i + 1:02d}", "rtsp_url": f"rtsp://unused/C{i + 1:02d}"}
                for i in range(len(monotonic_flags))
            ],
            detector=_DummyDetector(),
            tracker_factory=lambda _fps: _DummyTracker(),
            source_factory=_source_factory,  # type: ignore[arg-type]
            metrics_port=None,
            target_fps=10.0,  # tick_interval = 0.100s
            publish_hz=1.0,
            heartbeat_interval_sec=5.0,
        )

        def _fast_batch_sync(packets: list[FramePacket]) -> list[tuple[FramePacket, int, list[Any], list[Any]]]:
            nonlocal batches_seen
            time.sleep(0.002)
            batches_seen += 1
            if batches_seen >= target_batches:
                stop_event.set()
            return [(pkt, pkt.ts_ms, [], []) for pkt in packets]

        monkeypatch.setattr(worker, "_process_batch_sync", _fast_batch_sync)

        wait_for_timeouts: list[float] = []
        orig_wait_for = edge_main.asyncio.wait_for

        async def _spy_wait_for(aw: Any, timeout: float | None = None) -> Any:
            if timeout is not None and not stop_event.is_set():
                wait_for_timeouts.append(float(timeout))
            return await orig_wait_for(aw, timeout=timeout)

        monkeypatch.setattr(edge_main.asyncio, "wait_for", _spy_wait_for)

        t0 = time.monotonic()
        asyncio.run(worker.run(stop_event=stop_event))
        elapsed = time.monotonic() - t0
        assert batches_seen == target_batches
        return elapsed, wait_for_timeouts

    # 1. All sources have uses_monotonic_ts=True -> event-driven (no tick_interval sleep after batch)
    rtsp_elapsed, rtsp_timeouts = _run_case([True, True], target_batches=5)
    assert rtsp_elapsed < 0.12, f"Expected event-driven RTSP loop without tick sleep, took {rtsp_elapsed:.3f}s"
    assert [t for t in rtsp_timeouts if t >= 0.02] == [], f"Unexpected tick sleep timeouts: {rtsp_timeouts}"

    # 2. Synthetic/non-monotonic sources retain target_fps pacing (~0.10s per tick)
    syn_elapsed, syn_timeouts = _run_case([False, False], target_batches=3)
    assert syn_elapsed >= 0.17, f"Expected synthetic target_fps pacing (>=0.17s for 3 batches at 10fps), took {syn_elapsed:.3f}s"
    assert any(t >= 0.05 for t in syn_timeouts), f"Expected tick_interval wait_for timeouts, got {syn_timeouts}"


def test_edge_worker_warns_on_mixed_monotonic_ts_and_coalesces_by_connected_subset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed uses_monotonic_ts logs CV_INGEST_001 warning without crashing, and coalescing checks connected_cams.issubset(pending)."""
    import io

    from common.errors import ErrorCode
    from common.logging import get_logger

    _patch_fake_nats(monkeypatch)
    monkeypatch.setattr(edge_main, "read_process_vram_mb", lambda: 100.0)

    class _MixedSource(_CountingSource):
        def __init__(self, cam_id: str, *, monotonic: bool, connected: bool, delay_sec: float = 0.0) -> None:
            super().__init__(cam_id)
            self.uses_monotonic_ts = monotonic
            self.is_connected = connected
            self._delay_sec = delay_sec
            self._open_t = 0.0

        def open(self) -> None:
            super().open()
            self._open_t = time.monotonic()

        def read(self) -> FramePacket | None:
            if time.monotonic() - self._open_t < self._delay_sec:
                return None
            return super().read()

    log_buf = io.StringIO()
    logger = get_logger("test.edge.mixed", stream=log_buf)
    stop_mixed = asyncio.Event()

    class _StopAfterOneDetector(BaseDetector):
        def __init__(self) -> None:
            self.batches: list[list[str]] = []

        def warmup(self) -> None:
            return None

        def predict_batch(self, frames: list[np.ndarray]) -> list[Any]:
            self.batches.append([f"n={len(frames)}"])
            stop_mixed.set()
            return [empty_detection() for _ in frames]

    # C01 is disconnected (is_connected=False) yet delivers a buffered frame immediately.
    # C02 is connected (is_connected=True) and arrives 5ms later.
    # len(pending) == 1 == active_cams would prematurely break without connected_cams.issubset(pending)!
    mixed_sources = {
        "C01": _MixedSource("C01", monotonic=True, connected=False, delay_sec=0.0),
        "C02": _MixedSource("C02", monotonic=False, connected=True, delay_sec=0.005),
    }
    spy_det = _StopAfterOneDetector()
    worker = EdgeWorker(
        cameras=[
            {"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"},
            {"cam_id": "C02", "rtsp_url": "rtsp://unused/C02"},
        ],
        detector=spy_det,
        tracker_factory=lambda _fps: _DummyTracker(),
        source_factory=lambda cid, _u, _t, _l: mixed_sources[cid],  # type: ignore[arg-type]
        metrics_port=None,
        logger=logger,
        target_fps=30.0,
        batch_coalesce_ms=30.0,
    )
    asyncio.run(worker.run(stop_event=stop_mixed))
    assert ErrorCode.CV_INGEST_001.value in log_buf.getvalue()
    assert spy_det.batches == [["n=2"]]


def test_edge_worker_validates_batch_coalesce_ms_and_none_strings_in_from_config(
    tmp_path: Any,
) -> None:
    """EdgeWorker rejects invalid batch_coalesce_ms in __init__/from_config and handles None optional strings."""
    import yaml

    cams = [{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}]
    for bad_ms, exc_cls in (
        (True, TypeError),
        (-1.0, ValueError),
        (float("nan"), ValueError),
        ("10", TypeError),
    ):
        with pytest.raises(exc_cls):
            EdgeWorker(
                cameras=cams,
                detector=_DummyDetector(),
                tracker_factory=lambda _fps: _DummyTracker(),
                source_factory=lambda cid, _u, _t, _l: _CountingSource(cid),
                metrics_port=None,
                batch_coalesce_ms=bad_ms,  # type: ignore[arg-type]
            )

        cfg_path = tmp_path / f"bad_{type(bad_ms).__name__}.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "detector": {"type": "color_box"},
                    "worker": {"metrics_port": None, "batch_coalesce_ms": bad_ms},
                    "cameras": cams,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(exc_cls):
            EdgeWorker.from_config(cfg_path)

    none_cfg_path = tmp_path / "none_strings.yaml"
    none_cfg_path.write_text(
        yaml.safe_dump(
            {
                "edge_node_id": None,
                "nats": {"url": None, "stream_name": None, "subject_prefix": None},
                "detector": {"type": "color_box"},
                "worker": {"metrics_port": None, "batch_coalesce_ms": None},
                "cameras": cams,
            }
        ),
        encoding="utf-8",
    )
    w_ok = EdgeWorker.from_config(none_cfg_path)
    assert w_ok._edge_node_id == "edge-box-01"
    assert w_ok._publisher._nats_url == "nats://localhost:4222"
    assert w_ok._publisher._stream_name == "MTMC"
    assert w_ok._publisher._subject_prefix == "mtmc"
