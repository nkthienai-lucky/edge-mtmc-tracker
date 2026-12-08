"""Unit tests for edge.publisher.EdgeNATSPublisher and edge.main.EdgeWorker."""

from __future__ import annotations

import asyncio
import io
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import nats.errors
import nats.js.errors as js_errors
import numpy as np
import pytest
import yaml
from nats.js.api import StorageType
from prometheus_client import CollectorRegistry, Counter, generate_latest

from common.errors import ErrorCode
from common.logging import get_logger
from common.schemas import EdgeHeartbeatEvent, TrackletClosedEvent, TrackletUpdateEvent
from edge.detectors.base import BaseDetector, empty_detection
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.ingest import FrameSource
from edge.main import EdgeWorker, _parse_args, _run_cli, read_process_vram_mb
from edge.publisher import EdgeNATSPublisher
from eval.generate_sample_clips import generate_colored_box_clip
from tracking.sct.base import BaseTracker
from tracking.types import ClosedTrackEvent, Detection, FramePacket, TrackState


def _make_update(
    *,
    cam_id: str = "cam_01",
    frame_id: int = 1,
    ts_ms: int = 1000,
    local_ids: tuple[int, ...] = (5,),
) -> TrackletUpdateEvent:
    return TrackletUpdateEvent(
        cam_id=cam_id,
        edge_node_id="edge-01",
        frame_id=frame_id,
        ts_ms=ts_ms,
        fps=15.0,
        objects=[
            {
                "local_id": lid,
                "cls_id": 2,
                "cls_name": "car",
                "conf": 0.9,
                "bbox_xywh": [10.0, 20.0, 30.0, 40.0],
                "foot_xy": [25.0, 60.0],
            }
            for lid in local_ids
        ],
    )


def _make_closed(*, cam_id: str = "cam_01", local_id: int = 5, end_ts_ms: int = 1500) -> TrackletClosedEvent:
    return TrackletClosedEvent(
        cam_id=cam_id,
        local_id=local_id,
        start_ts_ms=1000,
        end_ts_ms=end_ts_ms,
        total_frames=10,
        keyframes_sent=0,
    )


def test_stage_update_and_queue_closed_strips_local_id_from_coalesced_slot() -> None:
    published: list[tuple[str, dict[str, object]]] = []

    class FakeJS:
        async def stream_info(self, name: str):
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def publish(self, subject: str, payload: bytes):
            published.append((subject, json.loads(payload.decode("utf-8"))))
            return SimpleNamespace(seq=len(published))

    class FakeNC:
        is_connected = True

        def jetstream(self) -> FakeJS:
            return FakeJS()

        async def close(self) -> None:
            return None

    pub = EdgeNATSPublisher(stream_name="MTMC_U", subject_prefix="mtmc_u")
    pub._nc = FakeNC()  # type: ignore[assignment]
    pub._js = FakeJS()  # type: ignore[assignment]

    # Review Focus #3: Stage update with local_id=5 & 6, then close local_id=5 before flush
    pub.stage_update(_make_update(cam_id="cam_01", local_ids=(5, 6), frame_id=10, ts_ms=2000))
    pub.stage_update(_make_update(cam_id="cam_02", local_ids=(5,), frame_id=11, ts_ms=2010))
    pub.queue_closed(_make_closed(cam_id="cam_01", local_id=5, end_ts_ms=2000))
    pub.queue_closed(_make_closed(cam_id="cam_02", local_id=5, end_ts_ms=2010))

    assert [obj.local_id for obj in pub.latest_update["cam_01"].objects] == [6]
    assert pub.latest_update["cam_02"].objects == []
    assert pub.pending_critical_count == 2

    asyncio.run(pub.flush_updates())
    assert pub.pending_critical_count == 0
    assert len(published) == 3
    assert published[0][0] == "mtmc_u.updates"
    assert [o["local_id"] for o in published[0][1]["objects"]] == [6]  # type: ignore[index]
    assert published[1][0] == "mtmc_u.lifecycle"
    assert published[1][1]["event_type"] == "tracklet.closed"
    assert published[1][1]["cam_id"] == "cam_01"
    assert published[1][1]["local_id"] == 5
    assert published[2][0] == "mtmc_u.lifecycle"
    assert published[2][1]["cam_id"] == "cam_02"
    assert published[2][1]["local_id"] == 5


def test_disconnected_publish_routes_critical_events_to_deque_200_without_loss_to_5hz_updates() -> None:
    now_sec = [0.0]
    buf = io.StringIO()
    logger = get_logger("edge.publisher", clock=lambda: now_sec[0], stream=buf)
    reg = CollectorRegistry()
    bytes_counter = Counter("test_payload_bytes_total", "Bytes published", registry=reg)

    published: list[tuple[str, bytes]] = []

    class FakeJS:
        async def publish(self, subject: str, payload: bytes):
            published.append((subject, payload))
            return SimpleNamespace(seq=len(published))

    class FlakyNC:
        def __init__(self) -> None:
            self.is_connected = False

        def jetstream(self) -> FakeJS:
            return FakeJS()

        async def close(self) -> None:
            return None

    fake_nc = FlakyNC()
    pub = EdgeNATSPublisher(
        nats_url="nats://user:supersecret@localhost:4222",
        logger=logger,
        payload_bytes_counter=bytes_counter,
    )
    pub._nc = fake_nc  # type: ignore[assignment]
    pub._js = FakeJS()  # type: ignore[assignment]

    # Queue 3 critical closed events while disconnected
    for lid in (1, 2, 3):
        pub.queue_closed(_make_closed(local_id=lid))
    assert pub.pending_critical_count == 3

    # Flood 250 5 Hz updates while disconnected; must NOT evict critical deque(maxlen=200)
    async def run_disconnected_flood() -> None:
        for idx in range(250):
            pub.stage_update(_make_update(frame_id=idx + 1, ts_ms=1000 + idx, local_ids=(99,)))
            await pub.flush_updates()

    asyncio.run(run_disconnected_flood())
    assert pub.pending_critical_count == 3
    assert published == []

    raw_logs = buf.getvalue()
    assert ErrorCode.CV_BUS_001.value in raw_logs
    assert "supersecret" not in raw_logs
    # Rate-limited to 1 log within 10s window
    assert len(raw_logs.strip().splitlines()) == 1

    # Reconnect and flush -> all 3 critical events delivered in FIFO order
    fake_nc.is_connected = True
    pub.queue_heartbeat(
        EdgeHeartbeatEvent(
            edge_node_id="edge-01", cam_ids=["cam_01"], ts_ms=5000, fps=15.0, vram_mb=128.0
        )
    )
    asyncio.run(pub.flush_updates())
    assert pub.pending_critical_count == 0
    closed_ids = [
        json.loads(payload.decode("utf-8"))["local_id"]
        for subj, payload in published
        if subj == "mtmc.lifecycle"
        and json.loads(payload.decode("utf-8"))["event_type"] == "tracklet.closed"
    ]
    assert closed_ids == [1, 2, 3]
    assert (reg.get_sample_value("test_payload_bytes_total") or 0.0) > 0.0


def test_publish_timeout_keeps_critical_events_and_caps_deque_at_200() -> None:
    now_sec = [0.0]
    buf = io.StringIO()
    logger = get_logger("edge.publisher", clock=lambda: now_sec[0], stream=buf)
    published: list[tuple[str, dict[str, object]]] = []
    should_hang = [True]

    class HangingJS:
        async def publish(self, subject: str, payload: bytes):
            if should_hang[0]:
                await asyncio.sleep(1.0)
            published.append((subject, json.loads(payload.decode("utf-8"))))
            return SimpleNamespace(seq=len(published))

    class ConnectedNC:
        is_connected = True

        def jetstream(self) -> HangingJS:
            return HangingJS()

        async def close(self) -> None:
            return None

    pub = EdgeNATSPublisher(logger=logger, publish_timeout_sec=0.05)
    pub._nc = ConnectedNC()  # type: ignore[assignment]
    pub._js = HangingJS()  # type: ignore[assignment]

    pub.queue_closed(_make_closed(local_id=1))
    pub.queue_closed(_make_closed(local_id=2))
    asyncio.run(pub.flush_updates())
    assert pub.pending_critical_count == 2
    assert ErrorCode.CV_BUS_001.value in buf.getvalue()

    for lid in range(3, 206):
        pub.queue_closed(_make_closed(local_id=lid))
    assert pub.pending_critical_count == 200

    should_hang[0] = False
    asyncio.run(pub.flush_updates())
    assert pub.pending_critical_count == 0
    delivered_ids = [item[1]["local_id"] for item in published]
    assert delivered_ids == list(range(6, 206))


def test_publisher_ensure_stream_idempotent() -> None:
    calls: list[tuple[str, object]] = []

    class FakeJS:
        def __init__(self, exists: bool) -> None:
            self._exists = exists

        async def stream_info(self, name: str):
            calls.append(("stream_info", name))
            if not self._exists:
                raise js_errors.NotFoundError()
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def add_stream(self, config=None):
            calls.append(("add_stream", config))
            return SimpleNamespace(config=config)

    pub = EdgeNATSPublisher(stream_name="MTMC_PUB", subject_prefix="mtmc_pub")
    asyncio.run(pub.ensure_stream(FakeJS(exists=False)))  # type: ignore[arg-type]
    assert calls[0] == ("stream_info", "MTMC_PUB")
    assert calls[1][0] == "add_stream"
    cfg = calls[1][1]
    assert cfg.subjects == ["mtmc_pub.updates", "mtmc_pub.keyframes", "mtmc_pub.lifecycle"]
    assert cfg.storage == StorageType.MEMORY
    assert cfg.max_age == 3600
    assert cfg.max_bytes == 268_435_456

    calls.clear()
    asyncio.run(pub.ensure_stream(FakeJS(exists=True)))  # type: ignore[arg-type]
    assert calls == [("stream_info", "MTMC_PUB")]


def test_edge_worker_single_gpu_thread_isolated_registry_and_metrics_cleanup(monkeypatch) -> None:
    thread_ids: list[tuple[str, int]] = []

    class ThreadRecordingDetector(BaseDetector):
        def warmup(self) -> None:
            thread_ids.append(("warmup", threading.get_ident()))

        def predict_batch(self, frames):
            thread_ids.append(("predict_batch", threading.get_ident()))
            return [empty_detection() for _ in frames]

    class ThreadRecordingTracker(BaseTracker):
        def update(self, detections: Detection, frame_id: int, ts_ms: int):
            thread_ids.append(("update", threading.get_ident()))
            return [
                TrackState(
                    local_id=1,
                    bbox_xywh=(10.0, 20.0, 30.0, 40.0),
                    foot_xy=(25.0, 60.0),
                    conf=0.9,
                    cls_id=2,
                    cls_name="car",
                )
            ], []

        def flush_closed(self):
            thread_ids.append(("flush_closed", threading.get_ident()))
            return [ClosedTrackEvent(local_id=1, start_ts_ms=100, end_ts_ms=200, total_frames=2)]

        def reset(self) -> None:
            return None

    class FakeSource(FrameSource):
        def __init__(self, cam_id: str) -> None:
            self.cam_id = cam_id
            self.corrupt_frames_count = 0
            self._reads = 0

        def open(self) -> None:
            return None

        def read(self) -> FramePacket | None:
            self._reads += 1
            if self._reads <= 2:
                if self._reads == 2:
                    self.corrupt_frames_count = 1
                return FramePacket(
                    cam_id=self.cam_id,
                    frame_id=self._reads,
                    ts_ms=self._reads * 50,
                    fps=15.0,
                    image_bgr=np.zeros((32, 32, 3), dtype=np.uint8),
                )
            return None

        def close(self) -> None:
            return None

    # Mock nats.connect so EdgeWorker runs cleanly without live NATS
    published_events: list[tuple[str, dict[str, object]]] = []

    class FakeJS:
        async def stream_info(self, name: str):
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def publish(self, subject: str, payload: bytes):
            published_events.append((subject, json.loads(payload.decode("utf-8"))))
            return SimpleNamespace(seq=len(published_events))

    class FakeNC:
        is_connected = True

        def jetstream(self) -> FakeJS:
            return FakeJS()

        async def close(self) -> None:
            return None

    async def fake_connect(**kwargs):
        return FakeNC()

    monkeypatch.setattr("edge.publisher.nats.connect", fake_connect)

    # Two independent workers in same process must not collide on CollectorRegistry
    w1 = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=ThreadRecordingDetector(),
        tracker_factory=lambda _fps: ThreadRecordingTracker(),
        source_factory=lambda cam_id, _url, _timeout, _log: FakeSource(cam_id),
        metrics_port=0,
        target_fps=30.0,
        publish_hz=20.0,
    )
    w2 = EdgeWorker(
        cameras=[{"cam_id": "cam_02", "rtsp_url": "rtsp://unused/2"}],
        detector=ThreadRecordingDetector(),
        metrics_port=None,
    )
    assert w1.registry is not w2.registry

    main_tid = threading.get_ident()

    observed_metrics_port: list[int | None] = []

    async def exercise() -> None:
        stop_event = asyncio.Event()
        task = asyncio.create_task(w1.run(stop_event=stop_event))
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if w1._metrics_server is not None and w1.metrics_port and published_events:
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("EdgeWorker did not start metrics server and publish events in time")

            observed_metrics_port.append(w1.metrics_port)
            assert w1.metrics_port is not None
            async with httpx.AsyncClient(timeout=1.0) as client:
                resp = await client.get(f"http://127.0.0.1:{w1.metrics_port}/metrics")
            assert resp.status_code == 200
            assert "edge_fps" in resp.text
        finally:
            stop_event.set()
            await task

    asyncio.run(exercise())

    # Metrics server must be cleaned up after stop
    assert w1._metrics_server is None
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"http://127.0.0.1:{observed_metrics_port[0]}/metrics", timeout=0.5)
    assert len(thread_ids) >= 4
    gpu_tids = {tid for _, tid in thread_ids}
    assert len(gpu_tids) == 1
    assert main_tid not in gpu_tids
    assert {"warmup", "predict_batch", "update", "flush_closed"} == {op for op, _ in thread_ids}

    metrics_text = generate_latest(w1.registry).decode("utf-8")
    assert "edge_fps" in metrics_text
    assert "ingest_corrupt_frames_total" in metrics_text
    assert "payload_bytes_total" in metrics_text
    assert "edge_vram_mb" in metrics_text
    assert any(subj == "mtmc.lifecycle" for subj, _ in published_events)


def test_read_process_vram_mb_handles_wsl2_none_used_gpu_memory(monkeypatch) -> None:
    fake_pynvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda idx: "gpu0",
        nvmlDeviceGetComputeRunningProcesses=lambda h: [
            SimpleNamespace(pid=os.getpid(), usedGpuMemory=None)
        ],
    )
    monkeypatch.setattr("edge.main.pynvml", fake_pynvml)
    monkeypatch.setattr("edge.main.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("edge.main.torch.cuda.memory_reserved", lambda: 64 * 1024 * 1024)
    monkeypatch.setattr("edge.main.torch.cuda.memory_allocated", lambda: 16 * 1024 * 1024)

    assert read_process_vram_mb() == pytest.approx(64.0)


def test_edge_worker_from_config_and_generated_clip_detectable(tmp_path: Path) -> None:
    worker_default = EdgeWorker.from_config("configs/edge/walking_skeleton_2cam.yaml")
    assert worker_default._metrics_port == 9101
    assert worker_default._cam_ids == ["cam_01", "cam_02"]

    worker_override = EdgeWorker.from_config(
        "configs/edge/walking_skeleton_2cam.yaml",
        detector_override=ColorBoxDetector(),
        metrics_port_override=None,
    )
    assert worker_override._metrics_port is None
    assert isinstance(worker_override._detector, ColorBoxDetector)

    clip = generate_colored_box_clip(
        tmp_path / "cam_01.mp4",
        width=320,
        height=240,
        fps=15,
        duration_sec=1.0,
        color_bgr=(0, 255, 0),
    )
    cap = cv2.VideoCapture(str(clip))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()

    assert len(frames) == 15
    dets = ColorBoxDetector().predict_batch(frames)
    assert all(len(det.xyxy) == 1 and int(det.cls_id[0]) == 2 for det in dets)


def test_publisher_connect_once_cancelled_during_setup_closes_nc_and_reraises(monkeypatch) -> None:
    close_calls: list[str] = []

    class FakeJS:
        async def stream_info(self, name: str):
            raise asyncio.CancelledError()

    class FakeNC:
        is_connected = True

        def jetstream(self) -> FakeJS:
            return FakeJS()

        async def close(self) -> None:
            close_calls.append("closed")
            raise nats.errors.ConnectionClosedError()

    async def fake_connect(**kwargs):
        return FakeNC()

    monkeypatch.setattr("edge.publisher.nats.connect", fake_connect)
    pub = EdgeNATSPublisher()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(pub._connect_once())

    assert close_calls == ["closed"]
    assert pub.is_connected is False
    assert pub._nc is None
    assert pub._js is None


def test_flush_updates_does_not_pop_surviving_item_if_deque_overflows_during_publish() -> None:
    published_ids: list[int] = []
    pub = EdgeNATSPublisher(publish_timeout_sec=1.0)
    overflowed = [False]

    class FakeJS:
        async def publish(self, subject: str, payload: bytes):
            data = json.loads(payload.decode("utf-8"))
            lid = int(data["local_id"])
            published_ids.append(lid)
            if not overflowed[0]:
                overflowed[0] = True
                await asyncio.sleep(0)
                # Append a new event while queue is full (maxlen=200), evicting local_id=1 at head.
                pub.queue_closed(_make_closed(local_id=201))
            return SimpleNamespace(seq=len(published_ids))

    class FakeNC:
        is_connected = True

        def jetstream(self) -> FakeJS:
            return FakeJS()

        async def close(self) -> None:
            return None

    pub._nc = FakeNC()  # type: ignore[assignment]
    pub._js = FakeJS()  # type: ignore[assignment]

    for lid in range(1, 201):
        pub.queue_closed(_make_closed(local_id=lid))
    assert pub.pending_critical_count == 200

    asyncio.run(pub.flush_updates())

    assert pub.pending_critical_count == 0
    assert published_ids == list(range(1, 202))


def test_publisher_flush_updates_short_circuits_on_timeout_and_preserves_critical_queue() -> None:
    publish_calls: list[str] = []

    class SlowJS:
        async def publish(self, subject: str, payload: bytes):
            publish_calls.append(subject)
            await asyncio.sleep(0.2)
            return SimpleNamespace(seq=len(publish_calls))

    class ConnectedNC:
        is_connected = True

        def jetstream(self) -> SlowJS:
            return SlowJS()

        async def close(self) -> None:
            return None

    pub = EdgeNATSPublisher(publish_timeout_sec=0.02)
    pub._nc = ConnectedNC()  # type: ignore[assignment]
    pub._js = SlowJS()  # type: ignore[assignment]

    pub.stage_update(_make_update(cam_id="cam_01", local_ids=(1,)))
    pub.stage_update(_make_update(cam_id="cam_02", local_ids=(2,)))
    pub.queue_closed(_make_closed(cam_id="cam_01", local_id=3))
    pub.queue_heartbeat(
        EdgeHeartbeatEvent(
            edge_node_id="edge-01", cam_ids=["cam_01", "cam_02"], ts_ms=1000, fps=15.0, vram_mb=10.0
        )
    )

    asyncio.run(pub.flush_updates())
    # Must stop after the very first timeout without hitting cam_02, critical queue, or heartbeat
    assert len(publish_calls) == 1
    assert pub.pending_critical_count == 1
    assert pub._pending_heartbeat is not None


def test_publisher_allow_reconnect_false_and_closed_cb_recovery(monkeypatch) -> None:
    from common import nats_utils

    monkeypatch.setattr(nats_utils, "RECONNECT_RETRY_SEC", 0.01)

    connect_calls: list[dict[str, object]] = []
    stream_creates: list[str] = []
    reconnected = asyncio.Event()

    class FakeJS:
        def __init__(self, idx: int) -> None:
            self._idx = idx
            self._exists = False

        async def stream_info(self, name: str):
            if not self._exists:
                raise js_errors.NotFoundError()
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def add_stream(self, config=None):
            self._exists = True
            stream_creates.append(f"{self._idx}:{config.name}")
            if self._idx >= 2:
                reconnected.set()
            return SimpleNamespace(config=config)

    class FakeNC:
        def __init__(self, idx: int, cbs: dict[str, object]) -> None:
            self.is_connected = True
            self._cbs = cbs
            self._js = FakeJS(idx)

        def jetstream(self) -> FakeJS:
            return self._js

        async def close(self) -> None:
            self.is_connected = False

    ncs: list[FakeNC] = []

    async def fake_connect(**kwargs):
        connect_calls.append(kwargs)
        idx = len(connect_calls)
        if idx == 2:
            raise OSError("nats restarting")
        nc = FakeNC(idx, kwargs)
        ncs.append(nc)
        return nc

    monkeypatch.setattr("edge.publisher.nats.connect", fake_connect)
    pub = EdgeNATSPublisher(stream_name="MTMC_REC", subject_prefix="mtmc_rec")

    async def exercise() -> None:
        await pub.connect()
        try:
            assert pub.is_connected is True
            assert connect_calls[0]["allow_reconnect"] is False
            assert connect_calls[0]["connect_timeout"] == pytest.approx(2.0)

            ncs[0].is_connected = False
            closed_cb = ncs[0]._cbs["closed_cb"]
            await closed_cb()  # type: ignore[misc]
            await closed_cb()  # type: ignore[misc]  # duplicate closed_cb must not spawn two tasks
            await asyncio.wait_for(reconnected.wait(), timeout=2.0)
            assert pub.is_connected is True
            assert any(item.startswith("3:") for item in stream_creates)
        finally:
            await pub.close()

    asyncio.run(exercise())
    assert pub.is_connected is False


def test_edge_worker_start_cancellation_cleans_up_and_stop_cancellation_completes_teardown(
    monkeypatch,
) -> None:
    events: list[str] = []

    class CancellingDetector(BaseDetector):
        def __init__(self) -> None:
            self.entered = threading.Event()

        def warmup(self) -> None:
            self.entered.set()
            events.append("warmup_called")
            time.sleep(0.05)

        def predict_batch(self, frames):
            return [empty_detection() for _ in frames]

    class TrackingSource(FrameSource):
        def __init__(self, cam_id: str) -> None:
            self.cam_id = cam_id

        def open(self) -> None:
            events.append(f"open:{self.cam_id}")

        def read(self) -> FramePacket | None:
            return None

        def close(self) -> None:
            events.append(f"close:{self.cam_id}")

    det = CancellingDetector()
    worker = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=det,
        source_factory=lambda cid, _u, _t, _l: TrackingSource(cid),
        metrics_port=0,
    )

    async def cancel_during_start() -> None:
        task = asyncio.create_task(worker.start())
        while not det.entered.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_during_start())
    assert worker._metrics_server is None
    assert worker._gpu_executor is None
    assert "close:cam_01" in events

    # Now verify stop() cleans up gpu_executor, publisher, and metrics_server even if flush raises CancelledError
    async def cancel_during_stop() -> None:
        class QuickDet(BaseDetector):
            def warmup(self) -> None:
                return None

            def predict_batch(self, frames):
                return [empty_detection() for _ in frames]

        w2 = EdgeWorker(
            cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            detector=QuickDet(),
            source_factory=lambda cid, _u, _t, _l: TrackingSource(cid),
            metrics_port=0,
        )

        async def noop_connect(**kwargs):
            return SimpleNamespace(
                is_connected=True,
                jetstream=lambda: SimpleNamespace(
                    stream_info=lambda n: None,
                    publish=lambda s, p: None,
                ),
                close=lambda: asyncio.sleep(0),
            )

        monkeypatch.setattr("edge.publisher.nats.connect", noop_connect)

        async def fake_stream_info(name: str):
            return SimpleNamespace(config=SimpleNamespace(name=name))

        class CancelFlushTracker(BaseTracker):
            def update(self, detections, frame_id, ts_ms):
                return [], []

            def flush_closed(self):
                raise asyncio.CancelledError()

            def reset(self) -> None:
                return None

        w2._trackers["cam_01"] = CancelFlushTracker()

        async def fake_connect() -> None:
            return None

        close_called: list[str] = []

        async def fake_close() -> None:
            close_called.append("closed")

        monkeypatch.setattr(w2._publisher, "connect", fake_connect)
        monkeypatch.setattr(w2._publisher, "close", fake_close)
        await w2.start()
        with pytest.raises(asyncio.CancelledError):
            await w2.stop()
        assert w2._gpu_executor is None
        assert w2._metrics_server is None
        assert w2._started is False
        assert close_called == ["closed"]

    asyncio.run(cancel_during_stop())


def test_edge_worker_validation_source_isolation_tick_gating_and_cli_ultralytics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError):
        EdgeWorker(
            cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            detector=ColorBoxDetector(),
            target_fps=0.0,
            metrics_port=None,
        )
    with pytest.raises(ValueError):
        EdgeWorker(
            cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            detector=ColorBoxDetector(),
            publish_hz=-5.0,
            metrics_port=None,
        )

    # Per-camera source error logs CV_INGEST_001 without killing other cameras
    read_calls: dict[str, int] = {"cam_bad": 0, "cam_good": 0}

    class BadSource(FrameSource):
        def open(self) -> None:
            return None

        def read(self) -> FramePacket | None:
            read_calls["cam_bad"] += 1
            raise RuntimeError("boom on cam_bad")

        def close(self) -> None:
            return None

    class GoodSource(FrameSource):
        def open(self) -> None:
            return None

        def read(self) -> FramePacket | None:
            read_calls["cam_good"] += 1
            if read_calls["cam_good"] == 1:
                return FramePacket(
                    cam_id="cam_good",
                    frame_id=1,
                    ts_ms=0,
                    fps=10.0,
                    image_bgr=np.zeros((32, 32, 3), dtype=np.uint8),
                )
            return None

        def close(self) -> None:
            return None

    buf = io.StringIO()
    log = get_logger("edge.worker", stream=buf)
    published: list[tuple[str, bytes]] = []

    async def fake_connect(**kwargs):
        class JS:
            async def stream_info(self, name: str):
                return SimpleNamespace(config=SimpleNamespace(name=name))

            async def publish(self, subject: str, payload: bytes):
                published.append((subject, payload))
                return SimpleNamespace(seq=len(published))

        class NC:
            is_connected = True

            def jetstream(self) -> JS:
                return JS()

            async def close(self) -> None:
                return None

        return NC()

    monkeypatch.setattr("edge.publisher.nats.connect", fake_connect)

    w = EdgeWorker(
        cameras=[
            {"cam_id": "cam_bad", "rtsp_url": "rtsp://unused/1"},
            {"cam_id": "cam_good", "rtsp_url": "rtsp://unused/2"},
        ],
        detector=ColorBoxDetector(),
        source_factory=lambda cid, _u, _t, _l: BadSource() if cid == "cam_bad" else GoodSource(),
        target_fps=10.0,
        publish_hz=100.0,  # fast flush wakes loop before next_tick; frame reads must remain gated on next_tick
        metrics_port=None,
        logger=log,
    )

    async def run_short() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(w.run(stop_event=stop))
        try:
            await asyncio.sleep(0.15)
        finally:
            stop.set()
            await task

    asyncio.run(run_short())
    assert "CV_INGEST_001" in buf.getvalue()
    assert read_calls["cam_good"] <= 4  # gated at ~10 Hz, NOT 100 Hz publish_hz!

    # CLI --detector ultralytics honors YAML config (conf_thres fallback too)
    cfg_path = tmp_path / "edge.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "edge_node_id": "edge-cli",
                "worker": {"metrics_port": 9234},
                "detector": {
                    "type": "color_box",
                    "model_path": "models/custom.pt",
                    "imgsz": 960,
                    "conf_thres": 0.22,
                    "iou": 0.55,
                    "max_det": 120,
                    "agnostic_nms": False,
                    "device": "cpu",
                    "use_half": False,
                },
                "cameras": [{"cam_id": "cam_01", "rtsp_url": "rtsp://127.0.0.1/1"}],
            }
        ),
        encoding="utf-8",
    )

    captured_init: dict[str, object] = {}

    class FakeUltralytics(BaseDetector):
        def __init__(self, **kwargs: object) -> None:
            captured_init.update(kwargs)

        def warmup(self) -> None:
            return None

        def predict_batch(self, frames):
            return []

    monkeypatch.setattr("edge.main.UltralyticsDetector", FakeUltralytics)
    w_cli = EdgeWorker.from_config(cfg_path, detector_type_override="ultralytics")
    assert isinstance(w_cli._detector, FakeUltralytics)
    assert captured_init["model_path"] == "models/custom.pt"
    assert captured_init["imgsz"] == 960
    assert captured_init["conf_floor"] == pytest.approx(0.22)
    assert captured_init["device"] == "cpu"
    assert captured_init["use_half"] is False

    parsed_default = _parse_args(["--config", str(cfg_path)])
    assert parsed_default.metrics_port is None
    with pytest.raises(SystemExit):
        _parse_args(["--metrics-port", "-2"])

    captured_worker_args: dict[str, object] = {}

    async def spy_run(self, stop_event=None):
        captured_worker_args["worker"] = self

    monkeypatch.setattr(EdgeWorker, "run", spy_run)
    captured_init.clear()
    asyncio.run(
        _run_cli(
            _parse_args(
                ["--config", str(cfg_path), "--detector", "ultralytics", "--metrics-port", "-1"]
            )
        )
    )
    assert captured_init["model_path"] == "models/custom.pt"
    assert captured_worker_args["worker"]._metrics_port is None  # type: ignore[union-attr]
