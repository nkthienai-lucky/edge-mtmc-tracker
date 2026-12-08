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
from common.schemas import (
    EdgeHeartbeatEvent,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletUpdateEvent,
)
from edge.detectors.base import BaseDetector, empty_detection
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.ingest import FrameSource
from edge.main import EdgeWorker, _parse_args, _run_cli, read_process_vram_mb
from edge.publisher import EdgeNATSPublisher
from eval.generate_sample_clips import generate_colored_box_clip
from tracking.mtmc.topology import CameraTopology
from tracking.reid.embedder import BaseReIDEmbedder, encode_embedding_f16_b64
from tracking.reid.quality_gate import LazyQualityGate, QualityGateConfig
from tracking.sct.base import BaseTracker
from tracking.sct.factory import create_tracker
from tracking.sct.improved_tracker import ImprovedSCTTracker
from tracking.sct.mod_gate import MOG2MotionGate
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


def test_edge_worker_preserves_3arg_mock_tracker_and_forwards_frame_bgr_for_cmc() -> None:
    # 1. Strict 3-arg BaseTracker test double (requires_frame_bgr=False) runs without TypeError.
    three_arg_calls: list[tuple[int, int]] = []

    class StrictThreeArgTracker(BaseTracker):
        def update(self, detections: Detection, frame_id: int, ts_ms: int):
            three_arg_calls.append((frame_id, ts_ms))
            return [], []

        def flush_closed(self):
            return []

        def reset(self) -> None:
            return None

    class SpyDetector(BaseDetector):
        def warmup(self) -> None:
            return None

        def predict_batch(self, frames):
            return [empty_detection() for _ in frames]

    worker_3arg = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=SpyDetector(),
        tracker_factory=lambda _fps: StrictThreeArgTracker(),
        metrics_port=None,
    )
    frame_3arg = np.zeros((32, 32, 3), dtype=np.uint8)
    outputs_3arg = worker_3arg._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=1, ts_ms=100, fps=15.0, image_bgr=frame_3arg)]
    )
    assert len(outputs_3arg) == 1
    assert three_arg_calls == [(1, 100 + worker_3arg._mono_to_epoch_ms)]
    assert worker_3arg._last_motion_active is True

    # 2. Tracker with requires_frame_bgr=True receives frame_bgr and emits rate-limited CV_TRACK_003.
    received_frames: list[np.ndarray | None] = []
    reason_queue: list[str | None] = [
        "insufficient_features",
        "insufficient_features",
        "insufficient_inliers",
        None,
    ]

    class SpyCMCTracker(BaseTracker):
        def __init__(self) -> None:
            self._reason: str | None = None

        @property
        def requires_frame_bgr(self) -> bool:
            return True

        @property
        def last_cmc_fallback_reason(self) -> str | None:
            return self._reason

        def update(
            self,
            detections: Detection,
            frame_id: int,
            ts_ms: int,
            *,
            frame_bgr: np.ndarray | None = None,
            warp_matrix: np.ndarray | None = None,
        ):
            received_frames.append(frame_bgr)
            self._reason = reason_queue.pop(0) if reason_queue else None
            return [], []

        def flush_closed(self):
            return []

        def reset(self) -> None:
            return None

    now_sec = [0.0]
    log_buf = io.StringIO()
    logger = get_logger("edge.worker", clock=lambda: now_sec[0], stream=log_buf)
    worker_spy_cmc = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=SpyDetector(),
        tracker_factory=lambda _fps: SpyCMCTracker(),
        logger=logger,
        metrics_port=None,
    )

    f1 = np.full((32, 32, 3), 10, dtype=np.uint8)
    f2 = np.full((32, 32, 3), 20, dtype=np.uint8)
    f3 = np.full((32, 32, 3), 30, dtype=np.uint8)
    f4 = np.full((32, 32, 3), 40, dtype=np.uint8)

    worker_spy_cmc._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=1, ts_ms=100, fps=15.0, image_bgr=f1)]
    )
    now_sec[0] = 1.0  # within 10s rate-limit window -> suppressed
    worker_spy_cmc._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=2, ts_ms=167, fps=15.0, image_bgr=f2)]
    )
    now_sec[0] = 11.0  # past 10s window -> emitted with suppressed_count == 1
    worker_spy_cmc._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=3, ts_ms=233, fps=15.0, image_bgr=f3)]
    )
    now_sec[0] = 12.0  # reason is None -> no log
    worker_spy_cmc._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=4, ts_ms=300, fps=15.0, image_bgr=f4)]
    )

    assert [id(f) for f in received_frames] == [id(f1), id(f2), id(f3), id(f4)]
    assert received_frames[0] is f1
    log_records = [json.loads(line) for line in log_buf.getvalue().strip().splitlines()]
    assert len(log_records) == 2
    assert log_records[0]["level"] == "WARNING"
    assert log_records[0]["error_code"] == ErrorCode.CV_TRACK_003.value
    assert log_records[0]["cam_id"] == "cam_01"
    assert log_records[0]["frame_id"] == 1
    assert log_records[0]["suppressed_count"] == 0
    assert log_records[1]["error_code"] == ErrorCode.CV_TRACK_003.value
    assert log_records[1]["frame_id"] == 3
    assert log_records[1]["suppressed_count"] == 1

    # 3. Real ImprovedSCTTracker(use_cmc=True) emits CV_TRACK_003 on blank frame fallback.
    real_log_buf = io.StringIO()
    real_logger = get_logger("edge.worker", clock=lambda: 0.0, stream=real_log_buf)
    worker_real_cmc = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=SpyDetector(),
        tracker_factory=lambda fps: create_tracker({"type": "improved", "use_cmc": True}, fps=fps),
        logger=real_logger,
        metrics_port=None,
    )
    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    worker_real_cmc._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=1, ts_ms=0, fps=15.0, image_bgr=blank)]
    )
    assert real_log_buf.getvalue() == ""  # frame 1 initializes prev_gray, no fallback
    worker_real_cmc._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=2, ts_ms=67, fps=15.0, image_bgr=blank)]
    )
    assert worker_real_cmc._trackers["cam_01"].last_cmc_fallback_reason == "insufficient_features"
    real_records = [json.loads(line) for line in real_log_buf.getvalue().strip().splitlines()]
    assert len(real_records) == 1
    assert real_records[0]["error_code"] == ErrorCode.CV_TRACK_003.value


def test_edge_worker_mod_gate_keeps_motion_active_false_on_safety_refresh_and_holds_lost_tentative(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Partial batch & full skip batch with index-preserved mapping + Prometheus counter.
    det_batches: list[list[np.ndarray]] = []
    class RecordingDetector(BaseDetector):
        def warmup(self) -> None:
            return None

        def predict_batch(self, frames):
            det_batches.append(list(frames))
            return [
                Detection(
                    xyxy=np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32),
                    conf=np.array([0.9], dtype=np.float32),
                    cls_id=np.array([2], dtype=np.int64),
                )
                for _ in frames
            ]

    tracker_seen_dets: dict[str, list[tuple[int, int]]] = {"cam_01": [], "cam_02": []}

    class RecordingTracker(BaseTracker):
        def __init__(self, cam_id: str) -> None:
            self._cam_id = cam_id

        def update(self, detections: Detection, frame_id: int, ts_ms: int):
            tracker_seen_dets[self._cam_id].append((frame_id, len(detections.xyxy)))
            return [], []

        def flush_closed(self):
            return []

        def reset(self) -> None:
            return None

    gate_responses: dict[str, list[tuple[bool, float]]] = {
        "cam_01": [(False, 0.001), (False, 0.001), (False, 0.001), (True, 0.08)],
        "cam_02": [(True, 0.05), (False, 0.001)],
    }

    class StubGate:
        def __init__(self, cam_id: str) -> None:
            self._cam_id = cam_id
            self.enabled = True
            self.in_warmup = False
            self.motion_ratio_threshold = 0.01

        def should_detect(self, frame_bgr: np.ndarray, *, live_track_count: int) -> tuple[bool, float]:
            return gate_responses[self._cam_id].pop(0)

    cam_order = iter(["cam_01", "cam_02"])
    w_partial = EdgeWorker(
        cameras=[
            {"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"},
            {"cam_id": "cam_02", "rtsp_url": "rtsp://unused/2"},
        ],
        detector=RecordingDetector(),
        tracker_factory=lambda _fps: RecordingTracker(next(cam_order)),
        mod_gate_factory=StubGate,
        metrics_port=None,
    )

    f_c1 = np.full((32, 32, 3), 1, dtype=np.uint8)
    f_c2 = np.full((32, 32, 3), 2, dtype=np.uint8)
    w_partial._process_batch_sync(
        [
            FramePacket(cam_id="cam_01", frame_id=1, ts_ms=100, fps=15.0, image_bgr=f_c1),
            FramePacket(cam_id="cam_02", frame_id=1, ts_ms=100, fps=15.0, image_bgr=f_c2),
        ]
    )
    assert len(det_batches) == 1
    assert len(det_batches[0]) == 1
    assert det_batches[0][0] is f_c2
    assert tracker_seen_dets == {"cam_01": [(1, 0)], "cam_02": [(1, 1)]}
    assert w_partial.registry.get_sample_value(
        "edge_mod_gate_skipped_frames_total", {"cam_id": "cam_01"}
    ) == pytest.approx(1.0)
    assert w_partial.registry.get_sample_value(
        "edge_mod_gate_skipped_frames_total", {"cam_id": "cam_02"}
    ) == pytest.approx(0.0)
    assert w_partial._last_motion_active is True

    # Full skip batch -> predict_batch NOT called at all and _last_motion_active becomes False.
    det_batches.clear()
    w_partial._process_batch_sync(
        [
            FramePacket(cam_id="cam_01", frame_id=2, ts_ms=167, fps=15.0, image_bgr=f_c1),
            FramePacket(cam_id="cam_02", frame_id=2, ts_ms=167, fps=15.0, image_bgr=f_c2),
        ]
    )
    assert det_batches == []
    assert tracker_seen_dets == {"cam_01": [(1, 0), (2, 0)], "cam_02": [(1, 1), (2, 0)]}
    assert w_partial._last_motion_active is False
    assert w_partial.registry.get_sample_value(
        "edge_mod_gate_skipped_frames_total", {"cam_id": "cam_01"}
    ) == pytest.approx(2.0)
    assert w_partial.registry.get_sample_value(
        "edge_mod_gate_skipped_frames_total", {"cam_id": "cam_02"}
    ) == pytest.approx(1.0)

    # Same cam_id twice in one batch (index 0 skipped, index 1 active): index mapping must NOT overwrite by cam_id.
    det_batches.clear()
    f_c1_active = np.full((32, 32, 3), 3, dtype=np.uint8)
    w_partial._process_batch_sync(
        [
            FramePacket(cam_id="cam_01", frame_id=3, ts_ms=233, fps=15.0, image_bgr=f_c1),
            FramePacket(cam_id="cam_01", frame_id=4, ts_ms=300, fps=15.0, image_bgr=f_c1_active),
        ]
    )
    assert len(det_batches) == 1
    assert len(det_batches[0]) == 1
    assert det_batches[0][0] is f_c1_active
    assert tracker_seen_dets["cam_01"] == [(1, 0), (2, 0), (3, 0), (4, 1)]
    assert w_partial._last_motion_active is True

    # 2. Review Focus #2: Safety refresh on static scene keeps EdgeHeartbeatEvent.motion_active == False.
    det_batches.clear()
    static_frame = np.zeros((64, 64, 3), dtype=np.uint8)

    class EmptyDetector(BaseDetector):
        def warmup(self) -> None:
            return None

        def predict_batch(self, frames):
            det_batches.append(list(frames))
            return [empty_detection() for _ in frames]

    def _make_safety_gate(_cid: str) -> MOG2MotionGate:
        return MOG2MotionGate(
            enabled=True,
            warmup_frames=1,
            min_quiet_frames=1,
            max_skip_frames=1,
            motion_ratio_threshold=0.05,
        )

    w_safety = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=EmptyDetector(),
        tracker_factory=lambda fps: create_tracker({"type": "improved", "use_cmc": False}, fps=fps),
        mod_gate_factory=_make_safety_gate,
        metrics_port=None,
    )
    # Frame 1: warmup -> predict_batch runs, motion_active=True
    w_safety._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=1, ts_ms=0, fps=15.0, image_bgr=static_frame)]
    )
    assert len(det_batches) == 1
    assert w_safety._last_motion_active is True

    # Frame 2: quiet -> gate skips (False, 0.0), predict_batch skipped, motion_active=False
    w_safety._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=2, ts_ms=67, fps=15.0, image_bgr=static_frame)]
    )
    assert len(det_batches) == 1
    assert w_safety._last_motion_active is False

    # Frame 3: periodic safety refresh -> predict_batch runs (len==1), motion_active MUST stay False!
    w_safety._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=3, ts_ms=133, fps=15.0, image_bgr=static_frame)]
    )
    assert len(det_batches) == 2
    assert w_safety._mod_gates is not None
    assert w_safety._mod_gates["cam_01"].in_warmup is False
    assert w_safety._last_motion_active is False

    # Verify EdgeWorker.run() heartbeat actually carries motion_active == False after safety refresh.
    published_heartbeats: list[dict[str, object]] = []

    class HeartbeatJS:
        async def stream_info(self, name: str):
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def publish(self, subject: str, payload: bytes):
            data = json.loads(payload.decode("utf-8"))
            if data.get("event_type") == "edge.heartbeat":
                published_heartbeats.append(data)
            return SimpleNamespace(seq=len(published_heartbeats) + 1)

    class HeartbeatNC:
        is_connected = True

        def jetstream(self) -> HeartbeatJS:
            return HeartbeatJS()

        async def close(self) -> None:
            return None

    async def fake_connect_hb(**kwargs):
        return HeartbeatNC()

    monkeypatch.setattr("edge.publisher.nats.connect", fake_connect_hb)

    class StaticSource(FrameSource):
        def __init__(self, cam_id: str) -> None:
            self._cam_id = cam_id
            self._idx = 0

        def open(self) -> None:
            return None

        def read(self) -> FramePacket | None:
            self._idx += 1
            if self._idx <= 4:
                return FramePacket(
                    cam_id=self._cam_id,
                    frame_id=self._idx,
                    ts_ms=self._idx * 67,
                    fps=15.0,
                    image_bgr=static_frame,
                )
            return None

        def close(self) -> None:
            return None

    w_hb = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=EmptyDetector(),
        tracker_factory=lambda fps: create_tracker({"type": "improved", "use_cmc": False}, fps=fps),
        mod_gate_factory=_make_safety_gate,
        source_factory=lambda cid, _u, _t, _l: StaticSource(cid),
        target_fps=40.0,
        publish_hz=40.0,
        heartbeat_interval_sec=0.02,
        metrics_port=None,
    )

    async def run_hb_check() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(w_hb.run(stop_event=stop))
        try:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if any(hb.get("motion_active") is False for hb in published_heartbeats):
                    break
                await asyncio.sleep(0.01)
            else:
                raise AssertionError(
                    f"Expected EdgeHeartbeatEvent with motion_active=False, got {published_heartbeats}"
                )
        finally:
            stop.set()
            await task

    asyncio.run(run_hb_check())
    assert any(hb["motion_active"] is False for hb in published_heartbeats)

    # 3. Active TENTATIVE or LOST track passes live_track_count > 0 so gate stays open & motion_active=True.
    live_counts_seen: list[int] = []

    class SpyMOG2Gate(MOG2MotionGate):
        def should_detect(self, frame_bgr: np.ndarray, *, live_track_count: int) -> tuple[bool, float]:
            live_counts_seen.append(live_track_count)
            return super().should_detect(frame_bgr, live_track_count=live_track_count)

    car_det = Detection(
        xyxy=np.array([[20.0, 20.0, 50.0, 50.0]], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
        cls_id=np.array([2], dtype=np.int64),
    )
    scripted_dets: list[Detection] = [
        empty_detection(),  # f1 warmup (f2 skips!)
        car_det,            # f3 safety refresh -> spawns TENTATIVE (pending=1, alive=0)
        car_det,            # f4 TENTATIVE hit 2 (pending=1, alive=0)
        car_det,            # f5 TENTATIVE hit 3 -> confirms TRACKED (pending=0, alive=1)
        empty_detection(),  # f6 TRACKED miss -> LOST (pending=0, alive=1, time_since_update=1)
        empty_detection(),  # f7 LOST (time_since_update=2)
        empty_detection(),  # f8 LOST (time_since_update=3)
        empty_detection(),  # f9 LOST (time_since_update=4 > 3 -> expired, alive=0)
    ]

    class ScriptedDetector(BaseDetector):
        def warmup(self) -> None:
            return None

        def predict_batch(self, frames):
            assert len(frames) == 1
            return [scripted_dets.pop(0) if scripted_dets else empty_detection()]

    w_tracks = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=ScriptedDetector(),
        tracker_factory=lambda fps: create_tracker(
            {
                "type": "improved",
                "use_cmc": False,
                "minimum_consecutive_frames": 3,
                "lost_track_buffer": 3,
            },
            fps=fps,
        ),
        mod_gate_factory=lambda _cid: SpyMOG2Gate(
            enabled=True,
            warmup_frames=1,
            min_quiet_frames=1,
            max_skip_frames=1,
            motion_ratio_threshold=0.05,
        ),
        metrics_port=None,
    )

    for fid in range(1, 9):
        w_tracks._process_batch_sync(
            [
                FramePacket(
                    cam_id="cam_01",
                    frame_id=fid,
                    ts_ms=fid * 67,
                    fps=15.0,
                    image_bgr=static_frame,
                )
            ]
        )

    # f1(warmup)=0, f2(skip)=0, f3(safety refresh->TENTATIVE)=0, f4..f5(TENTATIVE)=1, f6(TRACKED->LOST)=1, f7..f8(LOST)=1
    assert live_counts_seen == [0, 0, 0, 1, 1, 1, 1, 1]
    # Only f2 (pre-track) was skipped; TENTATIVE (f4-f5) and LOST (f7-f8) kept gate open.
    assert w_tracks.registry.get_sample_value(
        "edge_mod_gate_skipped_frames_total", {"cam_id": "cam_01"}
    ) == pytest.approx(1.0)
    assert w_tracks._last_motion_active is True

    # f9 expires LOST track; f10 now skips and transitions _last_motion_active to False.
    for fid in (9, 10):
        w_tracks._process_batch_sync(
            [
                FramePacket(
                    cam_id="cam_01",
                    frame_id=fid,
                    ts_ms=fid * 67,
                    fps=15.0,
                    image_bgr=static_frame,
                )
            ]
        )
    assert w_tracks._trackers["cam_01"].alive_track_count == 0
    assert w_tracks._trackers["cam_01"].pending_track_count == 0
    assert w_tracks.registry.get_sample_value(
        "edge_mod_gate_skipped_frames_total", {"cam_id": "cam_01"}
    ) == pytest.approx(2.0)
    assert w_tracks._last_motion_active is False

    # 4. EdgeWorker.from_config() parses top-level mod_gate: and tracker: via create_tracker().
    cfg_path = tmp_path / "edge_m2.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "edge_node_id": "edge-m2",
                "worker": {"target_fps": 15.0, "metrics_port": None},
                "detector": {"type": "color_box"},
                "tracker": {
                    "type": "improved",
                    "buffer_seconds": 2.0,
                    "use_cmc": False,
                    "cbiou_beta1": 0.50,
                    "cbiou_beta2": 0.85,
                },
                "mod_gate": {
                    "enabled": True,
                    "warmup_frames": 2,
                    "min_quiet_frames": 1,
                    "max_skip_frames": 4,
                    "motion_ratio_threshold": 0.01,
                },
                "cameras": [
                    {"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"},
                    {"cam_id": "cam_02", "rtsp_url": "rtsp://unused/2"},
                ],
            }
        ),
        encoding="utf-8",
    )
    w_cfg = EdgeWorker.from_config(cfg_path)
    assert isinstance(w_cfg._trackers["cam_01"], ImprovedSCTTracker)
    assert w_cfg._trackers["cam_01"].frame_rate == pytest.approx(15.0)
    assert w_cfg._trackers["cam_01"].lost_track_buffer == 30
    assert w_cfg._mod_gates is not None
    assert isinstance(w_cfg._mod_gates["cam_01"], MOG2MotionGate)
    assert w_cfg._mod_gates["cam_01"] is not w_cfg._mod_gates["cam_02"]
    assert w_cfg._mod_gates["cam_01"].enabled is True
    assert w_cfg._mod_gates["cam_01"].motion_ratio_threshold == pytest.approx(0.01)


def test_edge_worker_rejects_cmc_with_mod_gate_and_mismatched_frame_rate(tmp_path: Path) -> None:
    # 1. Conflict check in EdgeWorker.__init__()
    with pytest.raises(ValueError, match="mod_gate"):
        EdgeWorker(
            cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            detector=ColorBoxDetector(),
            tracker_factory=lambda fps: create_tracker({"type": "improved", "use_cmc": True}, fps=fps),
            mod_gate_factory=lambda _cid: MOG2MotionGate(enabled=True),
            metrics_port=None,
        )

    # Gate double without .enabled defaults to enabled=True -> must also reject
    with pytest.raises(ValueError, match="mod_gate"):
        EdgeWorker(
            cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            detector=ColorBoxDetector(),
            tracker_factory=lambda fps: create_tracker({"type": "improved", "use_cmc": True}, fps=fps),
            mod_gate_factory=lambda _cid: SimpleNamespace(should_detect=lambda *a, **kw: (True, 1.0)),  # type: ignore[arg-type]
            metrics_port=None,
        )

    # mod_gate.enabled=False with use_cmc=True is allowed in __init__()
    w_ok_init = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=ColorBoxDetector(),
        tracker_factory=lambda fps: create_tracker({"type": "improved", "use_cmc": True}, fps=fps),
        mod_gate_factory=lambda _cid: MOG2MotionGate(enabled=False),
        metrics_port=None,
    )
    assert w_ok_init._trackers["cam_01"].requires_frame_bgr is True

    # 2. Conflict check in EdgeWorker.from_config()
    conflict_cfg = tmp_path / "conflict.yaml"
    conflict_cfg.write_text(
        yaml.safe_dump(
            {
                "worker": {"target_fps": 15.0, "metrics_port": None},
                "detector": {"type": "color_box"},
                "tracker": {"type": "improved", "use_cmc": True},
                "mod_gate": {"enabled": True},
                "cameras": [{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mod_gate"):
        EdgeWorker.from_config(conflict_cfg)

    # mod_gate.enabled=False with use_cmc=True in YAML must succeed cleanly
    disabled_gate_cfg = tmp_path / "disabled_gate_cmc.yaml"
    disabled_gate_cfg.write_text(
        yaml.safe_dump(
            {
                "worker": {"target_fps": 15.0, "metrics_port": None},
                "detector": {"type": "color_box"},
                "tracker": {"type": "improved", "use_cmc": True},
                "mod_gate": {"enabled": False},
                "cameras": [{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            }
        ),
        encoding="utf-8",
    )
    w_ok_cfg = EdgeWorker.from_config(disabled_gate_cfg)
    assert w_ok_cfg._trackers["cam_01"].requires_frame_bgr is True

    # 3. Mismatched tracker.frame_rate vs worker.target_fps in EdgeWorker.from_config()
    for trk_type in ("improved", "bytetrack"):
        mismatch_cfg = tmp_path / f"mismatch_{trk_type}.yaml"
        mismatch_cfg.write_text(
            yaml.safe_dump(
                {
                    "worker": {"target_fps": 15.0, "metrics_port": None},
                    "detector": {"type": "color_box"},
                    "tracker": {"type": trk_type, "frame_rate": 30.0},
                    "cameras": [{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="frame_rate"):
            EdgeWorker.from_config(mismatch_cfg)

    matched_cfg = tmp_path / "matched_fps.yaml"
    matched_cfg.write_text(
        yaml.safe_dump(
            {
                "worker": {"target_fps": 15.0, "metrics_port": None},
                "detector": {"type": "color_box"},
                "tracker": {"type": "improved", "frame_rate": 15.0},
                "cameras": [{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            }
        ),
        encoding="utf-8",
    )
    w_matched = EdgeWorker.from_config(matched_cfg)
    assert w_matched._trackers["cam_01"].frame_rate == pytest.approx(15.0)


def test_edge_worker_rejects_duplicate_cam_ids_and_boolean_numeric_params(tmp_path: Path) -> None:
    # 1. Duplicate cam_id rejected in __init__ and from_config.
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        EdgeWorker(
            cameras=[
                {"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"},
                {"cam_id": "cam_01", "rtsp_url": "rtsp://unused/2"},
            ],
            detector=ColorBoxDetector(),
            metrics_port=None,
        )

    dup_cfg = tmp_path / "dup_cams.yaml"
    dup_cfg.write_text(
        yaml.safe_dump(
            {
                "worker": {"target_fps": 15.0, "metrics_port": None},
                "detector": {"type": "color_box"},
                "cameras": [
                    {"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"},
                    {"cam_id": "cam_01", "rtsp_url": "rtsp://unused/2"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        EdgeWorker.from_config(dup_cfg)

    # 2. bool rejected on target_fps, publish_hz, heartbeat_interval_sec, metrics_port in __init__.
    cams = [{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}]
    for field, bad_bool in (
        ("target_fps", True),
        ("target_fps", False),
        ("publish_hz", True),
        ("heartbeat_interval_sec", True),
        ("metrics_port", True),
        ("metrics_port", False),
    ):
        kwargs: dict[str, object] = {
            "cameras": cams,
            "detector": ColorBoxDetector(),
            "metrics_port": None,
            field: bad_bool,
        }
        with pytest.raises(TypeError):
            EdgeWorker(**kwargs)  # type: ignore[arg-type]

    # 3. YAML bool / bad-type numeric worker fields rejected in from_config() before float()/int() cast.
    for worker_patch in (
        {"target_fps": True, "metrics_port": None},
        {"publish_hz": False, "metrics_port": None},
        {"heartbeat_interval_sec": True, "metrics_port": None},
        {"target_fps": 15.0, "metrics_port": True},
        {"target_fps": 15.0, "metrics_port": False},
        {"target_fps": 15.0, "metrics_port": 9101.5},
    ):
        bad_worker_cfg = tmp_path / "bad_worker.yaml"
        bad_worker_cfg.write_text(
            yaml.safe_dump(
                {
                    "worker": worker_patch,
                    "detector": {"type": "color_box"},
                    "cameras": cams,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(TypeError):
            EdgeWorker.from_config(bad_worker_cfg)


def test_publisher_queue_keyframe_shares_fifo_critical_queue_before_closed() -> None:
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

    pub = EdgeNATSPublisher(stream_name="MTMC_KF", subject_prefix="mtmc_kf")
    pub._nc = FakeNC()  # type: ignore[assignment]
    pub._js = FakeJS()  # type: ignore[assignment]

    vec = np.ones((512,), dtype=np.float32)
    b64 = encode_embedding_f16_b64(vec, expected_dim=512)
    kf = TrackletKeyframeEvent(
        cam_id="cam_01",
        local_id=5,
        cls_name="car",
        frame_id=10,
        ts_ms=2000,
        trigger_reason="TRACK_BIRTH",
        quality_score=0.88,
        occlusion_iou=0.0,
        world_xy=[3.5, 4.5],
        emb_b64=b64,
    )
    pub.queue_keyframe(kf)
    pub.queue_closed(_make_closed(cam_id="cam_01", local_id=5, end_ts_ms=2500))
    assert pub.pending_critical_count == 2

    asyncio.run(pub.flush_updates())
    assert pub.pending_critical_count == 0
    assert [subj for subj, _ in published] == ["mtmc_kf.keyframes", "mtmc_kf.lifecycle"]
    assert published[0][1]["event_type"] == "tracklet.keyframe"
    assert published[0][1]["local_id"] == 5
    assert published[1][1]["event_type"] == "tracklet.closed"
    assert published[1][1]["local_id"] == 5


def test_edge_worker_batched_reid_single_cuda_thread_metrics_collapse_and_homography(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread_ids: list[tuple[str, int]] = []
    batch_sizes: list[int] = []

    class ThreadSpyDetector(BaseDetector):
        def warmup(self) -> None:
            thread_ids.append(("det_warmup", threading.get_ident()))

        def predict_batch(self, frames):
            thread_ids.append(("det_predict", threading.get_ident()))
            return [empty_detection() for _ in frames]

    class SpyEmbedder(BaseReIDEmbedder):
        def __init__(self) -> None:
            self.mode = "distinct"

        @property
        def embedding_dim(self) -> int:
            return 512

        @property
        def input_size_hw(self) -> tuple[int, int]:
            return (128, 128)

        def warmup(self) -> None:
            thread_ids.append(("reid_warmup", threading.get_ident()))

        def extract_batch(self, crops_bgr):
            thread_ids.append(("reid_extract", threading.get_ident()))
            batch_sizes.append(len(crops_bgr))
            out = np.zeros((len(crops_bgr), 512), dtype=np.float32)
            for idx in range(len(crops_bgr)):
                if self.mode == "collapse":
                    # Identical embeddings across >=4 distinct tracks -> trigger collapse
                    out[idx, 0] = 1.0
                else:
                    out[idx, idx % 512] = 1.0
            return out

    # Scripted per-camera track states:
    # Frame 1: cam_01 has 2 tracks (valid foot, OOB foot), cam_02 has 2 tracks -> 4 distinct tracks in 1 batch!
    # Frame 2: cam_01 tracks continue (lazy gate skips quality_refresh since unchanged & <2000ms)
    frame_tracks: dict[str, list[tuple[list[TrackState], list[ClosedTrackEvent]]]] = {
        "cam_01": [
            (
                [
                    TrackState(
                        local_id=1,
                        bbox_xywh=(10.0, 10.0, 60.0, 80.0),
                        foot_xy=(40.0, 90.0),  # valid in cam_01 homography
                        conf=0.95,
                        cls_id=2,
                        cls_name="car",
                    ),
                    TrackState(
                        local_id=2,
                        bbox_xywh=(100.0, 10.0, 60.0, 80.0),
                        foot_xy=(130.0, 0.0),  # triggers OOB guard via max_world_dist_m
                        conf=0.95,
                        cls_id=2,
                        cls_name="car",
                    ),
                ],
                [],
            ),
            (
                [
                    TrackState(
                        local_id=1,
                        bbox_xywh=(10.0, 10.0, 60.0, 80.0),
                        foot_xy=(40.0, 90.0),
                        conf=0.95,
                        cls_id=2,
                        cls_name="car",
                    ),
                ],
                [ClosedTrackEvent(local_id=2, start_ts_ms=100, end_ts_ms=100, total_frames=1)],
            ),
        ],
        "cam_02": [
            (
                [
                    TrackState(
                        local_id=10,
                        bbox_xywh=(20.0, 20.0, 60.0, 80.0),
                        foot_xy=(50.0, 100.0),
                        conf=0.95,
                        cls_id=2,
                        cls_name="car",
                    ),
                    TrackState(
                        local_id=11,
                        bbox_xywh=(120.0, 20.0, 60.0, 80.0),
                        foot_xy=(150.0, 100.0),
                        conf=0.95,
                        cls_id=2,
                        cls_name="car",
                    ),
                ],
                [],
            ),
            ([], []),
        ],
    }

    class ScriptedTracker(BaseTracker):
        def __init__(self, cam_id: str) -> None:
            self._cam_id = cam_id

        def update(self, detections: Detection, frame_id: int, ts_ms: int):
            thread_ids.append(("trk_update", threading.get_ident()))
            return frame_tracks[self._cam_id].pop(0)

        def flush_closed(self):
            thread_ids.append(("trk_flush", threading.get_ident()))
            return []

        def reset(self) -> None:
            return None

    # cam_01 has homography with max_world_dist_m=100; point (130, 0) -> (1300, 0) -> OOB -> None!
    # cam_02 has NO homography -> coord_space="pixel"
    topo = CameraTopology.from_dict(
        {
            "cameras": {
                "cam_01": {
                    "homography_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "cam_origin_xyz": [0.0, 0.0, 5.0],
                    "max_world_dist_m": 120.0,
                },
                "cam_02": {},
            }
        }
    )

    published: list[tuple[str, dict[str, object]]] = []
    frame1_flushed = threading.Event()

    class FakeJS:
        async def stream_info(self, name: str):
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def publish(self, subject: str, payload: bytes):
            data = json.loads(payload.decode("utf-8"))
            published.append((subject, data))
            if subject == "mtmc.updates" and data.get("cam_id") == "cam_01" and data.get("frame_id") == 1:
                frame1_flushed.set()
            return SimpleNamespace(seq=len(published))

    class FakeNC:
        is_connected = True

        def jetstream(self) -> FakeJS:
            return FakeJS()

        async def close(self) -> None:
            return None

    async def fake_connect(**kwargs):
        return FakeNC()

    monkeypatch.setattr("edge.publisher.nats.connect", fake_connect)

    log_buf = io.StringIO()
    logger = get_logger("edge.worker", clock=lambda: 0.0, stream=log_buf)
    embedder = SpyEmbedder()
    embedder.mode = "collapse"  # test collapse detection on batch of 4 distinct tracks

    class ScriptedSource(FrameSource):
        def __init__(self, cam_id: str) -> None:
            self.cam_id = cam_id
            self._fid = 0

        def open(self) -> None:
            return None

        def read(self) -> FramePacket | None:
            if self._fid == 1 and not frame1_flushed.is_set():
                return None
            self._fid += 1
            if self._fid <= 2:
                return FramePacket(
                    cam_id=self.cam_id,
                    frame_id=self._fid,
                    ts_ms=self._fid * 100,
                    fps=10.0,
                    image_bgr=np.full((240, 320, 3), 120, dtype=np.uint8),
                )
            return None

        def close(self) -> None:
            return None

    cam_iter = iter(["cam_01", "cam_02"])
    worker = EdgeWorker(
        cameras=[
            {"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"},
            {"cam_id": "cam_02", "rtsp_url": "rtsp://unused/2"},
        ],
        detector=ThreadSpyDetector(),
        tracker_factory=lambda _fps: ScriptedTracker(next(cam_iter)),
        source_factory=lambda cid, _u, _t, _l: ScriptedSource(cid),
        reid_embedder=embedder,
        lazy_gate_factory=lambda _cid: LazyQualityGate(QualityGateConfig(min_quality=0.45)),
        topology=topo,
        metrics_port=None,
        target_fps=40.0,
        publish_hz=120.0,
        logger=logger,
    )

    main_tid = threading.get_ident()

    async def run_worker() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(worker.run(stop_event=stop))
        try:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if any(
                    subj == "mtmc.lifecycle" and data.get("event_type") == "tracklet.closed"
                    for subj, data in published
                ):
                    break
                await asyncio.sleep(0.01)
        finally:
            stop.set()
            await task

    asyncio.run(run_worker())

    # Single CUDA thread used for detector + reid + tracker
    gpu_tids = {tid for _, tid in thread_ids}
    assert len(gpu_tids) == 1
    assert main_tid not in gpu_tids
    assert "reid_warmup" in {op for op, _ in thread_ids}
    assert "reid_extract" in {op for op, _ in thread_ids}

    # Frame 1 batched all 4 tracks across cam_01 + cam_02 in ONE extract_batch() call
    assert batch_sizes == [4]

    # Metrics assertions on isolated worker.registry
    assert worker.registry.get_sample_value(
        "edge_reid_forward_passes_total", {"cam_id": "cam_01"}
    ) == pytest.approx(2.0)
    assert worker.registry.get_sample_value(
        "edge_reid_forward_passes_total", {"cam_id": "cam_02"}
    ) == pytest.approx(2.0)
    # Frame 2 cam_01 track 1 was skipped by LazyQualityGate
    assert worker.registry.get_sample_value(
        "edge_reid_skipped_total", {"cam_id": "cam_01"}
    ) == pytest.approx(1.0)
    assert worker.registry.get_sample_value(
        "edge_reid_collapse_warnings_total"
    ) == pytest.approx(1.0)
    assert worker.registry.get_sample_value(
        "edge_homography_out_of_bounds_total", {"cam_id": "cam_01"}
    ) == pytest.approx(1.0)

    # Check emitted updates & keyframes & closed keyframes_sent
    updates = [d for s, d in published if s == "mtmc.updates"]
    c1_updates = [u for u in updates if u["cam_id"] == "cam_01"]
    c2_updates = [u for u in updates if u["cam_id"] == "cam_02"]
    assert all(u["coord_space"] == "world" for u in c1_updates)
    assert all(u["coord_space"] == "pixel" for u in c2_updates)
    c1_f1_objs = {o["local_id"]: o for o in c1_updates[0]["objects"]}  # type: ignore[index]
    assert c1_f1_objs[1]["world_xy"] == pytest.approx([40.0, 90.0])
    assert c1_f1_objs[2]["world_xy"] is None  # OOB

    kfs = [d for s, d in published if s == "mtmc.keyframes"]
    assert len(kfs) == 4
    kf_by_key = {(k["cam_id"], k["local_id"]): k for k in kfs}
    assert kf_by_key[("cam_01", 1)]["world_xy"] == pytest.approx([40.0, 90.0])
    assert kf_by_key[("cam_01", 2)]["world_xy"] is None
    assert kf_by_key[("cam_02", 10)]["world_xy"] is None

    closed_evs = [
        d for s, d in published if s == "mtmc.lifecycle" and d.get("event_type") == "tracklet.closed"
    ]
    assert len(closed_evs) == 1
    assert closed_evs[0]["local_id"] == 2
    assert closed_evs[0]["keyframes_sent"] == 1
    assert ErrorCode.CV_MTMC_001.value in log_buf.getvalue()


def test_edge_worker_invalid_embedding_does_not_commit_and_stop_flushes_fallback_before_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Invalid embedding (NaN / zero-norm) must NOT call commit_keyframe() or increment keyframes_sent.
    class BadEmbedder(BaseReIDEmbedder):
        @property
        def embedding_dim(self) -> int:
            return 512

        @property
        def input_size_hw(self) -> tuple[int, int]:
            return (64, 64)

        def warmup(self) -> None:
            return None

        def extract_batch(self, crops_bgr):
            # Row 0 is NaN -> CV_MTMC_001
            out = np.full((len(crops_bgr), 512), np.nan, dtype=np.float32)
            return out

    class SingleTrackTracker(BaseTracker):
        def __init__(self) -> None:
            self._step = 0

        def update(self, detections: Detection, frame_id: int, ts_ms: int):
            self._step += 1
            if self._step == 1:
                return [
                    TrackState(
                        local_id=7,
                        bbox_xywh=(10.0, 10.0, 80.0, 80.0),
                        foot_xy=(50.0, 90.0),
                        conf=0.95,
                        cls_id=2,
                        cls_name="car",
                    )
                ], []
            return [], [ClosedTrackEvent(local_id=7, start_ts_ms=100, end_ts_ms=100, total_frames=1)]

        def flush_closed(self):
            return []

        def reset(self) -> None:
            return None

    log_buf = io.StringIO()
    w_bad = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=ColorBoxDetector(),
        tracker_factory=lambda _fps: SingleTrackTracker(),
        reid_embedder=BadEmbedder(),
        lazy_gate_factory=lambda _cid: LazyQualityGate(QualityGateConfig(min_quality=0.45)),
        metrics_port=None,
        logger=get_logger("edge.worker", clock=lambda: 0.0, stream=log_buf),
    )

    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    out1 = w_bad._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=1, ts_ms=100, fps=10.0, image_bgr=frame)]
    )
    assert len(out1) == 1 and len(out1[0]) == 4
    w_bad._stage_batch_outputs(out1, {"cam_01": 10.0})
    assert w_bad._lazy_gates is not None
    assert w_bad._lazy_gates["cam_01"].keyframes_sent(7) == 0
    assert w_bad._publisher.pending_critical_count == 0  # NO keyframe queued!

    # Frame 2 closes track 7; fallback also fails with NaN -> keyframes_sent remains 0
    out2 = w_bad._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=2, ts_ms=200, fps=10.0, image_bgr=frame)]
    )
    assert out2[0][3][0].keyframes_sent == 0
    w_bad._stage_batch_outputs(out2, {"cam_01": 10.0})
    assert w_bad._publisher.pending_critical_count == 1  # only TrackletClosedEvent
    subj, payload = w_bad._publisher._critical_queue[0]
    assert subj == "mtmc.lifecycle"
    assert json.loads(payload.decode("utf-8"))["keyframes_sent"] == 0
    assert ErrorCode.CV_MTMC_001.value in log_buf.getvalue()

    # 2. Sub-threshold track flushed in EdgeWorker.stop() queues fallback keyframe BEFORE TrackletClosedEvent
    published_stop: list[tuple[str, dict[str, object]]] = []

    class FakeJS:
        async def stream_info(self, name: str):
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def publish(self, subject: str, payload: bytes):
            published_stop.append((subject, json.loads(payload.decode("utf-8"))))
            return SimpleNamespace(seq=len(published_stop))

    class FakeNC:
        is_connected = True

        def jetstream(self) -> FakeJS:
            return FakeJS()

        async def close(self) -> None:
            return None

    async def fake_connect(**kwargs):
        return FakeNC()

    monkeypatch.setattr("edge.publisher.nats.connect", fake_connect)

    class GoodEmbedder(BaseReIDEmbedder):
        @property
        def embedding_dim(self) -> int:
            return 512

        @property
        def input_size_hw(self) -> tuple[int, int]:
            return (64, 64)

        def warmup(self) -> None:
            return None

        def extract_batch(self, crops_bgr):
            out = np.zeros((len(crops_bgr), 512), dtype=np.float32)
            out[:, 0] = 1.0
            return out

    class FlushOnStopTracker(BaseTracker):
        def update(self, detections: Detection, frame_id: int, ts_ms: int):
            # Low conf & small area -> Q_t < min_quality=0.95 -> stored as fallback only
            return [
                TrackState(
                    local_id=9,
                    bbox_xywh=(10.0, 10.0, 30.0, 30.0),
                    foot_xy=(25.0, 40.0),
                    conf=0.30,
                    cls_id=2,
                    cls_name="car",
                )
            ], []

        def flush_closed(self):
            return [ClosedTrackEvent(local_id=9, start_ts_ms=100, end_ts_ms=200, total_frames=2)]

        def reset(self) -> None:
            return None

    class OneFrameSource(FrameSource):
        def __init__(self, cam_id: str) -> None:
            self.cam_id = cam_id
            self._done = False

        def open(self) -> None:
            return None

        def read(self) -> FramePacket | None:
            if not self._done:
                self._done = True
                return FramePacket(
                    cam_id=self.cam_id,
                    frame_id=1,
                    ts_ms=100,
                    fps=10.0,
                    image_bgr=np.full((160, 160, 3), 50, dtype=np.uint8),
                )
            return None

        def close(self) -> None:
            return None

    w_stop = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=ColorBoxDetector(),
        tracker_factory=lambda _fps: FlushOnStopTracker(),
        source_factory=lambda cid, _u, _t, _l: OneFrameSource(cid),
        reid_embedder=GoodEmbedder(),
        lazy_gate_factory=lambda _cid: LazyQualityGate(QualityGateConfig(min_quality=0.95)),
        target_fps=30.0,
        publish_hz=30.0,
        metrics_port=None,
    )

    async def run_and_stop() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(w_stop.run(stop_event=stop))
        try:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if any(s == "mtmc.updates" for s, _ in published_stop):
                    break
                await asyncio.sleep(0.01)
        finally:
            stop.set()
            await task

    asyncio.run(run_and_stop())

    critical_seq = [
        (s, d) for s, d in published_stop if s in ("mtmc.keyframes", "mtmc.lifecycle") and d.get("event_type") != "edge.heartbeat"
    ]
    assert len(critical_seq) == 2
    assert critical_seq[0][0] == "mtmc.keyframes"
    assert critical_seq[0][1]["local_id"] == 9
    assert critical_seq[1][0] == "mtmc.lifecycle"
    assert critical_seq[1][1]["event_type"] == "tracklet.closed"
    assert critical_seq[1][1]["local_id"] == 9
    assert critical_seq[1][1]["keyframes_sent"] == 1
    assert len(w_stop._fallback_crops) == 0

    # 3. If reid_embedder failed warmup during start(), stop() suppresses teardown Re-ID error cleanly.
    class BrokenWarmupEmbedder(BaseReIDEmbedder):
        @property
        def embedding_dim(self) -> int:
            return 512

        @property
        def input_size_hw(self) -> tuple[int, int]:
            return (64, 64)

        def warmup(self) -> None:
            raise RuntimeError("CUDA init failed")

        def extract_batch(self, crops_bgr):
            raise RuntimeError("never warmed up")

    w_broken = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=ColorBoxDetector(),
        tracker_factory=lambda _fps: FlushOnStopTracker(),
        reid_embedder=BrokenWarmupEmbedder(),
        lazy_gate_factory=lambda _cid: LazyQualityGate(QualityGateConfig(min_quality=0.95)),
        metrics_port=None,
    )
    # Seed a fallback crop before start() fails to verify stop() suppresses extract_batch() failure
    w_broken._process_batch_sync(
        [
            FramePacket(
                cam_id="cam_01",
                frame_id=1,
                ts_ms=100,
                fps=10.0,
                image_bgr=np.zeros((160, 160, 3), dtype=np.uint8),
            )
        ]
    )
    with pytest.raises(RuntimeError, match="CUDA init failed"):
        asyncio.run(w_broken.start())
    assert w_broken._gpu_executor is None
    assert len(w_broken._fallback_crops) == 0


def test_edge_worker_from_config_parses_reid_lazy_reid_and_topology_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topo_path = tmp_path / "topology.yaml"
    topo_path.write_text(
        yaml.safe_dump(
            {
                "cameras": {
                    "cam_01": {
                        "homography_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    class StubEmbedder(BaseReIDEmbedder):
        @property
        def embedding_dim(self) -> int:
            return 512

        @property
        def input_size_hw(self) -> tuple[int, int]:
            return (256, 256)

        def warmup(self) -> None:
            return None

        def extract_batch(self, crops_bgr):
            return np.zeros((len(crops_bgr), 512), dtype=np.float32)

    captured_reid_cfg: dict[str, object] = {}

    def fake_create_reid_embedder(cfg):
        captured_reid_cfg.update(cfg)
        return StubEmbedder()

    monkeypatch.setattr("edge.main.create_reid_embedder", fake_create_reid_embedder)

    cfg_path = tmp_path / "edge_m3.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "edge_node_id": "edge-m3",
                "worker": {"target_fps": 10.0, "metrics_port": None},
                "detector": {"type": "color_box"},
                "reid": {
                    "backend": "torch",
                    "model_path": "models/reid.pt",
                    "max_batch_size": 16,
                },
                "lazy_reid": {
                    "enabled": True,
                    "min_quality": 0.55,
                    "max_keyframes_per_track": 6,
                },
                "topology_path": "topology.yaml",
                "cameras": [{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
            }
        ),
        encoding="utf-8",
    )

    worker = EdgeWorker.from_config(cfg_path)
    assert isinstance(worker._reid_embedder, StubEmbedder)
    assert captured_reid_cfg["max_batch_size"] == 16
    assert worker._lazy_gates is not None
    assert worker._lazy_gates["cam_01"].config.min_quality == pytest.approx(0.55)
    assert worker._lazy_gates["cam_01"].config.max_keyframes_per_track == 6
    assert worker._topology is not None
    assert worker._topology.has_homography("cam_01") is True


def test_edge_worker_fallback_crop_buffer_evicts_oldest_over_256() -> None:
    class StubEmbedder(BaseReIDEmbedder):
        @property
        def embedding_dim(self) -> int:
            return 512

        @property
        def input_size_hw(self) -> tuple[int, int]:
            return (64, 64)

        def warmup(self) -> None:
            return None

        def extract_batch(self, crops_bgr):
            out = np.zeros((len(crops_bgr), 512), dtype=np.float32)
            out[:, 0] = 1.0
            return out

    # Emit 260 sub-threshold tracks across frames; buffer must stay capped at 256
    # and evicted tracks (1..4) close safely with keyframes_sent=0.
    class ManyTracksTracker(BaseTracker):
        def __init__(self) -> None:
            self._step = 0

        def update(self, detections: Detection, frame_id: int, ts_ms: int):
            self._step += 1
            if self._step == 1:
                tracks = [
                    TrackState(
                        local_id=lid,
                        bbox_xywh=(10.0, 10.0, 30.0, 30.0),
                        foot_xy=(25.0, 40.0),
                        conf=0.30,
                        cls_id=2,
                        cls_name="car",
                    )
                    for lid in range(1, 261)
                ]
                return tracks, []
            return [], [
                ClosedTrackEvent(local_id=lid, start_ts_ms=100, end_ts_ms=100, total_frames=1)
                for lid in (1, 2, 260)
            ]

        def flush_closed(self):
            return []

        def reset(self) -> None:
            return None

    worker = EdgeWorker(
        cameras=[{"cam_id": "cam_01", "rtsp_url": "rtsp://unused/1"}],
        detector=ColorBoxDetector(),
        tracker_factory=lambda _fps: ManyTracksTracker(),
        reid_embedder=StubEmbedder(),
        lazy_gate_factory=lambda _cid: LazyQualityGate(
            QualityGateConfig(min_quality=0.95, max_occlusion_iou=1.0)
        ),
        metrics_port=None,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    worker._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=1, ts_ms=100, fps=10.0, image_bgr=frame)]
    )
    assert len(worker._fallback_crops) == 256
    assert ("cam_01", 1) not in worker._fallback_crops
    assert ("cam_01", 4) not in worker._fallback_crops
    assert ("cam_01", 5) in worker._fallback_crops
    assert ("cam_01", 260) in worker._fallback_crops

    out2 = worker._process_batch_sync(
        [FramePacket(cam_id="cam_01", frame_id=2, ts_ms=200, fps=10.0, image_bgr=frame)]
    )
    closed_by_id = {ev.local_id: ev.keyframes_sent for ev in out2[0][3]}
    assert closed_by_id == {1: 0, 2: 0, 260: 1}
    assert ("cam_01", 260) not in worker._fallback_crops
