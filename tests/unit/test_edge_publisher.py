"""Unit tests for edge.publisher.EdgeNATSPublisher and edge.main.EdgeWorker."""

from __future__ import annotations

import asyncio
import io
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import nats.errors
import nats.js.errors as js_errors
import numpy as np
import pytest
from nats.js.api import StorageType
from prometheus_client import CollectorRegistry, Counter, generate_latest

from common.errors import ErrorCode
from common.logging import get_logger
from common.schemas import EdgeHeartbeatEvent, TrackletClosedEvent, TrackletUpdateEvent
from edge.detectors.base import BaseDetector, empty_detection
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.ingest import FrameSource
from edge.main import EdgeWorker, read_process_vram_mb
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
        await asyncio.sleep(0.2)
        observed_metrics_port.append(w1.metrics_port)
        assert w1.metrics_port is not None
        async with httpx.AsyncClient(timeout=1.0) as client:
            resp = await client.get(f"http://127.0.0.1:{w1.metrics_port}/metrics")
        assert resp.status_code == 200
        assert "edge_fps" in resp.text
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
