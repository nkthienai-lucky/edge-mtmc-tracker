"""Unit tests for central.store, central.consumer, and central.api."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import nats.errors
import nats.js.errors as js_errors
import numpy as np
import pytest
from fastapi.testclient import TestClient
from nats.js.api import DeliverPolicy, StorageType

from central.api import create_app, create_app_from_env, read_process_rss_mb
from central.consumer import CentralNATSConsumer
from central.store import TrackStore
from common.errors import AppError, ErrorCode
from common.logging import get_logger
from common.schemas import (
    EdgeHeartbeatEvent,
    ReIDSearchRequest,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletUpdateEvent,
)
from tracking.mtmc import (
    CameraCalib,
    CameraTopology,
    InMemoryVectorGallery,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
    SpatioTemporalGraph,
    TransitionEdge,
)
from tracking.reid.embedder import encode_embedding_f16_b64


def _make_update(
    *,
    cam_id: str = "cam_01",
    edge_node_id: str = "e1",
    frame_id: int = 1,
    ts_ms: int = 1000,
    local_id: int = 7,
    cls_id: int = 2,
    cls_name: str = "car",
    foot_xy: list[float] | None = None,
    world_xy: list[float] | None = None,
    coord_space: str = "pixel",
) -> TrackletUpdateEvent:
    return TrackletUpdateEvent(
        cam_id=cam_id,
        edge_node_id=edge_node_id,
        frame_id=frame_id,
        ts_ms=ts_ms,
        fps=15.0,
        coord_space=coord_space,  # type: ignore[arg-type]
        objects=[
            {
                "local_id": local_id,
                "cls_id": cls_id,
                "cls_name": cls_name,
                "conf": 0.9,
                "bbox_xywh": [0.0, 0.0, 10.0, 10.0],
                "foot_xy": foot_xy if foot_xy is not None else [5.0, 10.0],
                "world_xy": world_xy,
            }
        ],
    )


def test_tombstone_blocks_late_update_and_heartbeat_dispatched() -> None:
    store = TrackStore(track_ttl_ms=5000, clock_ms=lambda: 2000)
    u1 = TrackletUpdateEvent(
        cam_id="cam_01",
        edge_node_id="e1",
        frame_id=1,
        ts_ms=1000,
        fps=15.0,
        objects=[
            {
                "local_id": 7,
                "cls_id": 2,
                "cls_name": "car",
                "conf": 0.9,
                "bbox_xywh": [0, 0, 10, 10],
                "foot_xy": [5, 10],
            }
        ],
    )
    store.apply_update(u1)
    assert len(store.query_tracks()) == 1
    store.apply_closed(
        TrackletClosedEvent(
            cam_id="cam_01", local_id=7, start_ts_ms=500, end_ts_ms=1200, total_frames=10
        )
    )
    assert len(store.query_tracks()) == 0
    # Review Focus #3: stale update ts_ms <= end_ts_ms must NOT resurrect track
    store.apply_update(u1)
    assert len(store.query_tracks()) == 0
    # Equal ts_ms == end_ts_ms must also remain blocked
    store.apply_update(_make_update(ts_ms=1200, local_id=7))
    assert len(store.query_tracks()) == 0
    # Review Focus #4: heartbeat recorded & clock skew detected
    skew_ms = store.record_heartbeat(
        EdgeHeartbeatEvent(
            edge_node_id="e1", cam_ids=["cam_01"], ts_ms=1000, fps=15.0, vram_mb=400.0
        ),
        recv_ts_ms=2000,
    )
    assert skew_ms == 1000


def test_api_health_503_tracks_world_path_and_400_error_envelope() -> None:
    app = create_app(enable_nats=False)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 503 and r_health.json()["status"] == "degraded"
        # Review Focus #5: invalid query param returns 400 CV_API_001 envelope, NOT 422
        r_bad = client.get("/api/v1/tracks/global?since_ms=abc")
        assert r_bad.status_code == 400 and r_bad.json()["error"]["code"] == "CV_API_001"
        assert r_bad.json()["schema_version"] == "1.0"
        assert r_bad.json()["error"]["severity"] == "P3"
        assert r_bad.json()["error"]["retryable"] is False

        r_bad_status = client.get("/api/v1/tracks/global?status=unknown")
        assert r_bad_status.status_code == 400
        assert r_bad_status.json()["error"]["code"] == "CV_API_001"

        r_ok = client.get("/api/v1/tracks/global")
        assert r_ok.status_code == 200 and "tracks" in r_ok.json()


def test_store_world_path_fallback_cap_30_and_ttl_eviction() -> None:
    now_ms = [1000]
    store = TrackStore(track_ttl_ms=500, clock_ms=lambda: now_ms[0])

    # 35 updates with foot_xy fallback -> world_path keeps latest 30 points in pixel space
    for i in range(35):
        now_ms[0] = 1000 + i
        store.apply_update(
            _make_update(
                cam_id="cam_01",
                local_id=1,
                frame_id=i + 1,
                ts_ms=1000 + i,
                foot_xy=[float(i), float(i * 2)],
                world_xy=None,
            )
        )

    # Second track with explicit world_xy
    store.apply_update(
        _make_update(
            cam_id="cam_02",
            local_id=2,
            cls_id=0,
            cls_name="person",
            ts_ms=1034,
            foot_xy=[50.0, 60.0],
            world_xy=[12.5, 8.5],
            coord_space="world",
        )
    )

    tracks = store.query_tracks()
    assert len(tracks) == 2
    by_id = {t.global_id: t for t in tracks}
    assert len(by_id["cam_01:1"].world_path) == 30
    assert by_id["cam_01:1"].world_path[0] == [5.0, 10.0]
    assert by_id["cam_01:1"].world_path[-1] == [34.0, 68.0]
    assert by_id["cam_01:1"].coord_space == "pixel"
    assert by_id["cam_02:2"].world_path == [[12.5, 8.5]]
    assert by_id["cam_02:2"].coord_space == "world"

    # Close cam_02:2 -> tombstone recorded
    store.apply_closed(
        TrackletClosedEvent(
            cam_id="cam_02", local_id=2, start_ts_ms=1000, end_ts_ms=1050, total_frames=2
        )
    )
    assert ("cam_02", 2) in store.closed_tombstones
    assert store.closed_tombstones[("cam_02", 2)] == 1050

    # Just within TTL (1034 + 500 = 1534) -> active track and tombstone still present
    now_ms[0] = 1534
    evicted = store.evict_expired()
    assert evicted == 0
    assert len(store.query_tracks()) == 1
    assert ("cam_02", 2) in store.closed_tombstones

    # Past TTL -> both expired active track and expired tombstone evicted
    now_ms[0] = 1535
    evicted = store.evict_expired()
    assert evicted == 1
    assert len(store.query_tracks()) == 0
    assert ("cam_02", 2) not in store.closed_tombstones


def test_consumer_dispatch_skew_and_rate_limited_bus_errors() -> None:
    now_sec = [0.0]
    now_ms = [10_000]
    buf = io.StringIO()
    logger = get_logger("central.consumer", clock=lambda: now_sec[0], stream=buf)
    store = TrackStore(track_ttl_ms=60_000, clock_ms=lambda: now_ms[0])
    consumer = CentralNATSConsumer(
        store=store,
        logger=logger,
        clock_ms=lambda: now_ms[0],
    )

    # 1. Valid tracklet.update
    u1 = _make_update(cam_id="cam_01", local_id=9, ts_ms=10_000, cls_name="car")
    assert consumer.process_payload(u1.model_dump_json().encode("utf-8")) is True
    assert store.active_count == 1

    # 2. Valid tracklet.closed removes active track & blocks late update
    c1 = TrackletClosedEvent(
        cam_id="cam_01", local_id=9, start_ts_ms=9000, end_ts_ms=10_100, total_frames=5
    )
    assert consumer.process_payload(c1.model_dump_json().encode("utf-8")) is True
    assert store.active_count == 0
    assert consumer.process_payload(u1.model_dump_json().encode("utf-8")) is True
    assert store.active_count == 0

    # 3. Healthy heartbeat (skew <= 500ms) -> no CV_MTMC_003 warning
    hb_ok = EdgeHeartbeatEvent(
        edge_node_id="edge-1", cam_ids=["cam_01"], ts_ms=9600, fps=15.0, vram_mb=512.0
    )
    assert consumer.process_payload(hb_ok.model_dump_json().encode("utf-8")) is True
    assert "edge-1" in store.last_heartbeat_by_edge
    assert buf.getvalue() == ""

    # 4. Skewed heartbeat (|10000 - 9000| = 1000 > 500ms) -> CV_MTMC_003 rate-limited
    hb_skew = EdgeHeartbeatEvent(
        edge_node_id="edge-1", cam_ids=["cam_01"], ts_ms=9000, fps=15.0, vram_mb=512.0
    )
    assert consumer.process_payload(hb_skew.model_dump_json().encode("utf-8")) is True
    assert consumer.process_payload(hb_skew.model_dump_json().encode("utf-8")) is True

    # 5. Malformed JSON, wrong schema_version, unknown event_type -> CV_BUS_003 rate-limited
    assert consumer.process_payload(b"{broken-json") is False
    assert (
        consumer.process_payload(
            json.dumps({"schema_version": "2.0", "event_type": "tracklet.closed"}).encode("utf-8")
        )
        is False
    )
    assert (
        consumer.process_payload(
            json.dumps({"schema_version": "1.0", "event_type": "unknown.evt"}).encode("utf-8")
        )
        is False
    )

    now_sec[0] = 11.0
    assert consumer.process_payload(b"still-bad") is False

    logs = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    mtmc_logs = [entry for entry in logs if entry["error_code"] == ErrorCode.CV_MTMC_003.value]
    bus_logs = [entry for entry in logs if entry["error_code"] == ErrorCode.CV_BUS_003.value]
    assert len(mtmc_logs) == 1
    assert len(bus_logs) == 2
    assert bus_logs[0]["suppressed_count"] == 0
    assert bus_logs[1]["suppressed_count"] == 2


def test_consumer_ensure_stream_idempotent_and_ordered_subscribe() -> None:
    calls: list[tuple[str, object]] = []

    class FakeJS:
        def __init__(self, stream_exists: bool) -> None:
            self._exists = stream_exists

        async def stream_info(self, name: str):
            calls.append(("stream_info", name))
            if not self._exists:
                raise js_errors.NotFoundError()
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def add_stream(self, config=None, **params):
            calls.append(("add_stream", config))
            return SimpleNamespace(config=config)

        async def subscribe(self, subject: str, **kwargs):
            calls.append(("subscribe", (subject, kwargs)))
            return SimpleNamespace(unsubscribe=lambda: None)

    store = TrackStore()
    consumer = CentralNATSConsumer(
        nats_url="nats://localhost:4222",
        stream_name="MTMC_TEST",
        subject_prefix="mtmc_test",
        store=store,
    )

    asyncio.run(consumer.ensure_stream(FakeJS(stream_exists=False)))
    assert calls[0] == ("stream_info", "MTMC_TEST")
    assert calls[1][0] == "add_stream"
    stream_cfg = calls[1][1]
    assert stream_cfg.name == "MTMC_TEST"
    assert stream_cfg.subjects == [
        "mtmc_test.updates",
        "mtmc_test.keyframes",
        "mtmc_test.lifecycle",
    ]
    assert stream_cfg.storage == StorageType.MEMORY
    assert stream_cfg.max_age == 3600
    assert stream_cfg.max_bytes == 268_435_456

    calls.clear()
    asyncio.run(consumer.ensure_stream(FakeJS(stream_exists=True)))
    assert calls == [("stream_info", "MTMC_TEST")]

    # Subscribe check
    calls.clear()
    fake_js = FakeJS(stream_exists=True)
    asyncio.run(consumer._subscribe_ordered(fake_js))  # type: ignore[arg-type]
    sub_subject, sub_kwargs = calls[0][1]  # type: ignore[misc]
    assert sub_subject == "mtmc_test.>"
    assert sub_kwargs["stream"] == "MTMC_TEST"
    assert sub_kwargs["ordered_consumer"] is True
    assert sub_kwargs["deliver_policy"] == DeliverPolicy.NEW


def test_api_filters_metrics_isolated_registries_and_ws_live_map(monkeypatch) -> None:
    # Two apps can be created in same process without Prometheus CollectorRegistry collision
    app1 = create_app(enable_nats=True, stream_name="MTMC_UNIT", subject_prefix="mtmc_unit")
    app2 = create_app(enable_nats=False)
    assert app1.state.registry is not app2.state.registry

    captured_cb: dict[str, object] = {}
    lifecycle_events: list[str] = []

    class FakeSub:
        async def unsubscribe(self) -> None:
            lifecycle_events.append("unsubscribed")

    class FakeJS:
        async def stream_info(self, name: str):
            raise js_errors.NotFoundError()

        async def add_stream(self, config=None, **params):
            lifecycle_events.append(f"stream:{config.name}")
            return SimpleNamespace(config=config)

        async def subscribe(self, subject: str, **kwargs):
            captured_cb["cb"] = kwargs["cb"]
            lifecycle_events.append(f"sub:{subject}")
            return FakeSub()

    class FakeNC:
        is_connected = True

        def jetstream(self) -> FakeJS:
            return FakeJS()

        async def close(self) -> None:
            lifecycle_events.append("closed")

    async def fake_connect(**kwargs):
        lifecycle_events.append("connected")
        return FakeNC()

    monkeypatch.setattr("central.consumer.nats.connect", fake_connect)

    with TestClient(app1) as client:
        cb = captured_cb["cb"]
        assert callable(cb)
        # Push two updates through the subscribed NATS callback path
        u1 = _make_update(
            cam_id="cam_01",
            local_id=1,
            cls_id=0,
            cls_name="person",
            ts_ms=1000,
            foot_xy=[10.0, 20.0],
        )
        u2 = _make_update(
            cam_id="cam_02",
            local_id=2,
            cls_id=2,
            cls_name="car",
            ts_ms=2000,
            foot_xy=[30.0, 40.0],
            world_xy=[5.0, 6.0],
            coord_space="world",
        )
        assert client.portal is not None
        client.portal.call(cb, SimpleNamespace(data=u1.model_dump_json().encode("utf-8")))
        client.portal.call(cb, SimpleNamespace(data=u2.model_dump_json().encode("utf-8")))

        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["nats_connected"] is True
        assert body["active_global_tracks"] == 2

        r_cls = client.get("/api/v1/tracks/global?cls=car")
        assert r_cls.status_code == 200
        assert [t["global_id"] for t in r_cls.json()["tracks"]] == ["cam_02:2"]

        r_since = client.get("/api/v1/tracks/global?since_ms=1500")
        assert r_since.status_code == 200
        assert [t["global_id"] for t in r_since.json()["tracks"]] == ["cam_02:2"]

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        metrics_text = r_metrics.text
        assert "central_match_latency_ms" in metrics_text
        assert "active_global_tracks" in metrics_text
        assert "nats_messages_consumed_total" in metrics_text

        with client.websocket_connect("/ws/live-map") as ws:
            snap = ws.receive_json()
            assert snap["schema_version"] == "1.0"
            assert snap["new_alerts"] == []
            assert len(snap["active_tracks"]) == 2
            by_gid = {item["global_id"]: item for item in snap["active_tracks"]}
            assert by_gid["cam_01:1"]["trail"] == [[10.0, 20.0]]
            assert by_gid["cam_01:1"]["coord_space"] == "pixel"
            assert by_gid["cam_02:2"]["trail"] == [[5.0, 6.0]]
            assert by_gid["cam_02:2"]["world_xy"] == [5.0, 6.0]
            assert by_gid["cam_02:2"]["coord_space"] == "world"

    assert lifecycle_events == [
        "connected",
        "stream:MTMC_UNIT",
        "sub:mtmc_unit.>",
        "unsubscribed",
        "closed",
    ]


def test_consumer_connect_failure_degrades_cleanly_and_scrubs_nats_url(monkeypatch) -> None:
    async def failing_connect(**kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr("central.consumer.nats.connect", failing_connect)
    buf = io.StringIO()
    store = TrackStore()
    consumer = CentralNATSConsumer(
        store=store,
        nats_url="nats://user:supersecret@localhost:4222",
        logger=get_logger("central.consumer", stream=buf),
    )

    async def exercise() -> None:
        await consumer.start()
        assert consumer.is_connected is False
        await consumer.stop()

    asyncio.run(exercise())
    raw_logs = buf.getvalue()
    assert "CV_BUS_001" in raw_logs
    assert "supersecret" not in raw_logs


def test_api_lifespan_periodic_cleanup_evicts_expired_tracks() -> None:
    app = create_app(track_ttl_ms=50, cleanup_interval_sec=0.05, enable_nats=False)
    app.state.store.apply_update(_make_update(cam_id="cam_01", local_id=4, ts_ms=100))
    assert app.state.store.active_count == 1

    with TestClient(app) as client:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            r = client.get("/api/v1/tracks/global")
            assert r.status_code == 200
            if r.json()["tracks"] == []:
                break
            time.sleep(0.02)
        else:
            raise AssertionError("Expired track was not evicted within 2s")


def test_api_lifespan_startup_failure_and_cancellation_cleanup_task_and_stops_consumer(
    monkeypatch,
) -> None:
    import central.api as central_api

    created_tasks: list[asyncio.Task[object]] = []
    real_create_task = asyncio.create_task

    def spy_create_task(coro, *args, **kwargs):
        task = real_create_task(coro, *args, **kwargs)
        created_tasks.append(task)
        return task

    monkeypatch.setattr(central_api.asyncio, "create_task", spy_create_task)

    # Case 1: consumer.start() raises RuntimeError
    app_err = create_app(enable_nats=True, cleanup_interval_sec=10.0)
    stop_calls: list[str] = []

    async def failing_start() -> None:
        raise RuntimeError("nats startup boom")

    async def spy_stop() -> None:
        stop_calls.append("stopped")

    monkeypatch.setattr(app_err.state.consumer, "start", failing_start)
    monkeypatch.setattr(app_err.state.consumer, "stop", spy_stop)

    async def run_startup_error() -> None:
        with pytest.raises(RuntimeError, match="nats startup boom"):
            async with app_err.router.lifespan_context(app_err):
                pass
        assert len(created_tasks) == 1
        assert created_tasks[0].done()
        assert created_tasks[0].cancelled()
        assert stop_calls == ["stopped"]

    asyncio.run(run_startup_error())

    # Case 2: lifespan task cancelled while awaiting consumer.start()
    created_tasks.clear()
    stop_calls.clear()
    app_cancel = create_app(enable_nats=True, cleanup_interval_sec=10.0)

    async def run_startup_cancelled() -> None:
        entered_start = asyncio.Event()
        never_set = asyncio.Event()

        async def blocking_start() -> None:
            entered_start.set()
            await never_set.wait()

        monkeypatch.setattr(app_cancel.state.consumer, "start", blocking_start)
        monkeypatch.setattr(app_cancel.state.consumer, "stop", spy_stop)

        async def enter_lifespan() -> None:
            async with app_cancel.router.lifespan_context(app_cancel):
                pass

        task = real_create_task(enter_lifespan())
        await entered_start.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(created_tasks) == 1
        assert created_tasks[0].done()
        assert created_tasks[0].cancelled()
        assert stop_calls == ["stopped"]

    asyncio.run(run_startup_cancelled())


def test_consumer_connect_once_cancelled_during_setup_closes_nc_and_reraises(monkeypatch) -> None:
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

    monkeypatch.setattr("central.consumer.nats.connect", fake_connect)
    consumer = CentralNATSConsumer(store=TrackStore())

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(consumer._connect_once())

    assert close_calls == ["closed"]
    assert consumer.is_connected is False
    assert consumer._nc is None
    assert consumer._sub is None


def test_store_id_reuse_out_of_order_and_stale_close_protection() -> None:
    store = TrackStore(track_ttl_ms=5000, clock_ms=lambda: 5000)

    # Initial track at ts=1000..1100, then closed at end_ts_ms=1200
    store.apply_update(_make_update(cam_id="cam_01", local_id=7, ts_ms=1000, foot_xy=[1.0, 1.0]))
    store.apply_update(_make_update(cam_id="cam_01", local_id=7, ts_ms=1100, foot_xy=[2.0, 2.0]))
    store.apply_closed(
        TrackletClosedEvent(
            cam_id="cam_01", local_id=7, start_ts_ms=1000, end_ts_ms=1200, total_frames=2
        )
    )
    assert store.active_count == 0

    # ID reuse with ts_ms > tombstone_end (1300 > 1200) resurrects cleanly
    store.apply_update(_make_update(cam_id="cam_01", local_id=7, ts_ms=1300, foot_xy=[10.0, 10.0]))
    assert store.active_count == 1
    assert ("cam_01", 7) not in store.closed_tombstones

    # Advance to ts_ms=2000
    store.apply_update(_make_update(cam_id="cam_01", local_id=7, ts_ms=2000, foot_xy=[20.0, 20.0]))

    # Out-of-order update (1500 < 2000) must be dropped without touching trail or last_seen_ms
    store.apply_update(_make_update(cam_id="cam_01", local_id=7, ts_ms=1500, foot_xy=[99.0, 99.0]))
    tracks = store.query_tracks()
    assert len(tracks) == 1
    assert tracks[0].last_seen_ms == 2000
    assert tracks[0].world_path == [[10.0, 10.0], [20.0, 20.0]]

    # Stale close (end_ts_ms=1200 < last_seen_ms=2000) must NOT delete restarted track!
    store.apply_closed(
        TrackletClosedEvent(
            cam_id="cam_01", local_id=7, start_ts_ms=1000, end_ts_ms=1200, total_frames=2
        )
    )
    assert store.active_count == 1
    assert store.query_tracks()[0].last_seen_ms == 2000


def test_consumer_invalid_utf8_payload_and_api_since_ms_and_cleanup_validation() -> None:
    buf = io.StringIO()
    store = TrackStore()
    consumer = CentralNATSConsumer(store=store, logger=get_logger("central.consumer", stream=buf))
    assert consumer.process_payload(b"\xff\xfe\x00invalid-utf8") is False
    assert "CV_BUS_003" in buf.getvalue()

    with pytest.raises(ValueError):
        create_app(cleanup_interval_sec=0.0, enable_nats=False)
    with pytest.raises(ValueError):
        create_app(cleanup_interval_sec=-1.0, enable_nats=False)

    app = create_app(enable_nats=False)
    with TestClient(app) as client:
        r_neg = client.get("/api/v1/tracks/global?since_ms=-1")
        assert r_neg.status_code == 400
        assert r_neg.json()["error"]["code"] == "CV_API_001"


def test_consumer_health_transitions_closed_cb_recovery_and_on_reconnected(monkeypatch) -> None:
    from common import nats_utils

    monkeypatch.setattr(nats_utils, "RECONNECT_RETRY_SEC", 0.01)

    connect_calls: list[dict[str, object]] = []
    stream_checks: list[str] = []
    subscriptions: list[tuple[int, str, object]] = []
    unsubscribes: list[int] = []
    reconnected_event = asyncio.Event()

    class FakeSub:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        async def unsubscribe(self) -> None:
            unsubscribes.append(self._idx)

    class FakeJS:
        def __init__(self, conn_idx: int) -> None:
            self._conn_idx = conn_idx
            self._stream_exists = False

        async def stream_info(self, name: str):
            stream_checks.append(f"info:{self._conn_idx}:{name}")
            if not self._stream_exists:
                raise js_errors.NotFoundError()
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def add_stream(self, config=None):
            self._stream_exists = True
            stream_checks.append(f"add:{self._conn_idx}:{config.name}")
            return SimpleNamespace(config=config)

        async def subscribe(self, subject: str, **kwargs):
            subscriptions.append((self._conn_idx, subject, kwargs["deliver_policy"]))
            if self._conn_idx >= 2:
                reconnected_event.set()
            return FakeSub(self._conn_idx)

    class FakeNC:
        def __init__(self, conn_idx: int, cbs: dict[str, object]) -> None:
            self.conn_idx = conn_idx
            self.is_connected = True
            self._cbs = cbs
            self._js = FakeJS(conn_idx)

        def jetstream(self) -> FakeJS:
            return self._js

        async def close(self) -> None:
            self.is_connected = False

    clients: list[FakeNC] = []

    async def fake_connect(**kwargs):
        connect_calls.append(kwargs)
        idx = len(connect_calls)
        if idx == 2:
            # First reconnect attempt fails transiently, second succeeds
            raise OSError("transient NATS outage")
        nc = FakeNC(idx, kwargs)
        clients.append(nc)
        return nc

    monkeypatch.setattr("central.consumer.nats.connect", fake_connect)

    app = create_app(enable_nats=True, cleanup_interval_sec=10.0)
    with TestClient(app) as client:
        assert len(connect_calls) == 1
        assert connect_calls[0]["allow_reconnect"] is False
        assert connect_calls[0]["connect_timeout"] == pytest.approx(2.0)
        assert callable(connect_calls[0]["closed_cb"])
        assert client.get("/health").status_code == 200

        # Simulate unexpected disconnect -> closed_cb fires twice rapidly (must not spawn duplicate tasks)
        assert client.portal is not None
        clients[0].is_connected = False
        closed_cb = clients[0]._cbs["closed_cb"]
        assert client.get("/health").status_code == 503

        async def trigger_close_and_wait() -> None:
            await closed_cb()  # type: ignore[misc]
            await closed_cb()  # type: ignore[misc]
            await asyncio.wait_for(reconnected_event.wait(), timeout=2.0)

        client.portal.call(trigger_close_and_wait)
        assert client.get("/health").status_code == 200
        assert len(subscriptions) >= 2
        assert subscriptions[-1][2] == DeliverPolicy.NEW
        assert any(item.startswith("add:3:") for item in stream_checks)

        # Also verify _on_reconnected callback re-ensures stream and resets ordered consumer
        reconnected_cb = clients[-1]._cbs["reconnected_cb"]

        async def trigger_reconnected() -> None:
            await reconnected_cb()  # type: ignore[misc]

        client.portal.call(trigger_reconnected)
        assert len(subscriptions) >= 3
        assert unsubscribes  # previous sub unsubscribed cleanly


def test_consumer_stop_always_closes_nc_when_unsubscribe_times_out_or_cancels() -> None:
    async def exercise(exc_to_raise: BaseException) -> None:
        closed_calls: list[str] = []

        class FailingSub:
            async def unsubscribe(self) -> None:
                raise exc_to_raise

        class FakeNC:
            is_connected = True

            async def close(self) -> None:
                closed_calls.append("closed")

        consumer = CentralNATSConsumer(store=TrackStore())
        consumer._sub = FailingSub()
        consumer._nc = FakeNC()  # type: ignore[assignment]

        if isinstance(exc_to_raise, asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await consumer.stop()
        else:
            await consumer.stop()
        assert closed_calls == ["closed"]
        assert consumer._nc is None
        assert consumer._sub is None

    asyncio.run(exercise(TimeoutError("unsubscribe timeout")))
    asyncio.run(exercise(asyncio.CancelledError()))


def test_ws_live_map_handles_client_disconnected_oserror_on_accept_and_send(monkeypatch) -> None:
    app = create_app(enable_nats=False)
    route = next(r for r in app.routes if getattr(r, "path", None) == "/ws/live-map")
    endpoint = route.endpoint

    class AcceptDisconnectedWS:
        async def accept(self) -> None:
            raise OSError("ClientDisconnected on accept")

        async def send_json(self, data: object) -> None:
            raise AssertionError("should not send when accept failed")

    class SendDisconnectedWS:
        async def accept(self) -> None:
            return None

        async def send_json(self, data: object) -> None:
            raise OSError("ClientDisconnected on send")

    asyncio.run(endpoint(AcceptDisconnectedWS()))
    asyncio.run(endpoint(SendDisconnectedWS()))


def _make_unit_emb(seed: int = 1, dim: int = 512) -> tuple[np.ndarray, str]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= float(np.linalg.norm(vec))
    return vec, encode_embedding_f16_b64(vec, expected_dim=dim)


def _make_keyframe(
    *,
    cam_id: str = "C01",
    local_id: int = 1,
    cls_name: str = "car",
    frame_id: int = 1,
    ts_ms: int = 1000,
    trigger_reason: str = "TRACK_BIRTH",
    quality_score: float = 0.85,
    occlusion_iou: float = 0.0,
    world_xy: list[float] | None = None,
    emb_b64: str | None = None,
) -> TrackletKeyframeEvent:
    if emb_b64 is None:
        _, emb_b64 = _make_unit_emb(seed=1)
    return TrackletKeyframeEvent(
        cam_id=cam_id,
        local_id=local_id,
        cls_name=cls_name,
        frame_id=frame_id,
        ts_ms=ts_ms,
        trigger_reason=trigger_reason,  # type: ignore[arg-type]
        quality_score=quality_score,
        occlusion_iou=occlusion_iou,
        world_xy=world_xy,
        emb_b64=emb_b64,
    )


def _make_two_cam_topology() -> CameraTopology:
    h_id = np.eye(3, dtype=np.float64)
    return CameraTopology(
        cameras={
            "C01": CameraCalib(cam_id="C01", homography_3x3=h_id, max_world_dist_m=500.0),
            "C02": CameraCalib(cam_id="C02", homography_3x3=h_id, max_world_dist_m=500.0),
        },
        overlap_pairs=[("C01", "C02")],
        transition_edges=[
            TransitionEdge(
                from_cam="C01",
                to_cam="C02",
                t_min_ms=0,
                t_max_ms=10_000,
                mu_ms=2000.0,
                sigma_ms=1500.0,
                distance_m=12.0,
            )
        ],
    )


def test_track_store_aggregates_merged_global_id_across_active_cameras() -> None:
    now_ms = [10_000]
    topo = _make_two_cam_topology()
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topo),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(tau_online=0.45, alpha_st=0.25),
        clock_ms=lambda: now_ms[0],
    )
    store = TrackStore(
        track_ttl_ms=60_000,
        clock_ms=lambda: now_ms[0],
        associator=associator,
        topology=topo,
    )
    _, emb_b64 = _make_unit_emb(seed=42)

    # First, updates arrive before keyframes -> provisional C01:1 and C02:5 exist
    store.apply_update(
        _make_update(
            cam_id="C01",
            local_id=1,
            ts_ms=1000,
            world_xy=[10.0, 20.0],
            coord_space="world",
        )
    )
    store.apply_update(
        _make_update(
            cam_id="C02",
            local_id=5,
            ts_ms=1100,
            world_xy=[10.3, 20.2],
            coord_space="world",
        )
    )
    assert store.active_count == 2

    gid1 = store.apply_keyframe(
        _make_keyframe(cam_id="C01", local_id=1, ts_ms=1000, world_xy=[10.0, 20.0], emb_b64=emb_b64)
    )
    gid2 = store.apply_keyframe(
        _make_keyframe(cam_id="C02", local_id=5, ts_ms=1100, world_xy=[10.3, 20.2], emb_b64=emb_b64)
    )
    assert gid1 == "G000001"
    assert gid2 == "G000001"
    assert store.active_count == 1

    # Add later update on C01 and C02 to check chronological trail & cam_history merge
    store.apply_update(
        _make_update(
            cam_id="C01",
            local_id=1,
            frame_id=2,
            ts_ms=1200,
            world_xy=[11.0, 21.0],
            coord_space="world",
        )
    )

    items = store.query_tracks()
    assert len(items) == 1
    assert items[0].global_id == "G000001"
    assert items[0].cam_history == ["C01", "C02"]
    assert items[0].world_path == [[10.0, 20.0], [10.3, 20.2], [11.0, 21.0]]
    assert items[0].coord_space == "world"
    assert items[0].last_seen_ms == 1200

    snap = store.build_ws_snapshot()
    assert len(snap.active_tracks) == 1
    assert snap.active_tracks[0].global_id == "G000001"
    assert snap.active_tracks[0].cam_id == "C01"
    assert snap.active_tracks[0].world_xy == [11.0, 21.0]
    assert snap.active_tracks[0].trail == [[10.0, 20.0], [10.3, 20.2], [11.0, 21.0]]

    detail = store.get_global_track_detail("G000001")
    assert detail.global_id == "G000001"
    assert detail.status == "active"
    assert detail.cam_history == ["C01", "C02"]
    assert len(detail.local_tracklets) == 2

    # Provisional GlobalTrackRecords must be deleted so no orphan IDs leak on REST,
    # while rebound alias lookup resolves merged provisional IDs to G000001.
    assert "C01:1" not in store._global_tracks
    assert "C02:5" not in store._global_tracks
    assert store.get_global_track_detail("C01:1").global_id == "G000001"
    assert store.get_global_track_detail("C02:5").global_id == "G000001"


def test_track_store_message_ordering_and_no_world_pixel_mixing() -> None:
    now_ms = [5000]
    # C01 has identity homography; C02 has no homography -> pixel fallback allowed only on C02
    h_id = np.eye(3, dtype=np.float64)
    topo = CameraTopology(
        cameras={
            "C01": CameraCalib(cam_id="C01", homography_3x3=h_id, max_world_dist_m=50.0),
            "C02": CameraCalib(cam_id="C02", homography_3x3=None),
        }
    )
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topo),
        gallery=InMemoryVectorGallery(),
        clock_ms=lambda: now_ms[0],
    )
    store = TrackStore(
        track_ttl_ms=500,
        clock_ms=lambda: now_ms[0],
        associator=associator,
        topology=topo,
    )
    _, emb_b64 = _make_unit_emb(seed=7)

    # 1. apply_keyframe arrives BEFORE apply_update
    gid = store.apply_keyframe(
        _make_keyframe(cam_id="C01", local_id=10, ts_ms=1000, world_xy=[5.0, 5.0], emb_b64=emb_b64)
    )
    assert gid == "G000001"
    detail_before_update = store.get_global_track_detail(gid)
    assert detail_before_update.local_tracklets[0].cls_id is None

    # Late apply_update arrives -> must preserve G000001 (NOT overwrite with C01:10) and fill cls_id
    store.apply_update(
        _make_update(
            cam_id="C01",
            local_id=10,
            cls_id=2,
            ts_ms=1500,
            foot_xy=[999.0, 999.0],
            world_xy=None,
            coord_space="world",
        )
    )
    # Because coord_space="world" and world_xy=None (OOB), pixel [999, 999] must NOT be in trail!
    tracks = store.query_tracks()
    assert len(tracks) == 1
    assert tracks[0].global_id == gid
    assert tracks[0].coord_space == "world"
    assert [999.0, 999.0] not in tracks[0].world_path
    assert tracks[0].last_seen_ms == 1500

    # Central-side projection when Edge sent pixel & Central has homography for C01
    store.apply_update(
        _make_update(
            cam_id="C01",
            local_id=10,
            frame_id=2,
            cls_id=2,
            ts_ms=1600,
            foot_xy=[12.0, 14.0],
            world_xy=None,
            coord_space="pixel",
        )
    )
    tracks = store.query_tracks()
    assert tracks[0].coord_space == "world"
    assert tracks[0].world_path[-1] == pytest.approx([12.0, 14.0])

    # 2. apply_keyframe with ts_ms < rec.last_seen_ms (buffered keyframe) still updates pooling/count
    gid_late = store.apply_keyframe(
        _make_keyframe(
            cam_id="C01",
            local_id=10,
            frame_id=1,
            ts_ms=1200,
            quality_score=0.95,
            emb_b64=emb_b64,
        )
    )
    assert gid_late == gid
    detail = store.get_global_track_detail(gid)
    assert detail.local_tracklets[0].cls_id == 2
    assert detail.local_tracklets[0].keyframe_count == 2
    assert detail.local_tracklets[0].best_quality_score == pytest.approx(0.95)

    # 3. apply_closed without active_tracks entry (C02:99 had only a keyframe, no update)
    gid_c02 = store.apply_keyframe(
        _make_keyframe(cam_id="C02", local_id=99, ts_ms=2000, emb_b64=_make_unit_emb(seed=99)[1])
    )
    assert ("C02", 99) not in store.active_tracks
    store.apply_closed(
        TrackletClosedEvent(
            cam_id="C02", local_id=99, start_ts_ms=1900, end_ts_ms=2100, total_frames=3
        )
    )
    assert associator.get_global_id("C02", 99) is None
    closed_detail = store.get_global_track_detail(gid_c02)
    assert closed_detail.status == "closed"
    assert closed_detail.local_tracklets[0].status == "closed"

    # 4. evict_expired() expires closed GlobalTrackRecord after track_ttl_ms -> 404 CV_API_002
    now_ms[0] = 5600  # > 5000 + 500
    store.evict_expired()
    with pytest.raises(AppError) as exc_expired:
        store.get_global_track_detail(gid_c02)
    assert exc_expired.value.code == ErrorCode.CV_API_002


def test_track_store_received_ttl_does_not_wipe_zero_based_stream_associator() -> None:
    # Wall clock is ~2026 epoch, stream event timestamps are 0-based (100..5000ms)
    wall_ms = [1_700_000_000_000]
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=None),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(delta_window_ms=120_000),
        clock_ms=lambda: wall_ms[0],
    )
    store = TrackStore(
        track_ttl_ms=60_000,
        clock_ms=lambda: wall_ms[0],
        associator=associator,
    )
    _, emb_b64 = _make_unit_emb(seed=11)
    store.apply_update(_make_update(cam_id="C01", local_id=1, ts_ms=100))
    gid = store.apply_keyframe(_make_keyframe(cam_id="C01", local_id=1, ts_ms=5000, emb_b64=emb_b64))
    assert store.gallery_size == 1

    # Advance wall clock by 10s (well within 60s TTL); event time diff is 1.7e12 ms!
    wall_ms[0] += 10_000
    evicted = store.evict_expired()
    assert evicted == 0
    assert store.active_count == 1
    assert store.gallery_size == 1
    assert store.get_global_track_detail(gid).global_id == gid

    # Advance wall clock past track_ttl_ms (60s) -> evicted by received_ms
    wall_ms[0] += 55_000
    evicted = store.evict_expired()
    assert evicted == 1
    assert store.active_count == 0
    assert store.gallery_size == 0


def test_track_store_releases_lock_before_gallery_network_io() -> None:
    now_ms = [1000]
    store_ref: list[TrackStore] = []
    lock_free_observations: list[tuple[str, bool]] = []

    class SpyGallery(InMemoryVectorGallery):
        def _check_store_lock_free(self, op: str) -> None:
            st = store_ref[0]
            # Verify from a separate thread that st._lock is NOT held by caller thread
            acquired_on_other_thread = [False]

            def probe() -> None:
                got = st._lock.acquire(blocking=False)
                acquired_on_other_thread[0] = got
                if got:
                    st._lock.release()

            t = threading.Thread(target=probe)
            t.start()
            t.join(timeout=2.0)
            lock_free_observations.append((op, acquired_on_other_thread[0]))
            assert acquired_on_other_thread[0] is True, f"TrackStore._lock held during gallery.{op}!"

        def search(self, query_vec, **kwargs):
            self._check_store_lock_free("search")
            return super().search(query_vec, **kwargs)

        def upsert(self, entry):
            self._check_store_lock_free("upsert")
            super().upsert(entry)

        def delete_by_instance_uids(self, uids):
            self._check_store_lock_free("delete_by_instance_uids")
            super().delete_by_instance_uids(uids)

    spy_gallery = SpyGallery()
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=None),
        gallery=spy_gallery,
        clock_ms=lambda: now_ms[0],
    )
    store = TrackStore(track_ttl_ms=500, clock_ms=lambda: now_ms[0], associator=associator)
    store_ref.append(store)

    _, emb_b64 = _make_unit_emb(seed=5)
    store.apply_keyframe(_make_keyframe(cam_id="C01", local_id=1, ts_ms=1000, emb_b64=emb_b64))
    store.apply_closed(
        TrackletClosedEvent(
            cam_id="C01", local_id=1, start_ts_ms=900, end_ts_ms=1100, total_frames=2
        )
    )
    store.search_reid(ReIDSearchRequest(emb_b64=emb_b64, top_k=5))
    now_ms[0] = 2000
    store.evict_expired()

    ops_seen = {op for op, _ in lock_free_observations}
    assert {"search", "upsert", "delete_by_instance_uids"}.issubset(ops_seen)


def test_consumer_logs_cv_mtmc_001_for_corrupt_embedding_not_cv_bus_003() -> None:
    buf = io.StringIO()
    logger = get_logger("central.consumer", stream=buf)
    associator = OnlineMTMCAssociator(st_graph=SpatioTemporalGraph(topology=None))
    store = TrackStore(associator=associator)
    consumer = CentralNATSConsumer(store=store, logger=logger)

    corrupt_payload = {
        "schema_version": "1.0",
        "event_type": "tracklet.keyframe",
        "cam_id": "C01",
        "local_id": 3,
        "cls_name": "car",
        "frame_id": 1,
        "ts_ms": 1000,
        "trigger_reason": "TRACK_BIRTH",
        "quality_score": 0.9,
        "occlusion_iou": 0.0,
        "emb_dim": 512,
        "emb_dtype": "float16",
        "emb_norm": "l2",
        "emb_b64": "not-valid-base64!!!",
    }
    raw_corrupt = json.dumps(corrupt_payload).encode("utf-8")

    # _on_nats_message must not crash, and process_payload returns False
    asyncio.run(consumer._on_nats_message(SimpleNamespace(data=raw_corrupt)))

    logs = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert len(logs) == 1
    assert logs[0]["error_code"] == ErrorCode.CV_MTMC_001.value
    assert not any(entry["error_code"] == ErrorCode.CV_BUS_003.value for entry in logs)

    # Wrong emb_dim also logs CV_MTMC_001
    bad_dim_payload = dict(corrupt_payload, emb_dim=128, emb_b64="AAAA")
    assert consumer.process_payload(json.dumps(bad_dim_payload).encode("utf-8")) is False

    # Valid keyframe still processes cleanly
    _, valid_b64 = _make_unit_emb(seed=3)
    valid_kf = _make_keyframe(cam_id="C01", local_id=3, ts_ms=1100, emb_b64=valid_b64)
    assert consumer.process_payload(valid_kf.model_dump_json().encode("utf-8")) is True
    assert store.gallery_size == 1


def test_central_api_m3_endpoints_health_and_error_codes(tmp_path: Path) -> None:
    # 1. Default app (no topology, no MTMC): topology returns 200 empty, search/reid returns 503 CV_MTMC_002
    app_no_mtmc = create_app(enable_nats=False)
    with TestClient(app_no_mtmc) as client:
        r_topo = client.get("/api/v1/cameras/topology")
        assert r_topo.status_code == 200
        assert r_topo.json() == {
            "schema_version": "1.0",
            "cameras": [],
            "overlap_pairs": [],
            "transition_edges": [],
        }

        _, q_b64 = _make_unit_emb(seed=1)
        r_search_off = client.post("/api/v1/search/reid", json={"emb_b64": q_b64, "top_k": 5})
        assert r_search_off.status_code == 503
        assert r_search_off.json()["error"]["code"] == "CV_MTMC_002"

        r_missing = client.get("/api/v1/tracks/global/G999999")
        assert r_missing.status_code == 404
        assert r_missing.json()["error"]["code"] == "CV_API_002"

    # 2. MTMC-enabled app with topology YAML & spy Qdrant-like gallery
    topo_file = tmp_path / "topology.yaml"
    topo_file.write_text(
        """
cameras:
  C01:
    homography_3x3: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  C02:
    homography_3x3: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
overlap_pairs:
  - [C01, C02]
transition_edges:
  - from_cam: C01
    to_cam: C02
    t_min_ms: 0
    t_max_ms: 5000
    mu_ms: 1000.0
    sigma_ms: 500.0
""".strip(),
        encoding="utf-8",
    )

    class ControllableGallery(InMemoryVectorGallery):
        def __init__(self) -> None:
            super().__init__()
            self.healthy = True

        @property
        def is_healthy(self) -> bool:
            return self.healthy

    topo = CameraTopology.from_yaml(topo_file)
    ctrl_gallery = ControllableGallery()
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topo),
        gallery=ctrl_gallery,
    )
    app_mtmc = create_app(
        enable_nats=False,
        topology_path=topo_file,
        enable_mtmc=True,
        associator=associator,
        offload_blocking=True,
    )
    # Mark consumer as connected to isolate gallery health check in /health
    app_mtmc.state.consumer._nc = SimpleNamespace(is_connected=True)

    _, emb_car_b64 = _make_unit_emb(seed=21)
    _, emb_other_b64 = _make_unit_emb(seed=22)

    with TestClient(app_mtmc) as client:
        # Ingest via NATS callback path (uses asyncio.to_thread when offload_blocking=True)
        kf1 = _make_keyframe(
            cam_id="C01", local_id=1, cls_name="car", ts_ms=1000, world_xy=[1.0, 2.0], emb_b64=emb_car_b64
        )
        kf2 = _make_keyframe(
            cam_id="C02", local_id=2, cls_name="car", ts_ms=1100, world_xy=[1.1, 2.1], emb_b64=emb_car_b64
        )
        kf3 = _make_keyframe(
            cam_id="C01", local_id=3, cls_name="truck", ts_ms=1200, world_xy=[40.0, 40.0], emb_b64=emb_other_b64
        )
        assert client.portal is not None
        for ev in (kf1, kf2, kf3):
            client.portal.call(
                app_mtmc.state.consumer._on_nats_message,
                SimpleNamespace(data=ev.model_dump_json().encode("utf-8")),
            )

        # /health reports real gallery_size=3 and 200 ok
        r_health_ok = client.get("/health")
        assert r_health_ok.status_code == 200
        assert r_health_ok.json()["status"] == "ok"
        assert r_health_ok.json()["gallery_size"] == 3

        # /api/v1/cameras/topology returns configured cameras, overlaps, edges
        r_topo_cfg = client.get("/api/v1/cameras/topology")
        assert r_topo_cfg.status_code == 200
        topo_body = r_topo_cfg.json()
        assert [c["cam_id"] for c in topo_body["cameras"]] == ["C01", "C02"]
        assert topo_body["overlap_pairs"] == [["C01", "C02"]]
        assert len(topo_body["transition_edges"]) == 1

        # /api/v1/tracks/global/{global_id} returns merged track detail
        r_detail = client.get("/api/v1/tracks/global/G000001")
        assert r_detail.status_code == 200
        detail_body = r_detail.json()
        assert detail_body["global_id"] == "G000001"
        assert detail_body["cam_history"] == ["C01", "C02"]
        assert len(detail_body["local_tracklets"]) == 2

        # /api/v1/search/reid 200 OK
        r_search = client.post(
            "/api/v1/search/reid",
            json={"emb_b64": emb_car_b64, "top_k": 5, "cls_name": "car"},
        )
        assert r_search.status_code == 200
        hits = r_search.json()["hits"]
        assert len(hits) == 2
        assert hits[0]["global_id"] == "G000001"
        assert hits[0]["score"] > 0.99

        # /api/v1/search/reid 400 CV_API_001 on bad emb_b64 or until_ms < since_ms
        r_bad_b64 = client.post("/api/v1/search/reid", json={"emb_b64": "bad!!", "top_k": 5})
        assert r_bad_b64.status_code == 400
        assert r_bad_b64.json()["error"]["code"] == "CV_API_001"

        r_bad_range = client.post(
            "/api/v1/search/reid",
            json={"emb_b64": emb_car_b64, "since_ms": 5000, "until_ms": 1000},
        )
        assert r_bad_range.status_code == 400
        assert r_bad_range.json()["error"]["code"] == "CV_API_001"

        # Unhealthy gallery -> /health 503 degraded and /search/reid 503 CV_MTMC_002
        ctrl_gallery.healthy = False
        r_health_deg = client.get("/health")
        assert r_health_deg.status_code == 503
        assert r_health_deg.json()["status"] == "degraded"
        assert r_health_deg.json()["gallery_size"] == 3

        r_search_down = client.post(
            "/api/v1/search/reid",
            json={"emb_b64": emb_car_b64, "top_k": 5},
        )
        assert r_search_down.status_code == 503
        assert r_search_down.json()["error"]["code"] == "CV_MTMC_002"


def test_create_app_closes_owned_qdrant_gallery_on_shutdown(monkeypatch) -> None:
    close_calls: list[str] = []

    class FakeOwnedGallery:
        def __init__(self, *, url: str | None = None, logger=None, auto_connect: bool = True) -> None:
            self.url = url
            self.closed = False

        @property
        def is_healthy(self) -> bool:
            return True

        def size(self) -> int:
            return 0

        def close(self) -> None:
            self.closed = True
            close_calls.append(str(self.url))

    monkeypatch.setattr("central.api.QdrantVectorGallery", FakeOwnedGallery)

    app_owned = create_app(
        enable_nats=False,
        qdrant_url="http://127.0.0.1:6333",
        cleanup_interval_sec=10.0,
    )
    with TestClient(app_owned):
        assert close_calls == []
    assert close_calls == ["http://127.0.0.1:6333"]


def test_store_resets_local_tracklet_status_active_after_concurrent_evict(monkeypatch) -> None:
    now_holder = [1000]
    topo = CameraTopology.from_dict(
        {"cameras": {"C01": {}, "C02": {}}, "overlap_pairs": [["C01", "C02"]], "transition_edges": []}
    )
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topo, use_cross_cam_st=False),
        gallery=InMemoryVectorGallery(),
    )
    store = TrackStore(
        track_ttl_ms=500,
        clock_ms=lambda: now_holder[0],
        associator=associator,
    )
    _, emb_b64 = _make_unit_emb(seed=41)

    store.apply_update(_make_update(cam_id="C01", local_id=1, ts_ms=1000, foot_xy=[1.0, 2.0]))
    gid = store.apply_keyframe(
        _make_keyframe(cam_id="C01", local_id=1, cls_name="car", ts_ms=1000, emb_b64=emb_b64)
    )

    # Second camera keeps the same global_id alive when C01:1 expires by TTL
    now_holder[0] = 1400
    store.apply_update(_make_update(cam_id="C02", local_id=2, ts_ms=1400, foot_xy=[1.0, 2.0]))
    gid_c02 = store.apply_keyframe(
        _make_keyframe(cam_id="C02", local_id=2, cls_name="car", ts_ms=1400, emb_b64=emb_b64)
    )
    assert gid_c02 == gid

    # Simulate concurrent evict_expired() running while apply_keyframe holds no lock across I/O
    orig_process = associator.process_keyframe
    evict_counts: list[int] = []

    def _process_with_concurrent_evict(**kwargs):
        res = orig_process(**kwargs)
        evict_counts.append(store.evict_expired())
        return res

    monkeypatch.setattr(associator, "process_keyframe", _process_with_concurrent_evict)
    now_holder[0] = 1600
    gid2 = store.apply_keyframe(
        _make_keyframe(cam_id="C01", local_id=1, cls_name="car", ts_ms=1600, emb_b64=emb_b64)
    )
    assert gid2 == gid
    assert evict_counts == [1]
    by_cam_after_kf = {
        lt.cam_id: lt.status for lt in store.get_global_track_detail(gid).local_tracklets
    }
    assert by_cam_after_kf == {"C01": "active", "C02": "active"}

    # Same concurrent race during apply_update: C01:1 expired in active_tracks while C02:2 stays alive
    now_holder[0] = 1700
    store.apply_update(_make_update(cam_id="C01", local_id=1, ts_ms=1700, foot_xy=[2.0, 3.0]))
    now_holder[0] = 2000
    store.apply_update(_make_update(cam_id="C02", local_id=2, ts_ms=2000, foot_xy=[1.0, 2.0]))
    orig_observe = associator.observe_tracklet_state
    evict_counts.clear()

    def _observe_with_concurrent_evict(*args, **kwargs):
        orig_observe(*args, **kwargs)
        evict_counts.append(store.evict_expired())

    monkeypatch.setattr(associator, "observe_tracklet_state", _observe_with_concurrent_evict)
    now_holder[0] = 2300
    store.apply_update(_make_update(cam_id="C01", local_id=1, ts_ms=2300, foot_xy=[3.0, 4.0]))
    assert evict_counts == [1]
    by_cam_after_upd = {
        lt.cam_id: lt.status for lt in store.get_global_track_detail(gid).local_tracklets
    }
    assert by_cam_after_upd == {"C01": "active", "C02": "active"}


def test_store_apply_keyframe_restores_active_track_after_concurrent_evict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-camera active track removed mid-apply_keyframe I/O stays active in active_tracks."""
    now_holder = [1000]
    topology = CameraTopology.from_dict(
        {"cameras": {"C01": {}, "C02": {}}, "overlap_pairs": [["C01", "C02"]], "transition_edges": []}
    )
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology, use_cross_cam_st=False),
        gallery=InMemoryVectorGallery(),
    )
    store = TrackStore(
        track_ttl_ms=500,
        clock_ms=lambda: now_holder[0],
        associator=associator,
    )
    _, emb_b64 = _make_unit_emb(seed=52)
    store.apply_update(_make_update(cam_id="C01", local_id=1, ts_ms=1000, foot_xy=[1.0, 2.0]))

    orig_process = associator.process_keyframe
    evict_counts: list[int] = []

    def _process_with_evict(**kwargs):
        gid_out = orig_process(**kwargs)
        evict_counts.append(store.evict_expired())
        return gid_out

    monkeypatch.setattr(associator, "process_keyframe", _process_with_evict)
    now_holder[0] = 1600
    gid = store.apply_keyframe(
        _make_keyframe(cam_id="C01", local_id=1, cls_name="car", ts_ms=1600, emb_b64=emb_b64)
    )

    assert evict_counts == [1]
    assert ("C01", 1) in store.active_tracks
    assert store.active_count == 1
    assert [t.global_id for t in store.query_tracks(status="active")] == [gid]
    assert store.get_global_track_detail(gid).status == "active"


def test_create_app_from_env_defaults_empty_strings_and_invalid_topology(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_keys = (
        "NATS_URL",
        "QDRANT_URL",
        "ENABLE_MTMC",
        "ENABLE_NATS",
        "TOPOLOGY_PATH",
        "TRACK_TTL_MS",
        "STREAM_NAME",
        "SUBJECT_PREFIX",
        "ST_D_MAX_NOMINAL_M",
        "ST_D_MAX_OCCLUDED_M",
        "MTMC_TAU_ONLINE",
    )
    for key in env_keys:
        monkeypatch.delenv(key, raising=False)

    # Preserve M1-M3 defaults on create_app()
    app_default = create_app(enable_nats=False, enable_mtmc=True)
    assert app_default.state.associator.st_graph.d_max_nominal_m == pytest.approx(2.5)
    assert app_default.state.associator.st_graph.d_max_occluded_m == pytest.approx(4.5)
    assert app_default.state.associator.config.tau_online == pytest.approx(0.45)

    # Empty strings for QDRANT_URL and TOPOLOGY_PATH are ignored as None; env defaults 4.5 / 6.5 / 0.55
    monkeypatch.setenv("ENABLE_MTMC", "true")
    monkeypatch.setenv("ENABLE_NATS", "false")
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("TOPOLOGY_PATH", "")
    app_env_defaults = create_app_from_env()
    assert app_env_defaults.state.topology is None
    assert app_env_defaults.state.associator is not None
    assert isinstance(app_env_defaults.state.associator.gallery, InMemoryVectorGallery)
    assert app_env_defaults.state.associator.st_graph.d_max_nominal_m == pytest.approx(4.5)
    assert app_env_defaults.state.associator.st_graph.d_max_occluded_m == pytest.approx(6.5)
    assert app_env_defaults.state.associator.config.tau_online == pytest.approx(0.55)

    # Explicit overrides from env
    topo_file = tmp_path / "topology.yaml"
    topo_file.write_text(
        """
cameras:
  C01:
    homography_3x3: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  C02:
    homography_3x3: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
overlap_pairs:
  - [C01, C02]
transition_edges: []
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("NATS_URL", "nats://nats-env:4222")
    monkeypatch.setenv("STREAM_NAME", "MTMC_ENV")
    monkeypatch.setenv("SUBJECT_PREFIX", "mtmc_env")
    monkeypatch.setenv("TRACK_TTL_MS", "30000")
    monkeypatch.setenv("TOPOLOGY_PATH", str(topo_file))
    monkeypatch.setenv("ST_D_MAX_NOMINAL_M", "3.0")
    monkeypatch.setenv("ST_D_MAX_OCCLUDED_M", "5.0")
    monkeypatch.setenv("MTMC_TAU_ONLINE", "0.6")

    app_env_custom = create_app_from_env()
    assert app_env_custom.state.topology is not None
    assert app_env_custom.state.associator.st_graph.d_max_nominal_m == pytest.approx(3.0)
    assert app_env_custom.state.associator.st_graph.d_max_occluded_m == pytest.approx(5.0)
    assert app_env_custom.state.associator.config.tau_online == pytest.approx(0.6)
    assert app_env_custom.state.store._track_ttl_ms == 30000
    assert app_env_custom.state.consumer._nats_url == "nats://nats-env:4222"
    assert app_env_custom.state.consumer._stream_name == "MTMC_ENV"
    assert app_env_custom.state.consumer._subject_prefix == "mtmc_env"

    # Non-empty nonexistent TOPOLOGY_PATH must fail closed with CV_MTMC_004
    monkeypatch.setenv("TOPOLOGY_PATH", str(tmp_path / "does_not_exist.yaml"))
    with pytest.raises(AppError) as exc_info:
        create_app_from_env()
    assert exc_info.value.code == ErrorCode.CV_MTMC_004


def test_api_metrics_rss_mb_and_keyframe_process_duration_strict_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(enable_nats=False, enable_mtmc=True)
    app.state.consumer._nc = SimpleNamespace(is_connected=True)

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        health_body = r_health.json()
        assert "central_rss_mb" in health_body
        assert isinstance(health_body["central_rss_mb"], float)
        assert health_body["central_rss_mb"] > 0.0

        # Non-keyframe events must NOT increment mtmc_keyframe_process_duration_seconds
        upd = _make_update(cam_id="C01", local_id=1, ts_ms=1000)
        hb = EdgeHeartbeatEvent(
            edge_node_id="edge-01", cam_ids=["C01"], ts_ms=1000, fps=30.0, vram_mb=200.0
        )
        closed = TrackletClosedEvent(
            cam_id="C01", local_id=99, start_ts_ms=900, end_ts_ms=1000, total_frames=2
        )
        assert app.state.consumer.process_payload(upd.model_dump_json().encode("utf-8")) is True
        assert app.state.consumer.process_payload(hb.model_dump_json().encode("utf-8")) is True
        assert app.state.consumer.process_payload(closed.model_dump_json().encode("utf-8")) is True

        r_metrics_before = client.get("/metrics")
        assert r_metrics_before.status_code == 200
        txt_before = r_metrics_before.text
        assert "central_rss_mb " in txt_before
        assert "active_global_tracks " in txt_before
        assert 'central_match_latency_ms_bucket{le="50.0"}' in txt_before
        assert 'central_match_latency_ms_bucket{le="100.0"}' in txt_before
        assert "mtmc_keyframe_process_duration_seconds_count 0.0" in txt_before

        # Keyframe event MUST increment mtmc_keyframe_process_duration_seconds strictly once
        kf = _make_keyframe(cam_id="C01", local_id=1, ts_ms=1100)
        assert app.state.consumer.process_payload(kf.model_dump_json().encode("utf-8")) is True

        r_metrics_after = client.get("/metrics")
        assert r_metrics_after.status_code == 200
        txt_after = r_metrics_after.text
        assert "mtmc_keyframe_process_duration_seconds_count 1.0" in txt_after
        assert 'mtmc_keyframe_process_duration_seconds_bucket{le="0.05"}' in txt_after
        assert 'mtmc_keyframe_process_duration_seconds_bucket{le="1.0"}' in txt_after

    # Verify /proc/self/statm failure falls back cleanly to resource.getrusage
    orig_read_text = Path.read_text

    def _failing_statm_read_text(self: Path, *args, **kwargs) -> str:
        if str(self) == "/proc/self/statm":
            raise OSError("statm unavailable")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _failing_statm_read_text)
    fallback_rss = read_process_rss_mb()
    assert isinstance(fallback_rss, float) and fallback_rss > 0.0


def test_create_app_from_env_mtmc_disabled_ignores_qdrant_and_rejects_invalid_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ENABLE_MTMC=false ignores QDRANT_URL in create_app_from_env() while preserving create_app(qdrant_url=...), and invalid env vars raise ValueError."""
    for key in (
        "NATS_URL",
        "QDRANT_URL",
        "ENABLE_MTMC",
        "ENABLE_NATS",
        "TOPOLOGY_PATH",
        "TRACK_TTL_MS",
        "STREAM_NAME",
        "SUBJECT_PREFIX",
        "ST_D_MAX_NOMINAL_M",
        "ST_D_MAX_OCCLUDED_M",
        "MTMC_TAU_ONLINE",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("ENABLE_NATS", "false")
    monkeypatch.setenv("ENABLE_MTMC", "false")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")

    qdrant_inits: list[str] = []

    class _SpyQdrantGallery:
        def __init__(self, *, url: str, **_kwargs) -> None:
            qdrant_inits.append(url)

    monkeypatch.setattr("central.api.QdrantVectorGallery", _SpyQdrantGallery)

    app_disabled = create_app_from_env()
    assert app_disabled.state.associator is None
    assert qdrant_inits == []

    # Direct create_app(qdrant_url=...) retains its existing auto-enable behavior
    app_direct = create_app(enable_nats=False, qdrant_url="http://127.0.0.1:6333")
    assert app_direct.state.associator is not None
    assert qdrant_inits == ["http://127.0.0.1:6333"]

    # Invalid bool / int / float / NaN / Inf env vars raise ValueError
    monkeypatch.setenv("ENABLE_MTMC", "maybe")
    with pytest.raises(ValueError, match="ENABLE_MTMC"):
        create_app_from_env()
    monkeypatch.setenv("ENABLE_MTMC", "false")

    monkeypatch.setenv("TRACK_TTL_MS", "not-an-int")
    with pytest.raises(ValueError):
        create_app_from_env()
    monkeypatch.delenv("TRACK_TTL_MS")

    for bad_float in ("nan", "inf", "-inf", "not-a-float"):
        monkeypatch.setenv("MTMC_TAU_ONLINE", bad_float)
        with pytest.raises(ValueError):
            create_app_from_env()
