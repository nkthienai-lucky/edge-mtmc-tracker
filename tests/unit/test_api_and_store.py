"""Unit tests for central.store, central.consumer, and central.api."""

from __future__ import annotations

import asyncio
import io
import json
import time
from types import SimpleNamespace

import nats.errors
import nats.js.errors as js_errors
import pytest
from fastapi.testclient import TestClient
from nats.js.api import DeliverPolicy, StorageType

from central.api import create_app
from central.consumer import CentralNATSConsumer
from central.store import TrackStore
from common.errors import ErrorCode
from common.logging import get_logger
from common.schemas import EdgeHeartbeatEvent, TrackletClosedEvent, TrackletUpdateEvent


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
