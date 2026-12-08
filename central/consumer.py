"""Single ordered NATS JetStream consumer dispatching edge events to TrackStore."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import nats
import nats.errors
import nats.js.errors as js_errors
from nats.aio.client import Client as NATSClient
from nats.js.api import DeliverPolicy, StorageType, StreamConfig
from nats.js.client import JetStreamContext
from prometheus_client import Counter, Gauge, Histogram
from pydantic import ValidationError

from central.store import TrackStore
from common.errors import ErrorCode
from common.logging import StructuredLogger, get_logger
from common.schemas import EdgeHeartbeatEvent, TrackletClosedEvent, TrackletUpdateEvent

_CLOCK_SKEW_THRESHOLD_MS = 500
_STREAM_MAX_AGE_SEC = 3600
_STREAM_MAX_BYTES = 268_435_456
_RECONNECT_RETRY_SEC = 2.0


def _default_clock_ms() -> int:
    return time.time_ns() // 1_000_000


class CentralNATSConsumer:
    """Consumes mtmc.updates and mtmc.lifecycle via a single ordered JetStream consumer."""

    def __init__(
        self,
        store: TrackStore,
        nats_url: str = "nats://localhost:4222",
        stream_name: str = "MTMC",
        subject_prefix: str = "mtmc",
        logger: StructuredLogger | None = None,
        clock_ms: Callable[[], int] | None = None,
        match_latency_hist: Histogram | None = None,
        active_tracks_gauge: Gauge | None = None,
        consumed_counter: Counter | None = None,
    ) -> None:
        self._store = store
        self._nats_url = nats_url
        self._stream_name = stream_name
        self._subject_prefix = subject_prefix
        self._log = logger if logger is not None else get_logger("central.consumer")
        self._clock_ms = clock_ms if clock_ms is not None else _default_clock_ms
        self._match_latency_hist = match_latency_hist
        self._active_tracks_gauge = active_tracks_gauge
        self._consumed_counter = consumed_counter

        self._nc: NATSClient | None = None
        self._sub: Any = None
        self._stop_event: asyncio.Event | None = None
        self._connect_task: asyncio.Task[None] | None = None

    @property
    def is_connected(self) -> bool:
        """Return True when connected to NATS."""
        return bool(self._nc is not None and self._nc.is_connected)

    async def ensure_stream(self, js: JetStreamContext) -> None:
        """Idempotently verify or create the JetStream stream."""
        try:
            await js.stream_info(self._stream_name)
            return
        except js_errors.NotFoundError:
            pass

        config = StreamConfig(
            name=self._stream_name,
            subjects=[
                f"{self._subject_prefix}.updates",
                f"{self._subject_prefix}.keyframes",
                f"{self._subject_prefix}.lifecycle",
            ],
            storage=StorageType.MEMORY,
            max_age=_STREAM_MAX_AGE_SEC,
            max_bytes=_STREAM_MAX_BYTES,
        )
        await js.add_stream(config=config)

    async def _subscribe_ordered(self, js: JetStreamContext) -> Any:
        """Create the single ordered JetStream subscription with DeliverPolicy.NEW."""
        return await js.subscribe(
            f"{self._subject_prefix}.>",
            stream=self._stream_name,
            ordered_consumer=True,
            deliver_policy=DeliverPolicy.NEW,
            cb=self._on_nats_message,
        )

    async def _connect_once(self) -> None:
        async def _on_disconnected() -> None:
            self._log.warning(
                f"Disconnected from NATS at {self._nats_url}",
                error_code=ErrorCode.CV_BUS_001,
            )

        async def _on_reconnected() -> None:
            self._log.info(f"Reconnected to NATS at {self._nats_url}")

        async def _on_error(exc: Exception) -> None:
            self._log.warning(
                f"NATS client error on {self._nats_url}: {exc}",
                error_code=ErrorCode.CV_BUS_001,
            )

        nc = await nats.connect(
            servers=self._nats_url,
            disconnected_cb=_on_disconnected,
            reconnected_cb=_on_reconnected,
            error_cb=_on_error,
        )
        try:
            js = nc.jetstream()
            await self.ensure_stream(js)
            sub = await self._subscribe_ordered(js)
        except BaseException:
            self._nc = None
            self._sub = None
            with suppress(OSError, nats.errors.Error):
                await nc.close()
            raise
        self._nc = nc
        self._sub = sub

    async def _reconnect_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=_RECONNECT_RETRY_SEC)
                return
            except TimeoutError:
                pass
            if self._stop_event.is_set():
                return
            try:
                await self._connect_once()
                return
            except (OSError, TimeoutError, nats.errors.Error) as exc:
                self._log.warning(
                    f"NATS reconnect failed for {self._nats_url}: {exc}",
                    error_code=ErrorCode.CV_BUS_001,
                )

    async def start(self) -> None:
        """Connect to NATS, ensure stream exists, and subscribe with ordered consumer."""
        self._stop_event = asyncio.Event()
        try:
            await self._connect_once()
        except (OSError, TimeoutError, nats.errors.Error) as exc:
            self._log.warning(
                f"Initial NATS connection failed for {self._nats_url}: {exc}",
                error_code=ErrorCode.CV_BUS_001,
            )
            self._connect_task = asyncio.create_task(self._reconnect_loop())

    async def stop(self) -> None:
        """Stop reconnect attempts, unsubscribe, and close the NATS client."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._connect_task is not None:
            self._connect_task.cancel()
            try:
                await self._connect_task
            except asyncio.CancelledError:
                pass
            self._connect_task = None

        if self._sub is not None:
            try:
                await self._sub.unsubscribe()
            except (nats.errors.Error, OSError):
                pass
            self._sub = None

        if self._nc is not None:
            try:
                await self._nc.close()
            except (nats.errors.Error, OSError):
                pass
            self._nc = None

    async def _on_nats_message(self, msg: Any) -> None:
        self.process_payload(msg.data)

    def _record_metrics(self, latency_ms: float) -> None:
        if self._consumed_counter is not None:
            self._consumed_counter.inc()
        if self._match_latency_hist is not None:
            self._match_latency_hist.observe(latency_ms)
        if self._active_tracks_gauge is not None:
            self._active_tracks_gauge.set(self._store.active_count)

    def process_payload(
        self,
        raw: bytes | str,
        recv_ts_ms: int | None = None,
    ) -> bool:
        """Decode, validate, and dispatch a single JSON event payload to TrackStore."""
        t0 = time.perf_counter()
        try:
            try:
                text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
                payload = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._log.warning(
                    f"Malformed JSON payload dropped: {exc}",
                    error_code=ErrorCode.CV_BUS_003,
                )
                return False

            if not isinstance(payload, dict):
                self._log.warning(
                    "Non-object JSON payload dropped",
                    error_code=ErrorCode.CV_BUS_003,
                )
                return False

            return self._dispatch_dict(payload, recv_ts_ms=recv_ts_ms)
        finally:
            self._record_metrics((time.perf_counter() - t0) * 1000.0)

    def _dispatch_dict(
        self,
        payload: dict[str, Any],
        *,
        recv_ts_ms: int | None,
    ) -> bool:
        cam_id_hint = payload.get("cam_id") if isinstance(payload.get("cam_id"), str) else None
        event_type = payload.get("event_type")

        try:
            if event_type == "tracklet.update":
                ev_update = TrackletUpdateEvent.model_validate(payload)
                self._store.apply_update(ev_update)
                return True
            if event_type == "tracklet.closed":
                ev_closed = TrackletClosedEvent.model_validate(payload)
                self._store.apply_closed(ev_closed)
                return True
            if event_type == "edge.heartbeat":
                ev_hb = EdgeHeartbeatEvent.model_validate(payload)
                central_recv_ms = recv_ts_ms if recv_ts_ms is not None else self._clock_ms()
                skew_ms = self._store.record_heartbeat(ev_hb, recv_ts_ms=central_recv_ms)
                if skew_ms > _CLOCK_SKEW_THRESHOLD_MS:
                    self._log.warning(
                        f"Edge clock skew {skew_ms}ms exceeds {_CLOCK_SKEW_THRESHOLD_MS}ms",
                        error_code=ErrorCode.CV_MTMC_003,
                        context={
                            "edge_node_id": ev_hb.edge_node_id,
                            "skew_ms": skew_ms,
                            "edge_ts_ms": ev_hb.ts_ms,
                            "central_recv_ms": central_recv_ms,
                        },
                    )
                return True

            self._log.warning(
                f"Unknown or unsupported event_type {event_type!r}",
                cam_id=cam_id_hint,
                error_code=ErrorCode.CV_BUS_003,
            )
            return False
        except ValidationError as exc:
            self._log.warning(
                f"Schema validation failed for event_type={event_type!r}: {exc}",
                cam_id=cam_id_hint,
                error_code=ErrorCode.CV_BUS_003,
            )
            return False
