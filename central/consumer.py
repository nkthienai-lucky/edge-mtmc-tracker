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
from nats.aio.client import Client as NATSClient
from nats.js.api import DeliverPolicy
from nats.js.client import JetStreamContext
from prometheus_client import Counter, Gauge, Histogram
from pydantic import ValidationError

from central.store import TrackStore
from common import nats_utils
from common.errors import AppError, ErrorCode
from common.logging import StructuredLogger, get_logger
from common.nats_utils import ensure_jetstream_stream
from common.schemas import (
    EdgeHeartbeatEvent,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletUpdateEvent,
)

_CLOCK_SKEW_THRESHOLD_MS = 500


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
        offload_blocking: bool = False,
        keyframe_process_duration_hist: Histogram | None = None,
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
        self._offload_blocking = bool(offload_blocking)
        self._keyframe_process_duration_hist = keyframe_process_duration_hist

        self._nc: NATSClient | None = None
        self._sub: Any = None
        self._stop_event: asyncio.Event | None = None
        self._reconnect_task: asyncio.Task[None] | None = None

    @property
    def is_connected(self) -> bool:
        """Return True when connected to NATS."""
        return bool(self._nc is not None and self._nc.is_connected)

    async def ensure_stream(self, js: JetStreamContext) -> None:
        """Idempotently verify or create the JetStream stream."""
        await ensure_jetstream_stream(js, self._stream_name, self._subject_prefix)

    async def _subscribe_ordered(self, js: JetStreamContext) -> Any:
        """Create the single ordered JetStream subscription with DeliverPolicy.NEW."""
        return await js.subscribe(
            f"{self._subject_prefix}.>",
            stream=self._stream_name,
            ordered_consumer=True,
            deliver_policy=DeliverPolicy.NEW,
            cb=self._on_nats_message,
        )

    def _schedule_reconnect(self) -> None:
        if self._stop_event is None or self._stop_event.is_set():
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        self._reconnect_task = asyncio.create_task(self._reconnect_loop())

    async def _connect_once(self) -> None:
        nc: NATSClient | None = None
        closing_in_setup = False

        async def _on_disconnected() -> None:
            self._log.warning(
                f"Disconnected from NATS at {self._nats_url}",
                error_code=ErrorCode.CV_BUS_001,
            )

        async def _on_reconnected() -> None:
            if self._stop_event is not None and self._stop_event.is_set():
                return
            if nc is None or self._nc is not nc:
                return
            self._log.info(f"Reconnected to NATS at {self._nats_url}")
            try:
                js = nc.jetstream()
                await self.ensure_stream(js)
                old_sub = self._sub
                self._sub = None
                if old_sub is not None:
                    with suppress(nats.errors.Error, OSError, TimeoutError):
                        await old_sub.unsubscribe()
                self._sub = await self._subscribe_ordered(js)
            except (OSError, TimeoutError, nats.errors.Error) as exc:
                self._log.warning(
                    f"Failed to restore JetStream ordered consumer after reconnect: {exc}",
                    error_code=ErrorCode.CV_BUS_001,
                )

        async def _on_closed() -> None:
            if closing_in_setup:
                return
            if nc is not None and self._nc is nc:
                self._nc = None
                self._sub = None
            self._log.warning(
                f"NATS connection closed for {self._nats_url}",
                error_code=ErrorCode.CV_BUS_001,
            )
            self._schedule_reconnect()

        async def _on_error(exc: Exception) -> None:
            self._log.warning(
                f"NATS client error on {self._nats_url}: {exc}",
                error_code=ErrorCode.CV_BUS_001,
            )

        nc = await nats.connect(
            servers=self._nats_url,
            allow_reconnect=False,
            connect_timeout=nats_utils.CONNECT_TIMEOUT_SEC,
            disconnected_cb=_on_disconnected,
            reconnected_cb=_on_reconnected,
            closed_cb=_on_closed,
            error_cb=_on_error,
        )
        try:
            js = nc.jetstream()
            await self.ensure_stream(js)
            sub = await self._subscribe_ordered(js)
        except BaseException:
            closing_in_setup = True
            self._nc = None
            self._sub = None
            with suppress(OSError, TimeoutError, nats.errors.Error):
                await nc.close()
            raise
        self._nc = nc
        self._sub = sub

    async def _reconnect_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=nats_utils.RECONNECT_RETRY_SEC
                )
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
            self._schedule_reconnect()

    async def stop(self) -> None:
        """Stop reconnect attempts, unsubscribe, and close the NATS client."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._reconnect_task is not None:
            self._reconnect_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._reconnect_task
            self._reconnect_task = None

        sub = self._sub
        self._sub = None
        nc = self._nc
        self._nc = None

        try:
            if sub is not None:
                with suppress(nats.errors.Error, OSError, TimeoutError):
                    await sub.unsubscribe()
        finally:
            if nc is not None:
                with suppress(nats.errors.Error, OSError, TimeoutError):
                    await nc.close()

    async def _on_nats_message(self, msg: Any) -> None:
        if self._offload_blocking:
            await asyncio.to_thread(self.process_payload, msg.data)
        else:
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
            if event_type == "tracklet.keyframe":
                kf_t0 = time.perf_counter()
                try:
                    ev_kf = TrackletKeyframeEvent.model_validate(payload)
                    self._store.apply_keyframe(ev_kf, recv_ts_ms=recv_ts_ms)
                    return True
                finally:
                    if self._keyframe_process_duration_hist is not None:
                        self._keyframe_process_duration_hist.observe(time.perf_counter() - kf_t0)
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
        except AppError as exc:
            self._log.warning(
                f"MTMC event processing failed for event_type={event_type!r}: {exc.message}",
                cam_id=cam_id_hint,
                error_code=exc.code,
                context=exc.details or None,
            )
            return False
        except ValidationError as exc:
            self._log.warning(
                f"Schema validation failed for event_type={event_type!r}: {exc}",
                cam_id=cam_id_hint,
                error_code=ErrorCode.CV_BUS_003,
            )
            return False
