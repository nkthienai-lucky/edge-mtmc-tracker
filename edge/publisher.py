"""NATS JetStream publisher with 5 Hz latest-frame coalescing and critical lifecycle ring buffer."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
from typing import Any

import nats
import nats.errors
import nats.js.errors as js_errors
from nats.aio.client import Client as NATSClient
from nats.js.client import JetStreamContext
from prometheus_client import Counter

from common import nats_utils
from common.errors import ErrorCode
from common.logging import StructuredLogger, get_logger
from common.nats_utils import ensure_jetstream_stream
from common.schemas import (
    EdgeHeartbeatEvent,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletUpdateEvent,
)

_CRITICAL_BUFFER_MAXLEN = 200
_DEFAULT_PUBLISH_TIMEOUT_SEC = 0.5


class EdgeNATSPublisher:
    """Publishes coalesced 5 Hz updates and bounded non-coalesced critical lifecycle events."""

    def __init__(
        self,
        nats_url: str = "nats://localhost:4222",
        stream_name: str = "MTMC",
        subject_prefix: str = "mtmc",
        logger: StructuredLogger | None = None,
        payload_bytes_counter: Counter | None = None,
        publish_timeout_sec: float = _DEFAULT_PUBLISH_TIMEOUT_SEC,
    ) -> None:
        self._nats_url = nats_url
        self._stream_name = stream_name
        self._subject_prefix = subject_prefix
        self._log = logger if logger is not None else get_logger("edge.publisher")
        self._payload_bytes_counter = payload_bytes_counter
        self._publish_timeout_sec = float(publish_timeout_sec)

        self.latest_update: dict[str, TrackletUpdateEvent] = {}
        self._critical_queue: deque[tuple[str, bytes]] = deque(maxlen=_CRITICAL_BUFFER_MAXLEN)
        self._pending_heartbeat: EdgeHeartbeatEvent | None = None

        self._nc: NATSClient | None = None
        self._js: JetStreamContext | None = None
        self._stop_event: asyncio.Event | None = None
        self._reconnect_task: asyncio.Task[None] | None = None

    @property
    def is_connected(self) -> bool:
        """Return True when the underlying NATS connection is active."""
        return bool(self._nc is not None and self._nc.is_connected)

    @property
    def pending_critical_count(self) -> int:
        """Return count of buffered critical lifecycle events awaiting delivery."""
        return len(self._critical_queue)

    async def ensure_stream(self, js: JetStreamContext) -> None:
        """Idempotently verify or create the JetStream stream."""
        await ensure_jetstream_stream(js, self._stream_name, self._subject_prefix)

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
            if self._js is not None:
                with suppress(OSError, TimeoutError, nats.errors.Error):
                    await self.ensure_stream(self._js)

        async def _on_closed() -> None:
            if closing_in_setup:
                return
            if nc is not None and self._nc is nc:
                self._nc = None
                self._js = None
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
            self._nc = nc
            self._js = js
        except BaseException:
            closing_in_setup = True
            self._nc = None
            self._js = None
            with suppress(OSError, TimeoutError, nats.errors.Error):
                await nc.close()
            raise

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

    async def connect(self) -> None:
        """Connect to NATS JetStream, scheduling background retries on transient failure."""
        self._stop_event = asyncio.Event()
        try:
            await self._connect_once()
        except (OSError, TimeoutError, nats.errors.Error) as exc:
            self._log.warning(
                f"Initial NATS connection failed for {self._nats_url}: {exc}",
                error_code=ErrorCode.CV_BUS_001,
            )
            self._schedule_reconnect()

    async def close(self) -> None:
        """Stop reconnect retries and close the NATS client cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        try:
            if self._reconnect_task is not None:
                self._reconnect_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._reconnect_task
                self._reconnect_task = None
        finally:
            nc = self._nc
            self._nc = None
            self._js = None
            if nc is not None:
                with suppress(OSError, TimeoutError, nats.errors.Error):
                    await nc.close()

    def stage_update(self, ev: TrackletUpdateEvent) -> None:
        """Overwrite the per-camera coalesced slot with the latest TrackletUpdateEvent."""
        self.latest_update[ev.cam_id] = ev

    def queue_keyframe(self, ev: TrackletKeyframeEvent) -> None:
        """Buffer a non-coalesced TrackletKeyframeEvent onto the shared critical FIFO."""
        subject = f"{self._subject_prefix}.keyframes"
        payload = ev.model_dump_json().encode("utf-8")
        self._critical_queue.append((subject, payload))

    def queue_closed(self, ev: TrackletClosedEvent) -> None:
        """Strip ev.local_id from staged updates and buffer critical TrackletClosedEvent."""
        staged = self.latest_update.get(ev.cam_id)
        if staged is not None:
            remaining = [obj for obj in staged.objects if obj.local_id != ev.local_id]
            if len(remaining) != len(staged.objects):
                self.latest_update[ev.cam_id] = staged.model_copy(update={"objects": remaining})

        subject = f"{self._subject_prefix}.lifecycle"
        payload = ev.model_dump_json().encode("utf-8")
        self._critical_queue.append((subject, payload))

    def queue_heartbeat(self, ev: EdgeHeartbeatEvent) -> None:
        """Stage the latest edge heartbeat without occupying critical tracklet buffer slots."""
        self._pending_heartbeat = ev

    async def _publish_bytes(
        self,
        subject: str,
        payload: bytes,
        *,
        context: dict[str, Any] | None = None,
    ) -> bool:
        if not self.is_connected or self._js is None:
            self._log.warning(
                f"NATS disconnected; skipping/buffering publish to {subject}",
                error_code=ErrorCode.CV_BUS_001,
                context=context,
            )
            return False

        try:
            try:
                await asyncio.wait_for(
                    self._js.publish(subject, payload),
                    timeout=self._publish_timeout_sec,
                )
            except js_errors.NoStreamResponseError:
                await asyncio.wait_for(
                    self.ensure_stream(self._js),
                    timeout=self._publish_timeout_sec,
                )
                await asyncio.wait_for(
                    self._js.publish(subject, payload),
                    timeout=self._publish_timeout_sec,
                )
        except (TimeoutError, OSError, nats.errors.Error) as exc:
            self._log.warning(
                f"Failed to publish to {subject} on {self._nats_url}: {exc}",
                error_code=ErrorCode.CV_BUS_001,
                context=context,
            )
            return False

        if self._payload_bytes_counter is not None:
            self._payload_bytes_counter.inc(len(payload))
        return True

    async def flush_updates(self) -> None:
        """Flush staged updates, critical lifecycle events, and pending heartbeat to NATS."""
        updates_subject = f"{self._subject_prefix}.updates"
        publish_failed = False
        for cam_id in list(self.latest_update):
            ev = self.latest_update.pop(cam_id)
            if publish_failed or not ev.objects:
                continue
            payload = ev.model_dump_json().encode("utf-8")
            if not await self._publish_bytes(updates_subject, payload, context={"cam_id": cam_id}):
                publish_failed = True

        if publish_failed:
            return

        while self._critical_queue:
            item = self._critical_queue[0]
            subject, payload = item
            ok = await self._publish_bytes(subject, payload)
            if not ok:
                return
            if self._critical_queue and self._critical_queue[0] is item:
                self._critical_queue.popleft()

        if self._pending_heartbeat is not None:
            hb = self._pending_heartbeat
            self._pending_heartbeat = None
            hb_subject = f"{self._subject_prefix}.lifecycle"
            hb_payload = hb.model_dump_json().encode("utf-8")
            await self._publish_bytes(hb_subject, hb_payload)
