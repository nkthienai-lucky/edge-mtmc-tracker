"""Thread-safe async webhook dispatcher with HMAC-SHA256 signing and exponential retries."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit

import httpx

from common.errors import AppError, ErrorCode
from common.logging import StructuredLogger, get_logger
from common.schemas import AlertItem


def _to_alert_item(alert: AlertItem | Mapping[str, Any] | Any) -> AlertItem:
    if isinstance(alert, AlertItem):
        return alert
    if isinstance(alert, Mapping):
        return AlertItem.model_validate(alert)
    evidence_meta = getattr(alert, "evidence_meta", {})
    return AlertItem(
        alert_id=str(alert.alert_id),
        rule_type=alert.rule_type,
        severity=str(alert.severity),
        global_id=str(alert.global_id),
        cam_id=str(alert.cam_id),
        zone_id=str(alert.zone_id),
        state=getattr(alert, "state", "CONFIRMED"),
        triggered_ts_ms=int(getattr(alert, "triggered_ts_ms", 0)),
        confirmed_ts_ms=int(getattr(alert, "confirmed_ts_ms", 0)),
        acked_ts_ms=getattr(alert, "acked_ts_ms", None),
        ack_note=getattr(alert, "ack_note", None),
        dwell_sec=getattr(alert, "dwell_sec", None),
        evidence_meta=dict(evidence_meta) if isinstance(evidence_meta, Mapping) else {},
    )


class WebhookDispatcher:
    """Loop-safe, thread-safe asynchronous webhook dispatcher with bounded buffer."""

    def __init__(
        self,
        urls: Sequence[str],
        *,
        secret: str | None = None,
        max_retries: int = 3,
        base_backoff_sec: float = 0.2,
        timeout_sec: float = 3.0,
        queue_maxsize: int = 1000,
        transport: httpx.AsyncBaseTransport | None = None,
        on_failure: Callable[[str], None] | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        cleaned = [u.strip() for u in urls if isinstance(u, str) and u.strip()]
        validated_urls: list[str] = []
        for u in dict.fromkeys(cleaned):
            parsed = urlsplit(u)
            if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
                raise AppError(
                    ErrorCode.CV_API_001,
                    f"Invalid webhook URL {u!r}: must use http/https with non-empty host",
                    details={"url": u},
                )
            validated_urls.append(u)
        self._urls: list[str] = validated_urls
        self._secret = secret
        self._max_retries = max(1, int(max_retries))
        self._base_backoff_sec = max(0.0, float(base_backoff_sec))
        self._timeout_sec = max(0.01, float(timeout_sec))
        self._queue_maxsize = max(1, int(queue_maxsize))
        self._transport = transport
        self._on_failure = on_failure
        self._logger = logger if logger is not None else get_logger("central.webhooks")

        self._buf_lock = threading.Lock()
        self._pending: deque[AlertItem] = deque()
        self._stopping = False
        self._dropped_count = 0
        self._failed_count = 0
        self._delivered_count = 0

        # Allocated lazily in start() so module import / create_app() outside an event loop is safe.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._client: httpx.AsyncClient | None = None
        self._worker_task: asyncio.Task[None] | None = None

    @property
    def has_active_targets(self) -> bool:
        """Return True iff at least one webhook target URL is configured."""
        return bool(self._urls)

    @property
    def dropped_count(self) -> int:
        """Number of alerts rejected because the bounded buffer was full."""
        with self._buf_lock:
            return self._dropped_count

    @property
    def failed_count(self) -> int:
        """Number of webhook deliveries that failed after exhausting all retries."""
        with self._buf_lock:
            return self._failed_count

    @property
    def delivered_count(self) -> int:
        """Number of webhook deliveries that succeeded with HTTP status < 400."""
        with self._buf_lock:
            return self._delivered_count

    async def start(self) -> None:
        """Bind to the active event loop and spawn the background worker if targets exist."""
        if not self.has_active_targets:
            return
        if self._worker_task is not None and not self._worker_task.done():
            return

        old_client = self._client
        if old_client is not None:
            self._client = None
            with suppress(Exception):
                await old_client.aclose()

        loop = asyncio.get_running_loop()
        wake_event = asyncio.Event()
        client = httpx.AsyncClient(timeout=self._timeout_sec, transport=self._transport)

        with self._buf_lock:
            self._stopping = False
            self._loop = loop
            self._wake_event = wake_event
            self._client = client
            if self._pending:
                wake_event.set()

        self._worker_task = asyncio.create_task(
            self._worker_loop(), name="central-webhook-dispatcher"
        )

    async def stop(self, timeout_sec: float = 5.0) -> None:
        """Drain pending webhooks, stop the worker task, and close the HTTP client."""
        with self._buf_lock:
            self._stopping = True
            loop = self._loop
            wake_event = self._wake_event

        if wake_event is not None and loop is not None and not loop.is_closed():
            wake_event.set()

        if self._worker_task is not None:
            try:
                await asyncio.wait_for(self._worker_task, timeout=timeout_sec)
            except TimeoutError:
                self._worker_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._worker_task
            self._worker_task = None

        if self._client is not None:
            await self._client.aclose()
            self._client = None

        with self._buf_lock:
            self._wake_event = None
            self._loop = None

    def enqueue(self, alert: AlertItem | Mapping[str, Any] | Any) -> bool:
        """Thread-safely enqueue an alert for async webhook delivery."""
        if not self.has_active_targets:
            return False

        item = _to_alert_item(alert)
        with self._buf_lock:
            if self._stopping:
                return False
            if len(self._pending) >= self._queue_maxsize:
                self._dropped_count += 1
                return False
            self._pending.append(item)
            loop = self._loop
            wake_event = self._wake_event

        if loop is not None and wake_event is not None:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(wake_event.set)
            except RuntimeError:
                pass
        return True

    async def _worker_loop(self) -> None:
        while True:
            batch: list[AlertItem] = []
            with self._buf_lock:
                wake_event = self._wake_event
                if wake_event is not None:
                    # Clear before draining under _buf_lock so concurrent enqueue() wakes next wait.
                    wake_event.clear()
                while self._pending:
                    batch.append(self._pending.popleft())
                stopping = self._stopping

            if batch:
                for alert in batch:
                    await self._dispatch_alert(alert)
                continue

            if stopping or wake_event is None:
                return

            await wake_event.wait()

    def _build_payload_and_headers(self, alert: AlertItem) -> tuple[bytes, dict[str, str]]:
        body_bytes = json.dumps(
            alert.model_dump(mode="json"), separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._secret:
            digest = hmac.new(
                self._secret.encode("utf-8"),
                body_bytes,
                hashlib.sha256,
            ).hexdigest()
            headers["X-Webhook-Signature"] = f"sha256={digest}"
        return body_bytes, headers

    async def _dispatch_alert(self, alert: AlertItem) -> None:
        body_bytes, headers = self._build_payload_and_headers(alert)
        if len(self._urls) == 1:
            await self._deliver_with_retry(alert, self._urls[0], body_bytes, headers)
            return
        await asyncio.gather(
            *(self._deliver_with_retry(alert, url, body_bytes, headers) for url in self._urls),
            return_exceptions=True,
        )

    async def _deliver_with_retry(
        self,
        alert: AlertItem,
        url: str,
        body_bytes: bytes,
        headers: dict[str, str],
    ) -> bool:
        client = self._client
        if client is None:
            return False

        last_status: int | None = None
        last_error: str | None = None

        for attempt in range(self._max_retries):
            try:
                response = await client.post(url, content=body_bytes, headers=headers)
                last_status = response.status_code
                if response.status_code < 400:
                    with self._buf_lock:
                        self._delivered_count += 1
                    return True
                last_error = f"HTTP {response.status_code}"
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
                last_status = None
                last_error = str(exc)

            if attempt + 1 < self._max_retries:
                backoff = self._base_backoff_sec * (2**attempt)
                if backoff > 0.0:
                    await asyncio.sleep(backoff)

        with self._buf_lock:
            self._failed_count += 1

        self._logger.error(
            "Webhook delivery failed after retries",
            cam_id=alert.cam_id,
            error_code=ErrorCode.CV_RULE_003,
            context={
                "alert_id": alert.alert_id,
                "url": url,
                "attempts": self._max_retries,
                "last_status": last_status,
                "error": last_error,
            },
        )
        if self._on_failure is not None:
            with suppress(Exception):
                self._on_failure(alert.alert_id)
        return False
