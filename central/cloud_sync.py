"""Event-driven Central -> Cloudflare Worker CloudSyncBridge with raw-bytes HMAC-SHA256."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, urlsplit

import httpx
import numpy as np

from central.crop_client import (
    fetch_edge_crop_jpeg,
    is_private_or_local_host,
    parse_edge_crop_urls,
    resolve_alert_crop_ref,
    resolve_crop_base_url,
    sanitize_url,
)
from common.errors import AppError, ErrorCode
from common.logging import StructuredLogger, get_logger
from common.schemas import AlertItem, GlobalIDMergedEvent, TopologyResponse
from tracking.reid.embedder import encode_embedding_f16_b64

if TYPE_CHECKING:
    from central.store import TrackStore
    from tracking.mtmc.online_associator import ClosedTrackletSummary

PrivacyMode = Literal["strict", "balanced"]

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_SAFE_EVIDENCE_ID_RE = re.compile(r"[^A-Za-z0-9_-]")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def _default_clock_sec() -> int:
    return int(time.time())


def _default_clock_ms() -> int:
    return time.time_ns() // 1_000_000


def sanitize_evidence_id(raw_id: str) -> str:
    """Sanitize an arbitrary ID into Worker-safe ``[A-Za-z0-9_-]{1,96}``."""
    cleaned = _SAFE_EVIDENCE_ID_RE.sub("_", raw_id)[:96]
    if not cleaned or not _HAS_ALNUM_RE.search(cleaned) or ".." in raw_id:
        return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:32]
    return cleaned


def sign_edge_payload(raw_bytes: bytes, secret: str, ts_sec: int) -> dict[str, str]:
    """Compute Worker-compatible ``X-Edge-Timestamp`` & ``X-Edge-Signature`` on raw bytes."""
    ts_str = str(int(ts_sec))
    signed_input = f"{ts_str}.".encode() + raw_bytes
    digest = hmac.new(
        secret.encode("utf-8"),
        signed_input,
        hashlib.sha256,
    ).hexdigest()
    return {
        "X-Edge-Timestamp": ts_str,
        "X-Edge-Signature": f"sha256={digest}",
    }


def _to_alert_item(alert: AlertItem | Mapping[str, Any]) -> AlertItem:
    if isinstance(alert, AlertItem):
        return alert
    return AlertItem.model_validate(alert)


def _normalize_track_closed_payload(
    payload: Mapping[str, Any] | ClosedTrackletSummary,
    now_ms: int,
) -> dict[str, Any]:
    if isinstance(payload, Mapping):
        data = dict(payload)
    else:
        data = {
            "tracklet_uid": payload.tracklet_instance_uid,
            "global_id": payload.global_id,
            "cam_id": payload.cam_id,
            "local_id": payload.local_id,
            "cls_name": payload.cls_name,
            "start_ts_ms": payload.start_ts_ms,
            "end_ts_ms": payload.end_ts_ms,
            "best_quality_score": payload.best_quality_score,
            "pooled_embedding": (
                list(payload.pooled_embedding)
                if payload.pooled_embedding is not None
                else None
            ),
            "status": "closed",
        }

    if "tracklet_uid" not in data and "tracklet_instance_uid" in data:
        data["tracklet_uid"] = data.pop("tracklet_instance_uid")

    raw_emb = data.pop("pooled_embedding", None)
    if raw_emb is None:
        raw_emb = data.pop("embedding", None)
    if "emb_f16_b64" not in data and raw_emb is not None:
        try:
            arr = np.asarray(raw_emb, dtype=np.float32)
            data["emb_f16_b64"] = encode_embedding_f16_b64(arr, expected_dim=512)
        except ValueError:
            pass

    data.setdefault("status", "closed")
    data.setdefault("updated_ts_ms", data.get("end_ts_ms", now_ms))
    return data


def _normalize_track_merged_payload(
    payload: Mapping[str, Any] | GlobalIDMergedEvent,
    now_ms: int,
) -> dict[str, Any]:
    if isinstance(payload, GlobalIDMergedEvent):
        data = payload.model_dump(mode="json")
    else:
        data = dict(payload)
    data.setdefault("ts_ms", now_ms)
    data.setdefault("updated_ts_ms", data["ts_ms"])
    return data


def _normalize_topology_payload(
    topo: TopologyResponse | Mapping[str, Any],
    now_ms: int,
) -> dict[str, Any]:
    if isinstance(topo, TopologyResponse):
        data = topo.model_dump(mode="json")
    else:
        data = dict(topo)
    data.setdefault("updated_ts_ms", now_ms)
    return data


@dataclass(frozen=True, slots=True)
class CloudSyncConfig:
    """Configuration for event-driven Central -> Cloudflare Worker CloudSyncBridge."""

    cloud_sync_url: str | None = None
    cloud_sync_secret: str | None = None
    privacy_mode: PrivacyMode = "strict"
    allow_public_demo: bool = False
    edge_crop_urls: str | Mapping[str, str] | None = None
    edge_crop_token: str | None = None
    max_retries: int = 3
    base_backoff_sec: float = 0.2
    timeout_sec: float = 5.0
    crop_fetch_timeout_sec: float = 1.5
    queue_maxsize: int = 512
    max_crop_bytes: int = 65_536


@dataclass(slots=True)
class _QueuedSyncItem:
    kind: Literal["alert", "track_closed", "track_merged", "topology"]
    payload: dict[str, Any]
    alert_item: AlertItem | None = None


class CloudSyncBridge:
    """Thread-safe, lock-free asynchronous event-driven bridge to Cloudflare Worker."""

    def __init__(
        self,
        *,
        config: CloudSyncConfig | None = None,
        store: TrackStore | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        crop_transport: httpx.AsyncBaseTransport | None = None,
        logger: StructuredLogger | None = None,
        clock_sec: Callable[[], int] | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._config = config if config is not None else CloudSyncConfig()
        self._store = store
        self._transport = transport
        self._crop_transport = crop_transport if crop_transport is not None else transport
        self._logger = logger if logger is not None else get_logger("central.cloud_sync")
        self._clock_sec = clock_sec if clock_sec is not None else _default_clock_sec
        self._clock_ms = clock_ms if clock_ms is not None else _default_clock_ms

        raw_url = (self._config.cloud_sync_url or "").strip()
        self._base_url: str | None = raw_url.rstrip("/") if raw_url else None
        self._secret: str = (self._config.cloud_sync_secret or "").strip()
        self._max_retries = max(1, int(self._config.max_retries))
        self._base_backoff_sec = max(0.0, float(self._config.base_backoff_sec))
        self._timeout_sec = max(0.1, float(self._config.timeout_sec))
        self._crop_fetch_timeout_sec = max(0.05, float(self._config.crop_fetch_timeout_sec))
        self._queue_maxsize = max(1, int(self._config.queue_maxsize))
        raw_max_crop_bytes = self._config.max_crop_bytes
        if isinstance(raw_max_crop_bytes, bool) or not isinstance(raw_max_crop_bytes, int):
            raise TypeError(
                f"max_crop_bytes must be a positive integer, got {raw_max_crop_bytes!r}"
            )
        if raw_max_crop_bytes <= 0:
            raise ValueError(f"max_crop_bytes must be > 0, got {raw_max_crop_bytes!r}")
        self._max_crop_bytes = raw_max_crop_bytes

        self._default_crop_url, self._per_cam_crop_urls = parse_edge_crop_urls(
            self._config.edge_crop_urls
        )

        self._enabled = False
        if self._base_url:
            try:
                self.validate_privacy()
                self._enabled = True
            except AppError as exc:
                self._logger.warning(
                    exc.message,
                    error_code=ErrorCode.CV_CLOUD_001,
                    context={"url": sanitize_url(self._base_url)},
                )

        self._buf_lock = threading.Lock()
        self._pending: deque[_QueuedSyncItem] = deque()
        self._stopping = False
        self._in_flight = False
        self._dropped_count = 0
        self._delivered_count = 0
        self._failed_count = 0
        self._r2_enabled: bool | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._drain_event: asyncio.Event | None = None
        self._client: httpx.AsyncClient | None = None
        self._crop_client: httpx.AsyncClient | None = None
        self._worker_task: asyncio.Task[None] | None = None

    @property
    def enabled(self) -> bool:
        """Return True iff CloudSyncBridge is configured and passed Privacy Gate."""
        return self._enabled

    @property
    def dropped_count(self) -> int:
        """Number of events dropped because the bounded buffer reached capacity."""
        with self._buf_lock:
            return self._dropped_count

    @property
    def delivered_count(self) -> int:
        """Number of JSON sync events delivered with HTTP status < 400."""
        with self._buf_lock:
            return self._delivered_count

    @property
    def failed_count(self) -> int:
        """Number of JSON sync events that failed permanently or exhausted retries."""
        with self._buf_lock:
            return self._failed_count

    @property
    def r2_enabled(self) -> bool | None:
        """Observed Worker R2 availability (None until detected, False after 501)."""
        return self._r2_enabled

    def validate_privacy(self) -> None:
        """Enforce CV_CLOUD_001 privacy rules before any outbound Cloud sync."""
        if not self._base_url:
            return
        parsed = urlsplit(self._base_url)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.netloc:
            safe_url = sanitize_url(self._base_url)
            raise AppError(
                ErrorCode.CV_CLOUD_001,
                f"Invalid CLOUD_SYNC_URL {safe_url!r}: must use http/https with non-empty host",
                details={"url": safe_url},
            )
        if self._config.privacy_mode != "strict":
            return
        if scheme != "https" and not is_private_or_local_host(self._base_url):
            safe_url = sanitize_url(self._base_url)
            raise AppError(
                ErrorCode.CV_CLOUD_001,
                f"Non-HTTPS external CLOUD_SYNC_URL {safe_url!r} blocked under PRIVACY_MODE=strict",
                details={"url": safe_url},
            )
        if not self._secret:
            raise AppError(
                ErrorCode.CV_CLOUD_001,
                "CLOUD_SYNC_SECRET must be non-empty under PRIVACY_MODE=strict",
            )

    def _enqueue_item(self, item: _QueuedSyncItem) -> bool:
        if not self._enabled:
            return False
        with self._buf_lock:
            if self._stopping:
                return False
            if len(self._pending) >= self._queue_maxsize:
                self._dropped_count += 1
                return False
            self._pending.append(item)
            loop = self._loop
            wake_event = self._wake_event

        if loop is not None and not loop.is_closed() and wake_event is not None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(wake_event.set)
        return True

    def enqueue_alert(self, alert: AlertItem | Mapping[str, Any]) -> bool:
        """Thread-safely enqueue an alert create/update/resolve/verdict event."""
        if not self._enabled:
            return False
        item = _to_alert_item(alert)
        payload = item.model_dump(mode="json")
        now_ms = self._clock_ms()
        acked = item.acked_ts_ms or 0
        payload["updated_ts_ms"] = max(now_ms, int(item.confirmed_ts_ms), int(acked))
        return self._enqueue_item(
            _QueuedSyncItem(kind="alert", payload=payload, alert_item=item)
        )

    def enqueue_track_closed(
        self, payload: Mapping[str, Any] | ClosedTrackletSummary
    ) -> bool:
        """Thread-safely enqueue a closed tracklet (encoding 512-dim f16 Base64)."""
        if not self._enabled:
            return False
        data = _normalize_track_closed_payload(payload, self._clock_ms())
        return self._enqueue_item(_QueuedSyncItem(kind="track_closed", payload=data))

    def enqueue_track_merged(
        self, payload: Mapping[str, Any] | GlobalIDMergedEvent
    ) -> bool:
        """Thread-safely enqueue a global ID merge or provisional rebind event."""
        if not self._enabled:
            return False
        data = _normalize_track_merged_payload(payload, self._clock_ms())
        return self._enqueue_item(_QueuedSyncItem(kind="track_merged", payload=data))

    def enqueue_topology(self, topo: TopologyResponse | Mapping[str, Any]) -> bool:
        """Thread-safely enqueue camera topology and ROI definitions."""
        if not self._enabled:
            return False
        data = _normalize_topology_payload(topo, self._clock_ms())
        return self._enqueue_item(_QueuedSyncItem(kind="topology", payload=data))

    async def start(self) -> None:
        """Bind to active event loop and spawn background sync worker when enabled."""
        if not self._enabled:
            return
        if self._worker_task is not None and not self._worker_task.done():
            return

        for old_attr in ("_client", "_crop_client"):
            old_client = getattr(self, old_attr)
            if old_client is not None:
                setattr(self, old_attr, None)
                with suppress(Exception):
                    await old_client.aclose()

        loop = asyncio.get_running_loop()
        wake_event = asyncio.Event()
        drain_event = asyncio.Event()
        client = httpx.AsyncClient(timeout=self._timeout_sec, transport=self._transport)
        crop_client = httpx.AsyncClient(
            timeout=self._crop_fetch_timeout_sec, transport=self._crop_transport
        )

        with self._buf_lock:
            self._stopping = False
            self._in_flight = False
            self._loop = loop
            self._wake_event = wake_event
            self._drain_event = drain_event
            self._client = client
            self._crop_client = crop_client
            if self._pending:
                drain_event.clear()
                wake_event.set()
            else:
                drain_event.set()

        self._worker_task = asyncio.create_task(
            self._worker_loop(), name="central-cloud-sync-bridge"
        )

    async def flush(self, timeout_sec: float = 5.0) -> bool:
        """Wait until all currently queued sync items are processed."""
        if not self._enabled:
            return True
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, float(timeout_sec))
        while True:
            with self._buf_lock:
                if not self._pending and not self._in_flight:
                    return True
                drain_event = self._drain_event
                wake_event = self._wake_event
                if drain_event is None:
                    return False
                drain_event.clear()
                if wake_event is not None:
                    wake_event.set()
            remaining = deadline - loop.time()
            if remaining <= 0.0:
                with self._buf_lock:
                    return not self._pending and not self._in_flight
            try:
                await asyncio.wait_for(drain_event.wait(), timeout=remaining)
            except TimeoutError:
                with self._buf_lock:
                    return not self._pending and not self._in_flight

    async def stop(self, timeout_sec: float = 5.0) -> None:
        """Drain pending events, stop the background worker, and close HTTP clients."""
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

        for client_attr in ("_client", "_crop_client"):
            client = getattr(self, client_attr)
            if client is not None:
                with suppress(Exception):
                    await client.aclose()
                setattr(self, client_attr, None)

        with self._buf_lock:
            self._wake_event = None
            self._drain_event = None
            self._loop = None

    async def _worker_loop(self) -> None:
        while True:
            batch: list[_QueuedSyncItem] = []
            with self._buf_lock:
                wake_event = self._wake_event
                drain_event = self._drain_event
                if wake_event is not None:
                    wake_event.clear()
                while self._pending:
                    batch.append(self._pending.popleft())
                if batch:
                    self._in_flight = True
                    if drain_event is not None:
                        drain_event.clear()
                stopping = self._stopping

            if batch:
                try:
                    for item in batch:
                        try:
                            await self._dispatch_item(item)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            with self._buf_lock:
                                self._failed_count += 1
                            self._logger.error(
                                "Unexpected error in CloudSyncBridge worker",
                                error_code=ErrorCode.CV_CLOUD_001,
                                context={"kind": item.kind, "error": str(exc)},
                            )
                finally:
                    with self._buf_lock:
                        self._in_flight = False
                        if not self._pending and drain_event is not None:
                            drain_event.set()
                continue

            if stopping or wake_event is None:
                return

            await wake_event.wait()

    async def _dispatch_item(self, item: _QueuedSyncItem) -> None:
        endpoint_map = {
            "alert": "/api/v1/ingest/alert",
            "track_closed": "/api/v1/ingest/track-closed",
            "track_merged": "/api/v1/ingest/track-merged",
            "topology": "/api/v1/ingest/topology",
        }
        path = endpoint_map[item.kind]
        raw_bytes = json.dumps(item.payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ok = await self._post_signed_with_retry(
            path,
            raw_bytes,
            content_type="application/json",
            count_delivery=True,
        )
        if ok and item.kind == "alert" and item.alert_item is not None and item.alert_item.state == "CONFIRMED":
            await self._upload_alert_crop(item.alert_item)

    async def _upload_alert_crop(self, alert: AlertItem) -> None:
        crop_base_url = resolve_crop_base_url(
            alert.cam_id, self._default_crop_url, self._per_cam_crop_urls
        )
        if not crop_base_url or self._crop_client is None:
            return
        crop_ref = await resolve_alert_crop_ref(self._store, alert)
        if crop_ref is None:
            return
        crop_cam, crop_lid, crop_fid = crop_ref
        cam_base_url = (
            resolve_crop_base_url(crop_cam, self._default_crop_url, self._per_cam_crop_urls)
            or crop_base_url
        )
        redact = self._config.privacy_mode == "strict" and not self._config.allow_public_demo
        crop_jpeg = await fetch_edge_crop_jpeg(
            self._crop_client,
            cam_base_url,
            crop_cam,
            crop_lid,
            crop_fid,
            edge_crop_token=self._config.edge_crop_token,
            redact=redact,
            timeout_sec=self._crop_fetch_timeout_sec,
        )
        if not crop_jpeg:
            return
        if self._r2_enabled is False and len(crop_jpeg) > self._max_crop_bytes:
            self._logger.warning(
                "Skipping cloud crop upload: JPEG exceeds D1 fallback max_crop_bytes",
                cam_id=alert.cam_id,
                context={"alert_id": alert.alert_id, "size_bytes": len(crop_jpeg)},
            )
            return

        safe_id = sanitize_evidence_id(alert.alert_id)
        path = (
            f"/api/v1/ingest/evidence/crop/{quote(safe_id, safe='')}"
            f"?target_id={quote(alert.alert_id, safe='')}"
        )
        extra_headers: dict[str, str] = {}
        try:
            alert.alert_id.encode("ascii")
            extra_headers["X-Edge-Target-Id"] = alert.alert_id
        except UnicodeEncodeError:
            pass
        await self._post_signed_with_retry(
            path,
            crop_jpeg,
            content_type="image/jpeg",
            extra_headers=extra_headers,
            count_delivery=False,
        )

    async def _post_signed_with_retry(
        self,
        path: str,
        raw_bytes: bytes,
        *,
        content_type: str,
        extra_headers: Mapping[str, str] | None = None,
        count_delivery: bool = True,
    ) -> bool:
        client = self._client
        if client is None or self._base_url is None:
            return False

        url = f"{self._base_url}{path}"
        last_status: int | None = None
        last_error: str | None = None

        for attempt in range(self._max_retries):
            headers = {"Content-Type": content_type}
            if extra_headers:
                headers.update(extra_headers)
            if self._secret:
                headers.update(sign_edge_payload(raw_bytes, self._secret, self._clock_sec()))

            try:
                resp = await client.post(url, content=raw_bytes, headers=headers)
                last_status = resp.status_code
                if resp.status_code < 400:
                    if count_delivery:
                        with self._buf_lock:
                            self._delivered_count += 1
                    return True

                last_error = f"HTTP {resp.status_code}"
                if resp.status_code == 501:
                    self._maybe_mark_r2_disabled(resp)
                if resp.status_code not in _RETRYABLE_STATUS_CODES:
                    break
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
                last_status = None
                last_error = str(exc)

            if attempt + 1 < self._max_retries:
                backoff = self._base_backoff_sec * (2**attempt)
                if backoff > 0.0:
                    await asyncio.sleep(backoff)

        if count_delivery:
            with self._buf_lock:
                self._failed_count += 1

        self._logger.warning(
            "Cloud sync request failed",
            error_code=ErrorCode.CV_CLOUD_001,
            context={
                "url": sanitize_url(url),
                "last_status": last_status,
                "error": last_error,
            },
        )
        return False

    def _maybe_mark_r2_disabled(self, resp: httpx.Response) -> None:
        try:
            body = resp.json()
        except ValueError:
            return
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("code") == "CV_CLOUD_R2_DISABLED":
                self._r2_enabled = False
