"""Pure-httpx Grafana Cloud OTLP/HTTP Protobuf-JSON metrics exporter."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

from central.crop_client import is_private_or_local_host, sanitize_url
from common.errors import AppError, ErrorCode
from common.logging import StructuredLogger, get_logger, scrub_secrets

PrivacyMode = Literal["strict", "balanced"]

_SUM_METRIC_NAMES: frozenset[str] = frozenset(
    {
        "central_alerts_total",
        "central_false_positives_total",
        "central_rule_storm_mutes_total",
        "central_webhook_failures_total",
        "nats_messages_consumed_total",
        "cloud_sync_delivered_total",
        "cloud_sync_failed_total",
    }
)


def _default_clock_ns() -> int:
    return time.time_ns()


def normalize_otlp_metrics_url(endpoint: str) -> str:
    """Normalize an OTLP base or ``/v1/metrics`` URL without duplicating ``/v1/metrics``."""
    parsed = urlsplit(endpoint.strip())
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1/metrics"):
        path = f"{path}/v1/metrics" if path else "/v1/metrics"
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


def _is_sum_metric(name: str) -> bool:
    return name in _SUM_METRIC_NAMES or name.endswith("_total")


def _build_otlp_payload(
    snapshot: Mapping[str, int | float],
    *,
    start_time_unix_nano: str,
    time_unix_nano: str,
    service_name: str,
) -> dict[str, Any] | None:
    metrics_out: list[dict[str, Any]] = []
    for name, raw_val in snapshot.items():
        if isinstance(raw_val, bool):
            continue
        dp: dict[str, Any] = {"timeUnixNano": time_unix_nano}
        if isinstance(raw_val, int):
            dp["asInt"] = str(raw_val)
        elif isinstance(raw_val, float):
            if not math.isfinite(raw_val):
                continue
            dp["asDouble"] = float(raw_val)
        else:
            continue

        if _is_sum_metric(name):
            dp["startTimeUnixNano"] = start_time_unix_nano
            metrics_out.append(
                {
                    "name": name,
                    "sum": {
                        "aggregationTemporality": 2,
                        "isMonotonic": True,
                        "dataPoints": [dp],
                    },
                }
            )
        else:
            metrics_out.append(
                {
                    "name": name,
                    "gauge": {
                        "dataPoints": [dp],
                    },
                }
            )

    if not metrics_out:
        return None

    return {
        "resourceMetrics": [
            {
                "resource": {
                    "attributes": [
                        {
                            "key": "service.name",
                            "value": {"stringValue": service_name},
                        }
                    ]
                },
                "scopeMetrics": [
                    {
                        "scope": {
                            "name": "central.otlp_exporter",
                            "version": "1.0",
                        },
                        "metrics": metrics_out,
                    }
                ],
            }
        ]
    }


@dataclass(frozen=True, slots=True)
class GrafanaOtlpConfig:
    """Configuration for pure-httpx Grafana Cloud OTLP/HTTP JSON metrics export."""

    endpoint: str | None = None
    instance_id: str | None = None
    api_token: str | None = None
    interval_sec: float = 15.0
    timeout_sec: float = 5.0
    privacy_mode: PrivacyMode = "strict"
    service_name: str = "edge-mtmc-central"


def _validate_positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number > 0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return val


class GrafanaOtlpExporter:
    """Periodic async OTLP/HTTP Protobuf-JSON exporter with Privacy Gate and thread offload."""

    def __init__(
        self,
        *,
        config: GrafanaOtlpConfig | None = None,
        snapshot_fn: Callable[[], Mapping[str, int | float]] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        logger: StructuredLogger | None = None,
        clock_ns: Callable[[], int] | None = None,
    ) -> None:
        self._config = config if config is not None else GrafanaOtlpConfig()
        self._interval_sec = _validate_positive_float(self._config.interval_sec, "interval_sec")
        self._timeout_sec = _validate_positive_float(self._config.timeout_sec, "timeout_sec")
        self._snapshot_fn = snapshot_fn
        self._transport = transport
        self._logger = logger if logger is not None else get_logger("central.otlp_exporter")
        self._clock_ns = clock_ns if clock_ns is not None else _default_clock_ns

        raw_endpoint = (self._config.endpoint or "").strip()
        self._raw_endpoint: str | None = raw_endpoint if raw_endpoint else None
        self._metrics_url: str | None = None
        self._instance_id = (self._config.instance_id or "").strip() or None
        self._api_token = (self._config.api_token or "").strip() or None
        self._service_name = (self._config.service_name or "").strip() or "edge-mtmc-central"
        self._start_time_unix_nano = str(int(self._clock_ns()))

        self._enabled = False
        if raw_endpoint:
            try:
                self._metrics_url = normalize_otlp_metrics_url(raw_endpoint)
                self.validate_privacy()
                self._enabled = True
            except (AppError, ValueError) as exc:
                self._metrics_url = None
                self._logger.warning(
                    str(exc),
                    error_code=ErrorCode.CV_CLOUD_001,
                    context={"url": sanitize_url(raw_endpoint)},
                )

        self._lock = threading.Lock()
        self._delivered_count = 0
        self._failed_count = 0

        self._stop_event: asyncio.Event | None = None
        self._client: httpx.AsyncClient | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def enabled(self) -> bool:
        """Return True iff OTLP endpoint is configured and passed Privacy Gate."""
        return self._enabled

    @property
    def delivered_count(self) -> int:
        """Total number of OTLP batches accepted with HTTP status < 400."""
        with self._lock:
            return self._delivered_count

    @property
    def failed_count(self) -> int:
        """Total number of OTLP export attempts that failed."""
        with self._lock:
            return self._failed_count

    def validate_privacy(self) -> None:
        """Enforce CV_CLOUD_001 privacy rules before any outbound OTLP export."""
        if self._raw_endpoint is None:
            return
        target_url = self._metrics_url
        if target_url is None:
            try:
                target_url = normalize_otlp_metrics_url(self._raw_endpoint)
            except ValueError as exc:
                safe_url = sanitize_url(self._raw_endpoint)
                raise AppError(
                    ErrorCode.CV_CLOUD_001,
                    f"Malformed GRAFANA_OTLP_ENDPOINT {safe_url!r}: {exc}",
                    details={"url": safe_url},
                ) from exc
        parsed = urlsplit(target_url)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.netloc:
            safe_url = sanitize_url(target_url)
            raise AppError(
                ErrorCode.CV_CLOUD_001,
                f"Invalid GRAFANA_OTLP_ENDPOINT {safe_url!r}: must use http/https with host",
                details={"url": safe_url},
            )
        if self._config.privacy_mode != "strict":
            return
        if scheme != "https" and not is_private_or_local_host(target_url):
            safe_url = sanitize_url(target_url)
            raise AppError(
                ErrorCode.CV_CLOUD_001,
                f"Non-HTTPS external GRAFANA_OTLP_ENDPOINT {safe_url!r} blocked under PRIVACY_MODE=strict",
                details={"url": safe_url},
            )

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_token:
            if self._instance_id:
                creds = f"{self._instance_id}:{self._api_token}".encode()
                encoded = base64.b64encode(creds).decode("ascii")
                headers["Authorization"] = f"Basic {encoded}"
            else:
                headers["Authorization"] = f"Bearer {self._api_token}"
        return headers

    async def start(self) -> None:
        """Start periodic background OTLP export task when enabled."""
        if not self._enabled:
            return
        if self._task is not None and not self._task.done():
            return
        if self._client is not None:
            with suppress(Exception):
                await self._client.aclose()
            self._client = None

        self._stop_event = asyncio.Event()
        self._client = httpx.AsyncClient(timeout=self._timeout_sec, transport=self._transport)
        self._task = asyncio.create_task(
            self._export_loop(), name="central-grafana-otlp-exporter"
        )

    async def stop(self, timeout_sec: float = 5.0) -> None:
        """Stop background OTLP exporter and close its HTTP client cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        try:
            if self._task is not None:
                try:
                    await asyncio.wait_for(self._task, timeout=timeout_sec)
                except TimeoutError:
                    self._task.cancel()
                    with suppress(asyncio.CancelledError):
                        await self._task
        finally:
            self._task = None
            self._stop_event = None
            if self._client is not None:
                client = self._client
                self._client = None
                with suppress(Exception):
                    await client.aclose()

    async def _export_loop(self) -> None:
        stop_event = self._stop_event
        if stop_event is None:
            return
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._interval_sec)
                return
            except TimeoutError:
                pass
            try:
                await self.export_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._failed_count += 1
                self._logger.warning(
                    "Unexpected error in Grafana OTLP export loop",
                    error_code=ErrorCode.CV_CLOUD_001,
                    context={"error": scrub_secrets(str(exc))},
                )

    async def export_once(self) -> bool:
        """Collect metrics via ``asyncio.to_thread`` and POST one OTLP JSON batch."""
        if not self._enabled or self._metrics_url is None or self._snapshot_fn is None:
            return False

        client = self._client
        close_after = False
        try:
            snapshot = await asyncio.to_thread(self._snapshot_fn)
            now_ns = str(int(self._clock_ns()))
            payload = _build_otlp_payload(
                snapshot,
                start_time_unix_nano=self._start_time_unix_nano,
                time_unix_nano=now_ns,
                service_name=self._service_name,
            )
            if payload is None:
                return False

            raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            if client is None:
                client = httpx.AsyncClient(timeout=self._timeout_sec, transport=self._transport)
                close_after = True

            resp = await client.post(
                self._metrics_url,
                content=raw_bytes,
                headers=self._build_headers(),
            )
            if resp.status_code < 400:
                with self._lock:
                    self._delivered_count += 1
                return True

            with self._lock:
                self._failed_count += 1
            self._logger.warning(
                "Grafana OTLP metrics export failed",
                error_code=ErrorCode.CV_CLOUD_001,
                context={
                    "url": sanitize_url(self._metrics_url),
                    "status_code": resp.status_code,
                    "body": scrub_secrets(resp.text[:256]),
                },
            )
            return False
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._failed_count += 1
            self._logger.warning(
                "Grafana OTLP metrics export error",
                error_code=ErrorCode.CV_CLOUD_001,
                context={
                    "url": sanitize_url(self._metrics_url),
                    "error": scrub_secrets(str(exc)),
                },
            )
            return False
        finally:
            if close_after and client is not None:
                with suppress(Exception):
                    await client.aclose()
