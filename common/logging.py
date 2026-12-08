"""Structured single-line JSON logger with secret scrubbing and error rate-limiting."""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, TextIO

from common.errors import ErrorCode

_URI_CREDS_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^/\s@]+)@")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_KV_SECRET_RE = re.compile(
    r"""(?i)\b(api[-_]?key|authorization|token|password|passwd|secret|dsn)(["']?\s*[:=]\s*)"""
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;]+)"""
)
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(password|passwd|secret|token|api[-_]?key|authorization|dsn)"
)

_RATE_LIMIT_WINDOW_SEC = 10.0


def _scrub_string(text: str) -> str:
    text = _URI_CREDS_RE.sub(r"\1***:***@", text)
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    text = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", text)
    return text


def scrub_secrets(value: Any) -> Any:
    """Recursively redact credentials, tokens, and sensitive keys from arbitrary values."""
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str) and _SENSITIVE_KEY_RE.search(k):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = scrub_secrets(v)
        return cleaned
    if isinstance(value, list):
        return [scrub_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(scrub_secrets(item) for item in value)
    return value


class StructuredLogger:
    """Thread-safe JSON-line logger with per-(cam_id, error_code) 10s rate-limiting."""

    def __init__(
        self,
        service: str,
        edge_node_id: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        stream: TextIO | None = None,
    ) -> None:
        self._service = service
        self._edge_node_id = edge_node_id
        self._clock = clock
        self._stream = stream if stream is not None else sys.stdout
        self._lock = threading.Lock()
        self._rate_state: dict[tuple[str | None, str], tuple[float, int]] = {}

    def _emit(
        self,
        level: str,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: ErrorCode | str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        code_str = error_code.value if isinstance(error_code, ErrorCode) else error_code

        with self._lock:
            suppressed_count = 0
            if code_str is not None:
                now = self._clock()
                key = (cam_id, code_str)
                prev = self._rate_state.get(key)
                if prev is not None:
                    last_emit, count = prev
                    if now - last_emit < _RATE_LIMIT_WINDOW_SEC:
                        self._rate_state[key] = (last_emit, count + 1)
                        return
                    suppressed_count = count
                self._rate_state[key] = (now, 0)

            record = {
                "ts_iso": datetime.now(UTC)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
                "level": level,
                "service": self._service,
                "edge_node_id": self._edge_node_id,
                "cam_id": cam_id,
                "frame_id": frame_id,
                "trace_id": trace_id,
                "error_code": code_str,
                "msg": scrub_secrets(msg),
                "latency_ms": latency_ms,
                "suppressed_count": suppressed_count,
                "context": scrub_secrets(context) if context is not None else {},
            }
            self._stream.write(json.dumps(record, default=str) + "\n")
            self._stream.flush()

    def info(
        self,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: ErrorCode | str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Emit an INFO structured log line."""
        self._emit(
            "INFO",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
            latency_ms=latency_ms,
            trace_id=trace_id,
            context=context,
        )

    def warning(
        self,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: ErrorCode | str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Emit a WARNING structured log line."""
        self._emit(
            "WARNING",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
            latency_ms=latency_ms,
            trace_id=trace_id,
            context=context,
        )

    def error(
        self,
        msg: str,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: ErrorCode | str | None = None,
        latency_ms: float | None = None,
        trace_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Emit an ERROR structured log line."""
        self._emit(
            "ERROR",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
            latency_ms=latency_ms,
            trace_id=trace_id,
            context=context,
        )


def get_logger(
    service: str,
    edge_node_id: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    stream: TextIO | None = None,
) -> StructuredLogger:
    """Create a configured StructuredLogger instance."""
    return StructuredLogger(
        service=service,
        edge_node_id=edge_node_id,
        clock=clock,
        stream=stream,
    )
