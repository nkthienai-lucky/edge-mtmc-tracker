"""Shared NATS JetStream constants and idempotent stream setup helpers."""

from __future__ import annotations

import nats.js.errors as js_errors
from nats.js.api import StorageType, StreamConfig
from nats.js.client import JetStreamContext

STREAM_MAX_AGE_SEC = 3600
STREAM_MAX_BYTES = 268_435_456
RECONNECT_RETRY_SEC = 2.0
CONNECT_TIMEOUT_SEC = 2.0


async def ensure_jetstream_stream(
    js: JetStreamContext,
    stream_name: str,
    subject_prefix: str,
) -> None:
    """Idempotently verify or create the JetStream Memory stream for MTMC subjects."""
    try:
        await js.stream_info(stream_name)
        return
    except js_errors.NotFoundError:
        pass

    config = StreamConfig(
        name=stream_name,
        subjects=[
            f"{subject_prefix}.updates",
            f"{subject_prefix}.keyframes",
            f"{subject_prefix}.lifecycle",
        ],
        storage=StorageType.MEMORY,
        max_age=STREAM_MAX_AGE_SEC,
        max_bytes=STREAM_MAX_BYTES,
    )
    await js.add_stream(config=config)
