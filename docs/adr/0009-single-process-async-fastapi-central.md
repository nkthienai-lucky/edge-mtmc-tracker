# 0009: One async FastAPI process for API, NATS consumer, WebSocket feed and background jobs

- **Status:** Accepted
- **Date:** 2026-12-08
- **Introduced in:** `cc67e8b` (`feat: add Central TrackStore with tombstones, NATS ordered consumer, and FastAPI server`); extended in M5–M7 (`d8c4698`, `253a189`, `eea4b29`, `1cf8e7a`)
- **Code:** `central/api.py` (`create_app`, `lifespan`), `central/store.py`, `central/consumer.py`

## Context

The central server has to (a) consume NATS events, (b) keep live global-track
state and run cross-camera association, (c) serve REST queries and a live map
to browsers, and (d) push alerts to webhooks, the optional Tier-2 verifier and
the Cloudflare Worker, and periodic metrics snapshots to Grafana over OTLP. It runs as one CPU container. The original
reasoning for the process layout is not written down; *rationale reconstructed
from code.*

## Options considered

1. **Separate services** (consumer worker + API + job runner) sharing state via
   a database or cache.
2. **Sync framework** (Flask/Django) plus threads for the consumer.
3. **One asyncio process:** FastAPI app whose `lifespan` owns every background
   task, sharing an in-memory `TrackStore`.

## Decision

Option 3.

- `create_app(...)` is a factory. Dependencies with external I/O are
  injectable: the `httpx` transports for webhooks, verifier, go2rtc, cloud
  sync and OTLP, and the MTMC associator (and through it the gallery). Storage
  is chosen by configuration (`sqlite_path=None` → `:memory:`,
  `qdrant_url=None` → in-memory gallery); `TrackStore` and `WarmDatabase` are
  always built inside the factory. This lets the API unit tests run the whole
  app in-process without network services; tests that need a fake clock build
  `TrackStore(clock_ms=...)` directly. `create_app_from_env()` builds the
  production instance.
- `lifespan` starts, in order: a cleanup loop (TTL eviction, Qdrant
  reconciliation), the NATS consumer, then the webhook dispatcher, verifier,
  `CloudSyncBridge` and OTLP exporter. Shutdown sets a stop event, cancels the
  cleanup loop, stops the consumer and then each other component inside
  `suppress(...)`, so one failing component does not block the rest; the
  Qdrant client and SQLite handle are closed last.
- Blocking work (association, SQLite, Qdrant) is moved off the event loop with
  `asyncio.to_thread` when offload is enabled; outbound HTTP uses
  `httpx.AsyncClient`. Thread-safe enqueue (`call_soon_threadsafe`) lets
  worker threads hand alerts to async dispatchers.
- `WS /ws/live-map` sends a snapshot every 0.2 s; new alerts come from a
  bounded ring buffer (`maxlen=512`) with a per-connection sequence cursor. A
  connection starts at the latest sequence, so each open tab receives alerts
  raised after it connected, once and in order; more than 512 alerts between
  two polls would be lost.
- Errors use one JSON envelope, `{"error": {code, message, severity,
  retryable, trace_id, details}}` (`ErrorEnvelope` / `ErrorDetail` in
  `common/schemas.py`), with severity and retryability taken from
  `ERROR_META` in `common/errors.py`. `/metrics` exposes Prometheus counters,
  gauges and histograms from a per-app `CollectorRegistry`.

## Trade-offs

- **Gains:** no inter-service protocol or shared cache to operate; the live
  map reads the same objects the consumer writes. Central keyframe processing
  P95 was 18.00 ms in the 4-stream soak (`STATUS.md`, M4, commit `aeb9382`).
  That run predates the M5–M7 components (rules, SQLite, webhooks, verifier,
  cloud sync, OTLP), so it does not measure today's full process.
- **Costs / risks:** state lives in one process, so there is no horizontal
  scaling or zero-downtime restart; a crash loses live in-memory track state
  (rows already written to SQLite per [0007](./0007-sqlite-wal-warm-store.md)
  are kept). The WebSocket feed polls the store rather than reacting to
  events, trading up to 200 ms of latency for simplicity. Correctness depends
  on the documented lock
  order between `TrackStore`, `RuleEngine` and `WarmDatabase` (M5 spec).
