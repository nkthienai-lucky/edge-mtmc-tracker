# 0006: Send track metadata and Re-ID vectors over NATS JetStream, not video

- **Status:** Accepted
- **Date:** 2026-12-08
- **Introduced in:** `b8376ed` (edge NATS publisher), `cc67e8b` (central ordered consumer), `9bc9a5e` (`common/nats_utils.py`, `allow_reconnect=False` and the app-managed reconnect loop)
- **Code:** `edge/publisher.py`, `central/consumer.py`, `common/nats_utils.py`, `common/schemas.py`
- **Related:** [ADR-001](./ADR-001-edge-cloud-split-and-lazy-reid.md) (edge/cloud split), [Doc 11](../11-FINAL-TECH-STACK-DECISION-MATRIX.md) (message bus choice)

## Context

Detection, single-camera tracking and Re-ID run on the edge GPU worker. The
central server only needs per-track state (boxes, ground-plane position, class)
and, for cross-camera matching, a few Re-ID embeddings per track. ADR-001
assumes 4–8 Mbps per camera for shipping the RTSP stream to a central decoder.
The bus has to be self-hostable at no cost and under a permissive licence; Doc 11
rules out HiveMQ Cloud Free (shutting down) and Redis 8 (AGPLv3).

## Options considered

1. **Stream video to the centre** and run all models there.
2. **Redis Streams / Valkey** as the event bus.
3. **MQTT** (HiveMQ / EMQX).
4. **NATS JetStream** carrying JSON events with base64 `float16` embeddings.

## Decision

Option 4.

- Three subjects in one JetStream stream `MTMC`: `mtmc.updates`, `mtmc.keyframes`,
  `mtmc.lifecycle`. The stream is in-memory (`StorageType.MEMORY`,
  `max_age=3600 s`, `max_bytes=256 MiB`) and created idempotently by
  `ensure_jetstream_stream()` on both sides.
- Edge publisher: per-camera track updates are coalesced (only the latest
  snapshot is kept between flushes); keyframe and tracklet-closed events go
  through a bounded FIFO (`maxlen=200`); edge heartbeats (also on
  `mtmc.lifecycle`) are kept as a single latest value outside that FIFO. Re-ID vectors are 512-dim `float16`, L2-normalised,
  base64-encoded inside pydantic events (`common/schemas.py`).
- Central: one ordered push consumer on `mtmc.>` with `DeliverPolicy.NEW`.
  Reconnects are handled by the application (`allow_reconnect=False`,
  `connect_timeout=2.0`, retry every 2 s): with the client's built-in
  reconnect, startup hung for up to 120 s when NATS was down and the consumer
  gave up after longer outages (`LESSONS.md`, 2026-12-08).
- Raw pixels never go on the bus. When the centre needs an image (verifier,
  cloud evidence), it pulls a single JPEG crop from the edge over HTTP
  (`edge/crop_buffer.py`, added in M6).

## Trade-offs

- **Gains:** wire traffic measured in the 15-minute 4-stream live soak was
  8.30 KB/s per camera (`STATUS.md`, M4). On Synthehicle, estimated offline
  from serialized payload sizes in simulated 5 Hz buckets
  (`_compute_wire_bytes` in `eval/run_mtmc_eval.py`, not measured on NATS),
  lazy Re-ID gives 8.40 KB/s per camera against 68.95 KB/s when every frame
  carries an embedding (`STATUS.md`, M3). The central server needs no GPU or video decoder.
- **Costs / risks:** the stream is in memory and the consumer starts at `NEW`,
  so events published while the centre is down are not replayed; track state is
  rebuilt from subsequent updates. A full edge FIFO drops its oldest critical
  events. Lost or late keyframes reduce cross-camera matching quality rather
  than failing loudly. If durable replay becomes a requirement, switch the stream
  to file storage and use a durable consumer.
