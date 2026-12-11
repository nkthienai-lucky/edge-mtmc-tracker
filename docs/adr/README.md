# Architecture Decision Records

Each ADR records one decision: the context, the options that were on the
table, what was chosen and what it costs. New ADRs start from
[`0000-template.md`](./0000-template.md) and take the next free number.

ADR-001 to ADR-005 were written in Vietnamese during the research phase (M0),
before the code existed. ADRs 0006 onwards are short English records of
backend decisions as they exist in the code; each is dated by the commit that
introduced it, and says so where the rationale had to be reconstructed from
code.

| ADR | Decision | Date |
|---|---|---|
| [ADR-001](./ADR-001-edge-cloud-split-and-lazy-reid.md) | Edge/cloud split and lazy, quality-aware Re-ID (Vietnamese) | 2026-12-07 |
| [ADR-002](./ADR-002-tracker-core-cbiou-nsa-kalman.md) | C-BIoU + NSA Kalman as the single-camera tracker core (Vietnamese) | 2026-12-07 |
| [ADR-003](./ADR-003-rtx5060-blackwell-and-edge-runtime.md) | Runtime and quantisation strategy on RTX 5060 (sm_120) (Vietnamese) | 2026-12-07 |
| [ADR-004](./ADR-004-vms-backbone-vs-standalone-cv-repos.md) | No monolithic VMS backbone; MediaMTX + independent repos (Vietnamese) | 2026-12-07 |
| [ADR-005](./ADR-005-rust-go-kornia-zerocopy-and-zero-cost-stack.md) | Polyglot v2 plan, native WSL2 GPU worker, $0/month deployment (Vietnamese) | 2026-12-07 |
| [0006](./0006-nats-jetstream-metadata-transport.md) | Send track metadata and Re-ID vectors over NATS JetStream, not video | 2026-12-08 |
| [0007](./0007-sqlite-wal-warm-store.md) | SQLite in WAL mode as the central warm store | 2026-12-09 |
| [0008](./0008-qdrant-reid-gallery.md) | Self-hosted Qdrant for online Re-ID search, with an in-memory shadow | 2026-12-08 |
| [0009](./0009-single-process-async-fastapi-central.md) | One async FastAPI process for API, NATS consumer, WebSocket feed and background jobs | 2026-12-08 |
| [0010](./0010-hmac-signed-cloud-sync.md) | HMAC-SHA256 over the raw request body for central-to-cloud sync | 2026-12-09 |
| [0011](./0011-rust-pyo3-sct-core-with-parity-gate.md) | Port the single-camera tracker core to Rust (PyO3), gated on exact parity | 2026-12-09 |
