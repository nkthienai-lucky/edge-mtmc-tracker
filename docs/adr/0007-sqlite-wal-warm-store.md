# 0007: SQLite in WAL mode as the central warm store

- **Status:** Accepted
- **Date:** 2026-12-09
- **Introduced in:** `74664cf` (`feat(central): add SQLite WAL warm store and thread-safe async webhook dispatcher`)
- **Code:** `central/db.py` (`WarmDatabase`), call sites in `central/store.py` and `central/api.py`
- **Related:** M5 design spec, section 2.1 (`docs/superpowers/specs/2026-12-09-m5-smart-city-rules-and-demo-ui-design.md`); `docs/06-DATA-CONTRACTS-AND-API-SPEC.md` (table layout)

## Context

Until M5 all central state lived in RAM (`TrackStore`). Alerts need an
operator lifecycle (acknowledge, resolve, list with filters), and cameras/ROIs,
global tracks and local tracklets should survive a restart. The central
service is one process on one host (a CPU Docker container next to NATS and
Qdrant), and global tracks can be merged after the fact by cross-camera
re-identification, which must not cascade-delete their tracklets or alerts.

## Options considered

1. **PostgreSQL** in its own container.
2. **DuckDB** (embedded, columnar).
3. **Python stdlib `sqlite3`** in WAL mode.

## Decision

Option 3, as recorded in the M5 spec: it matches the "SQLite / DuckDB for v1
local" line in `docs/06`, adds no container to Compose, and keeps `create_app()` working
with no configuration (`sqlite_path=None` uses `:memory:`).

- Four tables (`cameras`, `global_tracks`, `local_tracklets`, `alerts`) with
  foreign keys on; indexes on `local_tracklets(global_id)`,
  `alerts(rule_type, state, confirmed_ts_ms DESC)`, `alerts(cam_id)` and
  `alerts(global_id)` to back the `GET /api/v1/alerts` filters and merges.
- File databases run `PRAGMA journal_mode=WAL` and `synchronous=NORMAL`.
- One connection (`check_same_thread=False`, `timeout=5.0`) guarded by a
  `threading.RLock`. When blocking offload is on (the default whenever MTMC or
  Qdrant is enabled, as in Compose), NATS-driven writes and the ROI / alert
  mutation endpoints call the store through `asyncio.to_thread`.
- `merge_global_track()` runs in one transaction and re-points tracklets to
  the surviving global ID. Only when no tracklet still references the old ID
  (a full merge) are its alerts re-pointed and the old `global_tracks` row
  deleted; a partial merge of selected `tracklet_uids` keeps the old row. No
  child rows are lost either way.

## Trade-offs

- **Gains:** zero extra infrastructure; WAL commits are cheap and let outside
  readers (backup, `sqlite3` CLI) read while the service writes; the same code
  runs in unit tests (`:memory:`) and in the container
  (`CENTRAL_SQLITE_PATH=/app/data/central.db` on a named volume).
- **Costs / risks:** one lock serialises all database access, and the store is
  local to one process, so the central service cannot be scaled horizontally
  as is. `GET /api/v1/alerts` still runs its (indexed) query on the event
  loop. `synchronous=NORMAL` can lose the most recent commits on power loss
  (the database stays consistent). Permissions matter: a root-owned bind mount
  broke the non-root container until a named volume was used (`LESSONS.md`,
  M6 entry). Moving to PostgreSQL would be the step if several central
  instances or concurrent writers are needed.
