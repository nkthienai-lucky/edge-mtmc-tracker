# 0008: Self-hosted Qdrant for online Re-ID search, with an in-memory shadow

- **Status:** Accepted
- **Date:** 2026-12-08
- **Introduced in:** `9e64b2f` (`feat(mtmc): add VectorGallery (InMemory/Qdrant), Online & Offline MTMC associators`)
- **Code:** `tracking/mtmc/gallery.py`, `tracking/mtmc/online_associator.py`, `central/store.py`
- **Related:** [Doc 11](../11-FINAL-TECH-STACK-DECISION-MATRIX.md) (vector gallery row), `LESSONS.md` 2026-12-07 (Qdrant Cloud Free)

## Context

When a quality-gated keyframe arrives, the central server looks for the
same object among recent tracklets: nearest neighbours by cosine similarity,
restricted by class (and, when the topology is configured to reject
unconnected cameras, by camera), then scored against the camera topology and
transition times. Tracklets are inserted, re-labelled (global ID merges) and
expired continuously. Per-keyframe association has to stay well inside the
50 ms central latency budget.

## Options considered

1. **FAISS:** fast, but no payload filtering or cheap delete/update; Doc 11
   keeps it for offline evaluation only.
2. **USearch** embedded in the process. Doc 11 actually selects Qdrant *plus*
   USearch (for an embedded sliding window); only Qdrant was implemented, and
   why USearch was not is not recorded (*rationale reconstructed from code*).
3. **Qdrant Cloud Free:** sleeps after one week idle and deletes the cluster
   after four (`LESSONS.md`).
4. **Self-hosted Qdrant** (Docker, CPU) behind an abstract `VectorGallery`.

## Decision

Option 4, behind a `VectorGallery` interface with two implementations:
`InMemoryVectorGallery` (exact cosine search, used in tests and when no Qdrant
URL is set) and `QdrantVectorGallery`.

- Collection `mtmc_tracklets`, 512-dim, cosine distance; payload indexes on
  `cam_id`, `cls_name`, `global_id`, `tracklet_instance_uid`, `end_ts_ms`,
  `received_ms`. Point IDs are deterministic UUID5s of the tracklet instance
  UID, so retries are idempotent upserts.
- Queries use `query_points` with `must` filters and a `must_not` that
  excludes the query's own tracklet instance UID. The online associator passes
  class and, only if topology plus `reject_unconnected_cameras` are set, the
  connected cameras. It passes **no time range**: the time window is applied
  after retrieval by spatio-temporal scoring and by evicting tracklets older
  than `delta_window_ms` (120 s by default). Time-range filters
  (`end_ts_ms >= since`, `start_ts_ms <= until`) are used only by the REST
  endpoint `POST /api/v1/search/reid`.
- Every upsert also goes to an in-memory shadow gallery. On a Qdrant error the
  gallery marks itself unhealthy (error code `CV_MTMC_002`) and answers from the
  shadow; the lifespan cleanup loop calls `reconcile_gallery()` to replay the
  shadow into Qdrant once it is reachable again.
- Client calls are synchronous and run via `asyncio.to_thread` from the API.

## Trade-offs

- **Gains:** per-keyframe online association latency, which includes
  pooling, the gallery upsert, the Qdrant search, spatio-temporal scoring and
  assignment, measured at P50 1.64 ms / P95 6.03 ms / P99 7.93 ms
  (n = 2,819 keyframes), P95 6.25 ms once the gallery holds at least 100
  tracklets (`STATUS.md`, M3 `E4 Online`, timed around
  `associator.process_keyframe(...)` in `eval/run_mtmc_eval.py`). Qdrant
  outages degrade to RAM search instead of failing requests.
- **Costs / risks:** one more container to run and monitor. The shadow holds
  a second copy of the live gallery in RAM and can diverge from Qdrant until
  reconciliation runs. Search quality is bounded by the Re-ID model, not the
  index: `STATUS.md` (M3) records a domain gap of the VeRi-776 Re-ID model on
  CARLA data that no index choice fixes.
