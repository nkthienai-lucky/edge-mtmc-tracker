# 0010: HMAC-SHA256 over the raw request body for central-to-cloud sync

- **Status:** Accepted
- **Date:** 2026-12-09
- **Introduced in:** `eea4b29` (`CloudSyncBridge`), with the Worker side in `515a520`; outbound webhook signing since `74664cf`
- **Code:** `central/cloud_sync.py` (`sign_edge_payload`, `CloudSyncBridge`), `cloud/worker/src/auth.ts` (`verifyEdgeHmac`), `central/webhooks.py`
- **Related:** M7 design spec, section 2 (`docs/superpowers/specs/2026-12-09-m7-zero-cost-cloudflare-cloud-edge-design.md`); `LESSONS.md` M7 entry on raw-bytes HMAC

## Context

The on-prem central server pushes state changes (alerts, closed tracklets with
their pooled embedding, global-ID merges, camera topology, optional JPEG
evidence) to a public Cloudflare Worker backed by D1 and Vectorize. The ingest
URL is reachable from the internet, so the Worker must reject forged or stale
writes. Some bodies are binary (JPEG crops), and the free D1 tier allows about
100k written rows per day. The M7 spec fixes the scheme but does not compare it
with alternatives; the options below are *rationale reconstructed from code.*

## Options considered

1. **Static bearer token** on ingest requests.
2. **mTLS or Cloudflare Access service tokens** in front of the Worker.
3. **HMAC-SHA256 of `"<unix-ts>." + raw body`** with a shared secret, checked
   by the Worker.

## Decision

Option 3.

- Central signs the exact bytes it sends: headers `X-Edge-Timestamp` and
  `X-Edge-Signature: sha256=<hex>`. Each retry re-signs with a fresh timestamp.
- The Worker reads the body once as an `ArrayBuffer`, checks the timestamp is
  digits-only and within ±300 s, and verifies the MAC with
  `crypto.subtle.verify` (constant time). Missing secret → `503`; bad or
  expired signature → `401`. `LESSONS.md` records why the bytes must stay raw:
  decoding the body as text before verifying breaks binary JPEG uploads.
- Sync is event-driven, never per frame. A bounded queue (512 items) feeds a
  background task; each post gets up to 3 attempts with exponential backoff
  (0.2 s, 0.4 s) on HTTP 408, 429, 500, 502, 503, 504 and network errors
  (501 and other statuses are not retried). When the queue is full, new
  events are dropped and counted; delivered/failed counts are exported as
  Prometheus gauges.
- `PRIVACY_MODE=strict` (default) refuses a non-HTTPS external sync URL or an
  empty secret, and, unless `ALLOW_PUBLIC_DEMO_VERIFIER=true`, requests
  redacted crops from the edge.
- Reads on the Worker use a separate operator bearer token and fail closed
  unless `CLOUD_PUBLIC_READ=true`. Outbound alert webhooks use the same idea
  (`X-Webhook-Signature`, HMAC of the JSON body).

## Trade-offs

- **Gains:** body integrity and sender authentication with no extra
  infrastructure, working the same for JSON and binary bodies; a leaked
  request cannot be altered, and it expires after 5 minutes.
- **Costs / risks:** one symmetric secret lives on both sides and must be
  rotated on both. There is no nonce, so a captured request can be replayed
  inside the 300 s window; D1 writes are keyed by IDs (`ON CONFLICT ... DO
  UPDATE` upserts, plus one `INSERT OR IGNORE`), which limits the effect. Dropping on a full queue favours
  liveness over completeness while the cloud is unreachable.
