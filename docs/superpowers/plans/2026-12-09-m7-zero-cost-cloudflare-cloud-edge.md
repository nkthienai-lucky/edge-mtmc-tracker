# M7 Implementation Plan: `$0/month` Cloudflare Control Plane, `CloudSyncBridge`, `Grafana OTLP` & `cloudflared` Tunnel

> **Spec đã được Gatekeeper duyệt (`0 Critical, 0 Major`):** [2026-12-09-m7-zero-cost-cloudflare-cloud-edge-design.md](../specs/2026-12-09-m7-zero-cost-cloudflare-cloud-edge-design.md)  
> **Workflow thực thi:** Isolated Git Worktree (`feat/m7-zero-cost-cloudflare-cloud`) · strict TDD (Red → Green → Verify) · Subagent-Driven Development (Implementer + `pro` Reviewer mỗi Task).

**Goal:** Hoàn thiện pha **`v2` Phase B (M7)** bằng kiến trúc Cloud **`$0/tháng`**: Cloudflare Worker + D1 (`500 MB/DB`, Quota Guard không ghi per-frame) + Vectorize (`512`-dim cosine) + tùy chọn R2 (`EVIDENCE_BUCKET`) với fallback D1 `evidence_blobs` (`<= 64 KB`), Cloud Tactical Dashboard UI an toàn XSS/air-gap, `CloudSyncBridge` ký HMAC-SHA256 raw bytes trong Central, `GrafanaOtlpExporter` chuẩn Protobuf-JSON, `cloudflared` Tunnel / script deploy, E2E trên Miniflare (`7/7` integration tests) và triển khai live thực tế lên Cloudflare.

---

## Phân rã 6 Task

1. **Task 1 — Cloudflare Worker API, D1 Schema & Vectorize/R2 Storage (`cloud/worker/`):**
   - `package.json`, `tsconfig.json`, `wrangler.jsonc` (giữ sạch không hardcode `database_id`), `migrations/0001_init.sql`.
   - `src/auth.ts`, `src/storage.ts`, `src/vectorize.ts`, `src/index.ts`, cùng bộ test Node/Vitest/Miniflare offline (raw-bytes HMAC `±300s`, Bearer auth `CLOUD_PUBLIC_READ="false"` fail-closed + `PATCH` auth, CORS `OPTIONS`, D1 PK-subquery & `json_each` deletes, `MAX_EVIDENCE_BLOBS=500`, magic bytes + `nosniff` + `sandbox` headers, `ENABLE_VECTORIZE` & `"needs to be run remotely"` D1 `emb_f16_b64` fallback, `scheduled()` Vectorize-first prune).
2. **Task 2 — Cloud Tactical Dashboard UI (`cloud/worker/public/`) & Air-Gap/XSS Guard Tests (`tests/unit/test_cloud_ui.py`):**
   - `public/_redirects`, `public/_headers` (CSP `img-src 'self' blob: data: https:`), `public/index.html` (2D Map Canvas, D1 Alerts + ACK/FP + `sessionStorage` Bearer token UX, `fetch` -> `Blob` ObjectURL evidence crops + `revokeObjectURL`, Vectorize `POST /api/v1/search/reid`, optional `sanitizeLiveTunnelUrl` Live Cameras).
   - `tests/unit/test_cloud_ui.py` (0 `https?://` literals, 0 `.innerHTML`/`eval`/`on*=`, `node --check` valid, 0 skipped).
3. **Task 3 — Shared Crop Helper (`central/crop_client.py`), Lock-Free Store Seams (`OnlineMTMCAssociator` & `TrackStore`) & `CloudSyncBridge` (`central/cloud_sync.py`):**
   - Tách `central/crop_client.py` (`is_private_or_local_host`, `sanitize_url`, `parse_edge_crop_urls`, `fetch_edge_crop_jpeg`, `resolve_alert_crop_ref`) & re-export từ `central/verifier.py` giữ nguyên tương thích M6.
   - Nâng cấp `OnlineMTMCAssociator.mark_closed(cam_id, local_id, *, end_ts_ms=None, expected_uid=None)` trả `ClosedTrackletSummary` đã copy `pooled_embedding` dưới lock.
   - Refactor/gắn callbacks ngoài lock ở `TrackStore` (`apply_retroactive_merge`, `apply_tier2_alert_verdict`, `_handle_emitted_alerts_off_lock`, `_sync_resolved_alerts_off_lock`, `patch_alert`, `apply_keyframe` provisional rebind, `apply_closed` + `evict_expired`, `set_camera_rois`).
   - Triển khai `central/cloud_sync.py` (`CloudSyncBridge`: bounded `deque(maxlen=512)`, raw-bytes HMAC `${ts}.` signing, `PRIVACY_MODE=strict` `CV_CLOUD_001`, không retry `501 CV_CLOUD_R2_DISABLED`/`413`/`4xx`, `?redact=1` crop upload sau khi ingest alert thành công) + tests trong `tests/unit/test_cloud_sync_and_otlp.py`.
4. **Task 4 — `GrafanaOtlpExporter` (`central/otlp_exporter.py`), `common/logging.py` `_BASIC_RE`, `central/api.py` Wiring & Docker Exclusions:**
   - `central/otlp_exporter.py` (Protobuf-JSON `ExportMetricsServiceRequest`: decimal string `asInt`/`timeUnixNano`/`startTimeUnixNano`, `aggregationTemporality: 2`, `isMonotonic: true`, `asyncio.to_thread` snapshot, `PRIVACY_MODE=strict` HTTPS check `CV_CLOUD_001`).
   - `common/logging.py`: thêm `_BASIC_RE` scrub token `Basic ...` đứng lẻ.
   - `central/api.py`: `cloud_sync.start()` & `otlp_exporter.start()` sau `await consumer.start()`; `stop()` trước `owned_qdrant_gallery.close()` & `db.close()`; `store.patch_alert` bọc `asyncio.to_thread` khi `resolved_offload=True`.
   - `.dockerignore` & `.gitignore`: loại trừ `cloud/`, `**/node_modules/`, `**/.wrangler/`, `**/.wrangler.*.jsonc`, `**/.dev.vars`.
5. **Task 5 — Tunnel, Cloudflare Deploy Scripts & Compose Wiring (`ops/`):**
   - `ops/run_cloud_tunnel.sh` (`--quick` / `--token` qua `TUNNEL_TOKEN` env, bảo mật cảnh báo quick tunnel).
   - `ops/deploy_cloudflare.sh` (`--check`, `--local`, `--deploy`, `--with-r2`; tạo riêng `edge-mtmc-db` + `edge-mtmc-reid` + `create-metadata-index` `cls_name`/`cam_id`/`start_ts_ms`/`end_ts_ms`; render `cloud/worker/.wrangler.deploy.jsonc`; không đụng resource khác của tài khoản).
   - `ops/docker-compose.yml`: env `CLOUD_SYNC_*` / `GRAFANA_OTLP_*` + `cloudflared` profile `cloud` (`TUNNEL_TOKEN`, `NO_AUTOUPDATE`, `tunnel --no-autoupdate run`).
6. **Task 6 — Miniflare Live E2E (`tests/integration/test_m7_cloud_sync_e2e.py`), Triển khai Thực tế lên Cloudflare & Docs Sync:**
   - `tests/integration/test_m7_cloud_sync_e2e.py` (NATS + Qdrant + `EdgeCropServer` + Central `CloudSyncBridge` + `GrafanaOtlpExporter` <-> `wrangler dev --local` Worker + local OTLP receiver -> **7/7 integration PASSED, 0 skipped**, Qdrant `[]`).
   - Chạy `./ops/deploy_cloudflare.sh --deploy` tạo `edge-mtmc-db` + `edge-mtmc-reid` + deploy `edge-mtmc-cloud` lên `*.workers.dev`, nạp `CLOUD_SYNC_SECRET` & `OPERATOR_API_TOKEN` qua stdin, kiểm HTTPS live (`/health`, `/`, `/api/v1/ui/config`, HMAC alert + crop + track-closed + Vectorize search -> dọn dữ liệu smoke!).
   - Đồng bộ `STATUS.md`, `LESSONS.md`, `README.md`, `docs/11-FINAL-TECH-STACK-DECISION-MATRIX.md`.
