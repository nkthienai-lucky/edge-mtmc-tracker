import { type Env, jsonError, jsonResponse } from "./types";
import { base64ToBytes, bytesToBase64, safeVectorizeDeleteByIds } from "./vectorize";

export type EvidenceKind = "crop" | "rrd";

const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,96}$/;
const HAS_ALNUM_RE = /[A-Za-z0-9]/;
const EVIDENCE_KEY_RE = /^(crops|replays)\/[A-Za-z0-9_-]{1,96}\.(jpg|jpeg|rrd)$/;

const MAX_D1_CROP_BYTES = 65_536;
const MAX_R2_CROP_BYTES = 262_144;
const MAX_R2_RRD_BYTES = 16_777_216;
const DEFAULT_MAX_EVIDENCE_BLOBS = 500;
const DEFAULT_RETENTION_DAYS = 14;
const MS_PER_DAY = 86_400_000;

function parsePositiveInt(raw: string | undefined, fallback: number): number {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

/**
 * Sanitize raw evidence identifier to `[A-Za-z0-9_-]{1,96}` while rejecting traversal inputs.
 */
export function sanitizeEvidenceId(rawId: string): string | null {
  if (!rawId || typeof rawId !== "string") return null;
  if (rawId === "." || rawId === ".." || rawId.includes("..")) return null;
  let cleaned = rawId.replace(/[^A-Za-z0-9_-]/g, "_");
  if (cleaned.length > 96) {
    cleaned = cleaned.slice(0, 96);
  }
  if (!SAFE_ID_RE.test(cleaned) || !HAS_ALNUM_RE.test(cleaned)) {
    return null;
  }
  return cleaned;
}

/**
 * Validate binary magic bytes: JPEG (`0xFF 0xD8 0xFF`) or Rerun (`RRF2`).
 */
export function validateMagicBytes(kind: EvidenceKind, bytes: Uint8Array): boolean {
  if (kind === "crop") {
    return bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  }
  if (kind === "rrd") {
    return (
      bytes.length >= 4 &&
      bytes[0] === 0x52 &&
      bytes[1] === 0x52 &&
      bytes[2] === 0x46 &&
      bytes[3] === 0x32
    );
  }
  return false;
}

async function pruneEvidenceBlobsCap(db: D1Database, maxBlobs: number): Promise<void> {
  const countRow = await db
    .prepare("SELECT COUNT(*) AS cnt FROM evidence_blobs")
    .first<{ cnt: number }>();
  const current = Number(countRow?.cnt ?? 0);
  if (current <= maxBlobs) return;

  const excess = current - maxBlobs;
  await db
    .prepare(
      `DELETE FROM evidence_blobs
       WHERE evidence_key IN (
         SELECT evidence_key FROM evidence_blobs
         ORDER BY created_ts_ms ASC, evidence_key ASC
         LIMIT ?
       )`
    )
    .bind(excess)
    .run();
}

export async function putEvidence(
  env: Env,
  kind: string,
  rawId: string,
  bytes: Uint8Array,
  targetId?: string | null,
  nowMs: number = Date.now()
): Promise<Response> {
  if (kind !== "crop" && kind !== "rrd") {
    return jsonError(400, "CV_API_001", `Unsupported evidence kind: ${kind}`);
  }
  const safeId = sanitizeEvidenceId(rawId);
  if (!safeId) {
    return jsonError(400, "CV_API_001", "Invalid evidence identifier");
  }
  if (!validateMagicBytes(kind, bytes)) {
    return jsonError(400, "CV_API_001", `Invalid magic bytes for ${kind} evidence`);
  }

  const evidenceKey = kind === "crop" ? `crops/${safeId}.jpg` : `replays/${safeId}.rrd`;
  const contentType = kind === "crop" ? "image/jpeg" : "application/octet-stream";

  if (env.EVIDENCE_BUCKET) {
    const maxR2Bytes = kind === "crop" ? MAX_R2_CROP_BYTES : MAX_R2_RRD_BYTES;
    if (bytes.length > maxR2Bytes) {
      return jsonError(413, "CV_API_001", `Evidence payload exceeds ${maxR2Bytes} byte R2 limit`, {
        size_bytes: bytes.length,
        max_bytes: maxR2Bytes,
      });
    }
    await env.EVIDENCE_BUCKET.put(evidenceKey, bytes, {
      httpMetadata: { contentType },
    });
  } else {
    if (kind !== "crop" || bytes.length > MAX_D1_CROP_BYTES) {
      return jsonError(
        501,
        "CV_CLOUD_R2_DISABLED",
        "R2 bucket is not enabled; only JPEG crops <= 65536 bytes can be stored in D1",
        { kind, size_bytes: bytes.length, max_d1_bytes: MAX_D1_CROP_BYTES }
      );
    }

    const dataB64 = bytesToBase64(bytes);
    await env.DB.prepare(
      `INSERT INTO evidence_blobs (evidence_key, content_type, data_b64, size_bytes, created_ts_ms)
       VALUES (?, ?, ?, ?, ?)
       ON CONFLICT(evidence_key) DO UPDATE SET
         content_type = excluded.content_type,
         data_b64 = excluded.data_b64,
         size_bytes = excluded.size_bytes,
         created_ts_ms = excluded.created_ts_ms`
    )
      .bind(evidenceKey, contentType, dataB64, bytes.length, nowMs)
      .run();

    const maxBlobs = parsePositiveInt(env.MAX_EVIDENCE_BLOBS, DEFAULT_MAX_EVIDENCE_BLOBS);
    await pruneEvidenceBlobsCap(env.DB, maxBlobs);
  }

  const dbTargetId = targetId && targetId.length > 0 ? targetId : rawId;
  if (kind === "crop") {
    await env.DB.prepare("UPDATE alerts SET evidence_key = ? WHERE alert_id = ?")
      .bind(evidenceKey, dbTargetId)
      .run();
  } else {
    await env.DB.prepare("UPDATE closed_tracklets SET evidence_key = ? WHERE tracklet_uid = ?")
      .bind(evidenceKey, dbTargetId)
      .run();
  }

  return jsonResponse({ evidence_key: evidenceKey }, 200);
}

function buildEvidenceHeaders(key: string, contentType: string): Headers {
  const filename = key.split("/").pop() ?? "evidence";
  const isRrd = key.endsWith(".rrd");
  const headers = new Headers();
  headers.set("Content-Type", contentType);
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("Content-Security-Policy", "default-src 'none'; sandbox");
  headers.set("Cache-Control", "private, no-store");
  headers.set(
    "Content-Disposition",
    `${isRrd ? "attachment" : "inline"}; filename="${filename}"`
  );
  return headers;
}

export async function getEvidence(env: Env, rawKey: string): Promise<Response> {
  let decodedKey: string;
  try {
    decodedKey = decodeURIComponent(rawKey);
  } catch {
    return jsonError(400, "CV_API_001", "Malformed evidence key encoding");
  }

  if (!EVIDENCE_KEY_RE.test(decodedKey)) {
    return jsonError(400, "CV_API_001", "Invalid evidence key format");
  }

  const defaultContentType = decodedKey.endsWith(".rrd")
    ? "application/octet-stream"
    : "image/jpeg";

  if (env.EVIDENCE_BUCKET) {
    const obj = await env.EVIDENCE_BUCKET.get(decodedKey);
    if (obj) {
      const ct = obj.httpMetadata?.contentType || defaultContentType;
      return new Response(obj.body, {
        status: 200,
        headers: buildEvidenceHeaders(decodedKey, ct),
      });
    }
  }

  const row = await env.DB.prepare(
    "SELECT content_type, data_b64 FROM evidence_blobs WHERE evidence_key = ?"
  )
    .bind(decodedKey)
    .first<{ content_type: string; data_b64: string }>();

  if (!row) {
    return jsonError(404, "CV_API_002", `Evidence ${decodedKey} not found`);
  }

  const bytes = base64ToBytes(row.data_b64);
  return new Response(bytes, {
    status: 200,
    headers: buildEvidenceHeaders(decodedKey, row.content_type || defaultContentType),
  });
}

/**
 * Scheduled retention cleanup:
 * 1) Delete expired evidence_blobs (LIMIT 500)
 * 2) Delete expired alerts (LIMIT 500)
 * 3) Fetch LIMIT 200 expired closed_tracklets, delete from Vectorize FIRST, then exact UIDs from D1
 * 4) Delete expired unreferenced global_tracks (LIMIT 200)
 */
export async function pruneExpiredData(env: Env, nowMs: number = Date.now()): Promise<void> {
  const retentionDays = parsePositiveInt(env.RETENTION_DAYS, DEFAULT_RETENTION_DAYS);
  const cutoffMs = nowMs - retentionDays * MS_PER_DAY;

  await env.DB.prepare(
    `DELETE FROM evidence_blobs
     WHERE evidence_key IN (
       SELECT evidence_key FROM evidence_blobs
       WHERE created_ts_ms < ?
       ORDER BY created_ts_ms ASC
       LIMIT 500
     )`
  )
    .bind(cutoffMs)
    .run();

  if (env.EVIDENCE_BUCKET) {
    const expiredAlertKeys = await env.DB.prepare(
      `SELECT DISTINCT evidence_key FROM alerts
       WHERE updated_ts_ms < ? AND evidence_key IS NOT NULL
       LIMIT 500`
    )
      .bind(cutoffMs)
      .all<{ evidence_key: string }>();
    const r2Keys = (expiredAlertKeys.results ?? [])
      .map((r) => r.evidence_key)
      .filter((k) => typeof k === "string" && k.length > 0);
    if (r2Keys.length > 0) {
      try {
        await env.EVIDENCE_BUCKET.delete(r2Keys);
      } catch (err) {
        console.warn("R2 evidence prune degraded:", err);
      }
    }
  }

  await env.DB.prepare(
    `DELETE FROM alerts
     WHERE alert_id IN (
       SELECT alert_id FROM alerts
       WHERE updated_ts_ms < ?
       ORDER BY updated_ts_ms ASC
       LIMIT 500
     )`
  )
    .bind(cutoffMs)
    .run();

  const expiredTracklets = await env.DB.prepare(
    `SELECT tracklet_uid, vec_id FROM closed_tracklets
     WHERE updated_ts_ms < ?
     ORDER BY updated_ts_ms ASC
     LIMIT 200`
  )
    .bind(cutoffMs)
    .all<{ tracklet_uid: string; vec_id: string | null }>();

  const rows = expiredTracklets.results ?? [];
  if (rows.length > 0) {
    const vecIds = rows
      .map((r) => r.vec_id)
      .filter((id): id is string => typeof id === "string" && id.length > 0);
    let deleteD1Batch = true;
    if (vecIds.length > 0) {
      const vecStatus = await safeVectorizeDeleteByIds(env, vecIds);
      if (vecStatus === "transient_error") {
        deleteD1Batch = false;
      }
    }
    if (deleteD1Batch) {
      const uids = rows.map((r) => r.tracklet_uid);
      await env.DB.prepare(
        `DELETE FROM closed_tracklets
         WHERE tracklet_uid IN (SELECT value FROM json_each(?))`
      )
        .bind(JSON.stringify(uids))
        .run();
    }
  }

  await env.DB.prepare(
    `DELETE FROM global_tracks
     WHERE global_id IN (
       SELECT global_id FROM global_tracks
       WHERE updated_ts_ms < ?
         AND NOT EXISTS (
           SELECT 1 FROM closed_tracklets WHERE closed_tracklets.global_id = global_tracks.global_id
         )
         AND NOT EXISTS (
           SELECT 1 FROM alerts WHERE alerts.global_id = global_tracks.global_id
         )
       ORDER BY updated_ts_ms ASC
       LIMIT 200
     )`
  )
    .bind(cutoffMs)
    .run();

  await env.DB.prepare(
    `DELETE FROM global_id_aliases
     WHERE source_global_id IN (
       SELECT source_global_id FROM global_id_aliases
       WHERE updated_ts_ms < ?
         AND NOT EXISTS (
           SELECT 1 FROM global_tracks
           WHERE global_tracks.global_id = global_id_aliases.target_global_id
         )
       ORDER BY updated_ts_ms ASC
       LIMIT 500
     )`
  )
    .bind(cutoffMs)
    .run();
}
