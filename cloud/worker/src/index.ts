import {
  buildCorsHeaders,
  handleCorsPreflight,
  requireReadAuth,
  verifyEdgeHmac,
  verifyOperatorBearer,
  withCors,
} from "./auth";
import { getEvidence, pruneExpiredData, putEvidence } from "./storage";
import {
  type AlertItem,
  type AlertRuleType,
  type AlertState,
  type CoordSpace,
  type Env,
  type GlobalTrackDetailResponse,
  type GlobalTrackItem,
  type LocalTrackletSummary,
  type ReIDSearchHit,
  type ReIDSearchRequest,
  type TopologyCameraItem,
  type UIConfigResponse,
  type ZoneROISchema,
  jsonError,
  jsonResponse,
} from "./types";
import {
  computeVecId,
  f16B64ToFloat32,
  floatArrayToF16B64,
  normalizeVector,
  safeVectorizeQuery,
  safeVectorizeUpsert,
  searchTrackletsInD1,
} from "./vectorize";

const VALID_RULE_TYPES = new Set<AlertRuleType>([
  "ILLEGAL_PARKING",
  "INTRUSION",
  "LOITERING",
  "ABANDONED_OBJECT",
]);

const VALID_ALERT_STATES = new Set<AlertState>([
  "CONFIRMED",
  "ACKED",
  "FALSE_POSITIVE",
  "RESOLVED",
]);

const RELATIVE_TUNNEL_RE = /^\/[A-Za-z0-9._~/-]*$/;
const textDecoder = new TextDecoder();

export function sanitizeLiveTunnelUrl(raw: string | undefined | null): string | null {
  if (!raw || typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;

  if (RELATIVE_TUNNEL_RE.test(trimmed) && !trimmed.startsWith("//")) {
    if (trimmed.includes("..")) return null;
    return trimmed.replace(/\/+$/, "") || "/";
  }

  try {
    const parsed = new URL(trimmed);
    const httpsProto = "http" + "s:";
    if (parsed.protocol !== httpsProto) return null;
    if (parsed.username || parsed.password || parsed.search || parsed.hash) return null;
    const cleanPath = parsed.pathname === "/" ? "" : parsed.pathname.replace(/\/+$/, "");
    return `${parsed.origin}${cleanPath}`;
  } catch {
    return null;
  }
}

export async function resolveGlobalId(db: D1Database, gid: string): Promise<string> {
  let curr = gid;
  const seen = new Set<string>();
  for (let step = 0; step < 8; step++) {
    if (seen.has(curr)) break;
    seen.add(curr);
    const row = await db
      .prepare("SELECT target_global_id FROM global_id_aliases WHERE source_global_id = ?")
      .bind(curr)
      .first<{ target_global_id: string }>();
    if (!row || !row.target_global_id || row.target_global_id === curr) break;
    curr = row.target_global_id;
  }
  return curr;
}

function parseJsonSafe<T>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function parseCoordSpace(raw: unknown, worldPathLen: number): CoordSpace {
  if (raw === "world" || raw === "pixel") return raw;
  return worldPathLen > 0 ? "world" : "pixel";
}

function decodeUriPart(raw: string): string | null {
  try {
    return decodeURIComponent(raw);
  } catch {
    return null;
  }
}

function parseJsonBody(rawBytes: Uint8Array): Record<string, unknown> | null {
  try {
    const parsed = JSON.parse(textDecoder.decode(rawBytes));
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

interface AlertDbRow {
  alert_id: string;
  rule_type: AlertRuleType;
  severity: string;
  global_id: string;
  cam_id: string;
  zone_id: string;
  state: AlertState;
  triggered_ts_ms: number;
  confirmed_ts_ms: number;
  acked_ts_ms: number | null;
  ack_note: string | null;
  dwell_sec: number | null;
  evidence_meta_json: string;
  evidence_key: string | null;
}

function rowToAlertItem(row: AlertDbRow): AlertItem {
  const meta = parseJsonSafe<Record<string, unknown>>(row.evidence_meta_json, {});
  return {
    alert_id: row.alert_id,
    rule_type: row.rule_type,
    severity: row.severity,
    global_id: row.global_id,
    cam_id: row.cam_id,
    zone_id: row.zone_id,
    state: row.state,
    triggered_ts_ms: Number(row.triggered_ts_ms),
    confirmed_ts_ms: Number(row.confirmed_ts_ms),
    acked_ts_ms: row.acked_ts_ms !== null ? Number(row.acked_ts_ms) : null,
    ack_note: row.ack_note ?? null,
    dwell_sec: row.dwell_sec !== null ? Number(row.dwell_sec) : null,
    evidence_meta: meta && typeof meta === "object" && !Array.isArray(meta) ? meta : {},
    evidence_key: row.evidence_key ?? null,
  };
}

async function handleHealth(env: Env): Promise<Response> {
  try {
    await env.DB.prepare("SELECT 1 AS ok").first();
    return jsonResponse({
      schema_version: "1.0",
      status: "ok",
      service: "edge-mtmc-cloud",
      r2_enabled: Boolean(env.EVIDENCE_BUCKET),
      vectorize_enabled: env.ENABLE_VECTORIZE !== "false",
      cloud_public_read: env.CLOUD_PUBLIC_READ === "true",
    });
  } catch (err) {
    return jsonResponse(
      {
        schema_version: "1.0",
        status: "degraded",
        service: "edge-mtmc-cloud",
        error: err instanceof Error ? err.message : String(err),
      },
      503
    );
  }
}

function handleUiConfig(env: Env): Response {
  const rawTunnel = env.LIVE_TUNNEL_URL ?? env.GO2RTC_PUBLIC_URL ?? null;
  const sanitized = sanitizeLiveTunnelUrl(rawTunnel);
  const payload: UIConfigResponse = {
    schema_version: "1.0",
    go2rtc_url: sanitized ?? "/go2rtc",
    live_tunnel_url: sanitized,
    cloud_public_read: env.CLOUD_PUBLIC_READ === "true",
    r2_enabled: Boolean(env.EVIDENCE_BUCKET),
    vectorize_enabled: env.ENABLE_VECTORIZE !== "false",
    tier2_verifier_enabled: false,
    tier2_provider: null,
    privacy_mode: "strict",
  };
  return jsonResponse(payload, 200);
}

async function handleIngestAlert(
  rawBytes: Uint8Array,
  env: Env,
  nowMs: number
): Promise<Response> {
  const body = parseJsonBody(rawBytes);
  if (!body) {
    return jsonError(400, "CV_API_001", "Invalid JSON payload");
  }

  const alertId = typeof body.alert_id === "string" ? body.alert_id : "";
  const ruleType = typeof body.rule_type === "string" ? body.rule_type : "";
  const severity = typeof body.severity === "string" ? body.severity : "";
  const rawGlobalId = typeof body.global_id === "string" ? body.global_id : "";
  const camId = typeof body.cam_id === "string" ? body.cam_id : "";
  const zoneId = typeof body.zone_id === "string" ? body.zone_id : "";
  const state = typeof body.state === "string" ? body.state : "";

  if (
    !alertId ||
    !VALID_RULE_TYPES.has(ruleType as AlertRuleType) ||
    !severity ||
    !rawGlobalId ||
    !camId ||
    !zoneId ||
    !VALID_ALERT_STATES.has(state as AlertState)
  ) {
    return jsonError(400, "CV_API_001", "Missing or invalid required alert fields");
  }

  const triggeredTs = Number(body.triggered_ts_ms ?? 0);
  const confirmedTs = Number(body.confirmed_ts_ms ?? triggeredTs);
  if (!Number.isFinite(triggeredTs) || !Number.isFinite(confirmedTs)) {
    return jsonError(400, "CV_API_001", "Invalid alert timestamp fields");
  }
  const ackedTs =
    body.acked_ts_ms !== undefined && body.acked_ts_ms !== null
      ? Number(body.acked_ts_ms)
      : null;
  if (ackedTs !== null && !Number.isFinite(ackedTs)) {
    return jsonError(400, "CV_API_001", "Invalid acked_ts_ms");
  }
  const ackNote = typeof body.ack_note === "string" ? body.ack_note : null;
  const dwellSec =
    body.dwell_sec !== undefined && body.dwell_sec !== null ? Number(body.dwell_sec) : null;
  if (dwellSec !== null && !Number.isFinite(dwellSec)) {
    return jsonError(400, "CV_API_001", "Invalid dwell_sec");
  }
  const updatedTs = Number(body.updated_ts_ms ?? ackedTs ?? confirmedTs ?? nowMs);
  if (!Number.isFinite(updatedTs)) {
    return jsonError(400, "CV_API_001", "Invalid updated_ts_ms");
  }

  const resolvedGid = await resolveGlobalId(env.DB, rawGlobalId);
  const rawMeta =
    body.evidence_meta && typeof body.evidence_meta === "object" && !Array.isArray(body.evidence_meta)
      ? { ...(body.evidence_meta as Record<string, unknown>) }
      : {};
  if (typeof rawMeta.owner_global_id === "string" && rawMeta.owner_global_id.length > 0) {
    rawMeta.owner_global_id = await resolveGlobalId(env.DB, rawMeta.owner_global_id);
  }
  const evidenceMetaJson = JSON.stringify(rawMeta);
  const clsName = typeof rawMeta.cls_name === "string" && rawMeta.cls_name ? rawMeta.cls_name : "unknown";
  const evidenceKey = typeof body.evidence_key === "string" ? body.evidence_key : null;

  await env.DB.batch([
    env.DB.prepare(
      `INSERT OR IGNORE INTO global_tracks (
         global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id,
         cam_history_json, world_path_json, status, attributes_json, merged_into, updated_ts_ms
       ) VALUES (?, ?, ?, ?, ?, ?, '[]', 'active', '{}', NULL, ?)`
    ).bind(
      resolvedGid,
      clsName,
      Math.trunc(triggeredTs),
      Math.trunc(Math.max(triggeredTs, confirmedTs)),
      camId,
      JSON.stringify([camId]),
      Math.trunc(updatedTs)
    ),
    env.DB.prepare(
      `INSERT INTO alerts (
         alert_id, rule_type, severity, global_id, cam_id, zone_id, state,
         triggered_ts_ms, confirmed_ts_ms, acked_ts_ms, ack_note, dwell_sec,
         evidence_meta_json, evidence_key, updated_ts_ms
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(alert_id) DO UPDATE SET
         global_id = excluded.global_id,
         severity = excluded.severity,
         state = CASE
           WHEN alerts.state IN ('ACKED', 'FALSE_POSITIVE')
                AND excluded.state IN ('CONFIRMED', 'RESOLVED')
             THEN alerts.state
           ELSE excluded.state
         END,
         confirmed_ts_ms = MAX(alerts.confirmed_ts_ms, excluded.confirmed_ts_ms),
         acked_ts_ms = CASE
           WHEN alerts.state IN ('ACKED', 'FALSE_POSITIVE')
                AND excluded.state IN ('CONFIRMED', 'RESOLVED')
             THEN alerts.acked_ts_ms
           ELSE COALESCE(excluded.acked_ts_ms, alerts.acked_ts_ms)
         END,
         ack_note = CASE
           WHEN alerts.state IN ('ACKED', 'FALSE_POSITIVE')
                AND excluded.state IN ('CONFIRMED', 'RESOLVED')
             THEN alerts.ack_note
           ELSE COALESCE(excluded.ack_note, alerts.ack_note)
         END,
         dwell_sec = COALESCE(excluded.dwell_sec, alerts.dwell_sec),
         evidence_meta_json = excluded.evidence_meta_json,
         evidence_key = COALESCE(excluded.evidence_key, alerts.evidence_key),
         updated_ts_ms = excluded.updated_ts_ms
       WHERE excluded.updated_ts_ms >= alerts.updated_ts_ms`
    ).bind(
      alertId,
      ruleType,
      severity,
      resolvedGid,
      camId,
      zoneId,
      state,
      Math.trunc(triggeredTs),
      Math.trunc(confirmedTs),
      ackedTs !== null ? Math.trunc(ackedTs) : null,
      ackNote,
      dwellSec,
      evidenceMetaJson,
      evidenceKey,
      Math.trunc(updatedTs)
    ),
  ]);

  return jsonResponse({ ok: true, alert_id: alertId, global_id: resolvedGid }, 200);
}

async function handleIngestTrackClosed(
  rawBytes: Uint8Array,
  env: Env,
  nowMs: number
): Promise<Response> {
  const body = parseJsonBody(rawBytes);
  if (!body) {
    return jsonError(400, "CV_API_001", "Invalid JSON payload");
  }

  const trackletUid =
    typeof body.tracklet_uid === "string"
      ? body.tracklet_uid
      : typeof body.tracklet_instance_uid === "string"
        ? body.tracklet_instance_uid
        : "";
  const rawGid = typeof body.global_id === "string" ? body.global_id : "";
  const camId = typeof body.cam_id === "string" ? body.cam_id : "";
  const localId = Number(body.local_id);
  const clsName = typeof body.cls_name === "string" ? body.cls_name : "";
  const startTsMs = Number(body.start_ts_ms);
  const endTsMs = Number(body.end_ts_ms);

  if (
    !trackletUid ||
    !rawGid ||
    !camId ||
    !Number.isInteger(localId) ||
    localId < 1 ||
    !clsName ||
    !Number.isFinite(startTsMs) ||
    !Number.isFinite(endTsMs) ||
    endTsMs < startTsMs
  ) {
    return jsonError(400, "CV_API_001", "Invalid closed tracklet payload");
  }

  const bestQuality = Number(body.best_quality_score ?? 0.0);
  const updatedTs = Number(body.updated_ts_ms ?? endTsMs ?? nowMs);
  if (!Number.isFinite(bestQuality) || !Number.isFinite(updatedTs)) {
    return jsonError(400, "CV_API_001", "Invalid closed tracklet numeric fields");
  }
  const status = typeof body.status === "string" && body.status ? body.status : "closed";
  const camHistory = Array.isArray(body.cam_history)
    ? body.cam_history.map((c) => String(c))
    : [camId];
  const worldPath = Array.isArray(body.world_path) ? body.world_path : [];
  const attributes =
    body.attributes && typeof body.attributes === "object" && !Array.isArray(body.attributes)
      ? { ...(body.attributes as Record<string, unknown>) }
      : {};
  if (typeof body.coord_space === "string") {
    attributes.coord_space = body.coord_space;
  }

  let unitVec: number[] | null = null;
  let embF16B64: string | null = null;
  const rawB64 =
    typeof body.emb_f16_b64 === "string"
      ? body.emb_f16_b64
      : typeof body.emb_b64 === "string"
        ? body.emb_b64
        : null;
  const rawVec = Array.isArray(body.pooled_embedding)
    ? body.pooled_embedding
    : Array.isArray(body.embedding)
      ? body.embedding
      : null;

  try {
    if (rawB64) {
      unitVec = f16B64ToFloat32(rawB64);
      embF16B64 = rawB64;
    } else if (rawVec) {
      unitVec = normalizeVector(rawVec);
      embF16B64 = floatArrayToF16B64(unitVec);
    }
  } catch (err) {
    return jsonError(
      400,
      "CV_MTMC_001",
      err instanceof Error ? err.message : "Invalid tracklet embedding"
    );
  }

  const resolvedGid = await resolveGlobalId(env.DB, rawGid);
  const vecId = unitVec ? await computeVecId(trackletUid) : null;
  const evidenceKey = typeof body.evidence_key === "string" ? body.evidence_key : null;

  await env.DB.batch([
    env.DB.prepare(
      `INSERT INTO global_tracks (
         global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id,
         cam_history_json, world_path_json, status, attributes_json, merged_into, updated_ts_ms
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
       ON CONFLICT(global_id) DO UPDATE SET
         cls_name = CASE
           WHEN excluded.cls_name != 'unknown' THEN excluded.cls_name
           ELSE global_tracks.cls_name
         END,
         first_seen_ms = MIN(global_tracks.first_seen_ms, excluded.first_seen_ms),
         last_seen_ms = MAX(global_tracks.last_seen_ms, excluded.last_seen_ms),
         last_cam_id = CASE
           WHEN excluded.last_seen_ms >= global_tracks.last_seen_ms AND excluded.last_cam_id != ''
             THEN excluded.last_cam_id
           ELSE global_tracks.last_cam_id
         END,
         cam_history_json = CASE
           WHEN excluded.cam_history_json != '[]' AND excluded.last_seen_ms >= global_tracks.last_seen_ms
             THEN excluded.cam_history_json
           ELSE global_tracks.cam_history_json
         END,
         world_path_json = CASE
           WHEN excluded.world_path_json != '[]' AND excluded.last_seen_ms >= global_tracks.last_seen_ms
             THEN excluded.world_path_json
           ELSE global_tracks.world_path_json
         END,
         status = CASE
           WHEN excluded.last_seen_ms >= global_tracks.last_seen_ms THEN excluded.status
           ELSE global_tracks.status
         END,
         attributes_json = CASE
           WHEN excluded.attributes_json != '{}'
                AND (excluded.last_seen_ms >= global_tracks.last_seen_ms OR global_tracks.attributes_json = '{}')
             THEN excluded.attributes_json
           ELSE global_tracks.attributes_json
         END,
         updated_ts_ms = MAX(global_tracks.updated_ts_ms, excluded.updated_ts_ms)`
    ).bind(
      resolvedGid,
      clsName,
      Math.trunc(startTsMs),
      Math.trunc(endTsMs),
      camId,
      JSON.stringify(camHistory),
      JSON.stringify(worldPath),
      status,
      JSON.stringify(attributes),
      Math.trunc(updatedTs)
    ),
    env.DB.prepare(
      `INSERT INTO closed_tracklets (
         tracklet_uid, vec_id, cam_id, local_id, global_id, cls_name,
         start_ts_ms, end_ts_ms, best_quality_score, emb_f16_b64, evidence_key, updated_ts_ms
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(tracklet_uid) DO UPDATE SET
         vec_id = COALESCE(excluded.vec_id, closed_tracklets.vec_id),
         global_id = excluded.global_id,
         cls_name = excluded.cls_name,
         start_ts_ms = MIN(closed_tracklets.start_ts_ms, excluded.start_ts_ms),
         end_ts_ms = MAX(closed_tracklets.end_ts_ms, excluded.end_ts_ms),
         best_quality_score = MAX(closed_tracklets.best_quality_score, excluded.best_quality_score),
         emb_f16_b64 = COALESCE(excluded.emb_f16_b64, closed_tracklets.emb_f16_b64),
         evidence_key = COALESCE(excluded.evidence_key, closed_tracklets.evidence_key),
         updated_ts_ms = MAX(closed_tracklets.updated_ts_ms, excluded.updated_ts_ms)`
    ).bind(
      trackletUid,
      vecId,
      camId,
      localId,
      resolvedGid,
      clsName,
      Math.trunc(startTsMs),
      Math.trunc(endTsMs),
      Number.isFinite(bestQuality) ? bestQuality : 0.0,
      embF16B64,
      evidenceKey,
      Math.trunc(updatedTs)
    ),
  ]);

  if (unitVec && vecId) {
    await safeVectorizeUpsert(env, [
      {
        id: vecId,
        values: unitVec,
        metadata: {
          tracklet_uid: trackletUid,
          global_id: resolvedGid,
          cam_id: camId,
          local_id: localId,
          cls_name: clsName,
          start_ts_ms: Math.trunc(startTsMs),
          end_ts_ms: Math.trunc(endTsMs),
        },
      },
    ]);
  }

  return jsonResponse(
    { ok: true, tracklet_uid: trackletUid, global_id: resolvedGid, vec_id: vecId },
    200
  );
}

interface RebindTrackletRow {
  tracklet_uid: string;
  vec_id: string | null;
  cam_id: string;
  local_id: number;
  cls_name: string;
  start_ts_ms: number;
  end_ts_ms: number;
  emb_f16_b64: string | null;
}

async function handleIngestTrackMerged(
  rawBytes: Uint8Array,
  env: Env,
  nowMs: number
): Promise<Response> {
  const body = parseJsonBody(rawBytes);
  if (!body) {
    return jsonError(400, "CV_API_001", "Invalid JSON payload");
  }

  const sourceGlobalId =
    typeof body.source_global_id === "string" ? body.source_global_id : "";
  const targetGlobalId =
    typeof body.target_global_id === "string" ? body.target_global_id : "";
  if (!sourceGlobalId || !targetGlobalId) {
    return jsonError(400, "CV_API_001", "source_global_id and target_global_id are required");
  }

  const confidence =
    body.confidence !== undefined && body.confidence !== null ? Number(body.confidence) : 1.0;
  const tsMs = Number(body.ts_ms ?? body.updated_ts_ms ?? nowMs);
  if (!Number.isFinite(confidence) || !Number.isFinite(tsMs)) {
    return jsonError(400, "CV_API_001", "Invalid merge numeric fields");
  }
  const tsMsInt = Math.trunc(tsMs);
  const specificUids = Array.isArray(body.tracklet_uids)
    ? body.tracklet_uids.filter((u): u is string => typeof u === "string" && u.length > 0)
    : null;

  const resolvedTarget = await resolveGlobalId(env.DB, targetGlobalId);
  const resolvedSource = await resolveGlobalId(env.DB, sourceGlobalId);

  const seedOlds = Array.from(
    new Set([sourceGlobalId, resolvedSource].filter((id) => id !== resolvedTarget))
  );

  // Include any historical aliases already pointing to sourceGlobalId/resolvedSource
  let allOlds = [...seedOlds];
  if (seedOlds.length > 0) {
    const existingAliases = await env.DB.prepare(
      `SELECT source_global_id FROM global_id_aliases
       WHERE target_global_id IN (SELECT value FROM json_each(?))`
    )
      .bind(JSON.stringify(seedOlds))
      .all<{ source_global_id: string }>();
    const combined = new Set(seedOlds);
    for (const row of existingAliases.results ?? []) {
      if (row.source_global_id !== resolvedTarget) {
        combined.add(row.source_global_id);
      }
    }
    allOlds = Array.from(combined);
  }

  let targetCls =
    typeof body.cls_name === "string" && body.cls_name ? body.cls_name : "unknown";
  let targetCam = typeof body.last_cam_id === "string" ? body.last_cam_id : "";
  let targetFirstSeen = tsMsInt;
  let targetLastSeen = tsMsInt;
  const hasExplicitCamHistory = Array.isArray(body.cam_history) && body.cam_history.length > 0;
  const hasExplicitWorldPath = Array.isArray(body.world_path) && body.world_path.length > 0;
  let targetCamHistoryList: string[] = hasExplicitCamHistory
    ? (body.cam_history as unknown[]).map((c) => String(c))
    : [];
  let targetWorldPathList: unknown[] = hasExplicitWorldPath
    ? (body.world_path as unknown[])
    : [];
  const targetAttributes: Record<string, unknown> =
    body.attributes && typeof body.attributes === "object" && !Array.isArray(body.attributes)
      ? { ...(body.attributes as Record<string, unknown>) }
      : {};
  if (typeof body.coord_space === "string" && body.coord_space) {
    targetAttributes.coord_space = body.coord_space;
  }

  const lookupGids = Array.from(new Set([resolvedTarget, ...allOlds]));
  if (lookupGids.length > 0) {
    const srcTracksRes = await env.DB.prepare(
      `SELECT global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id,
              cam_history_json, world_path_json, attributes_json
       FROM global_tracks
       WHERE global_id IN (SELECT value FROM json_each(?))
       ORDER BY last_seen_ms DESC`
    )
      .bind(JSON.stringify(lookupGids))
      .all<{
        global_id: string;
        cls_name: string;
        first_seen_ms: number;
        last_seen_ms: number;
        last_cam_id: string;
        cam_history_json: string;
        world_path_json: string;
        attributes_json: string;
      }>();
    const camSet = new Set<string>(targetCamHistoryList);
    for (const srcRow of srcTracksRes.results ?? []) {
      if (targetCls === "unknown" && srcRow.cls_name && srcRow.cls_name !== "unknown") {
        targetCls = srcRow.cls_name;
      }
      if (!targetCam && srcRow.last_cam_id) {
        targetCam = srcRow.last_cam_id;
      }
      targetFirstSeen = Math.min(targetFirstSeen, Number(srcRow.first_seen_ms));
      targetLastSeen = Math.max(targetLastSeen, Number(srcRow.last_seen_ms));
      if (!hasExplicitCamHistory) {
        const parsedCam = parseJsonSafe<string[]>(srcRow.cam_history_json, []);
        if (Array.isArray(parsedCam)) {
          for (const c of parsedCam) {
            const cStr = String(c);
            if (cStr && !camSet.has(cStr)) {
              camSet.add(cStr);
              targetCamHistoryList.push(cStr);
            }
          }
        }
      }
      if (!hasExplicitWorldPath && targetWorldPathList.length === 0) {
        const parsedPath = parseJsonSafe<unknown[]>(srcRow.world_path_json, []);
        if (Array.isArray(parsedPath) && parsedPath.length > 0) {
          targetWorldPathList = parsedPath;
        }
      }
      if (Object.keys(targetAttributes).length === 0) {
        const parsedAttrs = parseJsonSafe<Record<string, unknown>>(srcRow.attributes_json, {});
        if (parsedAttrs && typeof parsedAttrs === "object" && Object.keys(parsedAttrs).length > 0) {
          Object.assign(targetAttributes, parsedAttrs);
        }
      }
    }
  }

  const targetCamHistory = JSON.stringify(targetCamHistoryList);
  const targetWorldPath = JSON.stringify(targetWorldPathList);
  const targetAttributesJson = JSON.stringify(targetAttributes);

  // Ensure parent target row exists (and merges/updates metadata) BEFORE updating FK children
  await env.DB.prepare(
    `INSERT INTO global_tracks (
       global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id,
       cam_history_json, world_path_json, status, attributes_json, merged_into, updated_ts_ms
     ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, NULL, ?)
     ON CONFLICT(global_id) DO UPDATE SET
       cls_name = CASE
         WHEN excluded.cls_name != 'unknown' AND global_tracks.cls_name = 'unknown'
           THEN excluded.cls_name
         ELSE global_tracks.cls_name
       END,
       first_seen_ms = MIN(global_tracks.first_seen_ms, excluded.first_seen_ms),
       last_seen_ms = MAX(global_tracks.last_seen_ms, excluded.last_seen_ms),
       last_cam_id = CASE
         WHEN excluded.last_cam_id != '' AND (global_tracks.last_cam_id = '' OR excluded.last_seen_ms >= global_tracks.last_seen_ms)
           THEN excluded.last_cam_id
         ELSE global_tracks.last_cam_id
       END,
       cam_history_json = CASE
         WHEN excluded.cam_history_json != '[]'
           THEN excluded.cam_history_json
         ELSE global_tracks.cam_history_json
       END,
       world_path_json = CASE
         WHEN excluded.world_path_json != '[]'
           THEN excluded.world_path_json
         ELSE global_tracks.world_path_json
       END,
       attributes_json = CASE
         WHEN global_tracks.attributes_json = '{}' AND excluded.attributes_json != '{}'
           THEN excluded.attributes_json
         ELSE global_tracks.attributes_json
       END,
       updated_ts_ms = MAX(global_tracks.updated_ts_ms, excluded.updated_ts_ms)`
  )
    .bind(
      resolvedTarget,
      targetCls,
      targetFirstSeen,
      targetLastSeen,
      targetCam,
      targetCamHistory,
      targetWorldPath,
      targetAttributesJson,
      tsMsInt
    )
    .run();

  let reboundRows: RebindTrackletRow[] = [];
  if (allOlds.length > 0) {
    const oldsJson = JSON.stringify(allOlds);

    // Fetch affected tracklets BEFORE updating so we know exact Vectorize entries to re-sync
    const trackletsQuery =
      specificUids && specificUids.length > 0
        ? env.DB.prepare(
            `SELECT tracklet_uid, vec_id, cam_id, local_id, cls_name, start_ts_ms, end_ts_ms, emb_f16_b64
             FROM closed_tracklets
             WHERE tracklet_uid IN (SELECT value FROM json_each(?))`
          ).bind(JSON.stringify(specificUids))
        : env.DB.prepare(
            `SELECT tracklet_uid, vec_id, cam_id, local_id, cls_name, start_ts_ms, end_ts_ms, emb_f16_b64
             FROM closed_tracklets
             WHERE global_id IN (SELECT value FROM json_each(?))`
          ).bind(oldsJson);
    const trackletsRes = await trackletsQuery.all<RebindTrackletRow>();
    reboundRows = trackletsRes.results ?? [];

    // 1) Rebind the requested tracklets (all on oldGids, or only specificUids)
    if (specificUids && specificUids.length > 0) {
      await env.DB.prepare(
        `UPDATE closed_tracklets
         SET global_id = ?, updated_ts_ms = MAX(updated_ts_ms, ?)
         WHERE tracklet_uid IN (SELECT value FROM json_each(?))`
      )
        .bind(resolvedTarget, tsMsInt, JSON.stringify(specificUids))
        .run();
    } else {
      await env.DB.prepare(
        `UPDATE closed_tracklets
         SET global_id = ?, updated_ts_ms = MAX(updated_ts_ms, ?)
         WHERE global_id IN (SELECT value FROM json_each(?))`
      )
        .bind(resolvedTarget, tsMsInt, oldsJson)
        .run();
    }

    // 2) Only retire/alias oldGid and move its alerts once NO tracklets still reference it
    let fullyMergedOlds = allOlds;
    if (specificUids && specificUids.length > 0) {
      const remainingRes = await env.DB.prepare(
        `SELECT DISTINCT global_id FROM closed_tracklets
         WHERE global_id IN (SELECT value FROM json_each(?))`
      )
        .bind(oldsJson)
        .all<{ global_id: string }>();
      const stillReferenced = new Set(
        (remainingRes.results ?? []).map((row) => row.global_id)
      );
      fullyMergedOlds = allOlds.filter((gid) => !stillReferenced.has(gid));
    }

    if (fullyMergedOlds.length > 0) {
      const fullyMergedJson = JSON.stringify(fullyMergedOlds);
      const stmts: D1PreparedStatement[] = [];
      for (const oldGid of fullyMergedOlds) {
        stmts.push(
          env.DB.prepare(
            `INSERT INTO global_id_aliases (source_global_id, target_global_id, confidence, updated_ts_ms)
             VALUES (?, ?, ?, ?)
             ON CONFLICT(source_global_id) DO UPDATE SET
               target_global_id = excluded.target_global_id,
               confidence = excluded.confidence,
               updated_ts_ms = MAX(global_id_aliases.updated_ts_ms, excluded.updated_ts_ms)`
          ).bind(oldGid, resolvedTarget, Number.isFinite(confidence) ? confidence : 1.0, tsMsInt)
        );
      }

      stmts.push(
        env.DB.prepare(
          `UPDATE global_tracks
           SET merged_into = ?, status = 'merged', updated_ts_ms = MAX(updated_ts_ms, ?)
           WHERE global_id IN (SELECT value FROM json_each(?))`
        ).bind(resolvedTarget, tsMsInt, fullyMergedJson),
        env.DB.prepare(
          `UPDATE alerts
           SET global_id = ?, updated_ts_ms = MAX(updated_ts_ms, ?)
           WHERE global_id IN (SELECT value FROM json_each(?))`
        ).bind(resolvedTarget, tsMsInt, fullyMergedJson),
        env.DB.prepare(
          `UPDATE alerts
           SET evidence_meta_json = json_set(evidence_meta_json, '$.owner_global_id', ?),
               updated_ts_ms = MAX(updated_ts_ms, ?)
           WHERE json_valid(evidence_meta_json)
             AND json_extract(evidence_meta_json, '$.owner_global_id') IN (SELECT value FROM json_each(?))`
        ).bind(resolvedTarget, tsMsInt, fullyMergedJson)
      );

      await env.DB.batch(stmts);
    }
  }

  // Re-sync Vectorize metadata with new target_global_id
  const vecUpserts: VectorizeVector[] = [];
  for (const row of reboundRows) {
    if (!row.vec_id || !row.emb_f16_b64) continue;
    try {
      const values = f16B64ToFloat32(row.emb_f16_b64);
      vecUpserts.push({
        id: row.vec_id,
        values,
        metadata: {
          tracklet_uid: row.tracklet_uid,
          global_id: resolvedTarget,
          cam_id: row.cam_id,
          local_id: Number(row.local_id),
          cls_name: row.cls_name,
          start_ts_ms: Number(row.start_ts_ms),
          end_ts_ms: Number(row.end_ts_ms),
        },
      });
    } catch {
      // Skip malformed f16 embedding
    }
  }
  if (vecUpserts.length > 0) {
    await safeVectorizeUpsert(env, vecUpserts);
  }

  return jsonResponse(
    {
      ok: true,
      source_global_id: sourceGlobalId,
      target_global_id: resolvedTarget,
      rebound_tracklets: reboundRows.length,
    },
    200
  );
}

async function handleIngestTopology(
  rawBytes: Uint8Array,
  env: Env,
  nowMs: number
): Promise<Response> {
  const body = parseJsonBody(rawBytes);
  if (!body) {
    return jsonError(400, "CV_API_001", "Invalid JSON payload");
  }

  const rawCams = Array.isArray(body.cameras)
    ? body.cameras
    : typeof body.cam_id === "string"
      ? [body]
      : null;
  if (!rawCams) {
    return jsonError(400, "CV_API_001", "Expected cameras array in topology payload");
  }

  const stmts: D1PreparedStatement[] = [];
  for (const item of rawCams) {
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      return jsonError(400, "CV_API_001", "Invalid camera item in topology");
    }
    const cam = item as Record<string, unknown>;
    const camId = typeof cam.cam_id === "string" ? cam.cam_id : "";
    if (!camId) {
      return jsonError(400, "CV_API_001", "Camera item missing cam_id");
    }
    const name = typeof cam.name === "string" && cam.name ? cam.name : camId;
    const roisJson = JSON.stringify(Array.isArray(cam.rois) ? cam.rois : []);
    const homographyJson =
      cam.homography_3x3 !== undefined && cam.homography_3x3 !== null
        ? JSON.stringify(cam.homography_3x3)
        : null;
    const groundZ0 = Number.isFinite(Number(cam.ground_z0)) ? Number(cam.ground_z0) : 0.0;
    const rawUpdatedTs = Number(cam.updated_ts_ms ?? body.updated_ts_ms ?? nowMs);
    if (!Number.isFinite(rawUpdatedTs)) {
      return jsonError(400, "CV_API_001", "Invalid topology updated_ts_ms");
    }
    const updatedTs = Math.trunc(rawUpdatedTs);

    stmts.push(
      env.DB.prepare(
        `INSERT INTO cameras (cam_id, name, rois_json, homography_json, ground_z0, updated_ts_ms)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT(cam_id) DO UPDATE SET
           name = excluded.name,
           rois_json = excluded.rois_json,
           homography_json = COALESCE(excluded.homography_json, cameras.homography_json),
           ground_z0 = excluded.ground_z0,
           updated_ts_ms = excluded.updated_ts_ms
         WHERE excluded.updated_ts_ms >= cameras.updated_ts_ms`
      ).bind(camId, name, roisJson, homographyJson, groundZ0, updatedTs)
    );
  }

  if (stmts.length > 0) {
    await env.DB.batch(stmts);
  }
  return jsonResponse({ ok: true, cameras_updated: stmts.length }, 200);
}

async function handleGetAlerts(url: URL, env: Env): Promise<Response> {
  const ruleType = url.searchParams.get("rule_type");
  const state = url.searchParams.get("state");
  const camId = url.searchParams.get("cam_id");
  const rawGid = url.searchParams.get("global_id");
  const sinceRaw = url.searchParams.get("since_ms");
  const limitRaw = url.searchParams.get("limit");
  const offsetRaw = url.searchParams.get("offset");

  if (ruleType && !VALID_RULE_TYPES.has(ruleType as AlertRuleType)) {
    return jsonError(400, "CV_API_001", `Invalid rule_type ${ruleType}`);
  }
  if (state && !VALID_ALERT_STATES.has(state as AlertState)) {
    return jsonError(400, "CV_API_001", `Invalid state ${state}`);
  }

  const limit = limitRaw ? Math.min(Math.max(1, Number.parseInt(limitRaw, 10) || 200), 500) : 200;
  const offset = offsetRaw ? Math.max(0, Number.parseInt(offsetRaw, 10) || 0) : 0;

  const clauses: string[] = [];
  const params: (string | number)[] = [];

  if (ruleType) {
    clauses.push("rule_type = ?");
    params.push(ruleType);
  }
  if (state) {
    clauses.push("state = ?");
    params.push(state);
  }
  if (camId) {
    clauses.push("cam_id = ?");
    params.push(camId);
  }
  if (rawGid) {
    const resolvedGid = await resolveGlobalId(env.DB, rawGid);
    clauses.push("global_id = ?");
    params.push(resolvedGid);
  }
  if (sinceRaw !== null && sinceRaw !== "") {
    const sinceMs = Number(sinceRaw);
    if (!Number.isFinite(sinceMs) || sinceMs < 0) {
      return jsonError(400, "CV_API_001", "Invalid since_ms parameter");
    }
    clauses.push("confirmed_ts_ms >= ?");
    params.push(Math.trunc(sinceMs));
  }

  const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
  const countRow = await env.DB.prepare(`SELECT COUNT(*) AS cnt FROM alerts ${whereSql}`)
    .bind(...params)
    .first<{ cnt: number }>();
  const total = Number(countRow?.cnt ?? 0);

  const rows = await env.DB.prepare(
    `SELECT * FROM alerts ${whereSql}
     ORDER BY confirmed_ts_ms DESC, alert_id ASC
     LIMIT ? OFFSET ?`
  )
    .bind(...params, limit, offset)
    .all<AlertDbRow>();

  const alerts = (rows.results ?? []).map(rowToAlertItem);
  return jsonResponse({ schema_version: "1.0", alerts, total }, 200);
}

async function handlePatchAlert(
  alertId: string,
  request: Request,
  env: Env,
  nowMs: number
): Promise<Response> {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return jsonError(400, "CV_API_001", "Invalid JSON body");
  }
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return jsonError(400, "CV_API_001", "Expected JSON object");
  }
  const req = body as Record<string, unknown>;
  const action = req.action;
  if (action !== "ack" && action !== "false_positive") {
    return jsonError(400, "CV_API_001", "action must be 'ack' or 'false_positive'");
  }
  if (req.note !== undefined && req.note !== null) {
    if (typeof req.note !== "string" || req.note.length > 500) {
      return jsonError(400, "CV_API_001", "note must be a string <= 500 chars");
    }
  }

  const newState: AlertState = action === "ack" ? "ACKED" : "FALSE_POSITIVE";
  const note = typeof req.note === "string" ? req.note : null;

  const existing = await env.DB.prepare("SELECT alert_id FROM alerts WHERE alert_id = ?")
    .bind(alertId)
    .first<{ alert_id: string }>();
  if (!existing) {
    return jsonError(404, "CV_API_002", `Alert ${alertId} not found`);
  }

  await env.DB.prepare(
    `UPDATE alerts
     SET state = ?,
         acked_ts_ms = ?,
         ack_note = COALESCE(?, ack_note),
         updated_ts_ms = ?
     WHERE alert_id = ?`
  )
    .bind(newState, nowMs, note, nowMs, alertId)
    .run();

  const updated = await env.DB.prepare("SELECT * FROM alerts WHERE alert_id = ?")
    .bind(alertId)
    .first<AlertDbRow>();
  if (!updated) {
    return jsonError(404, "CV_API_002", `Alert ${alertId} not found`);
  }
  return jsonResponse(rowToAlertItem(updated), 200);
}

interface GlobalTrackDbRow {
  global_id: string;
  cls_name: string;
  first_seen_ms: number;
  last_seen_ms: number;
  last_cam_id: string;
  cam_history_json: string;
  world_path_json: string;
  status: string;
  attributes_json: string;
  merged_into: string | null;
}

async function handleGetGlobalTracks(url: URL, env: Env): Promise<Response> {
  const status = url.searchParams.get("status") ?? "active";
  if (status !== "active" && status !== "closed" && status !== "all") {
    return jsonError(400, "CV_API_001", `Unsupported status filter ${status}`);
  }
  const cls = url.searchParams.get("cls");
  const sinceRaw = url.searchParams.get("since_ms");
  const limitRaw = url.searchParams.get("limit");
  const limit = limitRaw ? Math.min(Math.max(1, Number.parseInt(limitRaw, 10) || 200), 500) : 200;

  const clauses: string[] = ["merged_into IS NULL"];
  const params: (string | number)[] = [];

  if (status !== "all") {
    clauses.push("status = ?");
    params.push(status);
  }
  if (cls) {
    clauses.push("cls_name = ?");
    params.push(cls);
  }
  if (sinceRaw !== null && sinceRaw !== "") {
    const sinceMs = Number(sinceRaw);
    if (!Number.isFinite(sinceMs) || sinceMs < 0) {
      return jsonError(400, "CV_API_001", "Invalid since_ms parameter");
    }
    clauses.push("last_seen_ms >= ?");
    params.push(Math.trunc(sinceMs));
  }

  const rows = await env.DB.prepare(
    `SELECT * FROM global_tracks
     WHERE ${clauses.join(" AND ")}
     ORDER BY last_seen_ms DESC, global_id ASC
     LIMIT ?`
  )
    .bind(...params, limit)
    .all<GlobalTrackDbRow>();

  const tracks: GlobalTrackItem[] = (rows.results ?? []).map((row) => {
    const camHistory = parseJsonSafe<string[]>(row.cam_history_json, []);
    const worldPath = parseJsonSafe<[number, number][]>(row.world_path_json, []);
    const attrs = parseJsonSafe<Record<string, unknown>>(row.attributes_json, {});
    return {
      global_id: row.global_id,
      cls_name: row.cls_name,
      status: row.status,
      cam_history: Array.isArray(camHistory) ? camHistory : [],
      world_path: Array.isArray(worldPath) ? worldPath : [],
      coord_space: parseCoordSpace(attrs.coord_space, Array.isArray(worldPath) ? worldPath.length : 0),
      last_seen_ms: Number(row.last_seen_ms),
    };
  });

  return jsonResponse({ schema_version: "1.0", tracks }, 200);
}

interface ClosedTrackletDbRow {
  tracklet_uid: string;
  cam_id: string;
  local_id: number;
  global_id: string;
  cls_name: string;
  start_ts_ms: number;
  end_ts_ms: number;
  best_quality_score: number;
  has_embedding: number;
  evidence_key: string | null;
}

async function handleGetGlobalTrackDetail(rawGid: string, env: Env): Promise<Response> {
  const resolvedGid = await resolveGlobalId(env.DB, rawGid);
  const trackRow = await env.DB.prepare("SELECT * FROM global_tracks WHERE global_id = ?")
    .bind(resolvedGid)
    .first<GlobalTrackDbRow>();

  if (!trackRow) {
    return jsonError(404, "CV_API_002", `Global track ${rawGid} not found`);
  }

  const trackletRows = await env.DB.prepare(
    `SELECT tracklet_uid, cam_id, local_id, global_id, cls_name,
            start_ts_ms, end_ts_ms, best_quality_score,
            (emb_f16_b64 IS NOT NULL AND length(emb_f16_b64) > 0) AS has_embedding,
            evidence_key
     FROM closed_tracklets
     WHERE global_id = ?
     ORDER BY end_ts_ms DESC, tracklet_uid ASC
     LIMIT 200`
  )
    .bind(resolvedGid)
    .all<ClosedTrackletDbRow>();

  const camHistory = parseJsonSafe<string[]>(trackRow.cam_history_json, []);
  const worldPath = parseJsonSafe<[number, number][]>(trackRow.world_path_json, []);
  const attrs = parseJsonSafe<Record<string, unknown>>(trackRow.attributes_json, {});
  const coordSpace = parseCoordSpace(
    attrs.coord_space,
    Array.isArray(worldPath) ? worldPath.length : 0
  );

  const localTracklets: LocalTrackletSummary[] = (trackletRows.results ?? []).map((t) => ({
    tracklet_instance_uid: t.tracklet_uid,
    cam_id: t.cam_id,
    local_id: Number(t.local_id),
    cls_id: null,
    cls_name: t.cls_name,
    start_ts_ms: Number(t.start_ts_ms),
    end_ts_ms: Number(t.end_ts_ms),
    keyframe_count: 0,
    best_quality_score: Number(t.best_quality_score),
    status: "closed",
    world_path: [],
    coord_space: coordSpace,
    has_embedding: Boolean(t.has_embedding),
    evidence_key: t.evidence_key ?? null,
  }));

  const payload: GlobalTrackDetailResponse = {
    schema_version: "1.0",
    global_id: trackRow.global_id,
    cls_name: trackRow.cls_name,
    status: trackRow.status,
    cam_history: Array.isArray(camHistory) ? camHistory : [],
    world_path: Array.isArray(worldPath) ? worldPath : [],
    coord_space: coordSpace,
    first_seen_ms: Number(trackRow.first_seen_ms),
    last_seen_ms: Number(trackRow.last_seen_ms),
    local_tracklets: localTracklets,
  };
  return jsonResponse(payload, 200);
}

interface CameraDbRow {
  cam_id: string;
  name: string;
  rois_json: string;
  homography_json: string | null;
  ground_z0: number;
}

async function handleGetTopology(env: Env): Promise<Response> {
  const rows = await env.DB.prepare(
    "SELECT cam_id, name, rois_json, homography_json, ground_z0 FROM cameras ORDER BY cam_id ASC"
  ).all<CameraDbRow>();

  const cameras: TopologyCameraItem[] = (rows.results ?? []).map((row) => ({
    cam_id: row.cam_id,
    name: row.name,
    homography_3x3: parseJsonSafe<number[][] | null>(row.homography_json, null),
    ground_z0: Number(row.ground_z0 ?? 0),
    cam_origin_xyz: null,
    rois: parseJsonSafe<ZoneROISchema[]>(row.rois_json, []),
  }));

  return jsonResponse(
    {
      schema_version: "1.0",
      cameras,
      overlap_pairs: [],
      transition_edges: [],
    },
    200
  );
}

async function handleSearchReid(request: Request, env: Env): Promise<Response> {
  let rawBody: unknown;
  try {
    rawBody = await request.json();
  } catch {
    return jsonError(400, "CV_API_001", "Invalid JSON body");
  }
  if (!rawBody || typeof rawBody !== "object" || Array.isArray(rawBody)) {
    return jsonError(400, "CV_API_001", "Expected JSON object");
  }
  const req = rawBody as ReIDSearchRequest;
  if (req.emb_dim !== undefined && req.emb_dim !== 512) {
    return jsonError(400, "CV_API_001", `Unsupported embedding dimension ${req.emb_dim}; expected 512`);
  }

  let queryVec: number[];
  try {
    if (typeof req.tracklet_uid === "string" && req.tracklet_uid.trim().length > 0) {
      const uid = req.tracklet_uid.trim();
      const trackletRow = await env.DB.prepare(
        "SELECT emb_f16_b64 FROM closed_tracklets WHERE tracklet_uid = ? LIMIT 1"
      )
        .bind(uid)
        .first<{ emb_f16_b64: string | null }>();
      if (!trackletRow) {
        return jsonError(404, "CV_API_002", `Tracklet ${uid} not found`);
      }
      if (!trackletRow.emb_f16_b64) {
        return jsonError(400, "CV_API_001", `Tracklet ${uid} has no stored embedding`);
      }
      queryVec = f16B64ToFloat32(trackletRow.emb_f16_b64);
    } else if (typeof req.emb_b64 === "string" && req.emb_b64.length > 0) {
      queryVec = f16B64ToFloat32(req.emb_b64);
    } else if (Array.isArray(req.embedding)) {
      queryVec = normalizeVector(req.embedding);
    } else {
      return jsonError(
        400,
        "CV_API_001",
        "Either tracklet_uid, emb_b64, or 512-dim embedding array is required"
      );
    }
  } catch (err) {
    return jsonError(
      400,
      "CV_API_001",
      err instanceof Error ? err.message : "Invalid Re-ID query vector"
    );
  }

  const sinceMs = req.since_ms ?? null;
  const untilMs = req.until_ms ?? null;
  if (sinceMs !== null && (!Number.isFinite(sinceMs) || sinceMs < 0)) {
    return jsonError(400, "CV_API_001", "Invalid since_ms");
  }
  if (untilMs !== null && (!Number.isFinite(untilMs) || untilMs < 0)) {
    return jsonError(400, "CV_API_001", "Invalid until_ms");
  }
  if (sinceMs !== null && untilMs !== null && untilMs < sinceMs) {
    return jsonError(400, "CV_API_001", "until_ms must be >= since_ms");
  }

  if (req.cam_ids !== undefined && req.cam_ids !== null && !Array.isArray(req.cam_ids)) {
    return jsonError(400, "CV_API_001", "cam_ids must be an array of camera IDs");
  }
  const camIds = Array.isArray(req.cam_ids)
    ? req.cam_ids.map((c) => String(c))
    : typeof req.cam_id === "string" && req.cam_id.length > 0
      ? [req.cam_id]
      : null;
  if (camIds && camIds.length === 0) {
    return jsonResponse({ schema_version: "1.0", hits: [] }, 200);
  }

  const topK = Math.min(Math.max(1, Math.trunc(Number(req.top_k ?? 10) || 10)), 50);
  const clsName = typeof req.cls_name === "string" && req.cls_name.length > 0 ? req.cls_name : null;

  const vecMatches = await safeVectorizeQuery(env, queryVec, {
    topK,
    clsName,
    camIds,
    sinceMs,
    untilMs,
  });

  if (vecMatches === null) {
    const hits = await searchTrackletsInD1(env.DB, queryVec, {
      topK,
      clsName,
      camIds,
      sinceMs,
      untilMs,
    });
    return jsonResponse({ schema_version: "1.0", hits }, 200);
  }

  const matchList = vecMatches.matches ?? [];
  if (matchList.length === 0) {
    return jsonResponse({ schema_version: "1.0", hits: [] }, 200);
  }

  const vecIds = matchList.map((m) => m.id);
  const d1Meta = await env.DB.prepare(
    `SELECT ct.vec_id, ct.global_id, ct.cam_id, ct.local_id, ct.cls_name,
            ct.start_ts_ms, ct.end_ts_ms, gt.cam_history_json
     FROM closed_tracklets ct
     LEFT JOIN global_tracks gt ON gt.global_id = ct.global_id
     WHERE ct.vec_id IN (SELECT value FROM json_each(?))`
  )
    .bind(JSON.stringify(vecIds))
    .all<{
      vec_id: string;
      global_id: string;
      cam_id: string;
      local_id: number;
      cls_name: string;
      start_ts_ms: number;
      end_ts_ms: number;
      cam_history_json: string | null;
    }>();

  const byVecId = new Map(
    (d1Meta.results ?? []).map((row) => [row.vec_id, row])
  );

  const hits: ReIDSearchHit[] = [];
  const aliasCache = new Map<string, string>();
  for (const m of matchList) {
    const dbRow = byVecId.get(m.id);
    const meta = (m.metadata ?? {}) as Record<string, unknown>;
    const rawGid = dbRow?.global_id ?? String(meta.global_id ?? "");
    if (!rawGid) continue;
    let globalId = aliasCache.get(rawGid);
    if (!globalId) {
      globalId = await resolveGlobalId(env.DB, rawGid);
      aliasCache.set(rawGid, globalId);
    }
    const camId = dbRow?.cam_id ?? String(meta.cam_id ?? "");
    const camHistory = parseJsonSafe<string[]>(dbRow?.cam_history_json, []);
    hits.push({
      global_id: globalId,
      cam_id: camId,
      local_id: Number(dbRow?.local_id ?? meta.local_id ?? 1),
      cls_name: dbRow?.cls_name ?? String(meta.cls_name ?? "unknown"),
      score: Number(m.score),
      start_ts_ms: Number(dbRow?.start_ts_ms ?? meta.start_ts_ms ?? 0),
      end_ts_ms: Number(dbRow?.end_ts_ms ?? meta.end_ts_ms ?? 0),
      cam_history: camHistory.length > 0 ? camHistory : [camId],
    });
  }

  return jsonResponse({ schema_version: "1.0", hits }, 200);
}

async function routeRequest(request: Request, env: Env): Promise<Response> {
  const url = new URL(request.url);
  const path = url.pathname;
  const method = request.method.toUpperCase();
  const nowMs = Date.now();

  if (method === "OPTIONS") {
    return handleCorsPreflight(request, env);
  }

  const isPublic = path === "/health" || path === "/api/v1/ui/config";
  const corsHeaders = buildCorsHeaders(request, env, !isPublic);
  const finalize = (res: Response) => withCors(res, corsHeaders);

  if (method === "GET" && path === "/health") {
    return finalize(await handleHealth(env));
  }

  if (method === "GET" && path === "/api/v1/ui/config") {
    return finalize(handleUiConfig(env));
  }

  // Edge -> Cloud HMAC ingest endpoints (MUST read arrayBuffer() ONCE before JSON decode)
  if (method === "POST" && path.startsWith("/api/v1/ingest/")) {
    const rawBytes = new Uint8Array(await request.arrayBuffer());
    const auth = await verifyEdgeHmac(rawBytes, request.headers, env.CLOUD_SYNC_SECRET, nowMs);
    if (!auth.ok) {
      return finalize(jsonError(auth.status, auth.code, auth.message));
    }

    if (path === "/api/v1/ingest/alert") {
      return finalize(await handleIngestAlert(rawBytes, env, nowMs));
    }
    if (path === "/api/v1/ingest/track-closed") {
      return finalize(await handleIngestTrackClosed(rawBytes, env, nowMs));
    }
    if (path === "/api/v1/ingest/track-merged") {
      return finalize(await handleIngestTrackMerged(rawBytes, env, nowMs));
    }
    if (path === "/api/v1/ingest/topology") {
      return finalize(await handleIngestTopology(rawBytes, env, nowMs));
    }

    const evMatch = /^\/api\/v1\/ingest\/evidence\/([^/]+)\/([^/]+)$/.exec(path);
    if (evMatch) {
      const kind = decodeUriPart(evMatch[1]);
      const rawId = decodeUriPart(evMatch[2]);
      if (kind === null || rawId === null) {
        return finalize(jsonError(400, "CV_API_001", "Invalid URL encoding in evidence path"));
      }
      const targetId =
        url.searchParams.get("target_id") ?? request.headers.get("X-Edge-Target-Id") ?? rawId;
      return finalize(await putEvidence(env, kind, rawId, rawBytes, targetId, nowMs));
    }

    return finalize(jsonError(404, "CV_API_002", `Unknown ingest route ${path}`));
  }

  // Operator PATCH /api/v1/alerts/:alert_id (ALWAYS requires Bearer auth!)
  if (method === "PATCH" && path.startsWith("/api/v1/alerts/")) {
    const auth = await verifyOperatorBearer(request.headers, env.OPERATOR_API_TOKEN);
    if (!auth.ok) {
      return finalize(jsonError(auth.status, auth.code, auth.message));
    }
    const alertId = decodeUriPart(path.slice("/api/v1/alerts/".length));
    if (!alertId || alertId.includes("/")) {
      return finalize(jsonError(400, "CV_API_001", "Invalid alert_id"));
    }
    return finalize(await handlePatchAlert(alertId, request, env, nowMs));
  }

  // Read routes (respecting CLOUD_PUBLIC_READ)
  if (method === "GET" && path.startsWith("/evidence/")) {
    const auth = await requireReadAuth(request, env);
    if (!auth.ok) {
      return finalize(jsonError(auth.status, auth.code, auth.message));
    }
    return finalize(await getEvidence(env, path.slice("/evidence/".length)));
  }

  if (method === "GET" && path === "/api/v1/alerts") {
    const auth = await requireReadAuth(request, env);
    if (!auth.ok) {
      return finalize(jsonError(auth.status, auth.code, auth.message));
    }
    return finalize(await handleGetAlerts(url, env));
  }

  if (method === "GET" && path === "/api/v1/tracks/global") {
    const auth = await requireReadAuth(request, env);
    if (!auth.ok) {
      return finalize(jsonError(auth.status, auth.code, auth.message));
    }
    return finalize(await handleGetGlobalTracks(url, env));
  }

  if (method === "GET" && path.startsWith("/api/v1/tracks/global/")) {
    const auth = await requireReadAuth(request, env);
    if (!auth.ok) {
      return finalize(jsonError(auth.status, auth.code, auth.message));
    }
    const gid = decodeUriPart(path.slice("/api/v1/tracks/global/".length));
    if (!gid || gid.includes("/")) {
      return finalize(jsonError(400, "CV_API_001", "Invalid global_id"));
    }
    return finalize(await handleGetGlobalTrackDetail(gid, env));
  }

  if (method === "GET" && path === "/api/v1/cameras/topology") {
    const auth = await requireReadAuth(request, env);
    if (!auth.ok) {
      return finalize(jsonError(auth.status, auth.code, auth.message));
    }
    return finalize(await handleGetTopology(env));
  }

  if (method === "POST" && path === "/api/v1/search/reid") {
    const auth = await requireReadAuth(request, env);
    if (!auth.ok) {
      return finalize(jsonError(auth.status, auth.code, auth.message));
    }
    return finalize(await handleSearchReid(request, env));
  }

  if (env.ASSETS && !path.startsWith("/api/") && !path.startsWith("/evidence/")) {
    return env.ASSETS.fetch(request);
  }

  return finalize(jsonError(404, "CV_API_002", `Route not found: ${method} ${path}`));
}

const worker = {
  async fetch(request: Request, env: Env): Promise<Response> {
    return routeRequest(request, env);
  },

  async scheduled(
    _controller: ScheduledController,
    env: Env,
    ctx: ExecutionContext
  ): Promise<void> {
    const job = pruneExpiredData(env, Date.now());
    ctx.waitUntil(job);
    await job;
  },
};

export default worker;
