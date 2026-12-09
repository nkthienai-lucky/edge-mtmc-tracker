import type { Env, ReIDSearchHit } from "./types";

export const EMBEDDING_DIM = 512;
const MAX_TOP_K = 50;
const D1_SCAN_LIMIT = 250;
const textEncoder = new TextEncoder();

function float16BitsToFloat32(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits & 0x7c00) >>> 10;
  const frac = bits & 0x03ff;

  if (exp === 0) {
    if (frac === 0) return sign === -1 ? -0 : 0;
    return sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 0x1f) {
    return frac === 0 ? sign * Infinity : NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

function float32ToFloat16Bits(val: number): number {
  const buf = new ArrayBuffer(4);
  const dv = new DataView(buf);
  dv.setFloat32(0, val, true);
  const f32 = dv.getUint32(0, true);

  const sign = (f32 >>> 16) & 0x8000;
  const exp32 = (f32 >>> 23) & 0xff;
  const frac32 = f32 & 0x7fffff;

  if (exp32 === 0xff) {
    return frac32 === 0 ? sign | 0x7c00 : sign | 0x7e00;
  }

  const unbiased = exp32 - 127;
  const exp16 = unbiased + 15;
  if (exp16 >= 31) {
    return sign | 0x7c00;
  }
  if (exp16 <= 0) {
    if (exp16 < -10) return sign;
    const mant = frac32 | 0x800000;
    const shift = 14 - exp16;
    const rounded = (mant + (1 << (shift - 1))) >>> shift;
    return sign | rounded;
  }

  // Round-to-nearest-even
  const lsb = (frac32 >>> 13) & 1;
  const roundBit = 0x1000 - 1 + lsb;
  const roundedFrac = frac32 + roundBit;
  if ((roundedFrac & 0x800000) !== 0) {
    const nextExp = exp16 + 1;
    if (nextExp >= 31) return sign | 0x7c00;
    return sign | (nextExp << 10);
  }
  return sign | (exp16 << 10) | (roundedFrac >>> 13);
}

export function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...chunk);
  }
  return btoa(binary);
}

export function base64ToBytes(b64: string): Uint8Array {
  if (!b64 || typeof b64 !== "string") {
    throw new Error("Base64 payload must be a non-empty string");
  }
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export function normalizeVector(vec: unknown, expectedDim = EMBEDDING_DIM): number[] {
  if (!Array.isArray(vec) || vec.length !== expectedDim) {
    throw new Error(`Expected ${expectedDim}-dim numeric array`);
  }
  const vals = new Array<number>(expectedDim);
  let normSq = 0;
  for (let i = 0; i < expectedDim; i++) {
    const v = vec[i];
    if (typeof v !== "number" || !Number.isFinite(v)) {
      throw new Error(`Embedding contains non-finite value at index ${i}`);
    }
    vals[i] = v;
    normSq += v * v;
  }
  const norm = Math.sqrt(normSq);
  if (!Number.isFinite(norm) || norm < 1e-6) {
    throw new Error(`Embedding norm must be >= 1e-6, got ${norm}`);
  }
  for (let i = 0; i < expectedDim; i++) {
    vals[i] = vals[i] / norm;
  }
  return vals;
}

export function f16B64ToFloat32(b64: string, expectedDim = EMBEDDING_DIM): number[] {
  const rawBytes = base64ToBytes(b64);
  const expectedBytes = expectedDim * 2;
  if (rawBytes.length !== expectedBytes) {
    throw new Error(
      `Expected ${expectedBytes} bytes for ${expectedDim}-dim float16 embedding, got ${rawBytes.length}`
    );
  }
  const vals = new Array<number>(expectedDim);
  let normSq = 0;
  for (let i = 0; i < expectedDim; i++) {
    const bits = rawBytes[i * 2] | (rawBytes[i * 2 + 1] << 8);
    const f = float16BitsToFloat32(bits);
    if (!Number.isFinite(f)) {
      throw new Error(`Decoded embedding contains non-finite value at index ${i}`);
    }
    vals[i] = f;
    normSq += f * f;
  }
  const norm = Math.sqrt(normSq);
  if (!Number.isFinite(norm) || norm < 1e-6) {
    throw new Error(`Decoded embedding norm must be >= 1e-6, got ${norm}`);
  }
  for (let i = 0; i < expectedDim; i++) {
    vals[i] = vals[i] / norm;
  }
  return vals;
}

export function floatArrayToF16B64(vec: number[], expectedDim = EMBEDDING_DIM): string {
  const unit = normalizeVector(vec, expectedDim);
  const out = new Uint8Array(expectedDim * 2);
  for (let i = 0; i < expectedDim; i++) {
    const bits = float32ToFloat16Bits(unit[i]);
    if ((bits & 0x7c00) === 0x7c00) {
      throw new Error("Float16 encoding produced non-finite value");
    }
    out[i * 2] = bits & 0xff;
    out[i * 2 + 1] = (bits >>> 8) & 0xff;
  }
  return bytesToBase64(out);
}

/**
 * Compute deterministic Vectorize ID <= 64 UTF-8 bytes.
 */
export async function computeVecId(trackletUid: string): Promise<string> {
  const utf8 = textEncoder.encode(trackletUid);
  if (utf8.length <= 64) {
    return trackletUid;
  }
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", utf8));
  let hex = "";
  for (const b of digest) {
    hex += b.toString(16).padStart(2, "0");
  }
  return hex;
}

export function isVectorizeRemoteError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return msg.toLowerCase().includes("needs to be run remotely");
}

function isVectorizeEnabled(env: Env): boolean {
  return env.ENABLE_VECTORIZE !== "false" && Boolean(env.VECTORIZE);
}

export async function safeVectorizeUpsert(
  env: Env,
  vectors: VectorizeVector[]
): Promise<boolean> {
  if (vectors.length === 0 || !isVectorizeEnabled(env) || !env.VECTORIZE) {
    return false;
  }
  const chunkSize = 100;
  try {
    for (let i = 0; i < vectors.length; i += chunkSize) {
      await env.VECTORIZE.upsert(vectors.slice(i, i + chunkSize));
    }
    return true;
  } catch (err) {
    if (isVectorizeRemoteError(err)) {
      return false;
    }
    console.warn("Vectorize upsert degraded to D1-only:", err);
    return false;
  }
}

export interface VectorizeQueryOptions {
  topK: number;
  clsName?: string | null;
  camIds?: string[] | null;
  sinceMs?: number | null;
  untilMs?: number | null;
}

export async function safeVectorizeQuery(
  env: Env,
  vector: number[],
  options: VectorizeQueryOptions
): Promise<VectorizeMatches | null> {
  if (!isVectorizeEnabled(env) || !env.VECTORIZE) {
    return null;
  }
  const topK = Math.min(Math.max(1, Math.trunc(options.topK)), MAX_TOP_K);
  const filter: VectorizeVectorMetadataFilter = {};
  if (options.clsName) {
    filter.cls_name = options.clsName;
  }
  if (options.camIds && options.camIds.length === 1) {
    filter.cam_id = options.camIds[0];
  } else if (options.camIds && options.camIds.length > 1) {
    filter.cam_id = { $in: options.camIds };
  }
  if (options.sinceMs != null) {
    filter.end_ts_ms = { $gte: options.sinceMs };
  }
  if (options.untilMs != null) {
    filter.start_ts_ms = { $lte: options.untilMs };
  }

  const queryOpts: VectorizeQueryOptions & {
    returnMetadata: "all";
    returnValues: false;
    filter?: VectorizeVectorMetadataFilter;
  } = {
    topK,
    returnMetadata: "all",
    returnValues: false,
  };
  if (Object.keys(filter).length > 0) {
    queryOpts.filter = filter;
  }

  try {
    return await env.VECTORIZE.query(vector, queryOpts);
  } catch (err) {
    if (isVectorizeRemoteError(err)) {
      return null;
    }
    console.warn("Vectorize query failed, falling back to D1:", err);
    return null;
  }
}

export type VectorizeDeleteStatus = "deleted" | "skipped_local" | "transient_error";

export async function safeVectorizeDeleteByIds(
  env: Env,
  ids: string[]
): Promise<VectorizeDeleteStatus> {
  const cleanIds = ids.filter((id) => typeof id === "string" && id.length > 0);
  if (cleanIds.length === 0 || !isVectorizeEnabled(env) || !env.VECTORIZE) {
    return "skipped_local";
  }
  try {
    await env.VECTORIZE.deleteByIds(cleanIds);
    return "deleted";
  } catch (err) {
    if (isVectorizeRemoteError(err)) {
      return "skipped_local";
    }
    console.warn("Vectorize deleteByIds transient failure:", err);
    return "transient_error";
  }
}

interface D1TrackletSearchRow {
  tracklet_uid: string;
  cam_id: string;
  local_id: number;
  global_id: string;
  cls_name: string;
  start_ts_ms: number;
  end_ts_ms: number;
  emb_f16_b64: string;
  cam_history_json: string | null;
}

function parseCamHistory(rawJson: string | null | undefined, fallbackCam: string): string[] {
  if (rawJson) {
    try {
      const parsed = JSON.parse(rawJson);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed.map((c) => String(c));
      }
    } catch {
      // Ignore malformed JSON and use fallbackCam
    }
  }
  return [fallbackCam];
}

export async function searchTrackletsInD1(
  db: D1Database,
  queryVec: number[],
  options: VectorizeQueryOptions
): Promise<ReIDSearchHit[]> {
  if (options.camIds && options.camIds.length === 0) {
    return [];
  }

  const clauses: string[] = ["ct.emb_f16_b64 IS NOT NULL"];
  const params: (string | number)[] = [];

  if (options.clsName) {
    clauses.push("ct.cls_name = ?");
    params.push(options.clsName);
  }
  if (options.camIds && options.camIds.length > 0) {
    clauses.push("ct.cam_id IN (SELECT value FROM json_each(?))");
    params.push(JSON.stringify(options.camIds));
  }
  if (options.sinceMs != null) {
    clauses.push("ct.end_ts_ms >= ?");
    params.push(options.sinceMs);
  }
  if (options.untilMs != null) {
    clauses.push("ct.start_ts_ms <= ?");
    params.push(options.untilMs);
  }

  const sql = `
    SELECT
      ct.tracklet_uid,
      ct.cam_id,
      ct.local_id,
      ct.global_id,
      ct.cls_name,
      ct.start_ts_ms,
      ct.end_ts_ms,
      ct.emb_f16_b64,
      gt.cam_history_json
    FROM closed_tracklets ct
    LEFT JOIN global_tracks gt ON gt.global_id = ct.global_id
    WHERE ${clauses.join(" AND ")}
    ORDER BY ct.end_ts_ms DESC
    LIMIT ?
  `;
  const result = await db
    .prepare(sql)
    .bind(...params, D1_SCAN_LIMIT)
    .all<D1TrackletSearchRow>();

  const hits: ReIDSearchHit[] = [];
  for (const row of result.results ?? []) {
    let rowVec: number[];
    try {
      rowVec = f16B64ToFloat32(row.emb_f16_b64);
    } catch {
      continue;
    }
    let dot = 0;
    for (let i = 0; i < EMBEDDING_DIM; i++) {
      dot += rowVec[i] * queryVec[i];
    }
    const score = Math.max(-1, Math.min(1, dot));
    hits.push({
      global_id: row.global_id,
      cam_id: row.cam_id,
      local_id: Number(row.local_id),
      cls_name: row.cls_name,
      score,
      start_ts_ms: Number(row.start_ts_ms),
      end_ts_ms: Number(row.end_ts_ms),
      cam_history: parseCamHistory(row.cam_history_json, row.cam_id),
    });
  }

  hits.sort((a, b) => b.score - a.score);
  const topK = Math.min(Math.max(1, Math.trunc(options.topK)), MAX_TOP_K);
  return hits.slice(0, topK);
}
