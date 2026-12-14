import { createHmac } from "node:crypto";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { Miniflare, convertV4MiniflareOptions } from "miniflare";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKER_ROOT = path.resolve(__dirname, "..");
const MIGRATION_SQL = readFileSync(
  path.join(WORKER_ROOT, "migrations/0001_init.sql"),
  "utf8"
);

const SYNC_SECRET = "test-edge-sync-secret-0123456789";
const OPERATOR_TOKEN = "op-secret-token-abcdef";
const ALLOWED_ORIGIN = "https://ops-ui.example.com";

function signRawBytes(
  rawBytes: Uint8Array,
  secret: string,
  tsSec: number
): Record<string, string> {
  const prefix = new TextEncoder().encode(`${tsSec}.`);
  const payload = new Uint8Array(prefix.length + rawBytes.length);
  payload.set(prefix, 0);
  payload.set(rawBytes, prefix.length);
  const sig = createHmac("sha256", secret).update(payload).digest("hex");
  return {
    "X-Edge-Timestamp": String(tsSec),
    "X-Edge-Signature": `sha256=${sig}`,
  };
}

function makeUnitF16B64(seed: number, dim = 512): string {
  const vec = new Float32Array(dim);
  let normSq = 0;
  for (let i = 0; i < dim; i++) {
    const v = Math.sin(seed * 13.37 + i * 0.17);
    vec[i] = v;
    normSq += v * v;
  }
  const norm = Math.sqrt(normSq);
  const u16 = new Uint16Array(dim);
  const dv = new DataView(new ArrayBuffer(4));
  for (let i = 0; i < dim; i++) {
    dv.setFloat32(0, vec[i] / norm, true);
    const f32 = dv.getUint32(0, true);
    const sign = (f32 >>> 16) & 0x8000;
    const exp = ((f32 >>> 23) & 0xff) - 127 + 15;
    const frac = f32 & 0x7fffff;
    if (exp <= 0) {
      u16[i] = sign;
    } else if (exp >= 31) {
      u16[i] = sign | 0x7c00;
    } else {
      u16[i] = sign | (exp << 10) | (frac >>> 13);
    }
  }
  return Buffer.from(u16.buffer).toString("base64");
}

function makeJpegBytes(extraLen = 32): Uint8Array {
  const bytes = new Uint8Array(4 + extraLen);
  bytes[0] = 0xff;
  bytes[1] = 0xd8;
  bytes[2] = 0xff;
  bytes[3] = 0xe0;
  for (let i = 4; i < bytes.length; i++) {
    bytes[i] = (i * 37) & 0xff;
  }
  return bytes;
}

function makeRrdBytes(extraLen = 32): Uint8Array {
  const bytes = new Uint8Array(4 + extraLen);
  bytes[0] = 0x52; // R
  bytes[1] = 0x52; // R
  bytes[2] = 0x46; // F
  bytes[3] = 0x32; // 2
  for (let i = 4; i < bytes.length; i++) {
    bytes[i] = (i * 19) & 0xff;
  }
  return bytes;
}

async function bundleWorker(): Promise<string> {
  const result = await build({
    entryPoints: [path.join(WORKER_ROOT, "src/index.ts")],
    bundle: true,
    write: false,
    format: "esm",
    target: "es2022",
    platform: "neutral",
  });
  return result.outputFiles[0].text;
}

async function applySql(mf: Miniflare, sql: string): Promise<void> {
  const db = await mf.getD1Database("DB");
  const stmts = sql
    .split(/;\s*\n/)
    .map((s) =>
      s
        .split("\n")
        .filter((line) => !line.trimStart().startsWith("--"))
        .join("\n")
        .trim()
    )
    .filter(Boolean);
  for (const stmt of stmts) {
    await db.prepare(stmt).run();
  }
}

describe("Cloudflare Worker E2E (Miniflare D1 + R2)", () => {
  let workerCode: string;
  let mfNoR2: Miniflare;
  let mfWithR2: Miniflare;

  beforeAll(async () => {
    workerCode = await bundleWorker();

    mfNoR2 = new Miniflare(
      convertV4MiniflareOptions({
        modules: [{ type: "ESModule", path: "index.mjs", contents: workerCode }],
        compatibilityDate: "2024-12-01",
        d1Databases: { DB: "edge-mtmc-db-nor2" },
        bindings: {
          RETENTION_DAYS: "14",
          MAX_EVIDENCE_BLOBS: "5",
          ENABLE_VECTORIZE: "false",
          CLOUD_PUBLIC_READ: "false",
          CLOUD_SYNC_SECRET: SYNC_SECRET,
          OPERATOR_API_TOKEN: OPERATOR_TOKEN,
          ALLOWED_ORIGINS: ALLOWED_ORIGIN,
          LIVE_TUNNEL_URL: "https://tunnel.example.com/go2rtc",
        },
      })
    );
    await applySql(mfNoR2, MIGRATION_SQL);

    mfWithR2 = new Miniflare(
      convertV4MiniflareOptions({
        modules: [{ type: "ESModule", path: "index.mjs", contents: workerCode }],
        compatibilityDate: "2024-12-01",
        d1Databases: { DB: "edge-mtmc-db-r2" },
        r2Buckets: { EVIDENCE_BUCKET: "edge-mtmc-r2" },
        bindings: {
          RETENTION_DAYS: "14",
          MAX_EVIDENCE_BLOBS: "500",
          ENABLE_VECTORIZE: "false",
          CLOUD_PUBLIC_READ: "false",
          CLOUD_SYNC_SECRET: SYNC_SECRET,
          OPERATOR_API_TOKEN: OPERATOR_TOKEN,
          ALLOWED_ORIGINS: ALLOWED_ORIGIN,
          LIVE_TUNNEL_URL: "http://insecure.example.com/go2rtc",
        },
      })
    );
    await applySql(mfWithR2, MIGRATION_SQL);
  });

  afterAll(async () => {
    await mfNoR2?.dispose();
    await mfWithR2?.dispose();
  });

  it("serves public /health and /api/v1/ui/config with sanitized live tunnel URL", async () => {
    const healthRes = await mfNoR2.dispatchFetch("http://localhost/health");
    expect(healthRes.status).toBe(200);
    const health = (await healthRes.json()) as Record<string, unknown>;
    expect(health.status).toBe("ok");
    expect(health.r2_enabled).toBe(false);

    const cfgRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/ui/config");
    expect(cfgRes.status).toBe(200);
    const cfg = (await cfgRes.json()) as Record<string, unknown>;
    expect(cfg.go2rtc_url).toBe("https://tunnel.example.com/go2rtc");
    expect(cfg.cloud_public_read).toBe(false);
    expect(cfg.r2_enabled).toBe(false);

    // http:// non-relative URL must be stripped/sanitized to fallback "/go2rtc"
    const badCfgRes = await mfWithR2.dispatchFetch("http://localhost/api/v1/ui/config");
    expect(badCfgRes.status).toBe(200);
    const badCfg = (await badCfgRes.json()) as Record<string, unknown>;
    expect(badCfg.go2rtc_url).toBe("/go2rtc");
    expect(badCfg.live_tunnel_url).toBeNull();
    expect(badCfg.r2_enabled).toBe(true);
  });

  it("handles CORS OPTIONS preflight before auth and restricts ACAO to ALLOWED_ORIGINS", async () => {
    const okOpt = await mfNoR2.dispatchFetch("http://localhost/api/v1/alerts", {
      method: "OPTIONS",
      headers: { Origin: ALLOWED_ORIGIN },
    });
    expect(okOpt.status).toBe(204);
    expect(okOpt.headers.get("Access-Control-Allow-Origin")).toBe(ALLOWED_ORIGIN);
    expect(okOpt.headers.get("Vary")).toContain("Origin");

    const badOpt = await mfNoR2.dispatchFetch("http://localhost/api/v1/alerts", {
      method: "OPTIONS",
      headers: { Origin: "https://evil.attacker.test" },
    });
    expect(badOpt.status).toBe(204);
    expect(badOpt.headers.get("Access-Control-Allow-Origin")).toBeNull();
    expect(badOpt.headers.get("Vary")).toContain("Origin");
  });

  it("enforces HMAC-SHA256 +/-300s replay window and raw-bytes verification", async () => {
    const bodyStr = JSON.stringify({
      alert_id: "alrt-replay-1",
      rule_type: "INTRUSION",
      severity: "P1",
      global_id: "G001",
      cam_id: "C01",
      zone_id: "Z1",
      state: "CONFIRMED",
      triggered_ts_ms: 1_700_000_000_000,
      confirmed_ts_ms: 1_700_000_005_000,
    });
    const raw = new TextEncoder().encode(bodyStr);
    const nowSec = Math.floor(Date.now() / 1000);

    // Stale timestamp (> 300s old) -> 401
    const staleHdrs = signRawBytes(raw, SYNC_SECRET, nowSec - 305);
    const staleRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/ingest/alert", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...staleHdrs },
      body: raw,
    });
    expect(staleRes.status).toBe(401);

    // Non-digit timestamp -> 401
    const badTsRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/ingest/alert", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Edge-Timestamp": `${nowSec}.5`,
        "X-Edge-Signature": staleHdrs["X-Edge-Signature"],
      },
      body: raw,
    });
    expect(badTsRes.status).toBe(401);

    // Valid binary JPEG with bytes >= 0x80 (would corrupt under UTF-8 .text()!)
    const jpeg = makeJpegBytes(120);
    const jpegHdrs = signRawBytes(jpeg, SYNC_SECRET, nowSec);
    const evRes = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/ingest/evidence/crop/alrt-bin-1",
      {
        method: "POST",
        headers: { "Content-Type": "image/jpeg", ...jpegHdrs },
        body: jpeg,
      }
    );
    expect(evRes.status).toBe(200);
    const evJson = (await evRes.json()) as { evidence_key: string };
    expect(evJson.evidence_key).toBe("crops/alrt-bin-1.jpg");
  });

  it("enforces fail-closed read auth when CLOUD_PUBLIC_READ=false and PATCH auth always", async () => {
    const unauthAlerts = await mfNoR2.dispatchFetch("http://localhost/api/v1/alerts");
    expect(unauthAlerts.status).toBe(401);

    const unauthEvidence = await mfNoR2.dispatchFetch(
      "http://localhost/evidence/crops/alrt-bin-1.jpg"
    );
    expect(unauthEvidence.status).toBe(401);

    const authEvidence = await mfNoR2.dispatchFetch(
      "http://localhost/evidence/crops/alrt-bin-1.jpg",
      { headers: { Authorization: `Bearer ${OPERATOR_TOKEN}` } }
    );
    expect(authEvidence.status).toBe(200);
    expect(authEvidence.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(authEvidence.headers.get("Content-Security-Policy")).toBe(
      "default-src 'none'; sandbox"
    );
    expect(authEvidence.headers.get("Cache-Control")).toBe("private, no-store");
    const gotBytes = new Uint8Array(await authEvidence.arrayBuffer());
    expect(gotBytes).toEqual(makeJpegBytes(120));
  });

  it("rejects invalid magic bytes, handles D1 MAX_EVIDENCE_BLOBS=5 cap and 501 CV_CLOUD_R2_DISABLED", async () => {
    const nowSec = Math.floor(Date.now() / 1000);

    // Bad magic bytes -> 400
    const badBytes = new Uint8Array([0x47, 0x49, 0x46, 0x38, 0x39, 0x61]); // GIF89a
    const badRes = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/ingest/evidence/crop/bad-magic",
      {
        method: "POST",
        headers: signRawBytes(badBytes, SYNC_SECRET, nowSec),
        body: badBytes,
      }
    );
    expect(badRes.status).toBe(400);

    // >64 KB crop without R2 -> 501 CV_CLOUD_R2_DISABLED
    const bigJpeg = makeJpegBytes(70_000);
    const bigRes = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/ingest/evidence/crop/too-big-no-r2",
      {
        method: "POST",
        headers: signRawBytes(bigJpeg, SYNC_SECRET, nowSec),
        body: bigJpeg,
      }
    );
    expect(bigRes.status).toBe(501);
    const bigErr = (await bigRes.json()) as { error: { code: string } };
    expect(bigErr.error.code).toBe("CV_CLOUD_R2_DISABLED");

    // .rrd without R2 -> 501 CV_CLOUD_R2_DISABLED
    const rrd = makeRrdBytes(64);
    const rrdNoR2 = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/ingest/evidence/rrd/trk-1",
      {
        method: "POST",
        headers: signRawBytes(rrd, SYNC_SECRET, nowSec),
        body: rrd,
      }
    );
    expect(rrdNoR2.status).toBe(501);

    // Insert 6 small crops with MAX_EVIDENCE_BLOBS=5 -> pruned to <=5 rows
    for (let i = 0; i < 6; i++) {
      const jpg = makeJpegBytes(16 + i);
      const res = await mfNoR2.dispatchFetch(
        `http://localhost/api/v1/ingest/evidence/crop/cap-item-${i}`,
        {
          method: "POST",
          headers: signRawBytes(jpg, SYNC_SECRET, nowSec),
          body: jpg,
        }
      );
      expect(res.status).toBe(200);
    }
    const db = await mfNoR2.getD1Database("DB");
    const countRow = await db
      .prepare("SELECT COUNT(*) AS cnt FROM evidence_blobs")
      .first<{ cnt: number }>();
    expect(countRow?.cnt).toBeLessThanOrEqual(5);

    // With R2 enabled: .rrd succeeds + GET returns attachment + security headers
    const rrdOk = await mfWithR2.dispatchFetch(
      "http://localhost/api/v1/ingest/evidence/rrd/trk-r2-1",
      {
        method: "POST",
        headers: signRawBytes(rrd, SYNC_SECRET, nowSec),
        body: rrd,
      }
    );
    expect(rrdOk.status).toBe(200);
    const getRrd = await mfWithR2.dispatchFetch(
      "http://localhost/evidence/replays/trk-r2-1.rrd",
      { headers: { Authorization: `Bearer ${OPERATOR_TOKEN}` } }
    );
    expect(getRrd.status).toBe(200);
    expect(getRrd.headers.get("Content-Disposition")).toContain("attachment");
    expect(getRrd.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(getRrd.headers.get("Content-Security-Policy")).toBe("default-src 'none'; sandbox");
  });

  it("handles alert ingest, crop target_id binding, ACKED protection, track-closed, track-merged aliases & $.owner_global_id, and D1 ReID search", async () => {
    const nowMs = Date.now();
    const nowSec = Math.floor(nowMs / 1000);

    // 1. Ingest topology
    const topoRaw = new TextEncoder().encode(
      JSON.stringify({
        cameras: [
          {
            cam_id: "C01",
            name: "Gate North",
            ground_z0: 0.0,
            rois: [
              {
                zone_id: "Z_NO_PARK",
                zone_type: "no_parking",
                coord_space: "world",
                vertices: [
                  [0, 0],
                  [5, 0],
                  [5, 5],
                  [0, 5],
                ],
                enabled: true,
                params: {},
              },
            ],
          },
        ],
      })
    );
    const topoRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/ingest/topology", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...signRawBytes(topoRaw, SYNC_SECRET, nowSec),
      },
      body: topoRaw,
    });
    expect(topoRes.status).toBe(200);

    // 2. Ingest alert with special chars in alert_id + owner_global_id
    const alertRaw = new TextEncoder().encode(
      JSON.stringify({
        alert_id: "alrt:cam01:001",
        rule_type: "ILLEGAL_PARKING",
        severity: "P1",
        global_id: "G_OLD_1",
        cam_id: "C01",
        zone_id: "Z_NO_PARK",
        state: "CONFIRMED",
        triggered_ts_ms: nowMs - 10_000,
        confirmed_ts_ms: nowMs - 5_000,
        dwell_sec: 12.5,
        evidence_meta: { cls_name: "car", owner_global_id: "G_OLD_1" },
        updated_ts_ms: nowMs - 5_000,
      })
    );
    const alertRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/ingest/alert", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...signRawBytes(alertRaw, SYNC_SECRET, nowSec),
      },
      body: alertRaw,
    });
    expect(alertRes.status).toBe(200);

    // 3. Upload crop with target_id referencing original alert_id
    const cropBytes = makeJpegBytes(64);
    const cropRes = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/ingest/evidence/crop/alrt:cam01:001?target_id=alrt%3Acam01%3A001",
      {
        method: "POST",
        headers: signRawBytes(cropBytes, SYNC_SECRET, nowSec),
        body: cropBytes,
      }
    );
    expect(cropRes.status).toBe(200);
    const cropJson = (await cropRes.json()) as { evidence_key: string };
    expect(cropJson.evidence_key).toBe("crops/alrt_cam01_001.jpg");

    // 4. Operator PATCHes alert to ACKED
    const patchRes = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/alerts/alrt%3Acam01%3A001",
      {
        method: "PATCH",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${OPERATOR_TOKEN}`,
        },
        body: JSON.stringify({ action: "ack", note: "dispatched patrol" }),
      }
    );
    expect(patchRes.status).toBe(200);
    const patched = (await patchRes.json()) as { state: string; ack_note: string };
    expect(patched.state).toBe("ACKED");
    expect(patched.ack_note).toBe("dispatched patrol");

    // 5. Late CONFIRMED/RESOLVED alert re-ingest must NOT overwrite ACKED state
    const staleAlertRaw = new TextEncoder().encode(
      JSON.stringify({
        alert_id: "alrt:cam01:001",
        rule_type: "ILLEGAL_PARKING",
        severity: "P1",
        global_id: "G_OLD_1",
        cam_id: "C01",
        zone_id: "Z_NO_PARK",
        state: "RESOLVED",
        triggered_ts_ms: nowMs - 10_000,
        confirmed_ts_ms: nowMs - 5_000,
        evidence_meta: { cls_name: "car", owner_global_id: "G_OLD_1", extra: "kept" },
        updated_ts_ms: nowMs + 1_000,
      })
    );
    const reIngest = await mfNoR2.dispatchFetch("http://localhost/api/v1/ingest/alert", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...signRawBytes(staleAlertRaw, SYNC_SECRET, nowSec),
      },
      body: staleAlertRaw,
    });
    expect(reIngest.status).toBe(200);

    // 6. Ingest closed tracklet for G_OLD_1 with emb_f16_b64
    const embA = makeUnitF16B64(1.0);
    const embB = makeUnitF16B64(2.0);
    const trkRaw = new TextEncoder().encode(
      JSON.stringify({
        tracklet_uid: "C01:10:gen1",
        global_id: "G_OLD_1",
        cam_id: "C01",
        local_id: 10,
        cls_name: "car",
        start_ts_ms: nowMs - 20_000,
        end_ts_ms: nowMs - 2_000,
        best_quality_score: 0.92,
        emb_f16_b64: embA,
        cam_history: ["C01"],
        world_path: [[1.0, 2.0]],
        status: "closed",
        updated_ts_ms: nowMs - 2_000,
      })
    );
    const trkRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/ingest/track-closed", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...signRawBytes(trkRaw, SYNC_SECRET, nowSec),
      },
      body: trkRaw,
    });
    expect(trkRes.status).toBe(200);

    // 7. Merge G_OLD_1 -> G_TARGET_2, then G_TARGET_2 -> G_FINAL_3 (alias chain!)
    for (const [src, dst] of [
      ["G_OLD_1", "G_TARGET_2"],
      ["G_TARGET_2", "G_FINAL_3"],
    ]) {
      const mRaw = new TextEncoder().encode(
        JSON.stringify({
          source_global_id: src,
          target_global_id: dst,
          confidence: 0.95,
          ts_ms: nowMs,
        })
      );
      const mRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/ingest/track-merged", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...signRawBytes(mRaw, SYNC_SECRET, nowSec),
        },
        body: mRaw,
      });
      expect(mRes.status).toBe(200);
    }

    // Verify alert kept ACKED, kept evidence_key, and rebound both global_id & $.owner_global_id -> G_FINAL_3
    const alertsRes = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/alerts?global_id=G_OLD_1",
      { headers: { Authorization: `Bearer ${OPERATOR_TOKEN}` } }
    );
    expect(alertsRes.status).toBe(200);
    const alertsBody = (await alertsRes.json()) as {
      alerts: Array<{
        alert_id: string;
        state: string;
        global_id: string;
        evidence_key?: string | null;
        evidence_meta: Record<string, unknown>;
      }>;
      total: number;
    };
    const found = alertsBody.alerts.find((a) => a.alert_id === "alrt:cam01:001");
    expect(found).toBeDefined();
    expect(found?.state).toBe("ACKED");
    expect(found?.global_id).toBe("G_FINAL_3");
    expect(found?.evidence_meta.owner_global_id).toBe("G_FINAL_3");
    expect(found?.evidence_key).toBe("crops/alrt_cam01_001.jpg");

    // Verify GET /api/v1/tracks/global/G_OLD_1 resolves through alias chain to G_FINAL_3
    const detailRes = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/tracks/global/G_OLD_1",
      { headers: { Authorization: `Bearer ${OPERATOR_TOKEN}` } }
    );
    expect(detailRes.status).toBe(200);
    const detail = (await detailRes.json()) as {
      global_id: string;
      local_tracklets: Array<{
        tracklet_instance_uid: string;
        has_embedding?: boolean;
      }>;
    };
    expect(detail.global_id).toBe("G_FINAL_3");
    expect(detail.local_tracklets.some((t) => t.tracklet_instance_uid === "C01:10:gen1")).toBe(
      true
    );
    expect(detail.local_tracklets[0].has_embedding).toBe(true);
    expect("emb_f16_b64" in detail.local_tracklets[0]).toBe(false);

    // 8. Re-ID search in D1 fallback mode (ENABLE_VECTORIZE=false) via tracklet_uid, emb_b64, AND embedding[]
    const searchUidRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/search/reid", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${OPERATOR_TOKEN}`,
      },
      body: JSON.stringify({ tracklet_uid: "C01:10:gen1", top_k: 5, cls_name: "car" }),
    });
    expect(searchUidRes.status).toBe(200);
    const searchUid = (await searchUidRes.json()) as {
      hits: Array<{ global_id: string; score: number; cam_id: string }>;
    };
    expect(searchUid.hits.length).toBeGreaterThanOrEqual(1);
    expect(searchUid.hits[0].global_id).toBe("G_FINAL_3");
    expect(searchUid.hits[0].score).toBeGreaterThan(0.99);

    const missingUidRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/search/reid", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${OPERATOR_TOKEN}`,
      },
      body: JSON.stringify({ tracklet_uid: "C01:999:missing", top_k: 5 }),
    });
    expect(missingUidRes.status).toBe(404);

    const searchB64Res = await mfNoR2.dispatchFetch("http://localhost/api/v1/search/reid", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${OPERATOR_TOKEN}`,
      },
      body: JSON.stringify({ emb_b64: embA, top_k: 5, cls_name: "car" }),
    });
    expect(searchB64Res.status).toBe(200);
    const searchB64 = (await searchB64Res.json()) as {
      hits: Array<{ global_id: string; score: number; cam_id: string }>;
    };
    expect(searchB64.hits.length).toBeGreaterThanOrEqual(1);
    expect(searchB64.hits[0].global_id).toBe("G_FINAL_3");
    expect(searchB64.hits[0].score).toBeGreaterThan(0.99);

    // Also test embedding number[] input (different vector embB vs embA)
    const vec512 = Array.from({ length: 512 }, (_, i) => Math.sin(1.0 * 13.37 + i * 0.17));
    const searchVecRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/search/reid", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${OPERATOR_TOKEN}`,
      },
      body: JSON.stringify({ embedding: vec512, top_k: 5, cam_ids: ["C01"] }),
    });
    expect(searchVecRes.status).toBe(200);
    const searchVec = (await searchVecRes.json()) as {
      hits: Array<{ global_id: string; score: number }>;
    };
    expect(searchVec.hits[0].global_id).toBe("G_FINAL_3");
    expect(searchVec.hits[0].score).toBeGreaterThan(0.99);

    // Non-matching class filter returns 0 hits
    const missRes = await mfNoR2.dispatchFetch("http://localhost/api/v1/search/reid", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${OPERATOR_TOKEN}`,
      },
      body: JSON.stringify({ emb_b64: embB, top_k: 5, cls_name: "truck" }),
    });
    expect(missRes.status).toBe(200);
    const missJson = (await missRes.json()) as { hits: unknown[] };
    expect(missJson.hits).toHaveLength(0);

    // Topology GET check
    const getTopo = await mfNoR2.dispatchFetch("http://localhost/api/v1/cameras/topology", {
      headers: { Authorization: `Bearer ${OPERATOR_TOKEN}` },
    });
    expect(getTopo.status).toBe(200);
    const topoOut = (await getTopo.json()) as {
      cameras: Array<{ cam_id: string; rois: Array<{ zone_id: string }> }>;
    };
    expect(topoOut.cameras[0].cam_id).toBe("C01");
    expect(topoOut.cameras[0].rois[0].zone_id).toBe("Z_NO_PARK");

    // Global tracks list check (status=closed & cls=car)
    const listTracks = await mfNoR2.dispatchFetch(
      "http://localhost/api/v1/tracks/global?status=all&cls=car",
      { headers: { Authorization: `Bearer ${OPERATOR_TOKEN}` } }
    );
    expect(listTracks.status).toBe(200);
    const tracksJson = (await listTracks.json()) as {
      tracks: Array<{ global_id: string; cls_name: string }>;
    };
    expect(tracksJson.tracks.some((t) => t.global_id === "G_FINAL_3")).toBe(true);

    // Path traversal / invalid evidence key rejected with 400
    const badEvGet = await mfNoR2.dispatchFetch(
      "http://localhost/evidence/crops/..%2Fsecret.jpg",
      { headers: { Authorization: `Bearer ${OPERATOR_TOKEN}` } }
    );
    expect(badEvGet.status).toBe(400);

    // Invalid zero-norm ReID query rejected with 400
    const zeroVec = new Array(512).fill(0);
    const zeroSearch = await mfNoR2.dispatchFetch("http://localhost/api/v1/search/reid", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${OPERATOR_TOKEN}`,
      },
      body: JSON.stringify({ embedding: zeroVec }),
    });
    expect(zeroSearch.status).toBe(400);
  });

  it("supports CLOUD_PUBLIC_READ=true for reads while keeping PATCH fail-closed", async () => {
    const mfPublic = new Miniflare(
      convertV4MiniflareOptions({
        modules: [{ type: "ESModule", path: "index.mjs", contents: workerCode }],
        compatibilityDate: "2024-12-01",
        d1Databases: { DB: "edge-mtmc-db-pub" },
        bindings: {
          RETENTION_DAYS: "14",
          MAX_EVIDENCE_BLOBS: "500",
          ENABLE_VECTORIZE: "false",
          CLOUD_PUBLIC_READ: "true",
          CLOUD_SYNC_SECRET: SYNC_SECRET,
          OPERATOR_API_TOKEN: OPERATOR_TOKEN,
        },
      })
    );
    try {
      await applySql(mfPublic, MIGRATION_SQL);
      const alertsRes = await mfPublic.dispatchFetch("http://localhost/api/v1/alerts");
      expect(alertsRes.status).toBe(200);

      const patchNoAuth = await mfPublic.dispatchFetch(
        "http://localhost/api/v1/alerts/nonexistent",
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "ack" }),
        }
      );
      expect(patchNoAuth.status).toBe(401);
    } finally {
      await mfPublic.dispose();
    }
  });
});
