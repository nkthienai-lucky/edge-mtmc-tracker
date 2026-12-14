import { readFileSync } from "node:fs";
import { createHmac } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Miniflare, convertV4MiniflareOptions } from "miniflare";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { verifyEdgeHmac, verifyOperatorBearer } from "../src/auth";
import worker, { sanitizeLiveTunnelUrl } from "../src/index";
import { pruneExpiredData } from "../src/storage";
import type { Env } from "../src/types";
import {
  computeVecId,
  f16B64ToFloat32,
  floatArrayToF16B64,
  safeVectorizeQuery,
} from "../src/vectorize";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKER_ROOT = path.resolve(__dirname, "..");
const MIGRATION_SQL = readFileSync(
  path.join(WORKER_ROOT, "migrations/0001_init.sql"),
  "utf8"
);

describe("Worker unit modules (auth, vectorize fallback, scheduled prune order)", () => {
  let mf: Miniflare;
  let db: D1Database;

  beforeAll(async () => {
    mf = new Miniflare(
      convertV4MiniflareOptions({
        modules: [
          {
            type: "ESModule",
            path: "noop.mjs",
            contents: "export default { fetch() { return new Response('ok'); } };",
          },
        ],
        compatibilityDate: "2024-12-01",
        d1Databases: { DB: "unit-db" },
      })
    );
    db = (await mf.getD1Database("DB")) as unknown as D1Database;
    const stmts = MIGRATION_SQL.split(/;\s*\n/)
      .map((s) =>
        s
          .split("\n")
          .filter((l) => !l.trimStart().startsWith("--"))
          .join("\n")
          .trim()
      )
      .filter(Boolean);
    for (const stmt of stmts) {
      await db.prepare(stmt).run();
    }
  });

  afterAll(async () => {
    await mf?.dispose();
  });

  it("round-trips IEEE-754 float16 Base64 embeddings and produces deterministic <=64B vec_id", async () => {
    const raw = Array.from({ length: 512 }, (_, i) => Math.cos(i * 0.23) * 2.5);
    const b64 = floatArrayToF16B64(raw);
    const decoded = f16B64ToFloat32(b64);
    expect(decoded).toHaveLength(512);
    const norm = Math.sqrt(decoded.reduce((acc, v) => acc + v * v, 0));
    expect(norm).toBeCloseTo(1.0, 2);

    const shortId = await computeVecId("C01:42:gen1");
    expect(shortId).toBe("C01:42:gen1");

    const longUid = "cam_extremely_long_identifier_".repeat(4);
    const hashed = await computeVecId(longUid);
    expect(new TextEncoder().encode(hashed).length).toBeLessThanOrEqual(64);
    expect(await computeVecId(longUid)).toBe(hashed);
  });

  it("fails closed on OPERATOR_API_TOKEN missing (503) and invalid (401)", async () => {
    const r503 = await verifyOperatorBearer(new Headers(), undefined);
    expect(r503.ok).toBe(false);
    if (!r503.ok) expect(r503.status).toBe(503);

    const r401 = await verifyOperatorBearer(
      new Headers({ Authorization: "Bearer wrong-token" }),
      "expected-token"
    );
    expect(r401.ok).toBe(false);
    if (!r401.ok) expect(r401.status).toBe(401);

    const r200 = await verifyOperatorBearer(
      new Headers({ Authorization: "Bearer expected-token" }),
      "expected-token"
    );
    expect(r200.ok).toBe(true);
  });

  it("catches Vectorize 'needs to be run remotely' and degrades cleanly without throwing 500", async () => {
    const stubVectorize = {
      async query() {
        throw new Error("Binding VECTORIZE needs to be run remotely");
      },
      async upsert() {
        throw new Error("Binding VECTORIZE needs to be run remotely");
      },
      async deleteByIds() {
        throw new Error("Binding VECTORIZE needs to be run remotely");
      },
    } as unknown as VectorizeIndex;

    const env = {
      DB: db,
      VECTORIZE: stubVectorize,
      ENABLE_VECTORIZE: "true",
    } as Env;

    const vec = Array.from({ length: 512 }, (_, i) => (i === 0 ? 1 : 0));
    const res = await safeVectorizeQuery(env, vec, { topK: 10 });
    expect(res).toBeNull();
  });

  it("prunes expired data via Vectorize deleteByIds BEFORE D1 tracklet deletion and preserves referenced global_tracks", async () => {
    const events: string[] = [];
    const oldTs = 1_000_000;
    const freshTs = 10_000_000_000;
    const nowMs = freshTs;

    // Seed old & fresh records
    await db
      .prepare(
        "INSERT OR REPLACE INTO global_tracks (global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id, status, updated_ts_ms) VALUES (?, 'car', ?, ?, 'C01', 'closed', ?)"
      )
      .bind("G_EXPIRED", oldTs, oldTs, oldTs)
      .run();
    await db
      .prepare(
        "INSERT OR REPLACE INTO global_tracks (global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id, status, updated_ts_ms) VALUES (?, 'car', ?, ?, 'C01', 'active', ?)"
      )
      .bind("G_KEPT_REF", oldTs, oldTs, oldTs) // old updated_ts_ms, but referenced by fresh alert!
      .run();
    await db
      .prepare(
        "INSERT OR REPLACE INTO closed_tracklets (tracklet_uid, vec_id, cam_id, local_id, global_id, cls_name, start_ts_ms, end_ts_ms, updated_ts_ms) VALUES (?, ?, 'C01', 1, 'G_EXPIRED', 'car', ?, ?, ?)"
      )
      .bind("T_EXP_1", "VEC_EXP_1", oldTs, oldTs, oldTs)
      .run();
    await db
      .prepare(
        "INSERT OR REPLACE INTO alerts (alert_id, rule_type, severity, global_id, cam_id, zone_id, state, triggered_ts_ms, confirmed_ts_ms, updated_ts_ms) VALUES (?, 'INTRUSION', 'P1', 'G_KEPT_REF', 'C01', 'Z1', 'CONFIRMED', ?, ?, ?)"
      )
      .bind("A_FRESH", freshTs, freshTs, freshTs)
      .run();
    await db
      .prepare(
        "INSERT OR REPLACE INTO evidence_blobs (evidence_key, content_type, data_b64, size_bytes, created_ts_ms) VALUES (?, 'image/jpeg', 'AAAA', 3, ?)"
      )
      .bind("crops/old_blob.jpg", oldTs)
      .run();

    const mockVectorize = {
      async deleteByIds(ids: string[]) {
        const stillInD1 = await db
          .prepare("SELECT COUNT(*) AS cnt FROM closed_tracklets WHERE vec_id = ?")
          .bind(ids[0])
          .first<{ cnt: number }>();
        events.push(`vec_delete:${ids.join(",")}:d1_cnt=${stillInD1?.cnt}`);
        return { count: ids.length };
      },
    } as unknown as VectorizeIndex;

    const env = {
      DB: db,
      VECTORIZE: mockVectorize,
      ENABLE_VECTORIZE: "true",
      RETENTION_DAYS: "14",
    } as Env;

    await pruneExpiredData(env, nowMs);

    expect(events).toEqual(["vec_delete:VEC_EXP_1:d1_cnt=1"]);
    const remainingTracklet = await db
      .prepare("SELECT * FROM closed_tracklets WHERE tracklet_uid = 'T_EXP_1'")
      .first();
    expect(remainingTracklet).toBeNull();
    const expiredTrack = await db
      .prepare("SELECT * FROM global_tracks WHERE global_id = 'G_EXPIRED'")
      .first();
    expect(expiredTrack).toBeNull();
    const keptTrack = await db
      .prepare("SELECT * FROM global_tracks WHERE global_id = 'G_KEPT_REF'")
      .first();
    expect(keptTrack).not.toBeNull();
    const expiredBlob = await db
      .prepare("SELECT * FROM evidence_blobs WHERE evidence_key = 'crops/old_blob.jpg'")
      .first();
    expect(expiredBlob).toBeNull();

    // Also verify scheduled() export works
    await worker.scheduled(
      { cron: "0 3 * * *", scheduledTime: nowMs, noRetry() {} } as ScheduledController,
      env,
      { waitUntil(p: Promise<unknown>) { void p; }, passThroughOnException() {} } as ExecutionContext
    );
  });

  it("sanitizes live tunnel URLs strictly and rejects unsafe schemes/userinfo/queries", () => {
    expect(sanitizeLiveTunnelUrl("/go2rtc")).toBe("/go2rtc");
    expect(sanitizeLiveTunnelUrl("/go2rtc/")).toBe("/go2rtc");
    expect(sanitizeLiveTunnelUrl("/")).toBe("/");
    expect(sanitizeLiveTunnelUrl("/go2rtc/../etc")).toBeNull();
    expect(sanitizeLiveTunnelUrl("https://live.example.com/go2rtc/")).toBe(
      "https://live.example.com/go2rtc"
    );
    expect(sanitizeLiveTunnelUrl("https://live.example.com")).toBe("https://live.example.com");
    expect(sanitizeLiveTunnelUrl("http://live.example.com")).toBeNull();
    expect(sanitizeLiveTunnelUrl("//evil.example.com")).toBeNull();
    expect(sanitizeLiveTunnelUrl("javascript:alert(1)")).toBeNull();
    expect(sanitizeLiveTunnelUrl("https://user:pass@live.example.com")).toBeNull();
    expect(sanitizeLiveTunnelUrl("https://live.example.com?token=1")).toBeNull();
    expect(sanitizeLiveTunnelUrl("https://live.example.com#frag")).toBeNull();
  });

  it("verifies HMAC on raw non-UTF8 bytes and fails closed (503) if secret missing", async () => {
    const rawBytes = new Uint8Array([0xff, 0xd8, 0xff, 0x80, 0xfe, 0x00, 0xc3, 0x28]);
    const nowMs = 1_700_000_000_000;
    const tsSec = Math.floor(nowMs / 1000);
    const prefix = new TextEncoder().encode(`${tsSec}.`);
    const payload = new Uint8Array(prefix.length + rawBytes.length);
    payload.set(prefix, 0);
    payload.set(rawBytes, prefix.length);
    const sig = createHmac("sha256", "my-secret").update(payload).digest("hex");

    const ok = await verifyEdgeHmac(
      rawBytes,
      new Headers({
        "X-Edge-Timestamp": String(tsSec),
        "X-Edge-Signature": `sha256=${sig}`,
      }),
      "my-secret",
      nowMs
    );
    expect(ok.ok).toBe(true);

    const missingSecret = await verifyEdgeHmac(rawBytes, new Headers(), "", nowMs);
    expect(missingSecret.ok).toBe(false);
    if (!missingSecret.ok) expect(missingSecret.status).toBe(503);

    const futureReplay = await verifyEdgeHmac(
      rawBytes,
      new Headers({
        "X-Edge-Timestamp": String(tsSec + 301),
        "X-Edge-Signature": `sha256=${sig}`,
      }),
      "my-secret",
      nowMs
    );
    expect(futureReplay.ok).toBe(false);
    if (!futureReplay.ok) expect(futureReplay.status).toBe(401);
  });

  it("re-syncs Vectorize metadata on track-merged and enforces topK <= 50 & returnMetadata='all' on query", async () => {
    const upsertedBatches: VectorizeVector[][] = [];
    const queryCalls: Array<{ vector: number[]; options: unknown }> = [];
    const b64 = floatArrayToF16B64(
      Array.from({ length: 512 }, (_, i) => (i === 2 ? 1.0 : 0.0))
    );

    const fakeVectorize = {
      async upsert(vectors: VectorizeVector[]) {
        upsertedBatches.push(vectors);
        return { count: vectors.length };
      },
      async query(vector: number[], options: unknown) {
        queryCalls.push({ vector, options });
        return {
          count: 1,
          matches: [
            {
              id: "C02:7:gen1",
              score: 0.99,
              metadata: {
                global_id: "G_NEW_MERGED",
                cam_id: "C02",
                local_id: 7,
                cls_name: "person",
                start_ts_ms: 1000,
                end_ts_ms: 2000,
              },
            },
          ],
        };
      },
      async deleteByIds() {
        return { count: 0 };
      },
    } as unknown as VectorizeIndex;

    const env = {
      DB: db,
      VECTORIZE: fakeVectorize,
      ENABLE_VECTORIZE: "true",
      CLOUD_SYNC_SECRET: "sec",
      OPERATOR_API_TOKEN: "tok",
    } as Env;

    const nowSec = Math.floor(Date.now() / 1000);
    const sign = (raw: Uint8Array) => {
      const p = new TextEncoder().encode(`${nowSec}.`);
      const full = new Uint8Array(p.length + raw.length);
      full.set(p, 0);
      full.set(raw, p.length);
      return {
        "X-Edge-Timestamp": String(nowSec),
        "X-Edge-Signature": `sha256=${createHmac("sha256", "sec").update(full).digest("hex")}`,
      };
    };

    const trkPayload = new TextEncoder().encode(
      JSON.stringify({
        tracklet_uid: "C02:7:gen1",
        global_id: "G_OLD_SRC",
        cam_id: "C02",
        local_id: 7,
        cls_name: "person",
        start_ts_ms: 1000,
        end_ts_ms: 2000,
        emb_f16_b64: b64,
      })
    );
    const r1 = await worker.fetch(
      new Request("https://w.test/api/v1/ingest/track-closed", {
        method: "POST",
        headers: sign(trkPayload),
        body: trkPayload,
      }),
      env
    );
    expect(r1.status).toBe(200);
    expect(upsertedBatches).toHaveLength(1);
    expect(upsertedBatches[0][0].metadata?.global_id).toBe("G_OLD_SRC");

    const mergePayload = new TextEncoder().encode(
      JSON.stringify({
        source_global_id: "G_OLD_SRC",
        target_global_id: "G_NEW_MERGED",
        confidence: 0.9,
      })
    );
    const r2 = await worker.fetch(
      new Request("https://w.test/api/v1/ingest/track-merged", {
        method: "POST",
        headers: sign(mergePayload),
        body: mergePayload,
      }),
      env
    );
    expect(r2.status).toBe(200);
    expect(upsertedBatches).toHaveLength(2);
    expect(upsertedBatches[1][0].id).toBe("C02:7:gen1");
    expect(upsertedBatches[1][0].metadata?.global_id).toBe("G_NEW_MERGED");

    const searchRes = await worker.fetch(
      new Request("https://w.test/api/v1/search/reid", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer tok",
        },
        body: JSON.stringify({ emb_b64: b64, top_k: 99, cls_name: "person" }),
      }),
      env
    );
    expect(searchRes.status).toBe(200);
    expect(queryCalls).toHaveLength(1);
    const qOpts = queryCalls[0].options as { topK: number; returnMetadata: string };
    expect(qOpts.topK).toBe(50);
    expect(qOpts.returnMetadata).toBe("all");
  });

  it("preserves D1 closed_tracklets on transient Vectorize delete errors and preserves active target aliases", async () => {
    const nowMs = 1_700_000_000_000;
    const oldTs = nowMs - 20 * 24 * 60 * 60 * 1000;

    await db
      .prepare(
        `INSERT INTO global_tracks (global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id, cam_history_json, world_path_json, status, attributes_json, updated_ts_ms)
         VALUES ('G_ACTIVE_TGT', 'car', ?, ?, 'C01', '["C01"]', '[]', 'active', '{}', ?)`
      )
      .bind(oldTs, nowMs, nowMs)
      .run();

    await db
      .prepare(
        `INSERT INTO global_id_aliases (source_global_id, target_global_id, confidence, updated_ts_ms)
         VALUES ('G_OLD_SRC_KEEP', 'G_ACTIVE_TGT', 0.9, ?),
                ('G_ORPHAN_SRC', 'G_GONE_TGT', 0.9, ?)`
      )
      .bind(oldTs, oldTs)
      .run();

    await db
      .prepare(
        `INSERT INTO global_tracks (global_id, cls_name, first_seen_ms, last_seen_ms, last_cam_id, cam_history_json, world_path_json, status, attributes_json, updated_ts_ms)
         VALUES ('G_TRANSIENT', 'car', ?, ?, 'C01', '["C01"]', '[]', 'closed', '{}', ?)`
      )
      .bind(oldTs, oldTs, oldTs)
      .run();

    await db
      .prepare(
        `INSERT INTO closed_tracklets (tracklet_uid, vec_id, cam_id, local_id, global_id, cls_name, start_ts_ms, end_ts_ms, best_quality_score, emb_f16_b64, updated_ts_ms)
         VALUES ('T_TRANSIENT', 'VEC_TRANS_1', 'C01', 1, 'G_TRANSIENT', 'car', ?, ?, 0.9, NULL, ?)`
      )
      .bind(oldTs, oldTs, oldTs)
      .run();

    const transientVectorize = {
      async deleteByIds() {
        throw new Error("Vectorize upstream timeout");
      },
    } as unknown as VectorizeIndex;

    const env = {
      DB: db,
      VECTORIZE: transientVectorize,
      ENABLE_VECTORIZE: "true",
      RETENTION_DAYS: "14",
    } as Env;

    await pruneExpiredData(env, nowMs);

    // Closed tracklet + parent track preserved because Vectorize delete failed transiently
    expect(
      await db.prepare("SELECT tracklet_uid FROM closed_tracklets WHERE tracklet_uid = 'T_TRANSIENT'").first()
    ).not.toBeNull();
    // Alias referencing existing global_track is kept; alias referencing missing track is pruned
    expect(
      await db.prepare("SELECT source_global_id FROM global_id_aliases WHERE source_global_id = 'G_OLD_SRC_KEEP'").first()
    ).not.toBeNull();
    expect(
      await db.prepare("SELECT source_global_id FROM global_id_aliases WHERE source_global_id = 'G_ORPHAN_SRC'").first()
    ).toBeNull();
  });

  it("returns 400 CV_API_001 on NaN numeric ingest fields and non-array cam_ids", async () => {
    const nowSec = Math.floor(Date.now() / 1000);
    const sign = (raw: Uint8Array) => {
      const p = new TextEncoder().encode(`${nowSec}.`);
      const full = new Uint8Array(p.length + raw.length);
      full.set(p, 0);
      full.set(raw, p.length);
      return {
        "X-Edge-Timestamp": String(nowSec),
        "X-Edge-Signature": `sha256=${createHmac("sha256", "sec").update(full).digest("hex")}`,
      };
    };
    const env = {
      DB: db,
      CLOUD_SYNC_SECRET: "sec",
      OPERATOR_API_TOKEN: "tok",
    } as Env;

    const badAlertBody = new TextEncoder().encode(
      JSON.stringify({
        alert_id: "alt-nan",
        rule_type: "ILLEGAL_PARKING",
        severity: "high",
        global_id: "G1",
        cam_id: "C01",
        zone_id: "z1",
        state: "CONFIRMED",
        dwell_sec: "not-a-number",
      })
    );
    const badAlertRes = await worker.fetch(
      new Request("https://w.test/api/v1/ingest/alert", {
        method: "POST",
        headers: sign(badAlertBody),
        body: badAlertBody,
      }),
      env
    );
    expect(badAlertRes.status).toBe(400);
    expect(((await badAlertRes.json()) as { error: { code: string } }).error.code).toBe("CV_API_001");

    const badSearchRes = await worker.fetch(
      new Request("https://w.test/api/v1/search/reid", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer tok",
        },
        body: JSON.stringify({
          embedding: Array.from({ length: 512 }, (_, i) => (i === 0 ? 1.0 : 0.0)),
          cam_ids: "C01",
        }),
      }),
      env
    );
    expect(badSearchRes.status).toBe(400);
    expect(((await badSearchRes.json()) as { error: { code: string } }).error.code).toBe("CV_API_001");
  });

  it("preserves remaining tracklets/alerts on partial tracklet_uids merge and updates attributes/cam_history on conflict", async () => {
    const nowSec = Math.floor(Date.now() / 1000);
    const sign = (raw: Uint8Array) => {
      const p = new TextEncoder().encode(`${nowSec}.`);
      const full = new Uint8Array(p.length + raw.length);
      full.set(p, 0);
      full.set(raw, p.length);
      return {
        "X-Edge-Timestamp": String(nowSec),
        "X-Edge-Signature": `sha256=${createHmac("sha256", "sec").update(full).digest("hex")}`,
      };
    };
    const env = {
      DB: db,
      CLOUD_SYNC_SECRET: "sec",
      OPERATOR_API_TOKEN: "tok",
    } as Env;

    // 1) Alert pre-creates G_TGT with attributes_json='{}', then pixel-space track-closed updates coord_space='pixel'
    const alRaw = new TextEncoder().encode(
      JSON.stringify({
        alert_id: "alt-pixel",
        rule_type: "INTRUSION",
        severity: "high",
        global_id: "G_TGT",
        cam_id: "C01",
        zone_id: "z1",
        state: "CONFIRMED",
        triggered_ts_ms: 1000,
        confirmed_ts_ms: 2000,
      })
    );
    expect(
      (
        await worker.fetch(
          new Request("https://w.test/api/v1/ingest/alert", {
            method: "POST",
            headers: sign(alRaw),
            body: alRaw,
          }),
          env
        )
      ).status
    ).toBe(200);

    const trkTgtRaw = new TextEncoder().encode(
      JSON.stringify({
        tracklet_uid: "C01:1:gen1",
        global_id: "G_TGT",
        cam_id: "C01",
        local_id: 1,
        cls_name: "person",
        start_ts_ms: 1000,
        end_ts_ms: 2500,
        coord_space: "pixel",
        world_path: [[100, 200]],
      })
    );
    expect(
      (
        await worker.fetch(
          new Request("https://w.test/api/v1/ingest/track-closed", {
            method: "POST",
            headers: sign(trkTgtRaw),
            body: trkTgtRaw,
          }),
          env
        )
      ).status
    ).toBe(200);

    const tgtDetail = await (
      await worker.fetch(
        new Request("https://w.test/api/v1/tracks/global/G_TGT", {
          headers: { Authorization: "Bearer tok" },
        }),
        env
      )
    ).json() as { coord_space: string };
    expect(tgtDetail.coord_space).toBe("pixel");

    // 2) Partial tracklet_uids merge from G_SRC (which owns T_MOVE and T_STAY + alert alt-stay) into G_TGT
    for (const [uid, lid] of [
      ["T_MOVE", 10],
      ["T_STAY", 11],
    ] as const) {
      const raw = new TextEncoder().encode(
        JSON.stringify({
          tracklet_uid: uid,
          global_id: "G_SRC",
          cam_id: "C02",
          local_id: lid,
          cls_name: "person",
          start_ts_ms: 3000,
          end_ts_ms: 4000,
        })
      );
      await worker.fetch(
        new Request("https://w.test/api/v1/ingest/track-closed", {
          method: "POST",
          headers: sign(raw),
          body: raw,
        }),
        env
      );
    }
    const srcAlert = new TextEncoder().encode(
      JSON.stringify({
        alert_id: "alt-stay",
        rule_type: "LOITERING",
        severity: "medium",
        global_id: "G_SRC",
        cam_id: "C02",
        zone_id: "z2",
        state: "CONFIRMED",
        triggered_ts_ms: 3100,
        confirmed_ts_ms: 3500,
      })
    );
    await worker.fetch(
      new Request("https://w.test/api/v1/ingest/alert", {
        method: "POST",
        headers: sign(srcAlert),
        body: srcAlert,
      }),
      env
    );

    const partialMerge = new TextEncoder().encode(
      JSON.stringify({
        source_global_id: "G_SRC",
        target_global_id: "G_TGT",
        tracklet_uids: ["T_MOVE"],
        cam_history: ["C01", "C02"],
        world_path: [[100, 200], [110, 210]],
        ts_ms: 5000,
      })
    );
    const mRes = await worker.fetch(
      new Request("https://w.test/api/v1/ingest/track-merged", {
        method: "POST",
        headers: sign(partialMerge),
        body: partialMerge,
      }),
      env
    );
    expect(mRes.status).toBe(200);

    // G_SRC must remain active with T_STAY and alt-stay intact
    const srcTrackAfter = await db
      .prepare("SELECT status, merged_into FROM global_tracks WHERE global_id = 'G_SRC'")
      .first<{ status: string; merged_into: string | null }>();
    expect(srcTrackAfter?.merged_into).toBeNull();
    expect(srcTrackAfter?.status).not.toBe("merged");
    expect(
      await db.prepare("SELECT target_global_id FROM global_id_aliases WHERE source_global_id = 'G_SRC'").first()
    ).toBeNull();
    const stayAlertAfter = await db
      .prepare("SELECT global_id FROM alerts WHERE alert_id = 'alt-stay'")
      .first<{ global_id: string }>();
    expect(stayAlertAfter?.global_id).toBe("G_SRC");

    // G_TGT should have updated cam_history=["C01","C02"] and moved T_MOVE
    const tgtAfter = await (
      await worker.fetch(
        new Request("https://w.test/api/v1/tracks/global/G_TGT", {
          headers: { Authorization: "Bearer tok" },
        }),
        env
      )
    ).json() as { cam_history: string[]; local_tracklets: Array<{ tracklet_instance_uid: string }> };
    expect(tgtAfter.cam_history).toEqual(["C01", "C02"]);
    expect(tgtAfter.local_tracklets.map((t) => t.tracklet_instance_uid)).toContain("T_MOVE");
  });
});
