import type { AuthResult, Env } from "./types";

const MAX_SKEW_SEC = 300;
const STRICT_DIGITS_RE = /^\d+$/;
const SIG_HEX_RE = /^sha256=([0-9a-f]{64})$/i;
const BEARER_RE = /^Bearer\s+(.+)$/i;

const textEncoder = new TextEncoder();

function hexToBytes(hex: string): Uint8Array {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

/**
 * Verify Edge->Cloud HMAC-SHA256 signature over `concat(encode("${ts}."), rawBytes)`.
 * Works directly on raw binary bytes (never `.text()`) to preserve JPEG/RRD payloads.
 */
export async function verifyEdgeHmac(
  rawBytes: Uint8Array,
  headers: Headers,
  secret: string | undefined,
  nowMs: number = Date.now()
): Promise<AuthResult> {
  if (!secret || secret.length === 0) {
    return {
      ok: false,
      status: 503,
      code: "CV_CLOUD_AUTH_UNCONFIGURED",
      message: "CLOUD_SYNC_SECRET is not configured",
    };
  }

  const tsHeader = (headers.get("X-Edge-Timestamp") ?? "").trim();
  if (!STRICT_DIGITS_RE.test(tsHeader)) {
    return {
      ok: false,
      status: 401,
      code: "CV_CLOUD_UNAUTHORIZED",
      message: "Missing or invalid X-Edge-Timestamp",
    };
  }

  const tsSec = Number(tsHeader);
  const nowSec = Math.floor(nowMs / 1000);
  if (!Number.isSafeInteger(tsSec) || Math.abs(nowSec - tsSec) > MAX_SKEW_SEC) {
    return {
      ok: false,
      status: 401,
      code: "CV_CLOUD_REPLAY_EXPIRED",
      message: "X-Edge-Timestamp outside +/-300s window",
    };
  }

  const sigHeader = (headers.get("X-Edge-Signature") ?? "").trim();
  const sigMatch = SIG_HEX_RE.exec(sigHeader);
  if (!sigMatch) {
    return {
      ok: false,
      status: 401,
      code: "CV_CLOUD_UNAUTHORIZED",
      message: "Missing or malformed X-Edge-Signature",
    };
  }

  const sigBytes = hexToBytes(sigMatch[1]);
  const prefix = textEncoder.encode(`${tsHeader}.`);
  const payload = new Uint8Array(prefix.length + rawBytes.length);
  payload.set(prefix, 0);
  payload.set(rawBytes, prefix.length);

  const key = await crypto.subtle.importKey(
    "raw",
    textEncoder.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["verify"]
  );
  const valid = await crypto.subtle.verify("HMAC", key, sigBytes, payload);
  if (!valid) {
    return {
      ok: false,
      status: 401,
      code: "CV_CLOUD_UNAUTHORIZED",
      message: "HMAC signature mismatch",
    };
  }
  return { ok: true };
}

/**
 * Fail-closed Bearer verification using WebCrypto HMAC constant-time comparison.
 */
export async function verifyOperatorBearer(
  headers: Headers,
  token: string | undefined
): Promise<AuthResult> {
  if (!token || token.length === 0) {
    return {
      ok: false,
      status: 503,
      code: "CV_CLOUD_AUTH_UNCONFIGURED",
      message: "OPERATOR_API_TOKEN is not configured",
    };
  }

  const authHeader = (headers.get("Authorization") ?? "").trim();
  const match = BEARER_RE.exec(authHeader);
  if (!match) {
    return {
      ok: false,
      status: 401,
      code: "CV_CLOUD_UNAUTHORIZED",
      message: "Missing or malformed Bearer Authorization header",
    };
  }

  const presentedBytes = textEncoder.encode(match[1]);
  const expectedBytes = textEncoder.encode(token);

  // Use HMAC with a fixed domain-separated key derived from SHA-256(expected)
  // so crypto.subtle.verify checks exact byte equality in native constant time.
  const digest = await crypto.subtle.digest("SHA-256", expectedBytes);
  const hmacKey = await crypto.subtle.importKey(
    "raw",
    digest,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"]
  );
  const expectedMac = await crypto.subtle.sign("HMAC", hmacKey, expectedBytes);
  const valid = await crypto.subtle.verify("HMAC", hmacKey, expectedMac, presentedBytes);
  if (!valid) {
    return {
      ok: false,
      status: 401,
      code: "CV_CLOUD_UNAUTHORIZED",
      message: "Invalid operator Bearer token",
    };
  }
  return { ok: true };
}

export async function requireReadAuth(request: Request, env: Env): Promise<AuthResult> {
  if (env.CLOUD_PUBLIC_READ === "true") {
    return { ok: true };
  }
  return verifyOperatorBearer(request.headers, env.OPERATOR_API_TOKEN);
}

/**
 * Build safe CORS headers:
 * - Always set `Vary: Origin`.
 * - Only reflect `Origin` if explicitly listed in `ALLOWED_ORIGINS`.
 * - Never emit `*` on authenticated routes or requests carrying `Authorization`.
 */
export function buildCorsHeaders(
  request: Request,
  env: Env,
  isAuthenticatedRoute = true
): Headers {
  const headers = new Headers();
  headers.set("Vary", "Origin");

  const origin = request.headers.get("Origin");
  if (!origin) {
    return headers;
  }

  const allowed = (env.ALLOWED_ORIGINS ?? "")
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item.length > 0);

  if (allowed.includes(origin) && origin !== "*") {
    headers.set("Access-Control-Allow-Origin", origin);
    headers.set("Access-Control-Allow-Methods", "GET, POST, PATCH, OPTIONS");
    headers.set(
      "Access-Control-Allow-Headers",
      "Content-Type, Authorization, X-Edge-Timestamp, X-Edge-Signature, X-Edge-Target-Id"
    );
    headers.set("Access-Control-Max-Age", "86400");
  } else if (!isAuthenticatedRoute && !request.headers.has("Authorization") && allowed.includes("*")) {
    headers.set("Access-Control-Allow-Origin", "*");
    headers.set("Access-Control-Allow-Methods", "GET, OPTIONS");
    headers.set("Access-Control-Max-Age", "86400");
  }

  return headers;
}

export function handleCorsPreflight(request: Request, env: Env): Response {
  const pathname = new URL(request.url).pathname;
  const isPublicRoute = pathname === "/health" || pathname === "/api/v1/ui/config";
  const corsHeaders = buildCorsHeaders(request, env, !isPublicRoute);
  return new Response(null, { status: 204, headers: corsHeaders });
}

export function withCors(response: Response, corsHeaders: Headers): Response {
  const merged = new Headers(response.headers);
  corsHeaders.forEach((value, key) => {
    if (key.toLowerCase() === "vary") {
      const existing = merged.get("Vary");
      if (!existing) {
        merged.set("Vary", value);
      } else if (!existing.split(",").map((v) => v.trim()).includes(value)) {
        merged.set("Vary", `${existing}, ${value}`);
      }
    } else {
      merged.set(key, value);
    }
  });
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers: merged,
  });
}
