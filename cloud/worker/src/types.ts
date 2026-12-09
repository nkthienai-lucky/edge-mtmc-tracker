export type AlertRuleType =
  | "ILLEGAL_PARKING"
  | "INTRUSION"
  | "LOITERING"
  | "ABANDONED_OBJECT";

export type AlertState = "CONFIRMED" | "ACKED" | "FALSE_POSITIVE" | "RESOLVED";

export type AlertAction = "ack" | "false_positive";

export type CoordSpace = "world" | "pixel";

export interface Env {
  DB: D1Database;
  VECTORIZE?: VectorizeIndex;
  EVIDENCE_BUCKET?: R2Bucket;
  ASSETS?: Fetcher;

  RETENTION_DAYS?: string;
  MAX_EVIDENCE_BLOBS?: string;
  ENABLE_VECTORIZE?: string;
  CLOUD_PUBLIC_READ?: string;

  CLOUD_SYNC_SECRET?: string;
  OPERATOR_API_TOKEN?: string;
  ALLOWED_ORIGINS?: string;
  LIVE_TUNNEL_URL?: string;
  GO2RTC_PUBLIC_URL?: string;
}

export interface ZoneROISchema {
  zone_id: string;
  zone_type: string;
  coord_space: CoordSpace;
  vertices: [number, number][];
  target_classes?: string[] | null;
  enabled: boolean;
  params: Record<string, string | number | boolean>;
}

export interface TopologyCameraItem {
  cam_id: string;
  name?: string;
  homography_3x3?: number[][] | null;
  ground_z0: number;
  cam_origin_xyz?: number[] | null;
  rois: ZoneROISchema[];
}

export interface TopologyEdgeItem {
  from_cam: string;
  to_cam: string;
  t_min_ms: number;
  t_max_ms: number;
  mu_ms: number;
  sigma_ms: number;
  distance_m?: number | null;
}

export interface TopologyResponse {
  schema_version: "1.0";
  cameras: TopologyCameraItem[];
  overlap_pairs: string[][];
  transition_edges: TopologyEdgeItem[];
}

export interface AlertItem {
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
  evidence_meta: Record<string, unknown>;
  evidence_key?: string | null;
}

export interface AlertPatchRequest {
  action: AlertAction;
  note?: string | null;
}

export interface GlobalTrackItem {
  global_id: string;
  cls_name: string;
  status: string;
  cam_history: string[];
  world_path: [number, number][];
  coord_space: CoordSpace;
  last_seen_ms: number;
}

export interface LocalTrackletSummary {
  tracklet_instance_uid: string;
  cam_id: string;
  local_id: number;
  cls_id: number | null;
  cls_name: string;
  start_ts_ms: number;
  end_ts_ms: number;
  keyframe_count: number;
  best_quality_score: number;
  status: string;
  world_path: [number, number][];
  coord_space: CoordSpace;
  has_embedding?: boolean;
  evidence_key?: string | null;
}

export interface GlobalTrackDetailResponse {
  schema_version: "1.0";
  global_id: string;
  cls_name: string;
  status: string;
  cam_history: string[];
  world_path: [number, number][];
  coord_space: CoordSpace;
  first_seen_ms: number;
  last_seen_ms: number;
  local_tracklets: LocalTrackletSummary[];
}

export interface ReIDSearchRequest {
  tracklet_uid?: string;
  emb_b64?: string;
  embedding?: number[];
  emb_dim?: number;
  top_k?: number;
  since_ms?: number | null;
  until_ms?: number | null;
  cam_ids?: string[] | null;
  cam_id?: string | null;
  cls_name?: string | null;
}

export interface ReIDSearchHit {
  global_id: string;
  cam_id: string;
  local_id: number;
  cls_name: string;
  score: number;
  start_ts_ms: number;
  end_ts_ms: number;
  cam_history: string[];
}

export interface UIConfigResponse {
  schema_version: "1.0";
  go2rtc_url: string;
  live_tunnel_url: string | null;
  cloud_public_read: boolean;
  r2_enabled: boolean;
  vectorize_enabled: boolean;
  tier2_verifier_enabled: boolean;
  tier2_provider: null;
  privacy_mode: "strict";
}

export interface AuthSuccess {
  ok: true;
}

export interface AuthFailure {
  ok: false;
  status: 401 | 503;
  code: string;
  message: string;
}

export type AuthResult = AuthSuccess | AuthFailure;

export function jsonResponse(
  body: unknown,
  status = 200,
  extraHeaders?: HeadersInit
): Response {
  const headers = new Headers(extraHeaders);
  headers.set("Content-Type", "application/json; charset=utf-8");
  return new Response(JSON.stringify(body), { status, headers });
}

export function jsonError(
  status: number,
  code: string,
  message: string,
  details: Record<string, unknown> = {},
  extraHeaders?: HeadersInit
): Response {
  const severity = status >= 500 ? "P2" : "P3";
  const retryable = status === 429 || status === 503;
  return jsonResponse(
    {
      schema_version: "1.0",
      error: {
        code,
        message,
        severity,
        retryable,
        trace_id: null,
        details,
      },
    },
    status,
    extraHeaders
  );
}
