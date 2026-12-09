-- M7 Cloudflare D1 initial schema for Edge MTMC Cloud Control Plane

CREATE TABLE IF NOT EXISTS cameras (
    cam_id TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    rois_json TEXT NOT NULL DEFAULT '[]',
    homography_json TEXT,
    ground_z0 REAL NOT NULL DEFAULT 0.0,
    updated_ts_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS global_tracks (
    global_id TEXT PRIMARY KEY,
    cls_name TEXT NOT NULL DEFAULT 'unknown',
    first_seen_ms INTEGER NOT NULL,
    last_seen_ms INTEGER NOT NULL,
    last_cam_id TEXT NOT NULL DEFAULT '',
    cam_history_json TEXT NOT NULL DEFAULT '[]',
    world_path_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active',
    attributes_json TEXT NOT NULL DEFAULT '{}',
    merged_into TEXT,
    updated_ts_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS global_id_aliases (
    source_global_id TEXT PRIMARY KEY,
    target_global_id TEXT NOT NULL,
    confidence REAL,
    updated_ts_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS closed_tracklets (
    tracklet_uid TEXT PRIMARY KEY,
    vec_id TEXT,
    cam_id TEXT NOT NULL,
    local_id INTEGER NOT NULL,
    global_id TEXT NOT NULL REFERENCES global_tracks(global_id),
    cls_name TEXT NOT NULL,
    start_ts_ms INTEGER NOT NULL,
    end_ts_ms INTEGER NOT NULL,
    best_quality_score REAL NOT NULL DEFAULT 0.0,
    emb_f16_b64 TEXT,
    evidence_key TEXT,
    updated_ts_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    rule_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    global_id TEXT NOT NULL REFERENCES global_tracks(global_id),
    cam_id TEXT NOT NULL,
    zone_id TEXT NOT NULL,
    state TEXT NOT NULL,
    triggered_ts_ms INTEGER NOT NULL,
    confirmed_ts_ms INTEGER NOT NULL,
    acked_ts_ms INTEGER,
    ack_note TEXT,
    dwell_sec REAL,
    evidence_meta_json TEXT NOT NULL DEFAULT '{}',
    evidence_key TEXT,
    updated_ts_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_blobs (
    evidence_key TEXT PRIMARY KEY,
    content_type TEXT NOT NULL,
    data_b64 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_ts_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_alerts_confirmed ON alerts (confirmed_ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_rule_state ON alerts (rule_type, state);
CREATE INDEX IF NOT EXISTS idx_alerts_gid ON alerts (global_id);
CREATE INDEX IF NOT EXISTS idx_alerts_cam ON alerts (cam_id);
CREATE INDEX IF NOT EXISTS idx_alerts_updated ON alerts (updated_ts_ms);
CREATE INDEX IF NOT EXISTS idx_tracklets_gid ON closed_tracklets (global_id);
CREATE INDEX IF NOT EXISTS idx_tracklets_end ON closed_tracklets (end_ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_tracklets_updated ON closed_tracklets (updated_ts_ms);
CREATE INDEX IF NOT EXISTS idx_tracks_last_seen ON global_tracks (last_seen_ms DESC);
CREATE INDEX IF NOT EXISTS idx_tracks_updated ON global_tracks (updated_ts_ms);
CREATE INDEX IF NOT EXISTS idx_evidence_created ON evidence_blobs (created_ts_ms ASC);
