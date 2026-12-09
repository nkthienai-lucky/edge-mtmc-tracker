"""Unit tests for M5 Central TrackStore hooks, FastAPI ROI/Alert/Candidate APIs, and WS fanout."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from analytics.geometry import ZoneROI
from analytics.rules import RuleEngine
from analytics.state_machine import RuleEngineConfig
from central.api import create_app, create_app_from_env
from central.db import WarmDatabase
from central.store import TrackStore
from common.schemas import (
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletUpdateEvent,
    ZoneROISchema,
)
from tracking.mtmc import (
    CameraCalib,
    CameraTopology,
    InMemoryVectorGallery,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
    SpatioTemporalGraph,
)
from tracking.reid.embedder import encode_embedding_f16_b64


def _make_topology_yaml(path: Path) -> Path:
    path.write_text(
        """
cameras:
  C01:
    homography_3x3: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  C02:
    homography_3x3: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
overlap_pairs:
  - [C01, C02]
transition_edges: []
""".strip(),
        encoding="utf-8",
    )
    return path


def _make_rules_yaml(path: Path) -> Path:
    path.write_text(
        """
schema_version: "1.0"
persistence:
  min_persist_frames: 2
  min_persist_ms: 100
hysteresis:
  enter_hysteresis: 1
  exit_hysteresis: 2
  cooldown_sec: 1.0
dedup_and_storm:
  dedup_cross_cam: true
  max_alerts_per_min_per_cam: 20
  auto_mute_cooldown_sec: 5.0
rules:
  intrusion:
    confirm_sec: 0.4
    target_classes: ["person"]
  abandoned_object:
    confirm_sec: 0.6
    min_separation_m: 3.0
    owner_attach_dist_m: 2.5
    owner_history_window_sec: 10.0
    require_prior_owner: true
cameras:
  C01:
    - zone_id: rz_yaml_c01
      zone_type: restricted_zone
      coord_space: world
      vertices: [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]
      target_classes: ["person"]
      enabled: true
      params:
        confirm_sec: 0.4
  C02:
    - zone_id: rz_yaml_c02
      zone_type: restricted_zone
      coord_space: world
      vertices: [[30.0, 30.0], [40.0, 30.0], [40.0, 40.0], [30.0, 40.0]]
      target_classes: ["person"]
      enabled: true
      params:
        confirm_sec: 0.4
""".strip(),
        encoding="utf-8",
    )
    return path


def _make_update_event(
    *,
    cam_id: str = "C01",
    frame_id: int = 1,
    ts_ms: int = 1000,
    local_id: int = 1,
    cls_id: int = 0,
    cls_name: str = "person",
    foot_xy: list[float] | None = None,
    world_xy: list[float] | None = None,
    coord_space: str = "world",
) -> TrackletUpdateEvent:
    fxy = foot_xy if foot_xy is not None else [15.0, 15.0]
    return TrackletUpdateEvent(
        cam_id=cam_id,
        edge_node_id="edge-1",
        frame_id=frame_id,
        ts_ms=ts_ms,
        fps=10.0,
        coord_space=coord_space,  # type: ignore[arg-type]
        objects=[
            {
                "local_id": local_id,
                "cls_id": cls_id,
                "cls_name": cls_name,
                "conf": 0.95,
                "bbox_xywh": [fxy[0] - 5.0, fxy[1] - 20.0, 10.0, 20.0],
                "foot_xy": fxy,
                "world_xy": world_xy,
            }
        ],
    )


def test_put_camera_rois_error_precedence_hydration_and_no_topology(tmp_path: Path) -> None:
    topo_path = _make_topology_yaml(tmp_path / "topology.yaml")
    rules_path = _make_rules_yaml(tmp_path / "rules.yaml")
    sqlite_path = tmp_path / "central.db"

    # 1. enable_rules=False -> 503 CV_API_004
    app_disabled = create_app(
        enable_nats=False,
        topology_path=topo_path,
        enable_rules=False,
    )
    with TestClient(app_disabled) as client:
        r_off = client.put("/api/v1/cameras/C01/rois", json={"rois": []})
        assert r_off.status_code == 503
        assert r_off.json()["error"]["code"] == "CV_API_004"

    # 2. Validation precedence & persistence across restarts
    app1 = create_app(
        enable_nats=False,
        topology_path=topo_path,
        rules_config_path=rules_path,
        sqlite_path=sqlite_path,
    )
    with TestClient(app1) as client:
        # Unknown cam_id with invalid bowtie polygon MUST return 404 CV_API_002 before 400 CV_RULE_002
        bad_bowtie = {
            "zone_id": "bad_bowtie",
            "zone_type": "restricted_zone",
            "coord_space": "world",
            "vertices": [[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]],
        }
        r_unknown = client.put("/api/v1/cameras/NO_SUCH_CAM/rois", json={"rois": [bad_bowtie]})
        assert r_unknown.status_code == 404
        assert r_unknown.json()["error"]["code"] == "CV_API_002"

        # Self-intersecting polygon on valid cam -> 400 CV_RULE_002
        r_self_int = client.put("/api/v1/cameras/C01/rois", json={"rois": [bad_bowtie]})
        assert r_self_int.status_code == 400
        assert r_self_int.json()["error"]["code"] == "CV_RULE_002"

        # Duplicate zone_id -> 400 CV_RULE_002
        valid_rect = {
            "zone_id": "dup_zone",
            "zone_type": "restricted_zone",
            "coord_space": "world",
            "vertices": [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]],
        }
        r_dup = client.put("/api/v1/cameras/C01/rois", json={"rois": [valid_rect, valid_rect]})
        assert r_dup.status_code == 400
        assert r_dup.json()["error"]["code"] == "CV_RULE_002"

        # Operator clears C01 to [] and updates C02 to a custom zone
        r_clear_c01 = client.put("/api/v1/cameras/C01/rois", json={"rois": []})
        assert r_clear_c01.status_code == 200
        assert r_clear_c01.json()["rois"] == []

        custom_c02 = {
            "zone_id": "custom_c02_zone",
            "zone_type": "no_parking",
            "coord_space": "world",
            "vertices": [[1.0, 1.0], [6.0, 1.0], [6.0, 6.0], [1.0, 6.0]],
            "enabled": True,
            "params": {"confirm_sec": 5.0},
        }
        r_put_c02 = client.put("/api/v1/cameras/C02/rois", json={"rois": [custom_c02]})
        assert r_put_c02.status_code == 200
        topo_cams = {c["cam_id"]: c for c in client.get("/api/v1/cameras/topology").json()["cameras"]}
        assert topo_cams["C01"]["rois"] == []
        assert [z["zone_id"] for z in topo_cams["C02"]["rois"]] == ["custom_c02_zone"]

    # Restart app with same YAML defaults + SQLite DB: DB overrides (including []) MUST win over YAML
    app2 = create_app(
        enable_nats=False,
        topology_path=topo_path,
        rules_config_path=rules_path,
        sqlite_path=sqlite_path,
    )
    with TestClient(app2) as client2:
        topo_cams2 = {
            c["cam_id"]: c for c in client2.get("/api/v1/cameras/topology").json()["cameras"]
        }
        assert topo_cams2["C01"]["rois"] == []
        assert [z["zone_id"] for z in topo_cams2["C02"]["rois"]] == ["custom_c02_zone"]

    # 3. Missing explicit rules_config_path fails closed
    with pytest.raises((FileNotFoundError, Exception)):
        create_app(enable_nats=False, rules_config_path=tmp_path / "does_not_exist.yaml")

    # 4. No topology configured: empty until ROI added, then returns TopologyCameraItem for ROI cam
    app_no_topo = create_app(enable_nats=False)
    with TestClient(app_no_topo) as client_nt:
        assert client_nt.get("/api/v1/cameras/topology").json()["cameras"] == []
        r_nt_put = client_nt.put(
            "/api/v1/cameras/CAM_X/rois",
            json={
                "rois": [
                    {
                        "zone_id": "z_px",
                        "zone_type": "restricted_zone",
                        "coord_space": "pixel",
                        "vertices": [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]],
                    }
                ]
            },
        )
        assert r_nt_put.status_code == 200
        cams_nt = client_nt.get("/api/v1/cameras/topology").json()["cameras"]
        assert len(cams_nt) == 1
        assert cams_nt[0]["cam_id"] == "CAM_X"
        assert cams_nt[0]["rois"][0]["zone_id"] == "z_px"


def test_alerts_rest_filtering_patch_idempotency_and_dual_ws_fanout(tmp_path: Path) -> None:
    topo_path = _make_topology_yaml(tmp_path / "topology.yaml")
    rules_path = _make_rules_yaml(tmp_path / "rules.yaml")

    app = create_app(
        enable_nats=False,
        topology_path=topo_path,
        rules_config_path=rules_path,
    )

    with TestClient(app) as client:
        with (
            client.websocket_connect("/ws/live-map") as ws1,
            client.websocket_connect("/ws/live-map") as ws2,
        ):
            # Drain initial empty snapshots
            init1 = ws1.receive_json()
            init2 = ws2.receive_json()
            assert init1["new_alerts"] == []
            assert init2["new_alerts"] == []

            # Trigger INTRUSION on C01 (min_persist_frames=2, confirm_sec=0.4)
            store: TrackStore = app.state.store
            for idx, ts_ms in enumerate((1000, 1200, 1500, 1700), start=1):
                store.apply_update(
                    _make_update_event(
                        cam_id="C01",
                        frame_id=idx,
                        ts_ms=ts_ms,
                        local_id=10,
                        cls_name="person",
                        foot_xy=[15.0, 15.0],
                        world_xy=[15.0, 15.0],
                        coord_space="world",
                    )
                )

            def _wait_alert(ws) -> dict:
                for _ in range(15):
                    msg = ws.receive_json()
                    if msg["new_alerts"]:
                        return msg["new_alerts"][0]
                raise AssertionError("Expected new_alerts on WebSocket client")

            a_ws1 = _wait_alert(ws1)
            a_ws2 = _wait_alert(ws2)
            assert a_ws1["alert_id"] == a_ws2["alert_id"]
            assert a_ws1["rule_type"] == "INTRUSION"
            assert a_ws1["cam_id"] == "C01"

        alert_id = a_ws1["alert_id"]

        # GET /api/v1/alerts filtering + 400 on bad enum
        r_bad_rule = client.get("/api/v1/alerts?rule_type=BOGUS")
        assert r_bad_rule.status_code == 400
        assert r_bad_rule.json()["error"]["code"] == "CV_API_001"

        r_bad_state = client.get("/api/v1/alerts?state=BOGUS")
        assert r_bad_state.status_code == 400
        assert r_bad_state.json()["error"]["code"] == "CV_API_001"

        r_all = client.get("/api/v1/alerts?rule_type=INTRUSION&state=CONFIRMED&cam_id=C01&since_ms=1000")
        assert r_all.status_code == 200
        body = r_all.json()
        assert body["total"] == 1
        assert body["alerts"][0]["alert_id"] == alert_id

        r_since_future = client.get("/api/v1/alerts?since_ms=999999")
        assert r_since_future.status_code == 200
        assert r_since_future.json()["total"] == 0

        # PATCH missing -> 404 CV_API_002
        r_missing = client.patch("/api/v1/alerts/alt_nonexistent", json={"action": "ack"})
        assert r_missing.status_code == 404
        assert r_missing.json()["error"]["code"] == "CV_API_002"

        # PATCH ack -> ACKED
        r_ack = client.patch(
            f"/api/v1/alerts/{alert_id}",
            json={"action": "ack", "note": "verified operator"},
        )
        assert r_ack.status_code == 200
        assert r_ack.json()["state"] == "ACKED"
        assert r_ack.json()["ack_note"] == "verified operator"

        # PATCH false_positive -> FALSE_POSITIVE; repeat must be idempotent on counter
        r_fp1 = client.patch(
            f"/api/v1/alerts/{alert_id}",
            json={"action": "false_positive", "note": "tree shadow"},
        )
        assert r_fp1.status_code == 200
        assert r_fp1.json()["state"] == "FALSE_POSITIVE"

        r_fp2 = client.patch(
            f"/api/v1/alerts/{alert_id}",
            json={"action": "false_positive", "note": "still shadow"},
        )
        assert r_fp2.status_code == 200
        assert r_fp2.json()["state"] == "FALSE_POSITIVE"

        metrics_text = client.get("/metrics").text
        assert "central_false_positives_total 1.0" in metrics_text
        assert "central_alerts_total 1.0" in metrics_text


def test_abandoned_candidates_endpoint_projection_and_owner_link(tmp_path: Path) -> None:
    topo_path = _make_topology_yaml(tmp_path / "topology.yaml")
    rules_path = _make_rules_yaml(tmp_path / "rules.yaml")

    app = create_app(
        enable_nats=False,
        topology_path=topo_path,
        rules_config_path=rules_path,
    )
    with TestClient(app) as client:
        # Configure abandon_zone on C01
        r_roi = client.put(
            "/api/v1/cameras/C01/rois",
            json={
                "rois": [
                    {
                        "zone_id": "az_bay",
                        "zone_type": "abandon_zone",
                        "coord_space": "world",
                        "vertices": [[40.0, 40.0], [60.0, 40.0], [60.0, 60.0], [40.0, 60.0]],
                        "enabled": True,
                        "params": {"confirm_sec": 0.6},
                    }
                ]
            },
        )
        assert r_roi.status_code == 200

        store: TrackStore = app.state.store
        # Owner person appears at bag drop location (50, 50) then walks away to (60, 50)
        store.apply_update(
            _make_update_event(
                cam_id="C01",
                frame_id=1,
                ts_ms=1000,
                local_id=5,
                cls_name="person",
                foot_xy=[50.0, 50.0],
                world_xy=[50.0, 50.0],
            )
        )
        store.apply_update(
            _make_update_event(
                cam_id="C01",
                frame_id=2,
                ts_ms=1200,
                local_id=5,
                cls_name="person",
                foot_xy=[56.0, 50.0],
                world_xy=[56.0, 50.0],
            )
        )

        # Submit candidate with foot_xy=[50.0, 50.0] and world_xy=None (projected via topology!)
        cand_payload = {
            "cam_id": "C01",
            "ts_ms": 1300,
            "candidates": [
                {
                    "blob_id": "b1",
                    "bbox_xyxy": [49.0, 40.0, 51.0, 50.0],
                    "centroid_xy": [50.0, 45.0],
                    "foot_xy": [50.0, 50.0],
                    "world_xy": None,
                    "coord_space": "pixel",
                    "area_px": 20.0,
                }
            ],
        }
        r1 = client.post("/api/v1/analytics/candidates", json=cand_payload)
        assert r1.status_code == 200
        assert r1.json()["total"] == 0

        cand_payload["ts_ms"] = 2000
        r2 = client.post("/api/v1/analytics/candidates", json=cand_payload)
        assert r2.status_code == 200
        body = r2.json()
        assert body["total"] == 1
        alert = body["alerts"][0]
        assert alert["rule_type"] == "ABANDONED_OBJECT"
        assert alert["dwell_sec"] >= 0.6
        assert alert["evidence_meta"]["owner_global_id"] == "C01:5"

        # Unknown cam -> 404 CV_API_002
        cand_payload["cam_id"] = "UNKNOWN"
        r_bad_cam = client.post("/api/v1/analytics/candidates", json=cand_payload)
        assert r_bad_cam.status_code == 404
        assert r_bad_cam.json()["error"]["code"] == "CV_API_002"


def test_store_lock_not_held_across_rules_db_empty_tick_close_and_keyframe_merge() -> None:
    topo = CameraTopology(
        cameras={
            "C01": CameraCalib(cam_id="C01", homography_3x3=np.eye(3, dtype=np.float64)),
        }
    )
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topo),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(tau_online=0.45),
    )
    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=100,
        enter_hysteresis=1,
        exit_hysteresis=2,
        cooldown_sec=0.5,
        intrusion_confirm_sec=0.3,
        cameras={
            "C01": [
                ZoneROI.from_schema(
                    ZoneROISchema(
                        zone_id="rz1",
                        zone_type="restricted_zone",
                        coord_space="world",
                        vertices=[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]],
                        target_classes=["person"],
                    )
                )
            ]
        },
    )
    engine = RuleEngine(cfg)
    db = WarmDatabase(":memory:")
    store = TrackStore(
        track_ttl_ms=500,
        associator=associator,
        topology=topo,
        rule_engine=engine,
        db=db,
    )

    def _assert_store_lock_unlocked() -> None:
        acquired_by_other = [False]

        def _probe() -> None:
            got = store._lock.acquire(blocking=False)
            acquired_by_other[0] = got
            if got:
                store._lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join()
        assert acquired_by_other[0] is True, "TrackStore._lock MUST NOT be held across RuleEngine/DB calls"

    orig_process = engine.process_observations
    orig_tick = engine.tick_camera
    orig_closed = engine.on_track_closed
    orig_rebind = engine.rebind_global_id
    orig_insert_alert = db.insert_alert
    orig_merge = db.merge_global_track

    tick_calls: list[tuple[str, int]] = []
    closed_calls: list[tuple[str, int]] = []
    rebind_calls: list[tuple[str, str]] = []

    def spy_process(*args, **kwargs):
        _assert_store_lock_unlocked()
        return orig_process(*args, **kwargs)

    def spy_tick(cam_id: str, ts_ms: int):
        _assert_store_lock_unlocked()
        tick_calls.append((cam_id, ts_ms))
        return orig_tick(cam_id, ts_ms)

    def spy_closed(cam_id: str, local_id: int, global_id=None, ts_ms=None):
        _assert_store_lock_unlocked()
        closed_calls.append((cam_id, local_id))
        return orig_closed(cam_id, local_id, global_id=global_id, ts_ms=ts_ms)

    def spy_rebind(old_gid: str, new_gid: str, *, ts_ms=None):
        _assert_store_lock_unlocked()
        rebind_calls.append((old_gid, new_gid))
        return orig_rebind(old_gid, new_gid, ts_ms=ts_ms)

    def spy_insert_alert(alert):
        _assert_store_lock_unlocked()
        return orig_insert_alert(alert)

    def spy_merge(old_gid, new_row, tracklet_uids=None):
        _assert_store_lock_unlocked()
        return orig_merge(old_gid, new_row, tracklet_uids)

    engine.process_observations = spy_process  # type: ignore[method-assign]
    engine.tick_camera = spy_tick  # type: ignore[method-assign]
    engine.on_track_closed = spy_closed  # type: ignore[method-assign]
    engine.rebind_global_id = spy_rebind  # type: ignore[method-assign]
    db.insert_alert = spy_insert_alert  # type: ignore[method-assign]
    db.merge_global_track = spy_merge  # type: ignore[method-assign]

    try:
        # 1. Trigger alert under provisional ID "C01:1"
        for idx, ts in enumerate((1000, 1200, 1400, 1600), start=1):
            store.apply_update(
                _make_update_event(
                    cam_id="C01",
                    frame_id=idx,
                    ts_ms=ts,
                    local_id=1,
                    cls_name="person",
                    foot_xy=[10.0, 10.0],
                    world_xy=[10.0, 10.0],
                )
            )
        alerts_before, total_before = store.list_alerts()
        assert total_before == 1
        assert len(alerts_before) == 1
        assert alerts_before[0].global_id == "C01:1"

        # 2. Keyframe merges "C01:1" -> "G000001"
        vec = np.ones(512, dtype=np.float32)
        vec /= np.linalg.norm(vec)
        kf = TrackletKeyframeEvent(
            cam_id="C01",
            local_id=1,
            cls_name="person",
            frame_id=3,
            ts_ms=1400,
            trigger_reason="TRACK_BIRTH",
            quality_score=0.9,
            occlusion_iou=0.0,
            world_xy=[10.0, 10.0],
            emb_b64=encode_embedding_f16_b64(vec),
        )
        gid = store.apply_keyframe(kf)
        assert gid == "G000001"
        assert rebind_calls == [("C01:1", "G000001")]

        # Alert migrated in both DB and WS _recent_alerts
        alerts_after, total_after = store.list_alerts()
        assert total_after == 1
        assert len(alerts_after) == 1
        assert alerts_after[0].global_id == "G000001"
        snap, _ = store.build_ws_snapshot_with_cursor(0)
        assert snap.new_alerts[0]["global_id"] == "G000001"

        # 3. Empty update calls tick_camera
        store.apply_update(
            TrackletUpdateEvent(
                cam_id="C01",
                edge_node_id="edge-1",
                frame_id=4,
                ts_ms=1600,
                fps=10.0,
                coord_space="world",
                objects=[],
            )
        )
        assert ("C01", 1600) in tick_calls

        # 4. apply_closed notifies RuleEngine & updates DB, and cooldown -> RESOLVED marks DB resolved
        store.apply_closed(
            TrackletClosedEvent(
                cam_id="C01",
                local_id=1,
                start_ts_ms=1000,
                end_ts_ms=1700,
                total_frames=4,
            )
        )
        assert ("C01", 1) in closed_calls

        # Tick past cooldown_sec=0.5s -> RESOLVED in DB
        store.apply_update(
            TrackletUpdateEvent(
                cam_id="C01",
                edge_node_id="edge-1",
                frame_id=5,
                ts_ms=2500,
                fps=10.0,
                coord_space="world",
                objects=[],
            )
        )
        resolved, resolved_total = store.list_alerts()
        assert resolved_total == 1
        assert resolved[0].state == "RESOLVED"
    finally:
        db.close()


def test_ui_stub_and_env_webhook_integration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rules_path = _make_rules_yaml(tmp_path / "rules.yaml")
    sqlite_path = tmp_path / "env_central.db"
    delivered: list[tuple[dict[str, str], bytes]] = []
    done_event = threading.Event()

    def _handler(request: httpx.Request) -> httpx.Response:
        delivered.append((dict(request.headers), request.content))
        done_event.set()
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(_handler)
    monkeypatch.setenv("ENABLE_NATS", "false")
    monkeypatch.setenv("ENABLE_RULES", "true")
    monkeypatch.setenv("RULES_CONFIG_PATH", str(rules_path))
    monkeypatch.setenv("CENTRAL_SQLITE_PATH", str(sqlite_path))
    monkeypatch.setenv("ALERT_WEBHOOK_URLS", "http://hook.test/alerts")
    monkeypatch.setenv("ALERT_WEBHOOK_SECRET", "top-secret")

    app = create_app_from_env()
    # Inject mock transport before lifespan starts dispatcher
    app.state.webhook_dispatcher._transport = transport

    with TestClient(app) as client:
        r_root = client.get("/")
        r_ui = client.get("/ui")
        assert r_root.status_code == 200
        assert "text/html" in r_root.headers["content-type"]
        assert r_ui.status_code == 200

        store: TrackStore = app.state.store
        for idx, ts in enumerate((1000, 1200, 1500, 1700), start=1):
            store.apply_update(
                _make_update_event(
                    cam_id="C01",
                    frame_id=idx,
                    ts_ms=ts,
                    local_id=3,
                    cls_name="person",
                    foot_xy=[15.0, 15.0],
                    world_xy=[15.0, 15.0],
                )
            )
        assert done_event.wait(timeout=2.0), "Webhook was not delivered"
        headers, body = delivered[0]
        expected_sig = "sha256=" + hmac.new(b"top-secret", body, hashlib.sha256).hexdigest()
        assert headers.get("x-webhook-signature") == expected_sig
        payload = json.loads(body.decode("utf-8"))
        assert payload["rule_type"] == "INTRUSION"


def test_get_alerts_pagination_total_and_webhook_queue_overflow_metric(tmp_path: Path) -> None:
    rules_path = _make_rules_yaml(tmp_path / "rules.yaml")
    app = create_app(
        enable_nats=False,
        rules_config_path=rules_path,
        webhook_urls=["http://hook.test/alerts"],
    )
    with TestClient(app) as client:
        db: WarmDatabase = app.state.db
        for i in range(5):
            db.insert_alert(
                {
                    "alert_id": f"alt_pg_{i}",
                    "rule_type": "INTRUSION",
                    "severity": "high",
                    "global_id": f"G{i}",
                    "cam_id": "C01",
                    "zone_id": "rz_yaml_c01",
                    "state": "CONFIRMED",
                    "triggered_ts_ms": 1000 + i,
                    "confirmed_ts_ms": 2000 + i,
                    "evidence_meta": {"cls_name": "person"},
                }
            )
        r_page = client.get("/api/v1/alerts?limit=2&offset=1")
        assert r_page.status_code == 200
        body = r_page.json()
        assert len(body["alerts"]) == 2
        assert body["total"] == 5

        # Force webhook queue overflow -> enqueue returns False -> central_webhook_failures_total increments
        app.state.webhook_dispatcher._queue_maxsize = 1
        app.state.webhook_dispatcher._pending.clear()
        store: TrackStore = app.state.store
        assert store._on_alerts is not None
        store._on_alerts(
            [
                type(
                    "_Rec",
                    (),
                    {
                        "alert_id": "a_ok",
                        "rule_type": "INTRUSION",
                        "severity": "high",
                        "global_id": "G1",
                        "cam_id": "C01",
                        "zone_id": "z1",
                        "state": "CONFIRMED",
                        "triggered_ts_ms": 1000,
                        "confirmed_ts_ms": 2000,
                        "dwell_sec": 1.0,
                        "evidence_meta": {},
                    },
                )(),
                type(
                    "_Rec",
                    (),
                    {
                        "alert_id": "a_drop",
                        "rule_type": "INTRUSION",
                        "severity": "high",
                        "global_id": "G2",
                        "cam_id": "C01",
                        "zone_id": "z1",
                        "state": "CONFIRMED",
                        "triggered_ts_ms": 1000,
                        "confirmed_ts_ms": 2000,
                        "dwell_sec": 1.0,
                        "evidence_meta": {},
                    },
                )(),
            ]
        )
        metrics_txt = client.get("/metrics").text
        assert "central_webhook_failures_total 1.0" in metrics_txt


def test_store_rebound_alias_detail_list_alerts_and_ws_delta_seq() -> None:
    from analytics.state_machine import AlertRecord

    topo = CameraTopology(
        cameras={"C01": CameraCalib(cam_id="C01", homography_3x3=np.eye(3, dtype=np.float64))}
    )
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topo),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(tau_online=0.45),
    )
    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=100,
        enter_hysteresis=1,
        exit_hysteresis=1,
        cooldown_sec=0.5,
        intrusion_confirm_sec=0.2,
        cameras={
            "C01": [
                ZoneROI.from_schema(
                    ZoneROISchema(
                        zone_id="rz_ws",
                        zone_type="restricted_zone",
                        coord_space="world",
                        vertices=[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]],
                        target_classes=["person"],
                    )
                )
            ]
        },
    )
    engine = RuleEngine(cfg)
    db = WarmDatabase(":memory:")
    now_ms = [1000]
    on_alerts_seen: list[AlertRecord] = []

    store = TrackStore(
        track_ttl_ms=500,
        clock_ms=lambda: now_ms[0],
        associator=associator,
        topology=topo,
        rule_engine=engine,
        db=db,
        on_alerts=on_alerts_seen.extend,
    )
    store_ram = TrackStore(
        track_ttl_ms=500,
        clock_ms=lambda: now_ms[0],
        associator=OnlineMTMCAssociator(
            st_graph=SpatioTemporalGraph(topology=topo),
            gallery=InMemoryVectorGallery(),
        ),
        topology=topo,
        rule_engine=RuleEngine(cfg),
        db=None,
    )
    try:
        # 1. Trigger alert under provisional C01:1
        for idx, ts in enumerate((1000, 1200, 1400), start=1):
            ev = _make_update_event(
                cam_id="C01",
                frame_id=idx,
                ts_ms=ts,
                local_id=1,
                cls_name="person",
                foot_xy=[10.0, 10.0],
                world_xy=[10.0, 10.0],
            )
            store.apply_update(ev)
            store_ram.apply_update(ev)

        seq_after_emit = store.latest_alert_seq()
        assert seq_after_emit >= 1

        vec = np.ones(512, dtype=np.float32)
        vec /= np.linalg.norm(vec)
        kf = TrackletKeyframeEvent(
            cam_id="C01",
            local_id=1,
            cls_name="person",
            frame_id=3,
            ts_ms=1400,
            trigger_reason="TRACK_BIRTH",
            quality_score=0.9,
            occlusion_iou=0.0,
            world_xy=[10.0, 10.0],
            emb_b64=encode_embedding_f16_b64(vec),
        )
        gid = store.apply_keyframe(kf)
        gid_ram = store_ram.apply_keyframe(kf)
        assert gid == "G000001"
        assert gid_ram == "G000001"

        # Alias lookup in get_global_track_detail & list_alerts (both DB and RAM!)
        assert store.get_global_track_detail("C01:1").global_id == "G000001"
        assert store_ram.get_global_track_detail("C01:1").global_id == "G000001"
        db_al, db_tot = store.list_alerts(global_id="C01:1")
        ram_al, ram_tot = store_ram.list_alerts(global_id="C01:1")
        assert db_tot == 1 and db_al[0].global_id == "G000001"
        assert ram_tot == 1 and ram_al[0].global_id == "G000001"

        # WS delta emitted on rebind!
        snap_rebind, seq_after_rebind = store.build_ws_snapshot_with_cursor(seq_after_emit)
        assert seq_after_rebind > seq_after_emit
        assert len(snap_rebind.new_alerts) == 1
        assert snap_rebind.new_alerts[0]["global_id"] == "G000001"

        # WS delta emitted on patch_alert!
        store.patch_alert(db_al[0].alert_id, "ack", note="ok", ts_ms=1500)
        snap_patch, seq_after_patch = store.build_ws_snapshot_with_cursor(seq_after_rebind)
        assert seq_after_patch > seq_after_rebind
        assert snap_patch.new_alerts[0]["state"] == "ACKED"

        # Off-lock race: stale global_id & stale owner_global_id resolved inside TrackStore._lock
        stale_rec = AlertRecord(
            alert_id="alt_race_1",
            rule_type="ABANDONED_OBJECT",
            severity="high",
            global_id="C01:1",
            cam_id="C01",
            zone_id="az_1",
            state="CONFIRMED",
            triggered_ts_ms=1500,
            confirmed_ts_ms=1600,
            dwell_sec=0.1,
            evidence_meta={"cls_name": "suitcase", "owner_global_id": "C01:1"},
        )
        # Bypass DB resolve to simulate keyframe committing alias between DB insert & store lock
        store_ram._rebound_aliases["C01:1"] = ("G000001", 1500)
        ram_on_alerts: list[AlertRecord] = []
        store_ram._on_alerts = ram_on_alerts.extend
        out_items = store_ram._handle_emitted_alerts_off_lock([stale_rec])
        assert out_items[0].global_id == "G000001"
        assert out_items[0].evidence_meta["owner_global_id"] == "G000001"
        assert ram_on_alerts[0].global_id == "G000001"
        assert ram_on_alerts[0].evidence_meta["owner_global_id"] == "G000001"

        # Trigger another alert and verify RESOLVED delta pushes bumped _alert_seq
        for idx, ts in enumerate((2000, 2200, 2400), start=1):
            store.apply_update(
                _make_update_event(
                    cam_id="C01",
                    frame_id=10 + idx,
                    ts_ms=ts,
                    local_id=2,
                    cls_name="person",
                    foot_xy=[10.0, 10.0],
                    world_xy=[10.0, 10.0],
                )
            )
        seq_before_res = store.latest_alert_seq()
        store.apply_closed(
            TrackletClosedEvent(cam_id="C01", local_id=2, start_ts_ms=2000, end_ts_ms=2400, total_frames=3)
        )
        store.apply_update(
            TrackletUpdateEvent(
                cam_id="C01", edge_node_id="edge-1", frame_id=14, ts_ms=3500, fps=10.0, coord_space="world", objects=[]
            )
        )
        snap_res, seq_after_res = store.build_ws_snapshot_with_cursor(seq_before_res)
        assert seq_after_res > seq_before_res
        assert any(a["state"] == "RESOLVED" for a in snap_res.new_alerts)
    finally:
        db.close()


def test_store_instance_gen_eviction_preserves_active_and_caps_lru() -> None:
    now_ms = [1000]
    store = TrackStore(
        track_ttl_ms=500,
        clock_ms=lambda: now_ms[0],
        max_instance_gen=3,
        gen_cooldown_ms=10_000,
    )
    store.apply_update(_make_update_event(cam_id="C01", local_id=1, ts_ms=1000))
    store.apply_closed(
        TrackletClosedEvent(cam_id="C01", local_id=1, start_ts_ms=1000, end_ts_ms=1100, total_frames=2)
    )
    # Within gen_cooldown_ms (500 < dt < 10_000): tombstone evicted, but _instance_gen keeps #1 -> reuse gets #2
    now_ms[0] = 2000
    store.evict_expired()
    assert ("C01", 1) in store._instance_gen
    store.apply_update(_make_update_event(cam_id="C01", local_id=1, ts_ms=2000))
    assert store._active_instance_uid[("C01", 1)] == "C01:1#2"
    store.apply_closed(
        TrackletClosedEvent(cam_id="C01", local_id=1, start_ts_ms=2000, end_ts_ms=2100, total_frames=2)
    )

    # Past gen_cooldown_ms -> idle key is evicted from _instance_gen
    now_ms[0] = 20_000
    store.evict_expired()
    assert ("C01", 1) not in store._instance_gen

    # Max-size LRU cap enforced on evict_expired when > 3 idle keys exist
    for lid in range(10, 16):
        store.apply_update(_make_update_event(cam_id="C01", local_id=lid, ts_ms=20_000))
        store.apply_closed(
            TrackletClosedEvent(cam_id="C01", local_id=lid, start_ts_ms=20_000, end_ts_ms=20_100, total_frames=2)
        )
    now_ms[0] = 21_000
    store.evict_expired()
    assert len(store._instance_gen) <= 3
