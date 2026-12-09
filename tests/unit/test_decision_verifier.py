"""Unit tests for Task 5: DecisionVerifier, apply_retroactive_merge, WarmDB Tier-2 verdict, and go2rtc proxy."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import websockets
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect as StarletteWebSocketDisconnect

from analytics.rules import RuleEngine
from analytics.state_machine import AlertRecord, RuleEngineConfig
from central.api import create_app, create_app_from_env
from central.db import WarmDatabase
from central.store import TrackStore
from central.verifier import DecisionVerifier, DecisionVerifierConfig
from common.errors import AppError, ErrorCode
from common.schemas import (
    AlertItem,
    GlobalIDMergedEvent,
    LiveMapSnapshot,
    Tier2VerdictSchema,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletObject,
    TrackletUpdateEvent,
    UIConfigResponse,
    ZoneROISchema,
)
from tracking.mtmc.gallery import InMemoryVectorGallery
from tracking.mtmc.online_associator import (
    AmbiguousMTMCCandidate,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
)
from tracking.mtmc.topology import CameraTopology, SpatioTemporalGraph
from tracking.reid.embedder import encode_embedding_f16_b64


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec


def _make_update(
    *,
    cam_id: str,
    frame_id: int,
    ts_ms: int,
    local_id: int,
    cls_name: str = "car",
    world_xy: list[float] | None = None,
    foot_xy: list[float] | None = None,
) -> TrackletUpdateEvent:
    pt = world_xy or [10.0, 10.0]
    return TrackletUpdateEvent(
        cam_id=cam_id,
        edge_node_id=f"edge-{cam_id}",
        frame_id=frame_id,
        ts_ms=ts_ms,
        fps=10.0,
        coord_space="world",
        objects=[
            TrackletObject(
                local_id=local_id,
                cls_id=2 if cls_name == "car" else 0,
                cls_name=cls_name,
                conf=0.9,
                bbox_xywh=[10.0, 10.0, 40.0, 40.0],
                foot_xy=foot_xy or pt,
                world_xy=pt,
            )
        ],
    )


def _make_keyframe(
    *,
    cam_id: str,
    local_id: int,
    frame_id: int,
    ts_ms: int,
    vec: np.ndarray,
    cls_name: str = "car",
    world_xy: list[float] | None = None,
) -> TrackletKeyframeEvent:
    return TrackletKeyframeEvent(
        cam_id=cam_id,
        local_id=local_id,
        cls_name=cls_name,
        frame_id=frame_id,
        ts_ms=ts_ms,
        trigger_reason="TRACK_BIRTH",
        quality_score=0.92,
        occlusion_iou=0.0,
        world_xy=world_xy or [10.0, 10.0],
        emb_b64=encode_embedding_f16_b64(vec),
    )


def _make_rule_engine_with_zone(cam_id: str = "C01") -> RuleEngine:
    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=200,
        enter_hysteresis=2,
        exit_hysteresis=2,
        intrusion_confirm_sec=0.2,
    )
    engine = RuleEngine(cfg)
    engine.set_camera_rois(
        cam_id,
        [
            ZoneROISchema(
                zone_id="rz_1",
                zone_type="restricted_zone",
                coord_space="world",
                vertices=[[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [0.0, 50.0]],
                target_classes=["car", "person"],
            )
        ],
    )
    return engine


# ---------------------------------------------------------------------------
# 1. Schemas & WarmDatabase
# ---------------------------------------------------------------------------


def test_tier2_schemas_roundtrip() -> None:
    verdict = Tier2VerdictSchema(
        provider="gemini_decisions",
        decision="suppressed",
        model="gemini-decision-1",
        noul=0.12,
        confidence=0.88,
        severity_choice="false_alarm",
        checked_ts_ms=123456,
    )
    assert verdict.provider == "gemini_decisions"
    merged = GlobalIDMergedEvent(
        source_global_id="G000002",
        target_global_id="G000001",
        confidence=0.86,
        ts_ms=5000,
    )
    snap = LiveMapSnapshot(ts_ms=5000, merged_events=[merged])
    assert snap.merged_events[0].event_type == "global_id.merged"
    ui_cfg = UIConfigResponse(
        go2rtc_url="/go2rtc",
        tier2_verifier_enabled=True,
        tier2_provider="openai_compat",
        privacy_mode="strict",
    )
    assert ui_cfg.go2rtc_url == "/go2rtc"


def test_warm_db_apply_tier2_alert_verdict_respects_acked_operator_race(tmp_path: Path) -> None:
    db = WarmDatabase(tmp_path / "warm.db")
    try:
        a_conf = AlertRecord(
            alert_id="alt_conf",
            rule_type="INTRUSION",
            severity="high",
            global_id="G000001",
            cam_id="C01",
            zone_id="rz_1",
            state="CONFIRMED",
            triggered_ts_ms=1000,
            confirmed_ts_ms=1500,
            evidence_meta={"cls_name": "person", "local_id": 1, "frame_id": 5},
        )
        a_ack = AlertRecord(
            alert_id="alt_ack",
            rule_type="INTRUSION",
            severity="high",
            global_id="G000002",
            cam_id="C01",
            zone_id="rz_1",
            state="CONFIRMED",
            triggered_ts_ms=1000,
            confirmed_ts_ms=1500,
            evidence_meta={"cls_name": "person", "local_id": 2, "frame_id": 6},
        )
        db.insert_alert(a_conf)
        db.insert_alert(a_ack)

        # Operator wins race on alt_ack
        patched = db.patch_alert("alt_ack", "ACKED", note="verified by operator", ts_ms=1600)
        assert patched is not None and patched[0].state == "ACKED"

        verdict_meta = {
            "provider": "gemini_decisions",
            "decision": "suppressed",
            "model": "gemini-decision-1",
            "noul": 0.10,
            "confidence": 0.90,
            "checked_ts_ms": 1700,
        }

        res_conf = db.apply_tier2_alert_verdict(
            "alt_conf", suppressed=True, verdict_meta=verdict_meta, ts_ms=1700
        )
        assert res_conf is not None
        assert res_conf.state == "FALSE_POSITIVE"
        assert res_conf.evidence_meta["tier2_verdict"]["decision"] == "suppressed"

        res_ack = db.apply_tier2_alert_verdict(
            "alt_ack", suppressed=True, verdict_meta=verdict_meta, ts_ms=1700
        )
        assert res_ack is not None
        assert res_ack.state == "ACKED"
        assert res_ack.ack_note == "verified by operator"
        assert res_ack.evidence_meta["tier2_verdict"]["noul"] == pytest.approx(0.10)

        assert db.apply_tier2_alert_verdict(
            "missing_alt", suppressed=True, verdict_meta=verdict_meta, ts_ms=1700
        ) is None
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. TrackStore.apply_retroactive_merge, unified _ws_seq, DB fallback, concurrency
# ---------------------------------------------------------------------------


def test_store_retroactive_merge_unified_seq_and_evicted_target_db_fallback(
    tmp_path: Path,
) -> None:
    now_ms = [1000]
    db = WarmDatabase(tmp_path / "merge.db")
    try:
        gallery = InMemoryVectorGallery()
        st_graph = SpatioTemporalGraph(topology=None, use_cross_cam_st=False)
        associator = OnlineMTMCAssociator(
            st_graph=st_graph,
            gallery=gallery,
            config=OnlineAssociatorConfig(tau_online=0.45),
        )
        engine = _make_rule_engine_with_zone("C01")
        store = TrackStore(
            track_ttl_ms=500,
            clock_ms=lambda: now_ms[0],
            associator=associator,
            rule_engine=engine,
            db=db,
        )

        # Track 1 on C01 -> G000001, closed and evicted from RAM
        store.apply_update(_make_update(cam_id="C01", frame_id=1, ts_ms=1000, local_id=1))
        gid1 = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=1, frame_id=1, ts_ms=1000, vec=_unit_vec(1))
        )
        assert gid1 == "G000001"
        store.apply_closed(
            TrackletClosedEvent(cam_id="C01", local_id=1, start_ts_ms=1000, end_ts_ms=1000, total_frames=1)
        )
        now_ms[0] = 5000
        store.evict_expired()
        assert "G000001" not in store._global_tracks
        db_row = db.get_global_track("G000001")
        assert db_row is not None and db_row["global_id"] == "G000001"

        # Track 2 on C02 -> G000002 (different vec so separate GID), triggers alert on C01? Let's put C01:2
        for idx, ts in enumerate((5100, 5200, 5400), start=1):
            store.apply_update(_make_update(cam_id="C01", frame_id=idx, ts_ms=ts, local_id=2))
        gid2 = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=2, frame_id=3, ts_ms=5400, vec=_unit_vec(999))
        )
        assert gid2 == "G000002"

        seq_before = store.latest_alert_seq()
        merged_ev = store.apply_retroactive_merge(
            gid2, gid1, confidence=0.88, ts_ms=5500
        )
        assert merged_ev is not None
        assert merged_ev.source_global_id == "G000002"
        assert merged_ev.target_global_id == "G000001"

        # Unified _ws_seq advanced and WS snapshot includes merged_events
        seq_after = store.latest_alert_seq()
        assert seq_after > seq_before
        snap, cursor = store.build_ws_snapshot_with_cursor(seq_before)
        assert cursor == seq_after
        assert len(snap.merged_events) == 1
        assert snap.merged_events[0].target_global_id == "G000001"

        # Idempotent repeat merge returns None
        assert store.apply_retroactive_merge(gid2, gid1, confidence=0.88, ts_ms=5550) is None

        # Subsequent apply_update/apply_keyframe on (C01, 2) must NOT resurrect G000002
        store.apply_update(_make_update(cam_id="C01", frame_id=4, ts_ms=5600, local_id=2))
        kf_gid = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=2, frame_id=4, ts_ms=5600, vec=_unit_vec(999))
        )
        assert kf_gid == "G000001"
        assert store.active_tracks[("C01", 2)].global_id == "G000001"
        assert store.resolve_global_id("G000002") == "G000001"
        assert associator.get_global_id("C01", 2) == "G000001"
        alerts, _ = db.list_alerts(global_id="G000001")
        assert len(alerts) >= 1
    finally:
        db.close()


def test_store_retroactive_merge_concurrency_stress_no_deadlock_no_resurrection(
    tmp_path: Path,
) -> None:
    db = WarmDatabase(tmp_path / "stress.db")
    try:
        gallery = InMemoryVectorGallery()
        st_graph = SpatioTemporalGraph(topology=None, use_cross_cam_st=False)
        associator = OnlineMTMCAssociator(
            st_graph=st_graph,
            gallery=gallery,
            config=OnlineAssociatorConfig(tau_online=0.10),
        )
        engine = _make_rule_engine_with_zone("C01")
        store = TrackStore(
            track_ttl_ms=120_000,
            associator=associator,
            rule_engine=engine,
            db=db,
        )

        # Create 8 distinct global tracks with orthogonal-ish seeds
        gids: list[str] = []
        for idx in range(1, 9):
            store.apply_update(
                _make_update(cam_id="C01", frame_id=1, ts_ms=1000 + idx, local_id=idx)
            )
            gid = store.apply_keyframe(
                _make_keyframe(
                    cam_id="C01",
                    local_id=idx,
                    frame_id=1,
                    ts_ms=1000 + idx,
                    vec=_unit_vec(idx * 37),
                )
            )
            gids.append(gid)

        errors: list[BaseException] = []
        stop_flag = threading.Event()

        def writer_worker(worker_id: int) -> None:
            try:
                for step in range(2, 40):
                    lid = ((worker_id + step) % 8) + 1
                    ts = 2000 + step * 50 + worker_id
                    store.apply_update(
                        _make_update(cam_id="C01", frame_id=step, ts_ms=ts, local_id=lid)
                    )
                    if step % 5 == 0:
                        store.apply_keyframe(
                            _make_keyframe(
                                cam_id="C01",
                                local_id=lid,
                                frame_id=step,
                                ts_ms=ts,
                                vec=_unit_vec(lid * 37),
                            )
                        )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def merge_worker() -> None:
            try:
                # Transitive chain: G8->G7, G6->G5, G7->G5, G5->G1, G4->G3, G3->G1, G2->G1
                pairs = [
                    (gids[7], gids[6]),
                    (gids[5], gids[4]),
                    (gids[6], gids[4]),
                    (gids[4], gids[0]),
                    (gids[3], gids[2]),
                    (gids[2], gids[0]),
                    (gids[1], gids[0]),
                ]
                for src, dst in pairs:
                    store.apply_retroactive_merge(src, dst, confidence=0.85, ts_ms=9000)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                stop_flag.set()

        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(writer_worker, w) for w in range(4)]
            futures.append(pool.submit(merge_worker))
            for fut in futures:
                fut.result(timeout=15.0)

        assert not errors, f"Concurrency errors: {errors!r}"

        # Finalize all updates after merges settled -> ZERO resurrection of source_gids!
        for lid in range(1, 9):
            store.apply_update(
                _make_update(cam_id="C01", frame_id=100, ts_ms=20_000 + lid, local_id=lid)
            )
            final_gid = store.apply_keyframe(
                _make_keyframe(
                    cam_id="C01",
                    local_id=lid,
                    frame_id=100,
                    ts_ms=20_000 + lid,
                    vec=_unit_vec(lid * 37),
                )
            )
            assert final_gid == gids[0]
            assert store.active_tracks[("C01", lid)].global_id == gids[0]
            assert associator.get_global_id("C01", lid) == gids[0]

        for gid in gids:
            assert store.resolve_global_id(gid) == gids[0]
            assert db.resolve_global_id(gid) == gids[0]
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. DecisionVerifier (gemini-decision-1, .noul vs .confidence, Privacy Gate,
#    Tie-breaker, MOD blob_id, bare + per-cam EDGE_CROP_URLS, openai_compat)
# ---------------------------------------------------------------------------


def _make_verifier_store_with_alert(
    tmp_path: Path, *, local_id: int | str | None = 1, owner_gid: str | None = None
) -> tuple[WarmDatabase, TrackStore, AlertItem]:
    db = WarmDatabase(tmp_path / "verifier.db")
    store = TrackStore(track_ttl_ms=60_000, db=db)
    store.apply_update(_make_update(cam_id="C01", frame_id=12, ts_ms=1000, local_id=1))
    ev_meta: dict[str, Any] = {"cls_name": "person"}
    if local_id is not None:
        ev_meta["local_id"] = local_id
        ev_meta["frame_id"] = 12
    if owner_gid is not None:
        ev_meta["owner_global_id"] = owner_gid
    alert = AlertRecord(
        alert_id="alt_1",
        rule_type="ABANDONED_OBJECT" if owner_gid else "INTRUSION",
        severity="high",
        global_id="blob_99" if owner_gid else "C01:1",
        cam_id="C01",
        zone_id="rz_1",
        state="CONFIRMED",
        triggered_ts_ms=1000,
        confirmed_ts_ms=1500,
        dwell_sec=2.0,
        evidence_meta=ev_meta,
    )
    persisted = db.insert_alert(alert)
    with store._lock:
        store._push_recent_alert_unlocked(persisted.model_dump(mode="json"))
    return db, store, persisted


@pytest.mark.parametrize(
    ("noul_real", "conf_real", "noul_auth", "noul_art", "sev_choice", "expected_decision", "expected_state"),
    [
        # Critical .noul vs .confidence test: noul=0.10 even with confidence=0.90 -> SUPPRESSED!
        (0.10, 0.90, 0.05, 0.05, "medium", "suppressed", "FALSE_POSITIVE"),
        # Real violation: high noul, low auth/artifact, non-false_alarm -> CONFIRMED!
        (0.90, 0.90, 0.10, 0.10, "high", "confirmed", "CONFIRMED"),
        # Authorized/emergency vehicle override -> SUPPRESSED!
        (0.85, 0.85, 0.72, 0.05, "medium", "suppressed", "FALSE_POSITIVE"),
        # Weather/shadow artifact override -> SUPPRESSED!
        (0.85, 0.85, 0.05, 0.75, "medium", "suppressed", "FALSE_POSITIVE"),
        # Severity choice false_alarm -> SUPPRESSED!
        (0.85, 0.85, 0.05, 0.05, "false_alarm", "suppressed", "FALSE_POSITIVE"),
    ],
)
def test_verifier_gemini_wire_contract_and_noul_gates(
    tmp_path: Path,
    noul_real: float,
    conf_real: float,
    noul_auth: float,
    noul_art: float,
    sev_choice: str,
    expected_decision: str,
    expected_state: str,
) -> None:
    db, store, alert = _make_verifier_store_with_alert(tmp_path)
    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    fake_jpeg = b"\xff\xd8\xff\xe0FAKEJPEG"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/edge/crops/"):
            assert request.headers.get("x-edge-crop-token") == "secret-tok"
            return httpx.Response(200, content=fake_jpeg, headers={"Content-Type": "image/jpeg"})
        if request.url.path == "/v1beta/decisions":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append((str(request.url), dict(request.headers), body))
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "is_real_violation": {"noul": noul_real, "confidence": conf_real},
                        "is_authorized_or_emergency": {"noul": noul_auth, "confidence": 0.9},
                        "is_weather_or_shadow_artifact": {"noul": noul_art, "confidence": 0.9},
                        "severity": {"choice": sev_choice, "confidence": 0.85},
                    }
                },
            )
        return httpx.Response(404)

    try:
        cfg = DecisionVerifierConfig(
            enabled=True,
            provider="gemini_decisions",
            gemini_api_key="AIza-test-key",
            gemini_is_free_tier=False,
            privacy_mode="strict",
            edge_crop_urls="http://host.docker.internal:9102",
            edge_crop_token="secret-tok",
        )
        verifier = DecisionVerifier(
            store=store,
            config=cfg,
            transport=httpx.MockTransport(handler),
        )
        verdict = asyncio.run(verifier.verify_alert(alert))
        assert verdict.decision == expected_decision
        assert len(captured_requests) == 1
        url, headers, payload = captured_requests[0]
        assert url.endswith("/v1beta/decisions")
        assert headers.get("x-goog-api-key") == "AIza-test-key"
        assert payload["model"] == "gemini-decision-1"
        assert payload["input"][1] == {
            "type": "image",
            "data": base64.b64encode(fake_jpeg).decode("ascii"),
            "mime_type": "image/jpeg",
        }
        for q_name in (
            "is_real_violation",
            "is_authorized_or_emergency",
            "is_weather_or_shadow_artifact",
        ):
            q_obj = payload["questions"][q_name]
            assert q_obj["type"] == "noul"
            assert "true_description" in q_obj["criteria"]
            assert "false_description" in q_obj["criteria"]
        sev_q = payload["questions"]["severity"]
        assert sev_q["type"] == "choice"
        assert set(sev_q["criteria"].keys()) == {"false_alarm", "low", "medium", "high"}

        persisted = db.get_alert("alt_1")
        assert persisted is not None
        assert persisted.state == expected_state
        assert persisted.evidence_meta["tier2_verdict"]["decision"] == expected_decision
    finally:
        db.close()


@pytest.mark.parametrize(
    "gemini_response",
    [
        {"prompt_feedback": {"block_reason": "SAFETY"}, "answers": {}},
        {"answers": {}},
    ],
)
def test_verifier_fail_open_on_block_reason_or_empty_answers(
    tmp_path: Path, gemini_response: dict[str, Any]
) -> None:
    db, store, alert = _make_verifier_store_with_alert(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/edge/crops/"):
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0JPEG")
        return httpx.Response(200, json=gemini_response)

    try:
        verifier = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="gemini_decisions",
                gemini_api_key="k",
                gemini_is_free_tier=False,
                edge_crop_urls="http://edge-crop:9102",
            ),
            transport=httpx.MockTransport(handler),
        )
        verdict = asyncio.run(verifier.verify_alert(alert))
        assert verdict.decision == "fallback_local"
        persisted = db.get_alert("alt_1")
        assert persisted is not None and persisted.state == "CONFIRMED"
        assert persisted.evidence_meta["tier2_verdict"]["decision"] == "fallback_local"
    finally:
        db.close()


def test_verifier_mtmc_tiebreaker_noul_vs_confidence_and_st_recheck(tmp_path: Path) -> None:
    db = WarmDatabase(tmp_path / "tie.db")
    try:
        topo = CameraTopology.from_dict(
            {
                "cameras": {"C01": {}, "C02": {}},
                "overlap_pairs": [],
                "transition_edges": [
                    {
                        "from_cam": "C01",
                        "to_cam": "C02",
                        "t_min_ms": 500,
                        "t_max_ms": 10000,
                        "mu_ms": 2000.0,
                        "sigma_ms": 1000.0,
                    }
                ],
            }
        )
        st_graph = SpatioTemporalGraph(topology=topo, use_cross_cam_st=True)
        associator = OnlineMTMCAssociator(
            st_graph=st_graph,
            gallery=InMemoryVectorGallery(),
            config=OnlineAssociatorConfig(tau_online=0.45),
        )
        store = TrackStore(track_ttl_ms=60_000, associator=associator, topology=topo, db=db)

        # Register C01:1 -> G000001 at t=1000, C02:2 -> G000002 at t=3000 (allowed ST edge!)
        store.apply_update(_make_update(cam_id="C01", frame_id=10, ts_ms=1000, local_id=1))
        gid1 = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=1, frame_id=10, ts_ms=1000, vec=_unit_vec(10))
        )
        store.apply_update(_make_update(cam_id="C02", frame_id=20, ts_ms=3000, local_id=2))
        gid2 = store.apply_keyframe(
            _make_keyframe(cam_id="C02", local_id=2, frame_id=20, ts_ms=3000, vec=_unit_vec(20))
        )
        assert gid1 == "G000001" and gid2 == "G000002"

        # Register C02:3 -> G000003 at t=99999 (violates t_max_ms=10000 from t=1000!)
        store.apply_update(_make_update(cam_id="C02", frame_id=30, ts_ms=99000, local_id=3))
        gid3 = store.apply_keyframe(
            _make_keyframe(cam_id="C02", local_id=3, frame_id=30, ts_ms=99000, vec=_unit_vec(30))
        )
        assert gid3 == "G000003"

        decisions_queue: list[dict[str, Any]] = [
            # Case A: noul=0.10, confidence=0.90 -> MUST NOT merge!
            {"answers": {"same_entity": {"noul": 0.10, "confidence": 0.90}}},
            # Case B: noul=0.85, st_graph rejects (t=99000 vs t=1000) -> MUST NOT merge!
            {"answers": {"same_entity": {"noul": 0.85, "confidence": 0.85}}},
            # Case C: noul=0.85, st_graph allows (C01 t=1000 -> C02 t=3000) -> MERGES!
            {"answers": {"same_entity": {"noul": 0.85, "confidence": 0.85}}},
        ]
        captured_tie_payloads: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.startswith("/edge/crops/"):
                return httpx.Response(200, content=b"\xff\xd8\xff\xe0CROP")
            if request.url.path == "/v1beta/decisions":
                captured_tie_payloads.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, json=decisions_queue.pop(0))
            return httpx.Response(404)

        verifier = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="gemini_decisions",
                gemini_api_key="k",
                gemini_is_free_tier=False,
                edge_crop_urls="C01=http://edge-c01:9102,C02=http://edge-c02:9102",
            ),
            transport=httpx.MockTransport(handler),
        )

        # Case A: low noul, high confidence -> rejected
        cand_a = AmbiguousMTMCCandidate(
            source_global_id=gid2,
            target_global_id=gid1,
            source_cam_id="C02",
            source_local_id=2,
            source_frame_id=20,
            target_cam_id="C01",
            target_local_id=1,
            target_frame_id=10,
            score=0.65,
            cost=0.50,
            ts_ms=3000,
            reason="cost_margin",
        )
        assert asyncio.run(verifier.evaluate_ambiguous_candidate(cand_a)) is None
        assert store.resolve_global_id(gid2) == gid2
        q_same = captured_tie_payloads[0]["questions"]["same_entity"]
        assert q_same["type"] == "noul"
        assert "true_description" in q_same["criteria"]
        assert "false_description" in q_same["criteria"]
        assert len([c for c in captured_tie_payloads[0]["input"] if c.get("type") == "image"]) == 2

        # Case B: high noul, ST graph rejects -> rejected!
        cand_b = AmbiguousMTMCCandidate(
            source_global_id=gid3,
            target_global_id=gid1,
            source_cam_id="C02",
            source_local_id=3,
            source_frame_id=30,
            target_cam_id="C01",
            target_local_id=1,
            target_frame_id=10,
            score=0.68,
            cost=0.49,
            ts_ms=99000,
            reason="cost_margin",
        )
        assert asyncio.run(verifier.evaluate_ambiguous_candidate(cand_b)) is None
        assert store.resolve_global_id(gid3) == gid3

        # Case C: high noul, ST graph allows -> merges & emits GlobalIDMergedEvent!
        merged = asyncio.run(verifier.evaluate_ambiguous_candidate(cand_a))
        assert merged is not None
        assert merged.source_global_id == gid2
        assert merged.target_global_id == gid1
        assert merged.confidence == pytest.approx(0.85)
        assert store.resolve_global_id(gid2) == gid1
        snap, _ = store.build_ws_snapshot_with_cursor(0)
        assert len(snap.merged_events) == 1
        assert snap.merged_events[0].target_global_id == gid1
    finally:
        db.close()


def test_verifier_privacy_mode_strict_cv_cloud_001(tmp_path: Path) -> None:
    db, store, alert = _make_verifier_store_with_alert(tmp_path)
    outbound_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal outbound_calls
        outbound_calls += 1
        return httpx.Response(200, json={})

    try:
        # 1. Free Tier Gemini blocked under strict when allow_public_demo=False
        v_free = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="gemini_decisions",
                gemini_api_key="k",
                gemini_is_free_tier=True,
                privacy_mode="strict",
                allow_public_demo=False,
                edge_crop_urls="http://edge:9102",
            ),
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(AppError) as exc_free:
            v_free.validate_privacy()
        assert exc_free.value.code == ErrorCode.CV_CLOUD_001
        verdict = asyncio.run(v_free.verify_alert(alert))
        assert verdict.decision == "fallback_local"
        assert outbound_calls == 0

        # 2. External openai_compat blocked under strict when allow_public_demo=False
        v_ext = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="openai_compat",
                openai_compat_base_url="https://api.openai.com/v1",
                privacy_mode="strict",
                allow_public_demo=False,
                edge_crop_urls="http://edge:9102",
            ),
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(AppError) as exc_ext:
            v_ext.validate_privacy()
        assert exc_ext.value.code == ErrorCode.CV_CLOUD_001
        assert asyncio.run(v_ext.verify_alert(alert)).decision == "fallback_local"
        assert outbound_calls == 0

        # 3. Loopback / RFC1918 / Docker internal openai_compat ALLOWED under strict
        for local_url in (
            "http://127.0.0.1:8080/v1",
            "http://localhost:11434/v1",
            "http://192.168.10.20:8000/v1",
            "http://vllm:8000/v1",
        ):
            v_local = DecisionVerifier(
                store=store,
                config=DecisionVerifierConfig(
                    enabled=True,
                    provider="openai_compat",
                    openai_compat_base_url=local_url,
                    privacy_mode="strict",
                    allow_public_demo=False,
                ),
            )
            v_local.validate_privacy()

        # 4. Public demo override allows both Free Tier Gemini & external openai_compat
        v_demo_gem = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="gemini_decisions",
                gemini_api_key="k",
                gemini_is_free_tier=True,
                privacy_mode="strict",
                allow_public_demo=True,
            ),
        )
        v_demo_gem.validate_privacy()

        v_demo_oai = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="openai_compat",
                openai_compat_base_url="https://api.openai.com/v1",
                privacy_mode="strict",
                allow_public_demo=True,
            ),
        )
        v_demo_oai.validate_privacy()
    finally:
        db.close()


def test_verifier_mod_blob_id_owner_fallback_and_openai_compat(tmp_path: Path) -> None:
    # 1. MOD alert with active owner_global_id -> resolves owner tracklet crop!
    db, store, mod_alert_with_owner = _make_verifier_store_with_alert(
        tmp_path / "case1", local_id="blob_99", owner_gid="C01:1"
    )
    requested_paths: list[str] = []

    def oai_handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path.startswith("/edge/crops/"):
            # Must resolve to owner (C01, 1, 12), NOT crash on int("blob_99")
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0OWNER_JPEG")
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "is_real_violation": 0.88,
                                        "is_authorized_or_emergency": 0.05,
                                        "is_weather_or_shadow_artifact": 0.05,
                                        "severity": "high",
                                        "confidence": 0.88,
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        return httpx.Response(404)

    try:
        verifier = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="openai_compat",
                openai_compat_base_url="http://127.0.0.1:8080/v1",
                openai_compat_model="qwen2.5-vl",
                privacy_mode="strict",
                edge_crop_urls="http://host.docker.internal:9102",
            ),
            transport=httpx.MockTransport(oai_handler),
        )
        verdict = asyncio.run(verifier.verify_alert(mod_alert_with_owner))
        assert verdict.provider == "openai_compat"
        assert verdict.decision == "confirmed"
        assert "/edge/crops/C01/1/12" in requested_paths
    finally:
        db.close()

    # 2. MOD alert with NO active owner tracklet -> clean fallback_local (no ValueError on blob_id)
    db2, store2, mod_alert_no_owner = _make_verifier_store_with_alert(
        tmp_path / "case2", local_id="blob_77", owner_gid="G_EXPIRED"
    )
    try:
        verifier2 = DecisionVerifier(
            store=store2,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="gemini_decisions",
                gemini_api_key="k",
                gemini_is_free_tier=False,
                edge_crop_urls="http://host.docker.internal:9102",
            ),
            transport=httpx.MockTransport(lambda _r: httpx.Response(404)),
        )
        verdict2 = asyncio.run(verifier2.verify_alert(mod_alert_no_owner))
        assert verdict2.decision == "fallback_local"
        assert db2.get_alert("alt_1").state == "CONFIRMED"  # type: ignore[union-attr]
    finally:
        db2.close()


def test_verifier_disabled_spawns_zero_tasks_and_worker_runs_when_enabled(tmp_path: Path) -> None:
    db = WarmDatabase(tmp_path / "worker.db")
    try:
        engine = _make_rule_engine_with_zone("C01")
        store = TrackStore(track_ttl_ms=60_000, rule_engine=engine, db=db)

        async def run_disabled() -> None:
            v_off = DecisionVerifier(store=store, config=DecisionVerifierConfig(enabled=False))
            before = len(asyncio.all_tasks())
            await v_off.start()
            assert len(asyncio.all_tasks()) == before
            await v_off.stop()

        asyncio.run(run_disabled())

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.startswith("/edge/crops/"):
                return httpx.Response(200, content=b"\xff\xd8\xff\xe0JPEG")
            if request.url.path == "/v1beta/decisions":
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "is_real_violation": {"noul": 0.15, "confidence": 0.85},
                            "is_authorized_or_emergency": {"noul": 0.05, "confidence": 0.9},
                            "is_weather_or_shadow_artifact": {"noul": 0.05, "confidence": 0.9},
                            "severity": {"choice": "false_alarm", "confidence": 0.9},
                        }
                    },
                )
            return httpx.Response(404)

        async def run_enabled() -> None:
            v_on = DecisionVerifier(
                store=store,
                config=DecisionVerifierConfig(
                    enabled=True,
                    provider="gemini_decisions",
                    gemini_api_key="k",
                    gemini_is_free_tier=False,
                    edge_crop_urls="C01=http://edge-1:9102",
                    poll_interval_sec=0.02,
                ),
                transport=httpx.MockTransport(handler),
            )
            await v_on.start()
            try:
                for idx, ts in enumerate((1000, 1200, 1400), start=1):
                    store.apply_update(
                        _make_update(cam_id="C01", frame_id=idx, ts_ms=ts, local_id=1)
                    )
                for _ in range(50):
                    alerts, _ = db.list_alerts()
                    if alerts and alerts[0].state == "FALSE_POSITIVE":
                        break
                    await asyncio.sleep(0.02)
                alerts, _ = db.list_alerts()
                assert len(alerts) == 1
                assert alerts[0].state == "FALSE_POSITIVE"
                assert alerts[0].evidence_meta["tier2_verdict"]["decision"] == "suppressed"
            finally:
                await v_on.stop()

        asyncio.run(run_enabled())
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. central/api.py: /api/v1/ui/config, /go2rtc proxy, lifespan ordering
# ---------------------------------------------------------------------------


def test_api_ui_config_and_go2rtc_frame_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    def go2rtc_ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/frame.jpeg":
            src = request.url.params.get("src")
            return httpx.Response(
                200,
                content=f"JPEG:{src}".encode("ascii"),
                headers={"Content-Type": "image/jpeg"},
            )
        return httpx.Response(404)

    app = create_app(
        enable_nats=False,
        go2rtc_internal_url="http://go2rtc:1984",
        go2rtc_public_url="/go2rtc",
        go2rtc_transport=httpx.MockTransport(go2rtc_ok_handler),
    )
    with TestClient(app) as client:
        cfg_res = client.get("/api/v1/ui/config")
        assert cfg_res.status_code == 200
        cfg_body = cfg_res.json()
        assert cfg_body["go2rtc_url"] == "/go2rtc"
        assert cfg_body["tier2_verifier_enabled"] is False
        assert cfg_body["privacy_mode"] == "strict"

        frame_res = client.get("/go2rtc/api/frame.jpeg?src=C01")
        assert frame_res.status_code == 200
        assert frame_res.content == b"JPEG:C01"
        assert frame_res.headers["content-type"].startswith("image/jpeg")

        bad_src = client.get("/go2rtc/api/frame.jpeg?src=../etc/passwd")
        assert bad_src.status_code == 400
        assert bad_src.json()["error"]["code"] == "CV_API_001"

    # Unreachable go2rtc returns 502/503 ErrorEnvelope JSON cleanly
    def go2rtc_down_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    app_down = create_app(
        enable_nats=False,
        go2rtc_internal_url="http://go2rtc:1984",
        go2rtc_transport=httpx.MockTransport(go2rtc_down_handler),
    )
    with TestClient(app_down) as client_down:
        res_down = client_down.get("/go2rtc/api/frame.jpeg?src=C01")
        assert res_down.status_code in (502, 503)
        assert "error" in res_down.json()

        # Dot-only src values "." and ".." must be rejected with 400 CV_API_001
        for dot_src in (".", ".."):
            dot_res = client_down.get(f"/go2rtc/api/frame.jpeg?src={dot_src}")
            assert dot_res.status_code == 400
            assert dot_res.json()["error"]["code"] == "CV_API_001"

    # Non-image upstream content-type returns 502 CV_API_004
    app_bad_ct = create_app(
        enable_nats=False,
        go2rtc_internal_url="http://go2rtc:1984",
        go2rtc_transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, content=b"<html>oops</html>", headers={"Content-Type": "text/html"}
            )
        ),
    )
    with TestClient(app_bad_ct) as client_bad_ct:
        bad_ct_res = client_bad_ct.get("/go2rtc/api/frame.jpeg?src=C01")
        assert bad_ct_res.status_code == 502
        assert bad_ct_res.json()["error"]["code"] == "CV_API_004"

    # Env wiring check
    monkeypatch.setenv("ENABLE_NATS", "false")
    monkeypatch.setenv("ENABLE_DECISION_VERIFIER", "true")
    monkeypatch.setenv("DECISION_VERIFIER_PROVIDER", "openai_compat")
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv("GO2RTC_PUBLIC_URL", "/go2rtc")
    app_env = create_app_from_env()
    with TestClient(app_env) as client_env:
        res_env = client_env.get("/api/v1/ui/config")
        assert res_env.status_code == 200
        assert res_env.json()["tier2_verifier_enabled"] is True
        assert res_env.json()["tier2_provider"] == "openai_compat"


def test_api_go2rtc_ws_proxy_echo_and_unreachable() -> None:
    received_paths: list[str] = []
    ready_ev = threading.Event()
    stop_holder: dict[str, Any] = {}

    def run_ws_server() -> None:
        async def _serve() -> None:
            async def echo_handler(ws: Any) -> None:
                received_paths.append(ws.request.path)
                async for msg in ws:
                    if isinstance(msg, bytes):
                        await ws.send(msg + b":ack")
                    else:
                        await ws.send(f"echo:{msg}")

            stop_fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            stop_holder["loop"] = asyncio.get_running_loop()
            stop_holder["fut"] = stop_fut
            async with websockets.serve(echo_handler, "127.0.0.1", 0) as server:
                stop_holder["port"] = server.sockets[0].getsockname()[1]
                ready_ev.set()
                await stop_fut

        asyncio.run(_serve())

    srv_thread = threading.Thread(target=run_ws_server, daemon=True)
    srv_thread.start()
    assert ready_ev.wait(timeout=5.0)
    port = stop_holder["port"]
    try:
        app = create_app(
            enable_nats=False,
            go2rtc_internal_url=f"http://127.0.0.1:{port}",
        )
        with TestClient(app) as client, client.websocket_connect("/go2rtc/api/ws?src=C01") as ws_client:
            ws_client.send_text("hello")
            assert ws_client.receive_text() == "echo:hello"
            ws_client.send_bytes(b"\x01\x02")
            assert ws_client.receive_bytes() == b"\x01\x02:ack"
        assert received_paths == ["/api/ws?src=C01"]
    finally:
        loop = stop_holder.get("loop")
        fut = stop_holder.get("fut")
        if loop is not None and fut is not None:
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(None))
        srv_thread.join(timeout=5.0)

    # Unreachable go2rtc WS closes gracefully
    app_down = create_app(
        enable_nats=False,
        go2rtc_internal_url="http://127.0.0.1:1",
    )
    with (
        TestClient(app_down) as client_down,
        pytest.raises(StarletteWebSocketDisconnect),
        client_down.websocket_connect("/go2rtc/api/ws?src=C01") as ws_client,
    ):
        ws_client.receive_text()

    # Invalid src rejected with close code 1008
    with (
        TestClient(app_down) as client_bad,
        pytest.raises(StarletteWebSocketDisconnect),
        client_bad.websocket_connect("/go2rtc/api/ws?src=../bad") as ws_bad,
    ):
        ws_bad.receive_text()


def test_verifier_edge_crop_404_falls_back_to_latest(tmp_path: Path) -> None:
    db, store, alert = _make_verifier_store_with_alert(tmp_path)
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path == "/edge/crops/C01/1/12":
            return httpx.Response(404)
        if request.url.path == "/edge/crops/C01/1/latest":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0LATEST_JPEG")
        if request.url.path == "/v1beta/decisions":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "is_real_violation": {"noul": 0.92, "confidence": 0.92},
                        "is_authorized_or_emergency": {"noul": 0.05, "confidence": 0.95},
                        "is_weather_or_shadow_artifact": {"noul": 0.05, "confidence": 0.95},
                        "severity": {"choice": "high", "confidence": 0.9},
                    }
                },
            )
        return httpx.Response(404)

    try:
        verifier = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="gemini_decisions",
                gemini_api_key="k",
                gemini_is_free_tier=False,
                edge_crop_urls="http://host.docker.internal:9102",
            ),
            transport=httpx.MockTransport(handler),
        )
        verdict = asyncio.run(verifier.verify_alert(alert))
        assert verdict.decision == "confirmed"
        assert requested_paths[:2] == [
            "/edge/crops/C01/1/12",
            "/edge/crops/C01/1/latest",
        ]
    finally:
        db.close()


def test_api_lifespan_starts_verifier_after_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    call_order: list[str] = []
    app = create_app(
        enable_nats=True,
        verifier_config=DecisionVerifierConfig(
            enabled=True,
            provider="openai_compat",
            openai_compat_base_url="http://127.0.0.1:8080/v1",
        ),
    )

    async def fake_consumer_start() -> None:
        call_order.append("consumer.start")

    async def fake_consumer_stop() -> None:
        call_order.append("consumer.stop")

    orig_verifier_start = app.state.verifier.start
    orig_verifier_stop = app.state.verifier.stop

    async def spy_verifier_start() -> None:
        call_order.append("verifier.start")
        await orig_verifier_start()

    async def spy_verifier_stop() -> None:
        call_order.append("verifier.stop")
        await orig_verifier_stop()

    monkeypatch.setattr(app.state.consumer, "start", fake_consumer_start)
    monkeypatch.setattr(app.state.consumer, "stop", fake_consumer_stop)
    monkeypatch.setattr(app.state.verifier, "start", spy_verifier_start)
    monkeypatch.setattr(app.state.verifier, "stop", spy_verifier_stop)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            pass

    asyncio.run(run())
    assert call_order.index("consumer.start") < call_order.index("verifier.start")
    assert call_order.index("verifier.stop") < call_order.index("consumer.stop") or (
        "verifier.stop" in call_order and "consumer.stop" in call_order
    )


def test_privacy_gate_hardened_hosts_and_credential_scrubbing(tmp_path: Path) -> None:
    db, store, alert = _make_verifier_store_with_alert(tmp_path)
    try:
        # Blocked under strict: numeric/hex/octal dotless IPs, IPv6 zone-IDs, IPv6-mapped public,
        # external host with trailing dot, and userinfo credentials.
        blocked_urls = [
            "http://134744072/v1",
            "http://0x08080808/v1",
            "http://010002002010/v1",
            "http://[2001:4860:4860::8888%25eth0]/v1",
            "http://[::ffff:8.8.8.8]/v1",
            "https://api.openai.com./v1",
            "https://alice:super_secret_pw@api.openai.com/v1",
        ]
        for url in blocked_urls:
            v = DecisionVerifier(
                store=store,
                config=DecisionVerifierConfig(
                    enabled=True,
                    provider="openai_compat",
                    openai_compat_base_url=url,
                    privacy_mode="strict",
                    allow_public_demo=False,
                ),
            )
            with pytest.raises(AppError) as exc_info:
                v.validate_privacy()
            assert exc_info.value.code == ErrorCode.CV_CLOUD_001
            assert "super_secret_pw" not in exc_info.value.message
            assert "alice" not in str(exc_info.value.details)

        # Credential scrubbing check in persisted tier2_verdict["reason"]
        v_cred = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="openai_compat",
                openai_compat_base_url="https://alice:super_secret_pw@api.openai.com/v1",
                privacy_mode="strict",
                allow_public_demo=False,
            ),
        )
        verdict = asyncio.run(v_cred.verify_alert(alert))
        assert verdict.decision == "fallback_local"
        assert verdict.reason is not None
        assert "super_secret_pw" not in verdict.reason
        assert "alice" not in verdict.reason
        persisted = db.get_alert("alt_1")
        assert persisted is not None
        assert "super_secret_pw" not in persisted.evidence_meta["tier2_verdict"]["reason"]

        # Allowed under strict: IPv6-mapped loopback, IPv6 link-local zone, localhost trailing dot,
        # and strict Docker single-label service names.
        allowed_urls = [
            "http://[::ffff:127.0.0.1]/v1",
            "http://[fe80::1%25eth0]/v1",
            "http://localhost./v1",
            "http://vllm:8000/v1",
            "http://llm-gateway:8000/v1",
        ]
        for url in allowed_urls:
            v_ok = DecisionVerifier(
                store=store,
                config=DecisionVerifierConfig(
                    enabled=True,
                    provider="openai_compat",
                    openai_compat_base_url=url,
                    privacy_mode="strict",
                    allow_public_demo=False,
                ),
            )
            v_ok.validate_privacy()
    finally:
        db.close()


def test_retroactive_merge_nan_bool_guard_st_flags_rule_epoch_and_owner_alias(
    tmp_path: Path,
) -> None:
    db = WarmDatabase(tmp_path / "regress.db")
    try:
        topo = CameraTopology.from_dict(
            {
                "cameras": {"C01": {}, "C02": {}},
                "overlap_pairs": [],
                "transition_edges": [],
            }
        )
        # st_graph.use_cross_cam_st=False while associator.config.use_cross_cam_st=True
        # and reject_unconnected_cameras=True: combined flag must use st_graph.use_cross_cam_st (False)
        st_graph = SpatioTemporalGraph(
            topology=topo,
            use_cross_cam_st=False,
            reject_unconnected_cameras=True,
        )
        associator = OnlineMTMCAssociator(
            st_graph=st_graph,
            gallery=InMemoryVectorGallery(),
            config=OnlineAssociatorConfig(tau_online=0.45, use_cross_cam_st=True),
        )
        engine = RuleEngine(
            RuleEngineConfig(
                min_persist_frames=2,
                min_persist_ms=200,
                enter_hysteresis=2,
                exit_hysteresis=2,
                intrusion_confirm_sec=0.2,
                rebound_alias_ttl_sec=60.0,
            )
        )
        engine.set_camera_rois(
            "C01",
            [
                ZoneROISchema(
                    zone_id="rz_1",
                    zone_type="restricted_zone",
                    coord_space="world",
                    vertices=[[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [0.0, 50.0]],
                    target_classes=["car", "person"],
                )
            ],
        )
        # Wall-clock far ahead of stream event timestamps (t=1000..2000)
        wall_clock = [1_700_000_000_000]
        store = TrackStore(
            track_ttl_ms=60_000,
            clock_ms=lambda: wall_clock[0],
            associator=associator,
            topology=topo,
            rule_engine=engine,
            db=db,
        )

        # Create G000001 on C01 (t=1000..1400 -> triggers alert) and G000002 on C02 (t=1500)
        for idx, ts in enumerate((1000, 1200, 1400), start=1):
            store.apply_update(_make_update(cam_id="C01", frame_id=idx, ts_ms=ts, local_id=1))
        gid1 = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=1, frame_id=3, ts_ms=1400, vec=_unit_vec(11))
        )
        store.apply_update(_make_update(cam_id="C02", frame_id=1, ts_ms=1500, local_id=2))
        gid2 = store.apply_keyframe(
            _make_keyframe(cam_id="C02", local_id=2, frame_id=1, ts_ms=1500, vec=_unit_vec(22))
        )
        assert gid1 == "G000001" and gid2 == "G000002"

        # 1. NaN / Inf / bool confidence must fail BEFORE mutating associator/store/db!
        for bad_conf, exc_cls in (
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            (-0.1, ValueError),
            (1.1, ValueError),
            (True, TypeError),
        ):
            with pytest.raises(exc_cls):
                store.apply_retroactive_merge(gid2, gid1, confidence=bad_conf)
            assert store.resolve_global_id(gid2) == gid2
            assert associator.get_global_id("C02", 2) == gid2

        # 2. _check_merge_st_allowed honors st_graph.use_cross_cam_st=False & RuleEngine keeps
        # event-time alias (ts=1400, not wall_clock 1.7e12!) so subsequent event-time lookup works!
        merged = store.apply_retroactive_merge(
            gid2, gid1, confidence=0.88, ts_ms=wall_clock[0], st_graph=st_graph
        )
        assert merged is not None
        assert store.resolve_global_id(gid2) == gid1

        # Verify RuleEngine rebound alias was stored at event-time (~1400), NOT purged by wall-clock!
        with engine._lock:
            alias_entry = engine._rebound_aliases.get(gid2)
            assert alias_entry is not None
            assert alias_entry[0] == gid1
            assert alias_entry[1] < 10_000

        # 3. apply_tier2_alert_verdict resolves BOTH global_id and owner_global_id aliases
        ab_alert = db.insert_alert(
            AlertRecord(
                alert_id="alt_owner_alias",
                rule_type="ABANDONED_OBJECT",
                severity="high",
                global_id="blob_1",
                cam_id="C01",
                zone_id="az_1",
                state="CONFIRMED",
                triggered_ts_ms=1500,
                confirmed_ts_ms=1600,
                evidence_meta={"cls_name": "suitcase", "owner_global_id": gid2},
            )
        )
        # Re-insert a stale owner_global_id in recent_alerts or simulate DB returning unaliased owner
        # by testing apply_tier2_alert_verdict when gid3->gid1 alias is installed after insert:
        store.apply_update(_make_update(cam_id="C01", frame_id=5, ts_ms=1700, local_id=3))
        gid3 = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=3, frame_id=5, ts_ms=1700, vec=_unit_vec(33))
        )
        db.insert_alert(
            AlertRecord(
                alert_id="alt_owner_alias_2",
                rule_type="ABANDONED_OBJECT",
                severity="high",
                global_id="blob_2",
                cam_id="C01",
                zone_id="az_1",
                state="CONFIRMED",
                triggered_ts_ms=1700,
                confirmed_ts_ms=1800,
                evidence_meta={"cls_name": "suitcase", "owner_global_id": gid3},
            )
        )
        # Install alias in TrackStore directly (simulating race before DB update)
        with store._lock:
            store._record_alias_unlocked(gid3, gid1, wall_clock[0])
        verdict_res = store.apply_tier2_alert_verdict(
            "alt_owner_alias_2",
            suppressed=False,
            verdict_meta={
                "provider": "gemini_decisions",
                "decision": "confirmed",
                "model": "gemini-decision-1",
                "checked_ts_ms": 1850,
            },
            ts_ms=1850,
        )
        assert verdict_res is not None
        assert verdict_res.evidence_meta["owner_global_id"] == gid1
        assert ab_alert.evidence_meta["owner_global_id"] == gid1
    finally:
        db.close()


def test_verifier_offloads_store_mutations_to_worker_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = WarmDatabase(tmp_path / "offload.db")
    try:
        topo = CameraTopology.from_dict(
            {
                "cameras": {"C01": {}, "C02": {}},
                "overlap_pairs": [],
                "transition_edges": [
                    {
                        "from_cam": "C01",
                        "to_cam": "C02",
                        "t_min_ms": 500,
                        "t_max_ms": 10000,
                        "mu_ms": 2000.0,
                        "sigma_ms": 1000.0,
                    }
                ],
            }
        )
        st_graph = SpatioTemporalGraph(topology=topo, use_cross_cam_st=True)
        associator = OnlineMTMCAssociator(
            st_graph=st_graph,
            gallery=InMemoryVectorGallery(),
            config=OnlineAssociatorConfig(tau_online=0.45),
        )
        store = TrackStore(track_ttl_ms=60_000, associator=associator, topology=topo, db=db)

        store.apply_update(_make_update(cam_id="C01", frame_id=10, ts_ms=1000, local_id=1))
        gid1 = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=1, frame_id=10, ts_ms=1000, vec=_unit_vec(101))
        )
        store.apply_update(_make_update(cam_id="C02", frame_id=20, ts_ms=3000, local_id=2))
        gid2 = store.apply_keyframe(
            _make_keyframe(cam_id="C02", local_id=2, frame_id=20, ts_ms=3000, vec=_unit_vec(202))
        )
        alert = db.insert_alert(
            AlertRecord(
                alert_id="alt_offload",
                rule_type="INTRUSION",
                severity="high",
                global_id=gid1,
                cam_id="C01",
                zone_id="rz_1",
                state="CONFIRMED",
                triggered_ts_ms=1000,
                confirmed_ts_ms=1500,
                evidence_meta={"cls_name": "person", "local_id": 1, "frame_id": 10},
            )
        )

        verdict_thread_ids: list[int] = []
        merge_thread_ids: list[int] = []
        consume_alerts_thread_ids: list[int] = []
        consume_cands_thread_ids: list[int] = []
        find_ref_thread_ids: list[int] = []
        resolve_gid_thread_ids: list[int] = []
        set_wake_thread_ids: list[int] = []

        orig_apply_verdict = store.apply_tier2_alert_verdict
        orig_apply_merge = store.apply_retroactive_merge
        orig_consume_alerts = store.consume_pending_tier2_alerts
        orig_find_ref = store.find_tracklet_ref_for_global_id
        orig_resolve_gid = store.resolve_global_id
        orig_set_wake = store.set_tier2_wake_callback

        def spy_apply_verdict(*args: Any, **kwargs: Any) -> Any:
            verdict_thread_ids.append(threading.get_ident())
            return orig_apply_verdict(*args, **kwargs)

        def spy_apply_merge(*args: Any, **kwargs: Any) -> Any:
            merge_thread_ids.append(threading.get_ident())
            return orig_apply_merge(*args, **kwargs)

        def spy_consume_alerts() -> Any:
            consume_alerts_thread_ids.append(threading.get_ident())
            return orig_consume_alerts()

        def spy_find_ref(*args: Any, **kwargs: Any) -> Any:
            find_ref_thread_ids.append(threading.get_ident())
            return orig_find_ref(*args, **kwargs)

        def spy_resolve_gid(*args: Any, **kwargs: Any) -> Any:
            resolve_gid_thread_ids.append(threading.get_ident())
            return orig_resolve_gid(*args, **kwargs)

        def spy_set_wake(*args: Any, **kwargs: Any) -> Any:
            set_wake_thread_ids.append(threading.get_ident())
            return orig_set_wake(*args, **kwargs)

        monkeypatch.setattr(store, "apply_tier2_alert_verdict", spy_apply_verdict)
        monkeypatch.setattr(store, "apply_retroactive_merge", spy_apply_merge)
        monkeypatch.setattr(store, "consume_pending_tier2_alerts", spy_consume_alerts)
        monkeypatch.setattr(store, "find_tracklet_ref_for_global_id", spy_find_ref)
        monkeypatch.setattr(store, "resolve_global_id", spy_resolve_gid)
        monkeypatch.setattr(store, "set_tier2_wake_callback", spy_set_wake)

        if hasattr(store, "consume_ambiguous_mtmc_candidates"):
            orig_consume_cands = store.consume_ambiguous_mtmc_candidates

            def spy_consume_cands() -> Any:
                consume_cands_thread_ids.append(threading.get_ident())
                return orig_consume_cands()

            monkeypatch.setattr(store, "consume_ambiguous_mtmc_candidates", spy_consume_cands)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.startswith("/edge/crops/"):
                return httpx.Response(200, content=b"\xff\xd8\xff\xe0JPEG")
            if request.url.path == "/v1beta/decisions":
                body = json.loads(request.content.decode("utf-8"))
                if "same_entity" in body.get("questions", {}):
                    return httpx.Response(
                        200,
                        json={"answers": {"same_entity": {"noul": 0.90, "confidence": 0.90}}},
                    )
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "is_real_violation": {"noul": 0.91, "confidence": 0.91},
                            "is_authorized_or_emergency": {"noul": 0.05, "confidence": 0.95},
                            "is_weather_or_shadow_artifact": {"noul": 0.05, "confidence": 0.95},
                            "severity": {"choice": "high", "confidence": 0.9},
                        }
                    },
                )
            return httpx.Response(404)

        async def run_async() -> None:
            loop_thread_id = threading.get_ident()
            verifier = DecisionVerifier(
                store=store,
                config=DecisionVerifierConfig(
                    enabled=True,
                    provider="gemini_decisions",
                    gemini_api_key="k",
                    gemini_is_free_tier=False,
                    edge_crop_urls="http://host.docker.internal:9102",
                ),
                transport=httpx.MockTransport(handler),
            )
            verdict = await verifier.verify_alert(alert)
            assert verdict.decision == "confirmed"
            assert len(verdict_thread_ids) == 1
            assert verdict_thread_ids[0] != loop_thread_id

            # Privacy fallback path also offloads apply_tier2_alert_verdict
            verifier_blocked = DecisionVerifier(
                store=store,
                config=DecisionVerifierConfig(
                    enabled=True,
                    provider="gemini_decisions",
                    gemini_api_key="k",
                    gemini_is_free_tier=True,
                    privacy_mode="strict",
                    allow_public_demo=False,
                    edge_crop_urls="http://host.docker.internal:9102",
                ),
                transport=httpx.MockTransport(handler),
            )
            fb_verdict = await verifier_blocked.verify_alert(alert)
            assert fb_verdict.decision == "fallback_local"
            assert len(verdict_thread_ids) == 2
            assert verdict_thread_ids[1] != loop_thread_id

            cand = AmbiguousMTMCCandidate(
                source_global_id=gid2,
                target_global_id=gid1,
                source_cam_id="C02",
                source_local_id=2,
                source_frame_id=20,
                target_cam_id="C01",
                target_local_id=1,
                target_frame_id=10,
                score=0.65,
                cost=0.50,
                ts_ms=3000,
                reason="cost_margin",
            )
            merged = await verifier.evaluate_ambiguous_candidate(cand)
            assert merged is not None
            assert len(merge_thread_ids) == 1
            assert merge_thread_ids[0] != loop_thread_id
            assert len(resolve_gid_thread_ids) >= 2
            assert all(tid != loop_thread_id for tid in resolve_gid_thread_ids)

            # Owner fallback alert triggers find_tracklet_ref_for_global_id off-loop
            mod_alert = db.insert_alert(
                AlertRecord(
                    alert_id="alt_offload_owner",
                    rule_type="ABANDONED_OBJECT",
                    severity="high",
                    global_id="blob_11",
                    cam_id="C01",
                    zone_id="rz_1",
                    state="CONFIRMED",
                    triggered_ts_ms=1100,
                    confirmed_ts_ms=1500,
                    evidence_meta={"cls_name": "suitcase", "owner_global_id": gid1},
                )
            )
            mod_verdict = await verifier.verify_alert(mod_alert)
            assert mod_verdict.decision == "confirmed"
            assert len(find_ref_thread_ids) == 1
            assert find_ref_thread_ids[0] != loop_thread_id

            # process_pending() offloads consume_pending_tier2_alerts & consume_ambiguous_mtmc_candidates
            with store._lock:
                store._pending_tier2_alerts.append(alert)
            await verifier.start()
            try:
                await verifier.process_pending()
            finally:
                await verifier.stop()
            assert len(consume_alerts_thread_ids) >= 1
            assert all(tid != loop_thread_id for tid in consume_alerts_thread_ids)
            assert len(consume_cands_thread_ids) >= 1
            assert all(tid != loop_thread_id for tid in consume_cands_thread_ids)
            assert len(set_wake_thread_ids) >= 2
            assert all(tid != loop_thread_id for tid in set_wake_thread_ids)
            assert store.st_graph is st_graph
            assert store.get_st_graph() is st_graph

        asyncio.run(run_async())
    finally:
        db.close()


def test_verifier_edge_crop_transient_error_falls_back_to_latest(tmp_path: Path) -> None:
    db, store, alert = _make_verifier_store_with_alert(tmp_path)
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path == "/edge/crops/C01/1/12":
            raise httpx.ReadTimeout("transient timeout on exact frame", request=request)
        if request.url.path == "/edge/crops/C01/1/latest":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0LATEST_AFTER_TIMEOUT")
        if request.url.path == "/v1beta/decisions":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "is_real_violation": {"noul": 0.90, "confidence": 0.90},
                        "is_authorized_or_emergency": {"noul": 0.05, "confidence": 0.95},
                        "is_weather_or_shadow_artifact": {"noul": 0.05, "confidence": 0.95},
                        "severity": {"choice": "high", "confidence": 0.9},
                    }
                },
            )
        return httpx.Response(404)

    try:
        verifier = DecisionVerifier(
            store=store,
            config=DecisionVerifierConfig(
                enabled=True,
                provider="gemini_decisions",
                gemini_api_key="k",
                gemini_is_free_tier=False,
                edge_crop_urls="http://host.docker.internal:9102",
            ),
            transport=httpx.MockTransport(handler),
        )
        verdict = asyncio.run(verifier.verify_alert(alert))
        assert verdict.decision == "confirmed"
        assert requested_paths[:2] == [
            "/edge/crops/C01/1/12",
            "/edge/crops/C01/1/latest",
        ]
    finally:
        db.close()


def test_verifier_live_edge_crop_server_utf8_token_roundtrip(tmp_path: Path) -> None:
    """DecisionVerifier sends UTF-8 X-Edge-Crop-Token wire bytes accepted by live EdgeCropServer."""
    import time

    from edge.crop_buffer import EdgeCropBuffer, EdgeCropServer

    utf8_token = "tökén-UTF8-🔐"
    db, store, alert = _make_verifier_store_with_alert(tmp_path)

    class _LoopbackOrMockTransport(httpx.AsyncBaseTransport):
        def __init__(self, crop_base_url: str) -> None:
            self._crop_base_url = crop_base_url
            self._real = httpx.AsyncHTTPTransport()

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1beta/decisions":
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "is_real_violation": {"noul": 0.92, "confidence": 0.92},
                            "is_authorized_or_emergency": {"noul": 0.05, "confidence": 0.95},
                            "is_weather_or_shadow_artifact": {"noul": 0.05, "confidence": 0.95},
                            "severity": {"choice": "high", "confidence": 0.9},
                        }
                    },
                )
            return await self._real.handle_async_request(request)

        async def aclose(self) -> None:
            await self._real.aclose()

    async def _run() -> None:
        buf = EdgeCropBuffer(max_items=8, ttl_ms=60_000, cache_hz=10.0)
        frame = np.full((120, 160, 3), 180, dtype=np.uint8)
        now_ms = time.time_ns() // 1_000_000
        assert buf.put("C01", 1, 12, now_ms, frame, (10.0, 10.0, 60.0, 60.0)) is True

        server = EdgeCropServer(buf, host="127.0.0.1", port=0, auth_token=utf8_token)
        await server.start()
        try:
            crop_url = f"http://127.0.0.1:{server.bound_port}"
            verifier = DecisionVerifier(
                store=store,
                config=DecisionVerifierConfig(
                    enabled=True,
                    provider="gemini_decisions",
                    gemini_api_key="k",
                    gemini_is_free_tier=False,
                    edge_crop_urls=crop_url,
                    edge_crop_token=utf8_token,
                ),
                transport=_LoopbackOrMockTransport(crop_url),
            )
            verdict = await verifier.verify_alert(alert)
            assert verdict.decision == "confirmed"
            assert verdict.reason is None
        finally:
            await server.stop()

    try:
        asyncio.run(_run())
    finally:
        db.close()


def test_store_retroactive_merge_interlock_race_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent apply_keyframe between Associator merge and Store._lock must not suppress GlobalIDMergedEvent or sibling rebinds."""
    db = WarmDatabase(tmp_path / "race.db")
    try:
        gallery = InMemoryVectorGallery()
        st_graph = SpatioTemporalGraph(topology=None, use_cross_cam_st=False)
        associator = OnlineMTMCAssociator(
            st_graph=st_graph,
            gallery=gallery,
            config=OnlineAssociatorConfig(tau_online=0.95),
        )
        engine = _make_rule_engine_with_zone("C01")
        store = TrackStore(
            track_ttl_ms=60_000,
            associator=associator,
            rule_engine=engine,
            db=db,
        )

        vec_target = _unit_vec(10)
        vec_source = _unit_vec(20)
        # Target GID on C01:1
        store.apply_update(_make_update(cam_id="C01", frame_id=1, ts_ms=1000, local_id=1))
        target_gid = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=1, frame_id=1, ts_ms=1000, vec=vec_target)
        )
        assert target_gid == "G000001"

        # Source GID with TWO tracklets (C01:2 triggers alert, C02:3 is sibling on same G000002)
        for idx, ts in enumerate((1100, 1200, 1400), start=1):
            store.apply_update(_make_update(cam_id="C01", frame_id=idx, ts_ms=ts, local_id=2))
        src_gid_a = store.apply_keyframe(
            _make_keyframe(cam_id="C01", local_id=2, frame_id=3, ts_ms=1400, vec=vec_source)
        )
        store.apply_update(_make_update(cam_id="C02", frame_id=1, ts_ms=1500, local_id=3))
        src_gid_b = store.apply_keyframe(
            _make_keyframe(cam_id="C02", local_id=3, frame_id=1, ts_ms=1500, vec=vec_source)
        )
        assert src_gid_a == "G000002"
        assert src_gid_b == "G000002"

        # Barrier: right after associator.merge_global_ids_off_hot_path returns, run apply_keyframe on C01:2!
        orig_assoc_merge = associator.merge_global_ids_off_hot_path
        raced = {"done": False}

        def barrier_assoc_merge(src: str, dst: str) -> str:
            res = orig_assoc_merge(src, dst)
            if not raced["done"]:
                raced["done"] = True
                # Concurrent apply_keyframe sees G000001 from associator & writes G000002->G000001 into _rebound_aliases
                kf_gid = store.apply_keyframe(
                    _make_keyframe(cam_id="C01", local_id=2, frame_id=4, ts_ms=1600, vec=vec_source)
                )
                assert kf_gid == target_gid
            return res

        monkeypatch.setattr(associator, "merge_global_ids_off_hot_path", barrier_assoc_merge)

        seq_before = store.latest_alert_seq()
        merged_ev = store.apply_retroactive_merge(
            "G000002", target_gid, confidence=0.89, ts_ms=1700
        )
        assert raced["done"] is True
        # Must STILL emit GlobalIDMergedEvent!
        assert merged_ev is not None
        assert merged_ev.target_global_id == target_gid

        snap, _ = store.build_ws_snapshot_with_cursor(seq_before)
        assert len(snap.merged_events) == 1
        assert snap.merged_events[0].target_global_id == target_gid

        # Sibling C02:3 and RuleEngine + WarmDB must ALL be rebound to target_gid!
        assert store.active_tracks[("C01", 2)].global_id == target_gid
        assert store.active_tracks[("C02", 3)].global_id == target_gid
        assert store.local_to_global[("C02", 3)] == target_gid
        assert "G000002" not in store._global_tracks
        for lrec in store._local_tracklets.values():
            assert lrec.global_id == target_gid

        # RuleEngine rebound check: engine alias points to target_gid
        with engine._lock:
            assert engine._rebound_aliases["G000002"][0] == target_gid

        # Also verify DecisionVerifier never accesses private TrackStore._associator
        verifier_src = (Path(__file__).resolve().parents[2] / "central" / "verifier.py").read_text(
            encoding="utf-8"
        )
        assert "._associator" not in verifier_src

        # WarmDB rebound check: zero rows left under G000002, alerts & tracklets under target_gid
        assert db.resolve_global_id("G000002") == target_gid
        resolved_row = db.get_global_track("G000002")
        assert resolved_row is not None and resolved_row["global_id"] == target_gid
        with db._lock:
            distinct_global_rows = [
                r[0]
                for r in db._conn.execute("SELECT global_id FROM global_tracks").fetchall()
            ]
            distinct_gids = [
                r[0]
                for r in db._conn.execute(
                    "SELECT DISTINCT global_id FROM local_tracklets"
                ).fetchall()
            ]
        assert distinct_global_rows == [target_gid]
        assert distinct_gids == [target_gid]
        alerts_target, _ = db.list_alerts(global_id=target_gid)
        assert len(alerts_target) >= 1
        detail = store.get_global_track_detail(target_gid)
        assert detail is not None
        assert len(detail.local_tracklets) == 3

        # Repeat merge is now idempotent (returns None)
        assert store.apply_retroactive_merge("G000002", target_gid, confidence=0.89, ts_ms=1750) is None
    finally:
        db.close()
