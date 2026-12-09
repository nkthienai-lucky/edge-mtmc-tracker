"""Unit tests for M7 Task 3: crop_client, lock-free store seams, mark_closed, and CloudSyncBridge."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import re
from typing import Any

import httpx
import numpy as np
import pytest

from analytics.rules import RuleEngine
from analytics.state_machine import RuleEngineConfig
from central.cloud_sync import CloudSyncBridge, CloudSyncConfig
from central.crop_client import (
    fetch_edge_crop_jpeg,
    is_private_or_local_host,
    parse_edge_crop_urls,
    resolve_alert_crop_ref,
    sanitize_url,
)
from central.db import WarmDatabase
from central.store import TrackStore
from central.verifier import (
    _sanitize_url as verifier_sanitize_url,
)
from central.verifier import (
    fetch_edge_crop_jpeg as verifier_fetch_edge_crop_jpeg,
)
from central.verifier import (
    is_private_or_local_host as verifier_is_private_or_local_host,
)
from central.verifier import (
    parse_edge_crop_urls as verifier_parse_edge_crop_urls,
)
from central.verifier import (
    resolve_alert_crop_ref as verifier_resolve_alert_crop_ref,
)
from common.errors import AppError, ErrorCode
from common.logging import StructuredLogger
from common.schemas import (
    AlertItem,
    TopologyResponse,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletObject,
    TrackletUpdateEvent,
    ZoneROISchema,
)
from tracking.mtmc import ClosedTrackletSummary, OnlineAssociatorConfig, OnlineMTMCAssociator
from tracking.mtmc.gallery import InMemoryVectorGallery
from tracking.mtmc.topology import CameraCalib, CameraTopology, SpatioTemporalGraph
from tracking.reid.embedder import decode_embedding_f16_b64, encode_embedding_f16_b64

_SAMPLE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\x80\xff\xd9"


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec


def _make_topology() -> tuple[CameraTopology, SpatioTemporalGraph]:
    cams = {
        "C01": CameraCalib(
            cam_id="C01",
            homography_3x3=np.eye(3, dtype=np.float64),
            ground_z0=0.0,
        ),
        "C02": CameraCalib(
            cam_id="C02",
            homography_3x3=np.eye(3, dtype=np.float64),
            ground_z0=0.0,
        ),
    }
    topo = CameraTopology(cameras=cams, overlap_pairs=[("C01", "C02")], transition_edges={})
    return topo, SpatioTemporalGraph(topo)


def _make_rule_engine(cam_id: str = "C01") -> RuleEngine:
    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=200,
        enter_hysteresis=2,
        exit_hysteresis=2,
        cooldown_sec=0.1,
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


def _make_update(
    *,
    cam_id: str = "C01",
    frame_id: int,
    ts_ms: int,
    local_id: int = 1,
    world_xy: list[float] | None = None,
    cls_name: str = "car",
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
                conf=0.95,
                bbox_xywh=[10.0, 10.0, 40.0, 40.0],
                foot_xy=pt,
                world_xy=pt,
            )
        ],
    )


def _make_keyframe(
    *,
    cam_id: str = "C01",
    local_id: int = 1,
    frame_id: int = 1,
    ts_ms: int = 1000,
    vec: np.ndarray | None = None,
    cls_name: str = "car",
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
        world_xy=[10.0, 10.0],
        emb_b64=encode_embedding_f16_b64(vec if vec is not None else _unit_vec(7)),
    )


def _assert_store_locks_free(store: TrackStore) -> None:
    assert store._lock.acquire(blocking=False), "Callback ran inside TrackStore._lock!"
    store._lock.release()
    assert store._merge_lock.acquire(blocking=False), "Callback ran inside TrackStore._merge_lock!"
    store._merge_lock.release()
    if store._associator is not None:
        assert store._associator._lock.acquire(blocking=False), (
            "Callback ran inside Associator._lock!"
        )
        store._associator._lock.release()


def _verify_wire_hmac(request: httpx.Request, secret: str) -> None:
    ts_hdr = request.headers.get("X-Edge-Timestamp", "")
    sig_hdr = request.headers.get("X-Edge-Signature", "")
    assert re.fullmatch(r"\d+", ts_hdr), f"Bad X-Edge-Timestamp: {ts_hdr!r}"
    assert sig_hdr.startswith("sha256="), f"Bad X-Edge-Signature: {sig_hdr!r}"
    expected = hmac.new(
        secret.encode("utf-8"),
        f"{ts_hdr}.".encode() + request.content,
        hashlib.sha256,
    ).hexdigest()
    assert hmac.compare_digest(sig_hdr.removeprefix("sha256="), expected)


# ---------------------------------------------------------------------------
# 1. Shared crop_client.py & verifier.py re-exports
# ---------------------------------------------------------------------------


def test_crop_client_exports_and_url_helpers() -> None:
    assert verifier_parse_edge_crop_urls is parse_edge_crop_urls
    assert verifier_sanitize_url is sanitize_url
    assert verifier_is_private_or_local_host is is_private_or_local_host
    assert verifier_fetch_edge_crop_jpeg is fetch_edge_crop_jpeg
    assert verifier_resolve_alert_crop_ref is resolve_alert_crop_ref

    default_url, per_cam = parse_edge_crop_urls(
        "http://edge-default:8081/, C01=http://edge-c01:8082/ "
    )
    assert default_url == "http://edge-default:8081"
    assert per_cam == {"C01": "http://edge-c01:8082"}

    assert sanitize_url("https://user:secret@cloud.example.com:8443/api?x=1#frag") == (
        "https://cloud.example.com:8443/api?x=1"
    )
    assert is_private_or_local_host("http://127.0.0.1:8787") is True
    assert is_private_or_local_host("http://central-mtmc:8000") is True
    assert is_private_or_local_host("http://example.com") is False


def test_crop_client_fetch_utf8_token_redact_and_resolve_ref() -> None:
    seen_urls: list[str] = []
    seen_tokens: list[bytes] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        raw_token = next(
            (v for k, v in request.headers.raw if k.lower() == b"x-edge-crop-token"),
            b"",
        )
        seen_tokens.append(raw_token)
        if "/latest" in request.url.path:
            return httpx.Response(200, content=_SAMPLE_JPEG)
        return httpx.Response(404)

    async def _run() -> None:
        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            data = await fetch_edge_crop_jpeg(
                client,
                "http://127.0.0.1:8081",
                "C01",
                7,
                42,
                edge_crop_token="tökén-UTF8-✓",
                redact=True,
                timeout_sec=1.0,
            )
            assert data == _SAMPLE_JPEG

        assert seen_urls == [
            "http://127.0.0.1:8081/edge/crops/C01/7/42?redact=1",
            "http://127.0.0.1:8081/edge/crops/C01/7/latest?redact=1",
        ]
        assert seen_tokens == ["tökén-UTF8-✓".encode()] * 2

        store = TrackStore()
        store.apply_update(_make_update(cam_id="C01", frame_id=15, ts_ms=1000, local_id=9))
        abandoned_alert = AlertItem(
            alert_id="ab_1",
            rule_type="ABANDONED_OBJECT",
            severity="high",
            global_id="blob_99",
            cam_id="C01",
            zone_id="az_1",
            state="CONFIRMED",
            triggered_ts_ms=1000,
            confirmed_ts_ms=1200,
            evidence_meta={"owner_global_id": "C01:9"},
        )
        ref = await resolve_alert_crop_ref(store, abandoned_alert)
        assert ref == ("C01", 9, 15)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. OnlineMTMCAssociator.mark_closed & ClosedTrackletSummary
# ---------------------------------------------------------------------------


def test_associator_mark_closed_returns_copied_summary_and_respects_expected_uid() -> None:
    _topo, st_graph = _make_topology()
    gallery = InMemoryVectorGallery(embedding_dim=512)
    assoc = OnlineMTMCAssociator(st_graph=st_graph, gallery=gallery)

    v1 = _unit_vec(11) * 3.0  # Unnormalized input should still produce unit summary embedding
    gid1 = assoc.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=1000,
        embedding=v1,
        quality_score=0.91,
        received_ms=1000,
    )
    uid1 = assoc.snapshot_tracklet_summary("C01", 1).tracklet_instance_uid  # type: ignore[union-attr]

    # Invalid end_ts_ms must fail before popping _active_uid or closing inst
    with pytest.raises(ValueError, match="end_ts_ms"):
        assoc.mark_closed("C01", 1, end_ts_ms=-1, expected_uid=uid1)
    assert assoc.get_global_id("C01", 1) == gid1

    # Mismatched expected_uid must NOT close or pop the active tracklet!
    ignored = assoc.mark_closed("C01", 1, end_ts_ms=1500, expected_uid="C01:1#999")
    assert ignored is None
    assert assoc.get_global_id("C01", 1) == gid1

    # Matching expected_uid returns ClosedTrackletSummary with L2-normalized copied embedding
    summary = assoc.mark_closed("C01", 1, end_ts_ms=1600, expected_uid=uid1)
    assert isinstance(summary, ClosedTrackletSummary)
    assert summary.tracklet_instance_uid == uid1
    assert summary.global_id == gid1
    assert summary.cam_id == "C01"
    assert summary.local_id == 1
    assert summary.cls_name == "car"
    assert summary.start_ts_ms == 1000
    assert summary.end_ts_ms == 1600
    assert summary.best_quality_score == pytest.approx(0.91)
    assert summary.pooled_embedding is not None
    assert len(summary.pooled_embedding) == 512
    assert np.linalg.norm(summary.pooled_embedding) == pytest.approx(1.0, abs=1e-4)

    # Evicting from associator & gallery does NOT mutate/zero summary.pooled_embedding
    evicted = assoc.evict_expired_by_received(10_000, 1000)
    assert uid1 in evicted
    assert assoc.gallery_size == 0
    assert np.linalg.norm(summary.pooled_embedding) == pytest.approx(1.0, abs=1e-4)

    # New generation for same (cam_id, local_id) must not be popped by stale uid1
    gid2 = assoc.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=20_000,
        embedding=_unit_vec(22),
        quality_score=0.88,
        received_ms=20_000,
    )
    assert assoc.mark_closed("C01", 1, end_ts_ms=21_000, expected_uid=uid1) is None
    assert assoc.get_global_id("C01", 1) == gid2


# ---------------------------------------------------------------------------
# 3. TrackStore Lock-Free Seams & Quota Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_db", [True, False])
def test_store_cloud_callbacks_lock_free_alert_lifecycle_and_quota_guard(with_db: bool) -> None:
    now_ms = [1000]
    topo, st_graph = _make_topology()
    rule_engine = _make_rule_engine("C01")
    db = WarmDatabase(":memory:") if with_db else None
    assoc = OnlineMTMCAssociator(
        st_graph=st_graph,
        config=OnlineAssociatorConfig(use_cross_cam_st=False),
        clock_ms=lambda: now_ms[0],
    )
    store = TrackStore(
        track_ttl_ms=5000,
        clock_ms=lambda: now_ms[0],
        associator=assoc,
        topology=topo,
        rule_engine=rule_engine,
        db=db,
    )

    alerts_seen: list[AlertItem] = []
    closed_seen: list[dict[str, Any]] = []
    merged_seen: list[dict[str, Any]] = []
    topo_seen: list[TopologyResponse] = []

    def _on_alert(item: AlertItem) -> None:
        _assert_store_locks_free(store)
        alerts_seen.append(item)

    def _on_closed(payload: dict[str, Any]) -> None:
        _assert_store_locks_free(store)
        closed_seen.append(payload)

    def _on_merged(payload: dict[str, Any]) -> None:
        _assert_store_locks_free(store)
        merged_seen.append(payload)

    def _on_topo(resp: TopologyResponse) -> None:
        _assert_store_locks_free(store)
        topo_seen.append(resp)

    store.set_cloud_callbacks(
        on_alert=_on_alert,
        on_track_closed=_on_closed,
        on_track_merged=_on_merged,
        on_topology=_on_topo,
    )

    # Quota Guard: normal per-frame updates outside ROI must NEVER invoke cloud callbacks
    for i in range(1, 6):
        now_ms[0] = 1000 + i * 100
        store.apply_update(
            _make_update(cam_id="C01", frame_id=i, ts_ms=now_ms[0], local_id=1, world_xy=[100.0, 100.0])
        )
    assert alerts_seen == []
    assert closed_seen == []
    assert merged_seen == []
    assert topo_seen == []

    # Keyframe provisional rebind (C01:1 -> G000001) emits on_cloud_track_merged outside locks
    assigned_gid = store.apply_keyframe(
        _make_keyframe(cam_id="C01", local_id=1, frame_id=5, ts_ms=1500, vec=_unit_vec(55))
    )
    assert assigned_gid.startswith("G")
    assert len(merged_seen) == 1
    assert merged_seen[0]["source_global_id"] == "C01:1"
    assert merged_seen[0]["target_global_id"] == assigned_gid
    assert merged_seen[0]["cam_history"] == ["C01"]

    # Trigger CONFIRMED intrusion alert inside zone [0..50, 0..50]
    for f_id, ts in [(6, 2000), (7, 2150), (8, 2350)]:
        now_ms[0] = ts
        store.apply_update(
            _make_update(cam_id="C01", frame_id=f_id, ts_ms=ts, local_id=1, world_xy=[10.0, 10.0])
        )
    assert any(a.state == "CONFIRMED" for a in alerts_seen)
    confirmed_alert = next(a for a in alerts_seen if a.state == "CONFIRMED")

    # Exit zone -> _sync_resolved_alerts_off_lock emits RESOLVED in BOTH DB and db=None modes
    for f_id, ts in [(9, 2500), (10, 2700), (11, 2900)]:
        now_ms[0] = ts
        store.apply_update(
            _make_update(cam_id="C01", frame_id=f_id, ts_ms=ts, local_id=1, world_xy=[100.0, 100.0])
        )
    assert any(a.alert_id == confirmed_alert.alert_id and a.state == "RESOLVED" for a in alerts_seen)

    # Trigger a second alert on local_id=2 for Tier-2 & patch_alert tests
    store.apply_keyframe(
        _make_keyframe(cam_id="C01", local_id=2, frame_id=12, ts_ms=3000, vec=_unit_vec(66))
    )
    for f_id, ts in [(13, 3100), (14, 3250), (15, 3450)]:
        now_ms[0] = ts
        store.apply_update(
            _make_update(cam_id="C01", frame_id=f_id, ts_ms=ts, local_id=2, world_xy=[15.0, 15.0])
        )
    alert2 = [a for a in alerts_seen if a.state == "CONFIRMED"][-1]

    # apply_tier2_alert_verdict (CONFIRMED -> FALSE_POSITIVE)
    verdict_fp = store.apply_tier2_alert_verdict(
        alert2.alert_id,
        suppressed=True,
        verdict_meta={"decision": "suppressed", "noul": 0.1},
        ts_ms=3500,
    )
    assert verdict_fp is not None
    assert verdict_fp.state == "FALSE_POSITIVE"
    assert alerts_seen[-1].alert_id == alert2.alert_id
    assert alerts_seen[-1].state == "FALSE_POSITIVE"

    if db is not None:
        # patch_alert (ACKED) + apply_tier2_alert_verdict preserving ACKED
        patched, _ = store.patch_alert(alert2.alert_id, "ack", note="operator verified", ts_ms=3600)
        assert patched.state == "ACKED"
        assert alerts_seen[-1].state == "ACKED"

        preserved = store.apply_tier2_alert_verdict(
            alert2.alert_id,
            suppressed=True,
            verdict_meta={"decision": "suppressed", "noul": 0.05},
            ts_ms=3700,
        )
        assert preserved is not None
        assert preserved.state == "ACKED"
        assert alerts_seen[-1].state == "ACKED"
        assert "tier2_verdict" in alerts_seen[-1].evidence_meta

        # patch_alert (FALSE_POSITIVE)
        patched_fp, _ = store.patch_alert(alert2.alert_id, "false_positive", note="fp", ts_ms=3750)
        assert patched_fp.state == "FALSE_POSITIVE"
        assert alerts_seen[-1].state == "FALSE_POSITIVE"

    # apply_closed emits on_cloud_track_closed with 512-dim pooled_embedding outside locks
    store.apply_closed(
        TrackletClosedEvent(
            cam_id="C01",
            local_id=1,
            start_ts_ms=1100,
            end_ts_ms=2900,
            total_frames=11,
            keyframes_sent=1,
        )
    )
    assert len(closed_seen) == 1
    assert closed_seen[0]["cam_id"] == "C01"
    assert closed_seen[0]["local_id"] == 1
    assert len(closed_seen[0]["pooled_embedding"]) == 512
    assert np.linalg.norm(closed_seen[0]["pooled_embedding"]) == pytest.approx(1.0, abs=1e-4)

    # evict_expired closes local_id=2 BEFORE evict_expired_by_received and preserves 512-dim embedding
    now_ms[0] = 20_000
    evicted_count = store.evict_expired()
    assert evicted_count == 1
    assert len(closed_seen) == 2
    assert closed_seen[1]["local_id"] == 2
    assert len(closed_seen[1]["pooled_embedding"]) == 512
    assert np.linalg.norm(closed_seen[1]["pooled_embedding"]) == pytest.approx(1.0, abs=1e-4)

    # set_camera_rois emits on_cloud_topology outside locks
    store.set_camera_rois(
        "C01",
        [
            ZoneROISchema(
                zone_id="rz_updated",
                zone_type="restricted_zone",
                coord_space="world",
                vertices=[[1.0, 1.0], [10.0, 1.0], [10.0, 10.0], [1.0, 10.0]],
            )
        ],
    )
    assert len(topo_seen) == 1
    c01_topo = next(c for c in topo_seen[0].cameras if c.cam_id == "C01")
    assert [z.zone_id for z in c01_topo.rois] == ["rz_updated"]

    # apply_retroactive_merge emits on_cloud_track_merged outside BOTH _lock and _merge_lock
    store.apply_update(_make_update(cam_id="C01", frame_id=30, ts_ms=21_000, local_id=10))
    gid_a = store.apply_keyframe(
        _make_keyframe(cam_id="C01", local_id=10, frame_id=30, ts_ms=21_000, vec=_unit_vec(77))
    )
    store.apply_update(_make_update(cam_id="C02", frame_id=31, ts_ms=21_100, local_id=11))
    gid_b = store.apply_keyframe(
        _make_keyframe(cam_id="C02", local_id=11, frame_id=31, ts_ms=21_100, vec=_unit_vec(88))
    )
    merged_before = len(merged_seen)
    merge_ev = store.apply_retroactive_merge(gid_a, gid_b, confidence=0.93, ts_ms=21_200)
    assert merge_ev is not None
    assert len(merged_seen) == merged_before + 1
    assert merged_seen[-1]["source_global_id"] == gid_a
    assert merged_seen[-1]["target_global_id"] == gid_b

    if db is not None:
        db.close()


# ---------------------------------------------------------------------------
# 4. CloudSyncBridge: Disabled, Privacy Gate, HMAC, Retries, Crops, Track-Closed
# ---------------------------------------------------------------------------


def test_cloud_sync_disabled_and_privacy_gate_fail_open() -> None:
    async def _run() -> None:
        # Empty / None URL -> disabled, 0 background tasks spawned
        b_none = CloudSyncBridge(config=CloudSyncConfig(cloud_sync_url=None))
        assert b_none.enabled is False
        await b_none.start()
        assert b_none._worker_task is None
        assert b_none.enqueue_topology(TopologyResponse()) is False
        await b_none.stop()

        b_empty = CloudSyncBridge(config=CloudSyncConfig(cloud_sync_url="   "))
        assert b_empty.enabled is False
        await b_empty.start()
        assert b_empty._worker_task is None
        await b_empty.stop()

        # strict + non-HTTPS external URL -> fail-open + scrubbed CV_CLOUD_001 log
        buf1 = io.StringIO()
        logger1 = StructuredLogger("central.cloud_sync", stream=buf1)
        b_http = CloudSyncBridge(
            config=CloudSyncConfig(
                cloud_sync_url="http://user:supersecret@cloud.example.com/base",
                cloud_sync_secret="edge-secret-1",
                privacy_mode="strict",
            ),
            logger=logger1,
        )
        assert b_http.enabled is False
        with pytest.raises(AppError) as exc_info:
            b_http.validate_privacy()
        assert exc_info.value.code == ErrorCode.CV_CLOUD_001
        await b_http.start()
        assert b_http._worker_task is None
        await b_http.stop()
        log_text = buf1.getvalue()
        assert "CV_CLOUD_001" in log_text
        assert "supersecret" not in log_text

        # strict + empty cloud_sync_secret -> fail-open + CV_CLOUD_001
        buf2 = io.StringIO()
        logger2 = StructuredLogger("central.cloud_sync", stream=buf2)
        b_nosecret = CloudSyncBridge(
            config=CloudSyncConfig(
                cloud_sync_url="https://edge-mtmc-cloud.example.workers.dev",
                cloud_sync_secret="",
                privacy_mode="strict",
            ),
            logger=logger2,
        )
        assert b_nosecret.enabled is False
        with pytest.raises(AppError) as exc_info2:
            b_nosecret.validate_privacy()
        assert exc_info2.value.code == ErrorCode.CV_CLOUD_001
        assert "CV_CLOUD_001" in buf2.getvalue()

        # strict + http://127.0.0.1:8787 + secret -> ALLOWED (local Miniflare)
        b_local = CloudSyncBridge(
            config=CloudSyncConfig(
                cloud_sync_url="http://127.0.0.1:8787",
                cloud_sync_secret="local-dev-secret",
                privacy_mode="strict",
            )
        )
        assert b_local.enabled is True
        b_local.validate_privacy()

    asyncio.run(_run())


def test_cloud_sync_wire_hmac_json_and_binary_crop_redaction_and_ordering() -> None:
    secret = "s3cr3t-hmac-key"
    requests_log: list[tuple[str, str, bytes, dict[str, str]]] = []
    edge_queries: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if request.url.host == "127.0.0.1" and request.url.port == 8081:
            edge_queries.append(url_str)
            raw_tok = next(
                (v.decode("utf-8") for k, v in request.headers.raw if k.lower() == b"x-edge-crop-token"),
                "",
            )
            assert raw_tok == "tökén-UTF8"
            return httpx.Response(200, content=_SAMPLE_JPEG)

        _verify_wire_hmac(request, secret)
        requests_log.append((request.method, request.url.path, request.content, dict(request.headers)))
        if request.url.path.startswith("/api/v1/ingest/evidence/crop/"):
            return httpx.Response(200, json={"evidence_key": "crops/al_1.jpg"})
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        bridge = CloudSyncBridge(
            config=CloudSyncConfig(
                cloud_sync_url="https://edge-mtmc-cloud.example.workers.dev",
                cloud_sync_secret=secret,
                privacy_mode="strict",
                allow_public_demo=False,
                edge_crop_urls="http://127.0.0.1:8081",
                edge_crop_token="tökén-UTF8",
                base_backoff_sec=0.0,
            ),
            transport=httpx.MockTransport(_handler),
            clock_sec=lambda: 1_760_000_000,
            clock_ms=lambda: 1_760_000_000_123,
        )
        await bridge.start()
        try:
            alert = AlertItem(
                alert_id="al:1",
                rule_type="INTRUSION",
                severity="high",
                global_id="G000001",
                cam_id="C01",
                zone_id="rz_1",
                state="CONFIRMED",
                triggered_ts_ms=1000,
                confirmed_ts_ms=1200,
                evidence_meta={"local_id": 4, "frame_id": 99, "cls_name": "person"},
            )
            bridge.enqueue_alert(alert)
            bridge.enqueue_track_closed(
                {
                    "tracklet_uid": "C01:4#1",
                    "global_id": "G000001",
                    "cam_id": "C01",
                    "local_id": 4,
                    "cls_name": "person",
                    "start_ts_ms": 1000,
                    "end_ts_ms": 2000,
                    "best_quality_score": 0.9,
                    "pooled_embedding": (_unit_vec(9) * 2.5).tolist(),
                }
            )
            bridge.enqueue_track_merged(
                {
                    "source_global_id": "C01:4",
                    "target_global_id": "G000001",
                    "confidence": 0.98,
                    "ts_ms": 1500,
                }
            )
            bridge.enqueue_topology(TopologyResponse(cameras=[], overlap_pairs=[], transition_edges=[]))

            assert await bridge.flush(timeout_sec=2.0) is True
            paths = [p for _, p, _, _ in requests_log]
            assert paths[0] == "/api/v1/ingest/alert"
            assert paths[1].startswith("/api/v1/ingest/evidence/crop/")
            assert "/api/v1/ingest/track-closed" in paths
            assert "/api/v1/ingest/track-merged" in paths
            assert "/api/v1/ingest/topology" in paths
            assert bridge.delivered_count == 4
            assert bridge.failed_count == 0
        finally:
            await bridge.stop()

        # Crop fetch had ?redact=1 in strict non-public-demo mode
        assert edge_queries == ["http://127.0.0.1:8081/edge/crops/C01/4/99?redact=1"]

        # Binary JPEG uploaded unmodified
        crop_req = requests_log[1]
        assert crop_req[2] == _SAMPLE_JPEG
        assert crop_req[3].get("x-edge-target-id") == "al:1"

        # track-closed encodes compact emb_f16_b64 (1,368 chars) and omits pooled_embedding
        tc_body = json.loads(
            next(c for _, p, c, _ in requests_log if p == "/api/v1/ingest/track-closed").decode("utf-8")
        )
        assert "pooled_embedding" not in tc_body
        assert isinstance(tc_body["emb_f16_b64"], str)
        assert len(tc_body["emb_f16_b64"]) == 1368
        decoded = decode_embedding_f16_b64(tc_body["emb_f16_b64"], expected_dim=512)
        assert float(decoded @ _unit_vec(9)) > 0.999

    asyncio.run(_run())


def test_cloud_sync_retry_policy_non_retryable_vs_transient_and_crop_resilience() -> None:
    secret = "retry-secret"

    # Case A: 501 CV_CLOUD_R2_DISABLED / 400 / 401 / 413 -> NO retry (1 attempt each)
    for status_code, body in [
        (501, {"error": {"code": "CV_CLOUD_R2_DISABLED", "message": "R2 off"}}),
        (400, {"error": {"code": "CV_API_001", "message": "bad"}}),
        (401, {"error": {"code": "CV_CLOUD_UNAUTHORIZED", "message": "unauth"}}),
        (413, {"error": {"code": "CV_API_001", "message": "too large"}}),
    ]:
        attempts = [0]

        def _non_retry_handler(
            request: httpx.Request,
            sc: int = status_code,
            b: dict[str, Any] = body,
            cnt: list[int] = attempts,
        ) -> httpx.Response:
            cnt[0] += 1
            return httpx.Response(sc, json=b)

        async def _run_non_retry(
            sc: int = status_code,
            cnt: list[int] = attempts,
            handler: Any = _non_retry_handler,
        ) -> None:
            bridge = CloudSyncBridge(
                config=CloudSyncConfig(
                    cloud_sync_url="http://127.0.0.1:8787",
                    cloud_sync_secret=secret,
                    max_retries=3,
                    base_backoff_sec=0.0,
                ),
                transport=httpx.MockTransport(handler),
            )
            await bridge.start()
            try:
                bridge.enqueue_topology(TopologyResponse())
                assert await bridge.flush(timeout_sec=2.0) is True
                assert cnt[0] == 1, f"Status {sc} must not retry, got {cnt[0]} attempts"
                assert bridge.failed_count == 1
            finally:
                await bridge.stop()

        asyncio.run(_run_non_retry())

    # Case B: 501 on crop upload -> 1 crop attempt, r2_enabled=False, subsequent >65_536B crop skipped without POST
    crop_attempts = [0]
    oversized_jpeg = b"\xff\xd8\xff\xe0" + (b"\x01" * 70_000) + b"\xff\xd9"

    def _r2_disabled_crop_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "127.0.0.1" and request.url.port == 8081:
            if "/C01/2/" in request.url.path:
                return httpx.Response(200, content=oversized_jpeg)
            return httpx.Response(200, content=_SAMPLE_JPEG)
        if request.url.path.startswith("/api/v1/ingest/evidence/crop/"):
            crop_attempts[0] += 1
            return httpx.Response(501, json={"error": {"code": "CV_CLOUD_R2_DISABLED"}})
        return httpx.Response(200, json={"ok": True})

    async def _run_crop_501() -> None:
        bridge = CloudSyncBridge(
            config=CloudSyncConfig(
                cloud_sync_url="http://127.0.0.1:8787",
                cloud_sync_secret=secret,
                edge_crop_urls="http://127.0.0.1:8081",
                max_retries=3,
                base_backoff_sec=0.0,
            ),
            transport=httpx.MockTransport(_r2_disabled_crop_handler),
        )
        await bridge.start()
        try:
            bridge.enqueue_alert(
                AlertItem(
                    alert_id="al_r2_off",
                    rule_type="INTRUSION",
                    severity="high",
                    global_id="G1",
                    cam_id="C01",
                    zone_id="z1",
                    state="CONFIRMED",
                    triggered_ts_ms=10,
                    confirmed_ts_ms=20,
                    evidence_meta={"local_id": 1, "frame_id": 2},
                )
            )
            assert await bridge.flush(timeout_sec=2.0) is True
            assert crop_attempts[0] == 1
            assert bridge.delivered_count == 1
            assert bridge.failed_count == 0
            assert bridge.r2_enabled is False

            # Subsequent alert with >65_536B crop must skip crop POST while still delivering alert
            bridge.enqueue_alert(
                AlertItem(
                    alert_id="al_r2_skip_large",
                    rule_type="INTRUSION",
                    severity="high",
                    global_id="G2",
                    cam_id="C01",
                    zone_id="z1",
                    state="CONFIRMED",
                    triggered_ts_ms=30,
                    confirmed_ts_ms=40,
                    evidence_meta={"local_id": 2, "frame_id": 3},
                )
            )
            assert await bridge.flush(timeout_sec=2.0) is True
            assert crop_attempts[0] == 1
            assert bridge.delivered_count == 2
            assert bridge.failed_count == 0
        finally:
            await bridge.stop()

    asyncio.run(_run_crop_501())

    # Case C: 503, 429, ConnectError -> retried up to max_retries (3x)
    for mode in ["503", "429", "network_error"]:
        attempts_t = [0]

        def _transient_handler(
            request: httpx.Request,
            m: str = mode,
            cnt: list[int] = attempts_t,
        ) -> httpx.Response:
            cnt[0] += 1
            if cnt[0] < 3:
                if m == "503":
                    return httpx.Response(503, json={"error": "unavailable"})
                if m == "429":
                    return httpx.Response(429, json={"error": "rate_limit"})
                raise httpx.ConnectError("connection reset", request=request)
            return httpx.Response(200, json={"ok": True})

        async def _run_transient(
            cnt: list[int] = attempts_t,
            handler: Any = _transient_handler,
        ) -> None:
            bridge = CloudSyncBridge(
                config=CloudSyncConfig(
                    cloud_sync_url="http://127.0.0.1:8787",
                    cloud_sync_secret=secret,
                    max_retries=3,
                    base_backoff_sec=0.0,
                ),
                transport=httpx.MockTransport(handler),
            )
            await bridge.start()
            try:
                bridge.enqueue_topology(TopologyResponse())
                assert await bridge.flush(timeout_sec=2.0) is True
                assert cnt[0] == 3
                assert bridge.delivered_count == 1
                assert bridge.failed_count == 0
            finally:
                await bridge.stop()

        asyncio.run(_run_transient())

    # Case D: Edge crop timeout/404 does NOT drop alert or subsequent merge delivery; alert fail does NOT upload crop
    delivered_paths: list[str] = []

    def _edge_404_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "127.0.0.1" and request.url.port == 8081:
            return httpx.Response(404)
        delivered_paths.append(request.url.path)
        if request.url.path == "/api/v1/ingest/alert" and b"al_fail" in request.content:
            return httpx.Response(400, json={"error": "bad"})
        return httpx.Response(200, json={"ok": True})

    async def _run_resilience() -> None:
        bridge = CloudSyncBridge(
            config=CloudSyncConfig(
                cloud_sync_url="http://127.0.0.1:8787",
                cloud_sync_secret=secret,
                edge_crop_urls="http://127.0.0.1:8081",
                max_retries=2,
                base_backoff_sec=0.0,
            ),
            transport=httpx.MockTransport(_edge_404_handler),
        )
        await bridge.start()
        try:
            # 1. Failed alert must NOT trigger crop upload
            bridge.enqueue_alert(
                AlertItem(
                    alert_id="al_fail",
                    rule_type="INTRUSION",
                    severity="high",
                    global_id="G1",
                    cam_id="C01",
                    zone_id="z1",
                    state="CONFIRMED",
                    triggered_ts_ms=10,
                    confirmed_ts_ms=20,
                    evidence_meta={"local_id": 1, "frame_id": 2},
                )
            )
            # 2. Succeeded alert with 404 edge crop still delivers and does not block merge
            bridge.enqueue_alert(
                AlertItem(
                    alert_id="al_ok",
                    rule_type="INTRUSION",
                    severity="high",
                    global_id="G1",
                    cam_id="C01",
                    zone_id="z1",
                    state="CONFIRMED",
                    triggered_ts_ms=10,
                    confirmed_ts_ms=20,
                    evidence_meta={"local_id": 1, "frame_id": 2},
                )
            )
            bridge.enqueue_track_merged(
                {"source_global_id": "C01:1", "target_global_id": "G1", "ts_ms": 30}
            )
            assert await bridge.flush(timeout_sec=2.0) is True
            assert delivered_paths == [
                "/api/v1/ingest/alert",
                "/api/v1/ingest/alert",
                "/api/v1/ingest/track-merged",
            ]
            assert bridge.delivered_count == 2
            assert bridge.failed_count == 1
        finally:
            await bridge.stop()

    asyncio.run(_run_resilience())


def test_cloud_sync_queue_overflow_and_worker_exception_resilience() -> None:
    delivered: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        delivered.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        buf = io.StringIO()
        logger = StructuredLogger("central.cloud_sync", stream=buf)
        bridge = CloudSyncBridge(
            config=CloudSyncConfig(
                cloud_sync_url="http://127.0.0.1:8787",
                cloud_sync_secret="secret-overflow",
                queue_maxsize=2,
                base_backoff_sec=0.0,
            ),
            transport=httpx.MockTransport(_handler),
            logger=logger,
        )

        # Bounded queue overflow before start() increments dropped_count cleanly
        assert bridge.enqueue_topology(TopologyResponse()) is True
        assert bridge.enqueue_topology(TopologyResponse()) is True
        assert bridge.enqueue_topology(TopologyResponse()) is False
        assert bridge.dropped_count == 1

        # Inject unexpected exception on first dispatched item; worker must NOT die
        orig_dispatch = bridge._dispatch_item
        calls = [0]

        async def _flaky_dispatch(item: Any) -> None:
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("boom in item 1")
            await orig_dispatch(item)

        bridge._dispatch_item = _flaky_dispatch  # type: ignore[method-assign]
        await bridge.start()
        try:
            assert await bridge.flush(timeout_sec=2.0) is True
            assert bridge.failed_count == 1
            assert bridge.delivered_count == 1
            assert bridge._worker_task is not None and not bridge._worker_task.done()

            # Enqueue another item after recovery to prove worker loop is still alive
            assert bridge.enqueue_track_merged(
                {"source_global_id": "G1", "target_global_id": "G2", "ts_ms": 100}
            ) is True
            assert await bridge.flush(timeout_sec=2.0) is True
            assert bridge.delivered_count == 2
            assert delivered == [
                "/api/v1/ingest/topology",
                "/api/v1/ingest/track-merged",
            ]
        finally:
            await bridge.stop()

        assert "CV_CLOUD_001" in buf.getvalue()

    asyncio.run(_run())
