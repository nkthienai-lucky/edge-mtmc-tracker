"""Unit tests for Task 4: frame_id propagation, MTMC ambiguity detection, and Qdrant rebind."""

from __future__ import annotations

import base64
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from analytics.geometry import ZoneROI
from analytics.rules import RuleEngine
from analytics.state_machine import RuleEngineConfig, RuleObservation
from central.store import TrackStore
from common.schemas import (
    AbandonedCandidateItem,
    TrackletKeyframeEvent,
    TrackletObject,
    TrackletUpdateEvent,
)
from tracking.mtmc.gallery import (
    GalleryEntry,
    InMemoryVectorGallery,
    QdrantVectorGallery,
    point_id_for_uid,
)
from tracking.mtmc.online_associator import (
    AmbiguousMTMCCandidate,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
)
from tracking.mtmc.topology import CameraTopology, SpatioTemporalGraph


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _blend_vec(v1: np.ndarray, v2: np.ndarray, cos_target: float) -> np.ndarray:
    """Construct a unit vector with cosine similarity ~= cos_target to unit vector v1."""
    # Gram-Schmidt orthogonal component
    proj = float(np.dot(v2, v1))
    ortho = v2 - proj * v1
    ortho = ortho / np.linalg.norm(ortho)
    sin_target = float(np.sqrt(max(0.0, 1.0 - cos_target * cos_target)))
    out = (cos_target * v1 + sin_target * ortho).astype(np.float32)
    return out / np.linalg.norm(out)


def _encode_emb_b64(vec: np.ndarray) -> str:
    return base64.b64encode(vec.astype(np.float16).tobytes()).decode("ascii")


def _make_topology() -> CameraTopology:
    eye3 = np.eye(3, dtype=float).tolist()
    return CameraTopology.from_dict(
        {
            "cameras": {
                "C01": {"homography_3x3": eye3},
                "C02": {"homography_3x3": eye3},
                "C03": {"homography_3x3": eye3},
            },
            "overlap_pairs": [["C01", "C02"], ["C02", "C03"]],
            "transition_edges": [
                {
                    "from_cam": "C01",
                    "to_cam": "C02",
                    "t_min_ms": 0,
                    "t_max_ms": 30_000,
                    "mu_ms": 2000.0,
                    "sigma_ms": 2000.0,
                },
                {
                    "from_cam": "C01",
                    "to_cam": "C03",
                    "t_min_ms": 0,
                    "t_max_ms": 30_000,
                    "mu_ms": 2000.0,
                    "sigma_ms": 2000.0,
                },
                {
                    "from_cam": "C02",
                    "to_cam": "C03",
                    "t_min_ms": 0,
                    "t_max_ms": 30_000,
                    "mu_ms": 2000.0,
                    "sigma_ms": 2000.0,
                },
            ],
        }
    )


def _make_update(
    *,
    cam_id: str = "C01",
    frame_id: int = 1,
    ts_ms: int = 1000,
    local_id: int = 1,
    cls_name: str = "person",
    foot_xy: list[float] | None = None,
    world_xy: list[float] | None = None,
) -> TrackletUpdateEvent:
    fxy = foot_xy or [10.0, 10.0]
    return TrackletUpdateEvent(
        edge_node_id="edge-test",
        cam_id=cam_id,
        frame_id=frame_id,
        ts_ms=ts_ms,
        fps=25.0,
        coord_space="world" if world_xy is not None else "pixel",
        objects=[
            TrackletObject(
                local_id=local_id,
                cls_id=0 if cls_name == "person" else 2,
                cls_name=cls_name,
                conf=0.9,
                bbox_xywh=[fxy[0] - 5.0, fxy[1] - 20.0, 10.0, 20.0],
                foot_xy=fxy,
                world_xy=world_xy,
                is_occluded=False,
            )
        ],
    )


def _make_keyframe(
    *,
    cam_id: str = "C01",
    frame_id: int = 1,
    ts_ms: int = 1000,
    local_id: int = 1,
    cls_name: str = "car",
    emb: np.ndarray | None = None,
    world_xy: list[float] | None = None,
) -> TrackletKeyframeEvent:
    vec = _unit_vec(1) if emb is None else emb
    return TrackletKeyframeEvent(
        cam_id=cam_id,
        frame_id=frame_id,
        ts_ms=ts_ms,
        local_id=local_id,
        cls_name=cls_name,
        trigger_reason="TRACK_BIRTH",
        quality_score=0.9,
        occlusion_iou=0.0,
        emb_dim=len(vec),
        emb_dtype="float16",
        emb_b64=_encode_emb_b64(vec),
        world_xy=world_xy,
    )


# ---------------------------------------------------------------------------
# 1. CentralTrackRecord.latest_frame_id & RuleObservation -> evidence_meta
# ---------------------------------------------------------------------------


def test_store_latest_frame_id_monotonic_across_update_and_keyframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topology = _make_topology()
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology),
        gallery=InMemoryVectorGallery(embedding_dim=512),
    )
    seen_kf_frames: list[int | None] = []
    orig_process = associator.process_keyframe

    def _spy_process(**kwargs):
        seen_kf_frames.append(kwargs.get("frame_id"))
        return orig_process(**kwargs)

    monkeypatch.setattr(associator, "process_keyframe", _spy_process)
    store = TrackStore(associator=associator, topology=topology)

    store.apply_update(_make_update(cam_id="C01", local_id=1, frame_id=10, ts_ms=1000))
    rec = store.active_tracks[("C01", 1)]
    assert rec.latest_frame_id == 10

    # Newer update advances latest_frame_id
    store.apply_update(_make_update(cam_id="C01", local_id=1, frame_id=15, ts_ms=1500))
    assert store.active_tracks[("C01", 1)].latest_frame_id == 15

    # Out-of-order lower ts_ms update must NOT overwrite latest_frame_id
    store.apply_update(_make_update(cam_id="C01", local_id=1, frame_id=12, ts_ms=1200))
    assert store.active_tracks[("C01", 1)].latest_frame_id == 15

    # Out-of-order keyframe with lower ts_ms must NOT overwrite latest_frame_id,
    # even though frame_id is still forwarded to associator.process_keyframe
    store.apply_keyframe(_make_keyframe(cam_id="C01", local_id=1, frame_id=11, ts_ms=1100))
    assert store.active_tracks[("C01", 1)].latest_frame_id == 15

    # Newer keyframe with ts_ms >= last_seen_ms updates latest_frame_id
    store.apply_keyframe(_make_keyframe(cam_id="C01", local_id=1, frame_id=22, ts_ms=2000))
    assert store.active_tracks[("C01", 1)].latest_frame_id == 22
    assert seen_kf_frames == [11, 22]


def test_rule_observation_frame_id_and_local_id_propagate_and_mod_blob_not_coerced() -> None:
    zone_intrusion = ZoneROI(
        zone_id="z_int",
        zone_type="restricted_zone",
        coord_space="world",
        vertices=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)],
    )
    zone_abandon = ZoneROI(
        zone_id="z_ab",
        zone_type="abandon_zone",
        coord_space="world",
        vertices=[(30.0, 30.0), (50.0, 30.0), (50.0, 50.0), (30.0, 50.0)],
    )
    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=100,
        enter_hysteresis=1,
        intrusion_confirm_sec=0.5,
        abandoned_confirm_sec=0.5,
        abandoned_require_prior_owner=False,
        cameras={"C01": [zone_intrusion, zone_abandon]},
    )
    engine = RuleEngine(cfg)
    store = TrackStore(rule_engine=engine)

    # Trigger intrusion through TrackStore.apply_update so RuleObservation receives frame_id
    for idx, ts in enumerate((1000, 1200, 1800), start=1):
        store.apply_update(
            _make_update(
                cam_id="C01",
                local_id=7,
                frame_id=100 + idx,
                ts_ms=ts,
                cls_name="person",
                world_xy=[10.0, 10.0],
            )
        )

    alerts, total = store.list_alerts(rule_type="INTRUSION")
    assert total == 1
    assert alerts[0].evidence_meta["local_id"] == 7
    assert isinstance(alerts[0].evidence_meta["local_id"], int)
    assert alerts[0].evidence_meta["frame_id"] == 103

    # Trigger abandoned object via DualRateMOD blob_id string
    cand = AbandonedCandidateItem(
        blob_id="blob_static_alpha",
        bbox_xyxy=[39.0, 38.0, 41.0, 40.0],
        centroid_xy=[40.0, 39.0],
        foot_xy=[40.0, 40.0],
        world_xy=[40.0, 40.0],
        coord_space="world",
        area_px=4.0,
    )
    ab_alerts_1 = store.evaluate_abandoned_candidates("C01", 2000, [cand])
    assert ab_alerts_1 == []
    ab_alerts_2 = store.evaluate_abandoned_candidates("C01", 2700, [cand])
    assert len(ab_alerts_2) == 1
    meta = ab_alerts_2[0].evidence_meta
    assert meta["blob_id"] == "blob_static_alpha"
    assert "local_id" not in meta


def test_rule_engine_propagates_frame_id_for_all_observation_rules() -> None:
    parking_zone = ZoneROI(
        zone_id="z_park",
        zone_type="no_parking",
        coord_space="world",
        vertices=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
    )
    fence_zone = ZoneROI(
        zone_id="z_fence",
        zone_type="virtual_fence",
        coord_space="world",
        vertices=[(20.0, 0.0), (20.0, 10.0)],
        params={"direction": "any"},
    )
    loiter_zone = ZoneROI(
        zone_id="z_loiter",
        zone_type="sensitive_zone",
        coord_space="world",
        vertices=[(30.0, 0.0), (40.0, 0.0), (40.0, 10.0), (30.0, 10.0)],
    )
    abandon_zone = ZoneROI(
        zone_id="z_ab_obs",
        zone_type="abandon_zone",
        coord_space="world",
        vertices=[(50.0, 0.0), (60.0, 0.0), (60.0, 10.0), (50.0, 10.0)],
    )
    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=100,
        enter_hysteresis=1,
        parking_confirm_sec=0.5,
        parking_displacement_window_sec=0.5,
        intrusion_confirm_sec=0.5,
        loitering_confirm_sec=0.5,
        abandoned_confirm_sec=0.5,
        abandoned_require_prior_owner=False,
        cameras={"C01": [parking_zone, fence_zone, loiter_zone, abandon_zone]},
    )
    engine = RuleEngine(cfg)

    emitted = []
    # Step 1: initial positions
    emitted.extend(
        engine.process_observations(
            "C01",
            1000,
            [
                RuleObservation("G_car", "C01", 1, "car", 1000, world_xy=(5.0, 5.0), coord_space="world", frame_id=10),
                RuleObservation("G_fence", "C01", 2, "person", 1000, world_xy=(18.0, 5.0), coord_space="world", frame_id=10),
                RuleObservation("G_loit", "C01", 3, "person", 1000, world_xy=(35.0, 5.0), coord_space="world", frame_id=10),
                RuleObservation("G_bag", "C01", 4, "suitcase", 1000, world_xy=(55.0, 5.0), coord_space="world", frame_id=10),
            ],
        )
    )
    # Step 2: cross fence & confirm parking/loitering at frame_id=20 (ts=1800)
    emitted.extend(
        engine.process_observations(
            "C01",
            1800,
            [
                RuleObservation("G_car", "C01", 1, "car", 1800, world_xy=(5.0, 5.0), coord_space="world", frame_id=20),
                RuleObservation("G_fence", "C01", 2, "person", 1800, world_xy=(22.0, 5.0), coord_space="world", frame_id=20),
                RuleObservation("G_loit", "C01", 3, "person", 1800, world_xy=(35.0, 5.0), coord_space="world", frame_id=20),
                RuleObservation("G_bag", "C01", 4, "suitcase", 1800, world_xy=(55.0, 5.0), coord_space="world", frame_id=20),
            ],
        )
    )
    # Step 3: confirm fence & abandoned tracklet at frame_id=30 (ts=2500)
    emitted.extend(
        engine.process_observations(
            "C01",
            2500,
            [
                RuleObservation("G_car", "C01", 1, "car", 2500, world_xy=(5.0, 5.0), coord_space="world", frame_id=30),
                RuleObservation("G_fence", "C01", 2, "person", 2500, world_xy=(22.0, 5.0), coord_space="world", frame_id=30),
                RuleObservation("G_loit", "C01", 3, "person", 2500, world_xy=(35.0, 5.0), coord_space="world", frame_id=30),
                RuleObservation("G_bag", "C01", 4, "suitcase", 2500, world_xy=(55.0, 5.0), coord_space="world", frame_id=30),
            ],
        )
    )
    by_rule = {a.rule_type: a for a in emitted}
    assert set(by_rule) == {"ILLEGAL_PARKING", "INTRUSION", "LOITERING", "ABANDONED_OBJECT"}
    assert by_rule["ILLEGAL_PARKING"].evidence_meta["frame_id"] == 20
    assert by_rule["LOITERING"].evidence_meta["frame_id"] == 20
    assert by_rule["INTRUSION"].evidence_meta["frame_id"] == 30
    assert by_rule["ABANDONED_OBJECT"].evidence_meta["frame_id"] == 30
    for alert in by_rule.values():
        assert isinstance(alert.evidence_meta["local_id"], int)


# ---------------------------------------------------------------------------
# 2. OnlineMTMCAssociator ambiguity detection
# ---------------------------------------------------------------------------


def test_online_associator_config_validation_for_ambiguity_fields() -> None:
    with pytest.raises(ValueError):
        OnlineAssociatorConfig(ambiguous_cost_margin=-0.01)
    with pytest.raises(ValueError):
        OnlineAssociatorConfig(ambiguous_contention_margin=float("nan"))
    with pytest.raises(TypeError):
        OnlineAssociatorConfig(allow_cross_cam_tiebreak="yes")  # type: ignore[arg-type]


def test_online_associator_cost_margin_ambiguity_and_clean_match() -> None:
    topology = _make_topology()
    cfg = OnlineAssociatorConfig(
        tau_online=0.45,
        alpha_st=0.0,
        ambiguous_cost_margin=0.15,
        ambiguous_contention_margin=0.08,
        allow_cross_cam_tiebreak=True,
    )
    assoc = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology),
        gallery=InMemoryVectorGallery(embedding_dim=512),
        config=cfg,
    )

    v1 = _unit_vec(10)
    gid1 = assoc.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=1000,
        embedding=v1,
        quality_score=0.9,
        world_xy=(0.0, 0.0),
        frame_id=101,
    )
    assert assoc.consume_ambiguous_candidates() == []

    # Clean match (cost = 0.0 <= tau_online): emits 0 ambiguous candidates
    gid_clean = assoc.process_keyframe(
        cam_id="C02",
        local_id=2,
        cls_name="car",
        ts_ms=3000,
        embedding=v1,
        quality_score=0.9,
        world_xy=(5.0, 0.0),
        frame_id=202,
    )
    assert gid_clean == gid1
    assert assoc.consume_ambiguous_candidates() == []

    # Already-assigned track update emits 0 ambiguous candidates
    assoc.process_keyframe(
        cam_id="C02",
        local_id=2,
        cls_name="car",
        ts_ms=3500,
        embedding=v1,
        quality_score=0.95,
        world_xy=(6.0, 0.0),
        frame_id=205,
    )
    assert assoc.consume_ambiguous_candidates() == []

    # Cost-margin ambiguous match: cos = 0.48 -> d_app = 0.52 (0.45 < 0.52 <= 0.60)
    v_ambig = _blend_vec(v1, _unit_vec(11), cos_target=0.48)
    gid_new = assoc.process_keyframe(
        cam_id="C03",
        local_id=3,
        cls_name="car",
        ts_ms=5000,
        embedding=v_ambig,
        quality_score=0.9,
        world_xy=(10.0, 0.0),
        frame_id=303,
    )
    assert gid_new != gid1

    cands = assoc.consume_ambiguous_candidates()
    assert len(cands) == 1
    cand = cands[0]
    assert isinstance(cand, AmbiguousMTMCCandidate)
    assert cand.source_global_id == gid_new
    assert cand.target_global_id == gid1
    assert cand.source_cam_id == "C03"
    assert cand.source_local_id == 3
    assert cand.source_frame_id == 303
    assert cand.target_local_id in (1, 2)
    assert cand.target_frame_id in (101, 205)
    assert 0.45 < cand.cost <= 0.60
    assert cand.score == pytest.approx(0.48, abs=0.02)
    assert cand.ts_ms == 5000
    assert cand.all_cand_gids == (gid1,)
    # Drained atomically
    assert assoc.consume_ambiguous_candidates() == []

    # Outside margin (cos = 0.30 -> cost = 0.70 > 0.60): emits 0 candidates
    v_far = _blend_vec(v1, _unit_vec(12), cos_target=0.30)
    assoc.process_keyframe(
        cam_id="C03",
        local_id=4,
        cls_name="car",
        ts_ms=6000,
        embedding=v_far,
        quality_score=0.9,
        world_xy=(12.0, 0.0),
        frame_id=304,
    )
    assert assoc.consume_ambiguous_candidates() == []


def test_online_associator_hungarian_contention_and_cross_cam_toggle() -> None:
    topology = _make_topology()
    cfg = OnlineAssociatorConfig(
        tau_online=0.45,
        alpha_st=0.0,
        ambiguous_cost_margin=0.05,
        ambiguous_contention_margin=0.08,
        allow_cross_cam_tiebreak=True,
    )
    assoc = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology),
        gallery=InMemoryVectorGallery(embedding_dim=512),
        config=cfg,
    )

    v1 = _unit_vec(20)
    gid1 = assoc.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=1000,
        embedding=v1,
        quality_score=0.9,
        world_xy=(0.0, 0.0),
        frame_id=50,
    )

    # Two tracks in C02 compete for gid1: local_id=10 (cost~0.10) vs local_id=11 (cost~0.15)
    v_win = _blend_vec(v1, _unit_vec(21), cos_target=0.90)
    v_run = _blend_vec(v1, _unit_vec(22), cos_target=0.85)
    gids = assoc.process_keyframes_batch(
        [
            {
                "cam_id": "C02",
                "local_id": 10,
                "cls_name": "car",
                "ts_ms": 3000,
                "embedding": v_win,
                "quality_score": 0.9,
                "world_xy": (5.0, 0.0),
                "frame_id": 61,
            },
            {
                "cam_id": "C02",
                "local_id": 11,
                "cls_name": "car",
                "ts_ms": 3000,
                "embedding": v_run,
                "quality_score": 0.9,
                "world_xy": (5.5, 0.0),
                "frame_id": 62,
            },
        ]
    )
    assert gids[0] == gid1
    assert gids[1] != gid1

    cands = assoc.consume_ambiguous_candidates()
    assert len(cands) == 1
    assert cands[0].source_global_id == gids[1]
    assert cands[0].target_global_id == gid1
    assert cands[0].source_local_id == 11
    assert cands[0].source_frame_id == 62
    assert cands[0].target_local_id == 1
    assert cands[0].target_frame_id == 50
    assert cands[0].reason == "hungarian_contention"

    # When allow_cross_cam_tiebreak=False, cross-cam ambiguity is suppressed
    assoc_no_cross = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology),
        gallery=InMemoryVectorGallery(embedding_dim=512),
        config=OnlineAssociatorConfig(
            tau_online=0.45,
            alpha_st=0.0,
            ambiguous_cost_margin=0.15,
            allow_cross_cam_tiebreak=False,
        ),
    )
    assoc_no_cross.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=1000,
        embedding=v1,
        quality_score=0.9,
        world_xy=(0.0, 0.0),
        frame_id=1,
    )
    v_ambig = _blend_vec(v1, _unit_vec(23), cos_target=0.48)
    assoc_no_cross.process_keyframe(
        cam_id="C02",
        local_id=2,
        cls_name="car",
        ts_ms=3000,
        embedding=v_ambig,
        quality_score=0.9,
        world_xy=(5.0, 0.0),
        frame_id=2,
    )
    assert assoc_no_cross.consume_ambiguous_candidates() == []


def test_online_associator_ambiguity_deque_bounded_at_256() -> None:
    topology = _make_topology()
    assoc = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology),
        gallery=InMemoryVectorGallery(embedding_dim=512),
        config=OnlineAssociatorConfig(
            tau_online=0.45,
            alpha_st=0.0,
            ambiguous_cost_margin=0.20,
        ),
    )
    v1 = _unit_vec(30)
    assoc.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=1000,
        embedding=v1,
        quality_score=0.9,
        world_xy=(0.0, 0.0),
        frame_id=1,
    )
    v_ambig = _blend_vec(v1, _unit_vec(31), cos_target=0.48)
    for idx in range(1, 301):
        assoc.process_keyframe(
            cam_id="C02",
            local_id=100 + idx,
            cls_name="car",
            ts_ms=2000 + idx,
            embedding=v_ambig,
            quality_score=0.9,
            world_xy=(2.0, 0.0),
            frame_id=1000 + idx,
        )
    drained = assoc.consume_ambiguous_candidates()
    assert len(drained) == 256
    # Oldest dropped, newest retained
    assert drained[0].source_frame_id == 1000 + 45
    assert drained[-1].source_frame_id == 1300
    assert assoc.consume_ambiguous_candidates() == []


# ---------------------------------------------------------------------------
# 3. QdrantVectorGallery.rebind_global_id & merge_global_ids_off_hot_path
# ---------------------------------------------------------------------------


def test_qdrant_rebind_updates_shadow_first_releases_lock_and_survives_outage() -> None:
    mock_client = MagicMock()
    set_payload_entered = threading.Event()
    release_set_payload = threading.Event()

    def _blocking_set_payload(**_kwargs):
        set_payload_entered.set()
        assert release_set_payload.wait(timeout=2.0)
        return SimpleNamespace(status="completed")

    mock_client.set_payload.side_effect = _blocking_set_payload
    gallery = QdrantVectorGallery(
        collection_name="test_rebind",
        embedding_dim=512,
        client=mock_client,
    )
    v1 = _unit_vec(40)
    entry = GalleryEntry(
        tracklet_instance_uid="C02:2#1",
        global_id="G000002",
        cam_id="C02",
        local_id=2,
        cls_name="car",
        start_ts_ms=1000,
        end_ts_ms=2000,
        embedding=v1,
    )
    gallery.upsert(entry)

    rebound_result: list[int] = []

    def _run_rebind() -> None:
        rebound_result.append(gallery.rebind_global_id("G000002", "G000001", ["C02:2#1"]))

    t = threading.Thread(target=_run_rebind)
    t.start()
    assert set_payload_entered.wait(timeout=1.0)

    # Lock must NOT be held during client.set_payload
    assert gallery.size() == 1
    assert gallery.is_healthy is True
    # Shadow must already reflect target_gid before RPC completes
    shadow_hits = gallery._shadow.search(v1, top_k=5)
    assert len(shadow_hits) == 1
    assert shadow_hits[0].global_id == "G000001"

    release_set_payload.set()
    t.join(timeout=2.0)
    assert rebound_result == [1]
    mock_client.set_payload.assert_called_once_with(
        collection_name="test_rebind",
        payload={"global_id": "G000001"},
        points=[point_id_for_uid("C02:2#1")],
        wait=True,
    )

    # Now simulate Qdrant outage on a second rebind, followed by reconcile_from_shadow()
    v2 = _unit_vec(41)
    entry2 = GalleryEntry(
        tracklet_instance_uid="C03:3#1",
        global_id="G000003",
        cam_id="C03",
        local_id=3,
        cls_name="car",
        start_ts_ms=3000,
        end_ts_ms=4000,
        embedding=v2,
    )
    gallery.upsert(entry2)

    mock_client.set_payload.side_effect = RuntimeError("qdrant unavailable")
    assert gallery.rebind_global_id("G000003", "G000001") == 1
    assert gallery.is_healthy is False

    # Shadow fallback search returns G000001, never G000003
    fallback_hits = gallery.search(v2, top_k=1)
    assert fallback_hits[0].global_id == "G000001"

    # Qdrant comes back -> reconcile_from_shadow() upserts from _shadow (G000001, never G000003)
    upserted_points = []
    mock_client.collection_exists.return_value = True
    mock_client.upsert.side_effect = lambda **kw: upserted_points.extend(kw["points"])
    assert gallery.reconcile_from_shadow() is True
    assert gallery.is_healthy is True
    reconciled_by_uid = {
        pt.payload["tracklet_instance_uid"]: pt.payload["global_id"] for pt in upserted_points
    }
    assert reconciled_by_uid["C02:2#1"] == "G000001"
    assert reconciled_by_uid["C03:3#1"] == "G000001"


def test_associator_merge_global_ids_off_hot_path_prevents_resurrection() -> None:
    topology = _make_topology()
    mock_client = MagicMock()
    gallery = QdrantVectorGallery(
        collection_name="test_assoc_merge",
        embedding_dim=512,
        client=mock_client,
    )
    assoc = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology),
        gallery=gallery,
        config=OnlineAssociatorConfig(tau_online=0.45, alpha_st=0.0),
    )

    v1 = _unit_vec(50)
    v2 = _unit_vec(51)  # orthogonal so initially creates a separate GID
    gid1 = assoc.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=1000,
        embedding=v1,
        quality_score=0.9,
        world_xy=(0.0, 0.0),
        frame_id=10,
    )
    gid2 = assoc.process_keyframe(
        cam_id="C02",
        local_id=2,
        cls_name="car",
        ts_ms=3000,
        embedding=v2,
        quality_score=0.9,
        world_xy=(5.0, 0.0),
        frame_id=20,
    )
    assert gid1 != gid2

    # Verify associator._lock is released BEFORE gallery.rebind_global_id runs
    rebind_entered = threading.Event()
    release_rebind = threading.Event()
    orig_rebind = gallery.rebind_global_id

    def _blocking_rebind(src: str, dst: str, point_uids=None) -> int:
        rebind_entered.set()
        assert release_rebind.wait(timeout=2.0)
        return orig_rebind(src, dst, point_uids)

    gallery.rebind_global_id = _blocking_rebind  # type: ignore[method-assign]
    merge_res: list[int] = []
    t = threading.Thread(target=lambda: merge_res.append(assoc.merge_global_ids_off_hot_path(gid2, gid1)))
    t.start()
    assert rebind_entered.wait(timeout=1.0)

    # Associator hot-path reads must not block during gallery rebind RPC
    assert assoc.get_global_id("C02", 2) == gid1
    release_rebind.set()
    t.join(timeout=2.0)
    assert merge_res == [1]

    # Subsequent keyframe on C02:2 must stay gid1 and never resurrect gid2
    gid2_after = assoc.process_keyframe(
        cam_id="C02",
        local_id=2,
        cls_name="car",
        ts_ms=3500,
        embedding=v2,
        quality_score=0.95,
        world_xy=(6.0, 0.0),
        frame_id=25,
    )
    assert gid2_after == gid1

    # Even if Qdrant search returns stale payload with old gid2, new C03 track resolves to gid1
    mock_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                score=0.98,
                payload={
                    "tracklet_instance_uid": "C02:2#1",
                    "tracklet_key": "C02:2",
                    "global_id": gid2,  # stale Qdrant payload!
                    "cam_id": "C02",
                    "local_id": 2,
                    "cls_name": "car",
                    "start_ts_ms": 3000,
                    "end_ts_ms": 3500,
                    "received_ms": 1,
                    "best_quality": 0.95,
                    "is_occluded": False,
                },
            )
        ]
    )
    gid3 = assoc.process_keyframe(
        cam_id="C03",
        local_id=3,
        cls_name="car",
        ts_ms=5000,
        embedding=v2,
        quality_score=0.9,
        world_xy=(10.0, 0.0),
        frame_id=30,
    )
    assert gid3 == gid1


def test_hungarian_contention_outside_margin_and_same_cam_tiebreak_and_transitive_merge() -> None:
    topology = _make_topology()
    # 1. Hungarian contention outside ambiguous_contention_margin -> 0 candidates
    assoc = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology, same_cam_max_gap_ms=10_000),
        gallery=InMemoryVectorGallery(embedding_dim=512),
        config=OnlineAssociatorConfig(
            tau_online=0.45,
            alpha_st=0.0,
            ambiguous_cost_margin=0.05,
            ambiguous_contention_margin=0.08,
            allow_cross_cam_tiebreak=False,
            allow_same_cam_relink=True,
        ),
    )
    v1 = _unit_vec(60)
    gid1 = assoc.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=1000,
        embedding=v1,
        quality_score=0.9,
        world_xy=(0.0, 0.0),
        frame_id=1,
    )
    v_win = _blend_vec(v1, _unit_vec(61), cos_target=0.95)  # cost ~0.05
    v_far_run = _blend_vec(v1, _unit_vec(62), cos_target=0.65)  # cost ~0.35 (diff 0.30 > 0.08)
    gids_c2 = assoc.process_keyframes_batch(
        [
            {
                "cam_id": "C02",
                "local_id": 10,
                "cls_name": "car",
                "ts_ms": 3000,
                "embedding": v_win,
                "quality_score": 0.9,
                "world_xy": (5.0, 0.0),
                "frame_id": 2,
            },
            {
                "cam_id": "C02",
                "local_id": 11,
                "cls_name": "car",
                "ts_ms": 3000,
                "embedding": v_far_run,
                "quality_score": 0.9,
                "world_xy": (5.5, 0.0),
                "frame_id": 3,
            },
        ]
    )
    assert gids_c2[0] == gid1
    assert assoc.consume_ambiguous_candidates() == []

    # 2. With allow_cross_cam_tiebreak=False, same-cam closed tracklet within cost margin still emits
    v_same = _unit_vec(64)
    gid_same_target = assoc.process_keyframe(
        cam_id="C01",
        local_id=20,
        cls_name="car",
        ts_ms=2000,
        embedding=v_same,
        quality_score=0.9,
        world_xy=(0.5, 0.0),
        frame_id=3,
    )
    assoc.mark_closed("C01", 20, end_ts_ms=2500)
    v_same_ambig = _blend_vec(v_same, _unit_vec(63), cos_target=0.52)  # cost ~0.48 (0.45 < 0.48 <= 0.50)
    gid_same = assoc.process_keyframe(
        cam_id="C01",
        local_id=21,
        cls_name="car",
        ts_ms=4000,
        embedding=v_same_ambig,
        quality_score=0.9,
        world_xy=(1.0, 0.0),
        frame_id=4,
    )
    same_cands = assoc.consume_ambiguous_candidates()
    assert len(same_cands) == 1
    assert same_cands[0].source_global_id == gid_same
    assert same_cands[0].target_global_id == gid_same_target
    assert same_cands[0].source_cam_id == "C01"
    assert same_cands[0].target_cam_id == "C01"

    # 3. Transitive merge G3 -> G2 -> G1 & InMemoryVectorGallery.rebind_global_id
    mem = InMemoryVectorGallery(embedding_dim=512)
    mem.upsert(
        GalleryEntry(
            tracklet_instance_uid="C01:99#1",
            global_id="G_SRC",
            cam_id="C01",
            local_id=99,
            cls_name="car",
            start_ts_ms=1,
            end_ts_ms=2,
            embedding=_unit_vec(70),
        )
    )
    assert mem.rebind_global_id("G_SRC", "G_SRC") == 0
    assert mem.rebind_global_id("G_SRC", "G_DST", ["other_uid"]) == 0
    assert mem.rebind_global_id("G_SRC", "G_DST") == 1
    assert mem.search(_unit_vec(70), top_k=1)[0].global_id == "G_DST"

    assoc_tx = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=topology),
        gallery=InMemoryVectorGallery(embedding_dim=512),
        config=OnlineAssociatorConfig(tau_online=0.45, alpha_st=0.0),
    )
    g_a = assoc_tx.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=1000,
        embedding=_unit_vec(71),
        quality_score=0.9,
        world_xy=(0.0, 0.0),
        frame_id=1,
    )
    g_b = assoc_tx.process_keyframe(
        cam_id="C02",
        local_id=2,
        cls_name="car",
        ts_ms=3000,
        embedding=_unit_vec(72),
        quality_score=0.9,
        world_xy=(5.0, 0.0),
        frame_id=2,
    )
    g_c = assoc_tx.process_keyframe(
        cam_id="C03",
        local_id=3,
        cls_name="car",
        ts_ms=5000,
        embedding=_unit_vec(73),
        quality_score=0.9,
        world_xy=(10.0, 0.0),
        frame_id=3,
    )
    assert assoc_tx.merge_global_ids_off_hot_path(g_c, g_b) == 1
    assert assoc_tx.merge_global_ids_off_hot_path(g_b, g_a) == 2
    assert assoc_tx.merge_global_ids_off_hot_path(g_c, g_a) == 0  # idempotent
    assert assoc_tx.get_global_id("C02", 2) == g_a
    assert assoc_tx.get_global_id("C03", 3) == g_a

