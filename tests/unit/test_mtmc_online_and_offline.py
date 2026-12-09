"""Unit tests for VectorGallery (InMemory & Qdrant), OnlineMTMCAssociator, and OfflineMTMCAssociator."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from common.errors import AppError, ErrorCode
from common.logging import get_logger
from tracking.mtmc import (
    CameraTopology,
    GalleryEntry,
    InMemoryVectorGallery,
    OfflineAssociatorConfig,
    OfflineMTMCAssociator,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
    QdrantVectorGallery,
    QualityWeightedPooler,
    SpatioTemporalGraph,
    TrackletSummary,
)


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _make_topology() -> CameraTopology:
    eye3 = np.eye(3, dtype=float).tolist()
    return CameraTopology.from_dict(
        {
            "cameras": {
                "C01": {"homography_3x3": eye3},
                "C02": {"homography_3x3": eye3},
                "C03": {"homography_3x3": eye3},
                "C04": {"homography_3x3": eye3},
            },
            "overlap_pairs": [],
            "transition_edges": [
                {
                    "from_cam": "C01",
                    "to_cam": "C02",
                    "t_min_ms": 1000,
                    "t_max_ms": 10_000,
                    "mu_ms": 4000.0,
                    "sigma_ms": 2000.0,
                },
                {
                    "from_cam": "C02",
                    "to_cam": "C03",
                    "t_min_ms": 1000,
                    "t_max_ms": 10_000,
                    "mu_ms": 4000.0,
                    "sigma_ms": 2000.0,
                },
            ],
        }
    )


def _make_entry(
    *,
    uid: str,
    global_id: str,
    cam_id: str,
    local_id: int,
    emb: np.ndarray,
    cls_name: str = "car",
    start_ts_ms: int = 0,
    end_ts_ms: int = 1000,
    received_ms: int = 1_790_000_000_000,
    best_quality: float = 0.85,
    is_occluded: bool = False,
) -> GalleryEntry:
    return GalleryEntry(
        tracklet_instance_uid=uid,
        tracklet_key=f"{cam_id}:{local_id}",
        global_id=global_id,
        cam_id=cam_id,
        local_id=local_id,
        cls_name=cls_name,
        start_ts_ms=start_ts_ms,
        end_ts_ms=end_ts_ms,
        received_ms=received_ms,
        best_quality=best_quality,
        is_occluded=is_occluded,
        embedding=emb,
    )


def test_in_memory_gallery_upsert_search_filters_and_delete() -> None:
    gallery = InMemoryVectorGallery(embedding_dim=512)
    assert gallery.is_healthy is True
    assert gallery.size() == 0

    v1 = _unit_vec(1)
    v2 = _unit_vec(2)
    v3 = _unit_vec(3)

    gallery.upsert(
        _make_entry(
            uid="C01:1#1",
            global_id="G000001",
            cam_id="C01",
            local_id=1,
            emb=v1,
            cls_name="car",
            start_ts_ms=100,
            end_ts_ms=1000,
        )
    )
    gallery.upsert(
        _make_entry(
            uid="C02:2#1",
            global_id="G000002",
            cam_id="C02",
            local_id=2,
            emb=v2,
            cls_name="truck",
            start_ts_ms=2000,
            end_ts_ms=3000,
        )
    )
    gallery.upsert(
        _make_entry(
            uid="C01:3#1",
            global_id="G000003",
            cam_id="C01",
            local_id=3,
            emb=v3,
            cls_name="person",
            start_ts_ms=500,
            end_ts_ms=1500,
        )
    )
    assert gallery.size() == 3

    # Filter by cam_ids and cls_names
    hits = gallery.search(v1, top_k=5, cam_ids=["C01"], cls_names=["car", "truck"])
    assert [h.tracklet_instance_uid for h in hits] == ["C01:1#1"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    # Empty cam_ids list must return no results (not unfiltered)
    assert gallery.search(v1, top_k=5, cam_ids=[]) == []

    # Filter by time range [since_ms, until_ms]
    hits_time = gallery.search(v2, top_k=5, since_ms=2500, until_ms=3500)
    assert [h.tracklet_instance_uid for h in hits_time] == ["C02:2#1"]

    # Exclude specific instance UIDs
    hits_excl = gallery.search(v1, top_k=5, exclude_instance_uids={"C01:1#1"})
    assert all(h.tracklet_instance_uid != "C01:1#1" for h in hits_excl)

    # Bad embedding raises CV_MTMC_001
    with pytest.raises(AppError) as exc_info:
        gallery.upsert(
            _make_entry(
                uid="C01:9#1",
                global_id="G000009",
                cam_id="C01",
                local_id=9,
                emb=np.zeros(512, dtype=np.float32),
            )
        )
    assert exc_info.value.code == ErrorCode.CV_MTMC_001

    gallery.delete_by_instance_uids(["C01:1#1"])
    assert gallery.size() == 2
    gallery.clear()
    assert gallery.size() == 0


def test_qdrant_gallery_cv_mtmc_002_falls_back_to_shadow_and_reconciles() -> None:
    from qdrant_client.http.exceptions import UnexpectedResponse

    log_buf = io.StringIO()
    logger = get_logger("central-test", stream=log_buf)

    mock_client = MagicMock()
    mock_client.collection_exists.return_value = False

    gallery = QdrantVectorGallery(
        collection_name="test_mtmc_tracklets",
        embedding_dim=512,
        timeout=1.0,
        logger=logger,
        client=mock_client,
    )
    assert gallery.connect() is True
    assert gallery.is_healthy is True
    mock_client.create_collection.assert_called_once()
    # 6 required payload indexes: cam_id, cls_name, end_ts_ms, received_ms, global_id, tracklet_instance_uid
    indexed_fields = {
        call.kwargs["field_name"] for call in mock_client.create_payload_index.call_args_list
    }
    assert indexed_fields == {
        "cam_id",
        "cls_name",
        "end_ts_ms",
        "received_ms",
        "global_id",
        "tracklet_instance_uid",
    }

    v1 = _unit_vec(10)
    v2 = _unit_vec(20)
    e1 = _make_entry(
        uid="C01:1#1", global_id="G000001", cam_id="C01", local_id=1, emb=v1
    )
    e2 = _make_entry(
        uid="C02:2#1", global_id="G000002", cam_id="C02", local_id=2, emb=v2
    )

    # Initial healthy upsert (default upsert_wait=False)
    gallery.upsert(e1)
    assert gallery.size() == 1
    mock_client.upsert.assert_called_once()
    assert mock_client.upsert.call_args.kwargs["wait"] is False

    # Simulate Qdrant outage with UnexpectedResponse on upsert
    mock_client.upsert.side_effect = UnexpectedResponse(
        status_code=503,
        reason_phrase="Service Unavailable",
        content=b"down",
        headers={},
    )
    gallery.upsert(e2)
    assert gallery.is_healthy is False
    assert gallery.size() == 2

    # Delete e1 while Qdrant is down -> shadow deletes e1, queued as stale prune
    gallery.delete_by_instance_uids(["C01:1#1"])
    assert gallery.size() == 1

    # Search while unhealthy seamlessly falls back to InMemory shadow
    hits = gallery.search(v2, top_k=5)
    assert [h.tracklet_instance_uid for h in hits] == ["C02:2#1"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    # Verify CV_MTMC_002 logged
    log_records = [json.loads(line) for line in log_buf.getvalue().splitlines() if line.strip()]
    assert any(rec["error_code"] == ErrorCode.CV_MTMC_002.value for rec in log_records)

    # Partial recovery failure: delete succeeds, upsert fails -> must stay unhealthy!
    mock_client.collection_exists.return_value = True
    mock_client.delete.side_effect = None
    mock_client.upsert.side_effect = ConnectionError("still down")
    assert gallery.reconcile_from_shadow() is False
    assert gallery.is_healthy is False

    # Full recovery: reconcile prunes stale e1 and restores active e2, then sets is_healthy=True
    mock_client.upsert.reset_mock()
    mock_client.delete.reset_mock()
    mock_client.upsert.side_effect = None
    assert gallery.reconcile_from_shadow() is True
    assert gallery.is_healthy is True

    # Verify stale UID e1 was deleted and active e2 was restored
    mock_client.delete.assert_called_once()
    mock_client.upsert.assert_called_once()
    restored_points = mock_client.upsert.call_args.kwargs["points"]
    assert len(restored_points) == 1
    assert restored_points[0].payload["tracklet_instance_uid"] == "C02:2#1"

    # Healthy search uses Qdrant query_points
    mock_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                score=0.99,
                payload={
                    "tracklet_instance_uid": "C02:2#1",
                    "tracklet_key": "C02:2",
                    "global_id": "G000002",
                    "cam_id": "C02",
                    "local_id": 2,
                    "cls_name": "car",
                    "start_ts_ms": 0,
                    "end_ts_ms": 1000,
                    "received_ms": 1_790_000_000_000,
                    "best_quality": 0.85,
                    "is_occluded": False,
                },
            )
        ]
    )
    q_hits = gallery.search(v2, top_k=5)
    assert [h.tracklet_instance_uid for h in q_hits] == ["C02:2#1"]
    mock_client.query_points.assert_called_once()


def test_qdrant_gallery_upsert_wait_and_ddl_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import qdrant_client

    v1 = _unit_vec(11)
    entry = _make_entry(uid="C01:1#1", global_id="G000001", cam_id="C01", local_id=1, emb=v1)

    # 1) Explicit upsert_wait=True passes wait=True while default passes wait=False
    mock_default = MagicMock()
    mock_default.collection_exists.return_value = True
    g_default = QdrantVectorGallery(collection_name="test_wait_false", client=mock_default)
    g_default.upsert(entry)
    assert mock_default.upsert.call_args.kwargs["wait"] is False

    mock_wait = MagicMock()
    mock_wait.collection_exists.return_value = True
    g_wait = QdrantVectorGallery(
        collection_name="test_wait_true", client=mock_wait, upsert_wait=True
    )
    g_wait.upsert(entry)
    assert mock_wait.upsert.call_args.kwargs["wait"] is True

    # 2) ddl_timeout validation
    with pytest.raises(ValueError):
        QdrantVectorGallery(ddl_timeout=0.0)
    with pytest.raises(TypeError):
        QdrantVectorGallery(ddl_timeout=True)  # type: ignore[arg-type]

    # 3) Cold DDL uses temporary client with ddl_timeout=15.0 and closes it,
    #    while runtime client keeps timeout=1.0 for upsert/search.
    created_clients: list[tuple[dict[str, object], MagicMock]] = []

    def _fake_qdrant_client(**kwargs: object) -> MagicMock:
        cli = MagicMock()
        cli.collection_exists.return_value = False
        created_clients.append((dict(kwargs), cli))
        return cli

    monkeypatch.setattr(qdrant_client, "QdrantClient", _fake_qdrant_client)

    g_live = QdrantVectorGallery(
        url="http://127.0.0.1:6333",
        collection_name="test_ddl_timeout",
        timeout=1.0,
        ddl_timeout=15.0,
        auto_connect=True,
    )
    assert g_live.is_healthy is True
    assert len(created_clients) == 2

    runtime_kwargs, runtime_cli = created_clients[0]
    ddl_kwargs, ddl_cli = created_clients[1]
    assert runtime_kwargs["timeout"] == pytest.approx(1.0)
    assert ddl_kwargs["timeout"] == pytest.approx(15.0)
    ddl_cli.create_collection.assert_called_once()
    assert ddl_cli.create_payload_index.call_count == 6
    ddl_cli.close.assert_called_once()
    runtime_cli.create_collection.assert_not_called()

    g_live.upsert(entry)
    runtime_cli.upsert.assert_called_once()
    assert runtime_cli.upsert.call_args.kwargs["wait"] is False


def test_online_associator_merges_valid_cross_cam_and_isolates_local_id_reuse() -> None:
    topo = _make_topology()
    st_graph = SpatioTemporalGraph(topo)
    gallery = InMemoryVectorGallery()
    associator = OnlineMTMCAssociator(
        st_graph=st_graph,
        pooler=QualityWeightedPooler(),
        gallery=gallery,
        config=OnlineAssociatorConfig(tau_online=0.45, alpha_st=0.25),
    )

    v_car_a = _unit_vec(101)
    v_car_b = _unit_vec(202)

    # Observe light state updates before keyframe (does not touch gallery)
    associator.observe_tracklet_state("C01", 1, 2, "car", 0, (1.0, 2.0), False, received_ms=1000)
    assert associator.gallery_size == 0

    gid_1 = associator.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        cls_id=2,
        ts_ms=500,
        embedding=v_car_a,
        quality_score=0.9,
        world_xy=(1.5, 2.0),
        received_ms=1500,
    )
    assert gid_1 == "G000001"
    assert associator.gallery_size == 1
    assert associator.get_global_id("C01", 1) == "G000001"
    snap_1 = associator.snapshot_tracklet_summary("C01", 1)
    assert snap_1 is not None
    assert snap_1.tracklet_instance_uid == "C01:1#1"

    # Close C01:1 at ts=1000
    associator.mark_closed("C01", 1, end_ts_ms=1000)
    assert associator.get_global_id("C01", 1) is None

    # Matching car appears on C02 at ts=4000 (dt=3000 in [1000, 10000]) -> merges to G000001
    gid_2 = associator.process_keyframe(
        cam_id="C02",
        local_id=5,
        cls_name="car",
        cls_id=2,
        ts_ms=4000,
        embedding=v_car_a,
        quality_score=0.88,
        received_ms=5000,
    )
    assert gid_2 == "G000001"
    assert associator.gallery_size == 2

    # Brand-new vehicle reuses local_id=1 on C01 at ts=2000 -> isolated instance #2, new G000002
    gid_reuse = associator.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        cls_id=2,
        ts_ms=2000,
        embedding=v_car_b,
        quality_score=0.92,
        received_ms=6000,
    )
    assert gid_reuse == "G000002"
    snap_reuse = associator.snapshot_tracklet_summary("C01", 1)
    assert snap_reuse is not None
    assert snap_reuse.tracklet_instance_uid == "C01:1#2"
    assert associator.gallery_size == 3

    # Searching for v_car_a still returns C01:1#1 untouched!
    hits = associator.search_by_embedding(v_car_a, top_k=5)
    hit_uids = {h.tracklet_instance_uid for h in hits}
    assert "C01:1#1" in hit_uids
    assert "C01:1#2" in hit_uids


def test_online_associator_checks_transitive_cannot_link_across_global_members() -> None:
    topo = _make_topology()
    st_graph = SpatioTemporalGraph(topo)
    gallery = InMemoryVectorGallery()
    associator = OnlineMTMCAssociator(
        st_graph=st_graph,
        pooler=QualityWeightedPooler(),
        gallery=gallery,
        config=OnlineAssociatorConfig(tau_online=0.5, alpha_st=0.2, top_k=1),
    )

    v_same = _unit_vec(303)

    # C01:1 [0, 1000] -> G000001
    gid1 = associator.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=0,
        embedding=v_same,
        quality_score=0.95,
        received_ms=1000,
    )
    associator.mark_closed("C01", 1, end_ts_ms=1000)

    # C02:3 [3000, 6000] -> merges into G000001
    gid2 = associator.process_keyframe(
        cam_id="C02",
        local_id=3,
        cls_name="car",
        ts_ms=3000,
        embedding=v_same,
        quality_score=0.80,
        received_ms=4000,
    )
    associator.observe_tracklet_state("C02", 3, 2, "car", 6000, None, False, received_ms=7000)
    assert gid1 == "G000001" and gid2 == "G000001"

    # With top_k=1 and cam_ids=['C01'], gallery ONLY returns C01:1#1 (not C02:3#1).
    # Even though C01:1->C02:9 transition dt=3500 is valid, transitive check against C02:3#1 blocks merge!
    gid_new = associator.process_keyframe(
        cam_id="C02",
        local_id=9,
        cls_name="car",
        ts_ms=4500,
        embedding=v_same,
        quality_score=0.90,
        received_ms=7500,
    )
    assert gid_new == "G000002"


def test_online_associator_separates_received_and_event_time_eviction() -> None:
    st_graph = SpatioTemporalGraph(_make_topology())
    wall_now = [int(1.79e12)]
    associator = OnlineMTMCAssociator(
        st_graph=st_graph,
        pooler=QualityWeightedPooler(),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(delta_window_ms=120_000),
        clock_ms=lambda: wall_now[0],
    )

    v = _unit_vec(404)
    gid = associator.process_keyframe(
        cam_id="C01",
        local_id=1,
        cls_name="car",
        ts_ms=500,
        embedding=v,
        quality_score=0.9,
    )
    assert gid == "G000001"
    assert associator.gallery_size == 1

    # Received-time eviction with fresh received_ms must NOT evict relative event_ts_ms=500
    evicted_recv = associator.evict_expired_by_received(
        now_received_ms=int(1.79e12),
        ttl_ms=60_000,
    )
    assert evicted_recv == []
    assert associator.gallery_size == 1

    # Event-time eviction at now_event_ts_ms=200_000 (> 500 + 120_000) DOES evict C01:1#1
    evicted_evt = associator.evict_expired_by_event_time(now_event_ts_ms=200_000)
    assert evicted_evt == ["C01:1#1"]
    assert associator.gallery_size == 0
    assert associator.get_global_id("C01", 1) is None

    # Re-ingest and verify received-time eviction does evict once TTL expires
    associator.process_keyframe(
        cam_id="C01",
        local_id=2,
        cls_name="car",
        ts_ms=500,
        embedding=v,
        quality_score=0.9,
        received_ms=int(1.79e12),
    )
    evicted_recv_late = associator.evict_expired_by_received(
        now_received_ms=int(1.79e12) + 60_001,
        ttl_ms=60_000,
    )
    assert evicted_recv_late == ["C01:2#1"]
    assert associator.gallery_size == 0


def test_online_associator_microbatch_hungarian_one_to_one() -> None:
    st_graph = SpatioTemporalGraph(_make_topology())
    associator = OnlineMTMCAssociator(
        st_graph=st_graph,
        pooler=QualityWeightedPooler(),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(tau_online=0.5, alpha_st=0.1),
    )

    v1 = _unit_vec(501)
    v2 = _unit_vec(502)

    g1 = associator.process_keyframe(
        cam_id="C01", local_id=1, cls_name="car", ts_ms=0, embedding=v1, quality_score=0.9
    )
    associator.mark_closed("C01", 1, end_ts_ms=1000)
    g2 = associator.process_keyframe(
        cam_id="C01", local_id=2, cls_name="car", ts_ms=0, embedding=v2, quality_score=0.9
    )
    associator.mark_closed("C01", 2, end_ts_ms=1000)

    # Batch of 2 arriving on C02 matching v2 and v1 respectively
    gids = associator.process_keyframes_batch(
        [
            {
                "cam_id": "C02",
                "local_id": 10,
                "cls_name": "car",
                "ts_ms": 4000,
                "embedding": v2,
                "quality_score": 0.9,
            },
            {
                "cam_id": "C02",
                "local_id": 11,
                "cls_name": "car",
                "ts_ms": 4100,
                "embedding": v1,
                "quality_score": 0.9,
            },
        ]
    )
    assert gids == [g2, g1]


def test_offline_associator_masks_cannot_link_before_rerank_and_guards_nan() -> None:
    topo = _make_topology()
    st_graph = SpatioTemporalGraph(topo)
    assoc = OfflineMTMCAssociator(
        st_graph=st_graph,
        config=OfflineAssociatorConfig(
            use_spatio_temporal=True,
            use_reranking=True,
            rerank_k1=20,  # deliberately > number of unblocked nodes!
            rerank_k2=6,
            rerank_lambda=0.3,
            alpha_st=0.25,
            tau_cluster=0.55,
            m_block=10_000.0,
        ),
    )

    v_same = _unit_vec(701)
    v_other = _unit_vec(702)

    # 2 overlapping tracks in C01 with IDENTICAL embeddings (must be cannot-link!)
    t_c01_a = TrackletSummary(
        tracklet_instance_uid="C01:1#1",
        cam_id="C01",
        local_id=1,
        cls_id=2,
        cls_name="car",
        start_ts_ms=0,
        end_ts_ms=1000,
        pooled_embedding=v_same,
        best_quality=0.9,
    )
    t_c01_b = TrackletSummary(
        tracklet_instance_uid="C01:2#1",
        cam_id="C01",
        local_id=2,
        cls_id=2,
        cls_name="car",
        start_ts_ms=200,
        end_ts_ms=1200,
        pooled_embedding=v_same,
        best_quality=0.9,
    )
    # Valid match in C02 for t_c01_a (dt=3000ms)
    t_c02_match = TrackletSummary(
        tracklet_instance_uid="C02:5#1",
        cam_id="C02",
        local_id=5,
        cls_id=2,
        cls_name="car",
        start_ts_ms=4000,
        end_ts_ms=5000,
        pooled_embedding=v_same,
        best_quality=0.9,
    )
    # Completely isolated node in C04 (no edges in topology -> cannot-link with all others)
    t_c04_isolated = TrackletSummary(
        tracklet_instance_uid="C04:9#1",
        cam_id="C04",
        local_id=9,
        cls_id=2,
        cls_name="car",
        start_ts_ms=2000,
        end_ts_ms=3000,
        pooled_embedding=v_other,
        best_quality=0.9,
    )

    tracklets = [t_c01_a, t_c01_b, t_c02_match, t_c04_isolated]
    mats = assoc.compute_distance_matrices(tracklets)

    # Zero NaN/Inf anywhere
    assert np.isfinite(mats.d_app).all()
    assert np.isfinite(mats.d_jaccard).all()
    assert np.isfinite(mats.p_st).all()
    assert np.isfinite(mats.d_final).all()

    # Exact symmetry and zero diagonal
    assert np.allclose(mats.d_final, mats.d_final.T, atol=1e-12)
    assert np.allclose(np.diag(mats.d_final), 0.0, atol=1e-12)

    # Cannot-link pairs get exact finite M_block = 10_000.0
    assert mats.cannot_link[0, 1] and mats.cannot_link[1, 0]
    assert mats.d_final[0, 1] == pytest.approx(10_000.0)
    assert mats.cannot_link[3, 0] and mats.cannot_link[3, 1] and mats.cannot_link[3, 2]
    assert mats.d_final[3, 0] == pytest.approx(10_000.0)

    # Isolated node (index 3) has only itself in allowed_neighbors -> V_qe[3, 3] == 1.0, finite D_jaccard
    assert mats.d_jaccard[3, 3] == pytest.approx(0.0)
    assert mats.d_jaccard[3, 0] == pytest.approx(1.0)

    # Overlapping C01 tracks must NOT leak into each other's reciprocal/QE encoding:
    # V_qe[0, 1] == 0 and V_qe[1, 0] == 0 (verified indirectly via clustering + 0 violations)
    mapping = assoc.associate(tracklets)
    assert len(mapping) == 4
    # Zero cannot-link violations across resulting clusters
    for i in range(len(tracklets)):
        for j in range(i + 1, len(tracklets)):
            if mats.cannot_link[i, j]:
                assert (
                    mapping[tracklets[i].tracklet_instance_uid]
                    != mapping[tracklets[j].tracklet_instance_uid]
                )
    # Isolated node gets its own unique global_id
    assert mapping["C04:9#1"] not in {
        mapping["C01:1#1"],
        mapping["C01:2#1"],
        mapping["C02:5#1"],
    }


def test_online_associator_config_overrides_cross_cam_st_class_and_relink() -> None:
    topo = _make_topology()
    # SpatioTemporalGraph has cross-cam ST enabled, vehicle_group_compatible=True, allow_same_cam_relink=False
    st_graph = SpatioTemporalGraph(
        topo,
        use_cross_cam_st=True,
        vehicle_group_compatible=True,
        allow_same_cam_relink=False,
        same_cam_max_gap_ms=2000,
    )
    v = _unit_vec(808)

    # 1. OnlineAssociatorConfig(use_cross_cam_st=False) bypasses cross-cam ST (C01 -> unconnected C04)
    #    while STILL blocking same-camera overlapping tracks!
    assoc_no_st = OnlineMTMCAssociator(
        st_graph=st_graph,
        pooler=QualityWeightedPooler(),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(use_cross_cam_st=False, tau_online=0.5),
    )
    gid_c01 = assoc_no_st.process_keyframe(
        cam_id="C01", local_id=1, cls_name="car", ts_ms=0, embedding=v, quality_score=0.9
    )
    gid_c04 = assoc_no_st.process_keyframe(
        cam_id="C04", local_id=2, cls_name="car", ts_ms=50, embedding=v, quality_score=0.9
    )
    assert gid_c04 == gid_c01  # C04 has no edge from C01, allowed because config.use_cross_cam_st=False

    gid_c01_overlap = assoc_no_st.process_keyframe(
        cam_id="C01", local_id=9, cls_name="car", ts_ms=20, embedding=v, quality_score=0.9
    )
    assert gid_c01_overlap != gid_c01  # same-camera overlap must still be blocked

    # 2. OnlineAssociatorConfig(vehicle_group_compatible=False) prevents car <-> truck merge
    assoc_strict_cls = OnlineMTMCAssociator(
        st_graph=st_graph,
        pooler=QualityWeightedPooler(),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(vehicle_group_compatible=False, tau_online=0.5),
    )
    gid_car = assoc_strict_cls.process_keyframe(
        cam_id="C01", local_id=1, cls_name="car", ts_ms=0, embedding=v, quality_score=0.9
    )
    assoc_strict_cls.mark_closed("C01", 1, end_ts_ms=1000)
    gid_truck = assoc_strict_cls.process_keyframe(
        cam_id="C02", local_id=2, cls_name="truck", ts_ms=4000, embedding=v, quality_score=0.9
    )
    assert gid_truck != gid_car

    # 3. OnlineAssociatorConfig(allow_same_cam_relink=True) enables same-camera relink within gap
    assoc_relink = OnlineMTMCAssociator(
        st_graph=st_graph,
        pooler=QualityWeightedPooler(),
        gallery=InMemoryVectorGallery(),
        config=OnlineAssociatorConfig(allow_same_cam_relink=True, tau_online=0.5),
    )
    gid_first = assoc_relink.process_keyframe(
        cam_id="C01", local_id=1, cls_name="car", ts_ms=0, embedding=v, quality_score=0.9
    )
    assoc_relink.mark_closed("C01", 1, end_ts_ms=1000)
    gid_relinked = assoc_relink.process_keyframe(
        cam_id="C01", local_id=2, cls_name="car", ts_ms=2500, embedding=v, quality_score=0.9
    )
    assert gid_relinked == gid_first


def test_mtmc_online_offline_lazy_import_has_no_qdrant_client() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "import tracking.mtmc; "
        "import tracking.mtmc.gallery; "
        "import tracking.mtmc.online_associator; "
        "import tracking.mtmc.offline_associator; "
        "forbidden = {'qdrant_client', 'cv2', 'torch', 'onnxruntime', 'eval', 'edge', 'central', 'ultralytics', 'nats', 'fastapi'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_qdrant_gallery_releases_lock_during_blocking_rpc() -> None:
    """QdrantVectorGallery._lock is not held across blocking upsert or reconcile DDL RPCs."""
    import threading

    upsert_entered = threading.Event()
    upsert_release = threading.Event()
    ddl_entered = threading.Event()
    ddl_release = threading.Event()

    class _BlockingClient:
        def collection_exists(self, collection_name: str) -> bool:
            return False

        def create_collection(self, **kwargs: object) -> None:
            ddl_entered.set()
            assert ddl_release.wait(timeout=3.0)

        def create_payload_index(self, **kwargs: object) -> None:
            return None

        def upsert(self, **kwargs: object) -> None:
            upsert_entered.set()
            assert upsert_release.wait(timeout=3.0)

        def close(self) -> None:
            return None

    client = _BlockingClient()
    gallery = QdrantVectorGallery(
        collection_name="test_nonblocking_lock",
        embedding_dim=4,
        client=client,
    )

    # 1. Slow upsert does not block is_healthy() or size()
    entry = _make_entry(
        uid="C01:1#1",
        global_id="G000001",
        cam_id="C01",
        local_id=1,
        emb=_unit_vec(1, dim=4),
    )
    t_up = threading.Thread(target=gallery.upsert, args=(entry,))
    t_up.start()
    try:
        assert upsert_entered.wait(timeout=2.0)
        done = threading.Event()
        holder: list[tuple[bool, int]] = []

        def _probe() -> None:
            holder.append((gallery.is_healthy, gallery.size()))
            done.set()

        t_probe = threading.Thread(target=_probe)
        t_probe.start()
        assert done.wait(timeout=0.3), "QdrantVectorGallery._lock blocked is_healthy/size during upsert"
        assert holder == [(True, 1)]
    finally:
        upsert_release.set()
        t_up.join(timeout=2.0)

    # 2. Slow reconcile_from_shadow DDL does not block is_healthy() or size()
    t_rec = threading.Thread(target=gallery.reconcile_from_shadow)
    t_rec.start()
    try:
        assert ddl_entered.wait(timeout=2.0)
        done2 = threading.Event()
        holder2: list[tuple[bool, int]] = []

        def _probe2() -> None:
            holder2.append((gallery.is_healthy, gallery.size()))
            done2.set()

        t_probe2 = threading.Thread(target=_probe2)
        t_probe2.start()
        assert done2.wait(timeout=0.3), "QdrantVectorGallery._lock blocked is_healthy/size during reconcile"
        assert holder2[0][1] == 1
    finally:
        ddl_release.set()
        t_rec.join(timeout=2.0)


def test_online_associator_generation_eviction_preserves_active_and_caps_lru() -> None:
    associator = OnlineMTMCAssociator(
        st_graph=SpatioTemporalGraph(topology=None),
        gallery=InMemoryVectorGallery(),
        max_generation_entries=3,
        generation_cooldown_ms=10_000,
    )
    v = _unit_vec(901)
    # Create & evict C01:1 within cooldown -> _generation preserved so reuse gets #2
    associator.process_keyframe(
        cam_id="C01", local_id=1, cls_name="car", ts_ms=100, embedding=v, quality_score=0.9, received_ms=1000
    )
    associator.mark_closed("C01", 1, end_ts_ms=200)
    associator.evict_expired_by_received(now_received_ms=2000, ttl_ms=500)
    assert ("C01", 1) in associator._generation
    associator.process_keyframe(
        cam_id="C01", local_id=1, cls_name="car", ts_ms=300, embedding=v, quality_score=0.9, received_ms=2000
    )
    assert associator.snapshot_tracklet_summary("C01", 1).tracklet_instance_uid == "C01:1#2"  # type: ignore[union-attr]
    associator.mark_closed("C01", 1, end_ts_ms=400)

    # Past generation_cooldown_ms -> evicted
    associator.evict_expired_by_received(now_received_ms=20_000, ttl_ms=500)
    assert ("C01", 1) not in associator._generation

    # Exceed max_generation_entries=3 with expired entries -> bounded <= 3 while active stays
    associator.process_keyframe(
        cam_id="C01", local_id=99, cls_name="car", ts_ms=500, embedding=v, quality_score=0.9, received_ms=25_000
    )
    for lid in range(10, 16):
        associator.process_keyframe(
            cam_id="C01", local_id=lid, cls_name="car", ts_ms=500, embedding=v, quality_score=0.9, received_ms=20_000
        )
        associator.mark_closed("C01", lid, end_ts_ms=600)
    associator.evict_expired_by_received(now_received_ms=25_500, ttl_ms=1000)
    assert ("C01", 99) in associator._generation
    assert len(associator._generation) <= 3
