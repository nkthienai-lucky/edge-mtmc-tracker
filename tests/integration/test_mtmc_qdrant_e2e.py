"""Live NATS JetStream + Qdrant end-to-end integration test for Central MTMC."""

from __future__ import annotations

import asyncio
import socket
import time
import uuid
from contextlib import suppress

import httpx
import nats
import numpy as np
import pytest
import uvicorn

from central.api import create_app
from common.schemas import (
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletObject,
    TrackletUpdateEvent,
)
from edge.publisher import EdgeNATSPublisher
from tracking.mtmc import (
    CameraCalib,
    CameraTopology,
    OnlineMTMCAssociator,
    QdrantVectorGallery,
    SpatioTemporalGraph,
    TransitionEdge,
)
from tracking.reid.embedder import encode_embedding_f16_b64


def _is_tcp_reachable(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _bind_ephemeral_socket() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(32)
    port = int(sock.getsockname()[1])
    return sock, port


def _make_unit_embedding(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec


def test_mtmc_nats_qdrant_e2e_association_search_and_latency() -> None:
    if not _is_tcp_reachable("127.0.0.1", 4222) or not _is_tcp_reachable("127.0.0.1", 6333):
        pytest.skip(
            "NATS (:4222) or Qdrant (:6333) not reachable; start with: "
            "docker compose -f ops/docker-compose.yml --profile mtmc up -d nats qdrant"
        )

    suffix = uuid.uuid4().hex[:8]
    collection_name = f"test_mtmc_{suffix}"
    stream_name = f"MTMC_IT_{suffix}"
    subject_prefix = f"mtmc_it_{suffix}"

    topology = CameraTopology(
        cameras={
            "C01": CameraCalib(cam_id="C01"),
            "C02": CameraCalib(cam_id="C02"),
        },
        overlap_pairs=(),
        transition_edges=[
            TransitionEdge(
                from_cam="C01",
                to_cam="C02",
                t_min_ms=2000,
                t_max_ms=10000,
                mu_ms=5000.0,
                sigma_ms=1500.0,
                distance_m=50.0,
            ),
        ],
    )

    # Four orthogonal-ish Re-ID vectors (one per vehicle).
    veh_vecs = {idx: _make_unit_embedding(seed=1000 + idx) for idx in range(1, 5)}

    async def run_e2e() -> None:
        gallery = QdrantVectorGallery(
            url="http://127.0.0.1:6333",
            collection_name=collection_name,
            embedding_dim=512,
            auto_connect=False,
        )
        st_graph = SpatioTemporalGraph(topology=topology)
        associator = OnlineMTMCAssociator(st_graph=st_graph, gallery=gallery)

        app = create_app(
            nats_url="nats://127.0.0.1:4222",
            stream_name=stream_name,
            subject_prefix=subject_prefix,
            track_ttl_ms=60_000,
            cleanup_interval_sec=1.0,
            enable_nats=True,
            associator=associator,
        )
        sock, port = _bind_ephemeral_socket()
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        server_task: asyncio.Task[None] | None = None

        publisher = EdgeNATSPublisher(
            nats_url="nats://127.0.0.1:4222",
            stream_name=stream_name,
            subject_prefix=subject_prefix,
        )

        async def _stop_task(task: asyncio.Task[None]) -> None:
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(task, timeout=5.0)
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, TimeoutError):
                    await asyncio.wait_for(task, timeout=1.0)

        try:
            assert gallery.connect(), "Expected live QdrantVectorGallery connection to be healthy"
            assert gallery.is_healthy
            server_task = asyncio.create_task(server.serve(sockets=[sock]))
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=5.0) as client:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if server.started:
                        resp = await client.get("/health")
                        if resp.status_code == 200 and resp.json()["status"] == "ok":
                            break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("Central server failed to reach healthy /health 200")

                await publisher.connect()
                assert publisher.is_connected

                # 1) C01 sees 4 vehicles: 1..3 (will transition validly to C02) + 4 (ST-violating)
                c01_objs = [
                    TrackletObject(
                        local_id=idx,
                        cls_id=2,
                        cls_name="car",
                        conf=0.95,
                        bbox_xywh=[50.0 * idx, 50.0, 60.0, 40.0],
                        foot_xy=[50.0 * idx + 30.0, 90.0],
                        world_xy=[10.0 * idx, 5.0],
                    )
                    for idx in range(1, 5)
                ]
                publisher.stage_update(
                    TrackletUpdateEvent(
                        cam_id="C01",
                        edge_node_id="edge-c01",
                        frame_id=1,
                        ts_ms=1000,
                        fps=10.0,
                        coord_space="world",
                        objects=c01_objs,
                    )
                )
                for idx in range(1, 5):
                    publisher.queue_keyframe(
                        TrackletKeyframeEvent(
                            cam_id="C01",
                            local_id=idx,
                            cls_name="car",
                            frame_id=1,
                            ts_ms=1000,
                            trigger_reason="TRACK_BIRTH",
                            quality_score=0.9,
                            occlusion_iou=0.0,
                            world_xy=[10.0 * idx, 5.0],
                            emb_b64=encode_embedding_f16_b64(veh_vecs[idx]),
                        )
                    )
                await publisher.flush_updates()

                # Close all 4 tracks on C01 at ts_ms=2000..2500
                c01_end_ts = {1: 2000, 2: 2200, 3: 2500, 4: 2000}
                for idx, end_ts in c01_end_ts.items():
                    publisher.queue_closed(
                        TrackletClosedEvent(
                            cam_id="C01",
                            local_id=idx,
                            start_ts_ms=1000,
                            end_ts_ms=end_ts,
                            total_frames=10,
                            keyframes_sent=1,
                        )
                    )
                await publisher.flush_updates()

                # Wait for all 4 C01 entries to land in Qdrant gallery
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    health = (await client.get("/health")).json()
                    if health["gallery_size"] >= 4:
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("Timed out waiting for C01 keyframes in Qdrant gallery")

                # 2) C02 sees vehicles 101..103 within valid ST window [2000, 10000] ms,
                #    and vehicle 104 at ts_ms=2500 (dt=500ms < t_min=2000ms -> ST violation).
                c02_schedule = {
                    101: (1, 6000),  # dt = 6000 - 2000 = 4000ms (valid)
                    102: (2, 6500),  # dt = 6500 - 2200 = 4300ms (valid)
                    103: (3, 7000),  # dt = 7000 - 2500 = 4500ms (valid)
                    104: (4, 2500),  # dt = 2500 - 2000 = 500ms  (ST-violating!)
                }
                for local_id, (veh_idx, ts_ms) in c02_schedule.items():
                    publisher.stage_update(
                        TrackletUpdateEvent(
                            cam_id="C02",
                            edge_node_id="edge-c02",
                            frame_id=20 + veh_idx,
                            ts_ms=ts_ms,
                            fps=10.0,
                            coord_space="world",
                            objects=[
                                TrackletObject(
                                    local_id=local_id,
                                    cls_id=2,
                                    cls_name="car",
                                    conf=0.94,
                                    bbox_xywh=[40.0 * veh_idx, 60.0, 60.0, 40.0],
                                    foot_xy=[40.0 * veh_idx + 30.0, 100.0],
                                    world_xy=[30.0 + veh_idx, 12.0],
                                )
                            ],
                        )
                    )
                    publisher.queue_keyframe(
                        TrackletKeyframeEvent(
                            cam_id="C02",
                            local_id=local_id,
                            cls_name="car",
                            frame_id=20 + veh_idx,
                            ts_ms=ts_ms,
                            trigger_reason="TRACK_BIRTH",
                            quality_score=0.92,
                            occlusion_iou=0.0,
                            world_xy=[30.0 + veh_idx, 12.0],
                            emb_b64=encode_embedding_f16_b64(veh_vecs[veh_idx]),
                        )
                    )
                    await publisher.flush_updates()

                # Wait for all 8 gallery entries (4 C01 + 4 C02)
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    health_resp = await client.get("/health")
                    assert health_resp.status_code == 200
                    health_body = health_resp.json()
                    if (
                        health_body["gallery_size"] == 8
                        and health_body["active_global_tracks"] == 4
                    ):
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError(
                        f"Timed out waiting for C02 MTMC associations; last /health={health_body}"
                    )

                assert health_body["status"] == "ok"
                assert health_body["nats_connected"] is True
                assert health_body["gallery_size"] > 0

                # Check GET /api/v1/tracks/global (active) & ?status=all
                active_resp = await client.get("/api/v1/tracks/global")
                assert active_resp.status_code == 200
                active_tracks = active_resp.json()["tracks"]
                assert len(active_tracks) == 4

                all_resp = await client.get("/api/v1/tracks/global", params={"status": "all"})
                assert all_resp.status_code == 200
                all_tracks = all_resp.json()["tracks"]

                merged_tracks = [t for t in all_tracks if t["cam_history"] == ["C01", "C02"]]
                c01_only_tracks = [t for t in all_tracks if t["cam_history"] == ["C01"]]
                c02_only_tracks = [t for t in all_tracks if t["cam_history"] == ["C02"]]
                assert len(merged_tracks) == 3
                assert len(c01_only_tracks) == 1
                assert len(c02_only_tracks) == 1
                assert len({t["global_id"] for t in all_tracks}) == 5

                # Verify detail endpoint for one merged global track
                merged_gid_0 = merged_tracks[0]["global_id"]
                detail_resp = await client.get(f"/api/v1/tracks/global/{merged_gid_0}")
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                assert detail["cam_history"] == ["C01", "C02"]
                assert len(detail["local_tracklets"]) == 2

                # Check POST /api/v1/search/reid with vehicle 1 embedding
                search_resp = await client.post(
                    "/api/v1/search/reid",
                    json={
                        "emb_b64": encode_embedding_f16_b64(veh_vecs[1]),
                        "top_k": 5,
                        "cls_name": "car",
                    },
                )
                assert search_resp.status_code == 200
                hits = search_resp.json()["hits"]
                assert len(hits) >= 2
                assert hits[0]["score"] >= 0.99
                assert hits[0]["cam_history"] == ["C01", "C02"]

                # Measure OnlineMTMCAssociator P95 <= 50 ms against live Qdrant (search + upsert)
                latencies_ms: list[float] = []
                for idx in range(20):
                    probe_vec = _make_unit_embedding(seed=5000 + idx)
                    t0 = time.perf_counter()
                    associator.process_keyframe(
                        cam_id="C02",
                        local_id=200 + idx,
                        cls_name="car",
                        ts_ms=8000 + idx * 50,
                        embedding=probe_vec,
                        quality_score=0.88,
                        is_occluded=False,
                        world_xy=(20.0, 20.0),
                        cls_id=2,
                    )
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                p95_ms = float(np.percentile(latencies_ms, 95))
                assert p95_ms <= 50.0, f"Online MTMC P95 latency {p95_ms:.2f} ms exceeded 50 ms"
        finally:
            with suppress(Exception):
                await publisher.close()
            try:
                if server_task is not None:
                    server.should_exit = True
                    await _stop_task(server_task)
            finally:
                with suppress(OSError):
                    sock.close()
                # Clean up NATS stream
                with suppress(asyncio.CancelledError, Exception):
                    nc = await asyncio.wait_for(
                        nats.connect("nats://127.0.0.1:4222"),
                        timeout=2.0,
                    )
                    try:
                        await asyncio.wait_for(
                            nc.jetstream().delete_stream(stream_name),
                            timeout=2.0,
                        )
                    finally:
                        with suppress(asyncio.CancelledError, Exception):
                            await nc.close()
                # Clean up Qdrant collection
                with suppress(Exception):
                    from qdrant_client import QdrantClient

                    cleanup_client = QdrantClient(
                        url="http://127.0.0.1:6333",
                        timeout=30.0,
                        check_compatibility=False,
                    )
                    try:
                        cleanup_client.delete_collection(collection_name=collection_name)
                    finally:
                        cleanup_client.close()

    asyncio.run(run_e2e())
