"""Live NATS JetStream + Qdrant + SQLite WAL + Webhook + Web UI E2E integration test for M5."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import socket
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import nats
import numpy as np
import uvicorn
import websockets

from central.api import create_app
from common.schemas import (
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletObject,
    TrackletUpdateEvent,
)
from edge.publisher import EdgeNATSPublisher
from tracking.mtmc import (
    CameraTopology,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
    QdrantVectorGallery,
    SpatioTemporalGraph,
)
from tracking.reid.embedder import encode_embedding_f16_b64

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOPOLOGY_PATH = _REPO_ROOT / "data" / "prepared" / "synthehicle" / "Town01-O-day" / "topology.yaml"
_RULES_PATH = _REPO_ROOT / "configs" / "rules" / "synthehicle_town01_rules.yaml"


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


class _RecordingWebhookServer:
    """Local asyncio HTTP webhook server failing the first N requests, then verifying HMAC."""

    def __init__(self, fail_first: int = 3, secret: str = "m5-e2e-secret") -> None:
        self.fail_first = fail_first
        self.secret = secret
        self.attempts: int = 0
        self.failed_attempts: int = 0
        self.accepted: list[dict[str, Any]] = []
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/webhook"

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
            head_text = raw_head.decode("utf-8", errors="replace")
            headers: dict[str, str] = {}
            for line in head_text.split("\r\n")[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            content_length = int(headers.get("content-length", "0"))
            body_bytes = await reader.readexactly(content_length) if content_length > 0 else b""

            self.attempts += 1
            if self.attempts <= self.fail_first:
                self.failed_attempts += 1
                resp = b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nfail"
                writer.write(resp)
                await writer.drain()
                return

            expected_sig = (
                "sha256="
                + hmac.new(
                    self.secret.encode("utf-8"),
                    body_bytes,
                    hashlib.sha256,
                ).hexdigest()
            )
            received_sig = headers.get("x-webhook-signature", "")
            payload = json.loads(body_bytes.decode("utf-8"))
            self.accepted.append(
                {
                    "signature_valid": hmac.compare_digest(received_sig, expected_sig),
                    "received_sig": received_sig,
                    "expected_sig": expected_sig,
                    "payload": payload,
                }
            )
            resp = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
            writer.write(resp)
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            pass
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()


def test_m5_rules_ui_nats_qdrant_sqlite_webhook_e2e(tmp_path: Path) -> None:
    assert _is_tcp_reachable("127.0.0.1", 4222), "NATS (:4222) must be reachable for M5 E2E"
    assert _is_tcp_reachable("127.0.0.1", 6333), "Qdrant (:6333) must be reachable for M5 E2E"
    assert _TOPOLOGY_PATH.is_file(), f"Missing topology file: {_TOPOLOGY_PATH}"
    assert _RULES_PATH.is_file(), f"Missing rules file: {_RULES_PATH}"

    suffix = uuid.uuid4().hex[:8]
    collection_name = f"test_m5_{suffix}"
    stream_name = f"M5_IT_{suffix}"
    subject_prefix = f"m5_it_{suffix}"
    sqlite_path = tmp_path / "m5_e2e.db"
    webhook_secret = "m5-e2e-webhook-secret"

    topology = CameraTopology.from_yaml(_TOPOLOGY_PATH)
    veh_emb = _make_unit_embedding(seed=5001)
    intr_emb = _make_unit_embedding(seed=5002)
    owner_emb = _make_unit_embedding(seed=5003)

    async def run_e2e() -> None:
        webhook_srv = _RecordingWebhookServer(fail_first=3, secret=webhook_secret)
        await webhook_srv.start()

        gallery = QdrantVectorGallery(
            url="http://127.0.0.1:6333",
            collection_name=collection_name,
            embedding_dim=512,
            auto_connect=False,
        )
        st_graph = SpatioTemporalGraph(
            topology=topology,
            d_max_nominal_m=4.5,
            d_max_occluded_m=6.5,
        )
        associator = OnlineMTMCAssociator(
            st_graph=st_graph,
            gallery=gallery,
            config=OnlineAssociatorConfig(tau_online=0.55),
        )

        app = create_app(
            nats_url="nats://127.0.0.1:4222",
            stream_name=stream_name,
            subject_prefix=subject_prefix,
            track_ttl_ms=120_000,
            cleanup_interval_sec=2.0,
            enable_nats=True,
            topology_path=_TOPOLOGY_PATH,
            associator=associator,
            enable_rules=True,
            rules_config_path=_RULES_PATH,
            sqlite_path=sqlite_path,
            webhook_urls=[webhook_srv.url],
            webhook_secret=webhook_secret,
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

        ws_alerts: list[dict[str, Any]] = []
        ws_track_gids: set[str] = set()
        ws_stop = asyncio.Event()
        ws_task: asyncio.Task[None] | None = None

        async def _ws_reader(ws_url: str) -> None:
            async with websockets.connect(ws_url) as ws:
                while not ws_stop.is_set():
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                    except TimeoutError:
                        continue
                    data = json.loads(raw_msg)
                    for trk in data.get("active_tracks", []):
                        ws_track_gids.add(trk["global_id"])
                    new_alerts = data.get("new_alerts", [])
                    if new_alerts:
                        ws_alerts.extend(new_alerts)

        async def _stop_task(task: asyncio.Task[None]) -> None:
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(task, timeout=5.0)
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, TimeoutError):
                    await asyncio.wait_for(task, timeout=1.0)

        try:
            assert gallery.connect(), "Expected live QdrantVectorGallery connection"
            server_task = asyncio.create_task(server.serve(sockets=[sock]))
            base_url = f"http://127.0.0.1:{port}"
            ws_url = f"ws://127.0.0.1:{port}/ws/live-map"

            async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if server.started:
                        resp = await client.get("/health")
                        if resp.status_code == 200 and resp.json()["status"] == "ok":
                            break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("Central server failed to become healthy")

                # 1) HTML dashboard routes
                for route in ("/", "/ui"):
                    r_ui = await client.get(route)
                    assert r_ui.status_code == 200
                    assert "text/html" in r_ui.headers.get("content-type", "")
                    assert "<!doctype html>" in r_ui.text.lower() or "<html" in r_ui.text.lower()

                # 2) Topology & PUT /rois validation (200, 400 CV_RULE_002, 404 CV_API_002)
                topo_resp = await client.get("/api/v1/cameras/topology")
                assert topo_resp.status_code == 200
                topo_json = topo_resp.json()
                cam_rois_by_id = {c["cam_id"]: c["rois"] for c in topo_json["cameras"]}
                assert {"C01", "C02", "C03", "C04"}.issubset(cam_rois_by_id.keys())

                # Valid PUT on C01 then restore original + add np_north_approach onto C02 for C01+C02 dedup
                c01_orig = cam_rois_by_id["C01"]
                r_put_ok = await client.put(
                    "/api/v1/cameras/C01/rois",
                    json={"rois": c01_orig},
                )
                assert r_put_ok.status_code == 200
                assert len(r_put_ok.json()["rois"]) == len(c01_orig)

                c02_with_north = list(cam_rois_by_id["C02"]) + [
                    {
                        "zone_id": "np_north_approach",
                        "zone_type": "no_parking",
                        "coord_space": "world",
                        "vertices": [[89.0, 212.0], [96.5, 212.0], [96.5, 245.0], [89.0, 245.0]],
                        "target_classes": ["car", "truck", "bus", "motorcycle"],
                        "enabled": True,
                        "params": {"confirm_sec": 30.0},
                    }
                ]
                r_put_c02 = await client.put(
                    "/api/v1/cameras/C02/rois",
                    json={"rois": c02_with_north},
                )
                assert r_put_c02.status_code == 200

                # Self-intersecting bowtie polygon -> 400 CV_RULE_002
                r_put_bad_geom = await client.put(
                    "/api/v1/cameras/C01/rois",
                    json={
                        "rois": [
                            {
                                "zone_id": "bad_bowtie",
                                "zone_type": "no_parking",
                                "coord_space": "world",
                                "vertices": [[0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0]],
                            }
                        ]
                    },
                )
                assert r_put_bad_geom.status_code == 400
                assert r_put_bad_geom.json()["error"]["code"] == "CV_RULE_002"

                # Unknown camera -> 404 CV_API_002
                r_put_unknown = await client.put(
                    "/api/v1/cameras/C99/rois",
                    json={"rois": []},
                )
                assert r_put_unknown.status_code == 404
                assert r_put_unknown.json()["error"]["code"] == "CV_API_002"

                # Start WS listener before triggering rules
                ws_task = asyncio.create_task(_ws_reader(ws_url))
                await asyncio.sleep(0.3)

                await publisher.connect()
                assert publisher.is_connected

                async def _publish_update(
                    cam_id: str,
                    frame_id: int,
                    ts_ms: int,
                    objects: list[TrackletObject],
                ) -> None:
                    publisher.stage_update(
                        TrackletUpdateEvent(
                            cam_id=cam_id,
                            edge_node_id=f"edge-{cam_id.lower()}",
                            frame_id=frame_id,
                            ts_ms=ts_ms,
                            fps=10.0,
                            coord_space="world",
                            objects=objects,
                        )
                    )
                    await publisher.flush_updates()

                # ------------------------------------------------------------------
                # 3A) Rule 1: ILLEGAL_PARKING + dual-cam C01+C02 dedup + MTMC merge rebind
                # ------------------------------------------------------------------
                # C01 local_id=1 parks in np_north_approach [92.0, 225.0] from ts=1000..36000
                c01_car = TrackletObject(
                    local_id=1,
                    cls_id=2,
                    cls_name="car",
                    conf=0.95,
                    bbox_xywh=[900.0, 300.0, 60.0, 40.0],
                    foot_xy=[930.0, 340.0],
                    world_xy=[92.0, 225.0],
                )
                c01_ts = [1000 + i * 150 for i in range(10)] + list(range(3000, 41000, 1000))
                for idx, ts in enumerate(c01_ts, start=1):
                    await _publish_update("C01", idx, ts, [c01_car])
                    if idx == 1:
                        publisher.queue_keyframe(
                            TrackletKeyframeEvent(
                                cam_id="C01",
                                local_id=1,
                                cls_name="car",
                                frame_id=1,
                                ts_ms=ts,
                                trigger_reason="TRACK_BIRTH",
                                quality_score=0.92,
                                occlusion_iou=0.0,
                                world_xy=[92.0, 225.0],
                                emb_b64=encode_embedding_f16_b64(veh_emb),
                            )
                        )
                        await publisher.flush_updates()

                # Wait for C01:1 ILLEGAL_PARKING alert and Qdrant keyframe
                deadline = time.monotonic() + 8.0
                park_alerts: list[dict[str, Any]] = []
                while time.monotonic() < deadline:
                    al_res = (await client.get("/api/v1/alerts", params={"rule_type": "ILLEGAL_PARKING"})).json()
                    if al_res["total"] >= 1:
                        park_alerts = al_res["alerts"]
                        break
                    await asyncio.sleep(0.1)
                assert len(park_alerts) == 1
                park_gid = park_alerts[0]["global_id"]

                # C02 sees same car (local_id=201) BEFORE sending keyframe -> provisional C02:201
                c02_car = TrackletObject(
                    local_id=201,
                    cls_id=2,
                    cls_name="car",
                    conf=0.94,
                    bbox_xywh=[850.0, 310.0, 58.0, 42.0],
                    foot_xy=[879.0, 352.0],
                    world_xy=[92.2, 225.1],
                )
                c02_pre_ts = [37000 + i * 150 for i in range(10)]
                for idx, ts in enumerate(c02_pre_ts, start=1):
                    await _publish_update("C02", idx, ts, [c02_car])

                # Wait until C02:201 is ingested
                await asyncio.sleep(0.3)

                # Send C02:201 keyframe with same embedding -> MTMC merges C02:201 into park_gid!
                publisher.queue_keyframe(
                    TrackletKeyframeEvent(
                        cam_id="C02",
                        local_id=201,
                        cls_name="car",
                        frame_id=10,
                        ts_ms=c02_pre_ts[-1],
                        trigger_reason="TRACK_BIRTH",
                        quality_score=0.90,
                        occlusion_iou=0.0,
                        world_xy=[92.2, 225.1],
                        emb_b64=encode_embedding_f16_b64(veh_emb),
                    )
                )
                await publisher.flush_updates()

                # Continue C02:201 parked past 30s -> must NOT emit duplicate ILLEGAL_PARKING alert!
                for idx, ts in enumerate(range(45000, 81000, 1000), start=11):
                    await _publish_update("C02", idx, ts, [c02_car])

                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    det_resp = await client.get(f"/api/v1/tracks/global/{park_gid}")
                    if det_resp.status_code == 200 and len(det_resp.json()["local_tracklets"]) == 2:
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("MTMC merge did not preserve both C01 & C02 local_tracklets")

                park_detail = (await client.get(f"/api/v1/tracks/global/{park_gid}")).json()
                assert {lt["cam_id"] for lt in park_detail["local_tracklets"]} == {"C01", "C02"}
                al_after_c02 = (await client.get("/api/v1/alerts", params={"rule_type": "ILLEGAL_PARKING"})).json()
                assert al_after_c02["total"] == 1, "Cross-cam C01+C02 dedup should keep 1 ILLEGAL_PARKING alert"

                # Wait for the 3x webhook failures on first alert (0.2s + 0.4s backoff)
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    metrics_txt = (await client.get("/metrics")).text
                    if "central_webhook_failures_total 1.0" in metrics_txt:
                        break
                    await asyncio.sleep(0.1)
                assert webhook_srv.failed_attempts == 3

                # ------------------------------------------------------------------
                # 3B) Rule 2: INTRUSION over directed virtual_fence (vf_east_gate on C02)
                #     Also exercises alert global_id rebinding when keyframe arrives AFTER alert!
                # ------------------------------------------------------------------
                intr_before = [
                    TrackletObject(
                        local_id=2,
                        cls_id=0,
                        cls_name="person",
                        conf=0.92,
                        bbox_xywh=[600.0, 300.0, 25.0, 60.0],
                        foot_xy=[612.0, 360.0],
                        world_xy=[130.0, 185.0],
                    )
                ]
                for idx in range(10):
                    await _publish_update("C02", 20 + idx, 100_000 + idx * 100, intr_before)

                intr_after = [
                    TrackletObject(
                        local_id=2,
                        cls_id=0,
                        cls_name="person",
                        conf=0.92,
                        bbox_xywh=[600.0, 310.0, 25.0, 60.0],
                        foot_xy=[612.0, 370.0],
                        world_xy=[130.0, 191.0],  # crosses y=188 right_to_left
                    )
                ]
                for idx in range(18):
                    await _publish_update("C02", 30 + idx, 101_000 + idx * 100, intr_after)

                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    intr_res = (await client.get("/api/v1/alerts", params={"rule_type": "INTRUSION"})).json()
                    if intr_res["total"] >= 1:
                        break
                    await asyncio.sleep(0.1)
                assert intr_res["total"] == 1
                prov_intr_gid = intr_res["alerts"][0]["global_id"]
                assert prov_intr_gid == "C02:2"

                # Now keyframe arrives for C02:2 -> assigns/rebinds global_id and preserves local_tracklets!
                publisher.queue_keyframe(
                    TrackletKeyframeEvent(
                        cam_id="C02",
                        local_id=2,
                        cls_name="person",
                        frame_id=45,
                        ts_ms=102_500,
                        trigger_reason="TRACK_BIRTH",
                        quality_score=0.88,
                        occlusion_iou=0.0,
                        world_xy=[130.0, 191.0],
                        emb_b64=encode_embedding_f16_b64(intr_emb),
                    )
                )
                await publisher.flush_updates()
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    intr_rebound = (await client.get("/api/v1/alerts", params={"rule_type": "INTRUSION"})).json()
                    rebound_gid = intr_rebound["alerts"][0]["global_id"]
                    if rebound_gid != prov_intr_gid:
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("Provisional INTRUSION alert global_id was not rebound")
                intr_detail = (await client.get(f"/api/v1/tracks/global/{rebound_gid}")).json()
                assert len(intr_detail["local_tracklets"]) == 1
                old_alias_resp = await client.get(f"/api/v1/tracks/global/{prov_intr_gid}")
                assert old_alias_resp.status_code == 200
                assert old_alias_resp.json()["global_id"] == rebound_gid

                # ------------------------------------------------------------------
                # 3C) Rule 3: LOITERING with gap tolerance (sz_junction_corner on C01)
                # ------------------------------------------------------------------
                loit_in = [
                    TrackletObject(
                        local_id=3,
                        cls_id=0,
                        cls_name="person",
                        conf=0.91,
                        bbox_xywh=[500.0, 300.0, 24.0, 58.0],
                        foot_xy=[512.0, 358.0],
                        world_xy=[92.0, 196.0],
                    )
                ]
                loit_out = [
                    TrackletObject(
                        local_id=3,
                        cls_id=0,
                        cls_name="person",
                        conf=0.91,
                        bbox_xywh=[450.0, 300.0, 24.0, 58.0],
                        foot_xy=[462.0, 358.0],
                        world_xy=[80.0, 196.0],
                    )
                ]
                # 10 persistence frames + 25s dwell inside (step 1000ms <= max_step_dt_ms=2000ms)
                fr_seq = 50
                for i in range(10):
                    fr_seq += 1
                    await _publish_update("C01", fr_seq, 200_000 + i * 100, loit_in)
                for i in range(1, 26):
                    fr_seq += 1
                    await _publish_update("C01", fr_seq, 200_900 + i * 1000, loit_in)
                # Gap outside < max_gap_sec=5.0s (2.5s excursion)
                for ts in (227_000, 228_000):
                    fr_seq += 1
                    await _publish_update("C01", fr_seq, ts, loit_out)
                # Re-enter and dwell 22s more -> cumulative >= 45s
                for i in range(23):
                    fr_seq += 1
                    await _publish_update("C01", fr_seq, 228_900 + i * 1000, loit_in)

                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    loit_res = (await client.get("/api/v1/alerts", params={"rule_type": "LOITERING"})).json()
                    if loit_res["total"] >= 1:
                        break
                    await asyncio.sleep(0.1)
                assert loit_res["total"] == 1

                # ------------------------------------------------------------------
                # 3D) Rule 4: ABANDONED_OBJECT via POST /candidates + owner track (az_bus_bay on C01)
                # ------------------------------------------------------------------
                owner_near = [
                    TrackletObject(
                        local_id=4,
                        cls_id=0,
                        cls_name="person",
                        conf=0.93,
                        bbox_xywh=[700.0, 320.0, 24.0, 58.0],
                        foot_xy=[712.0, 378.0],
                        world_xy=[105.0, 198.0],
                    )
                ]
                for i in range(10):
                    fr_seq += 1
                    await _publish_update("C01", fr_seq, 300_000 + i * 100, owner_near)

                # Wait until C01:4 is registered in TrackStore before submitting candidates
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    trks = (await client.get("/api/v1/tracks/global")).json()["tracks"]
                    if any(t["global_id"] == "C01:4" for t in trks):
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("Timed out waiting for C01:4 track registration")

                owner_far = [
                    TrackletObject(
                        local_id=4,
                        cls_id=0,
                        cls_name="person",
                        conf=0.93,
                        bbox_xywh=[780.0, 320.0, 24.0, 58.0],
                        foot_xy=[792.0, 378.0],
                        world_xy=[112.0, 198.0],  # 7.0 m away > min_separation_m=3.0
                    )
                ]
                cand_payload = [
                    {
                        "blob_id": "bag_e2e_1",
                        "bbox_xyxy": [705.0, 355.0, 725.0, 380.0],
                        "centroid_xy": [715.0, 367.5],
                        "foot_xy": [715.0, 380.0],
                        "world_xy": [105.1, 198.1],
                        "coord_space": "world",
                        "area_px": 500.0,
                    }
                ]
                ab_alerts_total = 0
                for step_ts in range(301_000, 324_000, 2_000):
                    fr_seq += 1
                    await _publish_update("C01", fr_seq, step_ts, owner_far)
                    await asyncio.sleep(0.05)
                    r_cand = await client.post(
                        "/api/v1/analytics/candidates",
                        json={"cam_id": "C01", "ts_ms": step_ts, "candidates": cand_payload},
                    )
                    assert r_cand.status_code == 200
                    ab_alerts_total += r_cand.json()["total"]

                assert ab_alerts_total == 1

                # Rebind owner C01:4 via keyframe -> verify evidence_meta["owner_global_id"] updates!
                publisher.queue_keyframe(
                    TrackletKeyframeEvent(
                        cam_id="C01",
                        local_id=4,
                        cls_name="person",
                        frame_id=fr_seq,
                        ts_ms=323_000,
                        trigger_reason="TRACK_BIRTH",
                        quality_score=0.91,
                        occlusion_iou=0.0,
                        world_xy=[112.0, 198.0],
                        emb_b64=encode_embedding_f16_b64(owner_emb),
                    )
                )
                await publisher.flush_updates()
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    ab_res = (
                        await client.get("/api/v1/alerts", params={"rule_type": "ABANDONED_OBJECT"})
                    ).json()
                    owner_after = ab_res["alerts"][0]["evidence_meta"].get("owner_global_id")
                    if owner_after and owner_after != "C01:4":
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("ABANDONED_OBJECT owner_global_id did not update after owner MTMC merge")

                # Close tracks cleanly via NATS TrackletClosedEvent
                publisher.queue_closed(
                    TrackletClosedEvent(
                        cam_id="C01",
                        local_id=3,
                        start_ts_ms=200_000,
                        end_ts_ms=250_900,
                        total_frames=58,
                        keyframes_sent=0,
                    )
                )
                await publisher.flush_updates()

                # 4) Verify GET /api/v1/alerts filters, PATCH ack/false_positive, WS, Webhook, /metrics
                all_alerts_resp = (await client.get("/api/v1/alerts")).json()
                assert all_alerts_resp["total"] == 4
                rule_types = {a["rule_type"] for a in all_alerts_resp["alerts"]}
                assert rule_types == {
                    "ILLEGAL_PARKING",
                    "INTRUSION",
                    "LOITERING",
                    "ABANDONED_OBJECT",
                }
                by_rule = {a["rule_type"]: a for a in all_alerts_resp["alerts"]}

                # Filter by global_id & cam_id
                filtered_intr = (
                    await client.get(
                        "/api/v1/alerts",
                        params={"global_id": rebound_gid, "cam_id": "C02"},
                    )
                ).json()
                assert filtered_intr["total"] == 1
                assert filtered_intr["alerts"][0]["alert_id"] == by_rule["INTRUSION"]["alert_id"]

                # PATCH ack & false_positive
                r_ack = await client.patch(
                    f"/api/v1/alerts/{by_rule['INTRUSION']['alert_id']}",
                    json={"action": "ack", "note": "verified intrusion"},
                )
                assert r_ack.status_code == 200
                assert r_ack.json()["state"] == "ACKED"

                r_fp = await client.patch(
                    f"/api/v1/alerts/{by_rule['LOITERING']['alert_id']}",
                    json={"action": "false_positive", "note": "security patrol"},
                )
                assert r_fp.status_code == 200
                assert r_fp.json()["state"] == "FALSE_POSITIVE"

                acked_list = (await client.get("/api/v1/alerts", params={"state": "ACKED"})).json()
                assert acked_list["total"] == 1

                # Wait for WS new_alerts and HMAC-verified webhooks (3 subsequent alerts)
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    if len(ws_alerts) >= 4 and len(webhook_srv.accepted) >= 3:
                        break
                    await asyncio.sleep(0.1)
                assert len({a["rule_type"] for a in ws_alerts}) == 4
                assert len(ws_track_gids) >= 3
                assert len(webhook_srv.accepted) == 3
                assert all(item["signature_valid"] for item in webhook_srv.accepted)

                # Verify Prometheus /metrics
                metrics_final = (await client.get("/metrics")).text
                assert "central_alerts_total 4.0" in metrics_final
                assert "central_false_positives_total 1.0" in metrics_final
                assert "central_webhook_failures_total 1.0" in metrics_final
        finally:
            ws_stop.set()
            if ws_task is not None:
                await _stop_task(ws_task)
            await publisher.close()
            server.should_exit = True
            if server_task is not None:
                await _stop_task(server_task)
            with suppress(Exception):
                sock.close()
            await webhook_srv.stop()
            with suppress(Exception):
                nc = await nats.connect("nats://127.0.0.1:4222", allow_reconnect=False, connect_timeout=2.0)
                try:
                    js = nc.jetstream()
                    with suppress(Exception):
                        await js.delete_stream(stream_name)
                finally:
                    await nc.close()
            with suppress(Exception):
                gallery.close()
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
