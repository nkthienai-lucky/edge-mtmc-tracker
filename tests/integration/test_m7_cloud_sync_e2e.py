"""Live M7 E2E integration test: NATS + Qdrant + EdgeCropServer + CloudSyncBridge + OTLP <-> local Wrangler Worker."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import signal
import socket
import subprocess
import threading
import time
import uuid
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Any

import cv2
import httpx
import nats
import numpy as np
import uvicorn

from central.api import create_app
from central.cloud_sync import CloudSyncConfig
from central.otlp_exporter import GrafanaOtlpConfig
from edge.detectors.base import BaseDetector, empty_detection
from edge.main import EdgeWorker
from tracking.mtmc import (
    CameraTopology,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
    QdrantVectorGallery,
    SpatioTemporalGraph,
)
from tracking.reid.embedder import BaseReIDEmbedder, encode_embedding_f16_b64
from tracking.reid.quality_gate import LazyQualityGate, QualityGateConfig
from tracking.sct.factory import create_tracker
from tracking.types import Detection, FramePacket

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKER_DIR = _REPO_ROOT / "cloud" / "worker"
_TOPOLOGY_PATH = _REPO_ROOT / "data" / "prepared" / "synthehicle" / "Town01-O-day" / "topology.yaml"
_RULES_PATH = _REPO_ROOT / "configs" / "rules" / "synthehicle_town01_rules.yaml"


def _is_tcp_reachable(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _bind_ephemeral_socket() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(32)
    port = int(sock.getsockname()[1])
    return sock, port


class _MockOtlpServer:
    """In-process asyncio HTTP server receiving Grafana OTLP Protobuf-JSON /v1/metrics payloads."""

    def __init__(self, expected_basic_b64: str) -> None:
        self.expected_basic_b64 = expected_basic_b64
        self.requests: list[dict[str, Any]] = []
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
            head_text = raw_head.decode("utf-8", errors="replace")
            lines = head_text.split("\r\n")
            req_line = lines[0]
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            content_length = int(headers.get("content-length", "0"))
            body_bytes = await reader.readexactly(content_length) if content_length > 0 else b""

            if not req_line.startswith("POST /v1/metrics"):
                resp = json.dumps({"error": "not_found"}).encode("utf-8")
                self._write_json(writer, 404, "Not Found", resp)
                await writer.drain()
                return

            auth = headers.get("authorization", "")
            if auth != f"Basic {self.expected_basic_b64}":
                resp = json.dumps({"error": "unauthorized"}).encode("utf-8")
                self._write_json(writer, 401, "Unauthorized", resp)
                await writer.drain()
                return

            payload = json.loads(body_bytes.decode("utf-8"))
            self.requests.append(payload)
            resp = json.dumps({"partialSuccess": {}}).encode("utf-8")
            self._write_json(writer, 200, "OK", resp)
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            pass
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    @staticmethod
    def _write_json(
        writer: asyncio.StreamWriter, status: int, reason: str, body: bytes
    ) -> None:
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(head + body)


class _ScriptedFrameSource:
    """Thread-safe scripted BGR FrameSource fed dynamically during E2E."""

    def __init__(self, cam_id: str, fps: float = 10.0) -> None:
        self.cam_id = cam_id
        self.fps = fps
        self.is_connected = True
        self.uses_monotonic_ts = False
        self.corrupt_frames_count = 0
        self._lock = threading.Lock()
        self._queue: deque[FramePacket] = deque()

    def open(self) -> None:
        return None

    def close(self) -> None:
        with self._lock:
            self._queue.clear()

    def enqueue(self, frame_id: int, ts_ms: int, image_bgr: np.ndarray) -> None:
        pkt = FramePacket(
            cam_id=self.cam_id,
            frame_id=frame_id,
            ts_ms=ts_ms,
            fps=self.fps,
            image_bgr=image_bgr,
        )
        with self._lock:
            self._queue.append(pkt)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def read(self) -> FramePacket | None:
        with self._lock:
            if not self._queue:
                return None
            return self._queue.popleft()


class _PixelRegionDetector(BaseDetector):
    """Detects synthetic colored vehicles painted onto 1920x1080 frames."""

    _BOX_PARK_C01 = (956.0, 319.0, 1018.0, 359.0)  # np_north_approach
    _BOX_C01_MERGE = (909.0, 551.0, 969.0, 591.0)
    _BOX_C02_MERGE = (785.0, 725.0, 845.0, 765.0)

    def warmup(self) -> None:
        return None

    def predict_batch(self, frames: list[np.ndarray]) -> list[Detection]:
        out: list[Detection] = []
        for frame in frames:
            boxes: list[list[float]] = []
            confs: list[float] = []
            cls_ids: list[int] = []

            # Green car on C01 (ILLEGAL_PARKING)
            b, g, r = (int(v) for v in frame[339, 987])
            if g > 170 and b < 70 and r < 70:
                boxes.append(list(self._BOX_PARK_C01))
                confs.append(0.95)
                cls_ids.append(2)

            # Blue car on C01 (orthogonal Re-ID axis 2)
            b, g, r = (int(v) for v in frame[571, 939])
            if b > 170 and g < 80 and r < 80:
                boxes.append(list(self._BOX_C01_MERGE))
                confs.append(0.94)
                cls_ids.append(2)

            # Yellow car on C02 (orthogonal Re-ID axis 3)
            b, g, r = (int(v) for v in frame[745, 815])
            if g > 170 and r > 170 and b < 70:
                boxes.append(list(self._BOX_C02_MERGE))
                confs.append(0.94)
                cls_ids.append(2)

            if boxes:
                out.append(
                    Detection(
                        xyxy=np.asarray(boxes, dtype=np.float32),
                        conf=np.asarray(confs, dtype=np.float32),
                        cls_id=np.asarray(cls_ids, dtype=np.int32),
                    )
                )
            else:
                out.append(empty_detection())
        return out


class _OrthogonalColorReIDEmbedder(BaseReIDEmbedder):
    """Produces orthogonal 512-dim unit embeddings per synthetic vehicle color."""

    @property
    def embedding_dim(self) -> int:
        return 512

    @property
    def input_size_hw(self) -> tuple[int, int]:
        return (256, 256)

    def warmup(self) -> None:
        return None

    def extract_batch(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        embs = np.zeros((len(crops_bgr), 512), dtype=np.float32)
        for idx, crop in enumerate(crops_bgr):
            mean_b, mean_g, mean_r = crop.mean(axis=(0, 1))
            if mean_g > 150 and mean_b < 90 and mean_r < 90:
                embs[idx, 0] = 1.0
            elif mean_b > 150 and mean_g < 90 and mean_r < 90:
                embs[idx, 2] = 1.0
            elif mean_g > 150 and mean_r > 150 and mean_b < 90:
                embs[idx, 3] = 1.0
            else:
                embs[idx, 4] = 1.0
        return embs


def _make_painted_frame(
    box_xyxy: tuple[float, float, float, float] | None,
    bgr: tuple[int, int, int] = (24, 24, 24),
) -> np.ndarray:
    frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    if box_xyxy is not None:
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)
    return frame


def test_m7_cloud_sync_otlp_and_worker_local_e2e(tmp_path: Path) -> None:
    """Verify full M7 edge->central->CloudSyncBridge/OTLP->Miniflare Worker pipeline."""
    assert _is_tcp_reachable("127.0.0.1", 4222), "NATS (:4222) must be reachable for M7 E2E"
    assert _is_tcp_reachable("127.0.0.1", 6333), "Qdrant (:6333) must be reachable for M7 E2E"
    assert _TOPOLOGY_PATH.is_file(), f"Missing topology file: {_TOPOLOGY_PATH}"
    assert _RULES_PATH.is_file(), f"Missing rules file: {_RULES_PATH}"

    wrangler_bin = _WORKER_DIR / "node_modules" / ".bin" / "wrangler"
    assert wrangler_bin.is_file(), f"Missing local wrangler binary: {wrangler_bin}"

    suffix = uuid.uuid4().hex[:8]
    collection_name = f"test_m7_{suffix}"
    stream_name = f"M7_IT_{suffix}"
    subject_prefix = f"m7_it_{suffix}"
    sqlite_path = tmp_path / "m7_e2e.db"
    persist_dir = tmp_path / "wrangler_state"
    persist_dir.mkdir(parents=True, exist_ok=True)
    worker_log_path = tmp_path / "wrangler_dev.log"

    sync_secret = f"m7-e2e-hmac-secret-{suffix}"
    operator_token = f"m7-e2e-operator-token-{suffix}"
    crop_token = f"m7-e2e-crop-token-{suffix}"
    otlp_instance_id = "778899"
    otlp_api_token = f"m7-otlp-token-{suffix}"
    expected_basic_b64 = base64.b64encode(
        f"{otlp_instance_id}:{otlp_api_token}".encode()
    ).decode("ascii")

    # Apply local D1 schema migrations before booting wrangler dev --local
    mig_res = subprocess.run(
        [
            str(wrangler_bin),
            "d1",
            "migrations",
            "apply",
            "edge-mtmc-db",
            "--local",
            "--persist-to",
            str(persist_dir),
            "-y",
        ],
        cwd=str(_WORKER_DIR),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert mig_res.returncode == 0, f"D1 local migration failed:\n{mig_res.stdout}\n{mig_res.stderr}"

    worker_port = _pick_free_port()
    inspector_port = _pick_free_port()
    while inspector_port == worker_port:
        inspector_port = _pick_free_port()

    worker_base_url = f"http://127.0.0.1:{worker_port}"
    worker_log_fh = worker_log_path.open("w", encoding="utf-8")
    worker_proc = subprocess.Popen(
        [
            str(wrangler_bin),
            "dev",
            "--local",
            "--ip",
            "127.0.0.1",
            "--port",
            str(worker_port),
            "--inspector-port",
            str(inspector_port),
            "--persist-to",
            str(persist_dir),
            "--show-interactive-dev-session=false",
            "--log-level",
            "warn",
            "--var",
            "ENABLE_VECTORIZE:false",
            "--var",
            f"CLOUD_SYNC_SECRET:{sync_secret}",
            "--var",
            f"OPERATOR_API_TOKEN:{operator_token}",
            "--var",
            "CLOUD_PUBLIC_READ:false",
        ],
        cwd=str(_WORKER_DIR),
        stdin=subprocess.DEVNULL,
        stdout=worker_log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    async def run_e2e() -> None:
        topology = CameraTopology.from_yaml(_TOPOLOGY_PATH)
        sources: dict[str, _ScriptedFrameSource] = {}

        def _source_factory(cam_id: str, _url: str, _timeout: int, _log: Any) -> _ScriptedFrameSource:
            src = _ScriptedFrameSource(cam_id, fps=10.0)
            sources[cam_id] = src
            return src

        mock_otlp = _MockOtlpServer(expected_basic_b64=expected_basic_b64)
        await mock_otlp.start()

        gallery = QdrantVectorGallery(
            url="http://127.0.0.1:6333",
            collection_name=collection_name,
            embedding_dim=512,
            timeout=5.0,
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
            config=OnlineAssociatorConfig(
                tau_online=0.55,
                alpha_st=0.25,
                ambiguous_cost_margin=0.15,
            ),
        )

        worker = EdgeWorker(
            cameras=[
                {"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"},
                {"cam_id": "C02", "rtsp_url": "rtsp://unused/C02"},
            ],
            detector=_PixelRegionDetector(),
            tracker_factory=lambda fps: create_tracker(
                {
                    "type": "improved",
                    "backend": "rust",
                    "minimum_consecutive_frames": 2,
                    "lost_track_buffer": 5,
                    "use_cmc": False,
                },
                fps=fps,
            ),
            tracker_backend="rust",
            nats_url="nats://127.0.0.1:4222",
            stream_name=stream_name,
            subject_prefix=subject_prefix,
            target_fps=100.0,
            publish_hz=100.0,
            metrics_port=None,
            source_factory=_source_factory,  # type: ignore[arg-type]
            reid_embedder=_OrthogonalColorReIDEmbedder(),
            lazy_gate_factory=lambda _cid: LazyQualityGate(
                QualityGateConfig(
                    min_area_px=100.0,
                    min_quality=0.01,
                    refresh_interval_ms=60_000,
                )
            ),
            topology=topology,
            crop_http_host="127.0.0.1",
            crop_http_port=0,
            crop_ttl_ms=30_000,
            crop_cache_hz=2.0,
            crop_auth_token=crop_token,
        )

        worker_stop = asyncio.Event()
        worker_task = asyncio.create_task(worker.run(stop_event=worker_stop))

        sock: socket.socket | None = None
        server: uvicorn.Server | None = None
        server_task: asyncio.Task[None] | None = None

        async def _stop_task(task: asyncio.Task[None] | None) -> None:
            if task is None:
                return
            with suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5.0)
            if not task.done():
                task.cancel()
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1.0)

        try:
            async with (
                httpx.AsyncClient(base_url=worker_base_url, timeout=5.0) as cloud_unauth,
                httpx.AsyncClient(
                    base_url=worker_base_url,
                    timeout=5.0,
                    headers={"Authorization": f"Bearer {operator_token}"},
                ) as cloud_client,
            ):
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    if worker_proc.poll() is not None:
                        raise AssertionError(
                            f"wrangler dev exited early ({worker_proc.returncode}):\n"
                            f"{worker_log_path.read_text(encoding='utf-8', errors='replace')}"
                        )
                    try:
                        h_resp = await cloud_unauth.get("/health")
                        if h_resp.status_code == 200 and h_resp.json().get("status") == "ok":
                            break
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.2)
                else:
                    raise AssertionError(
                        "wrangler dev --local failed to become healthy within 30s:\n"
                        f"{worker_log_path.read_text(encoding='utf-8', errors='replace')}"
                    )

                # Fail-closed verification on CLOUD_PUBLIC_READ=false
                assert (await cloud_unauth.get("/api/v1/alerts")).status_code == 401
                assert (await cloud_client.get("/api/v1/alerts")).status_code == 200
                html_resp = await cloud_unauth.get("/")
                assert html_resp.status_code == 200
                assert "text/html" in html_resp.headers.get("content-type", "")
                cfg_resp = await cloud_unauth.get("/api/v1/ui/config")
                assert cfg_resp.status_code == 200
                assert cfg_resp.json()["cloud_public_read"] is False

                # 2) Wait for Qdrant + EdgeCropServer
                assert gallery.connect(), "Expected live QdrantVectorGallery connection"
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if worker_task.done():
                        await worker_task
                        raise AssertionError("EdgeWorker exited unexpectedly")
                    if worker.crop_server_port is not None and worker.crop_server_port > 0:
                        break
                    await asyncio.sleep(0.05)
                else:
                    raise AssertionError("EdgeWorker failed to bind EdgeCropServer port")

                crop_base_url = f"http://127.0.0.1:{worker.crop_server_port}"

                # 3) Start Central Server wired to Worker + Mock OTLP Receiver
                cloud_cfg = CloudSyncConfig(
                    cloud_sync_url=worker_base_url,
                    cloud_sync_secret=sync_secret,
                    privacy_mode="strict",
                    allow_public_demo=False,
                    edge_crop_urls=crop_base_url,
                    edge_crop_token=crop_token,
                    max_retries=3,
                    base_backoff_sec=0.05,
                    max_crop_bytes=65_536,
                )
                otlp_cfg = GrafanaOtlpConfig(
                    endpoint=f"{mock_otlp.base_url}/v1/metrics",
                    instance_id=otlp_instance_id,
                    api_token=otlp_api_token,
                    interval_sec=0.25,
                    timeout_sec=5.0,
                    privacy_mode="strict",
                    service_name="edge-mtmc-central-e2e",
                )
                app = create_app(
                    nats_url="nats://127.0.0.1:4222",
                    stream_name=stream_name,
                    subject_prefix=subject_prefix,
                    track_ttl_ms=120_000,
                    cleanup_interval_sec=5.0,
                    enable_nats=True,
                    topology_path=_TOPOLOGY_PATH,
                    associator=associator,
                    enable_rules=True,
                    rules_config_path=_RULES_PATH,
                    sqlite_path=sqlite_path,
                    go2rtc_internal_url="http://127.0.0.1:19999",
                    cloud_sync_config=cloud_cfg,
                    otlp_config=otlp_cfg,
                )
                sock, central_port = _bind_ephemeral_socket()
                server = uvicorn.Server(
                    uvicorn.Config(app, host="127.0.0.1", port=central_port, log_level="warning")
                )
                server_task = asyncio.create_task(server.serve(sockets=[sock]))
                central_base = f"http://127.0.0.1:{central_port}"

                async with httpx.AsyncClient(base_url=central_base, timeout=5.0) as central_client:
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline:
                        if server.started:
                            r = await central_client.get("/health")
                            if r.status_code == 200 and r.json()["status"] == "ok":
                                break
                        await asyncio.sleep(0.05)
                    else:
                        raise AssertionError("Central server failed to become healthy")

                    # Initial topology sync should arrive in Worker D1
                    deadline = time.monotonic() + 10.0
                    topo_synced = False
                    while time.monotonic() < deadline:
                        t_resp = await cloud_client.get("/api/v1/cameras/topology")
                        if t_resp.status_code == 200 and len(t_resp.json().get("cameras", [])) >= 1:
                            topo_synced = True
                            break
                        await asyncio.sleep(0.1)
                    assert topo_synced, "Initial topology did not sync to Cloudflare Worker D1"

                    # 4) Phase 1: C01 parked green car -> CONFIRMED alert + redacted JPEG crop sync
                    base_ts_ms = int(time.time() * 1000) - 65_000
                    park_frame = _make_painted_frame(_PixelRegionDetector._BOX_PARK_C01, (20, 210, 30))
                    for fid in range(1, 41):
                        sources["C01"].enqueue(fid, base_ts_ms + fid * 1000, park_frame)

                    cloud_alert: dict[str, Any] | None = None
                    deadline = time.monotonic() + 15.0
                    while time.monotonic() < deadline:
                        al_resp = await cloud_client.get(
                            "/api/v1/alerts", params={"rule_type": "ILLEGAL_PARKING"}
                        )
                        if al_resp.status_code == 200:
                            alerts = al_resp.json().get("alerts", [])
                            if alerts and alerts[0].get("evidence_key"):
                                cloud_alert = alerts[0]
                                break
                        await asyncio.sleep(0.1)
                    assert cloud_alert is not None, "Alert or redacted crop did not sync to Worker"
                    assert cloud_alert["state"] == "CONFIRMED"
                    park_gid = cloud_alert["global_id"]
                    park_alert_id = cloud_alert["alert_id"]
                    ev_key = cloud_alert["evidence_key"]
                    assert str(ev_key).startswith("crops/")

                    # Auth guard + security headers on evidence download
                    assert (await cloud_unauth.get(f"/evidence/{ev_key}")).status_code == 401
                    ev_resp = await cloud_client.get(f"/evidence/{ev_key}")
                    assert ev_resp.status_code == 200
                    assert ev_resp.headers.get("content-type", "").startswith("image/jpeg")
                    assert ev_resp.content[:2] == b"\xff\xd8"
                    assert ev_resp.headers.get("x-content-type-options") == "nosniff"
                    assert "sandbox" in ev_resp.headers.get("content-security-policy", "")

                    # 5) Phase 2: Flush blank frames so parked track closes -> emb_f16_b64 + Re-ID search
                    blank = _make_painted_frame(None)
                    for step in range(1, 12):
                        sources["C01"].enqueue(
                            40 + step, base_ts_ms + 40_000 + step * 1000, blank
                        )

                    closed_uid: str | None = None
                    deadline = time.monotonic() + 15.0
                    while time.monotonic() < deadline:
                        tr_resp = await cloud_client.get(f"/api/v1/tracks/global/{park_gid}")
                        if tr_resp.status_code == 200:
                            lts = tr_resp.json().get("local_tracklets", [])
                            with_emb = [lt for lt in lts if lt.get("has_embedding") is True]
                            if with_emb:
                                closed_uid = with_emb[0]["tracklet_instance_uid"]
                                break
                        await asyncio.sleep(0.1)
                    assert closed_uid is not None, "Closed tracklet with emb_f16_b64 did not sync to Worker"

                    # Search Re-ID via server-side {tracklet_uid} lookup
                    reid_uid_resp = await cloud_client.post(
                        "/api/v1/search/reid",
                        json={"tracklet_uid": closed_uid, "top_k": 5},
                    )
                    assert reid_uid_resp.status_code == 200
                    uid_hits = reid_uid_resp.json().get("hits", [])
                    assert uid_hits and uid_hits[0]["global_id"] == park_gid
                    assert uid_hits[0]["score"] >= 0.99

                    # Search Re-ID via {emb_b64} payload
                    green_vec = np.zeros((512,), dtype=np.float32)
                    green_vec[0] = 1.0
                    reid_b64_resp = await cloud_client.post(
                        "/api/v1/search/reid",
                        json={
                            "emb_b64": encode_embedding_f16_b64(green_vec, expected_dim=512),
                            "cls_name": "car",
                            "top_k": 5,
                        },
                    )
                    assert reid_b64_resp.status_code == 200
                    b64_hits = reid_b64_resp.json().get("hits", [])
                    assert b64_hits and b64_hits[0]["global_id"] == park_gid

                    # 6) Phase 3: Create C01 (blue) & C02 (yellow) tracks, apply retroactive merge, verify alias
                    c01_blue = _make_painted_frame(_PixelRegionDetector._BOX_C01_MERGE, (220, 40, 20))
                    c02_yellow = _make_painted_frame(_PixelRegionDetector._BOX_C02_MERGE, (20, 210, 220))
                    merge_base_ts = base_ts_ms + 55_000
                    for idx in range(5):
                        sources["C01"].enqueue(50 + idx, merge_base_ts + idx * 200, c01_blue)
                        sources["C02"].enqueue(1 + idx, merge_base_ts + idx * 200, c02_yellow)

                    distinct_gids: list[str] = []
                    deadline = time.monotonic() + 12.0
                    while time.monotonic() < deadline:
                        trks = (await central_client.get("/api/v1/tracks/global")).json()["tracks"]
                        candidates = [
                            tr["global_id"]
                            for tr in trks
                            if tr["global_id"] != park_gid and not tr["global_id"].startswith(("C01:", "C02:"))
                        ]
                        if len(candidates) >= 2:
                            distinct_gids = sorted(candidates)
                            break
                        await asyncio.sleep(0.1)
                    assert len(distinct_gids) >= 2, f"Expected >=2 distinct tracks for merge, got {distinct_gids}"

                    target_gid, source_gid = distinct_gids[0], distinct_gids[1]
                    merged_ev = await asyncio.to_thread(
                        app.state.store.apply_retroactive_merge,
                        source_gid,
                        target_gid,
                        0.93,
                    )
                    assert merged_ev is not None
                    assert await app.state.cloud_sync.flush(timeout_sec=10.0)

                    # Worker GET /api/v1/tracks/global/{source_gid} must resolve to target_gid with merged cams
                    alias_ok = False
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline:
                        a_resp = await cloud_client.get(f"/api/v1/tracks/global/{source_gid}")
                        if a_resp.status_code == 200:
                            a_json = a_resp.json()
                            if (
                                a_json.get("global_id") == target_gid
                                and {"C01", "C02"}.issubset(set(a_json.get("cam_history") or []))
                            ):
                                alias_ok = True
                                break
                        await asyncio.sleep(0.1)
                    assert alias_ok, "Merged track alias or cam_history did not resolve to target_gid in Worker D1"

                    # 7) Phase 4: Operator Bearer PATCH /api/v1/alerts/:id
                    assert (
                        await cloud_unauth.patch(
                            f"/api/v1/alerts/{park_alert_id}",
                            json={"action": "ack", "note": "unauthorized"},
                        )
                    ).status_code == 401
                    patch_resp = await cloud_client.patch(
                        f"/api/v1/alerts/{park_alert_id}",
                        json={"action": "ack", "note": "Verified in M7 E2E"},
                    )
                    assert patch_resp.status_code == 200
                    patched = patch_resp.json()
                    assert patched["state"] == "ACKED"
                    assert patched["ack_note"] == "Verified in M7 E2E"

                    # 8) Phase 5: GrafanaOtlpExporter live Protobuf-JSON delivery
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not mock_otlp.requests:
                        await asyncio.sleep(0.1)
                    assert mock_otlp.requests, "GrafanaOtlpExporter did not deliver /v1/metrics batch"

                    otlp_payload = mock_otlp.requests[-1]
                    res_metrics = otlp_payload["resourceMetrics"][0]
                    svc_attr = next(
                        a for a in res_metrics["resource"]["attributes"] if a["key"] == "service.name"
                    )
                    assert svc_attr["value"]["stringValue"] == "edge-mtmc-central-e2e"
                    metrics_list = res_metrics["scopeMetrics"][0]["metrics"]
                    by_name = {m["name"]: m for m in metrics_list}
                    assert "cloud_sync_delivered_total" in by_name
                    delivered_metric = by_name["cloud_sync_delivered_total"]["sum"]
                    assert delivered_metric["aggregationTemporality"] == 2
                    assert delivered_metric["isMonotonic"] is True
                    dp = delivered_metric["dataPoints"][0]
                    assert isinstance(dp["asInt"], str) and int(dp["asInt"]) > 0
                    assert isinstance(dp["timeUnixNano"], str) and dp["timeUnixNano"].isdigit()
                    assert isinstance(dp["startTimeUnixNano"], str) and dp["startTimeUnixNano"].isdigit()
                    assert app.state.cloud_sync.failed_count == 0
        finally:
            worker_stop.set()
            await _stop_task(worker_task)
            with suppress(Exception):
                await asyncio.wait_for(worker.stop(), timeout=5.0)
            if server is not None:
                server.should_exit = True
            await _stop_task(server_task)
            if sock is not None:
                with suppress(OSError):
                    sock.close()
            await mock_otlp.stop()
            with suppress(Exception):
                nc = await nats.connect(
                    "nats://127.0.0.1:4222", allow_reconnect=False, connect_timeout=2.0
                )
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

    try:
        asyncio.run(run_e2e())
    finally:
        if worker_proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(worker_proc.pid, signal.SIGTERM)
            try:
                worker_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(worker_proc.pid, signal.SIGKILL)
                with suppress(subprocess.TimeoutExpired):
                    worker_proc.wait(timeout=3)
        with suppress(Exception):
            worker_log_fh.close()
