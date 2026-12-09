"""Live M6 v2 E2E integration test: Rust SCT EdgeWorker + EdgeCropServer + NATS + Qdrant + DecisionVerifier + WS."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import socket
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
import websockets

from central.api import create_app
from central.verifier import DecisionVerifierConfig
from edge.detectors.base import BaseDetector, empty_detection
from edge.main import EdgeWorker
from tracking.mtmc import (
    CameraTopology,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
    QdrantVectorGallery,
    SpatioTemporalGraph,
)
from tracking.reid.embedder import BaseReIDEmbedder
from tracking.reid.quality_gate import LazyQualityGate, QualityGateConfig
from tracking.sct.factory import create_tracker
from tracking.types import Detection, FramePacket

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


class _MockDecisionsServer:
    """In-process asyncio HTTP/1.1 mock implementing POST /v1beta/decisions."""

    def __init__(self, expected_api_key: str) -> None:
        self.expected_api_key = expected_api_key
        self.alert_requests: list[dict[str, Any]] = []
        self.tiebreak_requests: list[dict[str, Any]] = []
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

            if not req_line.startswith("POST /v1beta/decisions"):
                resp_body = json.dumps({"error": "not_found"}).encode("utf-8")
                self._write_json(writer, 404, "Not Found", resp_body)
                await writer.drain()
                return

            if headers.get("x-goog-api-key") != self.expected_api_key:
                resp_body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                self._write_json(writer, 401, "Unauthorized", resp_body)
                await writer.drain()
                return

            payload = json.loads(body_bytes.decode("utf-8"))
            questions = payload.get("questions") or {}
            input_blocks = payload.get("input") or []
            image_blocks = [b for b in input_blocks if isinstance(b, dict) and b.get("type") == "image"]
            for img_blk in image_blocks:
                raw_jpeg = base64.b64decode(img_blk["data"])
                assert raw_jpeg[:2] == b"\xff\xd8"

            if "is_real_violation" in questions:
                self.alert_requests.append(payload)
                reply = {
                    "answers": {
                        "is_real_violation": {"noul": 0.12, "confidence": 0.88},
                        "is_authorized_or_emergency": {"noul": 0.05, "confidence": 0.95},
                        "is_weather_or_shadow_artifact": {"noul": 0.10, "confidence": 0.90},
                        "severity": {"choice": "false_alarm", "confidence": 0.88},
                    }
                }
            elif "same_entity" in questions:
                self.tiebreak_requests.append(payload)
                reply = {
                    "answers": {
                        "same_entity": {"noul": 0.91, "confidence": 0.91},
                    }
                }
            else:
                reply = {"answers": {}}

            resp_body = json.dumps(reply).encode("utf-8")
            self._write_json(writer, 200, "OK", resp_body)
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
    """Thread-safe scripted BGR FrameSource fed dynamically during the live E2E test."""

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

    # (box_xyxy, probe_yx, color_predicate)
    _BOX_PARK_C01 = (956.0, 319.0, 1018.0, 359.0)  # foot (987, 359) -> world (92.46, 224.99)
    _BOX_TIE_C01 = (909.0, 551.0, 969.0, 591.0)    # foot (939, 591) -> world (92.00, 199.98)
    _BOX_TIE_C02 = (785.0, 725.0, 845.0, 765.0)    # foot (815, 765) -> world (92.00, 199.97)

    def warmup(self) -> None:
        return None

    def predict_batch(self, frames: list[np.ndarray]) -> list[Detection]:
        out: list[Detection] = []
        for frame in frames:
            boxes: list[list[float]] = []
            confs: list[float] = []
            cls_ids: list[int] = []

            # Green car on C01 (ILLEGAL_PARKING in np_north_approach)
            b, g, r = (int(v) for v in frame[339, 987])
            if g > 170 and b < 70 and r < 70:
                boxes.append(list(self._BOX_PARK_C01))
                confs.append(0.95)
                cls_ids.append(2)

            # Blue car on C01 (ambiguous tie-break candidate at world (92, 200))
            b, g, r = (int(v) for v in frame[571, 939])
            if b > 170 and g < 80 and r < 80:
                boxes.append(list(self._BOX_TIE_C01))
                confs.append(0.94)
                cls_ids.append(2)

            # Yellow car on C02 (ambiguous tie-break candidate at world (92, 200))
            b, g, r = (int(v) for v in frame[745, 815])
            if g > 170 and r > 170 and b < 70:
                boxes.append(list(self._BOX_TIE_C02))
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


class _ColorReIDEmbedder(BaseReIDEmbedder):
    """Derives deterministic 512-dim unit embeddings directly from BGR crop colors."""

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
                # Green parked car -> distinct axis 0
                embs[idx, 0] = 1.0
            elif mean_b > 150 and mean_g < 90 and mean_r < 90:
                # Blue C01 car -> axis 2
                embs[idx, 2] = 1.0
            elif mean_g > 150 and mean_r > 150 and mean_b < 90:
                # Yellow C02 car -> cosine=0.38 with blue C01 car (cost=0.62 in (0.55, 0.70])
                cos_val = 0.38
                embs[idx, 2] = cos_val
                embs[idx, 3] = math.sqrt(1.0 - cos_val * cos_val)
            else:
                embs[idx, 4] = 1.0
        return embs


def _make_painted_frame(box_xyxy: tuple[float, float, float, float], bgr: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    x1, y1, x2, y2 = (int(v) for v in box_xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)
    return frame


def test_m6_v2_rust_sct_crop_server_verifier_tiebreak_ws_e2e(tmp_path: Path) -> None:
    """Verify full M6 v2 stack end-to-end with zero skips and clean Qdrant/NATS teardown."""
    assert _is_tcp_reachable("127.0.0.1", 4222), "NATS (:4222) must be reachable for M6 E2E"
    assert _is_tcp_reachable("127.0.0.1", 6333), "Qdrant (:6333) must be reachable for M6 E2E"
    assert _TOPOLOGY_PATH.is_file(), f"Missing topology file: {_TOPOLOGY_PATH}"
    assert _RULES_PATH.is_file(), f"Missing rules file: {_RULES_PATH}"

    suffix = uuid.uuid4().hex[:8]
    collection_name = f"test_m6_{suffix}"
    stream_name = f"M6_IT_{suffix}"
    subject_prefix = f"m6_it_{suffix}"
    sqlite_path = tmp_path / "m6_e2e.db"
    crop_token = f"m6-crop-{suffix}"
    gemini_key = f"m6-gemini-{suffix}"

    topology = CameraTopology.from_yaml(_TOPOLOGY_PATH)
    sources: dict[str, _ScriptedFrameSource] = {}

    def _source_factory(cam_id: str, _url: str, _timeout: int, _log: Any) -> _ScriptedFrameSource:
        src = _ScriptedFrameSource(cam_id, fps=10.0)
        sources[cam_id] = src
        return src

    async def run_e2e() -> None:
        mock_decisions = _MockDecisionsServer(expected_api_key=gemini_key)
        await mock_decisions.start()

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
            reid_embedder=_ColorReIDEmbedder(),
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
        assert worker._trackers["C01"].backend == "rust"  # type: ignore[attr-defined]
        assert worker._trackers["C02"].backend == "rust"  # type: ignore[attr-defined]

        worker_stop = asyncio.Event()
        worker_task = asyncio.create_task(worker.run(stop_event=worker_stop))

        sock: socket.socket | None = None
        server: uvicorn.Server | None = None
        server_task: asyncio.Task[None] | None = None
        ws_stop = asyncio.Event()
        ws_task: asyncio.Task[None] | None = None
        ws_merged_events: list[dict[str, Any]] = []

        async def _stop_task(task: asyncio.Task[None] | None) -> None:
            if task is None:
                return
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(task, timeout=5.0)
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, TimeoutError):
                    await asyncio.wait_for(task, timeout=1.0)

        async def _ws_reader(ws_url: str) -> None:
            async with websockets.connect(ws_url) as ws:
                while not ws_stop.is_set():
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                    except TimeoutError:
                        continue
                    data = json.loads(raw_msg)
                    merged = data.get("merged_events") or []
                    if merged:
                        ws_merged_events.extend(merged)

        try:
            assert gallery.connect(), "Expected live QdrantVectorGallery connection"

            # Wait for EdgeWorker + EdgeCropServer to bind ephemeral port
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
            async with httpx.AsyncClient(base_url=crop_base_url, timeout=5.0) as crop_client:
                h_resp = await crop_client.get("/health")
                assert h_resp.status_code == 200
                assert h_resp.json()["status"] == "ok"

            verifier_cfg = DecisionVerifierConfig(
                enabled=True,
                provider="gemini_decisions",
                gemini_api_key=gemini_key,
                gemini_base_url=mock_decisions.base_url,
                gemini_model="gemini-decision-1",
                gemini_is_free_tier=True,
                privacy_mode="strict",
                allow_public_demo=True,
                edge_crop_urls=crop_base_url,
                edge_crop_token=crop_token,
                timeout_sec=5.0,
                poll_interval_sec=0.05,
                tiebreak_accept_threshold=0.70,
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
                verifier_config=verifier_cfg,
                go2rtc_internal_url="http://127.0.0.1:19999",  # unattached upstream
            )
            sock, central_port = _bind_ephemeral_socket()
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=central_port, log_level="warning")
            )
            server_task = asyncio.create_task(server.serve(sockets=[sock]))

            central_base = f"http://127.0.0.1:{central_port}"
            ws_url = f"ws://127.0.0.1:{central_port}/ws/live-map"

            async with (
                httpx.AsyncClient(base_url=central_base, timeout=5.0) as central_client,
                httpx.AsyncClient(
                    base_url=crop_base_url,
                    timeout=5.0,
                    headers={"X-Edge-Crop-Token": crop_token},
                ) as crop_client,
            ):
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if server.started:
                        resp = await central_client.get("/health")
                        if resp.status_code == 200 and resp.json()["status"] == "ok":
                            break
                    await asyncio.sleep(0.05)
                else:
                    raise AssertionError("Central server failed to become healthy")

                # 1) Verify UI config & graceful /go2rtc error envelope when upstream is down
                ui_cfg_resp = await central_client.get("/api/v1/ui/config")
                assert ui_cfg_resp.status_code == 200
                ui_cfg = ui_cfg_resp.json()
                assert ui_cfg["go2rtc_url"] == "/go2rtc"
                assert ui_cfg["tier2_verifier_enabled"] is True
                assert ui_cfg["tier2_provider"] == "gemini_decisions"
                assert ui_cfg["privacy_mode"] == "strict"

                go2rtc_resp = await central_client.get("/go2rtc/api/frame.jpeg", params={"src": "C01"})
                assert go2rtc_resp.status_code in (502, 503)
                assert go2rtc_resp.json()["error"]["code"] == "CV_API_004"

                # Connect WS listener before triggering events
                ws_task = asyncio.create_task(_ws_reader(ws_url))
                await asyncio.sleep(0.2)

                # ------------------------------------------------------------------
                # 2) Phase 1: Edge Rust SCT -> C01 ILLEGAL_PARKING -> EdgeCropServer
                #    -> DecisionVerifier suppresses alert to FALSE_POSITIVE!
                # ------------------------------------------------------------------
                base_ts_ms = int(time.time() * 1000) - 50_000
                park_frame = _make_painted_frame(_PixelRegionDetector._BOX_PARK_C01, (20, 210, 30))
                for fid in range(1, 41):
                    sources["C01"].enqueue(fid, base_ts_ms + fid * 1000, park_frame)

                # Wait for all C01 Phase-1 frames to drain
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if sources["C01"].pending_count() == 0:
                        break
                    await asyncio.sleep(0.05)

                # Wait for DecisionVerifier to suppress the ILLEGAL_PARKING alert
                suppressed_alert: dict[str, Any] | None = None
                deadline = time.monotonic() + 12.0
                while time.monotonic() < deadline:
                    al_json = (
                        await central_client.get("/api/v1/alerts", params={"rule_type": "ILLEGAL_PARKING"})
                    ).json()
                    if al_json["total"] >= 1:
                        cand_alert = al_json["alerts"][0]
                        verdict = cand_alert.get("evidence_meta", {}).get("tier2_verdict")
                        if cand_alert["state"] == "FALSE_POSITIVE" and isinstance(verdict, dict):
                            suppressed_alert = cand_alert
                            break
                    await asyncio.sleep(0.1)
                assert suppressed_alert is not None, "ILLEGAL_PARKING was not suppressed by DecisionVerifier"

                verdict_meta = suppressed_alert["evidence_meta"]["tier2_verdict"]
                assert verdict_meta["decision"] == "suppressed"
                assert verdict_meta["noul"] == 0.12
                assert verdict_meta["confidence"] == 0.88
                assert verdict_meta["severity_choice"] == "false_alarm"
                assert len(mock_decisions.alert_requests) >= 1

                # Verify SQLite WAL persisted FALSE_POSITIVE + tier2_verdict
                db_alerts, db_total = app.state.db.list_alerts(rule_type="ILLEGAL_PARKING")
                assert db_total == 1
                assert db_alerts[0].state == "FALSE_POSITIVE"
                assert db_alerts[0].evidence_meta["tier2_verdict"]["decision"] == "suppressed"

                # Verify EdgeCropServer live endpoints directly (latest, exact frame_id=2, and 404s)
                park_local_id = int(suppressed_alert["evidence_meta"]["local_id"])
                r_latest = await crop_client.get(f"/edge/crops/C01/{park_local_id}/latest")
                assert r_latest.status_code == 200
                assert r_latest.headers["content-type"].startswith("image/jpeg")
                assert r_latest.content[:2] == b"\xff\xd8"

                r_exact = await crop_client.get(f"/edge/crops/C01/{park_local_id}/2")
                assert r_exact.status_code == 200
                assert r_exact.headers["content-type"].startswith("image/jpeg")
                assert r_exact.content[:2] == b"\xff\xd8"

                r_miss_track = await crop_client.get("/edge/crops/C01/999999/latest")
                assert r_miss_track.status_code == 404
                r_miss_frame = await crop_client.get(f"/edge/crops/C01/{park_local_id}/999999")
                assert r_miss_frame.status_code == 404
                async with httpx.AsyncClient(base_url=crop_base_url, timeout=5.0) as unauth_crop:
                    r_unauth = await unauth_crop.get(f"/edge/crops/C01/{park_local_id}/latest")
                    assert r_unauth.status_code == 401

                # ------------------------------------------------------------------
                # 3) Phase 2: Ambiguous MTMC Tie-Breaker (C01 + C02, cost=0.62 in (0.55, 0.70])
                #    -> DecisionVerifier same_entity=0.91 -> apply_retroactive_merge
                #    -> WS /ws/live-map receives global_id.merged!
                # ------------------------------------------------------------------
                c01_tie_frame = _make_painted_frame(_PixelRegionDetector._BOX_TIE_C01, (220, 40, 20))
                for i in range(6):
                    sources["C01"].enqueue(41 + i, base_ts_ms + 45_000 + i * 200, c01_tie_frame)

                # Wait until C01's second tracklet gets its global_id in Central (separate from parked car)
                c01_tie_gid: str | None = None
                park_gid = suppressed_alert["global_id"]
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    trks = (await central_client.get("/api/v1/tracks/global")).json()["tracks"]
                    for tr in trks:
                        if (
                            tr["global_id"] != park_gid
                            and "C01" in tr.get("cam_history", [])
                            and not tr["global_id"].startswith("C01:")
                        ):
                            c01_tie_gid = tr["global_id"]
                            break
                    if c01_tie_gid is not None:
                        break
                    await asyncio.sleep(0.1)
                assert c01_tie_gid is not None, "C01 tie-break candidate tracklet did not receive a global_id"

                # Now feed C02 overlapping car with yellow crop (cosine=0.38 -> cost=0.62)
                c02_tie_frame = _make_painted_frame(_PixelRegionDetector._BOX_TIE_C02, (20, 210, 220))
                for i in range(6):
                    sources["C02"].enqueue(1 + i, base_ts_ms + 46_000 + i * 200, c02_tie_frame)

                # Wait for DecisionVerifier tie-break call, retroactive merge, and WS merged_events
                deadline = time.monotonic() + 12.0
                merged_ev: dict[str, Any] | None = None
                while time.monotonic() < deadline:
                    for ev in ws_merged_events:
                        if ev.get("event_type") == "global_id.merged":
                            merged_ev = ev
                            break
                    if merged_ev is not None:
                        break
                    await asyncio.sleep(0.1)
                assert merged_ev is not None, "WS /ws/live-map did not receive global_id.merged"
                assert len(mock_decisions.tiebreak_requests) >= 1
                assert len([b for b in mock_decisions.tiebreak_requests[0]["input"] if b.get("type") == "image"]) == 2
                assert merged_ev["confidence"] == 0.91

                target_gid = merged_ev["target_global_id"]
                source_gid = merged_ev["source_global_id"]
                assert target_gid != source_gid

                # Verify TrackStore & REST reflect unified tracklets across C01 and C02
                detail_resp = await central_client.get(f"/api/v1/tracks/global/{target_gid}")
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                assert {lt["cam_id"] for lt in detail["local_tracklets"]} == {"C01", "C02"}

                # Old source_global_id resolves cleanly via alias to target_gid
                alias_resp = await central_client.get(f"/api/v1/tracks/global/{source_gid}")
                assert alias_resp.status_code == 200
                assert alias_resp.json()["global_id"] == target_gid

                # Verify SQLite global_tracks unified target_gid and resolves source_gid alias
                db_target = app.state.db.get_global_track(target_gid)
                db_alias = app.state.db.get_global_track(source_gid)
                assert db_target is not None and db_target["global_id"] == target_gid
                assert db_alias is not None and db_alias["global_id"] == target_gid

                # Verify Qdrant points for the merged tracklets are all rebound to target_gid
                assert gallery.is_healthy is True
                from qdrant_client import QdrantClient

                qc = QdrantClient(url="http://127.0.0.1:6333", timeout=15.0, check_compatibility=False)
                try:
                    pts, _ = qc.scroll(collection_name=collection_name, limit=50, with_payload=True)
                    gids_for_tie = {
                        p.payload["global_id"]
                        for p in pts
                        if p.payload and p.payload.get("global_id") in (source_gid, target_gid)
                    }
                    assert gids_for_tie == {target_gid}
                finally:
                    qc.close()
        finally:
            ws_stop.set()
            await _stop_task(ws_task)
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
            await mock_decisions.stop()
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

    asyncio.run(run_e2e())
