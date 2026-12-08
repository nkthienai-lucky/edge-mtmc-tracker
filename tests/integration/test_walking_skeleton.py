"""End-to-end Walking Skeleton integration tests (MediaMTX -> EdgeWorker -> NATS -> Central)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import time
import uuid
from contextlib import suppress
from pathlib import Path

import httpx
import nats
import numpy as np
import pytest
import torch
import uvicorn
import websockets

from central.api import create_app
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.detectors.ultralytics_detector import UltralyticsDetector
from edge.main import EdgeWorker
from eval.generate_sample_clips import generate_colored_box_clip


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


def _spawn_ffmpeg_rtsp(clip_path: Path, rtsp_url: str) -> subprocess.Popen[bytes]:
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-re",
        "-stream_loop",
        "-1",
        "-fflags",
        "+genpts",
        "-i",
        str(clip_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "15",
        "-bf",
        "0",
        "-f",
        "rtsp",
        "-rtsp_transport",
        "tcp",
        rtsp_url,
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _stop_process(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)


def test_walking_skeleton_2cam_rtsp_nats_central_and_eviction(tmp_path: Path) -> None:
    if not _is_tcp_reachable("127.0.0.1", 8554) or not _is_tcp_reachable("127.0.0.1", 4222):
        pytest.skip(
            "MediaMTX (:8554) or NATS (:4222) not reachable; start with: "
            "docker compose -f ops/docker-compose.yml up -d mediamtx nats"
        )
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not found in PATH")

    clip_cam01 = tmp_path / "cam_01.mp4"
    clip_cam02 = tmp_path / "cam_02.mp4"
    generate_colored_box_clip(clip_cam01, width=320, height=240, fps=15, duration_sec=4.0, color_bgr=(0, 255, 0))
    generate_colored_box_clip(clip_cam02, width=320, height=240, fps=15, duration_sec=4.0, color_bgr=(0, 180, 255))

    suffix = uuid.uuid4().hex[:8]
    stream_name = f"MTMC_IT_{suffix}"
    subject_prefix = f"mtmc_it_{suffix}"

    async def run_e2e() -> None:
        app = create_app(
            nats_url="nats://127.0.0.1:4222",
            stream_name=stream_name,
            subject_prefix=subject_prefix,
            track_ttl_ms=2000,
            cleanup_interval_sec=0.5,
            enable_nats=True,
        )
        sock, port = _bind_ephemeral_socket()
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        server_task = asyncio.create_task(server.serve(sockets=[sock]))

        worker = EdgeWorker(
            cameras=[
                {"cam_id": "cam_01", "rtsp_url": "rtsp://127.0.0.1:8554/cam_01"},
                {"cam_id": "cam_02", "rtsp_url": "rtsp://127.0.0.1:8554/cam_02"},
            ],
            detector=ColorBoxDetector(),
            nats_url="nats://127.0.0.1:4222",
            stream_name=stream_name,
            subject_prefix=subject_prefix,
            target_fps=15.0,
            publish_hz=5.0,
            read_timeout_ms=1500,
            metrics_port=None,
        )
        worker_stop = asyncio.Event()
        worker_task: asyncio.Task[None] | None = None
        ffmpeg_procs: list[subprocess.Popen[bytes]] = []

        async def _stop_task(task: asyncio.Task[None]) -> None:
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(task, timeout=5.0)
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, TimeoutError):
                    await asyncio.wait_for(task, timeout=1.0)

        try:
            # Wait for Central server + NATS health == 200
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=2.0) as client:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if server.started:
                        resp = await client.get("/health")
                        if resp.status_code == 200 and resp.json()["status"] == "ok":
                            break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("Central server failed to reach healthy /health 200")

                ffmpeg_procs.append(_spawn_ffmpeg_rtsp(clip_cam01, "rtsp://127.0.0.1:8554/cam_01"))
                ffmpeg_procs.append(_spawn_ffmpeg_rtsp(clip_cam02, "rtsp://127.0.0.1:8554/cam_02"))
                await asyncio.sleep(0.5)
                for proc in ffmpeg_procs:
                    if proc.poll() is not None:
                        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                        raise AssertionError(f"ffmpeg exited early ({proc.returncode}): {stderr}")

                worker_task = asyncio.create_task(worker.run(stop_event=worker_stop))

                # Wait until both cam_01 and cam_02 appear with non-empty world_path
                tracks_by_cam: dict[str, dict[str, object]] = {}
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    resp = await client.get("/api/v1/tracks/global")
                    assert resp.status_code == 200
                    tracks = resp.json()["tracks"]
                    tracks_by_cam = {}
                    for trk in tracks:
                        for cam in trk.get("cam_history", []):
                            if trk.get("world_path"):
                                tracks_by_cam[cam] = trk
                    if {"cam_01", "cam_02"}.issubset(tracks_by_cam):
                        break
                    await asyncio.sleep(0.2)
                else:
                    raise AssertionError(
                        f"Timed out waiting for cam_01 and cam_02 tracks; saw {list(tracks_by_cam)}"
                    )

                assert len(tracks_by_cam["cam_01"]["world_path"][0]) == 2  # type: ignore[index]
                assert len(tracks_by_cam["cam_02"]["world_path"][0]) == 2  # type: ignore[index]

                # Verify WS /ws/live-map delivers trail snapshots for both cameras
                ws_cams: set[str] = set()
                async with websockets.connect(f"ws://127.0.0.1:{port}/ws/live-map") as ws:
                    ws_deadline = time.monotonic() + 5.0
                    while time.monotonic() < ws_deadline:
                        raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        snap = json.loads(raw)
                        for item in snap.get("active_tracks", []):
                            if item.get("trail"):
                                ws_cams.add(item["cam_id"])
                        if {"cam_01", "cam_02"}.issubset(ws_cams):
                            break
                assert {"cam_01", "cam_02"}.issubset(ws_cams)

                # Stop both ffmpeg streams and verify tracks evict within 4s
                for proc in ffmpeg_procs:
                    _stop_process(proc)

                evict_deadline = time.monotonic() + 4.0
                while time.monotonic() < evict_deadline:
                    resp = await client.get("/api/v1/tracks/global")
                    assert resp.status_code == 200
                    if resp.json()["tracks"] == []:
                        break
                    await asyncio.sleep(0.2)
                else:
                    final_tracks = (await client.get("/api/v1/tracks/global")).json()["tracks"]
                    raise AssertionError(f"Tracks did not evict within 4s: {final_tracks}")
        finally:
            for proc in ffmpeg_procs:
                with suppress(OSError, subprocess.SubprocessError):
                    _stop_process(proc)
            worker_stop.set()
            try:
                if worker_task is not None:
                    await _stop_task(worker_task)
                with suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(worker.stop(), timeout=2.0)
            finally:
                try:
                    server.should_exit = True
                    await _stop_task(server_task)
                finally:
                    with suppress(OSError):
                        sock.close()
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

    asyncio.run(run_e2e())


@pytest.mark.gpu
def test_ultralytics_detector_gpu_smoke() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    weights_path = Path("models/yolo11s.pt")
    if not weights_path.is_file() and os.environ.get("RUN_YOLO_DOWNLOAD", "0") != "1":
        pytest.skip("models/yolo11s.pt not present locally; set RUN_YOLO_DOWNLOAD=1 to download")

    detector = UltralyticsDetector(model_path=weights_path, device="cuda:0", use_half=True)
    detector.warmup()
    img1 = np.zeros((480, 640, 3), dtype=np.uint8)
    img2 = np.full((480, 640, 3), 128, dtype=np.uint8)
    detections = detector.predict_batch([img1, img2])
    assert len(detections) == 2
    for det in detections:
        assert det.xyxy.ndim == 2 and det.xyxy.shape[1] == 4
        assert det.conf.ndim == 1
        assert det.cls_id.ndim == 1
