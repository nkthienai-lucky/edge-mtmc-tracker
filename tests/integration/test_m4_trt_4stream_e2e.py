"""Live 4-stream TensorRT FP16 + FFmpeg NVDEC + NATS + Qdrant E2E integration test."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import nats
import pytest
import torch
import uvicorn
import yaml

from central.api import create_app
from common.trt_runtime import meta_path_for_engine, read_gpu_device_vram_mb
from edge.detectors.trt_detector import TrtDetector
from edge.ingest import FFmpegNVDECRTSPSource
from edge.main import EdgeWorker
from tracking.mtmc import (
    CameraTopology,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
    QdrantVectorGallery,
    SpatioTemporalGraph,
)
from tracking.reid.embedder import TrtReIDEmbedder

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CAM_IDS = ("C01", "C02", "C03", "C04")
_VRAM_BUDGET_MB = 6656.0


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


def _probe_rtsp_ready(rtsp_url: str, timeout_sec: float = 2.0) -> bool:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-rtsp_transport",
        "tcp",
        "-timeout",
        str(int(timeout_sec * 1_000_000)),
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        rtsp_url,
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec + 1.5,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    if res.returncode != 0:
        return False
    try:
        payload = json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        return False
    streams = payload.get("streams")
    return isinstance(streams, list) and len(streams) > 0


def _spawn_stream_demo(stream_script: Path, log_path: Path) -> subprocess.Popen[bytes]:
    stream_env = {**os.environ, "RTSP_BASE": "rtsp://127.0.0.1:8554"}
    with log_path.open("wb") as log_fh:
        return subprocess.Popen(
            ["bash", str(stream_script), "--cams", "4"],
            cwd=str(_REPO_ROOT),
            env=stream_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log_fh,
            start_new_session=True,
        )


def _stop_process_group(proc: subprocess.Popen[bytes], pgid: int | None) -> None:
    if proc.poll() is not None:
        return
    if pgid is not None:
        with suppress(ProcessLookupError, OSError):
            os.killpg(pgid, signal.SIGTERM)
    else:
        with suppress(ProcessLookupError, OSError):
            proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        if pgid is not None:
            with suppress(ProcessLookupError, OSError):
                os.killpg(pgid, signal.SIGKILL)
        else:
            with suppress(ProcessLookupError, OSError):
                proc.kill()
        with suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=3.0)


def _extract_prom_scalar(metrics_text: str, metric_name: str) -> float | None:
    pattern = re.compile(rf"^{re.escape(metric_name)}\s+([0-9eE.+\-]+)$", re.MULTILINE)
    match = pattern.search(metrics_text)
    if match is None:
        return None
    return float(match.group(1))


def _check_prerequisites() -> tuple[Path, Path, Path, Path, Path]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} not found in PATH")

    det_engine = _REPO_ROOT / "models/yolo11s_fp16_b4.engine"
    reid_engine = _REPO_ROOT / "models/resnet34_veri776_fp16.engine"
    for engine_path in (det_engine, reid_engine):
        if not engine_path.is_file():
            pytest.skip(f"Missing TensorRT engine {engine_path}; build engines in Task 7")
        meta_path = meta_path_for_engine(engine_path)
        if not meta_path.is_file():
            pytest.skip(f"Missing TensorRT engine metadata {meta_path}; build engines in Task 7")

    synth_dir = _REPO_ROOT / "data/prepared/synthehicle/Town01-O-day"
    topology_path = synth_dir / "topology.yaml"
    if not topology_path.is_file():
        pytest.skip(f"Missing Synthehicle topology at {topology_path}")
    for cam_id in _CAM_IDS:
        clip_path = synth_dir / cam_id / "video.mp4"
        if not clip_path.is_file():
            pytest.skip(f"Missing Synthehicle clip {clip_path}")

    mediamtx_cfg_path = _REPO_ROOT / "ops/mediamtx.yml"
    if not mediamtx_cfg_path.is_file():
        pytest.skip(f"Missing MediaMTX config {mediamtx_cfg_path}")
    mediamtx_cfg = yaml.safe_load(mediamtx_cfg_path.read_text(encoding="utf-8")) or {}
    mediamtx_paths = mediamtx_cfg.get("paths") or {}
    missing_paths = [cam_id for cam_id in _CAM_IDS if cam_id not in mediamtx_paths]
    if missing_paths:
        pytest.skip(f"ops/mediamtx.yml missing RTSP paths {missing_paths}")

    edge_cfg_path = _REPO_ROOT / "configs/edge/sim_4cam_trt_fp16.yaml"
    stream_script = _REPO_ROOT / "ops/stream_demo.sh"
    if not edge_cfg_path.is_file() or not stream_script.is_file():
        pytest.skip("Missing sim_4cam_trt_fp16.yaml or ops/stream_demo.sh")

    if (
        not _is_tcp_reachable("127.0.0.1", 8554)
        or not _is_tcp_reachable("127.0.0.1", 4222)
        or not _is_tcp_reachable("127.0.0.1", 6333)
    ):
        pytest.skip(
            "MediaMTX (:8554), NATS (:4222), or Qdrant (:6333) not reachable; start with: "
            "docker compose -f ops/docker-compose.yml --profile mtmc up -d mediamtx nats qdrant"
        )

    return det_engine, reid_engine, topology_path, edge_cfg_path, stream_script


@pytest.mark.gpu
def test_m4_trt_4stream_rtsp_nvdec_nats_qdrant_e2e(tmp_path: Path) -> None:
    """Verify live 4-stream C01..C04 RTSP->NVDEC->TRT->NATS->Central->Qdrant pipeline."""
    det_engine, reid_engine, topology_path, edge_cfg_path, stream_script = _check_prerequisites()

    suffix = uuid.uuid4().hex[:8]
    collection_name = f"test_m4_trt_{suffix}"
    stream_name = f"MTMC_M4_IT_{suffix}"
    subject_prefix = f"mtmc_m4_it_{suffix}"

    raw_cfg: dict[str, Any] = yaml.safe_load(edge_cfg_path.read_text(encoding="utf-8"))
    raw_cfg["nats"]["url"] = "nats://127.0.0.1:4222"
    raw_cfg["nats"]["stream_name"] = stream_name
    raw_cfg["nats"]["subject_prefix"] = subject_prefix
    raw_cfg["detector"]["model_path"] = str(det_engine)
    raw_cfg["reid"]["model_path"] = str(reid_engine)
    raw_cfg["topology_path"] = str(topology_path)
    raw_cfg["cameras"] = [
        {"cam_id": cam_id, "rtsp_url": f"rtsp://127.0.0.1:8554/{cam_id}"}
        for cam_id in _CAM_IDS
    ]
    isolated_cfg_path = tmp_path / "sim_4cam_trt_fp16_it.yaml"
    isolated_cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    topology = CameraTopology.from_yaml(topology_path)

    async def run_e2e() -> None:
        gallery: QdrantVectorGallery | None = None
        sock: socket.socket | None = None
        server: uvicorn.Server | None = None
        server_task: asyncio.Task[None] | None = None
        worker: EdgeWorker | None = None
        worker_stop = asyncio.Event()
        worker_task: asyncio.Task[None] | None = None
        stream_proc: subprocess.Popen[bytes] | None = None
        stream_pgid: int | None = None
        stream_log_path = tmp_path / "stream_demo.log"

        async def _stop_task(task: asyncio.Task[None]) -> None:
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(task, timeout=5.0)
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, TimeoutError):
                    await asyncio.wait_for(task, timeout=1.0)

        try:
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
                track_ttl_ms=60_000,
                cleanup_interval_sec=1.0,
                enable_nats=True,
                topology_path=topology_path,
                associator=associator,
            )

            sock, central_port = _bind_ephemeral_socket()
            config = uvicorn.Config(app, host="127.0.0.1", port=central_port, log_level="warning")
            server = uvicorn.Server(config)

            worker = EdgeWorker.from_config(isolated_cfg_path, metrics_port_override=0)
            assert isinstance(worker._detector, TrtDetector)
            assert isinstance(worker._reid_embedder, TrtReIDEmbedder)
            assert all(isinstance(src, FFmpegNVDECRTSPSource) for src in worker._sources.values())

            assert gallery.connect(), "Expected live QdrantVectorGallery connection to be healthy"
            assert gallery.is_healthy

            server_task = asyncio.create_task(server.serve(sockets=[sock]))
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{central_port}",
                timeout=5.0,
            ) as client:
                health_deadline = time.monotonic() + 10.0
                while time.monotonic() < health_deadline:
                    if server_task.done():
                        await server_task
                        raise AssertionError("Central server exited unexpectedly during startup")
                    if server.started:
                        resp = await client.get("/health")
                        if resp.status_code == 200 and resp.json().get("status") == "ok":
                            break
                    await asyncio.sleep(0.1)
                else:
                    raise AssertionError("Central server failed to reach healthy /health 200")

                stream_proc = await asyncio.to_thread(
                    _spawn_stream_demo, stream_script, stream_log_path
                )
                stream_pgid = stream_proc.pid

                # Wait until all 4 RTSP streams C01..C04 are live, failing fast if MediaMTX rejects.
                ready_cams: set[str] = set()
                rtsp_deadline = time.monotonic() + 15.0
                while time.monotonic() < rtsp_deadline:
                    if stream_proc.poll() is not None:
                        err_text = (
                            stream_log_path.read_text(encoding="utf-8", errors="replace")
                            if stream_log_path.is_file()
                            else ""
                        )
                        if any(
                            tok in err_text.lower()
                            for tok in (
                                "404 not found",
                                "server returned 404",
                                "path is not configured",
                            )
                        ):
                            pytest.skip(
                                "MediaMTX (:8554) rejected C01..C04 RTSP paths; recreate "
                                "mediamtx container with updated ops/mediamtx.yml"
                            )
                        raise AssertionError(
                            f"ops/stream_demo.sh exited early ({stream_proc.returncode}): "
                            f"{err_text[-800:]}"
                        )
                    for cam_id in _CAM_IDS:
                        if cam_id not in ready_cams and await asyncio.to_thread(
                            _probe_rtsp_ready, f"rtsp://127.0.0.1:8554/{cam_id}"
                        ):
                            ready_cams.add(cam_id)
                    if len(ready_cams) == len(_CAM_IDS):
                        break
                    await asyncio.sleep(0.25)
                else:
                    err_text = (
                        stream_log_path.read_text(encoding="utf-8", errors="replace")
                        if stream_log_path.is_file()
                        else ""
                    )
                    raise AssertionError(
                        f"Timed out waiting for RTSP paths C01..C04; ready={sorted(ready_cams)}; "
                        f"log={err_text[-800:]}"
                    )

                worker_task = asyncio.create_task(worker.run(stop_event=worker_stop))

                peak_vram_mb = read_gpu_device_vram_mb()
                seen_update_cams: set[str] = set()
                seen_keyframe_cams: set[str] = set()
                seen_world_cams: set[str] = set()
                seen_world_path_cams: set[str] = set()
                last_health: dict[str, Any] = {}

                e2e_deadline = time.monotonic() + 30.0
                while time.monotonic() < e2e_deadline:
                    if worker_task.done():
                        await worker_task
                        raise AssertionError("EdgeWorker exited unexpectedly during live E2E run")
                    if stream_proc.poll() is not None:
                        err_text = (
                            stream_log_path.read_text(encoding="utf-8", errors="replace")
                            if stream_log_path.is_file()
                            else ""
                        )
                        raise AssertionError(
                            f"ops/stream_demo.sh exited mid-run ({stream_proc.returncode}): "
                            f"{err_text[-800:]}"
                        )

                    peak_vram_mb = max(peak_vram_mb, read_gpu_device_vram_mb())
                    health_resp = await client.get("/health")
                    assert health_resp.status_code == 200
                    last_health = health_resp.json()

                    tracks_resp = await client.get("/api/v1/tracks/global", params={"status": "all"})
                    assert tracks_resp.status_code == 200
                    tracks = tracks_resp.json()["tracks"]

                    for trk in tracks:
                        assert trk["coord_space"] == "world", (
                            f"Expected coord_space='world', got {trk}"
                        )
                        if trk.get("world_path"):
                            for pt in trk["world_path"]:
                                assert len(pt) == 2
                        detail_resp = await client.get(
                            f"/api/v1/tracks/global/{trk['global_id']}"
                        )
                        if detail_resp.status_code == 404:
                            continue
                        assert detail_resp.status_code == 200, detail_resp.text
                        detail = detail_resp.json()
                        for local_trk in detail.get("local_tracklets", []):
                            cam_id = local_trk["cam_id"]
                            seen_update_cams.add(cam_id)
                            if local_trk["coord_space"] == "world":
                                seen_world_cams.add(cam_id)
                                wp = local_trk.get("world_path") or []
                                if len(wp) > 0:
                                    assert all(len(pt) == 2 for pt in wp)
                                    seen_world_path_cams.add(cam_id)
                            if local_trk["keyframe_count"] > 0:
                                seen_keyframe_cams.add(cam_id)

                    if (
                        last_health.get("status") == "ok"
                        and last_health.get("gallery_size", 0) > 0
                        and set(_CAM_IDS).issubset(seen_update_cams)
                        and set(_CAM_IDS).issubset(seen_world_cams)
                        and set(_CAM_IDS).issubset(seen_world_path_cams)
                        and set(_CAM_IDS).issubset(seen_keyframe_cams)
                    ):
                        break

                    await asyncio.sleep(0.5)
                else:
                    raise AssertionError(
                        "Timed out waiting for all 4 cameras C01..C04 in Central updates & "
                        f"keyframes: updates={sorted(seen_update_cams)}, "
                        f"world={sorted(seen_world_cams)}, "
                        f"keyframes={sorted(seen_keyframe_cams)}, "
                        f"health={last_health}"
                    )

                assert last_health["status"] == "ok"
                assert last_health["nats_connected"] is True
                assert last_health["gallery_size"] > 0
                assert not any(
                    src.using_opencv_fallback
                    for src in worker._sources.values()
                    if isinstance(src, FFmpegNVDECRTSPSource)
                ), "Expected FFmpegNVDECRTSPSource to decode without OpenCV fallback"

                central_metrics_resp = await client.get("/metrics")
                assert central_metrics_resp.status_code == 200
                central_metrics_text = central_metrics_resp.text
                kf_count = _extract_prom_scalar(
                    central_metrics_text, "mtmc_keyframe_process_duration_seconds_count"
                )
                assert kf_count is not None and kf_count > 0.0
                nats_consumed = _extract_prom_scalar(
                    central_metrics_text, "nats_messages_consumed_total"
                )
                assert nats_consumed is not None and nats_consumed > 0.0

                edge_metrics_port = worker.metrics_port
                assert edge_metrics_port is not None and edge_metrics_port > 0
                async with httpx.AsyncClient(
                    base_url=f"http://127.0.0.1:{edge_metrics_port}",
                    timeout=5.0,
                ) as edge_client:
                    edge_metrics_resp = await edge_client.get("/metrics")
                    assert edge_metrics_resp.status_code == 200
                    for cam_id in _CAM_IDS:
                        fps_match = re.search(
                            rf'^edge_fps\{{cam_id="{re.escape(cam_id)}"\}}\s+([0-9eE.+\-]+)$',
                            edge_metrics_resp.text,
                            re.MULTILINE,
                        )
                        assert fps_match is not None, (
                            f"Missing edge_fps metric for {cam_id} in {edge_metrics_resp.text}"
                        )
                        assert float(fps_match.group(1)) > 0.0, (
                            f"Expected edge_fps > 0.0 for {cam_id}, got {fps_match.group(1)}"
                        )

                current_vram_mb = read_gpu_device_vram_mb()
                peak_vram_mb = max(peak_vram_mb, current_vram_mb)
                assert 0.0 < peak_vram_mb < _VRAM_BUDGET_MB, (
                    f"Peak GPU device VRAM {peak_vram_mb:.1f} MiB exceeded {_VRAM_BUDGET_MB} MiB"
                )
        finally:
            worker_stop.set()
            try:
                if worker_task is not None:
                    await _stop_task(worker_task)
                if worker is not None:
                    with suppress(asyncio.CancelledError, Exception):
                        await asyncio.wait_for(worker.stop(), timeout=5.0)
            finally:
                try:
                    if stream_proc is not None:
                        _stop_process_group(stream_proc, stream_pgid)
                finally:
                    try:
                        if server_task is not None:
                            if server is not None:
                                server.should_exit = True
                            await _stop_task(server_task)
                    finally:
                        if sock is not None:
                            with suppress(OSError):
                                sock.close()
                        if gallery is not None:
                            with suppress(Exception):
                                gallery.close()
                        # Clean up NATS JetStream stream
                        with suppress(asyncio.CancelledError, Exception):
                            nc = await asyncio.wait_for(
                                nats.connect(
                                    "nats://127.0.0.1:4222",
                                    allow_reconnect=False,
                                    connect_timeout=2.0,
                                ),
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
