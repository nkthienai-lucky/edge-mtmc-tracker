"""Native WSL2 Batched Edge Worker with single-thread CUDA/SCT execution and Prometheus metrics."""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from wsgiref.simple_server import WSGIServer

import yaml
from prometheus_client import CollectorRegistry, Counter, Gauge, start_http_server

from common.logging import StructuredLogger, get_logger
from common.schemas import (
    EdgeHeartbeatEvent,
    TrackletClosedEvent,
    TrackletObject,
    TrackletUpdateEvent,
)
from edge.detectors.base import BaseDetector
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.detectors.ultralytics_detector import UltralyticsDetector
from edge.ingest import FrameSource, RTSPThreadedSource
from edge.publisher import EdgeNATSPublisher
from tracking.sct.base import BaseTracker
from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter
from tracking.types import ClosedTrackEvent, FramePacket, TrackState

try:
    import pynvml
except ImportError:  # pragma: no cover - dependency declared in pyproject.toml
    pynvml = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - dependency declared in pyproject.toml
    torch = None  # type: ignore[assignment]

_FPS_WINDOW_SEC = 2.0
_METRICS_SHUTDOWN_TIMEOUT_SEC = 2.0
_UNSET = object()


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Camera stream identifier and RTSP source URL."""

    cam_id: str
    rtsp_url: str


def read_process_vram_mb(pid: int | None = None) -> float:
    """Measure process VRAM in MiB via pynvml, falling back to PyTorch CUDA memory on WSL2."""
    target_pid = os.getpid() if pid is None else pid
    if pynvml is not None:
        nvml_err = getattr(pynvml, "NVMLError", RuntimeError)
        nvml_exc_types = (nvml_err, OSError, RuntimeError, AttributeError, TypeError)
        initialized = False
        try:
            with suppress(*nvml_exc_types):
                pynvml.nvmlInit()
                initialized = True
                total_bytes = 0
                found = False
                for idx in range(pynvml.nvmlDeviceGetCount()):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                    for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                        if getattr(proc, "pid", None) == target_pid:
                            used = getattr(proc, "usedGpuMemory", None)
                            if isinstance(used, (int, float)) and used > 0:
                                total_bytes += int(used)
                                found = True
                if found:
                    return total_bytes / (1024.0 * 1024.0)
        finally:
            if initialized:
                with suppress(*nvml_exc_types):
                    pynvml.nvmlShutdown()

    if torch is not None and torch.cuda.is_available():
        reserved = int(torch.cuda.memory_reserved())
        if reserved > 0:
            return reserved / (1024.0 * 1024.0)
        return int(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)

    return 0.0


def _normalize_cameras(
    cameras: Sequence[CameraConfig | Mapping[str, str]] | Mapping[str, str],
) -> list[CameraConfig]:
    if isinstance(cameras, Mapping):
        return [CameraConfig(cam_id=str(k), rtsp_url=str(v)) for k, v in cameras.items()]
    result: list[CameraConfig] = []
    for entry in cameras:
        if isinstance(entry, CameraConfig):
            result.append(entry)
        else:
            result.append(CameraConfig(cam_id=str(entry["cam_id"]), rtsp_url=str(entry["rtsp_url"])))
    if not result:
        raise ValueError("EdgeWorker requires at least one camera configuration")
    return result


class EdgeWorker:
    """Single-process batched edge worker pinning detector/tracker work to 1 CUDA thread."""

    def __init__(
        self,
        cameras: Sequence[CameraConfig | Mapping[str, str]] | Mapping[str, str],
        detector: BaseDetector | None = None,
        tracker_factory: Callable[[float], BaseTracker] | None = None,
        edge_node_id: str = "edge-box-01",
        nats_url: str = "nats://localhost:4222",
        stream_name: str = "MTMC",
        subject_prefix: str = "mtmc",
        target_fps: float = 15.0,
        publish_hz: float = 5.0,
        heartbeat_interval_sec: float = 5.0,
        read_timeout_ms: int = 5000,
        metrics_port: int | None = 9101,
        logger: StructuredLogger | None = None,
        source_factory: Callable[[str, str, int, StructuredLogger], FrameSource] | None = None,
    ) -> None:
        self._cameras = _normalize_cameras(cameras)
        self._cam_ids = [cam.cam_id for cam in self._cameras]
        self._edge_node_id = edge_node_id
        self._target_fps = float(target_fps)
        self._publish_hz = float(publish_hz)
        self._heartbeat_interval_sec = float(heartbeat_interval_sec)
        self._read_timeout_ms = int(read_timeout_ms)
        self._metrics_port = metrics_port
        self._log = logger if logger is not None else get_logger("edge.worker", edge_node_id=edge_node_id)

        self._detector: BaseDetector = detector if detector is not None else UltralyticsDetector()
        make_tracker = (
            tracker_factory
            if tracker_factory is not None
            else lambda fps: VanillaByteTrackAdapter(
                conf_low=0.15,
                track_activation_threshold=0.55,
                high_conf_det_threshold=0.55,
                minimum_iou_threshold=0.20,
                lost_track_buffer=60,
                frame_rate=fps,
                minimum_consecutive_frames=3,
            )
        )
        self._trackers: dict[str, BaseTracker] = {
            cam.cam_id: make_tracker(self._target_fps) for cam in self._cameras
        }

        make_source = (
            source_factory
            if source_factory is not None
            else lambda cid, url, timeout, log: RTSPThreadedSource(
                cam_id=cid,
                rtsp_url=url,
                read_timeout_ms=timeout,
                logger=log,
            )
        )
        self._sources: dict[str, FrameSource] = {
            cam.cam_id: make_source(cam.cam_id, cam.rtsp_url, self._read_timeout_ms, self._log)
            for cam in self._cameras
        }

        self.registry = CollectorRegistry()
        self._edge_fps_gauge = Gauge(
            "edge_fps",
            "Current processed frame rate per camera",
            ["cam_id"],
            registry=self.registry,
        )
        self._corrupt_frames_counter = Counter(
            "ingest_corrupt_frames_total",
            "Total corrupt or empty frames skipped per camera",
            ["cam_id"],
            registry=self.registry,
        )
        self._payload_bytes_counter = Counter(
            "payload_bytes_total",
            "Total bytes published from edge worker to NATS JetStream",
            registry=self.registry,
        )
        self._edge_vram_gauge = Gauge(
            "edge_vram_mb",
            "Current GPU VRAM used by this edge worker process in MiB",
            registry=self.registry,
        )

        self._publisher = EdgeNATSPublisher(
            nats_url=nats_url,
            stream_name=stream_name,
            subject_prefix=subject_prefix,
            logger=self._log,
            payload_bytes_counter=self._payload_bytes_counter,
        )

        self._gpu_executor: ThreadPoolExecutor | None = None
        self._metrics_server: WSGIServer | None = None
        self._metrics_thread: Any = None
        self._started = False
        self._stop_event: asyncio.Event | None = None

        self._last_corrupt_counts: dict[str, int] = {cid: 0 for cid in self._cam_ids}
        self._frame_times: dict[str, deque[float]] = {cid: deque() for cid in self._cam_ids}
        self._last_event_ts_ms: dict[str, int] = {}
        self._mono_to_epoch_ms = (time.time_ns() - time.monotonic_ns()) // 1_000_000

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        *,
        detector_override: BaseDetector | None = None,
        metrics_port_override: int | None | object = _UNSET,
    ) -> EdgeWorker:
        """Construct an EdgeWorker from a YAML configuration file."""
        with Path(config_path).open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        nats_cfg = cfg.get("nats", {})
        worker_cfg = cfg.get("worker", {})
        det_cfg = cfg.get("detector", {})
        trk_cfg = cfg.get("tracker", {})

        detector: BaseDetector
        if detector_override is not None:
            detector = detector_override
        elif det_cfg.get("type", "ultralytics") == "color_box":
            detector = ColorBoxDetector()
        else:
            detector = UltralyticsDetector(
                model_path=det_cfg.get("model_path", "models/yolo11s.pt"),
                imgsz=int(det_cfg.get("imgsz", 640)),
                conf_floor=float(det_cfg.get("conf_floor", 0.10)),
                iou=float(det_cfg.get("iou", 0.70)),
                max_det=int(det_cfg.get("max_det", 500)),
                agnostic_nms=bool(det_cfg.get("agnostic_nms", True)),
                device=str(det_cfg.get("device", "cuda:0")),
                use_half=bool(det_cfg.get("use_half", True)),
            )

        def _make_tracker(fps: float) -> BaseTracker:
            return VanillaByteTrackAdapter(
                conf_low=float(trk_cfg.get("conf_low", 0.15)),
                track_activation_threshold=float(trk_cfg.get("track_activation_threshold", 0.55)),
                high_conf_det_threshold=float(trk_cfg.get("high_conf_det_threshold", 0.55)),
                minimum_iou_threshold=float(trk_cfg.get("minimum_iou_threshold", 0.20)),
                lost_track_buffer=int(trk_cfg.get("lost_track_buffer", 60)),
                frame_rate=fps,
                minimum_consecutive_frames=int(trk_cfg.get("minimum_consecutive_frames", 3)),
            )

        metrics_port: Any = (
            worker_cfg.get("metrics_port", 9101)
            if metrics_port_override is _UNSET
            else metrics_port_override
        )

        return cls(
            cameras=cfg["cameras"],
            detector=detector,
            tracker_factory=_make_tracker,
            edge_node_id=str(cfg.get("edge_node_id", "edge-box-01")),
            nats_url=str(nats_cfg.get("url", "nats://localhost:4222")),
            stream_name=str(nats_cfg.get("stream_name", "MTMC")),
            subject_prefix=str(nats_cfg.get("subject_prefix", "mtmc")),
            target_fps=float(worker_cfg.get("target_fps", 15.0)),
            publish_hz=float(worker_cfg.get("publish_hz", 5.0)),
            heartbeat_interval_sec=float(worker_cfg.get("heartbeat_interval_sec", 5.0)),
            read_timeout_ms=int(worker_cfg.get("read_timeout_ms", 5000)),
            metrics_port=None if metrics_port is None else int(metrics_port),
        )

    @property
    def metrics_port(self) -> int | None:
        """Return the bound Prometheus HTTP port when started, or configured metrics_port."""
        if self._metrics_server is not None:
            return int(self._metrics_server.server_port)
        return self._metrics_port

    def _event_ts_ms(self, pkt: FramePacket) -> int:
        src = self._sources[pkt.cam_id]
        raw_ts = pkt.ts_ms + self._mono_to_epoch_ms if isinstance(src, RTSPThreadedSource) else pkt.ts_ms
        prev = self._last_event_ts_ms.get(pkt.cam_id)
        ts_ms = raw_ts if prev is None else max(prev, raw_ts)
        self._last_event_ts_ms[pkt.cam_id] = ts_ms
        return ts_ms

    def _process_batch_sync(
        self,
        packets: list[FramePacket],
    ) -> list[tuple[FramePacket, int, list[TrackState], list[ClosedTrackEvent]]]:
        detections = self._detector.predict_batch([pkt.image_bgr for pkt in packets])
        batch_outputs: list[tuple[FramePacket, int, list[TrackState], list[ClosedTrackEvent]]] = []
        for pkt, det in zip(packets, detections, strict=True):
            event_ts_ms = self._event_ts_ms(pkt)
            active_tracks, closed_events = self._trackers[pkt.cam_id].update(
                det,
                pkt.frame_id,
                event_ts_ms,
            )
            batch_outputs.append((pkt, event_ts_ms, active_tracks, closed_events))
        return batch_outputs

    def _flush_all_trackers_sync(self) -> list[tuple[str, list[ClosedTrackEvent]]]:
        flushed: list[tuple[str, list[ClosedTrackEvent]]] = []
        for cam_id, tracker in self._trackers.items():
            events = tracker.flush_closed()
            if events:
                flushed.append((cam_id, events))
        return flushed

    def _sync_ingest_metrics(self, now: float) -> tuple[float, dict[str, float]]:
        per_cam_fps: dict[str, float] = {}
        cutoff = now - _FPS_WINDOW_SEC
        for cam_id, src in self._sources.items():
            corrupt_total = int(getattr(src, "corrupt_frames_count", 0))
            prev_corrupt = self._last_corrupt_counts[cam_id]
            if corrupt_total > prev_corrupt:
                self._corrupt_frames_counter.labels(cam_id=cam_id).inc(corrupt_total - prev_corrupt)
                self._last_corrupt_counts[cam_id] = corrupt_total

            timestamps = self._frame_times[cam_id]
            while timestamps and timestamps[0] < cutoff:
                timestamps.popleft()
            if not timestamps:
                fps = 0.0
            elif len(timestamps) == 1:
                elapsed = max(now - timestamps[0], 1.0 / self._target_fps)
                fps = min(self._target_fps, 1.0 / elapsed)
            else:
                span = max(timestamps[-1] - timestamps[0], 1.0 / self._target_fps)
                fps = (len(timestamps) - 1) / span
            self._edge_fps_gauge.labels(cam_id=cam_id).set(fps)
            per_cam_fps[cam_id] = fps

        avg_fps = sum(per_cam_fps.values()) / len(per_cam_fps) if per_cam_fps else 0.0
        return avg_fps, per_cam_fps

    def _stage_batch_outputs(
        self,
        outputs: list[tuple[FramePacket, int, list[TrackState], list[ClosedTrackEvent]]],
        per_cam_fps: Mapping[str, float],
    ) -> None:
        for pkt, event_ts_ms, active_tracks, closed_events in outputs:
            cam_fps = per_cam_fps.get(pkt.cam_id, 0.0)
            objects = [
                TrackletObject(
                    local_id=trk.local_id,
                    cls_id=trk.cls_id,
                    cls_name=trk.cls_name,
                    conf=trk.conf,
                    bbox_xywh=list(trk.bbox_xywh),
                    foot_xy=list(trk.foot_xy),
                    world_xy=None,
                    is_occluded=trk.is_occluded,
                )
                for trk in active_tracks
            ]
            self._publisher.stage_update(
                TrackletUpdateEvent(
                    cam_id=pkt.cam_id,
                    edge_node_id=self._edge_node_id,
                    frame_id=pkt.frame_id,
                    ts_ms=event_ts_ms,
                    fps=float(cam_fps if cam_fps > 0.0 else pkt.fps),
                    coord_space="pixel",
                    objects=objects,
                )
            )
            for closed in closed_events:
                self._publisher.queue_closed(
                    TrackletClosedEvent(
                        cam_id=pkt.cam_id,
                        local_id=closed.local_id,
                        start_ts_ms=closed.start_ts_ms,
                        end_ts_ms=closed.end_ts_ms,
                        total_frames=closed.total_frames,
                        keyframes_sent=closed.keyframes_sent,
                    )
                )

    async def start(self) -> None:
        """Start metrics server, single CUDA thread executor, detector warmup, sources, and NATS."""
        if self._started:
            return

        if self._metrics_port is not None:
            server, thread = start_http_server(
                self._metrics_port,
                addr="0.0.0.0",
                registry=self.registry,
            )
            self._metrics_server = server
            self._metrics_thread = thread

        self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edge-gpu")
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._gpu_executor, self._detector.warmup)
            for src in self._sources.values():
                src.open()
            await self._publisher.connect()
            self._started = True
        except Exception:
            await self.stop()
            raise

    async def stop(self) -> None:
        """Flush closed tracklets, close sources/NATS, and shut down GPU executor & metrics server."""
        if self._stop_event is not None:
            self._stop_event.set()

        for src in self._sources.values():
            with suppress(Exception):
                src.close()

        if self._gpu_executor is not None:
            loop = asyncio.get_running_loop()
            with suppress(Exception):
                flushed = await loop.run_in_executor(
                    self._gpu_executor,
                    self._flush_all_trackers_sync,
                )
                for cam_id, closed_list in flushed:
                    for closed in closed_list:
                        self._publisher.queue_closed(
                            TrackletClosedEvent(
                                cam_id=cam_id,
                                local_id=closed.local_id,
                                start_ts_ms=closed.start_ts_ms,
                                end_ts_ms=closed.end_ts_ms,
                                total_frames=closed.total_frames,
                                keyframes_sent=closed.keyframes_sent,
                            )
                        )
            self._gpu_executor.shutdown(wait=True)
            self._gpu_executor = None

        with suppress(Exception):
            await self._publisher.flush_updates()
        with suppress(Exception):
            await self._publisher.close()

        if self._metrics_server is not None:
            self._metrics_server.shutdown()
            self._metrics_server.server_close()
            if self._metrics_thread is not None:
                self._metrics_thread.join(timeout=_METRICS_SHUTDOWN_TIMEOUT_SEC)
            self._metrics_server = None
            self._metrics_thread = None

        self._started = False

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        """Execute the batched worker loop until stop_event is set."""
        self._stop_event = stop_event if stop_event is not None else asyncio.Event()
        await self.start()
        assert self._gpu_executor is not None
        loop = asyncio.get_running_loop()

        tick_interval = 1.0 / self._target_fps
        flush_interval = 1.0 / self._publish_hz
        next_tick = time.monotonic()
        next_flush = next_tick + flush_interval
        next_heartbeat = next_tick

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                packets: list[FramePacket] = []
                for src in self._sources.values():
                    pkt = src.read()
                    if pkt is not None:
                        packets.append(pkt)

                if packets:
                    outputs = await loop.run_in_executor(
                        self._gpu_executor,
                        self._process_batch_sync,
                        packets,
                    )
                    now = time.monotonic()
                    for pkt, _, _, _ in outputs:
                        self._frame_times[pkt.cam_id].append(now)
                    avg_fps, per_cam_fps = self._sync_ingest_metrics(now)
                    self._stage_batch_outputs(outputs, per_cam_fps)
                else:
                    avg_fps, _ = self._sync_ingest_metrics(now)

                if now >= next_heartbeat:
                    vram_mb = read_process_vram_mb()
                    self._edge_vram_gauge.set(vram_mb)
                    self._publisher.queue_heartbeat(
                        EdgeHeartbeatEvent(
                            edge_node_id=self._edge_node_id,
                            cam_ids=list(self._cam_ids),
                            ts_ms=time.time_ns() // 1_000_000,
                            motion_active=True,
                            fps=avg_fps,
                            vram_mb=vram_mb,
                        )
                    )
                    while next_heartbeat <= now:
                        next_heartbeat += self._heartbeat_interval_sec

                if now >= next_flush:
                    await self._publisher.flush_updates()
                    while next_flush <= now:
                        next_flush += flush_interval

                while next_tick <= now:
                    next_tick += tick_interval

                sleep_for = max(0.001, min(next_tick, next_flush) - time.monotonic())
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_for)
        finally:
            await self.stop()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Native WSL2 Batched Edge Worker")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/edge/walking_skeleton_2cam.yaml"),
        help="Path to edge worker YAML config",
    )
    parser.add_argument(
        "--detector",
        choices=["ultralytics", "color_box"],
        default=None,
        help="Optional detector backend override",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=_UNSET,
        help="Optional Prometheus metrics port override (use -1 to disable)",
    )
    return parser.parse_args(argv)


async def _run_cli(args: argparse.Namespace) -> None:
    detector_override: BaseDetector | None = None
    if args.detector == "color_box":
        detector_override = ColorBoxDetector()
    elif args.detector == "ultralytics":
        detector_override = UltralyticsDetector()
    metrics_port_override: int | None | object = (
        None if args.metrics_port == -1 else args.metrics_port
    )
    worker = EdgeWorker.from_config(
        args.config,
        detector_override=detector_override,
        metrics_port_override=metrics_port_override,
    )
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)
    await worker.run(stop_event=stop_event)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for running the native EdgeWorker."""
    args = _parse_args(argv)
    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
