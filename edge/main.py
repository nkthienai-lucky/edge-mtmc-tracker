"""Native WSL2 Batched Edge Worker with single-thread CUDA/SCT execution and Prometheus metrics."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import signal
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from wsgiref.simple_server import WSGIServer

import numpy as np
import yaml
from prometheus_client import CollectorRegistry, Counter, Gauge, start_http_server

from common.errors import ErrorCode
from common.logging import StructuredLogger, get_logger
from common.schemas import (
    EdgeHeartbeatEvent,
    TrackletClosedEvent,
    TrackletObject,
    TrackletUpdateEvent,
)
from edge.detectors.base import BaseDetector, empty_detection
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.detectors.ultralytics_detector import UltralyticsDetector
from edge.ingest import FrameSource, RTSPThreadedSource
from edge.publisher import EdgeNATSPublisher
from tracking.sct.base import BaseTracker
from tracking.sct.factory import create_tracker
from tracking.types import ClosedTrackEvent, Detection, FramePacket, TrackState

if TYPE_CHECKING:
    from tracking.sct.mod_gate import MOG2MotionGate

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


def _validate_positive_float(value: Any, name: str) -> float:
    """Validate a non-boolean finite float > 0.0."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def _validate_non_bool_int(value: Any, name: str) -> int:
    """Validate a non-boolean integer scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} ({value!r})")
    return int(value)


def _validate_metrics_port(value: Any) -> int | None:
    """Validate metrics_port as None or a non-boolean integer in 0..65535."""
    if value is None:
        return None
    port = _validate_non_bool_int(value, "metrics_port")
    if port < 0 or port > 65535:
        raise ValueError(f"metrics_port must be None or in 0..65535, got {value!r}")
    return port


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
        mod_gate_factory: Callable[[str], MOG2MotionGate] | None = None,
    ) -> None:
        self._cameras = _normalize_cameras(cameras)
        self._cam_ids = [cam.cam_id for cam in self._cameras]
        if len(set(self._cam_ids)) != len(self._cam_ids):
            raise ValueError(f"Duplicate camera IDs are not allowed: {self._cam_ids!r}")
        self._edge_node_id = edge_node_id
        self._target_fps = _validate_positive_float(target_fps, "target_fps")
        self._publish_hz = _validate_positive_float(publish_hz, "publish_hz")
        self._heartbeat_interval_sec = _validate_positive_float(
            heartbeat_interval_sec, "heartbeat_interval_sec"
        )
        self._read_timeout_ms = _validate_non_bool_int(read_timeout_ms, "read_timeout_ms")
        self._metrics_port = _validate_metrics_port(metrics_port)
        self._log = logger if logger is not None else get_logger("edge.worker", edge_node_id=edge_node_id)

        self._detector: BaseDetector = detector if detector is not None else UltralyticsDetector()
        make_tracker = (
            tracker_factory
            if tracker_factory is not None
            else lambda fps: create_tracker(None, fps=fps)
        )
        self._trackers: dict[str, BaseTracker] = {
            cam.cam_id: make_tracker(self._target_fps) for cam in self._cameras
        }
        self._mod_gates: dict[str, MOG2MotionGate] | None = (
            {cam.cam_id: mod_gate_factory(cam.cam_id) for cam in self._cameras}
            if mod_gate_factory is not None
            else None
        )
        if self._mod_gates is not None:
            for cam_id in self._cam_ids:
                gate_enabled = bool(getattr(self._mod_gates[cam_id], "enabled", True))
                needs_bgr = bool(getattr(self._trackers[cam_id], "requires_frame_bgr", False))
                if gate_enabled and needs_bgr:
                    raise ValueError(
                        f"mod_gate cannot be enabled together with frame-BGR/CMC tracker on {cam_id!r}"
                    )
        self._last_motion_active: bool = True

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
        self._mod_gate_skipped_counter = Counter(
            "edge_mod_gate_skipped_frames_total",
            "Total detector frames skipped by MOG2 motion gate per camera",
            ("cam_id",),
            registry=self.registry,
        )
        for cam_id in self._cam_ids:
            self._mod_gate_skipped_counter.labels(cam_id=cam_id)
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
        detector_type_override: str | None = None,
        metrics_port_override: int | None | object = _UNSET,
    ) -> EdgeWorker:
        """Construct an EdgeWorker from a YAML configuration file."""
        with Path(config_path).open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        if not isinstance(cfg, Mapping):
            raise TypeError(f"EdgeWorker config must be a YAML mapping, got {type(cfg).__name__}")

        nats_cfg = cfg.get("nats") or {}
        worker_cfg = cfg.get("worker") or {}
        det_cfg = cfg.get("detector") or {}
        trk_cfg = cfg.get("tracker")
        mod_gate_cfg = cfg.get("mod_gate")

        detector_type = (
            detector_type_override
            if detector_type_override is not None
            else str(det_cfg.get("type", "ultralytics"))
        )

        detector: BaseDetector
        if detector_override is not None:
            detector = detector_override
        elif detector_type == "color_box":
            detector = ColorBoxDetector()
        elif detector_type == "ultralytics":
            conf_floor = float(det_cfg.get("conf_floor", det_cfg.get("conf_thres", 0.10)))
            detector = UltralyticsDetector(
                model_path=det_cfg.get("model_path", "models/yolo11s.pt"),
                imgsz=int(det_cfg.get("imgsz", 640)),
                conf_floor=conf_floor,
                iou=float(det_cfg.get("iou", 0.70)),
                max_det=int(det_cfg.get("max_det", 500)),
                agnostic_nms=bool(det_cfg.get("agnostic_nms", True)),
                device=str(det_cfg.get("device", "cuda:0")),
                use_half=bool(det_cfg.get("use_half", True)),
            )
        else:
            raise ValueError(f"Unsupported detector type: {detector_type!r}")

        def _make_tracker(fps: float) -> BaseTracker:
            return create_tracker(trk_cfg, fps=fps)

        mod_gate_factory: Callable[[str], MOG2MotionGate] | None = None
        if mod_gate_cfg is not None:
            from tracking.sct.mod_gate import MOG2MotionGate

            probe_gate = MOG2MotionGate.from_config(mod_gate_cfg)
            if probe_gate.enabled:

                def _make_mod_gate(_cam_id: str) -> MOG2MotionGate:
                    return MOG2MotionGate.from_config(mod_gate_cfg)

                mod_gate_factory = _make_mod_gate

        if not isinstance(worker_cfg, Mapping):
            raise TypeError(f"worker config must be a YAML mapping, got {type(worker_cfg).__name__}")

        metrics_port_raw: Any = (
            worker_cfg.get("metrics_port", 9101)
            if metrics_port_override is _UNSET
            else metrics_port_override
        )
        target_fps = _validate_positive_float(worker_cfg.get("target_fps", 15.0), "target_fps")
        publish_hz = _validate_positive_float(worker_cfg.get("publish_hz", 5.0), "publish_hz")
        heartbeat_interval_sec = _validate_positive_float(
            worker_cfg.get("heartbeat_interval_sec", 5.0), "heartbeat_interval_sec"
        )
        read_timeout_ms = _validate_non_bool_int(
            worker_cfg.get("read_timeout_ms", 5000), "read_timeout_ms"
        )
        metrics_port = _validate_metrics_port(metrics_port_raw)

        return cls(
            cameras=cfg["cameras"],
            detector=detector,
            tracker_factory=_make_tracker,
            mod_gate_factory=mod_gate_factory,
            edge_node_id=str(cfg.get("edge_node_id", "edge-box-01")),
            nats_url=str(nats_cfg.get("url", "nats://localhost:4222")),
            stream_name=str(nats_cfg.get("stream_name", "MTMC")),
            subject_prefix=str(nats_cfg.get("subject_prefix", "mtmc")),
            target_fps=target_fps,
            publish_hz=publish_hz,
            heartbeat_interval_sec=heartbeat_interval_sec,
            read_timeout_ms=read_timeout_ms,
            metrics_port=metrics_port,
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

    @staticmethod
    def _live_track_count(tracker: BaseTracker) -> int:
        return int(getattr(tracker, "alive_track_count", 0)) + int(
            getattr(tracker, "pending_track_count", 0)
        )

    def _select_packets_to_detect(
        self,
        packets: list[FramePacket],
    ) -> tuple[bool, list[tuple[int, FramePacket]]]:
        """Filter packets via optional MODGate and report whether real motion triggered."""
        if self._mod_gates is None:
            return True, list(enumerate(packets))

        any_motion_triggered = False
        packets_to_detect: list[tuple[int, FramePacket]] = []
        for idx, pkt in enumerate(packets):
            tracker = self._trackers[pkt.cam_id]
            gate = self._mod_gates[pkt.cam_id]
            live_tracks = self._live_track_count(tracker)
            should_det, motion_ratio = gate.should_detect(
                pkt.image_bgr,
                live_track_count=live_tracks,
            )
            motion_triggered = (
                (not bool(getattr(gate, "enabled", True)))
                or bool(getattr(gate, "in_warmup", False))
                or (float(motion_ratio) >= float(getattr(gate, "motion_ratio_threshold", 0.0)))
            )
            any_motion_triggered = any_motion_triggered or motion_triggered
            if should_det:
                packets_to_detect.append((idx, pkt))
        return any_motion_triggered, packets_to_detect

    def _process_batch_sync(
        self,
        packets: list[FramePacket],
    ) -> list[tuple[FramePacket, int, list[TrackState], list[ClosedTrackEvent]]]:
        any_motion_triggered, packets_to_detect = self._select_packets_to_detect(packets)

        detections_by_idx: dict[int, Detection] = {}
        if packets_to_detect:
            batch_dets = self._detector.predict_batch(
                [pkt.image_bgr for _, pkt in packets_to_detect]
            )
            if len(batch_dets) != len(packets_to_detect):
                raise ValueError(
                    "Detector predict_batch returned mismatched detection count: "
                    f"expected {len(packets_to_detect)}, got {len(batch_dets)}"
                )
            for (idx, _), det in zip(packets_to_detect, batch_dets, strict=True):
                detections_by_idx[idx] = det

        batch_outputs: list[tuple[FramePacket, int, list[TrackState], list[ClosedTrackEvent]]] = []
        for idx, pkt in enumerate(packets):
            if idx in detections_by_idx:
                det = detections_by_idx[idx]
            else:
                det = empty_detection()
                self._mod_gate_skipped_counter.labels(cam_id=pkt.cam_id).inc()

            event_ts_ms = self._event_ts_ms(pkt)
            tracker = self._trackers[pkt.cam_id]
            if bool(getattr(tracker, "requires_frame_bgr", False)):
                active_tracks, closed_events = tracker.update(
                    det,
                    pkt.frame_id,
                    event_ts_ms,
                    frame_bgr=pkt.image_bgr,
                )
            else:
                active_tracks, closed_events = tracker.update(
                    det,
                    pkt.frame_id,
                    event_ts_ms,
                )

            reason = getattr(tracker, "last_cmc_fallback_reason", None)
            if reason is not None:
                self._log.warning(
                    f"CMC fell back to identity for {pkt.cam_id}: {reason}",
                    cam_id=pkt.cam_id,
                    frame_id=pkt.frame_id,
                    error_code=ErrorCode.CV_TRACK_003,
                    context={"reason": str(reason)},
                )

            batch_outputs.append((pkt, event_ts_ms, active_tracks, closed_events))

        self._last_motion_active = bool(
            any_motion_triggered
            or any(self._live_track_count(trk) > 0 for trk in self._trackers.values())
        )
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

        loop = asyncio.get_running_loop()
        try:
            if self._metrics_port is not None:
                server, thread = start_http_server(
                    self._metrics_port,
                    addr="0.0.0.0",
                    registry=self.registry,
                )
                self._metrics_server = server
                self._metrics_thread = thread

            self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edge-gpu")
            await loop.run_in_executor(self._gpu_executor, self._detector.warmup)
            for src in self._sources.values():
                src.open()
            await self._publisher.connect()
            self._started = True
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        """Flush closed tracklets, close sources/NATS, and shut down GPU executor & metrics server."""
        if self._stop_event is not None:
            self._stop_event.set()

        try:
            for src in self._sources.values():
                with suppress(Exception):
                    src.close()

            executor = self._gpu_executor
            try:
                if executor is not None:
                    loop = asyncio.get_running_loop()
                    with suppress(Exception):
                        flushed = await loop.run_in_executor(
                            executor,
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
            finally:
                if executor is not None:
                    executor.shutdown(wait=True)
                    self._gpu_executor = None

                try:
                    with suppress(Exception):
                        await self._publisher.flush_updates()
                finally:
                    with suppress(Exception):
                        await self._publisher.close()
        finally:
            try:
                if self._metrics_server is not None:
                    try:
                        self._metrics_server.shutdown()
                    finally:
                        try:
                            self._metrics_server.server_close()
                        finally:
                            if self._metrics_thread is not None:
                                self._metrics_thread.join(timeout=_METRICS_SHUTDOWN_TIMEOUT_SEC)
                            self._metrics_server = None
                            self._metrics_thread = None
            finally:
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

        def _advance_deadline(deadline: float, interval: float, current: float) -> float:
            missed = int((current - deadline) // interval) + 1
            updated = deadline + missed * interval
            return updated if updated > current else current + interval

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                did_sync_metrics = False
                avg_fps = 0.0

                if now >= next_tick:
                    packets: list[FramePacket] = []
                    for cam_id, src in self._sources.items():
                        try:
                            pkt = src.read()
                        except Exception as exc:  # noqa: BLE001
                            self._log.warning(
                                f"Frame read failed for {cam_id}: {exc}",
                                cam_id=cam_id,
                                error_code=ErrorCode.CV_INGEST_001,
                            )
                            continue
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
                    did_sync_metrics = True
                    next_tick = _advance_deadline(next_tick, tick_interval, now)

                if now >= next_heartbeat:
                    if not did_sync_metrics:
                        avg_fps, _ = self._sync_ingest_metrics(now)
                    vram_mb = read_process_vram_mb()
                    self._edge_vram_gauge.set(vram_mb)
                    self._publisher.queue_heartbeat(
                        EdgeHeartbeatEvent(
                            edge_node_id=self._edge_node_id,
                            cam_ids=list(self._cam_ids),
                            ts_ms=time.time_ns() // 1_000_000,
                            motion_active=self._last_motion_active,
                            fps=avg_fps,
                            vram_mb=vram_mb,
                        )
                    )
                    next_heartbeat = _advance_deadline(
                        next_heartbeat, self._heartbeat_interval_sec, now
                    )

                if now >= next_flush:
                    await self._publisher.flush_updates()
                    next_flush = _advance_deadline(next_flush, flush_interval, now)

                sleep_for = max(
                    0.001,
                    min(next_tick, next_flush, next_heartbeat) - time.monotonic(),
                )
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
        default=None,
        help="Optional Prometheus metrics port override (0..65535, or -1 to disable)",
    )
    args = parser.parse_args(argv)
    if args.metrics_port is not None and (args.metrics_port < -1 or args.metrics_port > 65535):
        parser.error("--metrics-port must be in 0..65535 or -1 to disable")
    return args


async def _run_cli(args: argparse.Namespace) -> None:
    metrics_port_override: int | None | object
    if args.metrics_port is None:
        metrics_port_override = _UNSET
    elif args.metrics_port == -1:
        metrics_port_override = None
    else:
        metrics_port_override = args.metrics_port

    worker = EdgeWorker.from_config(
        args.config,
        detector_type_override=args.detector,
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
