"""Native WSL2 Batched Edge Worker with single-thread CUDA/SCT execution and Prometheus metrics."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import signal
import time
from collections import OrderedDict, deque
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
    CoordSpace,
    EdgeHeartbeatEvent,
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletObject,
    TrackletUpdateEvent,
)
from edge.crop_buffer import EdgeCropBuffer, EdgeCropServer
from edge.detectors.base import BaseDetector, empty_detection, extract_detector_common_kwargs
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.detectors.trt_detector import TrtDetector
from edge.detectors.ultralytics_detector import UltralyticsDetector
from edge.ingest import FFmpegNVDECRTSPSource, FrameSource, RTSPThreadedSource
from edge.publisher import EdgeNATSPublisher
from tracking.mtmc.topology import CameraTopology
from tracking.reid.embedder import (
    BaseReIDEmbedder,
    create_reid_embedder,
    detect_embedding_collapse,
    encode_embedding_f16_b64,
    extract_bbox_crop,
    normalize_and_validate_embeddings,
)
from tracking.reid.quality_gate import (
    FallbackKeyframeCandidate,
    LazyQualityGate,
    QualityGateConfig,
)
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
_MAX_FALLBACK_CROPS = 256
_REID_EMBEDDING_DIM = 512
_UNSET = object()


@dataclass(slots=True)
class _PendingReIDItem:
    """Intermediate Re-ID candidate queued for batched extraction in the current tick/flush."""

    kind: str  # "active" | "fallback"
    pkt_idx: int
    cam_id: str
    local_id: int
    cls_name: str
    frame_id: int
    ts_ms: int
    trigger_reason: Any
    quality_score: float
    occlusion_iou: float
    world_xy: list[float] | None
    crop_bgr: np.ndarray
    closed_event: ClosedTrackEvent | None = None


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


def read_gpu_device_vram_mb() -> float:
    """Measure total GPU device VRAM currently in use (MiB) via torch.cuda.mem_get_info."""
    if torch is not None and torch.cuda.is_available():
        with suppress(RuntimeError, AttributeError):
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            used_bytes = max(0, int(total_bytes) - int(free_bytes))
            return used_bytes / (1024.0 * 1024.0)
    return 0.0


_VALID_DECODER_BACKENDS = ("opencv", "ffmpeg_nvdec")


def _validate_decoder_backend(value: Any) -> str:
    """Validate worker.decoder_backend as 'opencv' or 'ffmpeg_nvdec'."""
    if not isinstance(value, str) or value not in _VALID_DECODER_BACKENDS:
        raise ValueError(
            f"Unsupported worker.decoder_backend: {value!r}. "
            f"Expected one of {_VALID_DECODER_BACKENDS}."
        )
    return value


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


def _validate_non_negative_float(value: Any, name: str) -> float:
    """Validate a non-boolean finite float >= 0.0."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _validate_non_bool_int(value: Any, name: str) -> int:
    """Validate a non-boolean integer scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} ({value!r})")
    return int(value)


def _validate_optional_port(value: Any, name: str) -> int | None:
    """Validate an optional TCP port as None or a non-boolean integer in 0..65535."""
    if value is None:
        return None
    port = _validate_non_bool_int(value, name)
    if port < 0 or port > 65535:
        raise ValueError(f"{name} must be None or in 0..65535, got {value!r}")
    return port


def _validate_metrics_port(value: Any) -> int | None:
    """Validate metrics_port as None or a non-boolean integer in 0..65535."""
    return _validate_optional_port(value, "metrics_port")


def _validate_bool_flag(value: Any, name: str) -> bool:
    """Validate a strict Python/NumPy boolean."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__} ({value!r})")
    return bool(value)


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
        reid_embedder: BaseReIDEmbedder | None = None,
        lazy_gate_factory: Callable[[str], LazyQualityGate] | None = None,
        topology: CameraTopology | None = None,
        decoder_backend: str = "opencv",
        batch_coalesce_ms: float | None = None,
        crop_http_host: str = "127.0.0.1",
        crop_http_port: int | None = None,
        crop_ttl_ms: int = 30_000,
        crop_max_items: int = 512,
        crop_cache_hz: float = 2.0,
        crop_redact_faces: bool = False,
        crop_auth_token: str | None = None,
        tracker_backend: str | None = None,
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

        if not isinstance(crop_http_host, str) or not crop_http_host.strip():
            raise ValueError(f"crop_http_host must be a non-empty string, got {crop_http_host!r}")
        self._crop_http_host = crop_http_host.strip()
        self._crop_http_port = _validate_optional_port(crop_http_port, "crop_http_port")
        validated_crop_ttl_ms = _validate_non_bool_int(crop_ttl_ms, "crop_ttl_ms")
        if validated_crop_ttl_ms <= 0:
            raise ValueError(f"crop_ttl_ms must be > 0, got {crop_ttl_ms!r}")
        validated_crop_max_items = _validate_non_bool_int(crop_max_items, "crop_max_items")
        if validated_crop_max_items <= 0:
            raise ValueError(f"crop_max_items must be > 0, got {crop_max_items!r}")
        validated_crop_cache_hz = _validate_positive_float(crop_cache_hz, "crop_cache_hz")
        validated_crop_redact = _validate_bool_flag(crop_redact_faces, "crop_redact_faces")
        if crop_auth_token is not None and not isinstance(crop_auth_token, str):
            raise TypeError(
                f"crop_auth_token must be a str or None, got {type(crop_auth_token).__name__}"
            )
        if tracker_backend is not None:
            from tracking.sct.improved_tracker import _validate_backend

            tracker_backend = _validate_backend(tracker_backend)
        self._tracker_backend = tracker_backend

        self._detector: BaseDetector = detector if detector is not None else UltralyticsDetector()
        make_tracker = (
            tracker_factory
            if tracker_factory is not None
            else lambda fps: create_tracker(
                None,
                fps=fps,
                tracker_backend_override=self._tracker_backend,
            )
        )
        self._trackers: dict[str, BaseTracker] = {
            cam.cam_id: make_tracker(self._target_fps) for cam in self._cameras
        }
        for cam_id, trk in self._trackers.items():
            fallback_reason = getattr(trk, "backend_fallback_reason", None)
            if fallback_reason is not None:
                self._log.warning(
                    f"Rust SCT backend failed to initialise ({fallback_reason}); "
                    "falling back to python",
                    cam_id=cam_id,
                )
        if self._tracker_backend is not None:
            self._log.info(
                "SCT tracker backend resolved",
                context={
                    "requested": self._tracker_backend,
                    "resolved": {
                        cam_id: getattr(trk, "backend", None)
                        for cam_id, trk in self._trackers.items()
                    },
                },
            )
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

        self._reid_embedder: BaseReIDEmbedder | None = reid_embedder
        if lazy_gate_factory is not None:
            self._lazy_gates: dict[str, LazyQualityGate] | None = {
                cam.cam_id: lazy_gate_factory(cam.cam_id) for cam in self._cameras
            }
        elif reid_embedder is not None:
            self._lazy_gates = {cam.cam_id: LazyQualityGate() for cam in self._cameras}
        else:
            self._lazy_gates = None
        self._topology: CameraTopology | None = topology
        self._decoder_backend = _validate_decoder_backend(decoder_backend)
        self._initial_frame_wh: dict[str, tuple[int, int]] = {}
        self._homography_disabled_cams: set[str] = set()
        self._max_fallback_crops = _MAX_FALLBACK_CROPS
        self._fallback_crops: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._pending_batch_keyframes: dict[
            int, tuple[list[TrackletKeyframeEvent], list[TrackletKeyframeEvent]]
        ] = {}
        self._pending_batch_world_xy: dict[tuple[int, int], list[float] | None] = {}

        if source_factory is not None:
            make_source = source_factory
        else:
            source_cls = (
                FFmpegNVDECRTSPSource
                if self._decoder_backend == "ffmpeg_nvdec"
                else RTSPThreadedSource
            )

            def make_source(
                cid: str,
                url: str,
                timeout: int,
                log: StructuredLogger,
            ) -> FrameSource:
                return source_cls(
                    cam_id=cid,
                    rtsp_url=url,
                    read_timeout_ms=timeout,
                    logger=log,
                )
        self._sources: dict[str, FrameSource] = {
            cam.cam_id: make_source(cam.cam_id, cam.rtsp_url, self._read_timeout_ms, self._log)
            for cam in self._cameras
        }
        if batch_coalesce_ms is not None:
            self._batch_coalesce_sec = (
                _validate_non_negative_float(batch_coalesce_ms, "batch_coalesce_ms") / 1000.0
            )
        else:
            self._batch_coalesce_sec = 0.0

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
        self._reid_forward_passes_counter = Counter(
            "edge_reid_forward_passes_total",
            "Total Re-ID crops forwarded through the embedder per camera",
            ("cam_id",),
            registry=self.registry,
        )
        self._reid_skipped_counter = Counter(
            "edge_reid_skipped_total",
            "Total active track evaluations skipped by LazyQualityGate per camera",
            ("cam_id",),
            registry=self.registry,
        )
        self._reid_collapse_warnings_counter = Counter(
            "edge_reid_collapse_warnings_total",
            "Total Re-ID embedding collapse warnings detected across worker batches",
            registry=self.registry,
        )
        self._homography_oob_counter = Counter(
            "edge_homography_out_of_bounds_total",
            "Total foot-point homography projections rejected as out-of-bounds per camera",
            ("cam_id",),
            registry=self.registry,
        )
        for cam_id in self._cam_ids:
            self._reid_forward_passes_counter.labels(cam_id=cam_id)
            self._reid_skipped_counter.labels(cam_id=cam_id)
            self._homography_oob_counter.labels(cam_id=cam_id)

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
        if self._crop_http_port is not None:
            self._crop_buffer: EdgeCropBuffer | None = EdgeCropBuffer(
                max_items=validated_crop_max_items,
                ttl_ms=validated_crop_ttl_ms,
                cache_hz=validated_crop_cache_hz,
                redact_faces=validated_crop_redact,
            )
            self._crop_server: EdgeCropServer | None = EdgeCropServer(
                self._crop_buffer,
                host=self._crop_http_host,
                port=self._crop_http_port,
                auth_token=crop_auth_token,
            )
        else:
            self._crop_buffer = None
            self._crop_server = None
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
        crop_http_port_override: int | None | object = _UNSET,
        crop_http_host_override: str | None = None,
        crop_auth_token_override: str | None = None,
        tracker_backend_override: str | None = None,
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
        reid_cfg = cfg.get("reid")
        lazy_reid_cfg = cfg.get("lazy_reid")
        topology_path_raw = cfg.get("topology_path")

        raw_type = det_cfg.get("type")
        detector_type = (
            detector_type_override
            if detector_type_override is not None
            else str("ultralytics" if raw_type is None else raw_type).strip().lower()
        )

        detector: BaseDetector
        if detector_override is not None:
            detector = detector_override
        elif detector_type == "color_box":
            detector = ColorBoxDetector()
        elif detector_type in ("ultralytics", "trt"):
            common_det_kwargs = extract_detector_common_kwargs(det_cfg)
            if detector_type == "ultralytics":
                raw_model = det_cfg.get("model_path")
                raw_half = det_cfg.get("use_half")
                detector = UltralyticsDetector(
                    model_path="models/yolo11s.pt" if raw_model is None else raw_model,
                    **common_det_kwargs,
                    use_half=bool(True if raw_half is None else raw_half),
                )
            else:
                raw_preprocess = det_cfg.get("preprocess_mode")
                detector = TrtDetector(
                    model_path=det_cfg.get("model_path"),
                    engine_path=det_cfg.get("engine_path"),
                    **common_det_kwargs,
                    preprocess_mode="cpu" if raw_preprocess is None else raw_preprocess,
                )
        else:
            raise ValueError(f"Unsupported detector type: {detector_type!r}")

        if not isinstance(worker_cfg, Mapping):
            raise TypeError(f"worker config must be a YAML mapping, got {type(worker_cfg).__name__}")

        raw_tracker_backend = worker_cfg.get("tracker_backend")
        effective_tracker_backend = (
            tracker_backend_override
            if tracker_backend_override is not None
            else raw_tracker_backend
        )

        def _make_tracker(fps: float) -> BaseTracker:
            return create_tracker(
                trk_cfg,
                fps=fps,
                tracker_backend_override=effective_tracker_backend,
            )

        mod_gate_factory: Callable[[str], MOG2MotionGate] | None = None
        if mod_gate_cfg is not None:
            from tracking.sct.mod_gate import MOG2MotionGate

            probe_gate = MOG2MotionGate.from_config(mod_gate_cfg)
            if probe_gate.enabled:

                def _make_mod_gate(_cam_id: str) -> MOG2MotionGate:
                    return MOG2MotionGate.from_config(mod_gate_cfg)

                mod_gate_factory = _make_mod_gate

        reid_embedder: BaseReIDEmbedder | None = None
        if reid_cfg is not None:
            if not isinstance(reid_cfg, Mapping):
                raise TypeError(
                    f"reid config must be a YAML mapping, got {type(reid_cfg).__name__}"
                )
            reid_enabled = reid_cfg.get("enabled", True)
            if not isinstance(reid_enabled, bool):
                raise TypeError(
                    f"reid.enabled must be a bool, got {type(reid_enabled).__name__}"
                )
            if reid_enabled:
                reid_embedder = create_reid_embedder(
                    {k: v for k, v in reid_cfg.items() if k != "enabled"}
                )

        lazy_gate_factory: Callable[[str], LazyQualityGate] | None = None
        if lazy_reid_cfg is not None:
            if not isinstance(lazy_reid_cfg, Mapping):
                raise TypeError(
                    f"lazy_reid config must be a YAML mapping, got {type(lazy_reid_cfg).__name__}"
                )
            exit_rois_by_cam = lazy_reid_cfg.get("exit_rois_by_cam")
            base_gate_kwargs = {
                k: v for k, v in lazy_reid_cfg.items() if k != "exit_rois_by_cam"
            }
            # Eagerly validate config before constructing per-camera gates.
            QualityGateConfig(**base_gate_kwargs)
            per_cam_gate_configs: dict[str, QualityGateConfig] = {}
            if exit_rois_by_cam is not None:
                if not isinstance(exit_rois_by_cam, Mapping):
                    raise TypeError(
                        "lazy_reid.exit_rois_by_cam must be a mapping of cam_id -> polygons"
                    )
                for cam_key, rois in exit_rois_by_cam.items():
                    per_cam_gate_configs[str(cam_key)] = QualityGateConfig(
                        **{**base_gate_kwargs, "exit_rois": rois}
                    )

            def _make_lazy_gate(cam_id: str) -> LazyQualityGate:
                gate_cfg = per_cam_gate_configs.get(cam_id)
                if gate_cfg is None:
                    gate_cfg = QualityGateConfig(**base_gate_kwargs)
                return LazyQualityGate(gate_cfg)

            lazy_gate_factory = _make_lazy_gate

        topology: CameraTopology | None = None
        if topology_path_raw is not None:
            if isinstance(topology_path_raw, bool) or not isinstance(
                topology_path_raw, (str, Path)
            ):
                raise TypeError(
                    f"topology_path must be a string or Path, got {type(topology_path_raw).__name__}"
                )
            topo_path = Path(topology_path_raw)
            if not topo_path.is_file() and not topo_path.is_absolute():
                rel_candidate = Path(config_path).parent / topo_path
                if rel_candidate.is_file():
                    topo_path = rel_candidate
            topology = CameraTopology.from_yaml(topo_path)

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
        decoder_backend = _validate_decoder_backend(worker_cfg.get("decoder_backend", "opencv"))

        raw_crop_host = worker_cfg.get("crop_http_host")
        crop_http_host = (
            crop_http_host_override
            if crop_http_host_override is not None
            else ("127.0.0.1" if raw_crop_host is None else raw_crop_host)
        )
        crop_http_port_raw: Any = (
            worker_cfg.get("crop_http_port")
            if crop_http_port_override is _UNSET
            else crop_http_port_override
        )
        raw_crop_ttl = worker_cfg.get("crop_ttl_ms")
        raw_crop_max_items = worker_cfg.get("crop_max_items")
        raw_crop_cache_hz = worker_cfg.get("crop_cache_hz")
        raw_crop_redact = worker_cfg.get("crop_redact_faces")
        yaml_crop_token = worker_cfg.get("crop_auth_token")
        if crop_auth_token_override is not None and not isinstance(crop_auth_token_override, str):
            raise TypeError(
                f"crop_auth_token_override must be a str or None, got {type(crop_auth_token_override).__name__}"
            )
        if yaml_crop_token is not None and not isinstance(yaml_crop_token, str):
            raise TypeError(
                f"crop_auth_token must be a str or None, got {type(yaml_crop_token).__name__}"
            )
        raw_crop_token = (
            crop_auth_token_override
            if crop_auth_token_override
            else (yaml_crop_token if yaml_crop_token else (os.environ.get("EDGE_CROP_TOKEN") or None))
        )

        raw_edge_node_id = cfg.get("edge_node_id")
        raw_nats_url = nats_cfg.get("url")
        raw_stream_name = nats_cfg.get("stream_name")
        raw_subject_prefix = nats_cfg.get("subject_prefix")

        return cls(
            cameras=cfg["cameras"],
            detector=detector,
            tracker_factory=_make_tracker,
            mod_gate_factory=mod_gate_factory,
            reid_embedder=reid_embedder,
            lazy_gate_factory=lazy_gate_factory,
            topology=topology,
            edge_node_id=str("edge-box-01" if raw_edge_node_id is None else raw_edge_node_id),
            nats_url=str("nats://localhost:4222" if raw_nats_url is None else raw_nats_url),
            stream_name=str("MTMC" if raw_stream_name is None else raw_stream_name),
            subject_prefix=str("mtmc" if raw_subject_prefix is None else raw_subject_prefix),
            target_fps=target_fps,
            publish_hz=publish_hz,
            heartbeat_interval_sec=heartbeat_interval_sec,
            read_timeout_ms=read_timeout_ms,
            metrics_port=metrics_port,
            decoder_backend=decoder_backend,
            batch_coalesce_ms=worker_cfg.get("batch_coalesce_ms"),
            crop_http_host=crop_http_host,
            crop_http_port=crop_http_port_raw,
            crop_ttl_ms=30_000 if raw_crop_ttl is None else raw_crop_ttl,
            crop_max_items=512 if raw_crop_max_items is None else raw_crop_max_items,
            crop_cache_hz=2.0 if raw_crop_cache_hz is None else raw_crop_cache_hz,
            crop_redact_faces=False if raw_crop_redact is None else raw_crop_redact,
            crop_auth_token=raw_crop_token,
            tracker_backend=effective_tracker_backend,
        )

    @property
    def metrics_port(self) -> int | None:
        """Return the bound Prometheus HTTP port when started, or configured metrics_port."""
        if self._metrics_server is not None:
            return int(self._metrics_server.server_port)
        return self._metrics_port

    @property
    def crop_server_port(self) -> int | None:
        """Return the bound crop HTTP server port when started, or configured crop_http_port."""
        if self._crop_server is not None and self._crop_server.bound_port is not None:
            return int(self._crop_server.bound_port)
        return self._crop_http_port

    def _event_ts_ms(self, pkt: FramePacket) -> int:
        src = self._sources[pkt.cam_id]
        raw_ts = (
            pkt.ts_ms + self._mono_to_epoch_ms
            if getattr(src, "uses_monotonic_ts", False)
            else pkt.ts_ms
        )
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

    def _project_world_xy(
        self,
        cam_id: str,
        foot_xy: tuple[float, float],
        *,
        count_oob: bool = True,
    ) -> list[float] | None:
        if (
            cam_id in self._homography_disabled_cams
            or self._topology is None
            or not self._topology.has_homography(cam_id)
        ):
            return None
        projected = self._topology.project_foot_to_world(cam_id, foot_xy)
        if projected is None:
            if count_oob:
                self._homography_oob_counter.labels(cam_id=cam_id).inc()
            return None
        return [float(projected[0]), float(projected[1])]

    def _cache_fallback_crops(
        self,
        cam_id: str,
        frame_bgr: np.ndarray,
        updates: Sequence[FallbackKeyframeCandidate],
    ) -> None:
        for fb in updates:
            crop = extract_bbox_crop(frame_bgr, fb.bbox_xywh)
            if crop is None:
                continue
            key = (cam_id, fb.local_id)
            if key in self._fallback_crops:
                self._fallback_crops.move_to_end(key)
            self._fallback_crops[key] = crop
            while len(self._fallback_crops) > self._max_fallback_crops:
                self._fallback_crops.popitem(last=False)

    def _collect_closed_fallbacks(
        self,
        *,
        pkt_idx: int,
        cam_id: str,
        closed_events: Sequence[ClosedTrackEvent],
        pending_items: list[_PendingReIDItem],
        active_keys: set[tuple[str, int]] | None = None,
    ) -> None:
        if self._lazy_gates is None or not closed_events:
            return
        gate = self._lazy_gates.get(cam_id)
        if gate is None:
            return
        fallbacks, sent_counts = gate.on_tracks_closed(closed_events)
        closed_by_id = {closed.local_id: closed for closed in closed_events}
        for closed in closed_events:
            closed.keyframes_sent = sent_counts.get(closed.local_id, closed.keyframes_sent)
        fb_ids = {fb.local_id for fb in fallbacks}
        for closed in closed_events:
            if closed.local_id not in fb_ids:
                self._fallback_crops.pop((cam_id, closed.local_id), None)
        for fb in fallbacks:
            crop = self._fallback_crops.pop((cam_id, fb.local_id), None)
            if crop is None:
                continue
            if active_keys is not None and (cam_id, fb.local_id) in active_keys:
                continue
            world_xy = self._project_world_xy(cam_id, fb.foot_xy, count_oob=False)
            pending_items.append(
                _PendingReIDItem(
                    kind="fallback",
                    pkt_idx=pkt_idx,
                    cam_id=cam_id,
                    local_id=fb.local_id,
                    cls_name=fb.cls_name,
                    frame_id=fb.frame_id,
                    ts_ms=fb.ts_ms,
                    trigger_reason=fb.trigger_reason,
                    quality_score=fb.quality_score,
                    occlusion_iou=fb.occlusion_iou,
                    world_xy=world_xy,
                    crop_bgr=crop,
                    closed_event=closed_by_id.get(fb.local_id),
                )
            )

    def _run_reid_batch_sync(
        self,
        pending_items: Sequence[_PendingReIDItem],
        *,
        check_collapse: bool = True,
        raise_on_extract_error: bool = False,
    ) -> list[tuple[_PendingReIDItem, TrackletKeyframeEvent]]:
        if not pending_items or self._reid_embedder is None:
            return []

        crops = [item.crop_bgr for item in pending_items]
        try:
            raw_embs = self._reid_embedder.extract_batch(crops)
        except Exception as exc:
            if raise_on_extract_error:
                raise
            self._log.warning(
                f"Re-ID batch extraction failed: {exc}",
                error_code=ErrorCode.CV_MTMC_001,
                context={"batch_size": len(crops)},
            )
            return []

        raw_arr = np.asarray(raw_embs, dtype=np.float32)
        if raw_arr.ndim != 2 or raw_arr.shape[0] != len(pending_items):
            if raise_on_extract_error:
                raise ValueError(
                    f"Re-ID embedder returned invalid shape {raw_arr.shape} for batch size {len(pending_items)}"
                )
            self._log.warning(
                f"Re-ID embedder returned invalid shape {raw_arr.shape} for batch size {len(pending_items)}",
                error_code=ErrorCode.CV_MTMC_001,
                context={"batch_size": len(pending_items), "shape": list(raw_arr.shape)},
            )
            return []

        for item in pending_items:
            self._reid_forward_passes_counter.labels(cam_id=item.cam_id).inc()

        normed_embs, valid_mask = normalize_and_validate_embeddings(
            raw_arr, expected_dim=_REID_EMBEDDING_DIM
        )

        if check_collapse and bool(np.any(valid_mask)):
            seen_tracks: set[tuple[str, int]] = set()
            distinct_vecs: list[np.ndarray] = []
            for idx, item in enumerate(pending_items):
                if bool(valid_mask[idx]):
                    trk_key = (item.cam_id, item.local_id)
                    if trk_key not in seen_tracks:
                        seen_tracks.add(trk_key)
                        distinct_vecs.append(normed_embs[idx])
            if len(distinct_vecs) >= 4:
                collapsed, mean_cos = detect_embedding_collapse(np.stack(distinct_vecs, axis=0))
                if collapsed:
                    self._reid_collapse_warnings_counter.inc()
                    self._log.warning(
                        f"Re-ID embedding collapse detected (mean_cos={mean_cos:.4f})",
                        error_code=ErrorCode.CV_MTMC_001,
                        context={
                            "mean_cos": round(mean_cos, 4),
                            "distinct_tracks": len(distinct_vecs),
                        },
                    )

        validated: list[tuple[_PendingReIDItem, TrackletKeyframeEvent]] = []
        for idx, item in enumerate(pending_items):
            if not bool(valid_mask[idx]):
                self._log.warning(
                    f"Invalid Re-ID embedding for {item.cam_id} local_id={item.local_id}",
                    cam_id=item.cam_id,
                    frame_id=item.frame_id,
                    error_code=ErrorCode.CV_MTMC_001,
                    context={"local_id": item.local_id},
                )
                continue
            emb_b64 = encode_embedding_f16_b64(normed_embs[idx], expected_dim=_REID_EMBEDDING_DIM)
            kf_ev = TrackletKeyframeEvent(
                cam_id=item.cam_id,
                local_id=item.local_id,
                cls_name=item.cls_name,
                frame_id=item.frame_id,
                ts_ms=item.ts_ms,
                trigger_reason=item.trigger_reason,
                quality_score=item.quality_score,
                occlusion_iou=item.occlusion_iou,
                world_xy=item.world_xy,
                emb_dim=_REID_EMBEDDING_DIM,
                emb_dtype="float16",
                emb_norm="l2",
                emb_b64=emb_b64,
            )
            validated.append((item, kf_ev))
        return validated

    def _process_batch_sync(
        self,
        packets: list[FramePacket],
    ) -> list[tuple[FramePacket, int, list[TrackState], list[ClosedTrackEvent]]]:
        self._pending_batch_keyframes.clear()
        self._pending_batch_world_xy.clear()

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
            frame_h, frame_w = pkt.image_bgr.shape[:2]
            frame_wh = (int(frame_w), int(frame_h))
            expected_wh = self._initial_frame_wh.get(pkt.cam_id)
            if expected_wh is None:
                self._initial_frame_wh[pkt.cam_id] = frame_wh
            elif frame_wh != expected_wh:
                if pkt.cam_id not in self._homography_disabled_cams:
                    self._homography_disabled_cams.add(pkt.cam_id)
                    self._log.error(
                        f"Frame geometry changed for {pkt.cam_id}: {expected_wh} -> {frame_wh}; "
                        "disabling homography projection",
                        cam_id=pkt.cam_id,
                        frame_id=pkt.frame_id,
                        error_code=ErrorCode.CV_INGEST_004,
                        context={"expected_wh": list(expected_wh), "actual_wh": list(frame_wh)},
                    )
            else:
                self._homography_disabled_cams.discard(pkt.cam_id)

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

            pkt_id = id(pkt)
            for trk in active_tracks:
                self._pending_batch_world_xy[(pkt_id, trk.local_id)] = self._project_world_xy(
                    pkt.cam_id, trk.foot_xy, count_oob=True
                )

            batch_outputs.append((pkt, event_ts_ms, active_tracks, closed_events))

        if self._reid_embedder is not None and self._lazy_gates is not None:
            pending_items: list[_PendingReIDItem] = []
            active_keys: set[tuple[str, int]] = set()
            for pkt_idx, (pkt, event_ts_ms, active_tracks, closed_events) in enumerate(batch_outputs):
                gate = self._lazy_gates[pkt.cam_id]
                frame_h, frame_w = pkt.image_bgr.shape[:2]
                candidates = gate.evaluate(
                    active_tracks,
                    frame_id=pkt.frame_id,
                    ts_ms=event_ts_ms,
                    frame_wh=(frame_w, frame_h),
                    frame_bgr=pkt.image_bgr,
                )
                skipped_count = max(0, len(active_tracks) - len(candidates))
                self._cache_fallback_crops(
                    pkt.cam_id, pkt.image_bgr, gate.consume_fallback_updates()
                )
                pkt_id = id(pkt)
                for cand in candidates:
                    crop = extract_bbox_crop(pkt.image_bgr, cand.bbox_xywh)
                    if crop is None:
                        skipped_count += 1
                        continue
                    active_keys.add((pkt.cam_id, cand.local_id))
                    pending_items.append(
                        _PendingReIDItem(
                            kind="active",
                            pkt_idx=pkt_idx,
                            cam_id=pkt.cam_id,
                            local_id=cand.local_id,
                            cls_name=cand.cls_name,
                            frame_id=cand.frame_id,
                            ts_ms=cand.ts_ms,
                            trigger_reason=cand.trigger_reason,
                            quality_score=cand.quality_score,
                            occlusion_iou=cand.occlusion_iou,
                            world_xy=self._pending_batch_world_xy.get((pkt_id, cand.local_id)),
                            crop_bgr=crop,
                        )
                    )
                if skipped_count > 0:
                    self._reid_skipped_counter.labels(cam_id=pkt.cam_id).inc(skipped_count)

                self._collect_closed_fallbacks(
                    pkt_idx=pkt_idx,
                    cam_id=pkt.cam_id,
                    closed_events=closed_events,
                    pending_items=pending_items,
                    active_keys=active_keys,
                )

            results = self._run_reid_batch_sync(
                pending_items, check_collapse=True, raise_on_extract_error=False
            )
            for item, kf_ev in results:
                pkt_id = id(batch_outputs[item.pkt_idx][0])
                active_kfs, fallback_kfs = self._pending_batch_keyframes.setdefault(
                    pkt_id, ([], [])
                )
                if item.kind == "active":
                    self._lazy_gates[item.cam_id].commit_keyframe(
                        item.local_id,
                        ts_ms=item.ts_ms,
                        quality_score=item.quality_score,
                        trigger_reason=item.trigger_reason,
                    )
                    self._fallback_crops.pop((item.cam_id, item.local_id), None)
                    active_kfs.append(kf_ev)
                else:
                    assert item.closed_event is not None
                    item.closed_event.keyframes_sent += 1
                    fallback_kfs.append(kf_ev)

        if self._crop_buffer is not None:
            crop_ts_ms = time.time_ns() // 1_000_000
            for pkt, _event_ts_ms, active_tracks, _closed_events in batch_outputs:
                frame_bgr = getattr(pkt, "image_bgr", None)
                if frame_bgr is None:
                    continue
                active_kfs, _ = self._pending_batch_keyframes.get(id(pkt), ([], []))
                kf_local_ids = {kf.local_id for kf in active_kfs}
                for trk in active_tracks:
                    self._crop_buffer.put(
                        pkt.cam_id,
                        trk.local_id,
                        pkt.frame_id,
                        crop_ts_ms,
                        frame_bgr,
                        bbox_xywh=trk.bbox_xywh,
                        force=trk.local_id in kf_local_ids,
                    )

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

    def _flush_and_finalize_sync(
        self,
    ) -> tuple[list[TrackletKeyframeEvent], list[tuple[str, list[ClosedTrackEvent]]]]:
        fallback_keyframes: list[TrackletKeyframeEvent] = []
        try:
            flushed = self._flush_all_trackers_sync()
            if self._lazy_gates is not None and flushed:
                pending_fallbacks: list[_PendingReIDItem] = []
                for pkt_idx, (cam_id, closed_list) in enumerate(flushed):
                    self._collect_closed_fallbacks(
                        pkt_idx=pkt_idx,
                        cam_id=cam_id,
                        closed_events=closed_list,
                        pending_items=pending_fallbacks,
                    )
                if pending_fallbacks and self._reid_embedder is not None:
                    with suppress(Exception):
                        results = self._run_reid_batch_sync(
                            pending_fallbacks,
                            check_collapse=False,
                            raise_on_extract_error=True,
                        )
                        for item, kf_ev in results:
                            assert item.closed_event is not None
                            item.closed_event.keyframes_sent += 1
                            fallback_keyframes.append(kf_ev)
            return fallback_keyframes, flushed
        finally:
            if self._lazy_gates is not None:
                for gate in self._lazy_gates.values():
                    gate.reset()
            self._fallback_crops.clear()
            self._pending_batch_keyframes.clear()
            self._pending_batch_world_xy.clear()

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
            pkt_id = id(pkt)
            cam_fps = per_cam_fps.get(pkt.cam_id, 0.0)
            has_homography = bool(
                pkt.cam_id not in self._homography_disabled_cams
                and self._topology is not None
                and self._topology.has_homography(pkt.cam_id)
            )
            coord_space: CoordSpace = "world" if has_homography else "pixel"
            objects: list[TrackletObject] = []
            for trk in active_tracks:
                cache_key = (pkt_id, trk.local_id)
                if cache_key in self._pending_batch_world_xy:
                    world_xy = self._pending_batch_world_xy.pop(cache_key)
                else:
                    world_xy = self._project_world_xy(pkt.cam_id, trk.foot_xy, count_oob=True)
                objects.append(
                    TrackletObject(
                        local_id=trk.local_id,
                        cls_id=trk.cls_id,
                        cls_name=trk.cls_name,
                        conf=trk.conf,
                        bbox_xywh=list(trk.bbox_xywh),
                        foot_xy=list(trk.foot_xy),
                        world_xy=world_xy,
                        is_occluded=trk.is_occluded,
                    )
                )
            self._publisher.stage_update(
                TrackletUpdateEvent(
                    cam_id=pkt.cam_id,
                    edge_node_id=self._edge_node_id,
                    frame_id=pkt.frame_id,
                    ts_ms=event_ts_ms,
                    fps=float(cam_fps if cam_fps > 0.0 else pkt.fps),
                    coord_space=coord_space,
                    objects=objects,
                )
            )
            active_kfs, fallback_kfs = self._pending_batch_keyframes.pop(pkt_id, ([], []))
            for kf in active_kfs:
                self._publisher.queue_keyframe(kf)
            for kf in fallback_kfs:
                self._publisher.queue_keyframe(kf)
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

    def _warmup_models_sync(self) -> None:
        self._detector.warmup()
        if self._reid_embedder is not None:
            self._reid_embedder.warmup()

    async def start(self) -> None:
        """Start metrics server, single CUDA thread executor, detector/ReID warmup, sources, and NATS."""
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

            if self._crop_server is not None:
                await self._crop_server.start()

            self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edge-gpu")
            await loop.run_in_executor(self._gpu_executor, self._warmup_models_sync)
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
                        fallback_kfs, flushed = await loop.run_in_executor(
                            executor,
                            self._flush_and_finalize_sync,
                        )
                        for kf in fallback_kfs:
                            self._publisher.queue_keyframe(kf)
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
                if self._crop_server is not None:
                    with suppress(Exception):
                        await self._crop_server.stop()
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

    def _poll_source(self, cam_id: str, src: FrameSource) -> FramePacket | None:
        try:
            return src.read()
        except Exception as exc:  # noqa: BLE001
            self._log.warning(
                f"Frame read failed for {cam_id}: {exc}",
                cam_id=cam_id,
                error_code=ErrorCode.CV_INGEST_001,
            )
            return None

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
        has_received_packet = False
        mono_flags = [
            bool(getattr(src, "uses_monotonic_ts", False))
            for src in self._sources.values()
        ]
        all_live_rtsp = bool(mono_flags) and all(mono_flags)
        if any(mono_flags) and not all_live_rtsp:
            self._log.warning(
                "Mixed monotonic/wall-clock frame sources detected; falling back to target_fps pacing",
                error_code=ErrorCode.CV_INGEST_001,
            )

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
                    pending: dict[str, FramePacket] = {}
                    for cam_id, src in self._sources.items():
                        pkt = self._poll_source(cam_id, src)
                        if pkt is not None:
                            pending[cam_id] = pkt

                    if self._batch_coalesce_sec > 0.0 and pending:
                        connected_cams = {
                            cid
                            for cid, s in self._sources.items()
                            if getattr(s, "is_connected", True)
                        }
                        if connected_cams and not connected_cams.issubset(pending):
                            coalesce_deadline = now + self._batch_coalesce_sec
                            while (
                                connected_cams
                                and not connected_cams.issubset(pending)
                                and not self._stop_event.is_set()
                                and time.monotonic() < coalesce_deadline
                            ):
                                await asyncio.sleep(0.001)
                                for cam_id, src in self._sources.items():
                                    if cam_id in pending or not getattr(src, "is_connected", True):
                                        continue
                                    pkt = self._poll_source(cam_id, src)
                                    if pkt is not None:
                                        pending[cam_id] = pkt
                                connected_cams = {
                                    cid
                                    for cid, s in self._sources.items()
                                    if getattr(s, "is_connected", True)
                                }

                    packets = [pending[cid] for cid in self._cam_ids if cid in pending]

                    if packets:
                        has_received_packet = True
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
                        if all_live_rtsp:
                            next_tick = now
                        else:
                            next_tick = max(now, next_tick + tick_interval)
                    else:
                        avg_fps, _ = self._sync_ingest_metrics(now)
                        if all_live_rtsp:
                            next_tick = now + min(0.002, tick_interval)
                        elif has_received_packet:
                            next_tick = max(now, next_tick + tick_interval)
                        else:
                            next_tick = now + min(0.002, tick_interval)
                    did_sync_metrics = True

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

                sleep_for = min(next_tick, next_flush, next_heartbeat) - time.monotonic()
                if sleep_for <= 0.0:
                    await asyncio.sleep(0)
                else:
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
        choices=["ultralytics", "trt", "color_box"],
        default=None,
        help="Optional detector backend override",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=None,
        help="Optional Prometheus metrics port override (0..65535, or -1 to disable)",
    )
    parser.add_argument(
        "--crop-http-port",
        type=int,
        default=None,
        help="Optional on-demand JPEG crop HTTP server port override (0..65535, or -1 to disable)",
    )
    parser.add_argument(
        "--crop-http-host",
        type=str,
        default=None,
        help="Optional on-demand JPEG crop HTTP server bind host override",
    )
    parser.add_argument(
        "--tracker-backend",
        choices=["python", "rust", "auto"],
        default=None,
        help="Optional SCT tracker backend override",
    )
    args = parser.parse_args(argv)
    if args.metrics_port is not None and (args.metrics_port < -1 or args.metrics_port > 65535):
        parser.error("--metrics-port must be in 0..65535 or -1 to disable")
    if args.crop_http_port is not None and (args.crop_http_port < -1 or args.crop_http_port > 65535):
        parser.error("--crop-http-port must be in 0..65535 or -1 to disable")
    return args


async def _run_cli(args: argparse.Namespace) -> None:
    metrics_port_override: int | None | object
    if args.metrics_port is None:
        metrics_port_override = _UNSET
    elif args.metrics_port == -1:
        metrics_port_override = None
    else:
        metrics_port_override = args.metrics_port

    crop_http_port_override: int | None | object
    if args.crop_http_port is None:
        crop_http_port_override = _UNSET
    elif args.crop_http_port == -1:
        crop_http_port_override = None
    else:
        crop_http_port_override = args.crop_http_port

    worker = EdgeWorker.from_config(
        args.config,
        detector_type_override=args.detector,
        metrics_port_override=metrics_port_override,
        crop_http_port_override=crop_http_port_override,
        crop_http_host_override=args.crop_http_host,
        tracker_backend_override=args.tracker_backend,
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
