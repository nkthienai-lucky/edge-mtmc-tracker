"""Frame sources for deterministic offline sequences and thread-safe RTSP ingest."""

from __future__ import annotations

import configparser
import json
import math
import os
import re
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import IO, Any, Self
from urllib.parse import urlsplit, urlunsplit

# Must be set once at module import before FFmpeg capture initialization; never use stimeout.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")

import cv2
import numpy as np

from common.errors import ErrorCode
from common.logging import StructuredLogger, get_logger
from tracking.types import FramePacket

_DEFAULT_RTSP_FPS = 15.0
_DEFAULT_VIDEO_FPS = 10.0
_MAX_VALID_FPS = 240.0
_INITIAL_BACKOFF_SEC = 1.0
_MAX_BACKOFF_SEC = 30.0
_JOIN_TIMEOUT_SEC = 2.0
_STDERR_TAIL_LINES = 32
_NVDEC_ERROR_TOKENS = (
    "cuda",
    "nvdec",
    "cuvid",
    "hwaccel",
    "hardware",
    "unsupported",
    "codec",
    "no capable",
    "libcuda",
    "nvcuvid",
    "decoder",
)


def _redact_rtsp_url(url: str) -> str:
    """Redact embedded username/password from an RTSP/RTSPS URL before logging."""
    try:
        parts = urlsplit(url)
        if parts.username is None and parts.password is None:
            return url
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = parts.port
        netloc = f"***@{host}" if port is None else f"***@{host}:{port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        return re.sub(r"(rtsps?://)([^\s/'\"]+@)", r"\1***@", url, flags=re.IGNORECASE)


def _redact_text(
    text: str,
    raw_url: str | None = None,
    safe_url: str | None = None,
) -> str:
    """Scrub raw RTSP/RTSPS URLs and embedded credentials from exception/stderr text."""
    out = text
    if raw_url and safe_url and raw_url != safe_url:
        out = out.replace(raw_url, safe_url)
    if re.search(r"rtsps?://", out, re.IGNORECASE):
        out = re.sub(r"(rtsps?://)([^\s/'\"]+@)", r"\1***@", out, flags=re.IGNORECASE)
    return out


def _validate_fps(value: float, source_desc: str) -> float:
    """Validate a finite positive FPS scalar below _MAX_VALID_FPS."""
    if isinstance(value, bool):
        raise TypeError(f"Invalid boolean FPS from {source_desc}: {value!r}")
    fps = float(value)
    if not math.isfinite(fps) or fps <= 0.0 or fps > _MAX_VALID_FPS:
        raise ValueError(f"Invalid FPS {fps!r} from {source_desc}")
    return fps


def _find_seqinfo_path(video_path: Path, explicit_seqinfo: Path | str | None) -> Path | None:
    """Locate seqinfo.ini either from explicit path or next to/above video_path."""
    if explicit_seqinfo is not None:
        path = Path(explicit_seqinfo)
        if not path.is_file():
            raise FileNotFoundError(f"Missing seqinfo.ini at {path}")
        return path

    for candidate in (
        video_path.parent / "seqinfo.ini",
        video_path.parent.parent / "seqinfo.ini",
    ):
        if candidate.is_file():
            return candidate
    return None


def _read_fps_from_seqinfo(
    seqinfo_path: Path,
    default_fps: float = _DEFAULT_VIDEO_FPS,
) -> float:
    """Parse frameRate from seqinfo.ini after stripping git conflict markers."""
    raw_text = seqinfo_path.read_text(encoding="utf-8")
    cleaned = _strip_git_conflict_markers(raw_text)
    parser = configparser.ConfigParser()
    parser.read_string(cleaned)
    if not parser.has_section("Sequence"):
        raise ValueError(f"Missing [Sequence] section in {seqinfo_path}")
    return _validate_fps(
        float(parser["Sequence"].get("frameRate", default_fps)),
        str(seqinfo_path),
    )


def _parse_ffprobe_rate(raw_rate: object, fallback_fps: float) -> float:
    """Parse ffprobe r_frame_rate strings such as '30000/1001' into a bounded float."""
    if not isinstance(raw_rate, str):
        return fallback_fps
    text = raw_rate.strip()
    if not text:
        return fallback_fps
    try:
        if "/" in text:
            num_str, den_str = text.split("/", 1)
            den = float(den_str)
            if den == 0.0:
                return fallback_fps
            fps = float(num_str) / den
        else:
            fps = float(text)
    except ValueError:
        return fallback_fps
    if math.isfinite(fps) and 0.0 < fps <= _MAX_VALID_FPS:
        return fps
    return fallback_fps


def _probe_stream_geometry(
    target: str,
    *,
    is_rtsp: bool,
    timeout_us: int | None = None,
    timeout_sec: float = 7.0,
    default_fps: float = _DEFAULT_RTSP_FPS,
) -> tuple[int, int, float]:
    """Probe (width, height, fps) of the primary video stream via ffprobe."""
    cmd = ["ffprobe", "-v", "error"]
    if is_rtsp:
        effective_us = 5_000_000 if timeout_us is None else int(timeout_us)
        cmd.extend(["-rtsp_transport", "tcp", "-timeout", str(effective_us)])
    cmd.extend(
        [
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "json",
            target,
        ]
    )
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=True,
    )
    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("ffprobe returned no video streams")
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"ffprobe returned invalid geometry {width}x{height}")
    fps = _parse_ffprobe_rate(stream.get("r_frame_rate"), default_fps)
    return width, height, fps


def _build_ffmpeg_nvdec_cmd(
    target: str,
    *,
    width: int,
    height: int,
    is_rtsp: bool,
    timeout_us: int | None = None,
) -> list[str]:
    """Build an FFmpeg NVDEC rawvideo BGR24 command with -timeout before -i."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-hwaccel", "cuda"]
    if is_rtsp:
        effective_us = 5_000_000 if timeout_us is None else int(timeout_us)
        cmd.extend(["-rtsp_transport", "tcp", "-timeout", str(effective_us)])
    cmd.extend(
        [
            "-i",
            target,
            "-vf",
            f"scale={width}:{height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
    )
    return cmd


def _start_stderr_drain(
    pipe: IO[bytes] | IO[str] | None,
    *,
    name: str,
    max_lines: int = _STDERR_TAIL_LINES,
    lock: threading.Lock | None = None,
) -> tuple[threading.Thread | None, deque[str]]:
    """Drain subprocess stderr in a daemon thread into a bounded line ring buffer."""
    tail: deque[str] = deque(maxlen=max_lines)
    if pipe is None:
        return None, tail

    def _drain() -> None:
        try:
            while True:
                with suppress(OSError, ValueError):
                    raw = pipe.readline(4096)
                    if not raw:
                        break
                    text = (
                        raw.decode("utf-8", errors="replace")
                        if isinstance(raw, (bytes, bytearray))
                        else str(raw)
                    )
                    line = text.rstrip("\r\n")
                    if line:
                        if lock is not None:
                            with lock:
                                tail.append(line)
                        else:
                            tail.append(line)
                    continue
                break
        finally:
            with suppress(Exception):
                pipe.close()

    thread = threading.Thread(target=_drain, name=name, daemon=True)
    thread.start()
    return thread, tail


def _terminate_process(
    proc: subprocess.Popen[bytes] | None,
    drain_thread: threading.Thread | None = None,
    *,
    timeout_sec: float = _JOIN_TIMEOUT_SEC,
) -> None:
    """Terminate/wait/kill an FFmpeg subprocess, join its stderr thread, and close pipes."""
    if proc is not None:
        if proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.kill()
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=timeout_sec)
        else:
            with suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=timeout_sec)
    if drain_thread is not None:
        drain_thread.join(timeout=timeout_sec)
    if proc is not None:
        if proc.stdout is not None:
            with suppress(OSError, ValueError):
                proc.stdout.close()
        if proc.stderr is not None:
            with suppress(OSError, ValueError):
                proc.stderr.close()


_MAX_CONSECUTIVE_BLOCKING_STALLS = 1000


def _read_exact_frame(stdout: IO[bytes], frame_bytes: int) -> bytes:
    """Read up to frame_bytes from a rawvideo pipe, assembling split chunks unless EOF."""
    chunks: list[bytes] = []
    remaining = frame_bytes
    stalls = 0
    while remaining > 0:
        try:
            chunk = stdout.read(remaining)
        except BlockingIOError as exc:
            stalls += 1
            if stalls > _MAX_CONSECUTIVE_BLOCKING_STALLS:
                raise TimeoutError(
                    f"Pipe read stalled after {_MAX_CONSECUTIVE_BLOCKING_STALLS} consecutive BlockingIOError retries"
                ) from exc
            time.sleep(0.0005)
            continue
        if chunk is None:
            stalls += 1
            if stalls > _MAX_CONSECUTIVE_BLOCKING_STALLS:
                raise TimeoutError(
                    f"Pipe read stalled after {_MAX_CONSECUTIVE_BLOCKING_STALLS} consecutive None returns"
                )
            time.sleep(0.0005)
            continue
        if not chunk:
            break
        stalls = 0
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class _FrameRingBuffer:
    """Fixed-slot ring buffer of uint8 BGR frame arrays, preferring pinned host memory on CUDA."""

    def __init__(
        self,
        slots: int = 6,
        height: int = 0,
        width: int = 0,
        *,
        prefer_pinned: bool = True,
    ) -> None:
        if slots < 1:
            raise ValueError(f"slots must be >= 1, got {slots}")
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {(height, width)}")
        self._slots = int(slots)
        self._height = int(height)
        self._width = int(width)
        self._idx = 0
        self._tensors: list[Any] = []
        self._buffers: list[np.ndarray] = []

        if prefer_pinned:
            try:
                import torch

                if torch.cuda.is_available():
                    tensors = [
                        torch.empty(
                            (self._height, self._width, 3), dtype=torch.uint8, pin_memory=True
                        )
                        for _ in range(self._slots)
                    ]
                    self._tensors = tensors
                    self._buffers = [t.numpy() for t in tensors]
            except Exception:  # noqa: BLE001
                self._tensors = []
                self._buffers = []

        if not self._buffers:
            self._buffers = [
                np.empty((self._height, self._width, 3), dtype=np.uint8)
                for _ in range(self._slots)
            ]

    def next_buffer(self) -> np.ndarray:
        """Return the next slot buffer in round-robin order."""
        if not self._buffers:
            raise RuntimeError("_FrameRingBuffer has been cleared")
        buf = self._buffers[self._idx]
        self._idx = (self._idx + 1) % self._slots
        return buf

    def clear(self) -> None:
        """Release buffer and pinned tensor references."""
        self._buffers = []
        self._tensors = []
        self._idx = 0


def _read_exact_frame_into(
    stdout: IO[bytes],
    height: int,
    width: int,
    *,
    out_buf: np.ndarray | None = None,
) -> tuple[np.ndarray | None, int]:
    """Read an exact BGR24 frame directly into out_buf or a preallocated uint8 ndarray."""
    h = int(height)
    w = int(width)
    if h <= 0 or w <= 0:
        raise ValueError(f"height and width must be positive, got {(height, width)}")
    frame_bytes = h * w * 3
    if out_buf is not None:
        if out_buf.shape != (h, w, 3) or out_buf.dtype != np.uint8:
            raise ValueError(
                f"out_buf must have shape {(h, w, 3)} and dtype uint8, "
                f"got shape={out_buf.shape} dtype={out_buf.dtype}"
            )
        if not out_buf.flags.c_contiguous:
            raise ValueError("out_buf must be C-contiguous")
        if not out_buf.flags.writeable:
            raise ValueError("out_buf must be writeable")

    if hasattr(stdout, "readinto"):
        arr = out_buf if out_buf is not None else np.empty((h, w, 3), dtype=np.uint8)
        mv = memoryview(arr).cast("B")
        offset = 0
        stalls = 0
        while offset < frame_bytes:
            try:
                n = stdout.readinto(mv[offset:])
            except BlockingIOError as exc:
                written = int(getattr(exc, "characters_written", 0) or 0)
                if written > 0:
                    offset = min(frame_bytes, offset + written)
                    stalls = 0
                    continue
                stalls += 1
                if stalls > _MAX_CONSECUTIVE_BLOCKING_STALLS:
                    raise TimeoutError(
                        f"Pipe readinto stalled after {_MAX_CONSECUTIVE_BLOCKING_STALLS} consecutive BlockingIOError retries"
                    ) from exc
                time.sleep(0.0005)
                continue
            if n is None:
                stalls += 1
                if stalls > _MAX_CONSECUTIVE_BLOCKING_STALLS:
                    raise TimeoutError(
                        f"Pipe readinto stalled after {_MAX_CONSECUTIVE_BLOCKING_STALLS} consecutive None returns"
                    )
                time.sleep(0.0005)
                continue
            if n == 0:
                return None, offset
            stalls = 0
            offset += int(n)
        return arr, offset

    raw = _read_exact_frame(stdout, frame_bytes)
    if len(raw) != frame_bytes:
        return None, len(raw)
    src = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
    if out_buf is not None:
        np.copyto(out_buf, src)
        return out_buf, len(raw)
    return src.copy(), len(raw)


def _is_nvdec_hardware_error(stderr_lines: Sequence[str]) -> bool:
    """Return True when FFmpeg stderr indicates a CUDA/NVDEC or codec support failure."""
    joined = " ".join(stderr_lines).lower()
    return any(token in joined for token in _NVDEC_ERROR_TOKENS)


def _strip_git_conflict_markers(raw: str) -> str:
    """Keep the incoming branch when a text file is wrapped in git conflict markers."""
    lines = raw.splitlines(keepends=True)
    if not any(line.startswith(("<<<<<<<", "=======", ">>>>>>>")) for line in lines):
        return raw

    out: list[str] = []
    state = "normal"
    for line in lines:
        if line.startswith("<<<<<<<"):
            if state != "normal":
                raise ValueError("Nested or unexpected '<<<<<<<' git conflict marker.")
            state = "ours"
        elif line.startswith("======="):
            if state != "ours":
                raise ValueError("Unexpected '=======' git conflict marker without '<<<<<<<'.")
            state = "theirs"
        elif line.startswith(">>>>>>>"):
            if state != "theirs":
                raise ValueError("Unexpected '>>>>>>>' git conflict marker without '======='.")
            state = "normal"
        elif state in ("normal", "theirs"):
            out.append(line)

    if state != "normal":
        raise ValueError("Unclosed git conflict marker in text.")
    return "".join(out)


def _is_valid_frame(image: np.ndarray | None) -> bool:
    """Return True when decoded image is a non-empty 3-channel BGR array."""
    return (
        image is not None
        and image.size > 0
        and image.ndim == 3
        and image.shape[0] > 0
        and image.shape[1] > 0
    )


class FrameSource(ABC):
    """Abstract frame source shared by offline evaluation and online edge workers."""

    @abstractmethod
    def open(self) -> None:
        """Open the underlying frame stream or sequence."""

    @abstractmethod
    def read(self) -> FramePacket | None:
        """Return the next available FramePacket, or None if unavailable/EOF."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying resources and stop background capture if active."""

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


class ImageSequenceSource(FrameSource):
    """Deterministic frame source over a MOTChallenge/VisDrone image sequence directory."""

    def __init__(
        self,
        seq_dir: Path | str,
        cam_id: str,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._seq_dir = Path(seq_dir)
        self._cam_id = cam_id
        self._log = logger if logger is not None else get_logger("edge.ingest")

        seqinfo_path = self._seq_dir / "seqinfo.ini"
        if not seqinfo_path.is_file():
            raise FileNotFoundError(f"Missing seqinfo.ini at {seqinfo_path}")

        parser = configparser.ConfigParser()
        parser.read(seqinfo_path, encoding="utf-8")
        if not parser.has_section("Sequence"):
            raise ValueError(f"Missing [Sequence] section in {seqinfo_path}")

        seq = parser["Sequence"]
        im_dir_name = seq.get("imDir", "img1")
        raw_ext = seq.get("imExt", ".jpg").strip()
        if not raw_ext:
            raise ValueError(f"Empty imExt in {seqinfo_path}")
        self._im_ext = raw_ext if raw_ext.startswith(".") else f".{raw_ext}"
        self._fps = float(seq.get("frameRate", "30"))
        if not math.isfinite(self._fps) or self._fps <= 0.0:
            raise ValueError(f"Invalid frameRate {self._fps!r} in {seqinfo_path}")

        self._img_dir = self._seq_dir / im_dir_name
        if not self._img_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory at {self._img_dir}")

        self._paths: list[Path] = []
        self._idx = 0
        self._opened = False
        self._corrupt_frames_count = 0

    @property
    def cam_id(self) -> str:
        """Camera or sequence identifier."""
        return self._cam_id

    @property
    def fps(self) -> float:
        """Configured sequence frame rate."""
        return self._fps

    @property
    def corrupt_frames_count(self) -> int:
        """Number of unreadable or empty frames skipped."""
        return self._corrupt_frames_count

    def open(self) -> None:
        """Scan image files sorted numerically and reset to frame 1."""
        self._paths = sorted(
            (p for p in self._img_dir.glob(f"*{self._im_ext}") if p.is_file()),
            key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name),
        )
        self._idx = 0
        self._opened = True

    def read(self) -> FramePacket | None:
        """Decode and return the next valid frame with 1-based frame_id, or None at EOF.

        Invariant: returned ``image_bgr`` aliases a 6-slot ``_FrameRingBuffer``;
        fewer than 6 live packets may be retained simultaneously without copying.
        """
        if not self._opened:
            return None

        while self._idx < len(self._paths):
            frame_id = self._idx + 1
            path = self._paths[self._idx]
            self._idx += 1

            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if not _is_valid_frame(image):
                self._corrupt_frames_count += 1
                self._log.warning(
                    f"Skipping corrupt image frame {path.name}",
                    cam_id=self._cam_id,
                    frame_id=frame_id,
                    error_code=ErrorCode.CV_INGEST_002,
                )
                continue

            ts_ms = round((frame_id - 1) * 1000.0 / self._fps)
            return FramePacket(
                cam_id=self._cam_id,
                frame_id=frame_id,
                ts_ms=ts_ms,
                fps=self._fps,
                image_bgr=image,
            )

        return None

    def close(self) -> None:
        """Close the sequence reader."""
        self._opened = False
        self._paths = []


class VideoFileSource(FrameSource):
    """Deterministic frame source over an offline video file (e.g. Synthehicle .mp4)."""

    def __init__(
        self,
        video_path: Path | str,
        cam_id: str,
        *,
        fps_override: float | None = None,
        seqinfo_path: Path | str | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._video_path = Path(video_path)
        self._cam_id = cam_id
        self._log = logger if logger is not None else get_logger("edge.ingest")

        if not self._video_path.is_file():
            raise FileNotFoundError(f"Missing video file at {self._video_path}")

        self._fps = self._resolve_initial_fps(fps_override, seqinfo_path)
        self._cap: cv2.VideoCapture | None = None
        self._opened = False
        self._frame_idx = 0
        self._corrupt_frames_count = 0

    @property
    def cam_id(self) -> str:
        """Camera identifier."""
        return self._cam_id

    @property
    def fps(self) -> float:
        """Resolved video frame rate."""
        return self._fps

    @property
    def corrupt_frames_count(self) -> int:
        """Number of corrupt or empty frames skipped."""
        return self._corrupt_frames_count

    def _resolve_initial_fps(
        self,
        fps_override: float | None,
        seqinfo_path: Path | str | None,
    ) -> float:
        if fps_override is not None:
            return _validate_fps(fps_override, "fps_override")

        resolved_seqinfo = _find_seqinfo_path(self._video_path, seqinfo_path)
        if resolved_seqinfo is not None:
            return _read_fps_from_seqinfo(resolved_seqinfo, default_fps=_DEFAULT_VIDEO_FPS)

        probe = cv2.VideoCapture(str(self._video_path))
        try:
            if probe.isOpened():
                raw_fps = float(probe.get(cv2.CAP_PROP_FPS) or 0.0)
                if math.isfinite(raw_fps) and 0.0 < raw_fps <= _MAX_VALID_FPS:
                    return raw_fps
        finally:
            probe.release()
        return _DEFAULT_VIDEO_FPS

    def open(self) -> None:
        """Open the video file for sequential decoding from frame 1."""
        self.close()
        cap = cv2.VideoCapture(str(self._video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video file {self._video_path}")
        self._cap = cap
        self._frame_idx = 0
        self._opened = True

    def read(self) -> FramePacket | None:
        """Decode and return the next valid frame with 1-based frame_id, or None at EOF.

        Invariant: returned ``image_bgr`` aliases a 6-slot ``_FrameRingBuffer``;
        fewer than 6 live packets may be retained simultaneously without copying.
        """
        if not self._opened or self._cap is None:
            return None

        while True:
            ok, image = self._cap.read()
            if not ok:
                return None

            self._frame_idx += 1
            frame_id = self._frame_idx
            if not _is_valid_frame(image):
                self._corrupt_frames_count += 1
                self._log.warning(
                    f"Skipping corrupt video frame {frame_id}",
                    cam_id=self._cam_id,
                    frame_id=frame_id,
                    error_code=ErrorCode.CV_INGEST_002,
                )
                continue

            ts_ms = round((frame_id - 1) * 1000.0 / self._fps)
            return FramePacket(
                cam_id=self._cam_id,
                frame_id=frame_id,
                ts_ms=ts_ms,
                fps=self._fps,
                image_bgr=image,
            )

    def close(self) -> None:
        """Release the underlying video capture idempotently."""
        self._opened = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class RTSPThreadedSource(FrameSource):
    """Thread-safe RTSP frame source keeping a single latest-frame pop slot."""

    uses_monotonic_ts: bool = True

    def __init__(
        self,
        cam_id: str,
        rtsp_url: str,
        read_timeout_ms: int = 5000,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._cam_id = cam_id
        self._rtsp_url = rtsp_url
        self._read_timeout_ms = int(read_timeout_ms)
        self._log = logger if logger is not None else get_logger("edge.ingest")

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: FramePacket | None = None
        self._frame_seq = 0
        self._corrupt_frames_count = 0
        self._reconnect_count = 0
        self._connected = False

    @property
    def cam_id(self) -> str:
        """Camera identifier."""
        return self._cam_id

    @property
    def corrupt_frames_count(self) -> int:
        """Number of corrupt/empty frames dropped by the capture loop."""
        with self._lock:
            return self._corrupt_frames_count

    @property
    def reconnect_count(self) -> int:
        """Number of stream open/reconnect attempts after initial connection failure or drop."""
        with self._lock:
            return self._reconnect_count

    @property
    def is_connected(self) -> bool:
        """Whether the capture thread currently holds an active opened stream."""
        with self._lock:
            return self._connected

    def open(self) -> None:
        """Start the background daemon capture thread."""
        if self._thread is not None:
            if self._thread.is_alive():
                if not self._stop_event.is_set():
                    return
                self._thread.join(timeout=_JOIN_TIMEOUT_SEC)
                if self._thread.is_alive():
                    raise RuntimeError(
                        f"Previous RTSP capture thread for {self._cam_id} is still shutting down"
                    )
            self._thread = None
        self._stop_event.clear()
        self._clear_latest_frame()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"rtsp-{self._cam_id}",
            daemon=True,
        )
        self._thread.start()

    def read(self) -> FramePacket | None:
        """Atomically pop and clear the latest decoded frame, or return None."""
        with self._lock:
            pkt = self._latest_frame
            self._latest_frame = None
            return pkt

    def close(self) -> None:
        """Signal the capture thread to stop and wait cleanly without touching VideoCapture."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=_JOIN_TIMEOUT_SEC)
            if self._thread.is_alive():
                self._log.warning(
                    f"RTSP capture thread did not exit within {_JOIN_TIMEOUT_SEC:.1f}s",
                    cam_id=self._cam_id,
                    error_code=ErrorCode.CV_INGEST_001,
                )
            else:
                self._thread = None
        self._clear_latest_frame()

    def _clear_latest_frame(self) -> None:
        with self._lock:
            self._latest_frame = None

    def _set_connected(self, connected: bool) -> None:
        with self._lock:
            self._connected = connected

    def _resolve_fps(self, cap: cv2.VideoCapture) -> float:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if math.isfinite(raw_fps) and 0.0 < raw_fps <= _MAX_VALID_FPS:
            return raw_fps
        return _DEFAULT_RTSP_FPS

    def _open_capture(self) -> cv2.VideoCapture:
        return cv2.VideoCapture(
            self._rtsp_url,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                self._read_timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                self._read_timeout_ms,
            ],
        )

    def _consume_stream(self, cap: cv2.VideoCapture) -> bool:
        """Read frames until stop or disconnect; returns True if any valid frame arrived."""
        fps = self._resolve_fps(cap)
        received_valid_frame = False

        while not self._stop_event.is_set():
            ok, image = cap.read()
            if self._stop_event.is_set():
                break
            if not ok:
                self._set_connected(False)
                self._clear_latest_frame()
                if not self._stop_event.is_set():
                    self._log.warning(
                        f"RTSP read timeout or disconnect on {self._rtsp_url}",
                        cam_id=self._cam_id,
                        error_code=ErrorCode.CV_INGEST_001,
                    )
                break

            if not _is_valid_frame(image):
                with self._lock:
                    self._corrupt_frames_count += 1
                self._log.warning(
                    "Dropped corrupt or empty RTSP frame",
                    cam_id=self._cam_id,
                    error_code=ErrorCode.CV_INGEST_002,
                )
                continue

            received_valid_frame = True
            ts_ms = time.monotonic_ns() // 1_000_000
            with self._lock:
                self._frame_seq += 1
                self._latest_frame = FramePacket(
                    cam_id=self._cam_id,
                    frame_id=self._frame_seq,
                    ts_ms=ts_ms,
                    fps=fps,
                    image_bgr=image,
                )

        return received_valid_frame

    def _capture_loop(self) -> None:
        backoff_sec = _INITIAL_BACKOFF_SEC

        while not self._stop_event.is_set():
            cap: cv2.VideoCapture | None = None
            received_valid_frame = False
            try:
                cap = self._open_capture()
                if not cap.isOpened():
                    self._set_connected(False)
                    self._clear_latest_frame()
                    if not self._stop_event.is_set():
                        self._log.warning(
                            f"Failed to open RTSP stream {self._rtsp_url}",
                            cam_id=self._cam_id,
                            error_code=ErrorCode.CV_INGEST_001,
                        )
                else:
                    self._set_connected(True)
                    received_valid_frame = self._consume_stream(cap)
            except (cv2.error, OSError, RuntimeError) as exc:
                self._set_connected(False)
                self._clear_latest_frame()
                if not self._stop_event.is_set():
                    self._log.error(
                        f"Unexpected RTSP capture error on {self._rtsp_url}: {exc}",
                        cam_id=self._cam_id,
                        error_code=ErrorCode.CV_INGEST_001,
                    )
            finally:
                self._set_connected(False)
                # VideoCapture ownership stays strictly inside the capture thread.
                if cap is not None:
                    cap.release()

            if self._stop_event.is_set():
                break

            if received_valid_frame:
                backoff_sec = _INITIAL_BACKOFF_SEC

            with self._lock:
                self._reconnect_count += 1
            if self._stop_event.wait(backoff_sec):
                break
            backoff_sec = min(backoff_sec * 2.0, _MAX_BACKOFF_SEC)


class FFmpegNVDECRTSPSource(FrameSource):
    """Thread-safe RTSP frame source decoded via FFmpeg NVDEC rawvideo pipe."""

    uses_monotonic_ts: bool = True
    _FRAME_QUEUE_DEPTH: int = 2

    def __init__(
        self,
        cam_id: str,
        rtsp_url: str,
        read_timeout_ms: int = 5000,
        logger: StructuredLogger | None = None,
        *,
        fallback_to_opencv: bool = True,
    ) -> None:
        self._cam_id = cam_id
        self._rtsp_url = rtsp_url
        self._safe_url = _redact_rtsp_url(rtsp_url)
        self._read_timeout_ms = int(read_timeout_ms)
        self._log = logger if logger is not None else get_logger("edge.ingest")
        self._fallback_to_opencv = bool(fallback_to_opencv)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_queue: deque[FramePacket] = deque(maxlen=self._FRAME_QUEUE_DEPTH)
        self._ring_buffer: _FrameRingBuffer | None = None
        self._frame_seq = 0
        self._corrupt_frames_count = 0
        self._reconnect_count = 0
        self._connected = False
        self._initial_wh: tuple[int, int] | None = None
        self._last_probe_wh: tuple[int, int] | None = None
        self._geometry_changed = False

        self._active_proc: subprocess.Popen[bytes] | None = None
        self._active_stderr_thread: threading.Thread | None = None
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._opencv_fallback: RTSPThreadedSource | None = None
        self._used_opencv_fallback = False

    @property
    def _latest_frame(self) -> FramePacket | None:
        with self._lock:
            return self._frame_queue[-1] if self._frame_queue else None

    @property
    def cam_id(self) -> str:
        """Camera identifier."""
        return self._cam_id

    @property
    def corrupt_frames_count(self) -> int:
        """Number of partial/corrupt frames skipped across capture attempts."""
        with self._lock:
            base = self._corrupt_frames_count
            fb = self._opencv_fallback
        if fb is not None:
            return base + fb.corrupt_frames_count
        return base

    @property
    def reconnect_count(self) -> int:
        """Number of reconnect attempts after connection loss or open failure."""
        with self._lock:
            base = self._reconnect_count
            fb = self._opencv_fallback
        if fb is not None:
            return base + fb.reconnect_count
        return base

    @property
    def is_connected(self) -> bool:
        """Whether the source currently holds an active connected stream."""
        with self._lock:
            fb = self._opencv_fallback
            connected = self._connected
        if fb is not None:
            return fb.is_connected
        return connected

    @property
    def using_opencv_fallback(self) -> bool:
        """Return True when NVDEC failed and OpenCV RTSPThreadedSource fallback is active."""
        with self._lock:
            return self._opencv_fallback is not None or self._used_opencv_fallback

    @property
    def geometry_changed(self) -> bool:
        """Return True when a reconnect probe reported a different stream resolution."""
        with self._lock:
            return self._geometry_changed

    @property
    def stderr_tail(self) -> list[str]:
        """Bounded tail of recent FFmpeg stderr diagnostic lines."""
        with self._lock:
            return list(self._stderr_tail)

    def open(self) -> None:
        """Start the background daemon FFmpeg NVDEC capture thread."""
        if self._thread is not None:
            if self._thread.is_alive():
                if not self._stop_event.is_set():
                    return
                self._thread.join(timeout=_JOIN_TIMEOUT_SEC)
                if self._thread.is_alive():
                    raise RuntimeError(
                        f"Previous FFmpeg RTSP thread for {self._cam_id} is still shutting down"
                    )
            self._thread = None
        with self._lock:
            fb = self._opencv_fallback
            self._opencv_fallback = None
            self._used_opencv_fallback = False
        if fb is not None:
            fb.close()
        self._stop_event.clear()
        self._clear_latest_frame()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"ffmpeg-nvdec-{self._cam_id}",
            daemon=True,
        )
        self._thread.start()

    def read(self) -> FramePacket | None:
        """Atomically pop the oldest queued decoded frame (FIFO up to depth 2), or return None."""
        with self._lock:
            fb = self._opencv_fallback
            if fb is None:
                if not self._frame_queue:
                    return None
                return self._frame_queue.popleft()
        return fb.read()

    def close(self) -> None:
        """Signal stop, terminate any active FFmpeg process, and join background threads."""
        self._stop_event.set()
        proc, drain_thread = self._pop_active_process()
        _terminate_process(proc, drain_thread, timeout_sec=_JOIN_TIMEOUT_SEC)

        if self._thread is not None:
            self._thread.join(timeout=_JOIN_TIMEOUT_SEC)
            if self._thread.is_alive():
                self._log.warning(
                    f"FFmpeg NVDEC capture thread did not exit within {_JOIN_TIMEOUT_SEC:.1f}s",
                    cam_id=self._cam_id,
                    error_code=ErrorCode.CV_INGEST_001,
                )
            else:
                self._thread = None

        with self._lock:
            fb = self._opencv_fallback
            self._opencv_fallback = None
            ring = self._ring_buffer
            self._ring_buffer = None
        if fb is not None:
            fb.close()
        if ring is not None:
            ring.clear()
        self._set_connected(False)
        self._clear_latest_frame()

    def _clear_latest_frame(self) -> None:
        with self._lock:
            self._frame_queue.clear()

    def _set_connected(self, connected: bool) -> None:
        with self._lock:
            self._connected = connected

    def _set_active_process(
        self,
        proc: subprocess.Popen[bytes] | None,
        drain_thread: threading.Thread | None,
        tail: deque[str],
    ) -> None:
        with self._lock:
            self._active_proc = proc
            self._active_stderr_thread = drain_thread
            self._stderr_tail = tail

    def _pop_active_process(
        self,
    ) -> tuple[subprocess.Popen[bytes] | None, threading.Thread | None]:
        with self._lock:
            proc = self._active_proc
            drain_thread = self._active_stderr_thread
            self._active_proc = None
            self._active_stderr_thread = None
            return proc, drain_thread

    def _activate_opencv_fallback(self, reason: str) -> None:
        self._log.warning(
            f"FFmpeg NVDEC unavailable for {self._safe_url} ({reason}); falling back to OpenCV",
            cam_id=self._cam_id,
            error_code=ErrorCode.CV_INGEST_001,
        )
        fb = RTSPThreadedSource(
            cam_id=self._cam_id,
            rtsp_url=self._rtsp_url,
            read_timeout_ms=self._read_timeout_ms,
            logger=self._log,
        )
        with self._lock:
            self._opencv_fallback = fb
            self._used_opencv_fallback = True
        if not self._stop_event.is_set():
            fb.open()

    def _consume_ffmpeg_stdout(
        self,
        proc: subprocess.Popen[bytes],
        *,
        width: int,
        height: int,
        fps: float,
    ) -> bool:
        if proc.stdout is None:
            return False
        frame_bytes = width * height * 3
        received_valid_frame = False
        ring = _FrameRingBuffer(slots=8, height=height, width=width, prefer_pinned=True)
        with self._lock:
            prev_ring = self._ring_buffer
            self._ring_buffer = ring
        if prev_ring is not None:
            prev_ring.clear()

        try:
            while not self._stop_event.is_set():
                image, bytes_read = _read_exact_frame_into(
                    proc.stdout, height, width, out_buf=ring.next_buffer()
                )
                if self._stop_event.is_set():
                    break
                if bytes_read == 0:
                    self._set_connected(False)
                    self._clear_latest_frame()
                    break
                if image is None or bytes_read < frame_bytes:
                    with self._lock:
                        self._corrupt_frames_count += 1
                    self._log.warning(
                        f"Partial NVDEC rawvideo frame ({bytes_read}/{frame_bytes} bytes) on {self._safe_url}",
                        cam_id=self._cam_id,
                        error_code=ErrorCode.CV_INGEST_002,
                    )
                    self._set_connected(False)
                    self._clear_latest_frame()
                    break

                if not _is_valid_frame(image):
                    with self._lock:
                        self._corrupt_frames_count += 1
                    self._log.warning(
                        "Dropped invalid NVDEC frame",
                        cam_id=self._cam_id,
                        error_code=ErrorCode.CV_INGEST_002,
                    )
                    continue

                received_valid_frame = True
                ts_ms = time.monotonic_ns() // 1_000_000
                with self._lock:
                    self._frame_seq += 1
                    self._frame_queue.append(
                        FramePacket(
                            cam_id=self._cam_id,
                            frame_id=self._frame_seq,
                            ts_ms=ts_ms,
                            fps=fps,
                            image_bgr=image,
                        )
                    )
        finally:
            with self._lock:
                if self._ring_buffer is ring:
                    self._ring_buffer = None
            ring.clear()

        return received_valid_frame

    def _capture_loop(self) -> None:
        backoff_sec = _INITIAL_BACKOFF_SEC
        timeout_us = max(1, self._read_timeout_ms) * 1000
        probe_timeout_sec = max(1.0, self._read_timeout_ms / 1000.0 + 2.0)

        while not self._stop_event.is_set():
            received_valid_frame = False
            fallback_reason: str | None = None
            proc: subprocess.Popen[bytes] | None = None
            drain_thread: threading.Thread | None = None
            tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)

            try:
                width, height, fps = _probe_stream_geometry(
                    self._rtsp_url,
                    is_rtsp=True,
                    timeout_us=timeout_us,
                    timeout_sec=probe_timeout_sec,
                    default_fps=_DEFAULT_RTSP_FPS,
                )
                if self._stop_event.is_set():
                    break
                if self._initial_wh is None:
                    self._initial_wh = (width, height)
                elif self._last_probe_wh is not None and (width, height) != self._last_probe_wh:
                    with self._lock:
                        self._geometry_changed = (width, height) != self._initial_wh
                    self._log.warning(
                        f"RTSP stream resolution changed on {self._safe_url}: "
                        f"{self._last_probe_wh} -> {(width, height)}",
                        cam_id=self._cam_id,
                        error_code=ErrorCode.CV_INGEST_004,
                        context={
                            "prev_wh": list(self._last_probe_wh),
                            "new_wh": [width, height],
                        },
                    )
                self._last_probe_wh = (width, height)

                cmd = _build_ffmpeg_nvdec_cmd(
                    self._rtsp_url,
                    width=width,
                    height=height,
                    is_rtsp=True,
                    timeout_us=timeout_us,
                )
                frame_bytes = width * height * 3
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=max(1024 * 1024, frame_bytes),
                )
                drain_thread, tail = _start_stderr_drain(
                    proc.stderr,
                    name=f"ffmpeg-err-{self._cam_id}",
                    lock=self._lock,
                )
                self._set_active_process(proc, drain_thread, tail)
                self._set_connected(True)
                received_valid_frame = self._consume_ffmpeg_stdout(
                    proc,
                    width=width,
                    height=height,
                    fps=fps,
                )
            except FileNotFoundError as exc:
                self._set_connected(False)
                self._clear_latest_frame()
                safe_exc = _redact_text(str(exc), self._rtsp_url, self._safe_url)
                if self._fallback_to_opencv:
                    fallback_reason = safe_exc
                elif not self._stop_event.is_set():
                    self._log.error(
                        f"FFmpeg/ffprobe binary missing for {self._safe_url}: {safe_exc}",
                        cam_id=self._cam_id,
                        error_code=ErrorCode.CV_INGEST_001,
                    )
            except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
                self._set_connected(False)
                self._clear_latest_frame()
                if not self._stop_event.is_set():
                    safe_exc = _redact_text(str(exc), self._rtsp_url, self._safe_url)
                    self._log.warning(
                        f"FFmpeg NVDEC RTSP probe/open failed on {self._safe_url}: {safe_exc}",
                        cam_id=self._cam_id,
                        error_code=ErrorCode.CV_INGEST_001,
                    )
            finally:
                self._set_connected(False)
                active_proc, active_drain = self._pop_active_process()
                _terminate_process(active_proc, active_drain, timeout_sec=_JOIN_TIMEOUT_SEC)

            if self._stop_event.is_set():
                break

            if fallback_reason is None and proc is not None and not received_valid_frame:
                rc = proc.returncode
                with self._lock:
                    tail_snapshot = list(tail)
                if rc not in (None, 0) and _is_nvdec_hardware_error(tail_snapshot) and self._fallback_to_opencv:
                    raw_reason = "; ".join(tail_snapshot[-3:]) or f"exit={rc}"
                    fallback_reason = _redact_text(raw_reason, self._rtsp_url, self._safe_url)

            if fallback_reason is not None:
                self._activate_opencv_fallback(fallback_reason)
                return

            if not received_valid_frame and proc is not None:
                self._log.warning(
                    f"FFmpeg RTSP stream disconnected on {self._safe_url}",
                    cam_id=self._cam_id,
                    error_code=ErrorCode.CV_INGEST_001,
                )
            elif received_valid_frame:
                self._log.warning(
                    f"FFmpeg RTSP stream EOF/disconnect after frames on {self._safe_url}",
                    cam_id=self._cam_id,
                    error_code=ErrorCode.CV_INGEST_001,
                )
                backoff_sec = _INITIAL_BACKOFF_SEC

            with self._lock:
                self._reconnect_count += 1
            if self._stop_event.wait(backoff_sec):
                break
            backoff_sec = min(backoff_sec * 2.0, _MAX_BACKOFF_SEC)


class FFmpegNVDECVideoSource(FrameSource):
    """Deterministic video file source decoded via FFmpeg NVDEC with OpenCV fallback.

    Note on zero-copy ring buffer lifetime: ``read()`` returns ``FramePacket``
    objects whose ``image_bgr`` array aliases one slot of a 6-slot
    ``_FrameRingBuffer``. Callers MUST keep fewer than ``slots`` (``< 6``)
    unconsumed packets alive concurrently (process or copy before reading 6 more).
    """

    def __init__(
        self,
        video_path: Path | str,
        cam_id: str,
        *,
        fps_override: float | None = None,
        seqinfo_path: Path | str | None = None,
        logger: StructuredLogger | None = None,
        fallback_to_opencv: bool = True,
    ) -> None:
        self._video_path = Path(video_path)
        self._cam_id = cam_id
        self._log = logger if logger is not None else get_logger("edge.ingest")
        self._fallback_to_opencv = bool(fallback_to_opencv)
        self._fps_override = fps_override
        self._seqinfo_path = seqinfo_path

        if not self._video_path.is_file():
            raise FileNotFoundError(f"Missing video file at {self._video_path}")

        self._lock = threading.Lock()
        self._probed_geometry: tuple[int, int, float] | None = None
        self._fps = self._resolve_initial_fps(fps_override, seqinfo_path)
        self._width = 0
        self._height = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._opencv_fallback: VideoFileSource | None = None
        self._used_opencv_fallback = False
        self._opened = False
        self._frame_idx = 0
        self._corrupt_frames_count = 0
        self._ring_buffer: _FrameRingBuffer | None = None

    @property
    def cam_id(self) -> str:
        """Camera identifier."""
        return self._cam_id

    @property
    def fps(self) -> float:
        """Resolved video frame rate."""
        return self._fps

    @property
    def corrupt_frames_count(self) -> int:
        """Number of corrupt or partial frames skipped."""
        if self._opencv_fallback is not None:
            return self._corrupt_frames_count + self._opencv_fallback.corrupt_frames_count
        return self._corrupt_frames_count

    @property
    def using_opencv_fallback(self) -> bool:
        """Return True when VideoFileSource fallback is active."""
        return self._opencv_fallback is not None or self._used_opencv_fallback

    @property
    def stderr_tail(self) -> list[str]:
        """Bounded tail of recent FFmpeg stderr diagnostic lines."""
        with self._lock:
            return list(self._stderr_tail)

    def _resolve_initial_fps(
        self,
        fps_override: float | None,
        seqinfo_path: Path | str | None,
    ) -> float:
        if fps_override is not None:
            return _validate_fps(fps_override, "fps_override")

        resolved_seqinfo = _find_seqinfo_path(self._video_path, seqinfo_path)
        if resolved_seqinfo is not None:
            return _read_fps_from_seqinfo(resolved_seqinfo, default_fps=_DEFAULT_VIDEO_FPS)

        try:
            geom = _probe_stream_geometry(
                str(self._video_path),
                is_rtsp=False,
                timeout_sec=7.0,
                default_fps=_DEFAULT_VIDEO_FPS,
            )
            self._probed_geometry = geom
            return geom[2]
        except (subprocess.SubprocessError, OSError, ValueError, RuntimeError):
            return _DEFAULT_VIDEO_FPS

    def _activate_opencv_fallback(self, reason: str) -> None:
        self._log.warning(
            f"FFmpeg NVDEC video decode failed for {self._video_path.name} ({reason}); "
            "falling back to VideoFileSource",
            cam_id=self._cam_id,
            error_code=ErrorCode.CV_INGEST_001,
        )
        fb = VideoFileSource(
            self._video_path,
            self._cam_id,
            fps_override=self._fps_override,
            seqinfo_path=self._seqinfo_path,
            logger=self._log,
        )
        fb.open()
        self._fps = fb.fps
        self._opencv_fallback = fb
        self._used_opencv_fallback = True
        self._opened = True

    def open(self) -> None:
        """Probe video geometry and start FFmpeg NVDEC rawvideo decoding from frame 1."""
        self.close()
        self._used_opencv_fallback = False
        self._frame_idx = 0

        try:
            geom = self._probed_geometry or _probe_stream_geometry(
                str(self._video_path),
                is_rtsp=False,
                timeout_sec=7.0,
                default_fps=self._fps,
            )
            self._probed_geometry = None
            width, height, _ = geom
            self._width = width
            self._height = height
            cmd = _build_ffmpeg_nvdec_cmd(
                str(self._video_path),
                width=width,
                height=height,
                is_rtsp=False,
            )
            frame_bytes = width * height * 3
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=max(1024 * 1024, frame_bytes),
            )
            drain_thread, tail = _start_stderr_drain(
                proc.stderr,
                name=f"ffmpeg-video-err-{self._cam_id}",
                lock=self._lock,
            )
            self._proc = proc
            self._stderr_thread = drain_thread
            self._ring_buffer = _FrameRingBuffer(
                slots=6, height=height, width=width, prefer_pinned=True
            )
            with self._lock:
                self._stderr_tail = tail
            self._opened = True
        except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
            if self._fallback_to_opencv:
                self._activate_opencv_fallback(str(exc))
                return
            raise RuntimeError(f"Failed to open video via FFmpeg NVDEC: {exc}") from exc

    def read(self) -> FramePacket | None:
        """Decode and return the next valid frame with 1-based frame_id, or None at EOF.

        Invariant: returned ``image_bgr`` aliases a 6-slot ``_FrameRingBuffer``;
        fewer than 6 live packets may be retained simultaneously without copying.
        """
        if self._opencv_fallback is not None:
            return self._opencv_fallback.read()
        if not self._opened or self._proc is None or self._proc.stdout is None:
            return None

        frame_bytes = self._width * self._height * 3
        while True:
            out_buf = self._ring_buffer.next_buffer() if self._ring_buffer is not None else None
            image, bytes_read = _read_exact_frame_into(
                self._proc.stdout, self._height, self._width, out_buf=out_buf
            )
            if bytes_read == 0:
                proc = self._proc
                drain_thread = self._stderr_thread
                self._proc = None
                self._stderr_thread = None
                if self._ring_buffer is not None:
                    self._ring_buffer.clear()
                    self._ring_buffer = None
                _terminate_process(proc, drain_thread, timeout_sec=_JOIN_TIMEOUT_SEC)
                rc = proc.returncode if proc is not None else 0
                if self._frame_idx == 0 and rc not in (None, 0):
                    with self._lock:
                        tail_snapshot = list(self._stderr_tail)
                    reason = "; ".join(tail_snapshot[-3:]) or f"exit={rc}"
                    if self._fallback_to_opencv:
                        self._activate_opencv_fallback(reason)
                        assert self._opencv_fallback is not None
                        return self._opencv_fallback.read()
                    self._opened = False
                    raise RuntimeError(
                        f"FFmpeg NVDEC failed for {self._video_path} (rc={rc}): {reason}"
                    )
                return None

            if image is None or bytes_read < frame_bytes:
                self._corrupt_frames_count += 1
                self._log.warning(
                    f"Skipping partial NVDEC video frame ({bytes_read}/{frame_bytes} bytes)",
                    cam_id=self._cam_id,
                    frame_id=self._frame_idx + 1,
                    error_code=ErrorCode.CV_INGEST_002,
                )
                continue

            if not _is_valid_frame(image):
                self._corrupt_frames_count += 1
                self._log.warning(
                    f"Skipping invalid NVDEC video frame {self._frame_idx + 1}",
                    cam_id=self._cam_id,
                    frame_id=self._frame_idx + 1,
                    error_code=ErrorCode.CV_INGEST_002,
                )
                continue

            self._frame_idx += 1
            frame_id = self._frame_idx
            ts_ms = round((frame_id - 1) * 1000.0 / self._fps)
            return FramePacket(
                cam_id=self._cam_id,
                frame_id=frame_id,
                ts_ms=ts_ms,
                fps=self._fps,
                image_bgr=image,
            )

    def close(self) -> None:
        """Terminate FFmpeg subprocess and release any OpenCV fallback cleanly."""
        self._opened = False
        proc = self._proc
        drain_thread = self._stderr_thread
        self._proc = None
        self._stderr_thread = None
        if self._ring_buffer is not None:
            self._ring_buffer.clear()
            self._ring_buffer = None
        _terminate_process(proc, drain_thread, timeout_sec=_JOIN_TIMEOUT_SEC)
        if self._opencv_fallback is not None:
            self._opencv_fallback.close()
            self._opencv_fallback = None
