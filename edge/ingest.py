"""Frame sources for deterministic offline sequences and thread-safe RTSP ingest."""

from __future__ import annotations

import configparser
import math
import os
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

# Must be set once at module import before FFmpeg capture initialization; never use stimeout.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")

import cv2
import numpy as np

from common.errors import ErrorCode
from common.logging import StructuredLogger, get_logger
from tracking.types import FramePacket

_DEFAULT_RTSP_FPS = 15.0
_MAX_VALID_FPS = 240.0
_INITIAL_BACKOFF_SEC = 1.0
_MAX_BACKOFF_SEC = 30.0
_JOIN_TIMEOUT_SEC = 2.0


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
        """Decode and return the next valid frame with 1-based frame_id, or None at EOF."""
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


class RTSPThreadedSource(FrameSource):
    """Thread-safe RTSP frame source keeping a single latest-frame pop slot."""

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
