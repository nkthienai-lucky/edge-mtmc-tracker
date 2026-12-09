"""Unit tests for FFmpeg NVDEC frame sources and EdgeWorker TRT/NVDEC config wiring."""

from __future__ import annotations

import io
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import cv2
import numpy as np
import pytest
import yaml

import edge.ingest as edge_ingest
from edge.detectors.base import BaseDetector, empty_detection
from edge.ingest import (
    FFmpegNVDECRTSPSource,
    FFmpegNVDECVideoSource,
    RTSPThreadedSource,
)
from edge.main import EdgeWorker, _parse_args, read_gpu_device_vram_mb
from tracking.types import FramePacket


def _make_ffprobe_result(width: int, height: int, r_frame_rate: str = "25/1", codec_name: str = "h264") -> subprocess.CompletedProcess[str]:
    payload = {
        "streams": [
            {
                "width": width,
                "height": height,
                "r_frame_rate": r_frame_rate,
                "codec_name": codec_name,
            }
        ]
    }
    return subprocess.CompletedProcess(args=["ffprobe"], returncode=0, stdout=json.dumps(payload), stderr="")


def _make_bgr_bytes(width: int, height: int, fill_value: int) -> bytes:
    arr = np.full((height, width, 3), fill_value, dtype=np.uint8)
    return arr.tobytes()


class _FakePipe:
    """Thread-safe sequential byte/line reader for mocking Popen stdout/stderr."""

    def __init__(self, chunks: list[bytes], *, block_on_empty: bool = False) -> None:
        self._chunks = list(chunks)
        self._idx = 0
        self._closed = False
        self._block_on_empty = block_on_empty
        self._cond = threading.Condition()
        self.close_called = False

    def read(self, n: int = -1) -> bytes:
        with self._cond:
            while not self._closed and self._idx >= len(self._chunks):
                if not self._block_on_empty:
                    return b""
                self._cond.wait(timeout=0.5)
            if self._closed or self._idx >= len(self._chunks):
                return b""
            chunk = self._chunks[self._idx]
            self._idx += 1
            return chunk

    def readline(self, size: int = -1) -> bytes:
        return self.read(size)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self.close_called = True
            self._cond.notify_all()


class _FakePopen:
    def __init__(
        self,
        cmd: list[str],
        stdout_chunks: list[bytes],
        stderr_chunks: list[bytes] | None = None,
        *,
        returncode: int = 0,
        block_stdout_on_empty: bool = False,
        hang_on_terminate: bool = False,
    ) -> None:
        self.cmd = list(cmd)
        self.stdout = _FakePipe(stdout_chunks, block_on_empty=block_stdout_on_empty)
        self.stderr = _FakePipe(stderr_chunks or [], block_on_empty=False)
        self._final_rc = returncode
        self._running = True
        self._hang_on_terminate = hang_on_terminate
        self.terminate_called = False
        self.kill_called = False
        self.wait_timeouts: list[float | None] = []
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self._running:
            return None
        return self._final_rc

    def terminate(self) -> None:
        self.terminate_called = True
        if not self._hang_on_terminate:
            self._running = False
            self.returncode = self._final_rc
        self.stdout.close()
        self.stderr.close()

    def kill(self) -> None:
        self.kill_called = True
        self._running = False
        self.returncode = -9
        self.stdout.close()
        self.stderr.close()

    def wait(self, timeout: float | None = None) -> int:
        self.wait_timeouts.append(timeout)
        if self._running:
            if self._hang_on_terminate and not self.kill_called:
                raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=timeout or 0.0)
            self._running = False
            self.returncode = self._final_rc
        return self.returncode if self.returncode is not None else self._final_rc


def test_rtsp_sources_expose_uses_monotonic_ts() -> None:
    assert RTSPThreadedSource.uses_monotonic_ts is True
    assert FFmpegNVDECRTSPSource.uses_monotonic_ts is True
    rtsp_cv = RTSPThreadedSource("c1", "rtsp://127.0.0.1/c1")
    rtsp_nv = FFmpegNVDECRTSPSource("c1", "rtsp://127.0.0.1/c1")
    assert rtsp_cv.uses_monotonic_ts is True
    assert rtsp_nv.uses_monotonic_ts is True


def test_ffmpeg_nvdec_rtsp_builds_cmd_drains_70k_stderr_and_terminates_cleanly(monkeypatch) -> None:
    ffprobe_calls: list[tuple[list[str], float | None]] = []
    popen_calls: list[_FakePopen] = []

    frame1 = _make_bgr_bytes(16, 12, 42)
    frame2 = _make_bgr_bytes(16, 12, 99)
    # > 70 KiB stderr payload across 900 lines to ensure ring buffer + drain thread do not deadlock
    stderr_lines = [f"nvdec diagnostic line {idx:04d} " + ("x" * 64) + "\n" for idx in range(900)]
    stderr_payload_bytes = sum(len(line.encode("utf-8")) for line in stderr_lines)
    assert stderr_payload_bytes > 70 * 1024
    stderr_chunks = [line.encode("utf-8") for line in stderr_lines]

    first_frame_ready = threading.Event()

    def fake_run(cmd, **kwargs):
        ffprobe_calls.append((list(cmd), kwargs.get("timeout")))
        return _make_ffprobe_result(16, 12, r_frame_rate="30000/1001")

    def fake_popen(cmd, **kwargs):
        proc = _FakePopen(
            cmd,
            stdout_chunks=[frame1, frame2],
            stderr_chunks=stderr_chunks,
            block_stdout_on_empty=True,
            hang_on_terminate=True,
        )
        popen_calls.append(proc)
        return proc

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run)
    monkeypatch.setattr(edge_ingest.subprocess, "Popen", fake_popen)

    buf = io.StringIO()
    src = FFmpegNVDECRTSPSource(
        "C01",
        "rtsp://localhost:8554/C01",
        read_timeout_ms=4000,
        logger=edge_ingest.get_logger("edge.ingest", stream=buf),
    )
    src.open()
    try:
        deadline = time.monotonic() + 2.0
        pkt = None
        while time.monotonic() < deadline:
            pkt = src.read()
            if pkt is not None:
                first_frame_ready.set()
                break
            time.sleep(0.01)
        assert first_frame_ready.is_set()
        assert pkt is not None
        assert pkt.cam_id == "C01"
        assert pkt.image_bgr.shape == (12, 16, 3)
        assert pkt.fps == pytest.approx(30000.0 / 1001.0)
        # Pop semantics
        # Wait briefly if second frame hasn't replaced slot yet or check that read clears slot
        _ = src.read()
        assert src.read() is None
    finally:
        src.close()

    assert len(ffprobe_calls) >= 1
    probe_cmd, probe_timeout = ffprobe_calls[0]
    assert probe_cmd[0] == "ffprobe"
    assert "-rtsp_transport" in probe_cmd and "tcp" in probe_cmd
    assert "-timeout" in probe_cmd
    assert probe_cmd[probe_cmd.index("-timeout") + 1] == "4000000"
    assert "-rw_timeout" not in probe_cmd
    assert probe_timeout == pytest.approx(6.0)

    assert len(popen_calls) == 1
    proc = popen_calls[0]
    cmd = proc.cmd
    assert cmd[0] == "ffmpeg"
    assert "-hwaccel" in cmd and cmd[cmd.index("-hwaccel") + 1] == "cuda"
    assert "-rtsp_transport" in cmd and cmd[cmd.index("-rtsp_transport") + 1] == "tcp"
    assert "-timeout" in cmd and cmd[cmd.index("-timeout") + 1] == "4000000"
    assert "-rw_timeout" not in cmd
    assert cmd.index("-timeout") < cmd.index("-i")
    assert "-vf" in cmd and cmd[cmd.index("-vf") + 1] == "scale=16:12"
    assert "-f" in cmd and cmd[cmd.index("-f") + 1] == "rawvideo"
    assert "-pix_fmt" in cmd and cmd[cmd.index("-pix_fmt") + 1] == "bgr24"
    assert cmd[-1] == "pipe:1"

    # Ring buffer bounded at 32 lines while draining all >70 KiB
    assert len(src.stderr_tail) <= 32
    assert "0899" in src.stderr_tail[-1]

    # Clean shutdown sequence: terminate -> wait(2s) -> kill -> wait -> join stderr -> close pipes
    assert proc.stdout.close_called is True
    assert proc.terminate_called is True
    assert proc.kill_called is True
    assert proc.wait_timeouts[0] == pytest.approx(2.0)


def test_ffmpeg_nvdec_rtsp_partial_frame_and_backoff_and_resolution_change(monkeypatch) -> None:
    wait_calls: list[float] = []
    probe_seq = iter(
        [
            _make_ffprobe_result(8, 6, r_frame_rate="20/1"),
            _make_ffprobe_result(12, 10, r_frame_rate="20/1"),  # geometry changed on reconnect -> CV_INGEST_004
            subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=3.0),
            subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=3.0),
            subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=3.0),
            subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=3.0),
            subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=3.0),
            subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=3.0),
            subprocess.TimeoutExpired(cmd=["ffprobe"], timeout=3.0),
        ]
    )
    popen_cmds: list[list[str]] = []
    seen_packets: list[FramePacket] = []

    frame_8x6 = _make_bgr_bytes(8, 6, 10)
    partial_8x6 = b"\x01" * 17  # corrupt partial frame -> CV_INGEST_002
    frame_12x10 = _make_bgr_bytes(12, 10, 77)

    gate_1 = threading.Event()
    gate_2 = threading.Event()

    class _GatedPipe(_FakePipe):
        def __init__(self, chunks: list[bytes], gate: threading.Event) -> None:
            super().__init__(chunks)
            self._gate = gate

        def read(self, n: int = -1) -> bytes:
            if self._idx == 1:
                self._gate.wait(timeout=2.0)
            return super().read(n)

    popen_idx = 0

    def fake_run(cmd, **kwargs):
        nxt = next(probe_seq)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def fake_popen(cmd, **kwargs):
        nonlocal popen_idx
        popen_idx += 1
        popen_cmds.append(list(cmd))
        if popen_idx == 1:
            proc = _FakePopen(cmd, stdout_chunks=[], returncode=0)
            proc.stdout = _GatedPipe([frame_8x6, partial_8x6], gate_1)
            return proc
        proc = _FakePopen(cmd, stdout_chunks=[], returncode=0)
        proc.stdout = _GatedPipe([frame_12x10], gate_2)
        return proc

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run)
    monkeypatch.setattr(edge_ingest.subprocess, "Popen", fake_popen)

    buf = io.StringIO()
    src = FFmpegNVDECRTSPSource(
        "C02",
        "rtsp://admin:secretpass@10.0.0.2/C02",
        read_timeout_ms=1000,
        logger=edge_ingest.get_logger("edge.ingest", stream=buf),
        fallback_to_opencv=False,
    )

    done = threading.Event()
    original_wait = src._stop_event.wait

    def fake_wait(timeout: float | None = None) -> bool:
        if timeout is not None:
            wait_calls.append(timeout)
            if len(wait_calls) >= 9:
                src._stop_event.set()
                done.set()
                return True
        return original_wait(0.0)

    monkeypatch.setattr(src._stop_event, "wait", fake_wait)
    src.open()
    try:
        # Read frame from connection 1, then release partial frame -> reconnect
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(seen_packets) < 1:
            if (pkt := src.read()) is not None:
                seen_packets.append(pkt)
                break
            time.sleep(0.01)
        gate_1.set()

        # Read frame from connection 2 (12x10), then release EOF -> reconnect backoff
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(seen_packets) < 2:
            if (pkt := src.read()) is not None:
                seen_packets.append(pkt)
                break
            time.sleep(0.01)
        gate_2.set()

        assert done.wait(timeout=3.0)
    finally:
        gate_1.set()
        gate_2.set()
        src.close()

    assert len(popen_cmds) == 2
    assert "scale=8:6" in popen_cmds[0]
    assert "scale=12:10" in popen_cmds[1]
    assert [p.image_bgr.shape for p in seen_packets] == [(6, 8, 3), (10, 12, 3)]
    assert src.corrupt_frames_count == 1
    assert src.geometry_changed is True
    assert src.reconnect_count >= 9
    # Wait #1 after valid frame (1.0), #2 after valid frame (1.0 -> next=2.0), then 2->4->8->16->30->30->30
    assert wait_calls[:9] == [1.0, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0]

    logs = buf.getvalue()
    assert "CV_INGEST_002" in logs
    assert "CV_INGEST_001" in logs
    assert "CV_INGEST_004" in logs
    assert "secretpass" not in logs


def test_ffmpeg_nvdec_rtsp_fallback_to_opencv_on_nvdec_failure(monkeypatch) -> None:
    def fake_run(cmd, **kwargs):
        return _make_ffprobe_result(16, 12, r_frame_rate="15/1")

    def fake_popen(cmd, **kwargs):
        return _FakePopen(
            cmd,
            stdout_chunks=[],
            stderr_chunks=[b"Cannot load libcuda.so.1\nhwaccel cuda failed\n"],
            returncode=1,
        )

    fallback_img = np.full((12, 16, 3), 200, dtype=np.uint8)
    cv_opened_urls: list[str] = []

    class FakeCV2Capture:
        def __init__(self, url: str, *_args) -> None:
            cv_opened_urls.append(url)
            self._step = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 15.0 if prop_id == cv2.CAP_PROP_FPS else 0.0

        def read(self) -> tuple[bool, np.ndarray]:
            self._step += 1
            if self._step <= 2:
                return True, fallback_img
            time.sleep(0.05)
            return True, fallback_img

        def release(self) -> None:
            pass

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run)
    monkeypatch.setattr(edge_ingest.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCV2Capture)

    buf = io.StringIO()
    src = FFmpegNVDECRTSPSource(
        "C03",
        "rtsp://localhost:8554/C03",
        read_timeout_ms=1000,
        logger=edge_ingest.get_logger("edge.ingest", stream=buf),
        fallback_to_opencv=True,
    )
    src.open()
    try:
        deadline = time.monotonic() + 2.0
        pkt = None
        while time.monotonic() < deadline:
            pkt = src.read()
            if pkt is not None:
                break
            time.sleep(0.01)
        assert pkt is not None
        assert pkt.cam_id == "C03"
        assert pkt.image_bgr.shape == (12, 16, 3)
        assert src.using_opencv_fallback is True
        assert cv_opened_urls == ["rtsp://localhost:8554/C03"]
    finally:
        src.close()


def test_ffmpeg_nvdec_video_source_seqinfo_ffprobe_and_mp4v_fallback(tmp_path: Path, monkeypatch) -> None:
    video_path = tmp_path / "C01" / "out_rgb" / "video.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    # Write a real mp4v clip so VideoFileSource fallback can actually decode it
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, (32, 24))
    assert writer.isOpened()
    try:
        for i in range(3):
            writer.write(np.full((24, 32, 3), (i + 1) * 40, dtype=np.uint8))
    finally:
        writer.release()

    (tmp_path / "C01" / "seqinfo.ini").write_text(
        "<<<<<<< HEAD\n[Sequence]\nframeRate=99\n=======\n"
        "[Sequence]\nname=C01\nframeRate=10\nseqLength=3\n>>>>>>> main\n",
        encoding="utf-8",
    )

    # 1. Successful FFmpeg NVDEC sequential decode with seqinfo.ini FPS (git conflict markers stripped)
    f1 = _make_bgr_bytes(32, 24, 11)
    f2 = _make_bgr_bytes(32, 24, 22)
    popen_calls: list[_FakePopen] = []

    def fake_run_ok(cmd, **kwargs):
        return _make_ffprobe_result(32, 24, r_frame_rate="30/1")

    def fake_popen_ok(cmd, **kwargs):
        proc = _FakePopen(cmd, stdout_chunks=[f1, f2], stderr_chunks=[b"warn\n"], returncode=0)
        popen_cmds = proc
        popen_calls.append(popen_cmds)
        return proc

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run_ok)
    monkeypatch.setattr(edge_ingest.subprocess, "Popen", fake_popen_ok)

    src = FFmpegNVDECVideoSource(video_path, cam_id="C01")
    assert src.fps == pytest.approx(10.0)
    with src:
        p1 = src.read()
        p2 = src.read()
        p3 = src.read()
    assert p1 is not None and p1.frame_id == 1 and p1.ts_ms == 0
    assert p2 is not None and p2.frame_id == 2 and p2.ts_ms == 100
    assert p3 is None
    assert int(p1.image_bgr[0, 0, 0]) == 11
    assert int(p2.image_bgr[0, 0, 0]) == 22
    assert popen_calls[0].cmd[0] == "ffmpeg"
    assert "-hwaccel" in popen_calls[0].cmd and "cuda" in popen_calls[0].cmd
    assert "-vf" in popen_calls[0].cmd and "scale=32:24" in popen_calls[0].cmd

    # 2. Unsupported codec (mp4v) fails NVDEC -> falls back to VideoFileSource when fallback_to_opencv=True
    def fake_run_mp4v(cmd, **kwargs):
        return _make_ffprobe_result(32, 24, r_frame_rate="20/1", codec_name="mp4v")

    def fake_popen_fail(cmd, **kwargs):
        return _FakePopen(
            cmd,
            stdout_chunks=[],
            stderr_chunks=[b"No decoder surfaces for mp4v\n"],
            returncode=1,
        )

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run_mp4v)
    monkeypatch.setattr(edge_ingest.subprocess, "Popen", fake_popen_fail)

    src_fb = FFmpegNVDECVideoSource(video_path, cam_id="C01", fallback_to_opencv=True)
    with src_fb:
        fb_frames = []
        while (pkt := src_fb.read()) is not None:
            fb_frames.append(pkt)
    assert src_fb.using_opencv_fallback is True
    assert len(fb_frames) == 3
    assert [p.frame_id for p in fb_frames] == [1, 2, 3]
    assert [p.ts_ms for p in fb_frames] == [0, 100, 200]

    # 3. fallback_to_opencv=False raises RuntimeError on NVDEC failure
    src_nofb = FFmpegNVDECVideoSource(video_path, cam_id="C01", fallback_to_opencv=False)
    with src_nofb, pytest.raises(RuntimeError):
        src_nofb.read()

    # 4. Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        FFmpegNVDECVideoSource(tmp_path / "missing.mp4", cam_id="C01")


def test_edge_worker_config_wiring_nvdec_trt_timestamps_and_geometry_change(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured_trt_init: dict[str, object] = {}

    class FakeTrtDetector(BaseDetector):
        def __init__(self, **kwargs: object) -> None:
            captured_trt_init.update(kwargs)

        def warmup(self) -> None:
            return None

        def predict_batch(self, frames):
            return [empty_detection() for _ in frames]

    monkeypatch.setattr("edge.main.TrtDetector", FakeTrtDetector)

    cfg_path = tmp_path / "edge_trt_nvdec.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "edge_node_id": "edge-m4",
                "worker": {
                    "target_fps": 30.0,
                    "metrics_port": None,
                    "decoder_backend": "ffmpeg_nvdec",
                    "read_timeout_ms": 3000,
                },
                "detector": {
                    "type": "trt",
                    "model_path": "models/yolo11s_fp16_b4.engine",
                    "imgsz": 640,
                    "conf_floor": 0.15,
                    "preprocess_mode": "gpu",
                },
                "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://localhost:8554/C01"}],
            }
        ),
        encoding="utf-8",
    )

    worker = EdgeWorker.from_config(cfg_path)
    assert isinstance(worker._detector, FakeTrtDetector)
    assert captured_trt_init["model_path"] == "models/yolo11s_fp16_b4.engine"
    assert captured_trt_init["preprocess_mode"] == "gpu"
    assert captured_trt_init["conf_floor"] == pytest.approx(0.15)
    assert isinstance(worker._sources["C01"], FFmpegNVDECRTSPSource)

    # CLI --detector trt
    parsed = _parse_args(["--config", str(cfg_path), "--detector", "trt"])
    assert parsed.detector == "trt"

    # Invalid decoder_backend rejected
    bad_cfg_path = tmp_path / "bad_decoder.yaml"
    bad_cfg_path.write_text(
        yaml.safe_dump(
            {
                "worker": {"decoder_backend": "gstreamer", "metrics_port": None},
                "detector": {"type": "color_box"},
                "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://localhost:8554/C01"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="decoder_backend"):
        EdgeWorker.from_config(bad_cfg_path)

    # _event_ts_ms shifts monotonic sources (FFmpegNVDECRTSPSource & RTSPThreadedSource)
    # and preserves deterministic file/fake sources
    pkt_nv = FramePacket(
        cam_id="C01",
        frame_id=1,
        ts_ms=1000,
        fps=30.0,
        image_bgr=np.zeros((24, 32, 3), dtype=np.uint8),
    )
    shifted = worker._event_ts_ms(pkt_nv)
    assert shifted == 1000 + worker._mono_to_epoch_ms

    # Geometry change in EdgeWorker logs CV_INGEST_004 and disables homography
    worker_file = EdgeWorker(
        cameras=[{"cam_id": "C01", "rtsp_url": "unused"}],
        detector=FakeTrtDetector(),
        source_factory=lambda cid, _url, _t, _log: SimpleNamespace(
            cam_id=cid, read=lambda: None, close=lambda: None, open=lambda: None
        ),  # type: ignore[arg-type,return-value]
        metrics_port=None,
    )
    pkt_file = FramePacket(
        cam_id="C01",
        frame_id=1,
        ts_ms=100,
        fps=10.0,
        image_bgr=np.zeros((24, 32, 3), dtype=np.uint8),
    )
    assert worker_file._event_ts_ms(pkt_file) == 100

    # Resolution change logs CV_INGEST_004 and suppresses homography for that cam
    log_buf = io.StringIO()
    worker_geom = EdgeWorker(
        cameras=[{"cam_id": "C01", "rtsp_url": "unused"}],
        detector=FakeTrtDetector(),
        source_factory=lambda cid, _url, _t, _log: SimpleNamespace(
            cam_id=cid, read=lambda: None, close=lambda: None, open=lambda: None
        ),  # type: ignore[arg-type,return-value]
        topology=SimpleNamespace(
            has_homography=lambda _cid: True,
            project_foot_to_world=lambda _cid, _pt: (1.0, 2.0),
        ),  # type: ignore[arg-type]
        logger=edge_ingest.get_logger("edge.worker", stream=log_buf),
        metrics_port=None,
    )
    worker_geom._process_batch_sync(
        [
            FramePacket(
                cam_id="C01",
                frame_id=1,
                ts_ms=100,
                fps=10.0,
                image_bgr=np.zeros((24, 32, 3), dtype=np.uint8),
            )
        ]
    )
    assert worker_geom._project_world_xy("C01", (10.0, 10.0)) == [1.0, 2.0]
    worker_geom._process_batch_sync(
        [
            FramePacket(
                cam_id="C01",
                frame_id=2,
                ts_ms=200,
                fps=10.0,
                image_bgr=np.zeros((48, 64, 3), dtype=np.uint8),
            )
        ]
    )
    assert "CV_INGEST_004" in log_buf.getvalue()
    assert worker_geom._project_world_xy("C01", (10.0, 10.0)) is None

    # read_gpu_device_vram_mb uses torch.cuda.mem_get_info
    monkeypatch.setattr("edge.main.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(
        "edge.main.torch.cuda.mem_get_info",
        lambda: (2048 * 1024 * 1024, 8192 * 1024 * 1024),
    )
    assert read_gpu_device_vram_mb() == pytest.approx(6144.0)


def test_terminate_process_does_not_deadlock_when_capture_thread_blocked_on_real_pipe() -> None:
    r_fd, w_fd = os.pipe()
    w_closed = False
    w_lock = threading.Lock()

    def _close_write_fd() -> None:
        nonlocal w_closed
        with w_lock:
            if not w_closed:
                w_closed = True
                os.close(w_fd)

    with open(r_fd, "rb") as stdout_reader:  # real io.BufferedReader
        class _RealPipeProc:
            def __init__(self) -> None:
                self.stdout = stdout_reader
                self.stderr = None
                self._alive = True
                self.terminate_called = False
                self.kill_called = False

            def poll(self) -> int | None:
                return None if self._alive else 0

            def terminate(self) -> None:
                self.terminate_called = True
                self._alive = False
                _close_write_fd()

            def kill(self) -> None:
                self.kill_called = True
                self._alive = False
                _close_write_fd()

            def wait(self, timeout: float | None = None) -> int:
                return 0

        proc = _RealPipeProc()
        read_started = threading.Event()
        read_result: list[bytes] = []

        def _capture() -> None:
            read_started.set()
            read_result.append(edge_ingest._read_exact_frame(stdout_reader, 1024))

        capture_thread = threading.Thread(target=_capture, daemon=True)
        capture_thread.start()
        assert read_started.wait(timeout=1.0)
        # Give capture_thread a moment to enter BufferedReader.read() and hold its lock
        time.sleep(0.05)

        terminator = threading.Thread(
            target=lambda: edge_ingest._terminate_process(proc, timeout_sec=0.5),  # type: ignore[arg-type]
            daemon=True,
        )
        try:
            terminator.start()
            terminator.join(timeout=1.5)
            assert not terminator.is_alive(), "_terminate_process deadlocked closing stdout before terminate()"
            assert proc.terminate_called is True
            capture_thread.join(timeout=1.5)
            assert not capture_thread.is_alive()
            assert read_result == [b""]
            assert stdout_reader.closed is True
        finally:
            _close_write_fd()
            terminator.join(timeout=1.0)
            capture_thread.join(timeout=1.0)


def test_edge_worker_from_config_null_handling_and_engine_path_only(
    tmp_path: Path,
    monkeypatch,
) -> None:
    trt_inits: list[dict[str, object]] = []

    class FakeTrtDetector(BaseDetector):
        def __init__(self, **kwargs: object) -> None:
            trt_inits.append(dict(kwargs))

        def warmup(self) -> None:
            return None

        def predict_batch(self, frames):
            return [empty_detection() for _ in frames]

    monkeypatch.setattr("edge.main.TrtDetector", FakeTrtDetector)

    # 1. conf_floor: null -> fallback to conf_thres, device: null -> "cuda:0",
    #    preprocess_mode: null -> "cpu", engine_path-only (model_path omitted)
    cfg1 = tmp_path / "cfg1.yaml"
    cfg1.write_text(
        yaml.safe_dump(
            {
                "worker": {"metrics_port": None},
                "detector": {
                    "type": "trt",
                    "engine_path": "models/yolo11s_only.engine",
                    "conf_floor": None,
                    "conf_thres": 0.23,
                    "device": None,
                    "preprocess_mode": None,
                },
                "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://localhost:8554/C01"}],
            }
        ),
        encoding="utf-8",
    )
    EdgeWorker.from_config(cfg1)
    assert trt_inits[-1]["model_path"] is None
    assert trt_inits[-1]["engine_path"] == "models/yolo11s_only.engine"
    assert trt_inits[-1]["conf_floor"] == pytest.approx(0.23)
    assert trt_inits[-1]["device"] == "cuda:0"
    assert trt_inits[-1]["preprocess_mode"] == "cpu"

    # 2. Both conf_floor and conf_thres null -> 0.10; 0.0 and "" preserved
    cfg2 = tmp_path / "cfg2.yaml"
    cfg2.write_text(
        yaml.safe_dump(
            {
                "worker": {"metrics_port": None},
                "detector": {
                    "type": "trt",
                    "engine_path": "models/yolo11s_only.engine",
                    "conf_floor": None,
                    "conf_thres": None,
                },
                "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://localhost:8554/C01"}],
            }
        ),
        encoding="utf-8",
    )
    EdgeWorker.from_config(cfg2)
    assert trt_inits[-1]["conf_floor"] == pytest.approx(0.10)

    cfg3 = tmp_path / "cfg3.yaml"
    cfg3.write_text(
        yaml.safe_dump(
            {
                "worker": {"metrics_port": None},
                "detector": {
                    "type": "trt",
                    "engine_path": "models/yolo11s_only.engine",
                    "conf_floor": 0.0,
                    "device": "",
                },
                "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://localhost:8554/C01"}],
            }
        ),
        encoding="utf-8",
    )
    EdgeWorker.from_config(cfg3)
    assert trt_inits[-1]["conf_floor"] == pytest.approx(0.0)
    assert trt_inits[-1]["device"] == ""

    # eval/detector_resolver also handles preprocess_mode: null
    from eval.detector_resolver import resolve_eval_detector

    eval_calls: list[dict[str, object]] = []
    resolve_eval_detector(
        {
            "detector": {
                "type": "trt",
                "engine_path": "models/yolo11s_only.engine",
                "conf_floor": None,
                "device": None,
                "preprocess_mode": None,
            }
        },
        None,
        trt_cls=lambda **kw: (eval_calls.append(kw), FakeTrtDetector(**kw))[1],
    )
    assert eval_calls[0]["conf_floor"] == pytest.approx(0.10)
    assert eval_calls[0]["device"] == "cuda:0"
    assert eval_calls[0]["preprocess_mode"] == "cpu"


def test_ffmpeg_nvdec_rtsp_stops_after_ffprobe_without_spawning_ffmpeg_and_redacts_subprocess_error(
    monkeypatch,
) -> None:
    popen_calls: list[list[str]] = []
    probe_done = threading.Event()
    src_holder: list[FFmpegNVDECRTSPSource] = []

    def fake_run(cmd, **kwargs):
        src_holder[0]._stop_event.set()
        probe_done.set()
        return _make_ffprobe_result(16, 12, r_frame_rate="15/1")

    def fake_popen(cmd, **kwargs):
        popen_calls.append(list(cmd))
        return _FakePopen(cmd, stdout_chunks=[])

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run)
    monkeypatch.setattr(edge_ingest.subprocess, "Popen", fake_popen)

    src = FFmpegNVDECRTSPSource("C01", "rtsp://admin:secretpass@10.0.0.9/C01")
    src_holder.append(src)
    src.open()
    try:
        assert probe_done.wait(timeout=2.0)
        if src._thread is not None:
            src._thread.join(timeout=2.0)
        assert popen_calls == []
        assert src.is_connected is False
    finally:
        src.close()

    # SubprocessError with raw RTSP credentials in exc.cmd must be redacted in logs
    buf = io.StringIO()
    src_err = FFmpegNVDECRTSPSource(
        "C02",
        "rtsp://admin:secretpass@10.0.0.9/C02",
        logger=edge_ingest.get_logger("edge.ingest", stream=buf),
        fallback_to_opencv=False,
    )
    logged_once = threading.Event()

    def fake_run_err(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=list(cmd))

    orig_wait = src_err._stop_event.wait

    def fake_wait(timeout: float | None = None) -> bool:
        logged_once.set()
        src_err._stop_event.set()
        return orig_wait(0.0)

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run_err)
    monkeypatch.setattr(src_err._stop_event, "wait", fake_wait)
    src_err.open()
    try:
        assert logged_once.wait(timeout=2.0)
    finally:
        src_err.close()

    assert "secretpass" not in buf.getvalue()
    assert "***@10.0.0.9" in buf.getvalue()
    assert "CV_INGEST_001" in buf.getvalue()


def test_ffmpeg_nvdec_rtsp_fallback_close_and_stderr_lock_safety(monkeypatch) -> None:
    def fake_run(cmd, **kwargs):
        return _make_ffprobe_result(16, 12, r_frame_rate="15/1")

    def fake_popen(cmd, **kwargs):
        return _FakePopen(
            cmd,
            stdout_chunks=[],
            stderr_chunks=[b"Cannot load libcuda.so.1\nhwaccel cuda failed\n"],
            returncode=1,
        )

    class FakeCV2Capture:
        def __init__(self, *_args) -> None:
            pass

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 15.0 if prop_id == cv2.CAP_PROP_FPS else 0.0

        def read(self) -> tuple[bool, np.ndarray]:
            time.sleep(0.02)
            return True, np.zeros((12, 16, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run)
    monkeypatch.setattr(edge_ingest.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCV2Capture)

    src = FFmpegNVDECRTSPSource("C03", "rtsp://localhost:8554/C03", fallback_to_opencv=True)
    src.open()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not src.using_opencv_fallback:
        time.sleep(0.01)
    assert src.using_opencv_fallback is True
    _ = src.corrupt_frames_count
    _ = src.reconnect_count
    _ = src.is_connected
    src.close()
    assert src._opencv_fallback is None
    assert src.is_connected is False

    # Verify _start_stderr_drain synchronizes deque appends using the provided lock
    r_fd, w_fd = os.pipe()
    err_reader = os.fdopen(r_fd, "rb")
    lock = threading.Lock()
    drain_thread, tail = edge_ingest._start_stderr_drain(err_reader, name="test-err", lock=lock)
    try:
        def _writer() -> None:
            for i in range(400):
                os.write(w_fd, f"line-{i}\n".encode())
            os.close(w_fd)

        wt = threading.Thread(target=_writer, daemon=True)
        wt.start()
        while wt.is_alive():
            with lock:
                snap = list(tail)
            assert len(snap) <= 32
        wt.join(timeout=2.0)
        if drain_thread is not None:
            drain_thread.join(timeout=2.0)
        with lock:
            assert "line-399" in tail[-1]
    finally:
        if drain_thread is not None and drain_thread.is_alive():
            with lock:
                pass


def test_ffmpeg_nvdec_video_source_fallback_preserves_container_fps_without_seqinfo(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video_path = tmp_path / "clip_20fps.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (32, 24))
    assert writer.isOpened()
    try:
        for i in range(3):
            writer.write(np.full((24, 32, 3), (i + 1) * 30, dtype=np.uint8))
    finally:
        writer.release()

    def fake_run_fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=list(cmd))

    monkeypatch.setattr(edge_ingest.subprocess, "run", fake_run_fail)

    src = FFmpegNVDECVideoSource(video_path, cam_id="C_NO_SEQ", fallback_to_opencv=True)
    with src:
        frames = []
        while (pkt := src.read()) is not None:
            frames.append(pkt)

    assert src.using_opencv_fallback is True
    assert src.fps == pytest.approx(20.0)
    assert len(frames) == 3
    assert [p.fps for p in frames] == [pytest.approx(20.0)] * 3
    assert [p.ts_ms for p in frames] == [0, 50, 100]


# ---------------------------------------------------------------------------
# Part 2: eval/bench_edge.py precision, pipeline, and soak benchmark tests
# ---------------------------------------------------------------------------


def test_bench_precision_enforces_cv_model_004_gate(tmp_path: Path, monkeypatch) -> None:
    from eval import bench_edge

    visdrone_cfg = tmp_path / "e2_visdrone.yaml"
    visdrone_cfg.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "E2_visdrone_val",
                "dataset_config": "configs/datasets/visdrone_mot_val.yaml",
                "detector": {"model_path": "models/yolo11s.pt", "use_half": True, "batch_size": 4},
                "tracker": {"type": "improved", "use_cmc": False},
            }
        ),
        encoding="utf-8",
    )

    def _make_sct_runner(int8_hota: float):
        def fake_run_sct_eval(config_path: Path | str, **_kwargs):
            cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
            exp_id = str(cfg.get("experiment_id", ""))
            if "fp32" in exp_id:
                hota, idf1, mota, idsw, fps = 0.300, 0.340, 0.220, 80, 45.0
            elif "fp16" in exp_id:
                hota, idf1, mota, idsw, fps = 0.299, 0.339, 0.219, 81, 120.0
            elif "int8" in exp_id:
                hota, idf1, mota, idsw, fps = int8_hota, 0.310, 0.200, 95, 160.0
            else:
                raise AssertionError(f"Unexpected experiment_id {exp_id!r}")
            return {
                "experiment_id": exp_id,
                "COMBINED_SEQ": {
                    "HOTA": hota,
                    "DetA": 0.160,
                    "AssA": 0.560,
                    "IDF1": idf1,
                    "MOTA": mota,
                    "IDSW": idsw,
                    "effective_fps": fps,
                    "detector_ms": 100.0,
                },
            }

        return fake_run_sct_eval

    # Case 1: Δ = 0.300 - 0.280 = 0.020 > 0.015 -> CV_MODEL_004, promoted=False
    # With --strict-gate -> exit code 2; without --strict-gate -> exit code 0
    results_dir_fail = tmp_path / "results_fail"
    monkeypatch.setattr(bench_edge, "run_sct_eval", _make_sct_runner(0.280))

    log_stream = io.StringIO()
    monkeypatch.setattr(
        bench_edge,
        "_make_logger",
        lambda: bench_edge.get_logger("eval.bench_edge", stream=log_stream),
    )

    rc_strict = bench_edge.main(
        [
            "--mode",
            "precision",
            "--strict-gate",
            "--skip-mtmc",
            "--skip-throughput",
            "--visdrone-config",
            str(visdrone_cfg),
            "--results-dir",
            str(results_dir_fail),
        ]
    )
    assert rc_strict == 2
    assert "CV_MODEL_004" in log_stream.getvalue()

    payload_fail = json.loads((results_dir_fail / "M4_precision.json").read_text(encoding="utf-8"))
    assert payload_fail["visdrone_gate"]["promoted"] is False
    assert payload_fail["visdrone_gate"]["fallback_precision"] == "fp16"
    assert payload_fail["visdrone_gate"]["error_code"] == "CV_MODEL_004"
    assert payload_fail["visdrone_gate"]["delta_hota"] == pytest.approx(0.020)

    rc_non_strict = bench_edge.main(
        [
            "--mode",
            "precision",
            "--skip-mtmc",
            "--skip-throughput",
            "--visdrone-config",
            str(visdrone_cfg),
            "--results-dir",
            str(results_dir_fail),
        ]
    )
    assert rc_non_strict == 0

    # Case 2: Δ = 0.300 - 0.290 = 0.010 <= 0.015 -> promoted=True, exit code 0 even with --strict-gate
    results_dir_pass = tmp_path / "results_pass"
    monkeypatch.setattr(bench_edge, "run_sct_eval", _make_sct_runner(0.290))
    rc_pass = bench_edge.main(
        [
            "--mode",
            "precision",
            "--strict-gate",
            "--skip-mtmc",
            "--skip-throughput",
            "--visdrone-config",
            str(visdrone_cfg),
            "--results-dir",
            str(results_dir_pass),
        ]
    )
    assert rc_pass == 0
    payload_pass = json.loads((results_dir_pass / "M4_precision.json").read_text(encoding="utf-8"))
    assert payload_pass["visdrone_gate"]["promoted"] is True
    assert payload_pass["visdrone_gate"]["error_code"] is None
    assert payload_pass["visdrone_gate"]["delta_hota"] == pytest.approx(0.010)


def test_bench_pipeline_estimates_max_streams_under_65gb(tmp_path: Path, monkeypatch) -> None:
    from eval import bench_edge

    est = bench_edge.estimate_max_streams_under_budget(
        vram_b1_mb=2000.0,
        vram_b4_mb=3500.0,
        budget_mb=6656.0,
    )
    assert est["per_stream_delta_mb"] == pytest.approx(500.0)
    assert est["baseline_vram_mb"] == pytest.approx(1500.0)
    assert est["max_streams"] == 10
    assert est["baseline_vram_mb"] + est["max_streams"] * est["per_stream_delta_mb"] < 6656.0
    assert (
        est["baseline_vram_mb"] + (est["max_streams"] + 1) * est["per_stream_delta_mb"]
        >= 6656.0
    )

    # Boundary case: exact equality must NOT satisfy strict `< 6656`
    est_exact = bench_edge.estimate_max_streams_under_budget(
        vram_b1_mb=2156.0,
        vram_b4_mb=3656.0,
        budget_mb=6656.0,
    )
    # baseline=1656, delta=500 -> 1656 + 10*500 = 6656 (not < 6656) -> max_streams=9
    assert est_exact["max_streams"] == 9

    # Full CLI pipeline mode with mocked _run_pipeline_variant
    fake_variants = {
        ("opencv_pytorch_fp32", 1): {
            "variant": "opencv_pytorch_fp32",
            "batch_size": 1,
            "frames_processed": 30,
            "per_stream_fps": 22.0,
            "total_fps": 22.0,
            "decode_ms": {"p50": 4.0, "p95": 6.0, "mean": 4.2},
            "preprocess_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0},
            "infer_track_ms": {"p50": 35.0, "p95": 42.0, "mean": 36.0},
            "total_ms": {"p50": 39.0, "p95": 48.0, "mean": 40.2},
            "peak_ram_mb": 950.0,
            "total_gpu_used_mb": 2600.0,
            "pipeline_vram_delta_mb": 1400.0,
        },
        ("opencv_pytorch_fp32", 4): {
            "variant": "opencv_pytorch_fp32",
            "batch_size": 4,
            "frames_processed": 120,
            "per_stream_fps": 14.0,
            "total_fps": 56.0,
            "decode_ms": {"p50": 10.0, "p95": 14.0, "mean": 10.5},
            "preprocess_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0},
            "infer_track_ms": {"p50": 58.0, "p95": 70.0, "mean": 60.0},
            "total_ms": {"p50": 68.0, "p95": 82.0, "mean": 70.5},
            "peak_ram_mb": 1400.0,
            "total_gpu_used_mb": 5600.0,
            "pipeline_vram_delta_mb": 4400.0,
        },
        ("nvdec_gpu_trt_fp16", 1): {
            "variant": "nvdec_gpu_trt_fp16",
            "batch_size": 1,
            "frames_processed": 30,
            "per_stream_fps": 110.0,
            "total_fps": 110.0,
            "decode_ms": {"p50": 1.2, "p95": 1.8, "mean": 1.3},
            "preprocess_ms": {"p50": 0.5, "p95": 0.8, "mean": 0.55},
            "infer_track_ms": {"p50": 7.0, "p95": 9.0, "mean": 7.2},
            "total_ms": {"p50": 8.7, "p95": 11.5, "mean": 9.05},
            "peak_ram_mb": 720.0,
            "total_gpu_used_mb": 1800.0,
            "pipeline_vram_delta_mb": 600.0,
        },
        ("nvdec_gpu_trt_fp16", 4): {
            "variant": "nvdec_gpu_trt_fp16",
            "batch_size": 4,
            "frames_processed": 120,
            "per_stream_fps": 55.0,
            "total_fps": 220.0,
            "decode_ms": {"p50": 2.5, "p95": 3.5, "mean": 2.6},
            "preprocess_ms": {"p50": 1.0, "p95": 1.4, "mean": 1.1},
            "infer_track_ms": {"p50": 14.0, "p95": 18.0, "mean": 14.5},
            "total_ms": {"p50": 17.5, "p95": 22.0, "mean": 18.2},
            "peak_ram_mb": 880.0,
            "total_gpu_used_mb": 2700.0,
            "pipeline_vram_delta_mb": 1500.0,
        },
    }

    monkeypatch.setattr(
        bench_edge,
        "_run_pipeline_variant",
        lambda *, variant, batch_size, **_kwargs: fake_variants[(variant, batch_size)],
    )
    results_dir = tmp_path / "results_pipe"
    rc = bench_edge.main(
        [
            "--mode",
            "pipeline",
            "--results-dir",
            str(results_dir),
        ]
    )
    assert rc == 0
    out = json.loads((results_dir / "M4_pipeline.json").read_text(encoding="utf-8"))
    # nvdec_gpu_trt_fp16: B1=1800, B4=2700 -> delta=300, baseline=1500 -> (6656-1500)/300 = 17.18 -> 17
    assert out["v1_target"]["stream_capacity"]["per_stream_delta_mb"] == pytest.approx(300.0)
    assert out["v1_target"]["stream_capacity"]["baseline_vram_mb"] == pytest.approx(1500.0)
    assert out["v1_target"]["stream_capacity"]["max_streams"] == 17
    assert out["baseline"]["stream_capacity"]["max_streams"] == 5


def test_bench_soak_gate_checks_fps_vram_bandwidth_p95_and_rss_stability() -> None:
    from eval import bench_edge

    central_prom_healthy = """
# HELP mtmc_keyframe_process_duration_seconds Processing duration
# TYPE mtmc_keyframe_process_duration_seconds histogram
mtmc_keyframe_process_duration_seconds_bucket{le="0.001"} 10
mtmc_keyframe_process_duration_seconds_bucket{le="0.002"} 30
mtmc_keyframe_process_duration_seconds_bucket{le="0.005"} 70
mtmc_keyframe_process_duration_seconds_bucket{le="0.01"} 90
mtmc_keyframe_process_duration_seconds_bucket{le="0.02"} 98
mtmc_keyframe_process_duration_seconds_bucket{le="0.035"} 100
mtmc_keyframe_process_duration_seconds_bucket{le="0.05"} 100
mtmc_keyframe_process_duration_seconds_bucket{le="+Inf"} 100
mtmc_keyframe_process_duration_seconds_sum 0.45
mtmc_keyframe_process_duration_seconds_count 100
# TYPE central_rss_mb gauge
central_rss_mb 180.5
# TYPE active_global_tracks gauge
active_global_tracks 14
"""
    edge_prom_healthy = """
# TYPE edge_fps gauge
edge_fps{cam_id="C01"} 30.0
edge_fps{cam_id="C02"} 29.8
edge_fps{cam_id="C03"} 30.1
edge_fps{cam_id="C04"} 29.9
# TYPE payload_bytes_total counter
payload_bytes_total 327680
"""
    parsed_central = bench_edge.parse_prometheus_text(central_prom_healthy)
    parsed_edge = bench_edge.parse_prometheus_text(edge_prom_healthy)
    p95_ms = bench_edge.compute_histogram_quantile_ms(
        parsed_central.histograms["mtmc_keyframe_process_duration_seconds"], 0.95
    )
    assert p95_ms == pytest.approx(16.25)
    assert parsed_central.scalars["central_rss_mb"] == pytest.approx(180.5)
    assert parsed_central.scalars["active_global_tracks"] == pytest.approx(14.0)
    assert parsed_edge.labelled["edge_fps"][(("cam_id", "C01"),)] == pytest.approx(30.0)

    def _make_sample(
        elapsed_sec: float,
        *,
        fps: float = 30.0,
        vram_mb: float = 3400.0,
        payload_bytes: float = 0.0,
        rss_mb: float = 180.0,
        active_tracks: int = 14,
        gallery_size: int = 24,
        kf_buckets: list[tuple[float, float]] | None = None,
    ) -> dict[str, object]:
        buckets = (
            kf_buckets
            if kf_buckets is not None
            else [
                (0.005, 70.0),
                (0.01, 90.0),
                (0.02, 98.0),
                (0.05, 100.0),
                (float("inf"), 100.0),
            ]
        )
        return {
            "elapsed_sec": elapsed_sec,
            "edge_fps_by_cam": {"C01": fps, "C02": fps, "C03": fps, "C04": fps},
            "avg_fps_per_stream": fps,
            "total_gpu_used_mb": vram_mb,
            "payload_bytes_total": payload_bytes,
            "central_rss_mb": rss_mb,
            "active_global_tracks": active_tracks,
            "gallery_size": gallery_size,
            "keyframe_latency_buckets": buckets,
        }

    # 8 samples: warmup 20s, 4 cams, 8 KB/s/cam = 32768 B/s total
    zero_buckets = [
        (0.005, 0.0),
        (0.01, 0.0),
        (0.02, 0.0),
        (0.05, 0.0),
        (float("inf"), 0.0),
    ]
    healthy_samples = [
        _make_sample(0.0, fps=10.0, payload_bytes=0.0, rss_mb=160.0, active_tracks=4, gallery_size=5, kf_buckets=zero_buckets),
        _make_sample(10.0, fps=20.0, payload_bytes=327680.0, rss_mb=175.0, active_tracks=10, gallery_size=12),
        _make_sample(20.0, fps=29.8, payload_bytes=655360.0, rss_mb=180.0, active_tracks=14, gallery_size=20),
        _make_sample(30.0, fps=30.0, payload_bytes=983040.0, rss_mb=181.2, active_tracks=15, gallery_size=24),
        _make_sample(40.0, fps=29.9, payload_bytes=1310720.0, rss_mb=180.4, active_tracks=13, gallery_size=25),
        _make_sample(50.0, fps=30.1, payload_bytes=1638400.0, rss_mb=181.0, active_tracks=16, gallery_size=26),
        _make_sample(60.0, fps=30.0, payload_bytes=1966080.0, rss_mb=180.6, active_tracks=14, gallery_size=25),
        _make_sample(70.0, fps=29.7, payload_bytes=2293760.0, rss_mb=180.9, active_tracks=15, gallery_size=26),
    ]
    ok_res = bench_edge.evaluate_soak_gates(
        healthy_samples, num_cams=4, warmup_sec=20.0
    )
    assert ok_res["passed"] is True
    assert ok_res["avg_fps_per_stream"] >= 25.0
    assert ok_res["peak_total_gpu_used_mb"] < 6656.0
    assert ok_res["avg_wire_kbps_per_cam"] == pytest.approx(8.0)
    assert ok_res["central_keyframe_p95_ms"] == pytest.approx(16.25)
    assert ok_res["central_keyframe_delta"] == 100
    assert ok_res["rss_stable"] is True

    # Failure 1: avg_fps_per_stream < 25.0 (post-warmup)
    low_fps = [dict(s) for s in healthy_samples]
    for s in low_fps[2:]:
        s["avg_fps_per_stream"] = 22.5
    res_fps = bench_edge.evaluate_soak_gates(low_fps, num_cams=4, warmup_sec=20.0)
    assert res_fps["passed"] is False
    assert "avg_fps_per_stream" in res_fps["failed_gates"]

    # Failure 2: peak_total_gpu_used_mb >= 6656.0
    high_vram = [dict(s) for s in healthy_samples]
    high_vram[5]["total_gpu_used_mb"] = 6700.0
    res_vram = bench_edge.evaluate_soak_gates(high_vram, num_cams=4, warmup_sec=20.0)
    assert res_vram["passed"] is False
    assert "peak_total_gpu_used_mb" in res_vram["failed_gates"]

    # Failure 3: wire_kbps > 10.0
    high_bw = [dict(s) for s in healthy_samples]
    for i, s in enumerate(high_bw):
        s["payload_bytes_total"] = float(i * 10 * 4 * 12 * 1024)  # 12 KB/s/cam
    res_bw = bench_edge.evaluate_soak_gates(high_bw, num_cams=4, warmup_sec=20.0)
    assert res_bw["passed"] is False
    assert "avg_wire_kbps_per_cam" in res_bw["failed_gates"]

    # Failure 4: central_p95_ms > 50.0 (parsed from Prometheus buckets)
    slow_prom = """
mtmc_keyframe_process_duration_seconds_bucket{le="0.02"} 50
mtmc_keyframe_process_duration_seconds_bucket{le="0.05"} 90
mtmc_keyframe_process_duration_seconds_bucket{le="0.075"} 98
mtmc_keyframe_process_duration_seconds_bucket{le="+Inf"} 100
"""
    slow_buckets = bench_edge.parse_prometheus_text(slow_prom).histograms[
        "mtmc_keyframe_process_duration_seconds"
    ]
    slow_central = [dict(s) for s in healthy_samples]
    slow_central[0]["keyframe_latency_buckets"] = [(0.02, 0.0), (0.05, 0.0), (0.075, 0.0), (float("inf"), 0.0)]
    for s in slow_central[1:]:
        s["keyframe_latency_buckets"] = slow_buckets
    res_p95 = bench_edge.evaluate_soak_gates(slow_central, num_cams=4, warmup_sec=20.0)
    assert res_p95["passed"] is False
    assert res_p95["central_keyframe_p95_ms"] > 50.0
    assert "central_keyframe_p95_ms" in res_p95["failed_gates"]

    # Failure 5: unbounded RSS growth in second half
    leaky_rss = [dict(s) for s in healthy_samples]
    for i, s in enumerate(leaky_rss):
        s["central_rss_mb"] = 160.0 + i * 25.0
    res_rss = bench_edge.evaluate_soak_gates(leaky_rss, num_cams=4, warmup_sec=20.0)
    assert res_rss["passed"] is False
    assert res_rss["rss_stable"] is False
    assert "rss_stable" in res_rss["failed_gates"]

    # Failure 6: unbounded active_global_tracks growth in second half
    leaky_tracks = [dict(s) for s in healthy_samples]
    for i, s in enumerate(leaky_tracks):
        s["active_global_tracks"] = 10 + i * 10
    res_tracks = bench_edge.evaluate_soak_gates(leaky_tracks, num_cams=4, warmup_sec=20.0)
    assert res_tracks["passed"] is False
    assert res_tracks["tracks_stable"] is False
    assert "tracks_stable" in res_tracks["failed_gates"]


def test_bench_histogram_quantile_zero_delta_and_counter_reset() -> None:
    from eval import bench_edge

    warm_buckets = [
        (0.005, 70.0),
        (0.01, 90.0),
        (0.02, 98.0),
        (0.05, 100.0),
        (float("inf"), 100.0),
    ]
    # Zero-delta against warm Central MUST return 0.0 rather than falling back to warm counts
    assert (
        bench_edge.compute_histogram_quantile_ms(
            warm_buckets, 0.95, baseline_buckets=warm_buckets
        )
        == 0.0
    )

    # Counter reset (last_total < base_total) MUST fall back to cumulative last_buckets
    reset_buckets = [
        (0.005, 10.0),
        (0.01, 18.0),
        (0.02, 20.0),
        (0.05, 20.0),
        (float("inf"), 20.0),
    ]
    reset_p95 = bench_edge.compute_histogram_quantile_ms(
        reset_buckets, 0.95, baseline_buckets=warm_buckets
    )
    assert reset_p95 == pytest.approx(15.0)

    # evaluate_soak_gates flags zero-delta soak as failed with central_keyframe_delta == 0
    zero_delta_samples = [
        {
            "elapsed_sec": float(i * 10),
            "edge_fps_by_cam": {"C01": 30.0},
            "avg_fps_per_stream": 30.0,
            "total_gpu_used_mb": 2000.0,
            "payload_bytes_total": float(i * 10 * 1024),
            "central_rss_mb": 180.0,
            "active_global_tracks": 2,
            "gallery_size": 2,
            "keyframe_latency_buckets": warm_buckets,
        }
        for i in range(4)
    ]
    gate_res = bench_edge.evaluate_soak_gates(zero_delta_samples, num_cams=1, warmup_sec=10.0)
    assert gate_res["central_keyframe_delta"] == 0
    assert gate_res["central_keyframe_p95_ms"] == 0.0
    assert gate_res["passed"] is False
    assert "central_keyframe_delta" in gate_res["failed_gates"]


def test_bench_collect_sample_vehicle_crops_parses_frame_id_and_vehicle_class(tmp_path: Path) -> None:
    from eval import bench_edge

    scene_dir = tmp_path / "Town01-O-day"
    cam_dir = scene_dir / "C01"
    cam_dir.mkdir(parents=True)
    video_path = cam_dir / "video.mp4"

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    assert writer.isOpened()
    try:
        for fid in range(1, 6):
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            if fid == 3:
                frame[4:32, 4:32] = (20, 180, 40)
            elif fid == 2:
                frame[4:32, 4:32] = (200, 10, 10)
            writer.write(frame)
    finally:
        writer.release()

    # parts[1]=global_id (99 > 5 frames), parts[2]=frame_id (3), parts[9]=canonical_cls_id
    # Row with cls_id=0 (person) on frame 2 MUST be filtered out; C02 MUST be ignored.
    (scene_dir / "gt_mtmc.txt").write_text(
        "C01, 100, 2, 4, 4, 28, 28, 1, 1, 0\n"
        "C02, 50, 3, 4, 4, 28, 28, 1, 1, 2\n"
        "C01, 99, 3, 4, 4, 28, 28, 1, 1, 2\n",
        encoding="utf-8",
    )

    crops = bench_edge._collect_sample_vehicle_crops(scene_dir, max_crops=8)
    assert len(crops) == 1
    assert crops[0].shape == (28, 28, 3)
    mean_bgr = crops[0].mean(axis=(0, 1))
    # Frame 3 box was painted (B=20, G=180, R=40); ensure G channel clearly dominates
    assert mean_bgr[1] > 140.0
    assert mean_bgr[0] < 60.0


def test_bench_run_batch_loop_with_real_lazy_quality_gate_and_nvdec_fallback(monkeypatch) -> None:
    from eval import bench_edge
    from tracking.types import Detection

    class _FakeSource:
        def __init__(self, cam_id: str, frames: list[np.ndarray], *, fps: float, fallback: bool) -> None:
            self.cam_id = cam_id
            self.fps = fps
            self.using_opencv_fallback = fallback
            self._frames = list(frames)
            self._idx = 0
            self.opened = False
            self.closed = False

        def open(self) -> None:
            self.opened = True

        def read(self) -> FramePacket | None:
            if self._idx >= len(self._frames):
                return None
            img = self._frames[self._idx]
            self._idx += 1
            return FramePacket(
                cam_id=self.cam_id,
                frame_id=self._idx,
                ts_ms=(self._idx - 1) * int(1000.0 / self.fps),
                fps=self.fps,
                image_bgr=img,
            )

        def close(self) -> None:
            self.closed = True

    class _FakeDetector:
        _preprocess_mode = "gpu"

        def __init__(self) -> None:
            self.warmed = False
            self.calls = 0

        def warmup(self) -> None:
            self.warmed = True

        def _preprocess_chunk(self, frames: list[np.ndarray]) -> list[np.ndarray]:
            return frames

        def predict_batch(self, frames: list[np.ndarray]) -> list[Detection]:
            self.calls += 1
            _ = self._preprocess_chunk(frames)
            # Emit stable high-conf detection for frames 1..6, then empty for frames 7..10 to trigger close
            if self.calls <= 6:
                return [
                    Detection(
                        xyxy=np.array([[20.0, 20.0, 100.0, 100.0]], dtype=np.float32),
                        conf=np.array([0.92], dtype=np.float32),
                        cls_id=np.array([2], dtype=np.int64),
                    )
                    for _ in frames
                ]
            return [empty_detection() for _ in frames]

    class _FakeReID:
        _preprocess_mode = "gpu"

        def __init__(self) -> None:
            self.warmed = False
            self.batch_calls: list[int] = []

        def warmup(self) -> None:
            self.warmed = True

        def _preprocess_gpu_chunk(self, crops: list[np.ndarray]) -> list[np.ndarray]:
            return crops

        def extract_batch(self, crops: list[np.ndarray]) -> np.ndarray:
            _ = self._preprocess_gpu_chunk(crops)
            self.batch_calls.append(len(crops))
            return np.ones((len(crops), 512), dtype=np.float32)

    sync_calls = 0

    def fake_sync() -> None:
        nonlocal sync_calls
        sync_calls += 1

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", fake_sync)

    vram_seq = iter([1500.0, 1550.0, 1560.0])
    monkeypatch.setattr(bench_edge, "_safe_read_gpu_vram_mb", lambda: next(vram_seq, 1560.0))

    frames = [np.full((160, 160, 3), 120, dtype=np.uint8) for _ in range(10)]
    src = _FakeSource("C01", frames, fps=25.0, fallback=True)
    det = _FakeDetector()
    reid = _FakeReID()

    res = bench_edge._run_batch_loop(
        cam_ids=["C01"],
        sources=[src],
        detector=det,
        reid=reid,
        lazy_reid_enabled=True,
        idle_vram_mb=1000.0,
    )

    assert src.opened is True and src.closed is True
    assert det.warmed is True and reid.warmed is True
    assert res["frames_processed"] == 10
    assert res["nvdec_fallback_cams"] == ["C01"]
    assert res["baseline_vram_mb"] == pytest.approx(1000.0)
    assert res["total_gpu_used_mb"] >= 1550.0
    assert res["pipeline_vram_delta_mb"] == pytest.approx(res["total_gpu_used_mb"] - 1000.0)
    # Track activates at frame 3 -> LazyQualityGate triggers TRACK_BIRTH once, commits,
    # and throttles frames 4..6 (no quality delta >= 0.10 and < 2000ms refresh_interval_ms)
    assert reid.batch_calls == [1]
    # GPU preprocess CUDA sync called before & after _preprocess_chunk / _preprocess_gpu_chunk
    assert sync_calls >= 22


def test_bench_cli_out_writes_exact_path(tmp_path: Path, monkeypatch) -> None:
    from eval import bench_edge

    fake_res = {
        "variant": "opencv_pytorch_fp32",
        "batch_size": 1,
        "frames_processed": 10,
        "per_stream_fps": 20.0,
        "total_fps": 20.0,
        "decode_ms": {"p50": 1.0, "p95": 1.0, "mean": 1.0},
        "preprocess_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0},
        "infer_track_ms": {"p50": 10.0, "p95": 10.0, "mean": 10.0},
        "total_ms": {"p50": 11.0, "p95": 11.0, "mean": 11.0},
        "peak_ram_mb": 500.0,
        "total_gpu_used_mb": 2000.0,
        "pipeline_vram_delta_mb": 500.0,
    }
    monkeypatch.setattr(
        bench_edge,
        "_run_pipeline_variant",
        lambda *, variant, batch_size, **_kwargs: {**fake_res, "variant": variant, "batch_size": batch_size},
    )

    custom_out = tmp_path / "custom_dir" / "my_custom_pipeline.json"
    default_results_dir = tmp_path / "unused_results_dir"
    rc = bench_edge.main(
        [
            "--mode",
            "pipeline",
            "--results-dir",
            str(default_results_dir),
            "--out",
            str(custom_out),
        ]
    )
    assert rc == 0
    assert custom_out.is_file()
    assert not default_results_dir.exists()
    data = json.loads(custom_out.read_text(encoding="utf-8"))
    assert data["result_path"] == str(custom_out)
    assert Path(data["snapshot_path"]).parent == custom_out.parent


def test_bench_run_soak_async_wiring_and_teardown(tmp_path: Path, monkeypatch) -> None:
    import asyncio

    import httpx

    from eval import bench_edge

    # Setup edge_config with relative topology_path
    cfg_dir = tmp_path / "edge_cfg"
    cfg_dir.mkdir()
    topo_file = cfg_dir / "topo.yaml"
    topo_file.write_text("cameras: {}\nhomographies: {}\n", encoding="utf-8")
    edge_cfg = cfg_dir / "edge.yaml"
    edge_cfg.write_text(
        yaml.safe_dump(
            {
                "topology_path": "topo.yaml",
                "nats": {"url": "nats://127.0.0.1:4222"},
                "cameras": [
                    {"cam_id": "C01", "rtsp_url": "rtsp://127.0.0.1:8554/C01"},
                    {"cam_id": "C02", "rtsp_url": "rtsp://127.0.0.1:8554/C02"},
                ],
            }
        ),
        encoding="utf-8",
    )

    cleanup_events: list[str] = []
    seen_worker_cfgs: list[dict[str, object]] = []

    class _FakeGallery:
        def __init__(self, **_kwargs) -> None:
            pass

        def connect(self) -> bool:
            return True

        def close(self) -> None:
            cleanup_events.append("gallery.close")

    class _FakeQdrantClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def delete_collection(self, *, collection_name: str) -> None:
            cleanup_events.append(f"qdrant.delete:{collection_name}")

        def close(self) -> None:
            cleanup_events.append("qdrant.close")

    class _FakeJetStream:
        async def delete_stream(self, name: str) -> None:
            cleanup_events.append(f"nats.delete:{name}")

    class _FakeNatsConn:
        def jetstream(self) -> _FakeJetStream:
            return _FakeJetStream()

        async def close(self) -> None:
            cleanup_events.append("nats.close")

    class _FakeUvicornServer:
        def __init__(self, _config) -> None:
            self.should_exit = False

        async def serve(self, sockets=None) -> None:
            while not self.should_exit:
                await asyncio.sleep(0.02)
            cleanup_events.append("uvicorn.exit")

    class _FakeEdgeWorker:
        def __init__(self, cfg_dict: dict[str, object]) -> None:
            seen_worker_cfgs.append(cfg_dict)
            self.metrics_port = 19101

        @classmethod
        def from_config(cls, path: Path, **_kwargs) -> _FakeEdgeWorker:
            return cls(yaml.safe_load(path.read_text(encoding="utf-8")))

        async def run(self, stop_event: asyncio.Event) -> None:
            await stop_event.wait()

        async def stop(self) -> None:
            cleanup_events.append("worker.stop")

    scrape_idx = 0

    class _FakeAsyncClient:
        def __init__(self, *, base_url: str, **_kwargs) -> None:
            self.base_url = str(base_url)

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_args) -> None:
            return None

        async def get(self, path: str) -> httpx.Response:
            nonlocal scrape_idx
            req = httpx.Request("GET", f"{self.base_url}{path}")
            if "19101" in self.base_url and path == "/metrics":
                payload_b = scrape_idx * 1024
                scrape_idx += 1
                body = (
                    'edge_fps{cam_id="C01"} 30.0\n'
                    'edge_fps{cam_id="C02"} 30.0\n'
                    f"payload_bytes_total {payload_b}\n"
                )
                return httpx.Response(200, text=body, request=req)
            if path == "/health":
                # Allow 503 on scrape while startup waits for 200
                status = 200 if scrape_idx == 0 else 503
                return httpx.Response(
                    status,
                    json={"status": "ok", "gallery_size": 4, "active_global_tracks": 2},
                    request=req,
                )
            if path == "/metrics":
                kf_count = 10 * max(1, scrape_idx)
                body = (
                    'mtmc_keyframe_process_duration_seconds_bucket{le="0.01"} '
                    f"{kf_count}\n"
                    'mtmc_keyframe_process_duration_seconds_bucket{le="+Inf"} '
                    f"{kf_count}\n"
                    "central_rss_mb 150.0\n"
                    "active_global_tracks 2\n"
                )
                return httpx.Response(200, text=body, request=req)
            raise AssertionError(f"Unexpected GET {self.base_url}{path}")

    fake_sock = SimpleNamespace(close=lambda: cleanup_events.append("sock.close"))

    import nats
    import qdrant_client
    import uvicorn

    import central.api as central_api
    import edge.main as edge_main
    import tracking.mtmc as tracking_mtmc

    monkeypatch.setattr(tracking_mtmc, "CameraTopology", SimpleNamespace(from_yaml=lambda _p: "TOPO"))
    monkeypatch.setattr(tracking_mtmc, "QdrantVectorGallery", _FakeGallery)
    monkeypatch.setattr(tracking_mtmc, "OnlineMTMCAssociator", lambda **_kw: "ASSOC")
    monkeypatch.setattr(tracking_mtmc, "SpatioTemporalGraph", lambda **_kw: "ST")
    monkeypatch.setattr(central_api, "create_app", lambda **_kw: "APP")
    monkeypatch.setattr(uvicorn, "Server", _FakeUvicornServer)
    monkeypatch.setattr(uvicorn, "Config", lambda *a, **kw: ("CFG", a, kw))
    monkeypatch.setattr(edge_main, "EdgeWorker", _FakeEdgeWorker)
    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(nats, "connect", lambda _url, **_kw: asyncio.sleep(0, result=_FakeNatsConn()))
    monkeypatch.setattr(qdrant_client, "QdrantClient", _FakeQdrantClient)
    monkeypatch.setattr(bench_edge, "_bind_ephemeral_socket", lambda: (fake_sock, 18000))
    monkeypatch.setattr(bench_edge, "_probe_rtsp_ready", lambda _url: True)
    monkeypatch.setattr(bench_edge, "_safe_read_gpu_vram_mb", lambda: 2100.0)

    out_file = tmp_path / "soak_out.json"
    res = asyncio.run(
        bench_edge._run_soak_async(
            edge_config=edge_cfg,
            duration_sec=0.15,
            sample_interval_sec=0.05,
            warmup_sec=0.0,
            central_url=None,
            edge_metrics_url=None,
            nats_url_override=None,
            qdrant_url_override=None,
            rtsp_base_override=None,
            spawn_streams=False,
            results_dir=tmp_path / "res",
            out_path=out_file,
            logger=bench_edge.get_logger("eval.bench_edge", stream=io.StringIO()),
        )
    )

    assert out_file.is_file()
    assert res["result_path"] == str(out_file)
    assert seen_worker_cfgs[0]["topology_path"] == str(topo_file.resolve())
    assert "worker.stop" in cleanup_events
    assert "uvicorn.exit" in cleanup_events
    assert "sock.close" in cleanup_events
    assert "gallery.close" in cleanup_events
    assert any(ev.startswith("nats.delete:") for ev in cleanup_events)
    assert any(ev.startswith("qdrant.delete:") for ev in cleanup_events)

    # Failure path: spawned stream_demo exits early with stderr captured -> surfaces stderr & tears down
    cleanup_events.clear()
    scrape_idx = 0
    monkeypatch.setattr(bench_edge, "_probe_rtsp_ready", lambda _url: False)

    class _EarlyExitProc:
        def __init__(self, pid: int = 999999) -> None:
            self.pid = pid
            self.returncode = 1

        def poll(self) -> int | None:
            return 1

    def fake_spawn(script: Path, root: Path, rtsp_base: str, *, stderr_path: Path | None = None):
        if stderr_path is not None:
            stderr_path.write_text("rtsp bind refused on 8554\n", encoding="utf-8")
        return _EarlyExitProc()

    monkeypatch.setattr(bench_edge, "_spawn_stream_demo", fake_spawn)
    monkeypatch.setattr(bench_edge, "_stop_process_group", lambda _p: cleanup_events.append("stop_pg"))

    with pytest.raises(RuntimeError, match="rtsp bind refused on 8554"):
        asyncio.run(
            bench_edge._run_soak_async(
                edge_config=edge_cfg,
                duration_sec=0.1,
                sample_interval_sec=0.05,
                warmup_sec=0.0,
                central_url=None,
                edge_metrics_url=None,
                nats_url_override=None,
                qdrant_url_override=None,
                rtsp_base_override=None,
                spawn_streams=True,
                results_dir=tmp_path / "res",
                out_path=out_file,
                logger=bench_edge.get_logger("eval.bench_edge", stream=io.StringIO()),
            )
        )

    assert "uvicorn.exit" in cleanup_events
    assert "gallery.close" in cleanup_events
    assert any(ev.startswith("nats.delete:") for ev in cleanup_events)
    assert any(ev.startswith("qdrant.delete:") for ev in cleanup_events)


def test_bench_run_batch_loop_reads_sources_concurrently_preserving_order() -> None:
    """_run_batch_loop with >1 sources reads concurrently per step, keeps source order, and stops on EOF."""
    from eval import bench_edge
    from tracking.types import Detection

    cam_ids = ["C01", "C02", "C03", "C04"]
    frame_counts = {"C01": 2, "C02": 3, "C03": 3, "C04": 3}
    barrier = threading.Barrier(len(cam_ids), timeout=1.0)
    reader_threads: dict[str, int] = {}
    threads_lock = threading.Lock()

    class _ConcurrentFakeSource:
        def __init__(self, cam_id: str, total_frames: int, marker: int) -> None:
            self.cam_id = cam_id
            self.fps = 30.0
            self.using_opencv_fallback = False
            self._total_frames = total_frames
            self._marker = marker
            self._idx = 0
            self.opened = False
            self.closed = False

        def open(self) -> None:
            self.opened = True

        def read(self) -> FramePacket | None:
            with threads_lock:
                reader_threads[self.cam_id] = threading.get_ident()
            # Sequential reads will block and fail with BrokenBarrierError.
            barrier.wait()
            # Delay C01 slightly so completion order differs from source order if unordered.
            if self.cam_id == "C01":
                time.sleep(0.01)
            if self._idx >= self._total_frames:
                return None
            self._idx += 1
            return FramePacket(
                cam_id=self.cam_id,
                frame_id=self._idx,
                ts_ms=(self._idx - 1) * 33,
                fps=self.fps,
                image_bgr=np.full((64, 64, 3), self._marker, dtype=np.uint8),
            )

        def close(self) -> None:
            self.closed = True

    seen_batches: list[list[int]] = []

    class _OrderCheckingDetector:
        _preprocess_mode = "cpu"

        def warmup(self) -> None:
            return None

        def _preprocess_chunk(self, frames: list[np.ndarray]) -> list[np.ndarray]:
            return frames

        def predict_batch(self, frames: list[np.ndarray]) -> list[Detection]:
            seen_batches.append([int(f[0, 0, 0]) for f in frames])
            return [empty_detection() for _ in frames]

    class _NoopReID:
        _preprocess_mode = "cpu"

        def warmup(self) -> None:
            return None

        def _preprocess_gpu_chunk(self, crops: list[np.ndarray]) -> list[np.ndarray]:
            return crops

        def extract_batch(self, crops: list[np.ndarray]) -> np.ndarray:
            return np.zeros((len(crops), 512), dtype=np.float32)

    sources = [
        _ConcurrentFakeSource(cid, frame_counts[cid], idx + 10)
        for idx, cid in enumerate(cam_ids)
    ]
    res = bench_edge._run_batch_loop(
        cam_ids=cam_ids,
        sources=sources,
        detector=_OrderCheckingDetector(),
        reid=_NoopReID(),
        lazy_reid_enabled=True,
    )

    assert all(src.opened and src.closed for src in sources)
    assert len(set(reader_threads.values())) == len(cam_ids)
    # Ticks 1 & 2 have all 4 cams [10, 11, 12, 13]; tick 3 has C02..C04 [11, 12, 13]; tick 4 all EOF.
    assert seen_batches == [
        [10, 11, 12, 13],
        [10, 11, 12, 13],
        [11, 12, 13],
    ]
    assert res["frames_processed"] == 11
    assert res["batch_size"] == 4


def test_read_exact_frame_into_split_full_partial_and_read_fallback() -> None:
    """_read_exact_frame_into handles split readinto chunks, full frames, partial EOF, and read-only fallback."""
    from edge.ingest import _read_exact_frame_into

    height, width = 4, 6
    frame_bytes = height * width * 3
    expected = np.arange(frame_bytes, dtype=np.uint8).reshape((height, width, 3))
    raw_bytes = expected.tobytes()

    class _ReadIntoPipe:
        def __init__(self, chunks: list[bytes | None]) -> None:
            self._chunks = list(chunks)
            self._idx = 0
            self.read_called = False

        def readinto(self, buf: memoryview) -> int | None:
            if self._idx >= len(self._chunks):
                return 0
            chunk = self._chunks[self._idx]
            self._idx += 1
            if chunk is None:
                return None
            n = min(len(buf), len(chunk))
            buf[:n] = chunk[:n]
            return n

        def read(self, _n: int = -1) -> bytes:
            self.read_called = True
            return b""

    # 1. Split readinto chunks (including None transient non-blocking return)
    split_pipe = _ReadIntoPipe([raw_bytes[:11], None, raw_bytes[11:37], raw_bytes[37:]])
    arr_split, n_split = _read_exact_frame_into(split_pipe, height, width)  # type: ignore[arg-type]
    assert split_pipe.read_called is False
    assert n_split == frame_bytes
    assert arr_split is not None
    assert arr_split.shape == (height, width, 3)
    assert arr_split.dtype == np.uint8
    assert np.array_equal(arr_split, expected)

    # 2. Full exact frame in single readinto call
    full_pipe = _ReadIntoPipe([raw_bytes])
    arr_full, n_full = _read_exact_frame_into(full_pipe, height, width)  # type: ignore[arg-type]
    assert n_full == frame_bytes
    assert arr_full is not None
    assert np.array_equal(arr_full, expected)

    # 3. Partial frame on EOF and immediate EOF
    partial_pipe = _ReadIntoPipe([raw_bytes[:10]])
    arr_partial, n_partial = _read_exact_frame_into(partial_pipe, height, width)  # type: ignore[arg-type]
    assert arr_partial is None
    assert n_partial == 10

    eof_pipe = _ReadIntoPipe([])
    arr_eof, n_eof = _read_exact_frame_into(eof_pipe, height, width)  # type: ignore[arg-type]
    assert arr_eof is None
    assert n_eof == 0

    # 4. Mock reader without readinto falls back to _read_exact_frame
    read_only_ok = _FakePipe([raw_bytes[:19], raw_bytes[19:]])
    arr_fb, n_fb = _read_exact_frame_into(read_only_ok, height, width)  # type: ignore[arg-type]
    assert n_fb == frame_bytes
    assert arr_fb is not None
    assert np.array_equal(arr_fb, expected)

    read_only_partial = _FakePipe([raw_bytes[:9]])
    arr_fb_part, n_fb_part = _read_exact_frame_into(read_only_partial, height, width)  # type: ignore[arg-type]
    assert arr_fb_part is None
    assert n_fb_part == 9


def test_frame_ring_buffer_cycles_slots_and_releases_and_out_buf(monkeypatch) -> None:
    """_FrameRingBuffer cycles slots, wraps cleanly, clears references, falls back on CPU, and _read_exact_frame_into writes into out_buf."""
    import sys
    from types import ModuleType

    from edge.ingest import _FrameRingBuffer, _read_exact_frame_into

    ring = _FrameRingBuffer(slots=4, height=8, width=10, prefer_pinned=False)
    seen = [ring.next_buffer() for _ in range(4)]
    assert len({id(b) for b in seen}) == 4
    for buf in seen:
        assert buf.shape == (8, 10, 3)
        assert buf.dtype == np.uint8

    # Wraps around cleanly on call slots + 1
    assert ring.next_buffer() is seen[0]
    assert ring.next_buffer() is seen[1]

    # _read_exact_frame_into writes directly into supplied out_buf (both readinto and read-only fallback)
    frame_bytes = 8 * 10 * 3
    expected = np.arange(frame_bytes, dtype=np.uint8).reshape((8, 10, 3))
    raw_bytes = expected.tobytes()

    class _ReadIntoPipe:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._done = False

        def readinto(self, mv: memoryview) -> int:
            if self._done:
                return 0
            self._done = True
            n = min(len(mv), len(self._data))
            mv[:n] = self._data[:n]
            return n

    target_buf = ring.next_buffer()
    arr_direct, n_direct = _read_exact_frame_into(
        _ReadIntoPipe(raw_bytes), 8, 10, out_buf=target_buf  # type: ignore[arg-type]
    )
    assert n_direct == frame_bytes
    assert arr_direct is target_buf
    assert np.array_equal(target_buf, expected)

    # Read-only fallback also populates supplied out_buf in place
    target_buf_fb = ring.next_buffer()
    arr_fb, n_fb = _read_exact_frame_into(
        _FakePipe([raw_bytes[:50], raw_bytes[50:]]), 8, 10, out_buf=target_buf_fb  # type: ignore[arg-type]
    )
    assert n_fb == frame_bytes
    assert arr_fb is target_buf_fb
    assert np.array_equal(target_buf_fb, expected)

    # clear() releases references
    ring.clear()
    assert ring._buffers == []
    assert ring._tensors == []

    # prefer_pinned=True falls back gracefully to CPU when CUDA is unavailable
    fake_torch_no_cuda = ModuleType("torch")
    fake_torch_no_cuda.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch_no_cuda)
    ring_fallback = _FrameRingBuffer(slots=2, height=4, width=6, prefer_pinned=True)
    assert ring_fallback._tensors == []
    assert len(ring_fallback._buffers) == 2
    assert ring_fallback.next_buffer().shape == (4, 6, 3)
    ring_fallback.clear()

    # prefer_pinned=True uses pinned tensors when CUDA is available
    created_pins: list[tuple[tuple[int, ...], object, bool]] = []

    class _FakePinnedTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self._arr = np.zeros(shape, dtype=np.uint8)

        def numpy(self) -> np.ndarray:
            return self._arr

    def _fake_empty(shape: tuple[int, ...], *, dtype: object = None, pin_memory: bool = False) -> _FakePinnedTensor:
        created_pins.append((shape, dtype, pin_memory))
        return _FakePinnedTensor(shape)

    fake_torch_cuda = ModuleType("torch")
    fake_torch_cuda.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_torch_cuda.empty = _fake_empty  # type: ignore[attr-defined]
    fake_torch_cuda.cuda = SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch_cuda)

    ring_pinned = _FrameRingBuffer(slots=3, height=4, width=5, prefer_pinned=True)
    assert len(ring_pinned._tensors) == 3
    assert len(ring_pinned._buffers) == 3
    assert all(pin is True and shape == (4, 5, 3) for shape, _dt, pin in created_pins)
    b0 = ring_pinned.next_buffer()
    assert b0 is ring_pinned._tensors[0].numpy()
    ring_pinned.clear()
    assert ring_pinned._tensors == []
    assert ring_pinned._buffers == []


def test_ffmpeg_nvdec_rtsp_source_depth2_fifo_absorbs_burst_and_drops_oldest() -> None:
    """FFmpegNVDECRTSPSource depth-2 queue preserves 2 burst frames FIFO, drops oldest on 3rd, and clears cleanly."""
    frame1 = _make_bgr_bytes(8, 6, 11)
    frame2 = _make_bgr_bytes(8, 6, 22)
    frame3 = _make_bgr_bytes(8, 6, 33)

    src = FFmpegNVDECRTSPSource("C01", "rtsp://127.0.0.1:8554/C01", fallback_to_opencv=False)
    # 1. Push 2 frames back-to-back through _consume_ffmpeg_stdout (gated before EOF so thread stays alive or wait until consumed)
    consumed_3 = threading.Event()

    class _BurstPipe(_FakePipe):
        def read(self, n: int = -1) -> bytes:
            if self._idx == 2 and not consumed_3.is_set():
                # Pause after 2 frames so test can read FIFO [11, 22] or test 3-frame drop-oldest
                consumed_3.wait(timeout=2.0)
            return super().read(n)

    proc2 = _FakePopen(["ffmpeg"], stdout_chunks=[], returncode=0)
    proc2.stdout = _BurstPipe([frame1, frame2], block_on_empty=True)  # type: ignore[assignment]
    # Use _consume_ffmpeg_stdout directly in a thread to control exact burst arrival
    t = threading.Thread(
        target=src._consume_ffmpeg_stdout,
        args=(proc2,),
        kwargs={"width": 8, "height": 6, "fps": 30.0},
        daemon=True,
    )
    t.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with src._lock:
                if len(src._frame_queue) == 2:
                    break
            time.sleep(0.005)
        assert len(src._frame_queue) == 2

        pkt1 = src.read()
        pkt2 = src.read()
        assert pkt1 is not None and int(pkt1.image_bgr[0, 0, 0]) == 11
        assert pkt2 is not None and int(pkt2.image_bgr[0, 0, 0]) == 22
        assert src.read() is None
    finally:
        consumed_3.set()
        src._stop_event.set()
        proc2.stdout.close()
        t.join(timeout=2.0)

    # 2. Push 3 frames before any read(): drops oldest (11), yields 22 then 33
    src._stop_event.clear()
    src._clear_latest_frame()
    proc3 = _FakePopen(["ffmpeg"], stdout_chunks=[frame1, frame2, frame3], block_stdout_on_empty=True)
    t3 = threading.Thread(
        target=src._consume_ffmpeg_stdout,
        args=(proc3,),
        kwargs={"width": 8, "height": 6, "fps": 30.0},
        daemon=True,
    )
    t3.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with src._lock:
                if src._frame_seq >= 3 and len(src._frame_queue) == 2:
                    break
            time.sleep(0.005)
        with src._lock:
            assert src._frame_seq >= 3
            assert len(src._frame_queue) == 2

        p_a = src.read()
        p_b = src.read()
        assert p_a is not None and int(p_a.image_bgr[0, 0, 0]) == 22
        assert p_b is not None and int(p_b.image_bgr[0, 0, 0]) == 33
        assert src.read() is None
    finally:
        src._stop_event.set()
        proc3.stdout.close()
        t3.join(timeout=2.0)

    # 3. _clear_latest_frame() empties the queue
    with src._lock:
        src._frame_queue.append(
            FramePacket(cam_id="C01", frame_id=99, ts_ms=100, fps=30.0, image_bgr=np.zeros((6, 8, 3), dtype=np.uint8))
        )
    src._clear_latest_frame()
    assert src.read() is None


def test_bench_soak_scrape_uses_connection_close_and_retries_transient_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """_run_soak_async sends Connection: close and recovers via 1-retry on RemoteProtocolError / ReadError."""
    import asyncio

    import httpx

    from eval import bench_edge

    cfg_dir = tmp_path / "edge_cfg"
    cfg_dir.mkdir()
    edge_cfg = cfg_dir / "edge.yaml"
    edge_cfg.write_text(
        yaml.safe_dump(
            {
                "nats": {"url": "nats://127.0.0.1:4222"},
                "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://127.0.0.1:8554/C01"}],
            }
        ),
        encoding="utf-8",
    )

    seen_client_headers: list[tuple[str, dict[str, str]]] = []
    edge_metrics_calls = 0
    health_calls = 0

    class _FakeAsyncClient:
        def __init__(self, *, base_url: str, headers: dict[str, str] | None = None, **_kwargs) -> None:
            self.base_url = str(base_url)
            seen_client_headers.append((self.base_url, dict(headers or {})))

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_args) -> None:
            return None

        async def get(self, path: str) -> httpx.Response:
            nonlocal edge_metrics_calls, health_calls
            req = httpx.Request("GET", f"{self.base_url}{path}")
            if "19101" in self.base_url and path == "/metrics":
                edge_metrics_calls += 1
                if edge_metrics_calls == 1:
                    raise httpx.RemoteProtocolError(
                        "Server disconnected without sending a response.", request=req
                    )
                return httpx.Response(
                    200,
                    text='edge_fps{cam_id="C01"} 30.0\npayload_bytes_total 1024\n',
                    request=req,
                )
            if path == "/health":
                health_calls += 1
                # Call 1 is startup /health check; Call 2 is sample 1; Call 3 is sample 1 retry (ok);
                # Call 4 is sample 2 -> inject ReadError -> Call 5 is sample 2 retry (ok).
                if health_calls == 4:
                    raise httpx.ReadError("Connection reset by peer", request=req)
                return httpx.Response(
                    200,
                    json={"status": "ok", "gallery_size": 2, "active_global_tracks": 1},
                    request=req,
                )
            if path == "/metrics":
                return httpx.Response(
                    200,
                    text=(
                        'mtmc_keyframe_process_duration_seconds_bucket{le="0.01"} 5\n'
                        'mtmc_keyframe_process_duration_seconds_bucket{le="+Inf"} 5\n'
                        "central_rss_mb 120.0\nactive_global_tracks 1\n"
                    ),
                    request=req,
                )
            raise AssertionError(f"Unexpected GET {self.base_url}{path}")

    class _FakeEdgeWorker:
        def __init__(self) -> None:
            self.metrics_port = 19101

        @classmethod
        def from_config(cls, _path: Path, **_kwargs) -> _FakeEdgeWorker:
            return cls()

        async def run(self, stop_event: asyncio.Event) -> None:
            await stop_event.wait()

        async def stop(self) -> None:
            return None

    import edge.main as edge_main

    monkeypatch.setattr(edge_main, "EdgeWorker", _FakeEdgeWorker)
    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(bench_edge, "_probe_rtsp_ready", lambda _url: True)
    monkeypatch.setattr(bench_edge, "_safe_read_gpu_vram_mb", lambda: 1800.0)

    out_file = tmp_path / "soak_retry.json"
    res = asyncio.run(
        bench_edge._run_soak_async(
            edge_config=edge_cfg,
            duration_sec=0.12,
            sample_interval_sec=0.05,
            warmup_sec=0.0,
            central_url="http://127.0.0.1:8000",
            edge_metrics_url=None,
            nats_url_override=None,
            qdrant_url_override=None,
            rtsp_base_override=None,
            spawn_streams=False,
            results_dir=tmp_path / "res",
            out_path=out_file,
            logger=bench_edge.get_logger("eval.bench_edge", stream=io.StringIO()),
        )
    )

    assert len(res["samples"]) >= 2
    assert edge_metrics_calls >= 4
    assert health_calls >= 5
    assert len(seen_client_headers) == 2
    for _url, hdrs in seen_client_headers:
        assert {k.lower(): v.lower() for k, v in hdrs.items()}.get("connection") == "close"
    assert hasattr(bench_edge, "_scrape_soak_sample")


def test_redact_rtsp_malformed_port_and_rtsps() -> None:
    """_redact_rtsp_url handles malformed ports without raising and _redact_text scrubs rtsps:// credentials."""
    from edge.ingest import _redact_rtsp_url, _redact_text

    malformed = "rtsp://user:secret@host:bad/stream"
    redacted = _redact_rtsp_url(malformed)
    assert "secret" not in redacted
    assert "user" not in redacted
    assert "host:bad/stream" in redacted

    msg = "failed opening rtsps://admin:topsecret@cam.local:322/h264"
    scrubbed = _redact_text(msg)
    assert "topsecret" not in scrubbed
    assert "admin" not in scrubbed
    assert "rtsps://***@cam.local:322/h264" in scrubbed


def test_read_exact_frame_into_validation_and_blocking_io_recovery(monkeypatch) -> None:
    """_read_exact_frame_into validates geometry/flags, handles BlockingIOError(characters_written), and bounds stalls."""
    import errno

    from edge.ingest import _read_exact_frame, _read_exact_frame_into

    monkeypatch.setattr(edge_ingest.time, "sleep", lambda _s: None)

    valid_pipe = _FakePipe([b"\x01" * 12])
    with pytest.raises(ValueError):
        _read_exact_frame_into(valid_pipe, 0, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _read_exact_frame_into(valid_pipe, 2, 0)  # type: ignore[arg-type]

    non_contig = np.zeros((2, 4, 3), dtype=np.uint8)[:, ::2, :]
    assert not non_contig.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        _read_exact_frame_into(valid_pipe, 2, 2, out_buf=non_contig)  # type: ignore[arg-type]

    read_only_buf = np.zeros((2, 2, 3), dtype=np.uint8)
    read_only_buf.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        _read_exact_frame_into(valid_pipe, 2, 2, out_buf=read_only_buf)  # type: ignore[arg-type]

    # Transient BlockingIOError with characters_written=4 followed by None then remaining 8 bytes
    payload = bytes(range(12))

    class _TransientReadIntoPipe:
        def __init__(self) -> None:
            self.step = 0

        def readinto(self, mv: memoryview) -> int | None:
            self.step += 1
            if self.step == 1:
                mv[:4] = payload[:4]
                raise BlockingIOError(errno.EAGAIN, "partial", 4)
            if self.step == 2:
                return None
            if self.step == 3:
                assert len(mv) == 8
                mv[:8] = payload[4:]
                return 8
            return 0

    arr, n_read = _read_exact_frame_into(_TransientReadIntoPipe(), 2, 2)  # type: ignore[arg-type]
    assert n_read == 12
    assert arr is not None
    assert arr.tobytes() == payload

    # Transient BlockingIOError / None in _read_exact_frame fallback
    class _TransientReadPipe:
        def __init__(self) -> None:
            self.step = 0

        def read(self, _n: int = -1) -> bytes | None:
            self.step += 1
            if self.step == 1:
                raise BlockingIOError(errno.EAGAIN, "try again")
            if self.step == 2:
                return None  # type: ignore[return-value]
            if self.step == 3:
                return payload
            return b""

    raw = _read_exact_frame(_TransientReadPipe(), 12)  # type: ignore[arg-type]
    assert raw == payload

    # Unbounded consecutive empty stalls must not hang forever
    class _InfiniteEmptyReadIntoPipe:
        def readinto(self, _mv: memoryview) -> int | None:
            raise BlockingIOError(errno.EAGAIN, "stalled")

    with pytest.raises((TimeoutError, OSError)):
        _read_exact_frame_into(_InfiniteEmptyReadIntoPipe(), 2, 2)  # type: ignore[arg-type]


def test_ffmpeg_nvdec_rtsp_source_defaults_ring_buffer_8_slots(monkeypatch) -> None:
    """FFmpegNVDECRTSPSource allocates _FrameRingBuffer with slots=8."""
    seen_slots: list[int] = []
    orig_ring = edge_ingest._FrameRingBuffer

    def _spy_ring(*args, **kwargs):
        slots = kwargs.get("slots", args[0] if args else None)
        seen_slots.append(int(slots))
        return orig_ring(*args, **kwargs)

    monkeypatch.setattr(edge_ingest, "_FrameRingBuffer", _spy_ring)
    src = FFmpegNVDECRTSPSource("C01", "rtsp://127.0.0.1:8554/C01", fallback_to_opencv=False)
    proc = _FakePopen(["ffmpeg"], stdout_chunks=[_make_bgr_bytes(8, 6, 7)])
    src._consume_ffmpeg_stdout(proc, width=8, height=6, fps=30.0)  # type: ignore[arg-type]
    assert seen_slots == [8]


def test_bench_soak_fails_fast_when_stream_proc_dies_mid_soak(tmp_path: Path, monkeypatch) -> None:
    """_run_soak_async detects premature stream_proc.poll() is not None mid-soak and fails fast."""
    import asyncio

    import httpx

    from eval import bench_edge

    cfg_dir = tmp_path / "edge_cfg"
    cfg_dir.mkdir()
    edge_cfg = cfg_dir / "edge.yaml"
    edge_cfg.write_text(
        yaml.safe_dump(
            {
                "nats": {"url": "nats://127.0.0.1:4222"},
                "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://127.0.0.1:8554/C01"}],
            }
        ),
        encoding="utf-8",
    )

    class _FakeAsyncClient:
        def __init__(self, *, base_url: str, **_kwargs) -> None:
            self.base_url = str(base_url)

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_args) -> None:
            return None

        async def get(self, path: str) -> httpx.Response:
            req = httpx.Request("GET", f"{self.base_url}{path}")
            if "19101" in self.base_url and path == "/metrics":
                return httpx.Response(200, text='edge_fps{cam_id="C01"} 30.0\npayload_bytes_total 10\n', request=req)
            if path == "/health":
                return httpx.Response(200, json={"status": "ok", "gallery_size": 1, "active_global_tracks": 1}, request=req)
            if path == "/metrics":
                return httpx.Response(200, text="central_rss_mb 100.0\nactive_global_tracks 1\n", request=req)
            raise AssertionError(path)

    class _FakeEdgeWorker:
        def __init__(self) -> None:
            self.metrics_port = 19101

        @classmethod
        def from_config(cls, _path: Path, **_kwargs) -> _FakeEdgeWorker:
            return cls()

        async def run(self, stop_event: asyncio.Event) -> None:
            await stop_event.wait()

        async def stop(self) -> None:
            return None

    class _DyingStreamProc:
        def __init__(self) -> None:
            self.pid = 999999
            self.returncode = 1
            self._polls = 0

        def poll(self) -> int | None:
            self._polls += 1
            # Alive during _wait_for_rtsp_streams, dies on 1st mid-soak check
            return None if self._polls <= 1 else 1

    import edge.main as edge_main

    probe_calls = 0

    def _fake_probe(_url: str) -> bool:
        nonlocal probe_calls
        probe_calls += 1
        # False initially so _spawn_stream_demo runs, True on _wait_for_rtsp_streams check
        return probe_calls > 1

    monkeypatch.setattr(edge_main, "EdgeWorker", _FakeEdgeWorker)
    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(bench_edge, "_probe_rtsp_ready", _fake_probe)
    monkeypatch.setattr(bench_edge, "_spawn_stream_demo", lambda *_a, **_kw: _DyingStreamProc())
    monkeypatch.setattr(bench_edge, "_stop_process_group", lambda _p: None)
    monkeypatch.setattr(bench_edge, "_safe_read_gpu_vram_mb", lambda: 1500.0)

    with pytest.raises(RuntimeError, match="stream_demo.sh"):
        asyncio.run(
            bench_edge._run_soak_async(
                edge_config=edge_cfg,
                duration_sec=5.0,
                sample_interval_sec=0.05,
                warmup_sec=0.0,
                central_url="http://127.0.0.1:8000",
                edge_metrics_url=None,
                nats_url_override=None,
                qdrant_url_override=None,
                rtsp_base_override=None,
                spawn_streams=True,
                results_dir=tmp_path / "res",
                out_path=tmp_path / "out.json",
                logger=bench_edge.get_logger("eval.bench_edge", stream=io.StringIO()),
            )
        )




