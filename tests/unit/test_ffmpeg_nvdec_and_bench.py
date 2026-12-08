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
