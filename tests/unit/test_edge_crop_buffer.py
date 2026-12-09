"""Unit tests for EdgeCropBuffer, EdgeCropServer, and EdgeWorker lazy crop HTTP wiring."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
import yaml

import edge.main as edge_main
from edge.crop_buffer import EdgeCropBuffer, EdgeCropServer
from edge.detectors.base import BaseDetector, empty_detection
from edge.main import EdgeWorker, _parse_args, _run_cli
from tracking.sct.improved_tracker import ImprovedSCTTracker
from tracking.types import Detection, FramePacket


def _make_patterned_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a deterministic BGR frame with high-frequency stripes for crop/blur checks."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # High-contrast vertical + horizontal checkerboard stripes in central ROI
    yy, xx = np.indices((height, width))
    checker = ((xx // 8 + yy // 8) % 2) == 0
    frame[checker] = (230, 180, 40)
    frame[~checker] = (25, 45, 200)
    return np.ascontiguousarray(frame)


def _patch_fake_nats(monkeypatch: pytest.MonkeyPatch, published: list[tuple[str, bytes]] | None = None) -> None:
    class _FakeJS:
        async def stream_info(self, name: str) -> SimpleNamespace:
            return SimpleNamespace(config=SimpleNamespace(name=name))

        async def publish(self, subject: str, payload: bytes) -> SimpleNamespace:
            if published is not None:
                published.append((subject, payload))
            return SimpleNamespace(seq=len(published) if published is not None else 1)

    class _FakeNC:
        is_connected = True

        def jetstream(self) -> _FakeJS:
            return _FakeJS()

        async def close(self) -> None:
            return None

    async def _fake_connect(**_kwargs: Any) -> _FakeNC:
        return _FakeNC()

    monkeypatch.setattr("edge.publisher.nats.connect", _fake_connect)


def test_edge_crop_buffer_lazy_jpeg_resize_and_no_imencode_on_put(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """put() stores resized BGR crop with zero cv2.imencode calls; get_jpeg() encodes lazily."""
    imencode_calls = 0
    orig_imencode = cv2.imencode

    def _spy_imencode(ext: str, img: np.ndarray, params: Any = None) -> tuple[bool, np.ndarray]:
        nonlocal imencode_calls
        imencode_calls += 1
        if params is None:
            return orig_imencode(ext, img)
        return orig_imencode(ext, img, params)

    monkeypatch.setattr(cv2, "imencode", _spy_imencode)

    buf = EdgeCropBuffer(max_items=512, ttl_ms=30_000, cache_hz=2.0, max_crop_dim=384)
    large_frame = _make_patterned_frame(width=1280, height=960)

    # Large crop (800x400) -> resized so max dimension == 384 while preserving aspect ratio (384x192)
    stored = buf.put(
        "C01",
        7,
        frame_id=10,
        ts_ms=1000,
        frame_bgr=large_frame,
        bbox_xywh=(100.0, 100.0, 800.0, 400.0),
    )
    assert stored is True
    assert imencode_calls == 0
    assert len(buf) == 1

    # Inspect stored BGR entry directly: must be scaled down <= 384 without JPEG encoding
    entry = buf._entries[("C01", 7, 10)]
    assert entry.crop_bgr.dtype == np.uint8
    assert max(entry.crop_bgr.shape[:2]) == 384
    assert entry.crop_bgr.shape[:2] == (192, 384)

    # Small crop via bbox_xyxy stays unscaled
    stored_small = buf.put(
        "C02",
        3,
        frame_id=12,
        ts_ms=1000,
        frame_bgr=large_frame,
        bbox_xyxy=(10.0, 20.0, 90.0, 80.0),
    )
    assert stored_small is True
    assert imencode_calls == 0
    assert buf._entries[("C02", 3, 12)].crop_bgr.shape[:2] == (60, 80)

    # Lazy JPEG encode on read (both explicit frame_id and "latest")
    res_latest = buf.get_jpeg("C01", 7, "latest", now_ms=1500)
    assert res_latest is not None
    jpeg_bytes, resolved_fid = res_latest
    assert resolved_fid == 10
    assert jpeg_bytes[:2] == b"\xff\xd8"
    assert imencode_calls == 1

    decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[:2] == (192, 384)

    res_exact = buf.get_jpeg("C01", 7, 10, now_ms=1500)
    assert res_exact is not None
    assert res_exact[1] == 10
    assert imencode_calls == 2

    assert buf.get_jpeg("C01", 7, 999, now_ms=1500) is None
    assert buf.get_jpeg("C99", 7, "latest", now_ms=1500) is None


def test_edge_crop_buffer_cache_hz_throttling_and_force_keyframe() -> None:
    """cache_hz=2.0 skips overwrites within <500ms unless first seen or force=True."""
    buf = EdgeCropBuffer(cache_hz=2.0, ttl_ms=30_000)
    frame = _make_patterned_frame(320, 240)
    bbox = (20.0, 20.0, 80.0, 80.0)

    assert buf.put("C01", 1, frame_id=1, ts_ms=1000, frame_bgr=frame, bbox_xywh=bbox) is True
    assert buf.put("C01", 1, frame_id=2, ts_ms=1200, frame_bgr=frame, bbox_xywh=bbox) is False
    assert buf.put("C01", 1, frame_id=3, ts_ms=1499, frame_bgr=frame, bbox_xywh=bbox) is False

    # Keyframe force=True bypasses rate limit
    assert (
        buf.put("C01", 1, frame_id=4, ts_ms=1499, frame_bgr=frame, bbox_xywh=bbox, force=True)
        is True
    )
    res_kf = buf.get_jpeg("C01", 1, "latest", now_ms=1500)
    assert res_kf is not None and res_kf[1] == 4

    # Regular update >= 500ms after forced frame succeeds
    assert buf.put("C01", 1, frame_id=5, ts_ms=1999, frame_bgr=frame, bbox_xywh=bbox) is True
    res_after = buf.get_jpeg("C01", 1, "latest", now_ms=2000)
    assert res_after is not None and res_after[1] == 5


def test_edge_crop_buffer_capacity_eviction_ttl_and_redaction() -> None:
    """Buffer enforces max_items FIFO/LRU cap, TTL expiry > ttl_ms, and privacy blur."""
    buf = EdgeCropBuffer(max_items=3, ttl_ms=30_000, cache_hz=10.0)
    frame = _make_patterned_frame(320, 240)

    assert buf.put("C01", 1, 1, 1000, frame, (10, 10, 80, 80)) is True
    assert buf.put("C01", 2, 1, 1000, frame, (20, 20, 80, 80)) is True
    assert buf.put("C01", 3, 1, 1000, frame, (30, 30, 80, 80)) is True
    assert len(buf) == 3

    # Touch track 1 so track 2 becomes LRU oldest
    assert buf.get_jpeg("C01", 1, "latest", now_ms=1200) is not None
    assert buf.put("C01", 4, 1, 1200, frame, (40, 40, 80, 80)) is True
    assert len(buf) == 3
    assert buf.get_jpeg("C01", 2, "latest", now_ms=1200) is None
    assert buf.get_jpeg("C01", 1, "latest", now_ms=1200) is not None
    assert buf.get_jpeg("C01", 4, "latest", now_ms=1200) is not None

    # Default max_items check
    default_buf = EdgeCropBuffer()
    assert default_buf._max_items == 512
    assert default_buf._ttl_ms == 30_000
    assert default_buf._cache_hz == 2.0
    assert default_buf._max_crop_dim == 384

    # TTL boundary: <= ttl_ms valid, > ttl_ms expired
    assert buf.get_jpeg("C01", 4, "latest", now_ms=31_200) is not None
    assert buf.get_jpeg("C01", 4, "latest", now_ms=31_201) is None
    assert buf.count(now_ms=31_201) == 0

    # Privacy blur (redact=True) produces valid JPEG with reduced high-frequency contrast
    redact_buf = EdgeCropBuffer(redact_faces=False)
    assert redact_buf.put("C01", 9, 1, 1000, frame, (16, 16, 128, 128)) is True
    plain_pair = redact_buf.get_jpeg("C01", 9, "latest", now_ms=1000, redact=False)
    blur_pair = redact_buf.get_jpeg("C01", 9, "latest", now_ms=1000, redact=True)
    assert plain_pair is not None and blur_pair is not None
    assert plain_pair[0] != blur_pair[0]

    plain_img = cv2.imdecode(np.frombuffer(plain_pair[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    blur_img = cv2.imdecode(np.frombuffer(blur_pair[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert plain_img is not None and blur_img is not None
    assert blur_img.shape == plain_img.shape
    # Blurred image has strictly lower pixel-to-pixel gradient energy than sharp checkerboard
    plain_grad = float(np.abs(np.diff(plain_img.astype(np.float32), axis=1)).mean())
    blur_grad = float(np.abs(np.diff(blur_img.astype(np.float32), axis=1)).mean())
    assert blur_grad < plain_grad * 0.5


def test_edge_crop_buffer_rejects_invalid_bboxes_and_handles_concurrency() -> None:
    """Invalid bboxes/empty frames return False cleanly; concurrent put/get is thread-safe."""
    buf = EdgeCropBuffer(max_items=64, cache_hz=1000.0)
    frame = _make_patterned_frame(160, 120)

    # Non-positive / NaN / Inf / bool / out-of-bounds / empty frame
    assert buf.put("C01", 1, 1, 1000, frame, (10.0, 10.0, 0.0, 20.0)) is False
    assert buf.put("C01", 1, 1, 1000, frame, (10.0, 10.0, 20.0, -5.0)) is False
    assert buf.put("C01", 1, 1, 1000, frame, bbox_xyxy=(20.0, 20.0, 20.0, 40.0)) is False
    assert buf.put("C01", 1, 1, 1000, frame, (float("nan"), 10.0, 20.0, 20.0)) is False
    assert buf.put("C01", 1, 1, 1000, frame, (10.0, float("inf"), 20.0, 20.0)) is False
    assert buf.put("C01", 1, 1, 1000, frame, (True, 10.0, 20.0, 20.0)) is False  # type: ignore[arg-type]
    assert buf.put("C01", 1, 1, 1000, frame, (-50.0, -50.0, 20.0, 20.0)) is False
    assert buf.put("C01", 1, 1, 1000, frame, (500.0, 500.0, 20.0, 20.0)) is False
    assert buf.put("C01", 1, 1, 1000, np.zeros((0, 0, 3), dtype=np.uint8), (0.0, 0.0, 10.0, 10.0)) is False
    assert len(buf) == 0

    def _writer(tid: int) -> None:
        for step in range(40):
            buf.put("C01", tid, step + 1, 1000 + step * 5, frame, (10.0, 10.0, 40.0, 40.0))

    def _reader(tid: int) -> None:
        for _ in range(40):
            buf.get_jpeg("C01", tid, "latest", now_ms=1500)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_writer, i) for i in range(1, 4)] + [
            pool.submit(_reader, i) for i in range(1, 4)
        ]
        for fut in futs:
            fut.result()
    assert len(buf) <= 64


def test_edge_crop_server_http_routes_auth_methods_and_security() -> None:
    """EdgeCropServer serves /health and /edge/crops over asyncio HTTP/1.1 with auth & guards."""

    async def _run() -> None:
        now_ms = time.time_ns() // 1_000_000
        buf = EdgeCropBuffer(max_items=16, ttl_ms=30_000, cache_hz=10.0)
        frame = _make_patterned_frame(320, 240)
        assert buf.put("C01", 42, 105, now_ms, frame, (20.0, 20.0, 100.0, 100.0)) is True
        assert buf.put("C01", 42, 110, now_ms + 200, frame, (30.0, 20.0, 100.0, 100.0)) is True
        # Expired entry
        assert buf.put("C01", 99, 1, now_ms - 40_000, frame, (10.0, 10.0, 50.0, 50.0)) is True

        server = EdgeCropServer(buf, host="127.0.0.1", port=0, auth_token="edge-secret-token")
        await server.start()
        try:
            assert server.bound_port is not None and server.bound_port > 0
            base_url = f"http://127.0.0.1:{server.bound_port}"

            async with httpx.AsyncClient(base_url=base_url, timeout=3.0) as client:
                # 1. Health endpoint
                r_health = await client.get("/health")
                assert r_health.status_code == 200
                assert r_health.headers["content-type"].startswith("application/json")
                health_json = r_health.json()
                assert health_json["status"] == "ok"
                assert health_json["buffered_crops"] >= 2

                # 2. Auth missing / wrong -> 401
                r_no_tok = await client.get("/edge/crops/C01/42/latest")
                assert r_no_tok.status_code == 401
                r_bad_tok = await client.get(
                    "/edge/crops/C01/42/latest", headers={"X-Edge-Crop-Token": "wrong"}
                )
                assert r_bad_tok.status_code == 401

                # 3. Valid auth -> latest and exact frame_id
                headers = {"X-Edge-Crop-Token": "edge-secret-token"}
                r_latest = await client.get("/edge/crops/C01/42/latest?foo=bar", headers=headers)
                assert r_latest.status_code == 200
                assert r_latest.headers["content-type"] == "image/jpeg"
                assert r_latest.headers["cache-control"] == "no-store"
                assert r_latest.headers["x-edge-frame-id"] == "110"
                assert r_latest.content[:2] == b"\xff\xd8"

                r_exact = await client.get("/edge/crops/C01/42/105?redact=true", headers=headers)
                assert r_exact.status_code == 200
                assert r_exact.headers["content-type"] == "image/jpeg"
                assert r_exact.headers["x-edge-frame-id"] == "105"
                assert r_exact.content[:2] == b"\xff\xd8"
                assert r_exact.content != r_latest.content

                # 4. Missing / expired / invalid track or frame -> 404; invalid redact -> 400
                assert (await client.get("/edge/crops/C01/99/latest", headers=headers)).status_code == 404
                assert (await client.get("/edge/crops/C01/42/999", headers=headers)).status_code == 404
                assert (await client.get("/edge/crops/C01/notanint/latest", headers=headers)).status_code == 404
                assert (await client.get("/edge/crops/C01/42/latest?redact=maybe", headers=headers)).status_code == 400

                # 5. Non-GET method -> 405 with Allow: GET
                r_post = await client.post("/edge/crops/C01/42/latest", headers=headers)
                assert r_post.status_code == 405
                assert r_post.headers["allow"] == "GET"

                # 6. Path traversal & unexpected segments -> 400/404
                r_trav = await client.get("/edge/crops/C01/%2e%2e/latest", headers=headers)
                assert r_trav.status_code in (400, 404)
                r_extra = await client.get("/edge/crops/C01/42/latest/extra", headers=headers)
                assert r_extra.status_code == 404
        finally:
            await server.stop()

        assert server.bound_port is None

    asyncio.run(_run())


@pytest.mark.parametrize("tracker_backend", ["python", "rust"])
def test_edge_worker_crop_server_integration_and_zero_nats_image_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tracker_backend: str,
) -> None:
    """EdgeWorker with crop_http_port=0 serves crops via HTTP for Python and Rust SCT without publishing images to NATS."""
    published: list[tuple[str, bytes]] = []
    _patch_fake_nats(monkeypatch, published=published)
    monkeypatch.setattr(edge_main, "read_process_vram_mb", lambda: 120.0)

    class _FixedDet(BaseDetector):
        def warmup(self) -> None:
            return None

        def predict_batch(self, frames: list[np.ndarray]) -> list[Detection]:
            return [
                Detection(
                    xyxy=np.array([[40.0, 50.0, 160.0, 170.0]], dtype=np.float32),
                    conf=np.array([0.92], dtype=np.float32),
                    cls_id=np.array([2], dtype=np.int32),
                )
                for _ in frames
            ]

    frame_img = _make_patterned_frame(320, 240)

    class _SeqSource:
        def __init__(self, cam_id: str) -> None:
            self.cam_id = cam_id
            self._idx = 0

        def open(self) -> None:
            return None

        def read(self) -> FramePacket | None:
            self._idx += 1
            return FramePacket(
                cam_id=self.cam_id,
                frame_id=self._idx,
                ts_ms=self._idx * 33,
                fps=30.0,
                image_bgr=frame_img,
            )

        def close(self) -> None:
            return None

    async def _run() -> None:
        # Default crop_http_port=None keeps server off
        w_off = EdgeWorker(
            cameras=[{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}],
            detector=_FixedDet(),
            tracker_factory=lambda fps: ImprovedSCTTracker(
                frame_rate=fps,
                minimum_consecutive_frames=1,
                backend=tracker_backend,  # type: ignore[arg-type]
            ),
            source_factory=lambda cid, _u, _t, _l: _SeqSource(cid),  # type: ignore[arg-type]
            metrics_port=None,
            tracker_backend=tracker_backend,
        )
        assert w_off.crop_server_port is None
        assert w_off._crop_server is None
        assert w_off._crop_buffer is None

        worker = EdgeWorker(
            cameras=[{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}],
            detector=_FixedDet(),
            tracker_factory=lambda fps: ImprovedSCTTracker(
                frame_rate=fps,
                minimum_consecutive_frames=1,
                backend=tracker_backend,  # type: ignore[arg-type]
            ),
            source_factory=lambda cid, _u, _t, _l: _SeqSource(cid),  # type: ignore[arg-type]
            metrics_port=None,
            crop_http_host="127.0.0.1",
            crop_http_port=0,
            crop_ttl_ms=30_000,
            crop_redact_faces=False,
            tracker_backend=tracker_backend,
        )
        await worker.start()
        try:
            port = worker.crop_server_port
            assert port is not None and port > 0

            # Run two batches synchronously via _process_batch_sync + stage + flush
            src = worker._sources["C01"]
            pkt1 = src.read()
            pkt2 = src.read()
            assert pkt1 is not None and pkt2 is not None
            out1 = worker._process_batch_sync([pkt1])
            worker._stage_batch_outputs(out1, {"C01": 30.0})
            await worker._publisher.flush_updates()
            out2 = worker._process_batch_sync([pkt2])
            worker._stage_batch_outputs(out2, {"C01": 30.0})
            await worker._publisher.flush_updates()

            local_id = out1[0][2][0].local_id
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=3.0) as client:
                r_crop = await client.get(f"/edge/crops/C01/{local_id}/latest")
                assert r_crop.status_code == 200
                assert r_crop.headers["content-type"] == "image/jpeg"
                assert r_crop.content[:2] == b"\xff\xd8"

                r_exact = await client.get(f"/edge/crops/C01/{local_id}/{pkt1.frame_id}")
                assert r_exact.status_code == 200
                assert r_exact.content[:2] == b"\xff\xd8"

            # Zero raw image bytes published to NATS
            assert len(published) >= 2
            for _subj, payload in published:
                assert b"\xff\xd8" not in payload
                parsed = json.loads(payload.decode("utf-8"))
                assert "image" not in parsed
                assert "crop" not in parsed
        finally:
            await worker.stop()

        assert worker._crop_server is not None
        assert worker._crop_server.bound_port is None

    asyncio.run(_run())


def test_edge_worker_yaml_config_and_cli_crop_and_tracker_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YAML worker.crop_* / worker.tracker_backend and CLI flags wire through create_tracker and EdgeWorker."""
    cfg = {
        "edge_node_id": "edge-m6-test",
        "nats": {"url": "nats://localhost:4222", "stream_name": "MTMC", "subject_prefix": "mtmc"},
        "worker": {
            "target_fps": 30.0,
            "metrics_port": None,
            "crop_http_host": "127.0.0.1",
            "crop_http_port": 0,
            "crop_ttl_ms": 15000,
            "crop_redact_faces": True,
            "tracker_backend": "rust",
        },
        "detector": {"type": "color_box"},
        "tracker": {"type": "improved", "minimum_consecutive_frames": 2},
        "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}],
    }
    cfg_path = tmp_path / "edge_m6.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    worker = EdgeWorker.from_config(cfg_path)
    assert worker._crop_http_host == "127.0.0.1"
    assert worker._crop_http_port == 0
    assert worker._crop_buffer is not None
    assert worker._crop_buffer._ttl_ms == 15000
    assert worker._crop_buffer._redact_faces is True
    assert worker._tracker_backend == "rust"
    assert isinstance(worker._trackers["C01"], ImprovedSCTTracker)
    assert worker._trackers["C01"].backend == "rust"

    # CLI args parsing + override
    parsed = _parse_args(
        [
            "--config",
            str(cfg_path),
            "--crop-http-port",
            "9199",
            "--crop-http-host",
            "0.0.0.0",
            "--tracker-backend",
            "python",
        ]
    )
    assert parsed.crop_http_port == 9199
    assert parsed.crop_http_host == "0.0.0.0"
    assert parsed.tracker_backend == "python"

    captured: dict[str, EdgeWorker] = {}

    async def _spy_run(self: EdgeWorker, stop_event: Any = None) -> None:
        captured["worker"] = self

    monkeypatch.setattr(EdgeWorker, "run", _spy_run)
    asyncio.run(_run_cli(parsed))
    w_cli = captured["worker"]
    assert w_cli._crop_http_port == 9199
    assert w_cli._crop_http_host == "0.0.0.0"
    assert w_cli._tracker_backend == "python"
    assert w_cli._trackers["C01"].backend == "python"

    # --crop-http-port -1 disables crop server even if YAML enabled it
    asyncio.run(_run_cli(_parse_args(["--config", str(cfg_path), "--crop-http-port", "-1"])))
    assert captured["worker"]._crop_http_port is None
    assert captured["worker"]._crop_server is None

    with pytest.raises(SystemExit):
        _parse_args(["--crop-http-port", "-2"])

    # Fail-closed: bytetrack + tracker_backend="rust" raises ValueError
    with pytest.raises(ValueError, match="bytetrack"):
        EdgeWorker(
            cameras=[{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}],
            detector=_NoopDet(),
            metrics_port=None,
            tracker_backend="rust",
        )


class _NoopDet(BaseDetector):
    def warmup(self) -> None:
        return None

    def predict_batch(self, frames: list[np.ndarray]) -> list[Detection]:
        return [empty_detection() for _ in frames]


def test_edge_crop_server_slow_and_oversized_header_guards_and_keyframe_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EdgeCropServer rejects slow/oversized headers cleanly; keyframes force-update crop buffer."""
    _patch_fake_nats(monkeypatch)
    monkeypatch.setattr(edge_main, "read_process_vram_mb", lambda: 100.0)

    async def _run_socket_guards() -> None:
        buf = EdgeCropBuffer(max_items=8, ttl_ms=30_000, cache_hz=0.1)
        server = EdgeCropServer(
            buf,
            host="127.0.0.1",
            port=0,
            request_timeout_sec=0.05,
            max_header_bytes=512,
        )
        await server.start()
        try:
            port = server.bound_port
            assert port is not None

            # Slow client timeout -> 408
            r1, w1 = await asyncio.open_connection("127.0.0.1", port)
            w1.write(b"GET /health HTTP/1.1\r\n")
            await w1.drain()
            raw_timeout = await r1.read(4096)
            assert b"408 Request Timeout" in raw_timeout
            w1.close()
            await w1.wait_closed()

            # Oversized header -> 431
            r2, w2 = await asyncio.open_connection("127.0.0.1", port)
            w2.write(b"GET /health HTTP/1.1\r\nX-Big: " + (b"a" * 1024) + b"\r\n\r\n")
            await w2.drain()
            raw_431 = await r2.read(4096)
            assert b"431 Request Header Fields Too Large" in raw_431
            w2.close()
            await w2.wait_closed()
        finally:
            await server.stop()

    asyncio.run(_run_socket_guards())

    # Keyframe force=True bypasses slow cache_hz inside EdgeWorker._process_batch_sync
    from tracking.reid.embedder import BaseReIDEmbedder
    from tracking.reid.quality_gate import KeyframeCandidate, LazyQualityGate
    from tracking.types import TrackState

    class _FakeReID(BaseReIDEmbedder):
        @property
        def embedding_dim(self) -> int:
            return 512

        @property
        def input_size_hw(self) -> tuple[int, int]:
            return (256, 256)

        def warmup(self) -> None:
            return None

        def extract_batch(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
            vecs = np.ones((len(crops_bgr), 512), dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs

    emit_kf = False

    class _ToggleGate(LazyQualityGate):
        def evaluate(self, tracks: Any, *, frame_id: int, ts_ms: int, frame_wh: Any, frame_bgr: Any = None) -> list[KeyframeCandidate]:
            if not emit_kf or not tracks:
                return []
            t = tracks[0]
            return [
                KeyframeCandidate(
                    local_id=t.local_id,
                    cls_id=t.cls_id,
                    cls_name=t.cls_name,
                    bbox_xywh=t.bbox_xywh,
                    foot_xy=t.foot_xy,
                    frame_id=frame_id,
                    ts_ms=ts_ms,
                    trigger_reason="TRACK_BIRTH",
                    quality_score=0.9,
                    occlusion_iou=0.0,
                    needs_crop_cache=False,
                )
            ]

    class _DetOne(BaseDetector):
        def warmup(self) -> None:
            return None

        def predict_batch(self, frames: list[np.ndarray]) -> list[Detection]:
            return [
                Detection(
                    xyxy=np.array([[20.0, 20.0, 120.0, 120.0]], dtype=np.float32),
                    conf=np.array([0.9], dtype=np.float32),
                    cls_id=np.array([2], dtype=np.int32),
                )
                for _ in frames
            ]

    class _TrackOne:
        def update(self, _det: Any, _fid: int, _ts: int) -> tuple[list[TrackState], list[Any]]:
            return [
                TrackState(
                    local_id=7,
                    bbox_xywh=(20.0, 20.0, 100.0, 100.0),
                    foot_xy=(70.0, 120.0),
                    conf=0.9,
                    cls_id=2,
                    cls_name="car",
                )
            ], []

        def flush_closed(self) -> list[Any]:
            return []

    frame = _make_patterned_frame(320, 240)
    worker = EdgeWorker(
        cameras=[{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}],
        detector=_DetOne(),
        tracker_factory=lambda _fps: _TrackOne(),  # type: ignore[arg-type,return-value]
        reid_embedder=_FakeReID(),
        lazy_gate_factory=lambda _cid: _ToggleGate(),
        metrics_port=None,
        crop_http_port=0,
        crop_cache_hz=0.1,  # 10s interval so normal frame 2 is throttled
    )
    assert worker._crop_buffer is not None

    pkt1 = FramePacket(cam_id="C01", frame_id=1, ts_ms=100, fps=30.0, image_bgr=frame)
    pkt2 = FramePacket(cam_id="C01", frame_id=2, ts_ms=133, fps=30.0, image_bgr=frame)
    pkt3 = FramePacket(cam_id="C01", frame_id=3, ts_ms=166, fps=30.0, image_bgr=frame)

    worker._process_batch_sync([pkt1])
    assert worker._crop_buffer.get_jpeg("C01", 7, "latest")[1] == 1  # type: ignore[index]

    worker._process_batch_sync([pkt2])
    assert worker._crop_buffer.get_jpeg("C01", 7, "latest")[1] == 1  # type: ignore[index]

    emit_kf = True
    worker._process_batch_sync([pkt3])
    assert worker._crop_buffer.get_jpeg("C01", 7, "latest")[1] == 3  # type: ignore[index]


def test_edge_crop_security_monotonic_redact_nonascii_token_stop_and_overflow_guards() -> None:
    """Verify monotonic redaction, non-ASCII auth token, fast stop with idle socket, auth-before-query, and 1e308 bbox."""
    frame = _make_patterned_frame(160, 120)

    # 1. Monotonic redaction: redact_faces=True cannot be bypassed by put(..., redact=False),
    # get_jpeg(..., redact=False), or HTTP ?redact=false.
    plain_ref_buf = EdgeCropBuffer(redact_faces=False)
    assert plain_ref_buf.put("C01", 1, 1, 1000, frame, (16, 16, 96, 96)) is True
    plain_pair = plain_ref_buf.get_jpeg("C01", 1, "latest", now_ms=1000)
    assert plain_pair is not None

    strict_buf = EdgeCropBuffer(redact_faces=True, cache_hz=10.0)
    assert strict_buf.put("C01", 1, 1, 1000, frame, (16, 16, 96, 96), redact=False) is True
    strict_res = strict_buf.get_jpeg("C01", 1, "latest", now_ms=1000, redact=False)
    assert strict_res is not None
    assert strict_res[0] != plain_pair[0]
    strict_img = cv2.imdecode(np.frombuffer(strict_res[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    plain_img = cv2.imdecode(np.frombuffer(plain_pair[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert strict_img is not None and plain_img is not None
    plain_grad = float(np.abs(np.diff(plain_img.astype(np.float32), axis=1)).mean())
    strict_grad = float(np.abs(np.diff(strict_img.astype(np.float32), axis=1)).mean())
    assert strict_grad < plain_grad * 0.5

    # Entry-level redact=True on a buffer with redact_faces=False also cannot be downgraded
    entry_buf = EdgeCropBuffer(redact_faces=False)
    assert entry_buf.put("C01", 2, 1, 1000, frame, (16, 16, 96, 96), redact=True) is True
    entry_res = entry_buf.get_jpeg("C01", 2, "latest", now_ms=1000, redact=False)
    assert entry_res is not None
    assert entry_res[0] != plain_pair[0]

    # 2. Extreme finite 1e308 bbox overflow guard (must not raise OverflowError)
    assert strict_buf.put("C01", 3, 1, 1000, frame, (10.0, 10.0, 1e308, 1e308)) is True
    assert strict_buf.put("C01", 4, 1, 1000, frame, (1e308, 1e308, 1e308, 1e308)) is False

    async def _run_http_checks() -> None:
        now_ms = time.time_ns() // 1_000_000
        http_buf = EdgeCropBuffer(redact_faces=True, ttl_ms=30_000, cache_hz=10.0)
        assert http_buf.put("C01", 1, 10, now_ms, frame, (16, 16, 96, 96)) is True

        server = EdgeCropServer(
            http_buf,
            host="127.0.0.1",
            port=0,
            auth_token="secret-tok",
            request_timeout_sec=10.0,
            max_header_bytes=512,
        )
        await server.start()
        assert server.bound_port is not None
        port = server.bound_port

        try:
            # HTTP ?redact=false must NOT disable redact_faces=True
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=3.0) as client:
                r_bypass = await client.get(
                    "/edge/crops/C01/1/latest?redact=false",
                    headers={"X-Edge-Crop-Token": "secret-tok"},
                )
                assert r_bypass.status_code == 200
                assert r_bypass.content != plain_pair[0]

                # /health?redact=maybe ignores redact query param -> 200
                r_health_q = await client.get("/health?redact=maybe")
                assert r_health_q.status_code == 200

                # Unauthenticated /edge/crops/...?redact=maybe returns 401 BEFORE query validation
                r_unauth_q = await client.get("/edge/crops/C01/1/latest?redact=maybe")
                assert r_unauth_q.status_code == 401

            # Non-ASCII X-Edge-Crop-Token bytes -> 401 (never 500)
            r_na, w_na = await asyncio.open_connection("127.0.0.1", port)
            w_na.write(
                b"GET /edge/crops/C01/1/latest HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"X-Edge-Crop-Token: \xc3\xa9\xff\r\n"
                b"\r\n"
            )
            await w_na.drain()
            raw_na = await r_na.read(4096)
            assert b"401 Unauthorized" in raw_na
            w_na.close()
            await w_na.wait_closed()

            # POST with small headers + large body (> max_header_bytes) -> 405 (not 431)
            r_post, w_post = await asyncio.open_connection("127.0.0.1", port)
            w_post.write(
                b"POST /edge/crops/C01/1/latest HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 1024\r\n\r\n"
                + (b"x" * 1024)
            )
            await w_post.drain()
            raw_post = await r_post.read(4096)
            assert b"405 Method Not Allowed" in raw_post
            w_post.close()
            await w_post.wait_closed()

            # Idle open client socket must NOT stall stop() (request_timeout_sec=10.0)
            _r_idle, w_idle = await asyncio.open_connection("127.0.0.1", port)
            w_idle.write(b"GET /health HTTP/1.1\r\n")
            await w_idle.drain()
            await asyncio.sleep(0.02)

            t0 = time.monotonic()
            await server.stop()
            stop_elapsed = time.monotonic() - t0
            assert stop_elapsed < 0.5, f"server.stop() stalled on idle client: {stop_elapsed:.3f}s"
            w_idle.close()
            with suppress(Exception):
                await w_idle.wait_closed()
        finally:
            await server.stop()

    from contextlib import suppress

    asyncio.run(_run_http_checks())


def test_edge_worker_from_config_reads_edge_crop_token_env_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EdgeWorker.from_config and _run_cli fall back to EDGE_CROP_TOKEN when YAML crop_auth_token is unset/empty."""
    _patch_fake_nats(monkeypatch)
    monkeypatch.setattr(edge_main, "read_process_vram_mb", lambda: 100.0)

    def _write_cfg(name: str, crop_auth_token: Any = None, *, include_key: bool = False) -> Path:
        worker_dict: dict[str, Any] = {
            "target_fps": 30.0,
            "metrics_port": None,
            "crop_http_host": "127.0.0.1",
            "crop_http_port": 0,
        }
        if include_key:
            worker_dict["crop_auth_token"] = crop_auth_token
        cfg = {
            "edge_node_id": "edge-token-test",
            "nats": {"url": "nats://localhost:4222", "stream_name": "MTMC", "subject_prefix": "mtmc"},
            "worker": worker_dict,
            "detector": {"type": "color_box"},
            "tracker": {"type": "improved", "minimum_consecutive_frames": 2},
            "cameras": [{"cam_id": "C01", "rtsp_url": "rtsp://unused/C01"}],
        }
        p = tmp_path / name
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return p

    cfg_absent = _write_cfg("absent.yaml", include_key=False)
    cfg_empty = _write_cfg("empty.yaml", crop_auth_token="", include_key=True)
    cfg_explicit = _write_cfg("explicit.yaml", crop_auth_token="yaml-secret", include_key=True)

    # 1. Absent in YAML + EDGE_CROP_TOKEN set -> uses env token
    monkeypatch.setenv("EDGE_CROP_TOKEN", "env-secret-token")
    w_absent = EdgeWorker.from_config(cfg_absent)
    assert w_absent._crop_server is not None
    assert w_absent._crop_server._auth_token == "env-secret-token"

    # 2. Empty string in YAML + EDGE_CROP_TOKEN set -> falls back to env token
    w_empty = EdgeWorker.from_config(cfg_empty)
    assert w_empty._crop_server is not None
    assert w_empty._crop_server._auth_token == "env-secret-token"

    # 3. Explicit non-empty YAML token wins over env
    w_explicit = EdgeWorker.from_config(cfg_explicit)
    assert w_explicit._crop_server is not None
    assert w_explicit._crop_server._auth_token == "yaml-secret"

    # 4. _run_cli inherits EDGE_CROP_TOKEN when absent in YAML
    captured: dict[str, EdgeWorker] = {}

    async def _spy_run(self: EdgeWorker, stop_event: Any = None) -> None:
        captured["worker"] = self

    monkeypatch.setattr(EdgeWorker, "run", _spy_run)
    asyncio.run(_run_cli(_parse_args(["--config", str(cfg_absent)])))
    assert captured["worker"]._crop_server is not None
    assert captured["worker"]._crop_server._auth_token == "env-secret-token"

    # 5. Empty/unset EDGE_CROP_TOKEN + absent YAML -> auth disabled (None)
    monkeypatch.setenv("EDGE_CROP_TOKEN", "")
    w_none = EdgeWorker.from_config(cfg_absent)
    assert w_none._crop_server is not None
    assert w_none._crop_server._auth_token is None


@pytest.mark.parametrize(
    "utf8_token",
    [
        "tökén-UTF8-🔐",
        "mật-khẩu-🔐",
        "tok-greek-Π",  # UTF-8 ends with 0xA0 (\xce\xa0)
        "tok-cyrillic-Р",  # UTF-8 ends with 0xA0 (\xd0\xa0)
    ],
)
def test_edge_crop_server_utf8_non_ascii_token_roundtrip(utf8_token: str) -> None:
    """EdgeCropServer compares raw wire bytes (latin-1 decoded) against UTF-8 auth_token."""

    async def _run() -> None:
        now_ms = time.time_ns() // 1_000_000
        buf = EdgeCropBuffer(max_items=8, ttl_ms=30_000, cache_hz=10.0)
        frame = _make_patterned_frame(320, 240)
        assert buf.put("C01", 7, 15, now_ms, frame, (20.0, 20.0, 100.0, 100.0)) is True

        server = EdgeCropServer(buf, host="127.0.0.1", port=0, auth_token=utf8_token)
        await server.start()
        try:
            base_url = f"http://127.0.0.1:{server.bound_port}"
            async with httpx.AsyncClient(base_url=base_url, timeout=3.0) as client:
                r_ok = await client.get(
                    "/edge/crops/C01/7/latest",
                    headers=[(b"X-Edge-Crop-Token", utf8_token.encode("utf-8"))],
                )
                assert r_ok.status_code == 200
                assert r_ok.content[:2] == b"\xff\xd8"

                r_bad = await client.get(
                    "/edge/crops/C01/7/latest",
                    headers=[(b"X-Edge-Crop-Token", (utf8_token + "x").encode("utf-8"))],
                )
                assert r_bad.status_code == 401
        finally:
            await server.stop()

    asyncio.run(_run())
