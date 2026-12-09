"""On-demand lazy JPEG crop ring buffer and pure-asyncio HTTP/1.1 crop server for Edge."""

from __future__ import annotations

import asyncio
import hmac
import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, unquote

import numpy as np


def _get_cv2() -> Any:
    """Import cv2 lazily so importing edge.crop_buffer stays lightweight."""
    import cv2

    return cv2


def _wall_ms() -> int:
    """Return current epoch wall-clock time in milliseconds."""
    return time.time_ns() // 1_000_000


def _validate_non_bool_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} ({value!r})")
    val = int(value)
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return val


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__} ({value!r})")
    return bool(value)


def _extract_xywh(
    bbox_xywh: Sequence[float] | np.ndarray | None,
    bbox_xyxy: Sequence[float] | np.ndarray | None,
) -> tuple[float, float, float, float] | None:
    """Validate bbox_xywh or bbox_xyxy and normalize to (x, y, w, h) with positive area."""
    if (bbox_xywh is None) == (bbox_xyxy is None):
        return None
    raw = bbox_xywh if bbox_xywh is not None else bbox_xyxy
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.shape[0] != 4:
            return None
        vals = raw.tolist()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if len(raw) != 4:
            return None
        vals = list(raw)
    else:
        return None

    parsed: list[float] = []
    for item in vals:
        if isinstance(item, (bool, np.bool_)) or not isinstance(
            item, (int, float, np.integer, np.floating)
        ):
            return None
        fval = float(item)
        if not math.isfinite(fval):
            return None
        parsed.append(fval)

    if bbox_xywh is not None:
        x, y, w, h = parsed
        if w <= 0.0 or h <= 0.0:
            return None
        return (x, y, w, h)

    x1, y1, x2, y2 = parsed
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


@dataclass(slots=True)
class _CropEntry:
    crop_bgr: np.ndarray
    ts_ms: int
    redact: bool


class EdgeCropBuffer:
    """Thread-safe bounded BGR crop ring buffer with TTL expiry, rate throttling, and lazy JPEG encoding."""

    def __init__(
        self,
        *,
        max_items: int = 512,
        ttl_ms: int = 30_000,
        cache_hz: float = 2.0,
        max_crop_dim: int = 384,
        jpeg_quality: int = 85,
        redact_faces: bool = False,
    ) -> None:
        self._max_items = _validate_non_bool_int(max_items, "max_items", min_value=1)
        self._ttl_ms = _validate_non_bool_int(ttl_ms, "ttl_ms", min_value=1)
        self._cache_hz = _validate_positive_float(cache_hz, "cache_hz")
        self._max_crop_dim = _validate_non_bool_int(max_crop_dim, "max_crop_dim", min_value=1)
        quality = _validate_non_bool_int(jpeg_quality, "jpeg_quality", min_value=1)
        if quality > 100:
            raise ValueError(f"jpeg_quality must be in 1..100, got {jpeg_quality!r}")
        self._jpeg_quality = quality
        self._redact_faces = _validate_bool(redact_faces, "redact_faces")

        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[str, int, int], _CropEntry] = OrderedDict()
        self._latest_frame_by_track: dict[tuple[str, int], int] = {}
        self._last_put_ts_by_track: dict[tuple[str, int], int] = {}

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def count(self, now_ms: int | None = None) -> int:
        """Purge expired entries at ``now_ms`` and return the active buffered crop count."""
        effective_now = _wall_ms() if now_ms is None else _validate_non_bool_int(now_ms, "now_ms")
        with self._lock:
            self._purge_expired_unlocked(effective_now)
            return len(self._entries)

    def clear(self) -> None:
        """Remove all buffered crops and track metadata."""
        with self._lock:
            self._entries.clear()
            self._latest_frame_by_track.clear()
            self._last_put_ts_by_track.clear()

    def _cleanup_track_index_unlocked(self, cam_id: str, local_id: int, removed_fid: int) -> None:
        track_key = (cam_id, local_id)
        if self._latest_frame_by_track.get(track_key) == removed_fid:
            replacement_fid: int | None = None
            for k_cam, k_lid, k_fid in reversed(self._entries):
                if k_cam == cam_id and k_lid == local_id:
                    replacement_fid = k_fid
                    break
            if replacement_fid is None:
                self._latest_frame_by_track.pop(track_key, None)
                self._last_put_ts_by_track.pop(track_key, None)
            else:
                self._latest_frame_by_track[track_key] = replacement_fid

    def _purge_expired_unlocked(self, now_ms: int) -> None:
        expired_keys = [
            key
            for key, entry in self._entries.items()
            if (now_ms - entry.ts_ms) > self._ttl_ms
        ]
        for key in expired_keys:
            self._entries.pop(key, None)
            self._cleanup_track_index_unlocked(key[0], key[1], key[2])

    def put(
        self,
        cam_id: str,
        local_id: int,
        frame_id: int,
        ts_ms: int,
        frame_bgr: np.ndarray,
        bbox_xywh: Sequence[float] | np.ndarray | None = None,
        *,
        bbox_xyxy: Sequence[float] | np.ndarray | None = None,
        force: bool = False,
        redact: bool | None = None,
    ) -> bool:
        """Store a resized BGR crop in RAM without JPEG encoding. Returns True if stored."""
        if not isinstance(cam_id, str) or not cam_id:
            return False
        if isinstance(local_id, (bool, np.bool_)) or not isinstance(local_id, (int, np.integer)):
            return False
        if isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, (int, np.integer)):
            return False
        if isinstance(ts_ms, (bool, np.bool_)) or not isinstance(ts_ms, (int, np.integer)):
            return False
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.dtype != np.uint8
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.size == 0
        ):
            return False

        xywh = _extract_xywh(bbox_xywh, bbox_xyxy)
        if xywh is None:
            return False

        img_h, img_w = frame_bgr.shape[:2]
        x, y, w, h = xywh
        if x >= img_w or y >= img_h:
            return False
        x1 = max(0, math.floor(x))
        y1 = max(0, math.floor(y))
        x2_f = min(float(img_w), x + w)
        y2_f = min(float(img_h), y + h)
        if x2_f <= 0.0 or y2_f <= 0.0:
            return False
        x2 = math.ceil(x2_f)
        y2 = math.ceil(y2_f)
        if x2 <= x1 or y2 <= y1:
            return False

        local_id_int = int(local_id)
        frame_id_int = int(frame_id)
        ts_ms_int = int(ts_ms)
        track_key = (cam_id, local_id_int)
        min_interval_ms = 1000.0 / self._cache_hz

        with self._lock:
            self._purge_expired_unlocked(ts_ms_int)
            last_ts = self._last_put_ts_by_track.get(track_key)
            if not force and last_ts is not None and (ts_ms_int - last_ts) < min_interval_ms:
                return False

            crop = np.ascontiguousarray(frame_bgr[y1:y2, x1:x2].copy())
            ch, cw = crop.shape[:2]
            max_side = max(ch, cw)
            if max_side > self._max_crop_dim:
                scale = self._max_crop_dim / float(max_side)
                new_w = max(1, round(cw * scale))
                new_h = max(1, round(ch * scale))
                cv2 = _get_cv2()
                crop = np.ascontiguousarray(
                    cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
                )

            effective_redact = self._redact_faces or bool(redact)
            entry_key = (cam_id, local_id_int, frame_id_int)
            if entry_key in self._entries:
                self._entries.move_to_end(entry_key)
            self._entries[entry_key] = _CropEntry(
                crop_bgr=crop,
                ts_ms=ts_ms_int,
                redact=effective_redact,
            )
            self._latest_frame_by_track[track_key] = frame_id_int
            self._last_put_ts_by_track[track_key] = ts_ms_int

            while len(self._entries) > self._max_items:
                ev_key, _ = self._entries.popitem(last=False)
                self._cleanup_track_index_unlocked(ev_key[0], ev_key[1], ev_key[2])

        return True

    def get_jpeg(
        self,
        cam_id: str,
        local_id: int,
        frame_id_or_latest: int | str = "latest",
        now_ms: int | None = None,
        *,
        redact: bool | None = None,
    ) -> tuple[bytes, int] | None:
        """Lazily encode and return ``(jpeg_bytes, resolved_frame_id)`` if present and unexpired."""
        if not isinstance(cam_id, str) or not cam_id:
            return None
        if isinstance(local_id, (bool, np.bool_)) or not isinstance(local_id, (int, np.integer)):
            return None
        effective_now = _wall_ms() if now_ms is None else _validate_non_bool_int(now_ms, "now_ms")
        local_id_int = int(local_id)

        with self._lock:
            self._purge_expired_unlocked(effective_now)
            if frame_id_or_latest == "latest":
                target_fid = self._latest_frame_by_track.get((cam_id, local_id_int))
            elif (
                isinstance(frame_id_or_latest, (int, np.integer))
                and not isinstance(frame_id_or_latest, (bool, np.bool_))
            ) or (
                isinstance(frame_id_or_latest, str)
                and frame_id_or_latest.isascii()
                and frame_id_or_latest.isdigit()
            ):
                target_fid = int(frame_id_or_latest)
            else:
                return None

            if target_fid is None:
                return None

            entry_key = (cam_id, local_id_int, target_fid)
            entry = self._entries.get(entry_key)
            if entry is None:
                return None
            self._entries.move_to_end(entry_key)
            crop_copy = entry.crop_bgr.copy()
            should_redact = self._redact_faces or entry.redact or bool(redact)

        cv2 = _get_cv2()
        if should_redact:
            ch, cw = crop_copy.shape[:2]
            ksize = max(3, min(31, (min(ch, cw) // 3) | 1))
            crop_copy = cv2.GaussianBlur(crop_copy, (ksize, ksize), 0)

        ok, encoded = cv2.imencode(
            ".jpg",
            crop_copy,
            [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
        )
        if not ok:
            return None
        return (encoded.tobytes(), target_fid)


def _format_http_response(
    status_code: int,
    reason: str,
    body: bytes,
    *,
    content_type: str = "application/json",
    extra_headers: Sequence[tuple[str, str]] = (),
) -> bytes:
    lines = [
        f"HTTP/1.1 {status_code} {reason}",
        f"Content-Type: {content_type}",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    for name, val in extra_headers:
        lines.append(f"{name}: {val}")
    head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    return head + body


def _json_error(status_code: int, reason: str, detail: str, *, extra_headers: Sequence[tuple[str, str]] = ()) -> bytes:
    body = json.dumps({"detail": detail}).encode("utf-8")
    return _format_http_response(
        status_code,
        reason,
        body,
        content_type="application/json",
        extra_headers=extra_headers,
    )


def _has_unsafe_path_chars(segment: str) -> bool:
    return (
        not segment
        or segment in (".", "..")
        or ".." in segment
        or "/" in segment
        or "\\" in segment
        or "\x00" in segment
    )


class EdgeCropServer:
    """Pure asyncio.start_server HTTP/1.1 server for lazy Edge JPEG crop retrieval."""

    def __init__(
        self,
        buffer: EdgeCropBuffer,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        auth_token: str | None = None,
        request_timeout_sec: float = 5.0,
        max_header_bytes: int = 16 * 1024,
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"host must be a non-empty string, got {host!r}")
        validated_port = _validate_non_bool_int(port, "port", min_value=0)
        if validated_port > 65535:
            raise ValueError(f"port must be in 0..65535, got {port!r}")
        if auth_token is not None and not isinstance(auth_token, str):
            raise TypeError(f"auth_token must be a str or None, got {type(auth_token).__name__}")

        self._buffer = buffer
        self._host = host.strip()
        self._port = validated_port
        self._auth_token = auth_token if auth_token else None
        self._request_timeout_sec = _validate_positive_float(request_timeout_sec, "request_timeout_sec")
        self._max_header_bytes = _validate_non_bool_int(max_header_bytes, "max_header_bytes", min_value=256)

        self._server: asyncio.Server | None = None
        self._bound_port: int | None = None
        self._client_tasks: set[asyncio.Task[Any]] = set()

    @property
    def bound_port(self) -> int | None:
        """Return the bound TCP port while running, or None when stopped."""
        return self._bound_port

    async def start(self) -> None:
        """Bind TCP socket and start serving HTTP/1.1 requests."""
        if self._server is not None:
            return
        self._server = await asyncio.start_server(
            self._on_client_connected,
            host=self._host,
            port=self._port,
        )
        sockets = self._server.sockets
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])

    async def stop(self) -> None:
        """Stop accepting connections, close active client tasks, and release socket."""
        server = self._server
        self._server = None
        self._bound_port = None
        if server is not None:
            server.close()
        if self._client_tasks:
            for task in list(self._client_tasks):
                task.cancel()
            await asyncio.gather(*list(self._client_tasks), return_exceptions=True)
            self._client_tasks.clear()
        if server is not None:
            if hasattr(server, "close_clients"):
                with suppress(Exception):
                    server.close_clients()
            with suppress(Exception):
                await server.wait_closed()

    def _on_client_connected(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    async def _read_raw_head(self, reader: asyncio.StreamReader) -> tuple[bytes | None, bytes | None]:
        """Read bounded HTTP request headers within timeout. Returns (head_bytes, error_response)."""
        buf = bytearray()
        deadline = asyncio.get_running_loop().time() + self._request_timeout_sec
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return None, _json_error(408, "Request Timeout", "Header read timeout")
            try:
                chunk = await asyncio.wait_for(reader.read(4096), timeout=remaining)
            except TimeoutError:
                return None, _json_error(408, "Request Timeout", "Header read timeout")
            if not chunk:
                if not buf:
                    return None, None
                return None, _json_error(400, "Bad Request", "Incomplete HTTP request")
            buf.extend(chunk)
            delim_idx = -1
            for delim in (b"\r\n\r\n", b"\n\n"):
                idx = buf.find(delim)
                if idx != -1 and (delim_idx == -1 or idx < delim_idx):
                    delim_idx = idx
            if delim_idx != -1:
                if delim_idx > self._max_header_bytes:
                    return None, _json_error(
                        431, "Request Header Fields Too Large", "Headers too large"
                    )
                return bytes(buf[:delim_idx]), None
            if len(buf) > self._max_header_bytes:
                return None, _json_error(431, "Request Header Fields Too Large", "Headers too large")

    def _dispatch_request(self, raw_head: bytes) -> bytes:
        try:
            text = raw_head.decode("latin-1")
        except UnicodeDecodeError:
            return _json_error(400, "Bad Request", "Malformed header encoding")

        lines = text.replace("\r\n", "\n").split("\n")
        if not lines or not lines[0].strip():
            return _json_error(400, "Bad Request", "Empty request line")

        req_parts = lines[0].strip().split()
        if len(req_parts) != 3 or not req_parts[2].startswith("HTTP/1."):
            return _json_error(400, "Bad Request", "Malformed HTTP request line")

        method, target, _version = req_parts
        method_upper = method.upper()
        if method_upper != "GET":
            return _json_error(
                405,
                "Method Not Allowed",
                f"Method {method_upper} not allowed",
                extra_headers=(("Allow", "GET"),),
            )

        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line:
                continue
            if ":" not in line:
                return _json_error(400, "Bad Request", "Malformed HTTP header")
            hname, hval = line.split(":", 1)
            headers[hname.strip().lower()] = hval.strip(" \t")

        raw_path, _, query_str = target.partition("?")
        if not raw_path.startswith("/"):
            return _json_error(400, "Bad Request", "Request target must be origin-form")

        decoded_path = unquote(raw_path)
        if ".." in raw_path or ".." in decoded_path or "\\" in decoded_path or "\x00" in decoded_path:
            return _json_error(400, "Bad Request", "Invalid path")

        if raw_path == "/health":
            payload = json.dumps(
                {"status": "ok", "buffered_crops": self._buffer.count()}
            ).encode("utf-8")
            return _format_http_response(
                200,
                "OK",
                payload,
                content_type="application/json",
                extra_headers=(("Cache-Control", "no-store"),),
            )

        parts = raw_path.lstrip("/").split("/")
        if len(parts) != 5 or parts[0] != "edge" or parts[1] != "crops" or any(not p for p in parts):
            return _json_error(404, "Not Found", "Unknown endpoint")

        if self._auth_token is not None:
            provided = headers.get("x-edge-crop-token", "")
            try:
                provided_bytes = provided.encode("latin-1")
            except UnicodeEncodeError:
                return _json_error(401, "Unauthorized", "Invalid or missing X-Edge-Crop-Token")
            if not hmac.compare_digest(provided_bytes, self._auth_token.encode("utf-8")):
                return _json_error(401, "Unauthorized", "Invalid or missing X-Edge-Crop-Token")

        redact_override: bool | None = None
        if query_str:
            qs = parse_qs(query_str, keep_blank_values=True)
            if "redact" in qs:
                raw_redact = qs["redact"][-1].strip().lower()
                if raw_redact in ("1", "true", "yes"):
                    redact_override = True
                elif raw_redact in ("0", "false", "no"):
                    redact_override = False
                else:
                    return _json_error(400, "Bad Request", "Invalid redact query parameter")

        cam_id = unquote(parts[2])
        local_id_raw = unquote(parts[3])
        frame_id_raw = unquote(parts[4])
        if (
            _has_unsafe_path_chars(cam_id)
            or _has_unsafe_path_chars(local_id_raw)
            or _has_unsafe_path_chars(frame_id_raw)
        ):
            return _json_error(400, "Bad Request", "Invalid path segment")

        if not local_id_raw.isascii() or not local_id_raw.isdigit():
            return _json_error(404, "Not Found", "Invalid local_id")
        local_id = int(local_id_raw)

        frame_key: int | str
        if frame_id_raw == "latest":
            frame_key = "latest"
        elif frame_id_raw.isascii() and frame_id_raw.isdigit():
            frame_key = int(frame_id_raw)
        else:
            return _json_error(404, "Not Found", "Invalid frame_id")

        result = self._buffer.get_jpeg(cam_id, local_id, frame_key, redact=redact_override)
        if result is None:
            return _json_error(404, "Not Found", "Crop not found or expired")

        jpeg_bytes, resolved_frame_id = result
        return _format_http_response(
            200,
            "OK",
            jpeg_bytes,
            content_type="image/jpeg",
            extra_headers=(
                ("Cache-Control", "no-store"),
                ("X-Edge-Frame-Id", str(resolved_frame_id)),
            ),
        )

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_head, err_resp = await self._read_raw_head(reader)
            if err_resp is not None:
                writer.write(err_resp)
                await writer.drain()
                return
            if raw_head is None:
                return
            response = self._dispatch_request(raw_head)
            writer.write(response)
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            return
        except Exception:  # noqa: BLE001
            with suppress(Exception):
                writer.write(_json_error(500, "Internal Server Error", "Unexpected server error"))
                await writer.drain()
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

