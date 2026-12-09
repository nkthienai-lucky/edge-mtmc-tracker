"""Shared EdgeCropServer URL parsing, privacy host checks, and lazy crop fetching."""

from __future__ import annotations

import asyncio
import ipaddress
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

if TYPE_CHECKING:
    from central.store import TrackStore
    from common.schemas import AlertItem

_DOCKER_SERVICE_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _parse_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def parse_edge_crop_urls(
    raw: str | Mapping[str, str] | None,
) -> tuple[str | None, dict[str, str]]:
    """Parse bare default URL and/or comma-separated ``cam=url`` entries."""
    if raw is None:
        return (None, {})
    if isinstance(raw, Mapping):
        per_cam = {
            str(k).strip(): str(v).strip().rstrip("/")
            for k, v in raw.items()
            if str(k).strip() and str(v).strip()
        }
        return (None, per_cam)

    default_url: str | None = None
    per_cam = {}
    for token in str(raw).split(","):
        part = token.strip()
        if not part:
            continue
        if "=" in part:
            cam, url = part.split("=", 1)
            cam_s = cam.strip()
            url_s = url.strip().rstrip("/")
            if cam_s and url_s:
                per_cam[cam_s] = url_s
        else:
            default_url = part.rstrip("/")
    return (default_url, per_cam)


def resolve_crop_base_url(
    cam_id: str,
    default_url: str | None,
    per_cam_urls: Mapping[str, str],
) -> str | None:
    """Resolve the EdgeCropServer base URL for ``cam_id``."""
    return per_cam_urls.get(cam_id) or default_url


def sanitize_url(url: str) -> str:
    """Strip any userinfo credentials and fragment from a URL before logging or error reporting."""
    raw = url.strip()
    try:
        parsed = urlsplit(raw)
        if not parsed.scheme or not parsed.netloc:
            return raw
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port_part = f":{parsed.port}" if parsed.port is not None else ""
        sanitized_netloc = f"{host}{port_part}" if host else ""
        return urlunsplit((parsed.scheme, sanitized_netloc, parsed.path, parsed.query, ""))
    except ValueError:
        return "<invalid-url>"


def is_private_or_local_host(url: str) -> bool:
    """Return True if URL targets loopback, RFC1918/link-local IP, or internal Docker service."""
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    raw_host = parsed.hostname
    if not raw_host:
        return False
    host = raw_host.strip().rstrip(".").lower()
    if not host:
        return False

    if "%" in host:
        base_ip, _, _zone = host.partition("%")
        try:
            ip = ipaddress.ip_address(base_ip)
        except ValueError:
            return False
        if not isinstance(ip, ipaddress.IPv6Address):
            return False
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local)

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if ":" in host:
            return False
        if host in {"localhost", "host.docker.internal"}:
            return True
        if host.endswith((".local", ".internal")):
            prefix = host.rsplit(".", 1)[0]
            return bool(prefix) and not prefix.isdigit() and not re.fullmatch(r"0x[0-9a-f]+", prefix)
        if "." not in host:
            if host.isdigit() or re.fullmatch(r"0x[0-9a-f]+", host):
                return False
            return _DOCKER_SERVICE_LABEL_RE.fullmatch(host) is not None
        return False

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(ip.is_loopback or ip.is_private or ip.is_link_local)


async def fetch_edge_crop_jpeg(
    client: httpx.AsyncClient,
    base_url: str | None,
    cam_id: str,
    local_id: int,
    frame_id: int | None = None,
    *,
    edge_crop_token: str | None = None,
    redact: bool = False,
    timeout_sec: float | None = None,
) -> bytes | None:
    """Fetch a JPEG crop from EdgeCropServer with UTF-8 token auth and optional redaction."""
    if not base_url:
        return None
    cleaned_base = base_url.rstrip("/")
    headers: list[tuple[bytes, bytes]] = []
    if edge_crop_token:
        headers.append((b"X-Edge-Crop-Token", edge_crop_token.encode("utf-8")))

    cam_seg = quote(cam_id, safe="")
    query_suffix = "?redact=1" if redact else ""
    candidates = (
        [
            f"{cleaned_base}/edge/crops/{cam_seg}/{int(local_id)}/{int(frame_id)}{query_suffix}",
            f"{cleaned_base}/edge/crops/{cam_seg}/{int(local_id)}/latest{query_suffix}",
        ]
        if frame_id is not None
        else [f"{cleaned_base}/edge/crops/{cam_seg}/{int(local_id)}/latest{query_suffix}"]
    )
    get_kwargs: dict[str, Any] = {"headers": headers}
    if timeout_sec is not None:
        get_kwargs["timeout"] = max(0.05, float(timeout_sec))

    for url in candidates:
        try:
            resp = await client.get(url, **get_kwargs)
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, OSError):
            continue
        if resp.status_code == 200 and resp.content:
            return bytes(resp.content)
    return None


async def resolve_alert_crop_ref(
    store: TrackStore | None,
    alert: AlertItem,
) -> tuple[str, int, int | None] | None:
    """Resolve ``(cam_id, local_id, frame_id)`` for an alert, falling back via TrackStore."""
    meta = alert.evidence_meta or {}
    local_id = _parse_int_or_none(meta.get("local_id"))
    frame_id = _parse_int_or_none(meta.get("frame_id"))
    if local_id is not None and local_id >= 1:
        return (alert.cam_id, local_id, frame_id)

    if store is None:
        return None

    # MOD / ABANDONED_OBJECT fallback via owner_global_id (or global_id) active tracklet
    owner_gid = meta.get("owner_global_id")
    lookup_gid = owner_gid if isinstance(owner_gid, str) and owner_gid else alert.global_id
    if isinstance(lookup_gid, str) and lookup_gid and not lookup_gid.startswith("blob_"):
        ref = await asyncio.to_thread(
            store.find_tracklet_ref_for_global_id,
            lookup_gid,
            cam_id=alert.cam_id,
        )
        if ref is not None:
            return ref
    return None
