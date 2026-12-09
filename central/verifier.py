"""Async Tier-2 semantic decision verifier (`gemini-decision-1` & `openai_compat`) with Privacy Gate."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import math
import re
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from common.errors import AppError, ErrorCode
from common.logging import StructuredLogger, get_logger
from common.schemas import AlertItem, GlobalIDMergedEvent, Tier2VerdictSchema

if TYPE_CHECKING:
    from central.store import TrackStore
    from tracking.mtmc.online_associator import AmbiguousMTMCCandidate

VerifierProvider = Literal["gemini_decisions", "openai_compat"]
PrivacyMode = Literal["strict", "balanced"]


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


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


def _parse_finite_prob(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return min(1.0, max(0.0, val))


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


_DOCKER_SERVICE_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _sanitize_url(url: str) -> str:
    """Strip any userinfo credentials from a URL before logging or error reporting."""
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


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


@dataclass(frozen=True, slots=True)
class DecisionVerifierConfig:
    """Configuration for Tier-2 async semantic alert verification & MTMC tie-breaking."""

    enabled: bool = False
    provider: VerifierProvider = "gemini_decisions"
    gemini_api_key: str | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    gemini_model: str = "gemini-decision-1"
    gemini_is_free_tier: bool = True
    openai_compat_base_url: str | None = None
    openai_compat_model: str = "gpt-4o-mini"
    openai_compat_api_key: str | None = None
    privacy_mode: PrivacyMode = "strict"
    allow_public_demo: bool = False
    edge_crop_urls: str | Mapping[str, str] | None = None
    edge_crop_token: str | None = None
    timeout_sec: float = 10.0
    poll_interval_sec: float = 0.1
    real_violation_threshold: float = 0.50
    auth_suppress_threshold: float = 0.70
    artifact_suppress_threshold: float = 0.70
    tiebreak_accept_threshold: float = 0.70


class DecisionVerifier:
    """Asynchronous Tier-2 verifier pulling lazy edge crops and calling decision models."""

    def __init__(
        self,
        *,
        store: TrackStore,
        config: DecisionVerifierConfig | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._store = store
        self._config = config if config is not None else DecisionVerifierConfig()
        self._transport = transport
        self._logger = logger if logger is not None else get_logger("central.verifier")

        self._default_crop_url, self._per_cam_crop_urls = parse_edge_crop_urls(
            self._config.edge_crop_urls
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._client: httpx.AsyncClient | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._stopping = False

    @property
    def enabled(self) -> bool:
        return bool(self._config.enabled)

    @property
    def provider(self) -> VerifierProvider:
        return self._config.provider

    @property
    def privacy_mode(self) -> PrivacyMode:
        return self._config.privacy_mode

    def validate_privacy(self) -> None:
        """Enforce CV_CLOUD_001 privacy policy before any outbound verification request."""
        if self._config.privacy_mode != "strict":
            return
        if self._config.provider == "gemini_decisions":
            if self._config.gemini_is_free_tier and not self._config.allow_public_demo:
                raise AppError(
                    ErrorCode.CV_CLOUD_001,
                    "Free-tier Gemini Decisions blocked under PRIVACY_MODE=strict "
                    "(set ALLOW_PUBLIC_DEMO_VERIFIER=true or GEMINI_IS_FREE_TIER=false)",
                    details={"provider": "gemini_decisions"},
                )
            return

        base_url = (self._config.openai_compat_base_url or "").strip()
        if not base_url:
            raise AppError(
                ErrorCode.CV_CLOUD_001,
                "OPENAI_COMPAT_BASE_URL is required for openai_compat provider",
                details={"provider": "openai_compat"},
            )
        if not is_private_or_local_host(base_url) and not self._config.allow_public_demo:
            safe_url = _sanitize_url(base_url)
            raise AppError(
                ErrorCode.CV_CLOUD_001,
                f"External openai_compat host {safe_url!r} blocked under PRIVACY_MODE=strict",
                details={"provider": "openai_compat", "base_url": safe_url},
            )

    def _resolve_crop_base_url(self, cam_id: str) -> str | None:
        return self._per_cam_crop_urls.get(cam_id) or self._default_crop_url

    def wake(self) -> None:
        """Thread-safely wake the background verifier loop when new work arrives."""
        loop = self._loop
        wake_event = self._wake_event
        if loop is None or wake_event is None or loop.is_closed():
            return
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(wake_event.set)

    async def start(self) -> None:
        """Start the background verifier worker only when enabled=True."""
        if not self._config.enabled:
            return
        if self._worker_task is not None and not self._worker_task.done():
            return

        if self._client is not None:
            with suppress(Exception):
                await self._client.aclose()
            self._client = None

        self._stopping = False
        self._loop = asyncio.get_running_loop()
        self._wake_event = asyncio.Event()
        self._client = httpx.AsyncClient(
            timeout=max(0.1, float(self._config.timeout_sec)),
            transport=self._transport,
        )
        await asyncio.to_thread(self._store.set_tier2_wake_callback, self.wake)
        self._worker_task = asyncio.create_task(
            self._worker_loop(), name="central-decision-verifier"
        )

    async def stop(self, timeout_sec: float = 5.0) -> None:
        """Stop the background verifier worker and close its HTTP client cleanly."""
        self._stopping = True
        await asyncio.to_thread(self._store.set_tier2_wake_callback, None)
        if self._wake_event is not None:
            self._wake_event.set()
        if self._worker_task is not None:
            try:
                await asyncio.wait_for(self._worker_task, timeout=timeout_sec)
            except TimeoutError:
                self._worker_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._worker_task
            self._worker_task = None
        if self._client is not None:
            with suppress(Exception):
                await self._client.aclose()
            self._client = None
        self._wake_event = None
        self._loop = None

    async def _worker_loop(self) -> None:
        while not self._stopping:
            if self._wake_event is not None:
                self._wake_event.clear()
            await self.process_pending()
            if self._stopping:
                return
            if self._wake_event is None:
                return
            try:
                await asyncio.wait_for(
                    self._wake_event.wait(),
                    timeout=max(0.01, float(self._config.poll_interval_sec)),
                )
            except TimeoutError:
                continue

    async def process_pending(self) -> None:
        """Drain and process pending alerts and ambiguous MTMC candidates."""
        alerts = await asyncio.to_thread(self._store.consume_pending_tier2_alerts)
        for alert in alerts:
            if self._stopping:
                return
            try:
                await self.verify_alert(alert)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._logger.warning(
                    "Tier-2 alert verification unexpected error",
                    cam_id=alert.cam_id,
                    context={"alert_id": alert.alert_id, "error": str(exc)},
                )

        candidates = await asyncio.to_thread(self._store.consume_ambiguous_mtmc_candidates)
        for cand in candidates:
            if self._stopping:
                return
            try:
                await self.evaluate_ambiguous_candidate(cand)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._logger.warning(
                    "Tier-2 MTMC tie-breaker unexpected error",
                    cam_id=cand.source_cam_id,
                    context={
                        "source_gid": cand.source_global_id,
                        "target_gid": cand.target_global_id,
                        "error": str(exc),
                    },
                )

    async def _with_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._client is not None:
            return (self._client, False)
        return (
            httpx.AsyncClient(
                timeout=max(0.1, float(self._config.timeout_sec)),
                transport=self._transport,
            ),
            True,
        )

    async def _fetch_crop_jpeg(
        self,
        client: httpx.AsyncClient,
        cam_id: str,
        local_id: int,
        frame_id: int | None,
    ) -> bytes | None:
        base_url = self._resolve_crop_base_url(cam_id)
        if not base_url:
            return None
        headers: list[tuple[bytes, bytes]] = []
        if self._config.edge_crop_token:
            headers.append((b"X-Edge-Crop-Token", self._config.edge_crop_token.encode("utf-8")))

        cam_seg = quote(cam_id, safe="")
        candidates = (
            [
                f"{base_url}/edge/crops/{cam_seg}/{int(local_id)}/{int(frame_id)}",
                f"{base_url}/edge/crops/{cam_seg}/{int(local_id)}/latest",
            ]
            if frame_id is not None
            else [f"{base_url}/edge/crops/{cam_seg}/{int(local_id)}/latest"]
        )
        for url in candidates:
            try:
                resp = await client.get(url, headers=headers)
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, OSError):
                continue
            if resp.status_code == 200 and resp.content:
                return bytes(resp.content)
        return None

    async def _resolve_alert_crop_ref(
        self, alert: AlertItem
    ) -> tuple[str, int, int | None] | None:
        meta = alert.evidence_meta or {}
        local_id = _parse_int_or_none(meta.get("local_id"))
        frame_id = _parse_int_or_none(meta.get("frame_id"))
        if local_id is not None and local_id >= 1:
            return (alert.cam_id, local_id, frame_id)

        # MOD / ABANDONED_OBJECT fallback via owner_global_id (or global_id) active tracklet
        owner_gid = meta.get("owner_global_id")
        lookup_gid = owner_gid if isinstance(owner_gid, str) and owner_gid else alert.global_id
        if isinstance(lookup_gid, str) and lookup_gid and not lookup_gid.startswith("blob_"):
            ref = await asyncio.to_thread(
                self._store.find_tracklet_ref_for_global_id,
                lookup_gid,
                cam_id=alert.cam_id,
            )
            if ref is not None:
                return ref
        return None

    def _model_name_for_verdict(self) -> str:
        if self._config.provider == "gemini_decisions":
            return self._config.gemini_model.removeprefix("models/") or "gemini-decision-1"
        return self._config.openai_compat_model

    def _fallback_verdict(self, reason: str, ts_ms: int) -> Tier2VerdictSchema:
        return Tier2VerdictSchema(
            provider=self._config.provider,
            decision="fallback_local",
            model=self._model_name_for_verdict(),
            reason=reason,
            checked_ts_ms=ts_ms,
        )

    def _build_verdict_from_scores(
        self,
        *,
        p_real: float,
        p_auth: float,
        p_artifact: float,
        sev_choice: str,
        confidence: float,
        ts_ms: int,
    ) -> Tier2VerdictSchema:
        suppressed = (
            p_real < self._config.real_violation_threshold
            or p_auth >= self._config.auth_suppress_threshold
            or p_artifact >= self._config.artifact_suppress_threshold
            or sev_choice == "false_alarm"
        )
        return Tier2VerdictSchema(
            provider=self._config.provider,
            decision="suppressed" if suppressed else "confirmed",
            model=self._model_name_for_verdict(),
            noul=p_real,
            confidence=confidence,
            severity_choice=sev_choice,
            is_authorized_noul=p_auth,
            is_artifact_noul=p_artifact,
            checked_ts_ms=ts_ms,
        )

    async def _call_gemini_alert(
        self,
        client: httpx.AsyncClient,
        alert: AlertItem,
        crop_jpeg: bytes,
        ts_ms: int,
    ) -> Tier2VerdictSchema:
        if not self._config.gemini_api_key:
            return self._fallback_verdict("missing_gemini_api_key", ts_ms)

        model = self._config.gemini_model.removeprefix("models/") or "gemini-decision-1"
        url = f"{self._config.gemini_base_url.rstrip('/')}/v1beta/decisions"
        b64_img = base64.b64encode(crop_jpeg).decode("ascii")
        cls_name = str(alert.evidence_meta.get("cls_name") or "object")
        dwell = f"{alert.dwell_sec:.1f}s" if alert.dwell_sec is not None else "unknown"
        summary_text = (
            f"Verify Smart City alert rule={alert.rule_type}, cam={alert.cam_id}, "
            f"zone={alert.zone_id}, cls={cls_name}, dwell={dwell}."
        )
        payload = {
            "model": model,
            "input": [
                {"type": "text", "text": summary_text},
                {"type": "image", "data": b64_img, "mime_type": "image/jpeg"},
            ],
            "questions": {
                "is_real_violation": {
                    "type": "noul",
                    "instructions": (
                        f"Does the image crop show a genuine {alert.rule_type} violation "
                        f"by the {cls_name}?"
                    ),
                    "criteria": {
                        "true_description": "A real vehicle or person clearly exhibits the reported violation.",
                        "false_description": "Normal traffic/pedestrian activity, empty background, or non-violation.",
                    },
                },
                "is_authorized_or_emergency": {
                    "type": "noul",
                    "instructions": (
                        "Is the subject an authorized municipal, police, ambulance, fire, "
                        "or road-maintenance unit?"
                    ),
                    "criteria": {
                        "true_description": "Emergency/municipal markings, flashing lightbar, or authorized personnel.",
                        "false_description": "Civilian vehicle or unauthorized person.",
                    },
                },
                "is_weather_or_shadow_artifact": {
                    "type": "noul",
                    "instructions": (
                        "Is the detection primarily a shadow, headlight glare, rain reflection, "
                        "foliage, or camera artifact?"
                    ),
                    "criteria": {
                        "true_description": "Crop shows shadow, glare, reflection, or background noise instead of target.",
                        "false_description": "Crop clearly depicts a solid physical vehicle, person, or object.",
                    },
                },
                "severity": {
                    "type": "choice",
                    "instructions": "Classify operational severity of the incident shown in the crop.",
                    "criteria": {
                        "false_alarm": "No real violation or artifact/authorized exception.",
                        "low": "Minor low-risk violation with minimal obstruction.",
                        "medium": "Clear policy violation requiring operator review.",
                        "high": "High-risk intrusion, hazard, or unattended suspicious item.",
                    },
                },
            },
        }
        headers = {
            "x-goog-api-key": self._config.gemini_api_key,
            "Content-Type": "application/json",
        }
        try:
            resp = await client.post(url, json=payload, headers=headers)
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            return self._fallback_verdict(f"http_error:{exc}", ts_ms)

        if resp.status_code >= 400:
            return self._fallback_verdict(f"http_{resp.status_code}", ts_ms)
        try:
            data = resp.json()
        except ValueError:
            return self._fallback_verdict("invalid_json", ts_ms)

        if not isinstance(data, dict):
            return self._fallback_verdict("invalid_payload", ts_ms)
        feedback = data.get("prompt_feedback")
        if isinstance(feedback, dict) and feedback.get("block_reason"):
            return self._fallback_verdict(f"blocked:{feedback['block_reason']}", ts_ms)

        answers = data.get("answers")
        if not isinstance(answers, dict) or not answers:
            return self._fallback_verdict("empty_answers", ts_ms)

        real_ans = answers.get("is_real_violation")
        if not isinstance(real_ans, dict):
            return self._fallback_verdict("missing_is_real_violation", ts_ms)
        p_real = _parse_finite_prob(real_ans.get("noul"))
        if p_real is None:
            return self._fallback_verdict("missing_noul", ts_ms)

        auth_ans = answers.get("is_authorized_or_emergency")
        p_auth = _parse_finite_prob(auth_ans.get("noul")) if isinstance(auth_ans, dict) else 0.0
        art_ans = answers.get("is_weather_or_shadow_artifact")
        p_art = _parse_finite_prob(art_ans.get("noul")) if isinstance(art_ans, dict) else 0.0
        sev_ans = answers.get("severity")
        sev_choice = (
            str(sev_ans.get("choice") or "medium").strip().lower()
            if isinstance(sev_ans, dict)
            else "medium"
        )
        conf_val = _parse_finite_prob(real_ans.get("confidence"))
        if conf_val is None:
            conf_val = max(p_real, 1.0 - p_real)

        return self._build_verdict_from_scores(
            p_real=p_real,
            p_auth=0.0 if p_auth is None else p_auth,
            p_artifact=0.0 if p_art is None else p_art,
            sev_choice=sev_choice,
            confidence=conf_val,
            ts_ms=ts_ms,
        )

    async def _call_openai_compat_alert(
        self,
        client: httpx.AsyncClient,
        alert: AlertItem,
        crop_jpeg: bytes,
        ts_ms: int,
    ) -> Tier2VerdictSchema:
        base_url = (self._config.openai_compat_base_url or "").rstrip("/")
        url = f"{base_url}/chat/completions"
        b64_img = base64.b64encode(crop_jpeg).decode("ascii")
        cls_name = str(alert.evidence_meta.get("cls_name") or "object")
        payload = {
            "model": self._config.openai_compat_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Return ONLY valid JSON with keys: is_real_violation (float 0..1), "
                        "is_authorized_or_emergency (float 0..1), "
                        "is_weather_or_shadow_artifact (float 0..1), "
                        "severity ('false_alarm'|'low'|'medium'|'high'), confidence (float 0..1)."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Evaluate alert rule={alert.rule_type} cam={alert.cam_id} "
                                f"zone={alert.zone_id} cls={cls_name}."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                        },
                    ],
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self._config.openai_compat_api_key:
            headers["Authorization"] = f"Bearer {self._config.openai_compat_api_key}"
        try:
            resp = await client.post(url, json=payload, headers=headers)
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            return self._fallback_verdict(f"http_error:{exc}", ts_ms)

        if resp.status_code >= 400:
            return self._fallback_verdict(f"http_{resp.status_code}", ts_ms)
        try:
            data = resp.json()
            raw_content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            return self._fallback_verdict("invalid_openai_response", ts_ms)

        parsed = _extract_json_object(str(raw_content))
        if parsed is None:
            return self._fallback_verdict("invalid_openai_json_content", ts_ms)

        raw_real = parsed.get("is_real_violation")
        p_real = _parse_finite_prob(
            raw_real.get("noul") if isinstance(raw_real, dict) else raw_real
        )
        if p_real is None:
            return self._fallback_verdict("missing_is_real_violation", ts_ms)

        raw_auth = parsed.get("is_authorized_or_emergency")
        p_auth = _parse_finite_prob(
            raw_auth.get("noul") if isinstance(raw_auth, dict) else raw_auth
        )
        raw_art = parsed.get("is_weather_or_shadow_artifact")
        p_art = _parse_finite_prob(
            raw_art.get("noul") if isinstance(raw_art, dict) else raw_art
        )
        sev_choice = str(parsed.get("severity") or "medium").strip().lower()
        conf_val = _parse_finite_prob(parsed.get("confidence"))
        if conf_val is None:
            conf_val = max(p_real, 1.0 - p_real)

        return self._build_verdict_from_scores(
            p_real=p_real,
            p_auth=0.0 if p_auth is None else p_auth,
            p_artifact=0.0 if p_art is None else p_art,
            sev_choice=sev_choice,
            confidence=conf_val,
            ts_ms=ts_ms,
        )

    async def _persist_alert_verdict(
        self,
        alert_id: str,
        *,
        suppressed: bool,
        verdict: Tier2VerdictSchema,
        ts_ms: int,
    ) -> None:
        await asyncio.to_thread(
            self._store.apply_tier2_alert_verdict,
            alert_id,
            suppressed=suppressed,
            verdict_meta=verdict.model_dump(mode="json"),
            ts_ms=ts_ms,
        )

    async def verify_alert(self, alert: AlertItem) -> Tier2VerdictSchema:
        """Verify a single CONFIRMED alert asynchronously and persist verdict (fail-open)."""
        ts_ms = _now_ms()
        try:
            self.validate_privacy()
        except AppError as exc:
            self._logger.warning(
                exc.message,
                cam_id=alert.cam_id,
                error_code=ErrorCode.CV_CLOUD_001,
                context={"alert_id": alert.alert_id},
            )
            verdict = self._fallback_verdict(f"{ErrorCode.CV_CLOUD_001.value}:{exc.message}", ts_ms)
            await self._persist_alert_verdict(
                alert.alert_id,
                suppressed=False,
                verdict=verdict,
                ts_ms=ts_ms,
            )
            return verdict

        crop_ref = await self._resolve_alert_crop_ref(alert)
        if crop_ref is None:
            verdict = self._fallback_verdict("no_tracklet_crop_ref", ts_ms)
            await self._persist_alert_verdict(
                alert.alert_id,
                suppressed=False,
                verdict=verdict,
                ts_ms=ts_ms,
            )
            return verdict

        client, should_close = await self._with_client()
        try:
            crop_cam, crop_lid, crop_fid = crop_ref
            crop_jpeg = await self._fetch_crop_jpeg(client, crop_cam, crop_lid, crop_fid)
            if crop_jpeg is None:
                verdict = self._fallback_verdict("crop_unavailable", ts_ms)
            elif self._config.provider == "gemini_decisions":
                verdict = await self._call_gemini_alert(client, alert, crop_jpeg, ts_ms)
            else:
                verdict = await self._call_openai_compat_alert(client, alert, crop_jpeg, ts_ms)
        finally:
            if should_close:
                await client.aclose()

        suppressed = verdict.decision == "suppressed"
        await self._persist_alert_verdict(
            alert.alert_id,
            suppressed=suppressed,
            verdict=verdict,
            ts_ms=ts_ms,
        )
        return verdict

    async def _call_gemini_tiebreak(
        self,
        client: httpx.AsyncClient,
        cand: AmbiguousMTMCCandidate,
        src_jpeg: bytes,
        dst_jpeg: bytes,
    ) -> float | None:
        if not self._config.gemini_api_key:
            return None
        model = self._config.gemini_model.removeprefix("models/") or "gemini-decision-1"
        url = f"{self._config.gemini_base_url.rstrip('/')}/v1beta/decisions"
        src_b64 = base64.b64encode(src_jpeg).decode("ascii")
        dst_b64 = base64.b64encode(dst_jpeg).decode("ascii")
        payload = {
            "model": model,
            "input": [
                {
                    "type": "text",
                    "text": (
                        f"Compare tracklet {cand.source_cam_id}:{cand.source_local_id} "
                        f"({cand.source_global_id}) and {cand.target_cam_id}:{cand.target_local_id} "
                        f"({cand.target_global_id}), reid_cos={cand.score:.3f}, reason={cand.reason}."
                    ),
                },
                {"type": "image", "data": src_b64, "mime_type": "image/jpeg"},
                {"type": "image", "data": dst_b64, "mime_type": "image/jpeg"},
            ],
            "questions": {
                "same_entity": {
                    "type": "noul",
                    "instructions": (
                        "Do both image crops depict the exact same vehicle or person?"
                    ),
                    "criteria": {
                        "true_description": "Both crops show the exact same individual vehicle or person.",
                        "false_description": "The crops depict two different objects or identities.",
                    },
                }
            },
        }
        headers = {
            "x-goog-api-key": self._config.gemini_api_key,
            "Content-Type": "application/json",
        }
        try:
            resp = await client.post(url, json=payload, headers=headers)
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, OSError):
            return None
        if resp.status_code >= 400:
            return None
        try:
            data = resp.json()
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        feedback = data.get("prompt_feedback")
        if isinstance(feedback, dict) and feedback.get("block_reason"):
            return None
        answers = data.get("answers")
        if not isinstance(answers, dict):
            return None
        same_ans = answers.get("same_entity")
        if not isinstance(same_ans, dict):
            return None
        # CRITICAL: Use .noul (P(true)), NEVER .confidence!
        return _parse_finite_prob(same_ans.get("noul"))

    async def _call_openai_compat_tiebreak(
        self,
        client: httpx.AsyncClient,
        cand: AmbiguousMTMCCandidate,
        src_jpeg: bytes,
        dst_jpeg: bytes,
    ) -> float | None:
        base_url = (self._config.openai_compat_base_url or "").rstrip("/")
        url = f"{base_url}/chat/completions"
        src_b64 = base64.b64encode(src_jpeg).decode("ascii")
        dst_b64 = base64.b64encode(dst_jpeg).decode("ascii")
        payload = {
            "model": self._config.openai_compat_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "Return ONLY JSON with key same_entity (float 0..1).",
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Compare {cand.source_cam_id}:{cand.source_local_id} and "
                                f"{cand.target_cam_id}:{cand.target_local_id} (same physical object?)."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{src_b64}"},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{dst_b64}"},
                        },
                    ],
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self._config.openai_compat_api_key:
            headers["Authorization"] = f"Bearer {self._config.openai_compat_api_key}"
        try:
            resp = await client.post(url, json=payload, headers=headers)
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, OSError):
            return None
        if resp.status_code >= 400:
            return None
        try:
            data = resp.json()
            raw_content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            return None
        parsed = _extract_json_object(str(raw_content))
        if parsed is None:
            return None
        raw_same = parsed.get("same_entity")
        return _parse_finite_prob(
            raw_same.get("noul") if isinstance(raw_same, dict) else raw_same
        )

    async def evaluate_ambiguous_candidate(
        self, cand: AmbiguousMTMCCandidate
    ) -> GlobalIDMergedEvent | None:
        """Evaluate an ambiguous MTMC pair and retroactively merge if noul & ST graph allow."""
        try:
            self.validate_privacy()
        except AppError as exc:
            self._logger.warning(
                exc.message,
                cam_id=cand.source_cam_id,
                error_code=ErrorCode.CV_CLOUD_001,
                context={
                    "source_gid": cand.source_global_id,
                    "target_gid": cand.target_global_id,
                },
            )
            return None

        src_gid = await asyncio.to_thread(self._store.resolve_global_id, cand.source_global_id)
        dst_gid = await asyncio.to_thread(self._store.resolve_global_id, cand.target_global_id)
        if src_gid == dst_gid:
            return None

        client, should_close = await self._with_client()
        try:
            src_jpeg = await self._fetch_crop_jpeg(
                client, cand.source_cam_id, cand.source_local_id, cand.source_frame_id
            )
            dst_jpeg = await self._fetch_crop_jpeg(
                client, cand.target_cam_id, cand.target_local_id, cand.target_frame_id
            )
            if src_jpeg is None or dst_jpeg is None:
                return None

            if self._config.provider == "gemini_decisions":
                p_same = await self._call_gemini_tiebreak(client, cand, src_jpeg, dst_jpeg)
            else:
                p_same = await self._call_openai_compat_tiebreak(client, cand, src_jpeg, dst_jpeg)
        finally:
            if should_close:
                await client.aclose()

        if p_same is None or p_same < self._config.tiebreak_accept_threshold:
            return None

        st_graph = self._store.get_st_graph()
        return await asyncio.to_thread(
            self._store.apply_retroactive_merge,
            src_gid,
            dst_gid,
            confidence=p_same,
            ts_ms=_now_ms(),
            st_graph=st_graph,
        )
