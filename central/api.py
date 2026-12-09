"""FastAPI application factory for Central Server REST, Prometheus metrics, and WebSocket."""

from __future__ import annotations

import asyncio
import math
import os
import re
import resource
import sys
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal, cast
from urllib.parse import quote, urlsplit

import httpx
import websockets
from fastapi import FastAPI, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from analytics.rules import RuleEngine, load_rule_config
from analytics.state_machine import AlertRecord, RuleEngineConfig
from central.cloud_sync import CloudSyncBridge, CloudSyncConfig
from central.consumer import CentralNATSConsumer
from central.db import WarmDatabase
from central.otlp_exporter import GrafanaOtlpConfig, GrafanaOtlpExporter
from central.store import TrackStore
from central.verifier import (
    DecisionVerifier,
    DecisionVerifierConfig,
    PrivacyMode,
    VerifierProvider,
)
from central.webhooks import WebhookDispatcher
from common.errors import ERROR_META, AppError, ErrorCode
from common.logging import get_logger
from common.schemas import (
    AbandonedCandidateBatchRequest,
    AlertItem,
    AlertPatchRequest,
    AlertRuleType,
    AlertsListResponse,
    AlertState,
    CameraROIsUpdateRequest,
    CameraROIsUpdateResponse,
    ErrorDetail,
    ErrorEnvelope,
    GlobalTrackDetailResponse,
    GlobalTracksResponse,
    HealthResponse,
    ReIDSearchRequest,
    ReIDSearchResponse,
    TopologyResponse,
    UIConfigResponse,
)
from tracking.mtmc import (
    CameraTopology,
    InMemoryVectorGallery,
    OnlineAssociatorConfig,
    OnlineMTMCAssociator,
    QdrantVectorGallery,
    SpatioTemporalGraph,
)

_WS_INTERVAL_SEC = 0.2
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_GO2RTC_SRC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_VALID_ALERT_RULE_TYPES: frozenset[str] = frozenset(
    {"ILLEGAL_PARKING", "INTRUSION", "LOITERING", "ABANDONED_OBJECT"}
)
_VALID_ALERT_STATES: frozenset[str] = frozenset(
    {"CONFIRMED", "ACKED", "FALSE_POSITIVE", "RESOLVED"}
)
_MATCH_LATENCY_MS_BUCKETS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 250.0, 500.0)
_KEYFRAME_PROCESS_DURATION_S_BUCKETS = (
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.035,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    1.0,
)


def read_process_rss_mb() -> float:
    """Measure process RSS in MiB via /proc/self/statm with resource.getrusage fallback."""
    try:
        parts = Path("/proc/self/statm").read_text(encoding="utf-8").strip().split()
        if len(parts) >= 2:
            rss_pages = int(parts[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (rss_pages * page_size) / (1024.0 * 1024.0)
    except (OSError, ValueError):
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return float(usage.ru_maxrss) / (1024.0 * 1024.0)
    return float(usage.ru_maxrss) / 1024.0


def _env_str(name: str, default: str | None = None) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name)
    if raw is None:
        return default
    lowered = raw.lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean environment variable {name}={raw!r}")


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    if raw is None:
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name)
    if raw is None:
        return default
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Invalid non-finite float environment variable {name}={raw!r}")
    return val


def _make_trace_id(request: Request) -> str:
    trace_id = getattr(request.state, "trace_id", None)
    return trace_id if isinstance(trace_id, str) and trace_id else f"tr_{uuid.uuid4().hex[:8]}"


def _build_error_response(
    *,
    status_code: int,
    code: ErrorCode,
    message: str,
    trace_id: str,
    details: dict[str, object] | None = None,
) -> JSONResponse:
    meta = ERROR_META[code]
    envelope = ErrorEnvelope(
        error=ErrorDetail(
            code=code,
            message=message,
            severity=meta.severity,
            retryable=meta.retryable,
            trace_id=trace_id,
            details=details or {},
        )
    )
    return JSONResponse(status_code=status_code, content=envelope.model_dump(mode="json"))


def create_app(
    nats_url: str = "nats://localhost:4222",
    stream_name: str = "MTMC",
    subject_prefix: str = "mtmc",
    track_ttl_ms: int = 60_000,
    cleanup_interval_sec: float = 5.0,
    enable_nats: bool = True,
    topology_path: Path | str | None = None,
    qdrant_url: str | None = None,
    enable_mtmc: bool = False,
    associator: OnlineMTMCAssociator | None = None,
    offload_blocking: bool | None = None,
    st_d_max_nominal_m: float = 2.5,
    st_d_max_occluded_m: float = 4.5,
    mtmc_tau_online: float = 0.45,
    enable_rules: bool = True,
    rules_config_path: Path | str | None = None,
    sqlite_path: Path | str | None = None,
    webhook_urls: Sequence[str] | None = None,
    webhook_secret: str | None = None,
    webhook_transport: httpx.AsyncBaseTransport | None = None,
    verifier_config: DecisionVerifierConfig | None = None,
    verifier_transport: httpx.AsyncBaseTransport | None = None,
    go2rtc_internal_url: str = "http://go2rtc:1984",
    go2rtc_public_url: str = "/go2rtc",
    go2rtc_transport: httpx.AsyncBaseTransport | None = None,
    cloud_sync_config: CloudSyncConfig | None = None,
    cloud_sync_transport: httpx.AsyncBaseTransport | None = None,
    cloud_sync_crop_transport: httpx.AsyncBaseTransport | None = None,
    otlp_config: GrafanaOtlpConfig | None = None,
    otlp_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create an isolated Central Server FastAPI instance with its own store, MTMC, and metrics."""
    if not math.isfinite(cleanup_interval_sec) or cleanup_interval_sec <= 0.0:
        raise ValueError(
            f"cleanup_interval_sec must be finite and > 0, got {cleanup_interval_sec!r}"
        )
    logger = get_logger("central.api")
    registry = CollectorRegistry()
    match_latency_ms = Histogram(
        "central_match_latency_ms",
        "Latency in milliseconds to process central tracklet updates",
        buckets=_MATCH_LATENCY_MS_BUCKETS,
        registry=registry,
    )
    keyframe_process_duration_seconds = Histogram(
        "mtmc_keyframe_process_duration_seconds",
        "Processing duration in seconds for tracklet.keyframe events",
        buckets=_KEYFRAME_PROCESS_DURATION_S_BUCKETS,
        registry=registry,
    )
    active_global_tracks = Gauge(
        "active_global_tracks",
        "Current count of active global tracks in TrackStore",
        registry=registry,
    )
    central_rss_mb_gauge = Gauge(
        "central_rss_mb",
        "Current Central Server process resident set size (RSS) in MiB",
        registry=registry,
    )
    nats_messages_consumed_total = Counter(
        "nats_messages_consumed_total",
        "Total number of NATS messages consumed by Central Server",
        registry=registry,
    )
    central_alerts_total = Counter(
        "central_alerts_total",
        "Total number of Smart City alerts confirmed by RuleEngine",
        registry=registry,
    )
    central_false_positives_total = Counter(
        "central_false_positives_total",
        "Total number of alerts marked as false positive by operators",
        registry=registry,
    )
    central_rule_storm_mutes_total = Counter(
        "central_rule_storm_mutes_total",
        "Total number of camera alert storm auto-mute activations",
        registry=registry,
    )
    central_webhook_failures_total = Counter(
        "central_webhook_failures_total",
        "Total number of webhook alert deliveries that failed after retries",
        registry=registry,
    )
    cloud_sync_delivered_gauge = Gauge(
        "cloud_sync_delivered_total",
        "Total number of CloudSyncBridge event deliveries accepted by Cloudflare Worker",
        registry=registry,
    )
    cloud_sync_failed_gauge = Gauge(
        "cloud_sync_failed_total",
        "Total number of CloudSyncBridge event deliveries that failed after retries",
        registry=registry,
    )

    topology: CameraTopology | None = None
    if topology_path is not None:
        topology = CameraTopology.from_yaml(topology_path)
    elif associator is not None and associator.st_graph.topology is not None:
        topology = associator.st_graph.topology

    # Load rule config before opening SQLite/Qdrant so missing explicit YAML fails closed early.
    rule_cfg = (
        load_rule_config(rules_config_path)
        if rules_config_path is not None
        else RuleEngineConfig()
    )

    resolved_associator = associator
    owned_qdrant_gallery: QdrantVectorGallery | None = None
    if resolved_associator is None and (enable_mtmc or qdrant_url is not None):
        st_graph = SpatioTemporalGraph(
            topology=topology,
            d_max_nominal_m=st_d_max_nominal_m,
            d_max_occluded_m=st_d_max_occluded_m,
        )
        if qdrant_url is not None:
            owned_qdrant_gallery = QdrantVectorGallery(
                url=qdrant_url, logger=logger, auto_connect=True
            )
            gallery = owned_qdrant_gallery
        else:
            gallery = InMemoryVectorGallery()
        resolved_associator = OnlineMTMCAssociator(
            st_graph=st_graph,
            gallery=gallery,
            config=OnlineAssociatorConfig(tau_online=mtmc_tau_online),
            logger=logger,
        )

    db = WarmDatabase(sqlite_path if sqlite_path is not None else ":memory:")

    def _on_storm_muted(_cam_id: str) -> None:
        central_rule_storm_mutes_total.inc()

    rule_engine: RuleEngine | None = None
    if enable_rules:
        rule_engine = RuleEngine(rule_cfg, on_storm_muted=_on_storm_muted)
        # Overlay persisted SQLite camera ROIs on top of YAML defaults (empty [] wins too).
        for persisted_cam_id, persisted_rois in db.load_all_camera_rois().items():
            rule_engine.set_camera_rois(persisted_cam_id, persisted_rois)

    webhook_dispatcher = WebhookDispatcher(
        list(webhook_urls or ()),
        secret=webhook_secret,
        transport=webhook_transport,
        on_failure=lambda _alert_id: central_webhook_failures_total.inc(),
        logger=logger,
    )

    def _on_alerts(alerts: list[AlertRecord]) -> None:
        for rec in alerts:
            central_alerts_total.inc()
            if webhook_dispatcher.has_active_targets and not webhook_dispatcher.enqueue(rec):
                central_webhook_failures_total.inc()
                logger.warning(
                    "Webhook alert delivery dropped (queue full or stopping)",
                    cam_id=rec.cam_id,
                    error_code=ErrorCode.CV_RULE_003,
                    context={"alert_id": rec.alert_id},
                )

    resolved_offload = (
        (enable_mtmc or qdrant_url is not None or associator is not None)
        if offload_blocking is None
        else bool(offload_blocking)
    )

    store = TrackStore(
        track_ttl_ms=track_ttl_ms,
        associator=resolved_associator,
        topology=topology,
        rule_engine=rule_engine,
        db=db,
        on_alerts=_on_alerts,
    )
    verifier = DecisionVerifier(
        store=store,
        config=verifier_config,
        transport=verifier_transport,
        logger=logger,
    )
    cloud_sync = CloudSyncBridge(
        config=cloud_sync_config,
        store=store,
        transport=cloud_sync_transport,
        crop_transport=cloud_sync_crop_transport,
        logger=logger,
    )
    if cloud_sync.enabled:
        store.set_cloud_callbacks(
            on_alert=cloud_sync.enqueue_alert,
            on_track_closed=cloud_sync.enqueue_track_closed,
            on_track_merged=cloud_sync.enqueue_track_merged,
            on_topology=cloud_sync.enqueue_topology,
        )

    def _collect_otlp_snapshot() -> dict[str, int | float]:
        active_count = store.active_count
        rss_mb = read_process_rss_mb()
        delivered = cloud_sync.delivered_count
        failed = cloud_sync.failed_count
        active_global_tracks.set(active_count)
        central_rss_mb_gauge.set(rss_mb)
        cloud_sync_delivered_gauge.set(delivered)
        cloud_sync_failed_gauge.set(failed)
        return {
            "active_global_tracks": int(active_count),
            "gallery_size": int(store.gallery_size),
            "central_alerts_total": int(central_alerts_total._value.get()),
            "central_false_positives_total": int(central_false_positives_total._value.get()),
            "central_rule_storm_mutes_total": int(central_rule_storm_mutes_total._value.get()),
            "central_webhook_failures_total": int(central_webhook_failures_total._value.get()),
            "nats_messages_consumed_total": int(nats_messages_consumed_total._value.get()),
            "central_rss_mb": float(rss_mb),
            "cloud_sync_delivered_total": int(delivered),
            "cloud_sync_failed_total": int(failed),
        }

    otlp_exporter = GrafanaOtlpExporter(
        config=otlp_config,
        snapshot_fn=_collect_otlp_snapshot,
        transport=otlp_transport,
        logger=logger,
    )
    go2rtc_base_url = go2rtc_internal_url.strip().rstrip("/")
    consumer = CentralNATSConsumer(
        store=store,
        nats_url=nats_url,
        stream_name=stream_name,
        subject_prefix=subject_prefix,
        logger=logger,
        match_latency_hist=match_latency_ms,
        active_tracks_gauge=active_global_tracks,
        consumed_counter=nats_messages_consumed_total,
        offload_blocking=resolved_offload,
        keyframe_process_duration_hist=keyframe_process_duration_seconds,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        stop_event = asyncio.Event()
        app_instance.state.stop_event = stop_event
        app_instance.state.go2rtc_client = httpx.AsyncClient(
            timeout=5.0,
            transport=go2rtc_transport,
        )

        async def _cleanup_loop() -> None:
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=cleanup_interval_sec)
                    return
                except TimeoutError:
                    pass
                if resolved_offload:
                    await asyncio.to_thread(store.evict_expired)
                    if not await asyncio.to_thread(lambda: store.gallery_healthy):
                        await asyncio.to_thread(store.reconcile_gallery)
                else:
                    store.evict_expired()
                    if not store.gallery_healthy:
                        store.reconcile_gallery()
                active_global_tracks.set(store.active_count)

        cleanup_task = asyncio.create_task(_cleanup_loop())
        try:
            if enable_nats:
                await consumer.start()
            # Start WebhookDispatcher, DecisionVerifier, CloudSyncBridge & OTLP exporter
            # strictly AFTER consumer.start() to preserve M1-M4 task count invariants.
            await webhook_dispatcher.start()
            await verifier.start()
            await cloud_sync.start()
            if cloud_sync.enabled:
                if resolved_offload:
                    topo_snapshot = await asyncio.to_thread(store.get_topology_response)
                else:
                    topo_snapshot = store.get_topology_response()
                cloud_sync.enqueue_topology(topo_snapshot)
            await otlp_exporter.start()
            yield
        finally:
            try:
                stop_event.set()
                cleanup_task.cancel()
                try:
                    await cleanup_task
                except asyncio.CancelledError:
                    pass
            finally:
                try:
                    if enable_nats:
                        await consumer.stop()
                finally:
                    with suppress(Exception):
                        await verifier.stop()
                    with suppress(Exception):
                        await webhook_dispatcher.stop()
                    with suppress(Exception):
                        await otlp_exporter.stop()
                    with suppress(Exception):
                        await cloud_sync.stop()
                    go2rtc_client = getattr(app_instance.state, "go2rtc_client", None)
                    if go2rtc_client is not None:
                        app_instance.state.go2rtc_client = None
                        with suppress(Exception):
                            await go2rtc_client.aclose()
                    if owned_qdrant_gallery is not None:
                        with suppress(Exception):
                            owned_qdrant_gallery.close()
                    with suppress(Exception):
                        db.close()

    app_instance = FastAPI(title="Edge-MTMC Central Server", version="0.1.0", lifespan=lifespan)
    app_instance.state.store = store
    app_instance.state.consumer = consumer
    app_instance.state.associator = resolved_associator
    app_instance.state.topology = topology
    app_instance.state.rule_engine = rule_engine
    app_instance.state.db = db
    app_instance.state.webhook_dispatcher = webhook_dispatcher
    app_instance.state.verifier = verifier
    app_instance.state.cloud_sync = cloud_sync
    app_instance.state.otlp_exporter = otlp_exporter
    app_instance.state.go2rtc_internal_url = go2rtc_base_url
    app_instance.state.go2rtc_public_url = go2rtc_public_url
    app_instance.state.go2rtc_client = None
    app_instance.state.enable_rules = bool(enable_rules)
    app_instance.state.registry = registry
    app_instance.state.stop_event = None
    app_instance.state.metrics = {
        "central_match_latency_ms": match_latency_ms,
        "mtmc_keyframe_process_duration_seconds": keyframe_process_duration_seconds,
        "active_global_tracks": active_global_tracks,
        "central_rss_mb": central_rss_mb_gauge,
        "nats_messages_consumed_total": nats_messages_consumed_total,
        "central_alerts_total": central_alerts_total,
        "central_false_positives_total": central_false_positives_total,
        "central_rule_storm_mutes_total": central_rule_storm_mutes_total,
        "central_webhook_failures_total": central_webhook_failures_total,
        "cloud_sync_delivered_total": cloud_sync_delivered_gauge,
        "cloud_sync_failed_total": cloud_sync_failed_gauge,
    }

    if _STATIC_DIR.is_dir():
        app_instance.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app_instance.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        status_code = exc.meta.http_status if exc.meta.http_status is not None else 500
        return _build_error_response(
            status_code=status_code,
            code=exc.code,
            message=exc.message,
            trace_id=_make_trace_id(request),
            details=exc.details,
        )

    @app_instance.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return _build_error_response(
            status_code=400,
            code=ErrorCode.CV_API_001,
            message="Invalid request parameters",
            trace_id=_make_trace_id(request),
            details={"errors": jsonable_encoder(exc.errors())},
        )

    @app_instance.get("/health", response_model=HealthResponse)
    async def health() -> JSONResponse:
        nats_connected = consumer.is_connected
        active_count = store.active_count
        if resolved_offload:
            gallery_size, gallery_healthy = await asyncio.to_thread(store.gallery_status)
        else:
            gallery_size, gallery_healthy = store.gallery_status()
        rss_mb = read_process_rss_mb()
        active_global_tracks.set(active_count)
        central_rss_mb_gauge.set(rss_mb)
        is_ok = nats_connected and gallery_healthy
        status_str: Literal["ok", "degraded"] = "ok" if is_ok else "degraded"
        http_status = 200 if is_ok else 503
        payload = HealthResponse(
            status=status_str,
            nats_connected=nats_connected,
            active_global_tracks=active_count,
            gallery_size=gallery_size,
            central_rss_mb=rss_mb,
        )
        return JSONResponse(status_code=http_status, content=payload.model_dump(mode="json"))

    @app_instance.get("/metrics")
    async def metrics() -> Response:
        active_global_tracks.set(store.active_count)
        central_rss_mb_gauge.set(read_process_rss_mb())
        cloud_sync_delivered_gauge.set(cloud_sync.delivered_count)
        cloud_sync_failed_gauge.set(cloud_sync.failed_count)
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app_instance.get("/api/v1/tracks/global", response_model=GlobalTracksResponse)
    async def get_global_tracks(
        status: str = Query(default="active"),
        cls: str | None = Query(default=None),
        since_ms: int | None = Query(default=None, ge=0),
    ) -> GlobalTracksResponse:
        tracks = store.query_tracks(status=status, cls=cls, since_ms=since_ms)
        return GlobalTracksResponse(tracks=tracks)

    @app_instance.get("/api/v1/tracks/global/{global_id}", response_model=GlobalTrackDetailResponse)
    async def get_global_track_detail(global_id: str) -> GlobalTrackDetailResponse:
        return store.get_global_track_detail(global_id)

    @app_instance.post("/api/v1/search/reid", response_model=ReIDSearchResponse)
    async def search_reid(req: ReIDSearchRequest) -> ReIDSearchResponse:
        if resolved_offload:
            return await asyncio.to_thread(store.search_reid, req)
        return store.search_reid(req)

    @app_instance.get("/", include_in_schema=False)
    @app_instance.get("/ui", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        index_file = _STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise AppError(ErrorCode.CV_API_002, "Dashboard UI asset not found")
        return FileResponse(index_file, media_type="text/html")

    @app_instance.get("/api/v1/ui/config", response_model=UIConfigResponse)
    async def get_ui_config() -> UIConfigResponse:
        return UIConfigResponse(
            go2rtc_url=go2rtc_public_url,
            tier2_verifier_enabled=verifier.enabled,
            tier2_provider=verifier.provider if verifier.enabled else None,
            privacy_mode=verifier.privacy_mode,
        )

    @app_instance.get("/go2rtc/api/frame.jpeg")
    async def proxy_go2rtc_frame(
        request: Request,
        src: str = Query(..., min_length=1, max_length=64),
    ) -> Response:
        if not _GO2RTC_SRC_RE.match(src):
            raise AppError(
                ErrorCode.CV_API_001,
                f"Invalid stream src {src!r}",
                details={"src": src},
            )
        client: httpx.AsyncClient | None = getattr(app_instance.state, "go2rtc_client", None)
        close_after = False
        if client is None:
            client = httpx.AsyncClient(timeout=5.0, transport=go2rtc_transport)
            close_after = True
        try:
            upstream_url = f"{go2rtc_base_url}/api/frame.jpeg"
            resp = await client.get(upstream_url, params={"src": src})
            if resp.status_code == 404:
                return _build_error_response(
                    status_code=404,
                    code=ErrorCode.CV_API_002,
                    message=f"go2rtc stream {src!r} not found",
                    trace_id=_make_trace_id(request),
                    details={"src": src},
                )
            if resp.status_code >= 400:
                return _build_error_response(
                    status_code=502,
                    code=ErrorCode.CV_API_004,
                    message=f"go2rtc upstream returned HTTP {resp.status_code}",
                    trace_id=_make_trace_id(request),
                    details={"src": src, "upstream_status": resp.status_code},
                )
            content_type = resp.headers.get("content-type", "")
            if not content_type.lower().startswith("image/"):
                return _build_error_response(
                    status_code=502,
                    code=ErrorCode.CV_API_004,
                    message=f"go2rtc upstream returned unexpected content-type {content_type!r}",
                    trace_id=_make_trace_id(request),
                    details={"src": src, "content_type": content_type},
                )
            return Response(
                content=resp.content,
                status_code=200,
                media_type=content_type,
                headers={"Cache-Control": "no-store"},
            )
        except (httpx.HTTPError, OSError) as exc:
            return _build_error_response(
                status_code=503,
                code=ErrorCode.CV_API_004,
                message=f"go2rtc upstream unreachable: {exc}",
                trace_id=_make_trace_id(request),
                details={"src": src},
            )
        finally:
            if close_after:
                await client.aclose()

    @app_instance.websocket("/go2rtc/api/ws")
    async def proxy_go2rtc_ws(
        websocket: WebSocket,
        src: str | None = Query(default=None),
    ) -> None:
        if src is not None and not _GO2RTC_SRC_RE.match(src):
            await websocket.close(code=1008)
            return

        parsed = urlsplit(go2rtc_base_url)
        ws_scheme = "wss" if parsed.scheme.lower() == "https" else "ws"
        upstream_url = f"{ws_scheme}://{parsed.netloc}{parsed.path}/api/ws"
        if src is not None:
            upstream_url = f"{upstream_url}?src={quote(src, safe='')}"

        await websocket.accept()
        try:
            async with websockets.connect(upstream_url, open_timeout=3.0) as upstream_ws:
                async def _client_to_upstream() -> None:
                    while True:
                        msg = await websocket.receive()
                        msg_type = msg.get("type")
                        if msg_type == "websocket.disconnect":
                            return
                        if msg.get("text") is not None:
                            await upstream_ws.send(msg["text"])
                        elif msg.get("bytes") is not None:
                            await upstream_ws.send(msg["bytes"])

                async def _upstream_to_client() -> None:
                    async for data in upstream_ws:
                        if isinstance(data, bytes):
                            await websocket.send_bytes(data)
                        else:
                            await websocket.send_text(str(data))

                c2u = asyncio.create_task(_client_to_upstream())
                u2c = asyncio.create_task(_upstream_to_client())
                done, pending = await asyncio.wait(
                    {c2u, u2c},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                for task in done:
                    with suppress(WebSocketDisconnect, websockets.WebSocketException, RuntimeError):
                        task.result()
                with suppress(Exception):
                    await websocket.close()
        except (
            WebSocketDisconnect,
            websockets.WebSocketException,
            OSError,
            TimeoutError,
            RuntimeError,
        ):
            with suppress(Exception):
                await websocket.close(code=1013)

    @app_instance.get("/api/v1/cameras/topology", response_model=TopologyResponse)
    async def get_cameras_topology() -> TopologyResponse:
        return store.get_topology_response()

    @app_instance.put("/api/v1/cameras/{cam_id}/rois", response_model=CameraROIsUpdateResponse)
    async def put_camera_rois(
        cam_id: str, req: CameraROIsUpdateRequest
    ) -> CameraROIsUpdateResponse:
        if resolved_offload:
            saved_rois = await asyncio.to_thread(store.set_camera_rois, cam_id, req.rois)
        else:
            saved_rois = store.set_camera_rois(cam_id, req.rois)
        return CameraROIsUpdateResponse(cam_id=cam_id, rois=saved_rois)

    @app_instance.get("/api/v1/alerts", response_model=AlertsListResponse)
    async def get_alerts(
        rule_type: str | None = Query(default=None),
        state: str | None = Query(default=None),
        cam_id: str | None = Query(default=None),
        global_id: str | None = Query(default=None),
        since_ms: int | None = Query(default=None, ge=0),
        limit: int = Query(default=200, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> AlertsListResponse:
        if rule_type is not None and rule_type not in _VALID_ALERT_RULE_TYPES:
            raise AppError(
                ErrorCode.CV_API_001,
                f"Invalid rule_type {rule_type!r}",
                details={"rule_type": rule_type},
            )
        if state is not None and state not in _VALID_ALERT_STATES:
            raise AppError(
                ErrorCode.CV_API_001,
                f"Invalid state {state!r}",
                details={"state": state},
            )
        alerts, total_count = store.list_alerts(
            rule_type=cast(AlertRuleType | None, rule_type),
            state=cast(AlertState | None, state),
            cam_id=cam_id,
            global_id=global_id,
            since_ms=since_ms,
            limit=limit,
            offset=offset,
        )
        return AlertsListResponse(alerts=alerts, total=total_count)

    @app_instance.patch("/api/v1/alerts/{alert_id}", response_model=AlertItem)
    async def patch_alert(alert_id: str, req: AlertPatchRequest) -> AlertItem:
        if resolved_offload:
            updated, prev_state = await asyncio.to_thread(
                store.patch_alert, alert_id, req.action, note=req.note
            )
        else:
            updated, prev_state = store.patch_alert(alert_id, req.action, note=req.note)
        if prev_state != "FALSE_POSITIVE" and updated.state == "FALSE_POSITIVE":
            central_false_positives_total.inc()
        return updated

    @app_instance.post("/api/v1/analytics/candidates", response_model=AlertsListResponse)
    async def post_abandoned_candidates(
        req: AbandonedCandidateBatchRequest,
    ) -> AlertsListResponse:
        if resolved_offload:
            alerts = await asyncio.to_thread(
                store.evaluate_abandoned_candidates,
                req.cam_id,
                req.ts_ms,
                req.candidates,
            )
        else:
            alerts = store.evaluate_abandoned_candidates(
                req.cam_id, req.ts_ms, req.candidates
            )
        return AlertsListResponse(alerts=alerts, total=len(alerts))

    @app_instance.websocket("/ws/live-map")
    async def ws_live_map(websocket: WebSocket) -> None:
        stop_event: asyncio.Event | None = app_instance.state.stop_event
        last_seq = store.latest_alert_seq()
        try:
            await websocket.accept()
            while stop_event is None or not stop_event.is_set():
                snapshot, last_seq = store.build_ws_snapshot_with_cursor(last_seq)
                await websocket.send_json(snapshot.model_dump(mode="json"))
                if stop_event is None:
                    await asyncio.sleep(_WS_INTERVAL_SEC)
                else:
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=_WS_INTERVAL_SEC)
                        return
                    except TimeoutError:
                        continue
        except (WebSocketDisconnect, RuntimeError, OSError):
            return

    return app_instance


def create_app_from_env() -> FastAPI:
    """Build a Central Server FastAPI instance configured from environment variables."""
    enable_mtmc = _env_bool("ENABLE_MTMC", False)
    raw_webhook_urls = _env_str("ALERT_WEBHOOK_URLS", None)
    webhook_urls = (
        [u.strip() for u in raw_webhook_urls.split(",") if u.strip()]
        if raw_webhook_urls is not None
        else None
    )
    raw_provider = _env_str("DECISION_VERIFIER_PROVIDER", "gemini_decisions") or "gemini_decisions"
    if raw_provider not in ("gemini_decisions", "openai_compat"):
        raise ValueError(f"Unsupported DECISION_VERIFIER_PROVIDER={raw_provider!r}")
    raw_privacy = _env_str("PRIVACY_MODE", "strict") or "strict"
    if raw_privacy not in ("strict", "balanced"):
        raise ValueError(f"Unsupported PRIVACY_MODE={raw_privacy!r}")
    privacy_mode = cast(PrivacyMode, raw_privacy)
    allow_public_demo = _env_bool("ALLOW_PUBLIC_DEMO_VERIFIER", False)
    edge_crop_urls = _env_str("EDGE_CROP_URLS", None)
    edge_crop_token = _env_str("EDGE_CROP_TOKEN", None)

    verifier_cfg = DecisionVerifierConfig(
        enabled=_env_bool("ENABLE_DECISION_VERIFIER", False),
        provider=cast(VerifierProvider, raw_provider),
        gemini_api_key=_env_str("GEMINI_API_KEY", None),
        gemini_base_url=(
            _env_str("GEMINI_DECISIONS_BASE_URL", "https://generativelanguage.googleapis.com")
            or "https://generativelanguage.googleapis.com"
        ),
        gemini_is_free_tier=_env_bool("GEMINI_IS_FREE_TIER", True),
        openai_compat_base_url=_env_str("OPENAI_COMPAT_BASE_URL", None),
        openai_compat_model=_env_str("OPENAI_COMPAT_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        openai_compat_api_key=_env_str("OPENAI_COMPAT_API_KEY", None),
        privacy_mode=privacy_mode,
        allow_public_demo=allow_public_demo,
        edge_crop_urls=edge_crop_urls,
        edge_crop_token=edge_crop_token,
        timeout_sec=_env_float("DECISION_VERIFIER_TIMEOUT_SEC", 10.0),
        tiebreak_accept_threshold=_env_float("TIER2_TIEBREAK_THRESHOLD", 0.70),
    )
    cloud_crop_enabled = _env_bool("CLOUD_SYNC_CROP_ENABLED", True)
    cloud_sync_cfg = CloudSyncConfig(
        cloud_sync_url=_env_str("CLOUD_SYNC_URL", None),
        cloud_sync_secret=_env_str("CLOUD_SYNC_SECRET", None),
        privacy_mode=privacy_mode,
        allow_public_demo=allow_public_demo,
        edge_crop_urls=edge_crop_urls if cloud_crop_enabled else None,
        edge_crop_token=edge_crop_token if cloud_crop_enabled else None,
        max_crop_bytes=_env_int("CLOUD_SYNC_MAX_CROP_BYTES", 65_536),
    )
    otlp_cfg = GrafanaOtlpConfig(
        endpoint=_env_str("GRAFANA_OTLP_ENDPOINT", None),
        instance_id=_env_str("GRAFANA_INSTANCE_ID", None),
        api_token=_env_str("GRAFANA_API_TOKEN", None),
        interval_sec=_env_float("GRAFANA_OTLP_INTERVAL_SEC", 15.0),
        privacy_mode=privacy_mode,
    )
    return create_app(
        nats_url=_env_str("NATS_URL", "nats://localhost:4222") or "nats://localhost:4222",
        stream_name=_env_str("STREAM_NAME", "MTMC") or "MTMC",
        subject_prefix=_env_str("SUBJECT_PREFIX", "mtmc") or "mtmc",
        track_ttl_ms=_env_int("TRACK_TTL_MS", 60_000),
        enable_nats=_env_bool("ENABLE_NATS", True),
        topology_path=_env_str("TOPOLOGY_PATH", None),
        qdrant_url=_env_str("QDRANT_URL", None) if enable_mtmc else None,
        enable_mtmc=enable_mtmc,
        st_d_max_nominal_m=_env_float("ST_D_MAX_NOMINAL_M", 4.5),
        st_d_max_occluded_m=_env_float("ST_D_MAX_OCCLUDED_M", 6.5),
        mtmc_tau_online=_env_float("MTMC_TAU_ONLINE", 0.55),
        enable_rules=_env_bool("ENABLE_RULES", True),
        rules_config_path=_env_str("RULES_CONFIG_PATH", None),
        sqlite_path=_env_str("CENTRAL_SQLITE_PATH", None),
        webhook_urls=webhook_urls,
        webhook_secret=_env_str("ALERT_WEBHOOK_SECRET", None),
        verifier_config=verifier_cfg,
        go2rtc_internal_url=_env_str("GO2RTC_INTERNAL_URL", "http://go2rtc:1984")
        or "http://go2rtc:1984",
        go2rtc_public_url=_env_str("GO2RTC_PUBLIC_URL", "/go2rtc") or "/go2rtc",
        cloud_sync_config=cloud_sync_cfg,
        otlp_config=otlp_cfg,
    )


app = create_app()
