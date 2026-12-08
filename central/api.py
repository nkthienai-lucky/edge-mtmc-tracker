"""FastAPI application factory for Central Server REST, Prometheus metrics, and WebSocket."""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from central.consumer import CentralNATSConsumer
from central.store import TrackStore
from common.errors import ERROR_META, AppError, ErrorCode
from common.logging import get_logger
from common.schemas import (
    ErrorDetail,
    ErrorEnvelope,
    GlobalTrackDetailResponse,
    GlobalTracksResponse,
    HealthResponse,
    ReIDSearchRequest,
    ReIDSearchResponse,
    TopologyResponse,
)
from tracking.mtmc import (
    CameraTopology,
    InMemoryVectorGallery,
    OnlineMTMCAssociator,
    QdrantVectorGallery,
    SpatioTemporalGraph,
)

_WS_INTERVAL_SEC = 0.2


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
        registry=registry,
    )
    active_global_tracks = Gauge(
        "active_global_tracks",
        "Current count of active global tracks in TrackStore",
        registry=registry,
    )
    nats_messages_consumed_total = Counter(
        "nats_messages_consumed_total",
        "Total number of NATS messages consumed by Central Server",
        registry=registry,
    )

    topology: CameraTopology | None = None
    if topology_path is not None:
        topology = CameraTopology.from_yaml(topology_path)
    elif associator is not None and associator.st_graph.topology is not None:
        topology = associator.st_graph.topology

    resolved_associator = associator
    owned_qdrant_gallery: QdrantVectorGallery | None = None
    if resolved_associator is None and (enable_mtmc or qdrant_url is not None):
        st_graph = SpatioTemporalGraph(topology=topology)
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
            logger=logger,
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
    )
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
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        stop_event = asyncio.Event()
        app_instance.state.stop_event = stop_event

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
                    if owned_qdrant_gallery is not None:
                        with suppress(Exception):
                            owned_qdrant_gallery.close()

    app_instance = FastAPI(title="Edge-MTMC Central Server", version="0.1.0", lifespan=lifespan)
    app_instance.state.store = store
    app_instance.state.consumer = consumer
    app_instance.state.associator = resolved_associator
    app_instance.state.topology = topology
    app_instance.state.registry = registry
    app_instance.state.stop_event = None
    app_instance.state.metrics = {
        "central_match_latency_ms": match_latency_ms,
        "active_global_tracks": active_global_tracks,
        "nats_messages_consumed_total": nats_messages_consumed_total,
    }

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
        active_global_tracks.set(active_count)
        is_ok = nats_connected and gallery_healthy
        status_str: Literal["ok", "degraded"] = "ok" if is_ok else "degraded"
        http_status = 200 if is_ok else 503
        payload = HealthResponse(
            status=status_str,
            nats_connected=nats_connected,
            active_global_tracks=active_count,
            gallery_size=gallery_size,
        )
        return JSONResponse(status_code=http_status, content=payload.model_dump(mode="json"))

    @app_instance.get("/metrics")
    async def metrics() -> Response:
        active_global_tracks.set(store.active_count)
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

    @app_instance.get("/api/v1/cameras/topology", response_model=TopologyResponse)
    async def get_cameras_topology() -> TopologyResponse:
        return store.get_topology_response()

    @app_instance.websocket("/ws/live-map")
    async def ws_live_map(websocket: WebSocket) -> None:
        stop_event: asyncio.Event | None = app_instance.state.stop_event
        try:
            await websocket.accept()
            while stop_event is None or not stop_event.is_set():
                snapshot = store.build_ws_snapshot()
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


app = create_app()
