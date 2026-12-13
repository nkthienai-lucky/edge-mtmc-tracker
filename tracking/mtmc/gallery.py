"""Vector gallery backends (InMemory and lazy-imported Qdrant with shadow fallback)."""

from __future__ import annotations

import math
import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np
from cv_edge_sdk.observability import AppError as SdkAppError
from cv_edge_sdk.reid.gallery import (
    VectorGallery as SdkVectorGallery,
)
from cv_edge_sdk.reid.gallery import (
    validate_and_normalize_embedding as _sdk_validate_and_normalize_embedding,
)

from common.errors import P1_ERROR_REGISTRY, ErrorCode, wrap_sdk_error
from common.logging import StructuredLogger

_QDRANT_BATCH_SIZE = 64
_MAX_RECONCILE_ATTEMPTS = 16
_DEFAULT_PAYLOAD_INDEXES: tuple[tuple[str, str], ...] = (
    ("cam_id", "keyword"),
    ("cls_name", "keyword"),
    ("end_ts_ms", "integer"),
    ("received_ms", "integer"),
    ("global_id", "keyword"),
    ("tracklet_instance_uid", "keyword"),
)


def point_id_for_uid(tracklet_instance_uid: str) -> str:
    """Return the deterministic Qdrant UUID5 point ID for a tracklet instance UID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"mtmc:{tracklet_instance_uid}"))


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__}")
    val = int(value)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return val


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")
    return val


def _normalize_embedding(vec: np.ndarray, expected_dim: int) -> np.ndarray:
    try:
        return _sdk_validate_and_normalize_embedding(
            vec,
            expected_dim,
            registry=P1_ERROR_REGISTRY,
        )
    except SdkAppError as exc:
        raise wrap_sdk_error(exc) from exc


def _normalize_cls(name: str) -> str:
    return name.strip().lower()


def _normalize_gallery_entry(entry: GalleryEntry, expected_dim: int) -> GalleryEntry:
    norm_emb = _normalize_embedding(entry.embedding, expected_dim)
    return GalleryEntry(
        tracklet_instance_uid=entry.tracklet_instance_uid,
        tracklet_key=entry.tracklet_key,
        global_id=entry.global_id,
        cam_id=entry.cam_id,
        local_id=int(entry.local_id),
        cls_name=_normalize_cls(entry.cls_name),
        start_ts_ms=int(entry.start_ts_ms),
        end_ts_ms=int(entry.end_ts_ms),
        received_ms=int(entry.received_ms),
        best_quality=float(entry.best_quality),
        is_occluded=bool(entry.is_occluded),
        embedding=norm_emb,
    )


@dataclass(frozen=True, slots=True)
class GalleryEntry:
    """Single tracklet instance stored in the Central Re-ID vector gallery."""

    tracklet_instance_uid: str
    global_id: str
    cam_id: str
    local_id: int
    cls_name: str
    start_ts_ms: int
    end_ts_ms: int
    embedding: np.ndarray
    tracklet_key: str = ""
    received_ms: int = 0
    best_quality: float = 0.0
    is_occluded: bool = False

    def __post_init__(self) -> None:
        if not self.tracklet_key:
            object.__setattr__(self, "tracklet_key", f"{self.cam_id}:{self.local_id}")


@dataclass(frozen=True, slots=True)
class GalleryHit:
    """Similarity search result returned by ``VectorGallery.search``."""

    tracklet_instance_uid: str
    global_id: str
    cam_id: str
    local_id: int
    cls_name: str
    start_ts_ms: int
    end_ts_ms: int
    score: float
    received_ms: int = 0
    best_quality: float = 0.0
    is_occluded: bool = False
    tracklet_key: str = ""


class VectorGallery(ABC):
    """Abstract Re-ID vector gallery interface for online MTMC association."""

    @property
    @abstractmethod
    def is_healthy(self) -> bool:
        """Return ``True`` when the primary backing store is operational."""

    @abstractmethod
    def size(self) -> int:
        """Return the number of active tracklet instances stored in the gallery."""

    @abstractmethod
    def upsert(self, entry: GalleryEntry) -> None:
        """Insert or update a tracklet instance embedding and metadata."""

    @abstractmethod
    def search(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 50,
        cls_names: Sequence[str] | None = None,
        cam_ids: Sequence[str] | None = None,
        since_ms: int | None = None,
        until_ms: int | None = None,
        exclude_instance_uids: Sequence[str] | AbstractSet[str] | None = None,
    ) -> list[GalleryHit]:
        """Search for the top-K matching gallery entries passing all filters."""

    @abstractmethod
    def delete_by_instance_uids(self, uids: Sequence[str]) -> None:
        """Delete all entries matching the given ``tracklet_instance_uid`` values."""

    @abstractmethod
    def rebind_global_id(
        self,
        source_gid: str,
        target_gid: str,
        point_uids: Sequence[str] | None = None,
    ) -> int:
        """Rebind entries from ``source_gid`` to ``target_gid`` and return updated count."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all entries from the gallery."""


class InMemoryVectorGallery(VectorGallery):
    """Thread-safe in-memory cosine similarity gallery (also used as Qdrant shadow)."""

    def __init__(self, embedding_dim: int = 512) -> None:
        self.embedding_dim = _validate_positive_int(embedding_dim, "embedding_dim")
        self._lock = threading.RLock()
        self._entries: dict[str, GalleryEntry] = {}
        self._sdk = SdkVectorGallery(
            dim=self.embedding_dim,
            part_layout="half_split",
            registry=P1_ERROR_REGISTRY,
        )

    @property
    def is_healthy(self) -> bool:
        """In-memory gallery is always healthy."""
        return True

    def size(self) -> int:
        """Return current number of stored tracklet instances."""
        with self._lock:
            return len(self._entries)

    def entries(self) -> list[GalleryEntry]:
        """Return a snapshot list of all active ``GalleryEntry`` objects."""
        with self._lock:
            return list(self._entries.values())

    def upsert(self, entry: GalleryEntry) -> None:
        """Validate, L2-normalize, and store a ``GalleryEntry`` by instance UID."""
        normalized = _normalize_gallery_entry(entry, self.embedding_dim)
        with self._lock:
            try:
                self._sdk.upsert(
                    normalized.tracklet_instance_uid,
                    normalized.global_id,
                    normalized.cam_id,
                    normalized.cls_name,
                    normalized.start_ts_ms,
                    normalized.end_ts_ms,
                    normalized.embedding,
                )
            except SdkAppError as exc:
                raise wrap_sdk_error(exc) from exc
            self._entries[normalized.tracklet_instance_uid] = normalized

    def search(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 50,
        cls_names: Sequence[str] | None = None,
        cam_ids: Sequence[str] | None = None,
        since_ms: int | None = None,
        until_ms: int | None = None,
        exclude_instance_uids: Sequence[str] | AbstractSet[str] | None = None,
    ) -> list[GalleryHit]:
        """Run exact cosine similarity search with metadata filters via cv_edge_sdk."""
        q_norm = _normalize_embedding(query_vec, self.embedding_dim)
        if top_k <= 0:
            return []
        if cls_names is not None and len(cls_names) == 0:
            return []
        if cam_ids is not None and len(cam_ids) == 0:
            return []

        allowed_classes = (
            sorted({_normalize_cls(c) for c in cls_names}) if cls_names is not None else None
        )
        allowed_cameras = sorted(set(cam_ids)) if cam_ids is not None else None
        excl_uids = sorted(set(exclude_instance_uids)) if exclude_instance_uids is not None else None

        with self._lock:
            snapshot_map = dict(self._entries)
            try:
                sdk_hits = self._sdk.search(
                    q_norm,
                    top_k=int(top_k),
                    allowed_classes=allowed_classes,
                    allowed_camera_ids=allowed_cameras,
                    exclude_uids=excl_uids,
                    min_t_ms=since_ms,
                    max_t_ms=until_ms,
                    min_sim=-1.0,
                )
            except SdkAppError as exc:
                raise wrap_sdk_error(exc) from exc

        hits: list[GalleryHit] = []
        for hit in sdk_hits:
            entry = snapshot_map.get(hit.uid)
            if entry is None:
                continue
            hits.append(
                GalleryHit(
                    tracklet_instance_uid=entry.tracklet_instance_uid,
                    tracklet_key=entry.tracklet_key,
                    global_id=entry.global_id,
                    cam_id=entry.cam_id,
                    local_id=entry.local_id,
                    cls_name=entry.cls_name,
                    start_ts_ms=entry.start_ts_ms,
                    end_ts_ms=entry.end_ts_ms,
                    received_ms=entry.received_ms,
                    best_quality=entry.best_quality,
                    is_occluded=entry.is_occluded,
                    score=float(max(-1.0, min(1.0, hit.sim))),
                )
            )
        return hits

    def delete_by_instance_uids(self, uids: Sequence[str]) -> None:
        """Delete any matching instance UIDs from memory."""
        if not uids:
            return
        with self._lock:
            for uid in uids:
                self._entries.pop(uid, None)
            self._sdk.delete_by_uids(uids)

    def rebind_global_id(
        self,
        source_gid: str,
        target_gid: str,
        point_uids: Sequence[str] | None = None,
    ) -> int:
        """Rebind matching entries in memory from ``source_gid`` to ``target_gid``."""
        if not source_gid or not target_gid or source_gid == target_gid:
            return 0
        uid_filter = set(point_uids) if point_uids is not None else None
        updated = 0
        with self._lock:
            rebind_all = uid_filter is None
            for uid, entry in list(self._entries.items()):
                if uid_filter is not None and uid not in uid_filter:
                    continue
                if entry.global_id != source_gid:
                    continue
                new_entry = GalleryEntry(
                    tracklet_instance_uid=entry.tracklet_instance_uid,
                    tracklet_key=entry.tracklet_key,
                    global_id=target_gid,
                    cam_id=entry.cam_id,
                    local_id=entry.local_id,
                    cls_name=entry.cls_name,
                    start_ts_ms=entry.start_ts_ms,
                    end_ts_ms=entry.end_ts_ms,
                    received_ms=entry.received_ms,
                    best_quality=entry.best_quality,
                    is_occluded=entry.is_occluded,
                    embedding=entry.embedding,
                )
                if not rebind_all:
                    try:
                        self._sdk.upsert(
                            new_entry.tracklet_instance_uid,
                            new_entry.global_id,
                            new_entry.cam_id,
                            new_entry.cls_name,
                            new_entry.start_ts_ms,
                            new_entry.end_ts_ms,
                            new_entry.embedding,
                        )
                    except SdkAppError as exc:
                        raise wrap_sdk_error(exc) from exc
                self._entries[uid] = new_entry
                updated += 1
            if rebind_all and updated > 0:
                self._sdk.rebind_global_id(source_gid, target_gid)
        return updated

    def clear(self) -> None:
        """Clear all stored entries."""
        with self._lock:
            self._entries.clear()
            self._sdk.clear()


class QdrantVectorGallery(VectorGallery):
    """Qdrant HNSW gallery with lazy client import and CV_MTMC_002 shadow RAM fallback."""

    def __init__(
        self,
        *,
        url: str | None = None,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "mtmc_tracklets",
        embedding_dim: int = 512,
        timeout: float = 1.0,
        ddl_timeout: float = 30.0,
        logger: StructuredLogger | None = None,
        client: Any | None = None,
        auto_connect: bool = False,
        upsert_wait: bool = False,
    ) -> None:
        self._url = url
        self._host = host
        self._port = _validate_positive_int(port, "port")
        self._collection_name = collection_name
        self.embedding_dim = _validate_positive_int(embedding_dim, "embedding_dim")
        self._timeout = _validate_positive_float(timeout, "timeout")
        self._ddl_timeout = _validate_positive_float(ddl_timeout, "ddl_timeout")
        self._logger = logger
        self._client = client
        self._injected_client = client is not None
        self._upsert_wait = bool(upsert_wait)
        self._shadow = InMemoryVectorGallery(embedding_dim=self.embedding_dim)
        self._pending_deletes: set[str] = set()
        self._pending_clear: bool = False
        self._conn_epoch: int = 0
        self._clear_epoch: int = 0
        self._mutation_epoch: int = 0
        self._lock = threading.RLock()
        self._is_healthy = client is not None

        if auto_connect:
            self.connect()

    @property
    def is_healthy(self) -> bool:
        """Return ``True`` when Qdrant is connected and not in degraded shadow mode."""
        with self._lock:
            return self._is_healthy

    @property
    def collection_name(self) -> str:
        """Return configured Qdrant collection name."""
        return self._collection_name

    def _log_qdrant_error(self, operation: str, exc: Exception) -> None:
        if self._logger is not None:
            self._logger.error(
                f"Qdrant gallery {operation} failed; using in-memory shadow fallback: {exc}",
                error_code=ErrorCode.CV_MTMC_002,
                context={"operation": operation, "collection": self._collection_name},
            )

    def _build_client(self, *, timeout: float) -> Any:
        from qdrant_client import QdrantClient

        if self._url:
            return QdrantClient(url=self._url, timeout=timeout, check_compatibility=False)
        return QdrantClient(
            host=self._host,
            port=self._port,
            timeout=timeout,
            check_compatibility=False,
        )

    def _get_or_create_client(self) -> Any:
        if self._client is None:
            self._client = self._build_client(timeout=self._timeout)
        return self._client

    def _run_ddl(self, fn: Callable[[Any], None], *, injected_client: Any | None = None) -> None:
        if self._injected_client and injected_client is not None:
            fn(injected_client)
            return
        ddl_client = self._build_client(timeout=self._ddl_timeout)
        try:
            fn(ddl_client)
        finally:
            close_fn = getattr(ddl_client, "close", None)
            if callable(close_fn):
                with suppress(Exception):
                    close_fn()

    def _ensure_collection_unlocked(self, client: Any) -> None:
        from qdrant_client import models

        schema_map = {
            "keyword": models.PayloadSchemaType.KEYWORD,
            "integer": models.PayloadSchemaType.INTEGER,
        }
        if not client.collection_exists(self._collection_name):
            client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=self.embedding_dim,
                    distance=models.Distance.COSINE,
                ),
            )
            for field_name, schema_kind in _DEFAULT_PAYLOAD_INDEXES:
                client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=schema_map[schema_kind],
                )

    def _build_point(self, entry: GalleryEntry) -> Any:
        from qdrant_client import models

        return models.PointStruct(
            id=point_id_for_uid(entry.tracklet_instance_uid),
            vector=entry.embedding.tolist(),
            payload={
                "tracklet_instance_uid": entry.tracklet_instance_uid,
                "tracklet_key": entry.tracklet_key,
                "global_id": entry.global_id,
                "cam_id": entry.cam_id,
                "local_id": int(entry.local_id),
                "cls_name": entry.cls_name,
                "start_ts_ms": int(entry.start_ts_ms),
                "end_ts_ms": int(entry.end_ts_ms),
                "received_ms": int(entry.received_ms),
                "best_quality": float(entry.best_quality),
                "is_occluded": bool(entry.is_occluded),
            },
        )

    def connect(self) -> bool:
        """Connect to Qdrant and ensure collection/indexes non-fatally."""
        return self.ensure_collection()

    def close(self) -> None:
        """Close the underlying Qdrant client if open and mark gallery unhealthy."""
        with self._lock:
            client = self._client
            self._client = None
            self._is_healthy = False
            self._conn_epoch += 1
        if client is not None:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                with suppress(Exception):
                    close_fn()

    def ensure_collection(self) -> bool:
        """Ensure Qdrant collection and payload indexes exist (non-fatal on failure)."""
        with self._lock:
            injected_client = self._get_or_create_client() if self._injected_client else None
            if not self._injected_client:
                self._get_or_create_client()
            epoch = self._conn_epoch
        try:
            self._run_ddl(self._ensure_collection_unlocked, injected_client=injected_client)
            with self._lock:
                if self._conn_epoch == epoch:
                    self._is_healthy = True
                    return True
                return False
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._conn_epoch == epoch:
                    self._is_healthy = False
            self._log_qdrant_error("ensure_collection", exc)
            return False

    def size(self) -> int:
        """Return active gallery size from the synchronized shadow store."""
        with self._lock:
            return self._shadow.size()

    def _resync_if_mutated_off_lock(
        self,
        *,
        uids: Sequence[str],
        written_gid: str,
        written_entry: GalleryEntry | None,
        snap_mutation_epoch: int,
        epoch: int,
        clear_epoch: int,
    ) -> None:
        curr_mutation_epoch = snap_mutation_epoch
        last_written_gid = {uid: written_gid for uid in uids}
        check_entry_diff = written_entry
        for _ in range(_MAX_RECONCILE_ATTEMPTS):
            with self._lock:
                if (
                    self._conn_epoch != epoch
                    or self._clear_epoch != clear_epoch
                    or self._mutation_epoch == curr_mutation_epoch
                ):
                    return
                curr_mutation_epoch = self._mutation_epoch
                client = self._client
                if not self._is_healthy or client is None:
                    return
                shadow_by_uid = {e.tracklet_instance_uid: e for e in self._shadow.entries()}
                deleted_uids = [
                    uid
                    for uid in uids
                    if uid in self._pending_deletes or uid not in shadow_by_uid
                ]
                reupserts: list[GalleryEntry] = []
                rebind_groups: dict[str, list[str]] = {}
                for uid in uids:
                    if uid in self._pending_deletes:
                        continue
                    cur_entry = shadow_by_uid.get(uid)
                    if cur_entry is None:
                        continue
                    expected_gid = last_written_gid.get(uid, written_gid)
                    if check_entry_diff is not None and cur_entry is not check_entry_diff:
                        if (
                            cur_entry.global_id != expected_gid
                            or cur_entry.end_ts_ms != check_entry_diff.end_ts_ms
                            or not np.array_equal(cur_entry.embedding, check_entry_diff.embedding)
                        ):
                            reupserts.append(cur_entry)
                            last_written_gid[uid] = cur_entry.global_id
                    elif cur_entry.global_id != expected_gid:
                        rebind_groups.setdefault(cur_entry.global_id, []).append(uid)
                        last_written_gid[uid] = cur_entry.global_id

            if not deleted_uids and not reupserts and not rebind_groups:
                return

            if deleted_uids:
                from qdrant_client import models

                point_ids = [point_id_for_uid(uid) for uid in deleted_uids]
                for idx in range(0, len(point_ids), _QDRANT_BATCH_SIZE):
                    client.delete(
                        collection_name=self._collection_name,
                        points_selector=models.PointIdsList(
                            points=point_ids[idx : idx + _QDRANT_BATCH_SIZE]
                        ),
                        wait=True,
                    )
            if reupserts:
                for idx in range(0, len(reupserts), _QDRANT_BATCH_SIZE):
                    chunk_entries = reupserts[idx : idx + _QDRANT_BATCH_SIZE]
                    client.upsert(
                        collection_name=self._collection_name,
                        points=[self._build_point(e) for e in chunk_entries],
                        wait=True,
                    )
            for target_gid, group_uids in rebind_groups.items():
                point_ids = [point_id_for_uid(uid) for uid in group_uids]
                for idx in range(0, len(point_ids), _QDRANT_BATCH_SIZE):
                    client.set_payload(
                        collection_name=self._collection_name,
                        payload={"global_id": target_gid},
                        points=point_ids[idx : idx + _QDRANT_BATCH_SIZE],
                        wait=True,
                    )
            check_entry_diff = None

        with self._lock:
            if (
                self._conn_epoch == epoch
                and self._clear_epoch == clear_epoch
                and self._mutation_epoch != curr_mutation_epoch
            ):
                self._is_healthy = False

    def upsert(self, entry: GalleryEntry) -> None:
        """Upsert into shadow RAM first, then Qdrant (non-fatal CV_MTMC_002 fallback)."""
        norm_entry = _normalize_gallery_entry(entry, self.embedding_dim)
        with self._lock:
            self._shadow.upsert(norm_entry)
            self._pending_deletes.discard(norm_entry.tracklet_instance_uid)
            self._mutation_epoch += 1
            snap_mutation_epoch = self._mutation_epoch
            client = self._client
            healthy = self._is_healthy and client is not None
            epoch = self._conn_epoch
            clear_epoch = self._clear_epoch
        if not healthy or client is None:
            return
        try:
            point = self._build_point(norm_entry)
            client.upsert(
                collection_name=self._collection_name,
                points=[point],
                wait=self._upsert_wait,
            )
            self._resync_if_mutated_off_lock(
                uids=[norm_entry.tracklet_instance_uid],
                written_gid=norm_entry.global_id,
                written_entry=norm_entry,
                snap_mutation_epoch=snap_mutation_epoch,
                epoch=epoch,
                clear_epoch=clear_epoch,
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._conn_epoch == epoch and self._clear_epoch == clear_epoch:
                    self._is_healthy = False
            self._log_qdrant_error("upsert", exc)

    def search(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 50,
        cls_names: Sequence[str] | None = None,
        cam_ids: Sequence[str] | None = None,
        since_ms: int | None = None,
        until_ms: int | None = None,
        exclude_instance_uids: Sequence[str] | AbstractSet[str] | None = None,
    ) -> list[GalleryHit]:
        """Query Qdrant via ``query_points`` or fall back to shadow RAM on failure."""
        q_norm = _normalize_embedding(query_vec, self.embedding_dim)
        if top_k <= 0:
            return []
        if cls_names is not None and len(cls_names) == 0:
            return []
        if cam_ids is not None and len(cam_ids) == 0:
            return []

        with self._lock:
            healthy = self._is_healthy and self._client is not None
            client = self._client
            epoch = self._conn_epoch
            clear_epoch = self._clear_epoch

        if not healthy or client is None:
            return self._shadow.search(
                q_norm,
                top_k=top_k,
                cls_names=cls_names,
                cam_ids=cam_ids,
                since_ms=since_ms,
                until_ms=until_ms,
                exclude_instance_uids=exclude_instance_uids,
            )

        try:
            from qdrant_client import models

            must_conds: list[Any] = []
            must_not_conds: list[Any] = []

            if cls_names is not None:
                norm_cls = list(dict.fromkeys(_normalize_cls(c) for c in cls_names))
                must_conds.append(
                    models.FieldCondition(key="cls_name", match=models.MatchAny(any=norm_cls))
                )
            if cam_ids is not None:
                must_conds.append(
                    models.FieldCondition(
                        key="cam_id", match=models.MatchAny(any=list(dict.fromkeys(cam_ids)))
                    )
                )
            if since_ms is not None:
                must_conds.append(
                    models.FieldCondition(key="end_ts_ms", range=models.Range(gte=int(since_ms)))
                )
            if until_ms is not None:
                must_conds.append(
                    models.FieldCondition(
                        key="start_ts_ms", range=models.Range(lte=int(until_ms))
                    )
                )
            if exclude_instance_uids:
                must_not_conds.append(
                    models.FieldCondition(
                        key="tracklet_instance_uid",
                        match=models.MatchAny(any=sorted(set(exclude_instance_uids))),
                    )
                )

            q_filter = (
                models.Filter(must=must_conds or None, must_not=must_not_conds or None)
                if (must_conds or must_not_conds)
                else None
            )

            resp = client.query_points(
                collection_name=self._collection_name,
                query=q_norm.tolist(),
                query_filter=q_filter,
                limit=int(top_k),
                with_payload=True,
            )
            hits: list[GalleryHit] = []
            for pt in getattr(resp, "points", ()) or ():
                payload = getattr(pt, "payload", None) or {}
                uid = str(payload["tracklet_instance_uid"])
                hits.append(
                    GalleryHit(
                        tracklet_instance_uid=uid,
                        tracklet_key=str(payload.get("tracklet_key", "")),
                        global_id=str(payload["global_id"]),
                        cam_id=str(payload["cam_id"]),
                        local_id=int(payload["local_id"]),
                        cls_name=str(payload["cls_name"]),
                        start_ts_ms=int(payload["start_ts_ms"]),
                        end_ts_ms=int(payload["end_ts_ms"]),
                        received_ms=int(payload.get("received_ms", 0)),
                        best_quality=float(payload.get("best_quality", 0.0)),
                        is_occluded=bool(payload.get("is_occluded", False)),
                        score=float(getattr(pt, "score", 0.0)),
                    )
                )
            hits.sort(key=lambda h: (-h.score, h.tracklet_instance_uid))
            return hits[:top_k]
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._conn_epoch == epoch and self._clear_epoch == clear_epoch:
                    self._is_healthy = False
            self._log_qdrant_error("search", exc)
            return self._shadow.search(
                q_norm,
                top_k=top_k,
                cls_names=cls_names,
                cam_ids=cam_ids,
                since_ms=since_ms,
                until_ms=until_ms,
                exclude_instance_uids=exclude_instance_uids,
            )

    def delete_by_instance_uids(self, uids: Sequence[str]) -> None:
        """Delete from shadow RAM and Qdrant (or queue stale UIDs during outage)."""
        if not uids:
            return
        with self._lock:
            self._shadow.delete_by_instance_uids(uids)
            self._mutation_epoch += 1
            client = self._client
            clear_epoch = self._clear_epoch
            if not self._is_healthy or client is None:
                self._pending_deletes.update(uids)
                return
            epoch = self._conn_epoch
        try:
            from qdrant_client import models

            point_ids = [point_id_for_uid(uid) for uid in uids]
            client.delete(
                collection_name=self._collection_name,
                points_selector=models.PointIdsList(points=point_ids),
                wait=True,
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._clear_epoch == clear_epoch:
                    self._pending_deletes.update(uids)
                if self._conn_epoch == epoch and self._clear_epoch == clear_epoch:
                    self._is_healthy = False
            self._log_qdrant_error("delete", exc)

    def rebind_global_id(
        self,
        source_gid: str,
        target_gid: str,
        point_uids: Sequence[str] | None = None,
    ) -> int:
        """Update shadow RAM under lock first, then patch Qdrant payload off lock."""
        if not source_gid or not target_gid or source_gid == target_gid:
            return 0
        with self._lock:
            shadow_by_uid = {e.tracklet_instance_uid: e for e in self._shadow.entries()}
            if point_uids is None:
                target_uids = [
                    uid
                    for uid, e in shadow_by_uid.items()
                    if e.global_id == source_gid and uid not in self._pending_deletes
                ]
            else:
                target_uids = [
                    uid
                    for uid in dict.fromkeys(point_uids)
                    if uid in shadow_by_uid
                    and shadow_by_uid[uid].global_id == source_gid
                    and uid not in self._pending_deletes
                ]
            if not target_uids:
                return 0
            updated = self._shadow.rebind_global_id(
                source_gid,
                target_gid,
                point_uids=target_uids,
            )
            if updated > 0:
                self._mutation_epoch += 1
            snap_mutation_epoch = self._mutation_epoch
            client = self._client
            healthy = self._is_healthy and client is not None
            epoch = self._conn_epoch
            clear_epoch = self._clear_epoch

        if not healthy or client is None:
            return updated

        try:
            point_ids = [point_id_for_uid(uid) for uid in target_uids]
            for idx in range(0, len(point_ids), _QDRANT_BATCH_SIZE):
                chunk = point_ids[idx : idx + _QDRANT_BATCH_SIZE]
                client.set_payload(
                    collection_name=self._collection_name,
                    payload={"global_id": target_gid},
                    points=chunk,
                    wait=True,
                )
            self._resync_if_mutated_off_lock(
                uids=target_uids,
                written_gid=target_gid,
                written_entry=None,
                snap_mutation_epoch=snap_mutation_epoch,
                epoch=epoch,
                clear_epoch=clear_epoch,
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._conn_epoch == epoch and self._clear_epoch == clear_epoch:
                    self._is_healthy = False
            self._log_qdrant_error("rebind_global_id", exc)
        return updated

    def reconcile_from_shadow(self) -> bool:
        """Re-sync Qdrant with shadow RAM (prune stale UIDs + restore active points)."""
        for _ in range(_MAX_RECONCILE_ATTEMPTS):
            with self._lock:
                client = self._get_or_create_client()
                injected_client = client if self._injected_client else None
                epoch = self._conn_epoch
                clear_epoch = self._clear_epoch
                snap_mutation_epoch = self._mutation_epoch
                pending_clear = self._pending_clear
                stale_uids = sorted(self._pending_deletes)
                active_entries = self._shadow.entries()

            try:
                def _reconcile_ddl(
                    ddl_client: Any, *, should_clear: bool = pending_clear
                ) -> None:
                    if should_clear and ddl_client.collection_exists(self._collection_name):
                        ddl_client.delete_collection(collection_name=self._collection_name)
                    self._ensure_collection_unlocked(ddl_client)

                self._run_ddl(_reconcile_ddl, injected_client=injected_client)

                if stale_uids:
                    from qdrant_client import models

                    for idx in range(0, len(stale_uids), _QDRANT_BATCH_SIZE):
                        chunk = stale_uids[idx : idx + _QDRANT_BATCH_SIZE]
                        client.delete(
                            collection_name=self._collection_name,
                            points_selector=models.PointIdsList(
                                points=[point_id_for_uid(uid) for uid in chunk]
                            ),
                            wait=True,
                        )

                for idx in range(0, len(active_entries), _QDRANT_BATCH_SIZE):
                    chunk_entries = active_entries[idx : idx + _QDRANT_BATCH_SIZE]
                    points = [self._build_point(entry) for entry in chunk_entries]
                    client.upsert(
                        collection_name=self._collection_name,
                        points=points,
                        wait=True,
                    )

                with self._lock:
                    if self._conn_epoch != epoch:
                        return False
                    if (
                        self._clear_epoch != clear_epoch
                        or self._mutation_epoch != snap_mutation_epoch
                    ):
                        continue
                    if pending_clear:
                        self._pending_clear = False
                    if stale_uids:
                        self._pending_deletes.difference_update(stale_uids)
                    self._is_healthy = True
                    return True
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    if self._conn_epoch == epoch and self._clear_epoch == clear_epoch:
                        self._is_healthy = False
                self._log_qdrant_error("reconcile_from_shadow", exc)
                return False

        with self._lock:
            self._is_healthy = False
        return False

    def clear(self) -> None:
        """Clear shadow RAM and reset the Qdrant collection if connected."""
        with self._lock:
            self._shadow.clear()
            self._pending_deletes.clear()
            self._clear_epoch += 1
            self._mutation_epoch += 1
            clear_epoch = self._clear_epoch
            client = self._client
            if not self._is_healthy or client is None:
                self._pending_clear = True
                return
            injected_client = client if self._injected_client else None
            epoch = self._conn_epoch
            self._pending_clear = True
        try:
            def _clear_ddl(ddl_client: Any) -> None:
                if ddl_client.collection_exists(self._collection_name):
                    ddl_client.delete_collection(collection_name=self._collection_name)
                self._ensure_collection_unlocked(ddl_client)

            self._run_ddl(_clear_ddl, injected_client=injected_client)
            with self._lock:
                if self._clear_epoch == clear_epoch and self._conn_epoch == epoch:
                    self._pending_clear = False
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._clear_epoch == clear_epoch:
                    self._pending_clear = True
                if self._conn_epoch == epoch and self._clear_epoch == clear_epoch:
                    self._is_healthy = False
            self._log_qdrant_error("clear", exc)
