"""Pickle-free flat-array Re-ID embedding cache with strict metadata verification."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_REQUIRED_REID_META_KEYS: frozenset[str] = frozenset(
    {
        "det_cache_key",
        "sct_config_hash",
        "reid_model_hash",
        "reid_preprocess_version",
    }
)


def _validate_non_bool_int(value: Any, name: str, *, min_value: int) -> int:
    """Validate a non-boolean integer >= ``min_value``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__} ({value!r})")
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return val


def _validate_reid_metadata(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Validate that metadata is a Mapping containing all required Re-ID cache keys."""
    if not isinstance(meta, Mapping):
        raise TypeError(f"Re-ID cache metadata must be a Mapping, got {type(meta).__name__}")
    meta_dict = dict(meta)
    missing = _REQUIRED_REID_META_KEYS.difference(meta_dict.keys())
    if missing:
        raise ValueError(f"Missing required Re-ID cache metadata keys: {sorted(missing)}")
    for req_key in sorted(_REQUIRED_REID_META_KEYS):
        val = meta_dict[req_key]
        if val is None or (isinstance(val, str) and not val.strip()):
            raise ValueError(f"Required Re-ID cache metadata key {req_key!r} must be non-empty")
    return meta_dict


def compute_reid_cache_key(meta: Mapping[str, Any]) -> str:
    """Compute a deterministic 16-char SHA-256 cache key from Re-ID cache metadata."""
    validated = _validate_reid_metadata(meta)
    canonical = json.dumps(validated, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class ReIDEmbeddingCache:
    """Reads and writes per-camera Re-ID embeddings as pickle-free ``.npz`` flat arrays."""

    def __init__(
        self,
        cache_dir: Path | str,
        cache_key: str,
        expected_meta: Mapping[str, Any] | None = None,
        *,
        expected_dim: int | None = None,
    ) -> None:
        if not isinstance(cache_key, str) or not cache_key.strip():
            raise ValueError("cache_key must be a non-empty string")
        self._cache_dir = Path(cache_dir)
        self._cache_key = cache_key.strip()
        self._expected_meta = (
            _validate_reid_metadata(expected_meta) if expected_meta is not None else None
        )
        if expected_dim is not None:
            self._expected_dim = _validate_non_bool_int(expected_dim, "expected_dim", min_value=1)
        elif self._expected_meta is not None and "embedding_dim" in self._expected_meta:
            self._expected_dim = _validate_non_bool_int(
                self._expected_meta["embedding_dim"], "expected_meta['embedding_dim']", min_value=1
            )
        else:
            self._expected_dim = 512

    def _seq_path(self, cam_id: str) -> Path:
        if not isinstance(cam_id, str) or not cam_id.strip():
            raise ValueError("cam_id must be a non-empty string")
        if "/" in cam_id or "\\" in cam_id or ".." in cam_id:
            raise ValueError(f"Invalid cam_id for cache path: {cam_id!r}")
        return self._cache_dir / self._cache_key / f"{cam_id}.npz"

    def exists(self, cam_id: str) -> bool:
        """Return True if a cached ``.npz`` file exists for ``cam_id``."""
        return self._seq_path(cam_id).is_file()

    def save_sequence(
        self,
        cam_id: str,
        entries: Mapping[tuple[int, int], tuple[np.ndarray, tuple[float, float, float, float]]],
        metadata: Mapping[str, Any],
    ) -> Path:
        """Persist ``(frame_id, local_id) -> (embedding, bbox_xywh)`` atomically without pickle."""
        validated_meta = _validate_reid_metadata(metadata)
        if self._expected_meta is not None and validated_meta != self._expected_meta:
            raise ValueError(
                f"Re-ID cache metadata mismatch on save for {cam_id!r}: "
                f"expected {self._expected_meta!r}, got {validated_meta!r}"
            )
        if "embedding_dim" in validated_meta:
            meta_dim = _validate_non_bool_int(
                validated_meta["embedding_dim"], "metadata['embedding_dim']", min_value=1
            )
            if meta_dim != self._expected_dim:
                raise ValueError(
                    f"metadata['embedding_dim'] ({meta_dim}) != expected_dim ({self._expected_dim})"
                )

        if not isinstance(entries, Mapping):
            raise TypeError(f"entries must be a Mapping, got {type(entries).__name__}")

        sorted_items: list[tuple[int, int, np.ndarray, tuple[float, float, float, float]]] = []
        for raw_key, raw_val in entries.items():
            if not isinstance(raw_key, tuple) or len(raw_key) != 2:
                raise ValueError(f"Cache key must be (frame_id, local_id), got {raw_key!r}")
            frame_id = _validate_non_bool_int(raw_key[0], "frame_id", min_value=1)
            local_id = _validate_non_bool_int(raw_key[1], "local_id", min_value=1)
            if not isinstance(raw_val, tuple) or len(raw_val) != 2:
                raise ValueError(
                    f"Cache value for {(frame_id, local_id)} must be (embedding, bbox_xywh)"
                )
            emb_raw, bbox_raw = raw_val
            emb = np.asarray(emb_raw, dtype=np.float32)
            if emb.ndim != 1 or emb.shape[0] != self._expected_dim:
                raise ValueError(
                    f"Invalid embedding shape for {(frame_id, local_id)}: "
                    f"expected ({self._expected_dim},), got {emb.shape}"
                )
            if not np.isfinite(emb).all():
                raise ValueError(f"Non-finite embedding values for {(frame_id, local_id)}")
            if float(np.linalg.norm(emb.astype(np.float64))) < 1e-6:
                raise ValueError(f"Zero-norm embedding for {(frame_id, local_id)}")

            if len(bbox_raw) != 4:
                raise ValueError(f"Invalid bbox_xywh for {(frame_id, local_id)}: {bbox_raw!r}")
            bx, by, bw, bh = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))
            if not all(math.isfinite(v) for v in (bx, by, bw, bh)) or bw <= 0.0 or bh <= 0.0:
                raise ValueError(f"Invalid bbox_xywh values for {(frame_id, local_id)}: {bbox_raw!r}")

            sorted_items.append((frame_id, local_id, emb, (bx, by, bw, bh)))

        sorted_items.sort(key=lambda item: (item[0], item[1]))
        count = len(sorted_items)

        if count == 0:
            frame_ids = np.zeros((0,), dtype=np.int64)
            local_ids = np.zeros((0,), dtype=np.int64)
            bboxes_xywh = np.zeros((0, 4), dtype=np.float32)
            embeddings = np.zeros((0, self._expected_dim), dtype=np.float32)
        else:
            frame_ids = np.array([item[0] for item in sorted_items], dtype=np.int64)
            local_ids = np.array([item[1] for item in sorted_items], dtype=np.int64)
            bboxes_xywh = np.array([item[3] for item in sorted_items], dtype=np.float32)
            embeddings = np.stack([item[2] for item in sorted_items], axis=0).astype(
                np.float32, copy=False
            )

        meta_bytes = json.dumps(validated_meta, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        meta_json = np.frombuffer(meta_bytes, dtype=np.uint8).copy()

        target_path = self._seq_path(cam_id)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp.npz")
        try:
            with tmp_path.open("wb") as fh:
                np.savez(
                    fh,
                    frame_ids=frame_ids,
                    local_ids=local_ids,
                    bboxes_xywh=bboxes_xywh,
                    embeddings=embeddings,
                    meta_json=meta_json,
                )
            os.replace(tmp_path, target_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return target_path

    def load_sequence(
        self, cam_id: str
    ) -> dict[tuple[int, int], tuple[np.ndarray, tuple[float, float, float, float]]]:
        """Load cached embeddings for ``cam_id`` with ``allow_pickle=False`` and strict checks."""
        target_path = self._seq_path(cam_id)
        if not target_path.is_file():
            raise FileNotFoundError(f"Cached Re-ID embedding file not found: {target_path}")

        with np.load(target_path, allow_pickle=False) as archive:
            required = {"frame_ids", "local_ids", "bboxes_xywh", "embeddings", "meta_json"}
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(
                    f"Missing keys in Re-ID cache {target_path}: {sorted(missing)}"
                )

            raw_meta = archive["meta_json"]
            if raw_meta.dtype != np.uint8 or raw_meta.ndim != 1:
                raise ValueError(f"Invalid meta_json array in Re-ID cache {target_path}")
            try:
                decoded_meta = json.loads(raw_meta.tobytes().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Corrupt meta_json in Re-ID cache {target_path}") from exc

            stored_meta = _validate_reid_metadata(decoded_meta)
            if self._expected_meta is not None and stored_meta != self._expected_meta:
                raise ValueError(
                    f"Re-ID cache metadata mismatch for {cam_id!r}: "
                    f"expected {self._expected_meta!r}, got {stored_meta!r}"
                )
            if "embedding_dim" in stored_meta:
                meta_dim = _validate_non_bool_int(
                    stored_meta["embedding_dim"], "stored_meta['embedding_dim']", min_value=1
                )
                if meta_dim != self._expected_dim:
                    raise ValueError(
                        f"Cached metadata embedding_dim ({meta_dim}) != "
                        f"expected_dim ({self._expected_dim})"
                    )

            raw_fids = archive["frame_ids"]
            raw_lids = archive["local_ids"]
            if not np.issubdtype(raw_fids.dtype, np.integer) or not np.issubdtype(
                raw_lids.dtype, np.integer
            ):
                raise ValueError(f"frame_ids and local_ids must be integer dtypes in {target_path}")
            frame_ids = np.asarray(raw_fids, dtype=np.int64)
            local_ids = np.asarray(raw_lids, dtype=np.int64)
            bboxes = np.asarray(archive["bboxes_xywh"], dtype=np.float32)
            embeddings = np.asarray(archive["embeddings"], dtype=np.float32)

            if frame_ids.ndim != 1 or local_ids.ndim != 1 or len(frame_ids) != len(local_ids):
                raise ValueError(f"Mismatched frame_ids/local_ids shape in {target_path}")
            n_entries = len(frame_ids)
            if bboxes.ndim != 2 or bboxes.shape != (n_entries, 4):
                raise ValueError(
                    f"Invalid bboxes_xywh shape {bboxes.shape}, expected ({n_entries}, 4)"
                )
            if embeddings.ndim != 2 or embeddings.shape != (n_entries, self._expected_dim):
                raise ValueError(
                    f"Invalid embeddings shape {embeddings.shape}, "
                    f"expected ({n_entries}, {self._expected_dim})"
                )
            if n_entries > 0:
                if np.any(frame_ids < 1) or np.any(local_ids < 1):
                    raise ValueError(f"frame_ids and local_ids must be >= 1 in {target_path}")
                if not np.isfinite(bboxes).all() or np.any(bboxes[:, 2:4] <= 0.0):
                    raise ValueError(f"Invalid bboxes_xywh values in {target_path}")
                if not np.isfinite(embeddings).all():
                    raise ValueError(f"Non-finite embedding values in {target_path}")
                norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
                if np.any(norms < 1e-6):
                    raise ValueError(f"Zero-norm embedding detected in {target_path}")

        result: dict[tuple[int, int], tuple[np.ndarray, tuple[float, float, float, float]]] = {}
        for idx in range(n_entries):
            key = (int(frame_ids[idx]), int(local_ids[idx]))
            if key in result:
                raise ValueError(f"Duplicate cache entry {key} in {target_path}")
            box = bboxes[idx]
            result[key] = (
                embeddings[idx].copy(),
                (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            )
        return result
