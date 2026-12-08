"""Pickle-free flat-array detection cache with strict metadata verification."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from edge.detectors.base import empty_detection
from tracking.types import Detection


def compute_cache_key(meta: dict[str, Any]) -> str:
    """Compute a deterministic 16-char SHA-256 cache key from detector metadata."""
    canonical = json.dumps(meta, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class CachedDetector:
    """Reads and writes per-sequence detections as flat NumPy arrays without pickle."""

    def __init__(
        self,
        cache_dir: Path | str,
        cache_key: str,
        expected_meta: dict[str, Any] | None = None,
    ) -> None:
        """Initialize cache storage scoped to ``cache_dir / cache_key``."""
        self._cache_dir = Path(cache_dir)
        self._cache_key = str(cache_key)
        self._expected_meta = expected_meta

    def _seq_path(self, seq_name: str) -> Path:
        return self._cache_dir / self._cache_key / f"{seq_name}.npz"

    def exists(self, seq_name: str) -> bool:
        """Return True if a cached ``.npz`` artifact exists for ``seq_name``."""
        return self._seq_path(seq_name).is_file()

    def save_sequence(
        self,
        seq_name: str,
        detections: Sequence[Detection],
        metadata: dict[str, Any],
    ) -> Path:
        """Persist per-frame detections and JSON metadata as pickle-free flat arrays."""
        target_path = self._seq_path(seq_name)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        offsets = np.zeros(len(detections) + 1, dtype=np.int64)
        xyxy_parts: list[np.ndarray] = []
        conf_parts: list[np.ndarray] = []
        cls_parts: list[np.ndarray] = []

        cursor = 0
        for idx, det in enumerate(detections):
            xyxy_arr = np.asarray(det.xyxy, dtype=np.float32)
            conf_arr = np.asarray(det.conf, dtype=np.float32)
            cls_arr = np.asarray(det.cls_id, dtype=np.int32)
            if xyxy_arr.ndim != 2 or xyxy_arr.shape[1] != 4:
                raise ValueError(
                    f"Invalid xyxy shape at frame {idx}: expected (N, 4), got {xyxy_arr.shape}."
                )
            if conf_arr.ndim != 1 or cls_arr.ndim != 1:
                raise ValueError(f"conf and cls_id at frame {idx} must be 1D arrays.")
            count = len(xyxy_arr)
            if len(conf_arr) != count or len(cls_arr) != count:
                raise ValueError(
                    f"Inconsistent detection array lengths at frame {idx}: "
                    f"xyxy={count}, conf={len(conf_arr)}, cls_id={len(cls_arr)}."
                )
            if count > 0 and (not np.isfinite(xyxy_arr).all() or not np.isfinite(conf_arr).all()):
                raise ValueError(f"Non-finite detection values at frame {idx}.")
            cursor += count
            offsets[idx + 1] = cursor
            if count > 0:
                xyxy_parts.append(np.ascontiguousarray(xyxy_arr))
                conf_parts.append(np.ascontiguousarray(conf_arr))
                cls_parts.append(np.ascontiguousarray(cls_arr))

        xyxy = np.concatenate(xyxy_parts, axis=0) if xyxy_parts else np.zeros((0, 4), np.float32)
        conf = np.concatenate(conf_parts, axis=0) if conf_parts else np.zeros((0,), np.float32)
        cls_id = np.concatenate(cls_parts, axis=0) if cls_parts else np.zeros((0,), np.int32)
        meta_bytes = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
        meta_json = np.frombuffer(meta_bytes, dtype=np.uint8).copy()

        tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp.npz")
        try:
            with tmp_path.open("wb") as fh:
                np.savez(
                    fh,
                    offsets=offsets,
                    xyxy=xyxy,
                    conf=conf,
                    cls_id=cls_id,
                    meta_json=meta_json,
                )
            os.replace(tmp_path, target_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return target_path

    def load_sequence(self, seq_name: str) -> list[Detection]:
        """Load cached detections for ``seq_name`` with ``allow_pickle=False``."""
        target_path = self._seq_path(seq_name)
        if not target_path.is_file():
            raise FileNotFoundError(f"Cached detection file not found: {target_path}")

        with np.load(target_path, allow_pickle=False) as archive:
            required = {"offsets", "xyxy", "conf", "cls_id", "meta_json"}
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(f"Missing keys in detection cache {target_path}: {sorted(missing)}")

            stored_meta = json.loads(archive["meta_json"].tobytes().decode("utf-8"))
            if self._expected_meta is not None and stored_meta != self._expected_meta:
                raise ValueError(
                    f"Detection cache metadata mismatch for {seq_name!r}: "
                    f"expected {self._expected_meta!r}, got {stored_meta!r}"
                )

            raw_offsets = archive["offsets"]
            if not np.issubdtype(raw_offsets.dtype, np.integer):
                raise ValueError(f"Cache offsets must be integer dtype, got {raw_offsets.dtype}")
            offsets = np.asarray(raw_offsets, dtype=np.int64)
            if offsets.ndim != 1 or len(offsets) < 1 or int(offsets[0]) != 0:
                raise ValueError(f"Invalid cache offsets array in {target_path}")
            if len(offsets) > 1 and not np.all(offsets[1:] >= offsets[:-1]):
                raise ValueError(f"Non-monotonic cache offsets in {target_path}")

            xyxy = np.asarray(archive["xyxy"], dtype=np.float32)
            conf = np.asarray(archive["conf"], dtype=np.float32)
            cls_id = np.asarray(archive["cls_id"], dtype=np.int32)
            if xyxy.ndim != 2 or xyxy.shape[1] != 4:
                raise ValueError(f"Invalid cached xyxy shape {xyxy.shape} in {target_path}")
            if conf.ndim != 1 or cls_id.ndim != 1:
                raise ValueError(f"Cached conf and cls_id must be 1D in {target_path}")
            if len(conf) != len(xyxy) or len(cls_id) != len(xyxy):
                raise ValueError(f"Mismatched cached detection lengths in {target_path}")
            if int(offsets[-1]) != len(xyxy):
                raise ValueError(
                    f"Cache offset tail {int(offsets[-1])} != len(xyxy) {len(xyxy)} in {target_path}"
                )
            if len(xyxy) > 0 and (not np.isfinite(xyxy).all() or not np.isfinite(conf).all()):
                raise ValueError(f"Non-finite values in cached detections at {target_path}")

        detections: list[Detection] = []
        for idx in range(len(offsets) - 1):
            start = int(offsets[idx])
            end = int(offsets[idx + 1])
            if start == end:
                detections.append(empty_detection())
            else:
                detections.append(
                    Detection(
                        xyxy=xyxy[start:end].copy(),
                        conf=conf[start:end].copy(),
                        cls_id=cls_id[start:end].copy(),
                    )
                )
        return detections
