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
            count = len(det.xyxy)
            if len(det.conf) != count or len(det.cls_id) != count:
                raise ValueError(
                    f"Inconsistent detection array lengths at frame {idx}: "
                    f"xyxy={count}, conf={len(det.conf)}, cls_id={len(det.cls_id)}."
                )
            cursor += count
            offsets[idx + 1] = cursor
            if count > 0:
                xyxy_parts.append(np.asarray(det.xyxy, dtype=np.float32).reshape(count, 4))
                conf_parts.append(np.asarray(det.conf, dtype=np.float32).reshape(count))
                cls_parts.append(np.asarray(det.cls_id, dtype=np.int32).reshape(count))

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
            stored_meta = json.loads(archive["meta_json"].tobytes().decode("utf-8"))
            if self._expected_meta is not None and stored_meta != self._expected_meta:
                raise ValueError(
                    f"Detection cache metadata mismatch for {seq_name!r}: "
                    f"expected {self._expected_meta!r}, got {stored_meta!r}"
                )

            offsets = np.asarray(archive["offsets"], dtype=np.int64)
            xyxy = np.asarray(archive["xyxy"], dtype=np.float32)
            conf = np.asarray(archive["conf"], dtype=np.float32)
            cls_id = np.asarray(archive["cls_id"], dtype=np.int32)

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
