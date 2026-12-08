"""Reproducible multi-camera MTMC evaluation runner (offline HAC and online sliding window)."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import heapq
import json
import math
import subprocess
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from common.schemas import (
    TrackletClosedEvent,
    TrackletKeyframeEvent,
    TrackletObject,
    TrackletUpdateEvent,
)
from edge.detectors.base import BaseDetector
from edge.detectors.cached_detector import CachedDetector, compute_cache_key
from edge.detectors.trt_detector import TrtDetector
from edge.detectors.ultralytics_detector import UltralyticsDetector
from edge.ingest import VideoFileSource
from eval.class_mapping import (
    CLASS_MAP_VERSION,
    VEHICLE_CANONICAL_CLS_IDS,
    filter_detections_by_class,
)
from eval.mtmc_metrics import MTMCBox, MTMCEvalResult, evaluate_mtmc
from tracking.mtmc.gallery import (
    GalleryEntry,
    InMemoryVectorGallery,
    QdrantVectorGallery,
    VectorGallery,
)
from tracking.mtmc.offline_associator import OfflineAssociatorConfig, OfflineMTMCAssociator
from tracking.mtmc.online_associator import OnlineAssociatorConfig, OnlineMTMCAssociator
from tracking.mtmc.pooling import QualityWeightedPooler
from tracking.mtmc.topology import CameraTopology, SpatioTemporalGraph, TrackletSummary
from tracking.reid.cache import ReIDEmbeddingCache, compute_reid_cache_key
from tracking.reid.embedder import (
    BaseReIDEmbedder,
    create_reid_embedder,
    decode_embedding_f16_b64,
    encode_embedding_f16_b64,
    extract_bbox_crop,
    normalize_and_validate_embeddings,
)
from tracking.reid.quality_gate import (
    FallbackKeyframeCandidate,
    KeyframeCandidate,
    LazyQualityGate,
    QualityGateConfig,
    TriggerReason,
)
from tracking.sct.factory import create_tracker
from tracking.types import CANONICAL_ID_TO_NAME, ClosedTrackEvent, Detection, TrackState

_DEFAULT_MTMC_CONFIG = Path("configs/mtmc/e5_rerank_hac_synthehicle.yaml")
_DEFAULT_TRAJ_SAMPLE_MS = 200
_WIRE_UPDATE_BUCKET_MS = 200  # 5 Hz coalesced updates


@dataclass(frozen=True, slots=True)
class _CommittedKeyframe:
    cam_id: str
    local_id: int
    cls_id: int
    cls_name: str
    frame_id: int
    ts_ms: int
    trigger_reason: TriggerReason
    quality_score: float
    occlusion_iou: float
    world_xy: tuple[float, float] | None
    embedding: np.ndarray
    is_fallback: bool


def _make_committed_keyframe(
    *,
    cam_id: str,
    candidate: KeyframeCandidate | FallbackKeyframeCandidate,
    embedding: np.ndarray,
    topology: CameraTopology,
    has_homog: bool,
    is_fallback: bool,
) -> _CommittedKeyframe:
    world_xy = topology.project_foot_to_world(cam_id, candidate.foot_xy) if has_homog else None
    return _CommittedKeyframe(
        cam_id=cam_id,
        local_id=candidate.local_id,
        cls_id=candidate.cls_id,
        cls_name=candidate.cls_name,
        frame_id=candidate.frame_id,
        ts_ms=candidate.ts_ms,
        trigger_reason=candidate.trigger_reason,
        quality_score=candidate.quality_score,
        occlusion_iou=candidate.occlusion_iou,
        world_xy=world_xy,
        embedding=embedding,
        is_fallback=is_fallback,
    )


@dataclass(slots=True)
class _CameraPipelineOutput:
    cam_id: str
    fps: float
    seq_length: int
    frame_wh: tuple[int, int]
    det_cache_hit: bool
    reid_cache_hit: bool
    reid_forward_passes: int
    reid_skipped_boxes: int
    wire_bytes: int
    frame_tracks: list[tuple[int, int, list[TrackState], list[ClosedTrackEvent]]]
    flushed_closed: list[ClosedTrackEvent]
    keyframes: list[_CommittedKeyframe]
    tracklet_summaries: list[TrackletSummary]
    unembedded_local_ids: list[int]


def _get_git_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _compute_config_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _read_cam_seqinfo(cam_dir: Path) -> tuple[float, int, tuple[int, int]]:
    ini_path = cam_dir / "seqinfo.ini"
    if not ini_path.is_file():
        raise FileNotFoundError(f"Missing seqinfo.ini at {ini_path}")
    parser = configparser.ConfigParser()
    parser.read(ini_path, encoding="utf-8")
    if not parser.has_section("Sequence"):
        raise ValueError(f"Missing [Sequence] section in {ini_path}")
    sec = parser["Sequence"]
    fps = float(sec.get("frameRate", "10"))
    seq_len = int(sec["seqLength"])
    im_w = int(sec.get("imWidth", "1920"))
    im_h = int(sec.get("imHeight", "1080"))
    if not math.isfinite(fps) or fps <= 0.0 or seq_len <= 0:
        raise ValueError(f"Invalid seqinfo values in {ini_path}: fps={fps}, seqLength={seq_len}")
    return fps, seq_len, (im_w, im_h)


def _has_valid_crop_bounds(
    bbox_xywh: tuple[float, float, float, float],
    frame_wh: tuple[int, int],
) -> bool:
    x, y, w, h = bbox_xywh
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0.0 or h <= 0.0:
        return False
    img_w, img_h = frame_wh
    x1 = max(0, math.floor(x))
    y1 = max(0, math.floor(y))
    x2 = min(img_w, math.ceil(x + w))
    y2 = min(img_h, math.ceil(y + h))
    return (x2 - x1) >= 2 and (y2 - y1) >= 2


def _resolve_detector(
    cfg: Mapping[str, Any],
    detector: BaseDetector | None,
) -> tuple[BaseDetector, dict[str, Any], str]:
    det_cfg = dict(cfg.get("detector", {}))
    if detector is None:
        det_type = str(det_cfg.get("type", "ultralytics")).strip().lower()
        conf_floor = float(det_cfg.get("conf_floor", det_cfg.get("conf_thres", 0.10)))
        if det_type == "ultralytics":
            detector = UltralyticsDetector(
                model_path=det_cfg.get("model_path", "models/yolo11s.pt"),
                imgsz=int(det_cfg.get("imgsz", 640)),
                conf_floor=conf_floor,
                iou=float(det_cfg.get("iou", 0.70)),
                max_det=int(det_cfg.get("max_det", 500)),
                agnostic_nms=bool(det_cfg.get("agnostic_nms", True)),
                device=str(det_cfg.get("device", "cuda:0")),
                use_half=bool(det_cfg.get("use_half", True)),
            )
        elif det_type == "trt":
            detector = TrtDetector(
                model_path=det_cfg.get("model_path"),
                engine_path=det_cfg.get("engine_path"),
                imgsz=int(det_cfg.get("imgsz", 640)),
                conf_floor=conf_floor,
                iou=float(det_cfg.get("iou", 0.70)),
                max_det=int(det_cfg.get("max_det", 500)),
                agnostic_nms=bool(det_cfg.get("agnostic_nms", True)),
                device=str(det_cfg.get("device", "cuda:0")),
                preprocess_mode=det_cfg.get("preprocess_mode", "cpu"),
            )
        else:
            raise ValueError(f"Unsupported detector type: {det_type!r}")

    if callable(getattr(detector, "cache_metadata", None)):
        cache_meta = dict(detector.cache_metadata())  # type: ignore[attr-defined]
    else:
        cache_meta = {
            **det_cfg,
            "detector_class": type(detector).__name__,
            "class_map_version": CLASS_MAP_VERSION,
        }

    if callable(getattr(detector, "cache_key", None)):
        cache_key = str(detector.cache_key())  # type: ignore[attr-defined]
    else:
        cache_key = compute_cache_key(cache_meta)
    return detector, cache_meta, cache_key


def _resolve_reid_embedder(
    cfg: Mapping[str, Any],
    reid_embedder: BaseReIDEmbedder | None,
) -> tuple[BaseReIDEmbedder, dict[str, Any]]:
    reid_cfg = dict(cfg.get("reid", {}))
    if reid_embedder is None:
        reid_embedder = create_reid_embedder(reid_cfg)

    if callable(getattr(reid_embedder, "cache_metadata", None)):
        meta = dict(reid_embedder.cache_metadata())  # type: ignore[attr-defined]
    else:
        meta = {
            "backend": type(reid_embedder).__name__,
            "embedding_dim": int(reid_embedder.embedding_dim),
            "reid_model_hash": _compute_config_hash(reid_cfg),
            "reid_preprocess_version": "default",
        }
    return reid_embedder, meta


def _build_quality_gate_config(raw_cfg: Mapping[str, Any] | None) -> QualityGateConfig:
    cfg = dict(raw_cfg or {})
    if "weights" in cfg:
        cfg["weights"] = tuple(float(w) for w in cfg["weights"])
    if "area_ref_px_by_class" in cfg and cfg["area_ref_px_by_class"] is not None:
        cfg["area_ref_px_by_class"] = {
            int(k): float(v) for k, v in dict(cfg["area_ref_px_by_class"]).items()
        }
    if "exit_rois" in cfg and cfg["exit_rois"] is not None:
        cfg["exit_rois"] = tuple(
            tuple((float(pt[0]), float(pt[1])) for pt in poly) for poly in cfg["exit_rois"]
        )
    return QualityGateConfig(**cfg)


def _build_pooler(raw_cfg: Mapping[str, Any] | None) -> QualityWeightedPooler:
    cfg = dict(raw_cfg or {})
    return QualityWeightedPooler(
        mode=cfg.get("mode", "quality_weighted"),
        gamma=float(cfg.get("gamma", 3.0)),
        expected_dim=int(cfg.get("expected_dim", 512)),
        max_samples=cfg.get("max_samples"),
    )


def _build_st_graph(
    topology: CameraTopology,
    raw_cfg: Mapping[str, Any] | None,
) -> SpatioTemporalGraph:
    cfg = dict(raw_cfg or {})
    return SpatioTemporalGraph(
        topology=topology,
        use_cross_cam_st=bool(cfg.get("use_cross_cam_st", True)),
        allow_same_cam_relink=bool(cfg.get("allow_same_cam_relink", False)),
        same_cam_max_gap_ms=int(cfg.get("same_cam_max_gap_ms", 2000)),
        max_sync_diff_ms=int(cfg.get("max_sync_diff_ms", 500)),
        d_max_nominal_m=float(cfg.get("d_max_nominal_m", 2.5)),
        d_max_occluded_m=float(cfg.get("d_max_occluded_m", 4.5)),
        overlap_tolerance_ms=int(cfg.get("overlap_tolerance_ms", 500)),
        vehicle_group_compatible=bool(cfg.get("vehicle_group_compatible", True)),
        reject_unconnected_cameras=bool(cfg.get("reject_unconnected_cameras", True)),
    )


def _resolve_scenes_and_paths(
    cfg: Mapping[str, Any],
    *,
    dataset_dir: Path | str | None,
    scenes_override: Sequence[str] | None,
) -> tuple[Path, str, list[str], dict[str, Any]]:
    dataset_cfg: dict[str, Any] = {}
    if cfg.get("dataset_config"):
        ds_path = Path(str(cfg["dataset_config"]))
        if not ds_path.is_file():
            raise FileNotFoundError(f"Missing dataset_config file: {ds_path}")
        dataset_cfg = dict(yaml.safe_load(ds_path.read_text(encoding="utf-8")) or {})

    if dataset_dir is not None:
        prepared_dir = Path(dataset_dir)
    elif cfg.get("prepared_dir"):
        prepared_dir = Path(str(cfg["prepared_dir"]))
    elif dataset_cfg.get("prepared_dir"):
        prepared_dir = Path(str(dataset_cfg["prepared_dir"]))
    else:
        raise ValueError("Config must specify prepared_dir or dataset_config.")

    if not prepared_dir.is_dir():
        raise FileNotFoundError(f"Prepared dataset directory not found: {prepared_dir}")

    dataset_name = str(
        cfg.get("dataset_name") or dataset_cfg.get("dataset_name") or prepared_dir.name
    )

    if scenes_override is not None:
        scenes = list(scenes_override)
    elif cfg.get("scenes"):
        scenes = list(cfg["scenes"])
    elif isinstance(dataset_cfg.get("scenes"), Mapping):
        scenes = list(dataset_cfg["scenes"].keys())
    else:
        scenes = sorted(
            p.name
            for p in prepared_dir.iterdir()
            if p.is_dir() and (p / "gt_mtmc.txt").is_file() and (p / "topology.yaml").is_file()
        )
    if not scenes:
        raise ValueError(f"No scenes resolved under {prepared_dir}")

    return prepared_dir, dataset_name, scenes, dataset_cfg


def _load_scene_gt(gt_mtmc_path: Path) -> dict[str, list[MTMCBox]]:
    if not gt_mtmc_path.is_file():
        raise FileNotFoundError(f"Missing gt_mtmc.txt at {gt_mtmc_path}")
    gt_per_cam: dict[str, list[MTMCBox]] = defaultdict(list)
    for row_idx, raw_line in enumerate(gt_mtmc_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 10:
            raise ValueError(f"Invalid gt_mtmc.txt row {row_idx} in {gt_mtmc_path}: {line!r}")
        cam_id = parts[0]
        global_id = int(float(parts[1]))
        frame_id = int(float(parts[2]))
        x, y, w, h = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
        cls_id = int(float(parts[9]))
        gt_per_cam[cam_id].append(
            MTMCBox(
                frame_id=frame_id,
                track_id=global_id,
                xywh=(x, y, w, h),
                conf=1.0,
                cls_id=cls_id,
            )
        )
    return dict(gt_per_cam)


def _detect_video_sequence(
    video_path: Path,
    seqinfo_path: Path,
    cam_id: str,
    detector: BaseDetector,
    batch_size: int,
) -> list[Detection]:
    detections: list[Detection] = []
    batch_images: list[np.ndarray] = []
    with VideoFileSource(video_path, cam_id=cam_id, seqinfo_path=seqinfo_path) as source:
        while (pkt := source.read()) is not None:
            batch_images.append(pkt.image_bgr)
            if len(batch_images) >= batch_size:
                detections.extend(detector.predict_batch(batch_images))
                batch_images.clear()
        if batch_images:
            detections.extend(detector.predict_batch(batch_images))
    return detections


def _run_sct_on_detections(
    detections: Sequence[Detection],
    *,
    fps: float,
    tracker_cfg: Mapping[str, Any],
) -> tuple[list[tuple[int, int, list[TrackState], list[ClosedTrackEvent]]], list[ClosedTrackEvent]]:
    tracker = create_tracker(tracker_cfg, fps=fps)
    frame_records: list[tuple[int, int, list[TrackState], list[ClosedTrackEvent]]] = []
    for idx, det in enumerate(detections):
        frame_id = idx + 1
        ts_ms = round(idx * 1000.0 / fps)
        active_tracks, closed_events = tracker.update(det, frame_id=frame_id, ts_ms=ts_ms)
        frame_records.append((frame_id, ts_ms, list(active_tracks), list(closed_events)))
    flushed_closed = list(tracker.flush_closed())
    return frame_records, flushed_closed


def _extract_and_commit_streaming(
    *,
    video_path: Path,
    seqinfo_path: Path,
    cam_id: str,
    frame_records: Sequence[tuple[int, int, list[TrackState], list[ClosedTrackEvent]]],
    flushed_closed: Sequence[ClosedTrackEvent],
    frame_wh: tuple[int, int],
    gate_cfg: QualityGateConfig,
    topology: CameraTopology,
    embedder: BaseReIDEmbedder,
    avail_embs: dict[tuple[int, int], np.ndarray],
    merged_entries: dict[tuple[int, int], tuple[np.ndarray, tuple[float, float, float, float]]],
) -> tuple[list[_CommittedKeyframe], int, int, dict[int, int]]:
    """Stream video frames to extract missing Re-ID crops in exact LazyQualityGate order."""
    gate = LazyQualityGate(gate_cfg)
    committed: list[_CommittedKeyframe] = []
    forward_passes = 0
    skipped_boxes = 0
    closed_sent_counts: dict[int, int] = {}
    has_homog = topology.has_homography(cam_id)
    expected_dim = embedder.embedding_dim
    max_batch = max(1, int(getattr(embedder, "_max_batch_size", 32)))
    fallback_crops: dict[int, np.ndarray] = {}

    # When gate is disabled (M-Base), every valid box is triggered regardless of prior commits,
    # so we can safely accumulate crops across frames up to max_batch for high GPU throughput.
    batch_across_frames = not gate_cfg.enabled
    pending_records: list[tuple[Any, bool, list[int] | None]] = []
    pending_crops: list[np.ndarray] = []

    def _flush_pending() -> None:
        nonlocal forward_passes
        if not pending_crops:
            return
        raw = embedder.extract_batch(pending_crops)
        normed, valid_mask = normalize_and_validate_embeddings(raw, expected_dim=expected_dim)
        for idx, (cand, is_fb, fb_track_lids) in enumerate(pending_records):
            if not bool(valid_mask[idx]):
                continue
            emb = normed[idx].astype(np.float32, copy=False)
            key = (cand.frame_id, cand.local_id)
            avail_embs[key] = emb
            merged_entries[key] = (emb, cand.bbox_xywh)
            if not is_fb:
                if not batch_across_frames:
                    gate.commit_keyframe(
                        cand.local_id,
                        ts_ms=cand.ts_ms,
                        quality_score=cand.quality_score,
                        trigger_reason=cand.trigger_reason,
                    )
            else:
                closed_sent_counts[cand.local_id] = closed_sent_counts.get(cand.local_id, 0) + 1
            if fb_track_lids is not None:
                fallback_crops.pop(cand.local_id, None)
            forward_passes += 1
            committed.append(
                _make_committed_keyframe(
                    cam_id=cam_id,
                    candidate=cand,
                    embedding=emb,
                    topology=topology,
                    has_homog=has_homog,
                    is_fallback=is_fb,
                )
            )
        pending_records.clear()
        pending_crops.clear()

    def _handle_closed(closed_evs: Sequence[ClosedTrackEvent], active_lids: set[int]) -> None:
        nonlocal forward_passes
        fallbacks, sent_counts = gate.on_tracks_closed(closed_evs)
        for cev in closed_evs:
            closed_sent_counts[cev.local_id] = sent_counts.get(cev.local_id, 0)
        fb_ids = {fb.local_id for fb in fallbacks}
        for cev in closed_evs:
            if cev.local_id not in fb_ids:
                fallback_crops.pop(cev.local_id, None)
        for fb in fallbacks:
            crop = fallback_crops.pop(fb.local_id, None)
            if fb.local_id in active_lids:
                continue
            key = (fb.frame_id, fb.local_id)
            emb = avail_embs.get(key)
            if emb is not None:
                forward_passes += 1
                closed_sent_counts[fb.local_id] = closed_sent_counts.get(fb.local_id, 0) + 1
                committed.append(
                    _make_committed_keyframe(
                        cam_id=cam_id,
                        candidate=fb,
                        embedding=emb,
                        topology=topology,
                        has_homog=has_homog,
                        is_fallback=True,
                    )
                )
            elif crop is not None:
                pending_crops.append(crop)
                pending_records.append((fb, True, [fb.local_id]))
                if len(pending_crops) >= max_batch:
                    _flush_pending()

    with VideoFileSource(video_path, cam_id=cam_id, seqinfo_path=seqinfo_path) as source:
        for frame_id, ts_ms, active_tracks, closed_events in frame_records:
            pkt = source.read()
            if pkt is None:
                raise RuntimeError(
                    f"Video {video_path} ended early before expected frame {frame_id}"
                )
            candidates = gate.evaluate(
                active_tracks,
                frame_id=frame_id,
                ts_ms=ts_ms,
                frame_wh=frame_wh,
                frame_bgr=pkt.image_bgr,
            )
            for fb in gate.consume_fallback_updates():
                fb_crop = extract_bbox_crop(pkt.image_bgr, fb.bbox_xywh)
                if fb_crop is not None:
                    fallback_crops[fb.local_id] = fb_crop

            skipped_here = max(0, len(active_tracks) - len(candidates))
            active_lids: set[int] = set()
            for cand in candidates:
                key = (cand.frame_id, cand.local_id)
                emb = avail_embs.get(key)
                if emb is not None:
                    active_lids.add(cand.local_id)
                    gate.commit_keyframe(
                        cand.local_id,
                        ts_ms=cand.ts_ms,
                        quality_score=cand.quality_score,
                        trigger_reason=cand.trigger_reason,
                    )
                    forward_passes += 1
                    committed.append(
                        _make_committed_keyframe(
                            cam_id=cam_id,
                            candidate=cand,
                            embedding=emb,
                            topology=topology,
                            has_homog=has_homog,
                            is_fallback=False,
                        )
                    )
                    continue

                crop = extract_bbox_crop(pkt.image_bgr, cand.bbox_xywh)
                if crop is None:
                    skipped_here += 1
                    continue
                active_lids.add(cand.local_id)
                if batch_across_frames:
                    # Safe for M-Base because subsequent frames trigger regardless of prior state.
                    gate.commit_keyframe(
                        cand.local_id,
                        ts_ms=cand.ts_ms,
                        quality_score=cand.quality_score,
                        trigger_reason=cand.trigger_reason,
                    )
                pending_crops.append(crop)
                pending_records.append((cand, False, None))
                if len(pending_crops) >= max_batch:
                    _flush_pending()

            if not batch_across_frames and pending_crops:
                _flush_pending()
            skipped_boxes += skipped_here
            _handle_closed(closed_events, active_lids)

        _handle_closed(flushed_closed, set())
        _flush_pending()

    return committed, forward_passes, skipped_boxes, closed_sent_counts


def _simulate_gate_with_embeddings(
    *,
    cam_id: str,
    frame_records: Sequence[tuple[int, int, list[TrackState], list[ClosedTrackEvent]]],
    flushed_closed: Sequence[ClosedTrackEvent],
    frame_wh: tuple[int, int],
    gate_cfg: QualityGateConfig,
    topology: CameraTopology,
    available_embeddings: Mapping[tuple[int, int], np.ndarray],
    collect_missing_from_gate: bool,
) -> tuple[
    list[_CommittedKeyframe],
    int,
    int,
    dict[int, int],
    dict[int, list[tuple[int, tuple[float, float, float, float]]]],
]:
    """Run LazyQualityGate over SCT frames; returns keyframes, passes, skips, closed sent counts, missing."""
    if gate_cfg.weights[3] > 0.0:
        raise ValueError(
            "weights[3] (w_sharp) > 0.0 is unsupported in cached simulation where frame_bgr is None"
        )
    gate = LazyQualityGate(gate_cfg)
    committed: list[_CommittedKeyframe] = []
    forward_passes = 0
    skipped_boxes = 0
    closed_sent_counts: dict[int, int] = {}
    missing_by_frame: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = defaultdict(list)
    seen_missing: set[tuple[int, int]] = set()
    has_homog = topology.has_homography(cam_id)

    def _handle_fallback_list(closed_evs: Sequence[ClosedTrackEvent], active_lids: set[int]) -> None:
        nonlocal forward_passes
        fallbacks, sent_counts = gate.on_tracks_closed(closed_evs)
        for cev in closed_evs:
            closed_sent_counts[cev.local_id] = sent_counts.get(cev.local_id, 0)
        for fb in fallbacks:
            if fb.local_id in active_lids:
                continue
            if not _has_valid_crop_bounds(fb.bbox_xywh, frame_wh):
                continue
            key = (fb.frame_id, fb.local_id)
            emb = available_embeddings.get(key)
            if emb is None:
                if collect_missing_from_gate and key not in seen_missing:
                    seen_missing.add(key)
                    missing_by_frame[fb.frame_id].append((fb.local_id, fb.bbox_xywh))
                continue
            forward_passes += 1
            closed_sent_counts[fb.local_id] = closed_sent_counts.get(fb.local_id, 0) + 1
            committed.append(
                _make_committed_keyframe(
                    cam_id=cam_id,
                    candidate=fb,
                    embedding=emb,
                    topology=topology,
                    has_homog=has_homog,
                    is_fallback=True,
                )
            )

    for frame_id, ts_ms, active_tracks, closed_events in frame_records:
        candidates = gate.evaluate(
            active_tracks,
            frame_id=frame_id,
            ts_ms=ts_ms,
            frame_wh=frame_wh,
            frame_bgr=None,
        )
        skipped_here = max(0, len(active_tracks) - len(candidates))
        active_cands_lids: set[int] = set()
        for cand in candidates:
            if not _has_valid_crop_bounds(cand.bbox_xywh, frame_wh):
                skipped_here += 1
                continue
            active_cands_lids.add(cand.local_id)
            key = (cand.frame_id, cand.local_id)
            emb = available_embeddings.get(key)
            if emb is None:
                if collect_missing_from_gate and key not in seen_missing:
                    seen_missing.add(key)
                    missing_by_frame[cand.frame_id].append((cand.local_id, cand.bbox_xywh))
                continue
            gate.commit_keyframe(
                cand.local_id,
                ts_ms=cand.ts_ms,
                quality_score=cand.quality_score,
                trigger_reason=cand.trigger_reason,
            )
            forward_passes += 1
            committed.append(
                _make_committed_keyframe(
                    cam_id=cam_id,
                    candidate=cand,
                    embedding=emb,
                    topology=topology,
                    has_homog=has_homog,
                    is_fallback=False,
                )
            )
        skipped_boxes += skipped_here
        _handle_fallback_list(closed_events, active_cands_lids)

    _handle_fallback_list(flushed_closed, set())
    return committed, forward_passes, skipped_boxes, closed_sent_counts, dict(missing_by_frame)


def _compute_wire_bytes(
    *,
    cam_id: str,
    fps: float,
    topology: CameraTopology,
    frame_records: Sequence[tuple[int, int, list[TrackState], list[ClosedTrackEvent]]],
    flushed_closed: Sequence[ClosedTrackEvent],
    keyframes: Sequence[_CommittedKeyframe],
    closed_sent_counts: Mapping[int, int],
) -> int:
    """Measure JSON payload bytes for 5 Hz updates, keyframes, and closed lifecycle events."""
    total_bytes = 0
    has_homog = topology.has_homography(cam_id)
    coord_space = "world" if has_homog else "pixel"

    # Coalesce updates in 200 ms buckets (5 Hz), publishing the latest non-empty update per bucket.
    latest_per_bucket: dict[int, tuple[int, int, list[TrackState]]] = {}
    for frame_id, ts_ms, active_tracks, _ in frame_records:
        bucket = ts_ms // _WIRE_UPDATE_BUCKET_MS
        latest_per_bucket[bucket] = (frame_id, ts_ms, active_tracks)

    for bucket in sorted(latest_per_bucket):
        frame_id, ts_ms, active_tracks = latest_per_bucket[bucket]
        if not active_tracks:
            continue
        objs = [
            TrackletObject(
                local_id=trk.local_id,
                cls_id=trk.cls_id,
                cls_name=trk.cls_name,
                conf=min(1.0, max(0.0, float(trk.conf))),
                bbox_xywh=list(trk.bbox_xywh),
                foot_xy=list(trk.foot_xy),
                world_xy=(
                    list(pt)
                    if (
                        has_homog
                        and (pt := topology.project_foot_to_world(cam_id, trk.foot_xy)) is not None
                    )
                    else None
                ),
                is_occluded=trk.is_occluded,
            )
            for trk in active_tracks
        ]
        upd_ev = TrackletUpdateEvent(
            cam_id=cam_id,
            edge_node_id="eval",
            frame_id=frame_id,
            ts_ms=ts_ms,
            fps=fps,
            coord_space=coord_space,
            objects=objs,
        )
        total_bytes += len(upd_ev.model_dump_json().encode("utf-8"))

    for kf in keyframes:
        kf_ev = TrackletKeyframeEvent(
            cam_id=kf.cam_id,
            local_id=kf.local_id,
            cls_name=kf.cls_name,
            frame_id=kf.frame_id,
            ts_ms=kf.ts_ms,
            trigger_reason=kf.trigger_reason,
            quality_score=kf.quality_score,
            occlusion_iou=kf.occlusion_iou,
            world_xy=list(kf.world_xy) if kf.world_xy is not None else None,
            emb_b64=encode_embedding_f16_b64(kf.embedding, expected_dim=len(kf.embedding)),
        )
        total_bytes += len(kf_ev.model_dump_json().encode("utf-8"))

    all_closed = [ev for _, _, _, closed in frame_records for ev in closed] + list(flushed_closed)
    for cev in all_closed:
        closed_ev = TrackletClosedEvent(
            cam_id=cam_id,
            local_id=cev.local_id,
            start_ts_ms=cev.start_ts_ms,
            end_ts_ms=cev.end_ts_ms,
            total_frames=cev.total_frames,
            keyframes_sent=closed_sent_counts.get(cev.local_id, cev.keyframes_sent),
        )
        total_bytes += len(closed_ev.model_dump_json().encode("utf-8"))

    return total_bytes


def _build_tracklet_summaries(
    *,
    cam_id: str,
    frame_records: Sequence[tuple[int, int, list[TrackState], list[ClosedTrackEvent]]],
    keyframes: Sequence[_CommittedKeyframe],
    topology: CameraTopology,
    pooler: QualityWeightedPooler,
) -> tuple[list[TrackletSummary], list[int]]:
    has_homog = topology.has_homography(cam_id)
    kfs_by_local: dict[int, list[_CommittedKeyframe]] = defaultdict(list)
    for kf in keyframes:
        kfs_by_local[kf.local_id].append(kf)

    spans: dict[int, list[int]] = {}
    cls_votes: dict[int, Counter[int]] = defaultdict(Counter)
    occluded_any: dict[int, bool] = defaultdict(bool)
    trajs: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    last_traj_ts: dict[int, int] = {}
    start_world: dict[int, tuple[float, float]] = {}
    end_world: dict[int, tuple[float, float]] = {}

    for _, ts_ms, active_tracks, _ in frame_records:
        for trk in active_tracks:
            lid = trk.local_id
            if lid not in spans:
                spans[lid] = [ts_ms, ts_ms]
            else:
                spans[lid][1] = ts_ms
            cls_votes[lid][int(trk.cls_id)] += 1
            if trk.is_occluded:
                occluded_any[lid] = True
            if has_homog:
                pt = topology.project_foot_to_world(cam_id, trk.foot_xy)
                if pt is not None:
                    if lid not in start_world:
                        start_world[lid] = pt
                    end_world[lid] = pt
                    prev_ts = last_traj_ts.get(lid)
                    if prev_ts is None or (ts_ms - prev_ts) >= _DEFAULT_TRAJ_SAMPLE_MS:
                        trajs[lid].append((ts_ms, pt[0], pt[1]))
                        last_traj_ts[lid] = ts_ms

    summaries: list[TrackletSummary] = []
    unembedded_local_ids: list[int] = []

    for lid in sorted(spans):
        kf_list = kfs_by_local.get(lid)
        if not kf_list:
            unembedded_local_ids.append(lid)
            continue

        # Simulate wire float16 quantization parity with Central MTMC receiver.
        embs = [
            decode_embedding_f16_b64(
                encode_embedding_f16_b64(kf.embedding, expected_dim=pooler.expected_dim),
                expected_dim=pooler.expected_dim,
            )
            for kf in kf_list
        ]
        quals = [kf.quality_score for kf in kf_list]
        pooled = pooler.pool(embs, quals)

        maj_cls_id = cls_votes[lid].most_common(1)[0][0]
        cls_name = CANONICAL_ID_TO_NAME.get(maj_cls_id, "car")
        start_ts, end_ts = spans[lid]
        summaries.append(
            TrackletSummary(
                tracklet_instance_uid=f"{cam_id}:{lid}#1",
                cam_id=cam_id,
                local_id=lid,
                cls_id=maj_cls_id,
                cls_name=cls_name,
                start_ts_ms=start_ts,
                end_ts_ms=end_ts,
                pooled_embedding=pooled,
                best_quality=max(quals),
                is_occluded=bool(occluded_any[lid]),
                world_trajectory=tuple(trajs.get(lid, ())),
                start_world_xy=start_world.get(lid),
                end_world_xy=end_world.get(lid),
            )
        )

    return summaries, unembedded_local_ids


def _run_camera_pipeline(
    *,
    cam_id: str,
    cam_dir: Path,
    cache_root: Path,
    detector: BaseDetector,
    det_cache_meta: dict[str, Any],
    det_cache_key: str,
    batch_size: int,
    tracker_cfg: Mapping[str, Any],
    reid_embedder: BaseReIDEmbedder,
    reid_meta: Mapping[str, Any],
    gate_cfg: QualityGateConfig,
    topology: CameraTopology,
    pooler: QualityWeightedPooler,
    state: dict[str, bool],
) -> _CameraPipelineOutput:
    video_path = cam_dir / "video.mp4"
    seqinfo_path = cam_dir / "seqinfo.ini"
    fps, seq_length, frame_wh = _read_cam_seqinfo(cam_dir)

    det_cache = CachedDetector(
        cache_dir=cache_root,
        cache_key=f"det_{det_cache_key}",
        expected_meta=det_cache_meta,
    )
    det_cache_hit = False
    if det_cache.exists(cam_id):
        loaded_dets = det_cache.load_sequence(cam_id)
        if len(loaded_dets) == seq_length:
            raw_dets = loaded_dets
            det_cache_hit = True
        else:
            raw_dets = []
    else:
        raw_dets = []

    if not det_cache_hit:
        if not state["det_warmed"]:
            detector.warmup()
            state["det_warmed"] = True
        raw_dets = _detect_video_sequence(
            video_path=video_path,
            seqinfo_path=seqinfo_path,
            cam_id=cam_id,
            detector=detector,
            batch_size=batch_size,
        )
        det_cache.save_sequence(cam_id, raw_dets, det_cache_meta)

    veh_dets = filter_detections_by_class(raw_dets, VEHICLE_CANONICAL_CLS_IDS)
    frame_records, flushed_closed = _run_sct_on_detections(
        veh_dets, fps=fps, tracker_cfg=tracker_cfg
    )

    sct_hash = _compute_config_hash(tracker_cfg)
    full_reid_meta = {
        **reid_meta,
        "det_cache_key": det_cache_key,
        "sct_config_hash": sct_hash,
        "min_area_px": float(gate_cfg.min_area_px),
    }
    reid_cache_key = compute_reid_cache_key(full_reid_meta)
    reid_cache = ReIDEmbeddingCache(
        cache_dir=cache_root,
        cache_key=f"reid_{reid_cache_key}",
        expected_meta=full_reid_meta,
        expected_dim=reid_embedder.embedding_dim,
    )

    cached_entries: dict[tuple[int, int], tuple[np.ndarray, tuple[float, float, float, float]]] = {}
    reid_cache_hit = False
    if reid_cache.exists(cam_id):
        cached_entries = reid_cache.load_sequence(cam_id)

    avail_embs: dict[tuple[int, int], np.ndarray] = {k: v[0] for k, v in cached_entries.items()}
    committed, fwd_passes, skip_boxes, closed_sent_counts, missing_by_frame = (
        _simulate_gate_with_embeddings(
            cam_id=cam_id,
            frame_records=frame_records,
            flushed_closed=flushed_closed,
            frame_wh=frame_wh,
            gate_cfg=gate_cfg,
            topology=topology,
            available_embeddings=avail_embs,
            collect_missing_from_gate=True,
        )
    )

    if not missing_by_frame:
        reid_cache_hit = reid_cache.exists(cam_id)
    else:
        if not state["reid_warmed"]:
            reid_embedder.warmup()
            state["reid_warmed"] = True

        merged_entries = dict(cached_entries)
        committed, fwd_passes, skip_boxes, closed_sent_counts = _extract_and_commit_streaming(
            video_path=video_path,
            seqinfo_path=seqinfo_path,
            cam_id=cam_id,
            frame_records=frame_records,
            flushed_closed=flushed_closed,
            frame_wh=frame_wh,
            gate_cfg=gate_cfg,
            topology=topology,
            embedder=reid_embedder,
            avail_embs=avail_embs,
            merged_entries=merged_entries,
        )
        reid_cache.save_sequence(cam_id, merged_entries, full_reid_meta)
        reid_cache_hit = False

    wire_bytes = _compute_wire_bytes(
        cam_id=cam_id,
        fps=fps,
        topology=topology,
        frame_records=frame_records,
        flushed_closed=flushed_closed,
        keyframes=committed,
        closed_sent_counts=closed_sent_counts,
    )
    summaries, unembedded = _build_tracklet_summaries(
        cam_id=cam_id,
        frame_records=frame_records,
        keyframes=committed,
        topology=topology,
        pooler=pooler,
    )

    return _CameraPipelineOutput(
        cam_id=cam_id,
        fps=fps,
        seq_length=seq_length,
        frame_wh=frame_wh,
        det_cache_hit=det_cache_hit,
        reid_cache_hit=reid_cache_hit,
        reid_forward_passes=fwd_passes,
        reid_skipped_boxes=skip_boxes,
        wire_bytes=wire_bytes,
        frame_tracks=frame_records,
        flushed_closed=flushed_closed,
        keyframes=committed,
        tracklet_summaries=summaries,
        unembedded_local_ids=unembedded,
    )


def _gid_str_to_int(gid_map: dict[str, int], gid_str: str) -> int:
    if gid_str not in gid_map:
        gid_map[gid_str] = len(gid_map) + 1
    return gid_map[gid_str]


def _build_pred_boxes(
    cam_outputs: Mapping[str, _CameraPipelineOutput],
    uid_to_gid: Mapping[str, str],
) -> dict[str, list[MTMCBox]]:
    gid_to_int: dict[str, int] = {}
    pred_per_cam: dict[str, list[MTMCBox]] = {}

    for cam_id in sorted(cam_outputs):
        out = cam_outputs[cam_id]
        local_to_int_gid: dict[int, int] = {}
        for trk_sum in out.tracklet_summaries:
            gid_str = uid_to_gid.get(trk_sum.tracklet_instance_uid)
            if gid_str is None:
                gid_str = f"UNASSOC_{cam_id}_{trk_sum.local_id}"
            local_to_int_gid[trk_sum.local_id] = _gid_str_to_int(gid_to_int, gid_str)
        for lid in out.unembedded_local_ids:
            local_to_int_gid[lid] = _gid_str_to_int(gid_to_int, f"UNEMBED_{cam_id}_{lid}")

        boxes: list[MTMCBox] = []
        for frame_id, _, active_tracks, _ in out.frame_tracks:
            for trk in active_tracks:
                boxes.append(
                    MTMCBox(
                        frame_id=frame_id,
                        track_id=local_to_int_gid[trk.local_id],
                        xywh=trk.bbox_xywh,
                        conf=min(1.0, max(0.0, float(trk.conf))),
                        cls_id=int(trk.cls_id),
                    )
                )
        pred_per_cam[cam_id] = boxes
    return pred_per_cam


def _percentile_stats(values_ms: Sequence[float]) -> dict[str, float | int]:
    if not values_ms:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "max": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def _seed_benign_gallery_entries(
    gallery: VectorGallery,
    *,
    cam_ids: Sequence[str],
    target_size: int,
    embedding_dim: int,
) -> None:
    current = gallery.size()
    if current >= target_size:
        return
    rng = np.random.default_rng(20261208)
    needed = target_size - current
    for idx in range(needed):
        vec = rng.normal(0.0, 1.0, size=(embedding_dim,)).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        vec = (vec / max(norm, 1e-6)).astype(np.float32)
        cam_id = cam_ids[idx % len(cam_ids)]
        local_id = 900_000 + idx
        gallery.upsert(
            GalleryEntry(
                tracklet_instance_uid=f"_bg_seed:{idx}#1",
                tracklet_key=f"{cam_id}:{local_id}",
                global_id=f"G_BG_SEED_{idx:06d}",
                cam_id=cam_id,
                local_id=local_id,
                cls_name="car",
                start_ts_ms=0,
                end_ts_ms=0,
                received_ms=0,
                best_quality=0.80,
                is_occluded=False,
                embedding=vec,
            )
        )


def _replay_online_chronological(
    *,
    cam_outputs: Mapping[str, _CameraPipelineOutput],
    topology: CameraTopology,
    st_graph: SpatioTemporalGraph,
    pooler: QualityWeightedPooler,
    gallery: VectorGallery,
    online_cfg: OnlineAssociatorConfig,
    record_ge_100: bool,
) -> tuple[dict[str, str], list[float], list[float]]:
    """Replay tracklet updates, keyframes, and closures in strict (ts_ms, cam_id, frame_id) order."""
    associator = OnlineMTMCAssociator(
        st_graph=st_graph,
        pooler=pooler,
        gallery=gallery,
        config=online_cfg,
    )
    has_homog = {cam_id: topology.has_homography(cam_id) for cam_id in cam_outputs}

    # Build per-camera chronological event streams:
    # item tuple: (ts_ms, cam_id, frame_id, order_rank, seq_idx, kind, payload)
    # order_rank: 0=update, 1=active_keyframe, 2=fallback_keyframe, 3=closed
    heap: list[tuple[int, str, int, int, int, str, Any]] = []
    seq_counter = 0

    for cam_id in sorted(cam_outputs):
        out = cam_outputs[cam_id]
        kfs_by_frame: dict[int, list[_CommittedKeyframe]] = defaultdict(list)
        fallbacks_by_local: dict[int, list[_CommittedKeyframe]] = defaultdict(list)
        for kf in out.keyframes:
            if kf.is_fallback:
                fallbacks_by_local[kf.local_id].append(kf)
            else:
                kfs_by_frame[kf.frame_id].append(kf)

        last_frame_id = out.seq_length
        last_ts_ms = round((last_frame_id - 1) * 1000.0 / out.fps)

        for frame_id, ts_ms, active_tracks, closed_events in out.frame_tracks:
            if active_tracks:
                heapq.heappush(
                    heap, (ts_ms, cam_id, frame_id, 0, seq_counter, "update", active_tracks)
                )
                seq_counter += 1
            for kf in kfs_by_frame.get(frame_id, ()):
                heapq.heappush(
                    heap, (kf.ts_ms, cam_id, frame_id, 1, seq_counter, "keyframe", kf)
                )
                seq_counter += 1
            for cev in closed_events:
                for fb in fallbacks_by_local.pop(cev.local_id, ()):
                    heapq.heappush(
                        heap, (ts_ms, cam_id, frame_id, 2, seq_counter, "keyframe", fb)
                    )
                    seq_counter += 1
                heapq.heappush(heap, (ts_ms, cam_id, frame_id, 3, seq_counter, "closed", cev))
                seq_counter += 1

        for cev in out.flushed_closed:
            for fb in fallbacks_by_local.pop(cev.local_id, ()):
                heapq.heappush(
                    heap, (last_ts_ms, cam_id, last_frame_id, 2, seq_counter, "keyframe", fb)
                )
                seq_counter += 1
            heapq.heappush(
                heap, (last_ts_ms, cam_id, last_frame_id, 3, seq_counter, "closed", cev)
            )
            seq_counter += 1

    all_latencies_ms: list[float] = []
    ge_100_latencies_ms: list[float] = []
    uid_to_gid: dict[str, str] = {}
    last_evict_ts_ms = 0

    while heap:
        ts_ms, cam_id, _frame_id, _rank, _seq, kind, payload = heapq.heappop(heap)
        if ts_ms - last_evict_ts_ms >= 1000:
            associator.evict_expired_by_event_time(ts_ms)
            last_evict_ts_ms = ts_ms

        if kind == "update":
            cam_has_h = has_homog[cam_id]
            for trk in payload:
                world_xy = topology.project_foot_to_world(cam_id, trk.foot_xy) if cam_has_h else None
                associator.observe_tracklet_state(
                    cam_id,
                    trk.local_id,
                    int(trk.cls_id),
                    trk.cls_name,
                    ts_ms,
                    world_xy,
                    bool(trk.is_occluded),
                    received_ms=ts_ms,
                )
        elif kind == "keyframe":
            kf: _CommittedKeyframe = payload
            emb_f16 = decode_embedding_f16_b64(
                encode_embedding_f16_b64(kf.embedding, expected_dim=pooler.expected_dim),
                expected_dim=pooler.expected_dim,
            )
            prior_summary = associator.snapshot_tracklet_summary(kf.cam_id, kf.local_id)
            is_occ = (
                bool(prior_summary.is_occluded) if prior_summary is not None else False
            ) or (kf.occlusion_iou > 0.3)
            t0 = time.perf_counter()
            gid = associator.process_keyframe(
                cam_id=kf.cam_id,
                local_id=kf.local_id,
                cls_name=kf.cls_name,
                ts_ms=kf.ts_ms,
                embedding=emb_f16,
                quality_score=kf.quality_score,
                is_occluded=is_occ,
                world_xy=kf.world_xy,
                cls_id=kf.cls_id,
                received_ms=ts_ms,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            all_latencies_ms.append(lat_ms)
            if record_ge_100 or associator.gallery_size >= 100:
                ge_100_latencies_ms.append(lat_ms)
            uid_to_gid[f"{kf.cam_id}:{kf.local_id}#1"] = gid
        elif kind == "closed":
            cev: ClosedTrackEvent = payload
            final_gid = associator.get_global_id(cam_id, cev.local_id)
            if final_gid is not None:
                uid_to_gid[f"{cam_id}:{cev.local_id}#1"] = final_gid
            associator.mark_closed(cam_id, cev.local_id, end_ts_ms=cev.end_ts_ms)

    return uid_to_gid, all_latencies_ms, ge_100_latencies_ms


def _run_online_scene(
    *,
    cam_outputs: Mapping[str, _CameraPipelineOutput],
    topology: CameraTopology,
    st_graph: SpatioTemporalGraph,
    pooler: QualityWeightedPooler,
    online_raw_cfg: Mapping[str, Any],
    gallery_override: VectorGallery | None,
) -> tuple[dict[str, str], list[float], list[float]]:
    online_cfg = OnlineAssociatorConfig(
        tau_online=float(online_raw_cfg.get("tau_online", 0.55)),
        alpha_st=float(online_raw_cfg.get("alpha_st", 0.25)),
        top_k=int(online_raw_cfg.get("top_k", 50)),
        delta_window_ms=int(online_raw_cfg.get("delta_window_ms", 120_000)),
        trajectory_sample_interval_ms=int(online_raw_cfg.get("trajectory_sample_interval_ms", 200)),
        max_trajectory_points=int(online_raw_cfg.get("max_trajectory_points", 200)),
        clock_skew_slack_ms=int(online_raw_cfg.get("clock_skew_slack_ms", 0)),
        allow_same_cam_relink=bool(online_raw_cfg.get("allow_same_cam_relink", False)),
        use_cross_cam_st=bool(online_raw_cfg.get("use_cross_cam_st", st_graph.use_cross_cam_st)),
        vehicle_group_compatible=bool(online_raw_cfg.get("vehicle_group_compatible", True)),
    )
    seed_min = int(online_raw_cfg.get("seed_min_gallery_size", 100))

    temp_collection: str | None = None
    qdrant_gallery: QdrantVectorGallery | None = None

    try:
        if gallery_override is not None:
            gallery: VectorGallery = gallery_override
        elif online_raw_cfg.get("qdrant_url") or online_raw_cfg.get("qdrant_host"):
            base_col = str(online_raw_cfg.get("collection_name", "eval_mtmc"))
            temp_collection = f"{base_col}_{uuid.uuid4().hex[:8]}"
            qdrant_gallery = QdrantVectorGallery(
                url=online_raw_cfg.get("qdrant_url"),
                host=str(online_raw_cfg.get("qdrant_host", "127.0.0.1")),
                port=int(online_raw_cfg.get("qdrant_port", 6333)),
                collection_name=temp_collection,
                embedding_dim=pooler.expected_dim,
                timeout=float(online_raw_cfg.get("qdrant_timeout", 2.0)),
                ddl_timeout=float(online_raw_cfg.get("qdrant_ddl_timeout", 30.0)),
                auto_connect=True,
                upsert_wait=bool(online_raw_cfg.get("upsert_wait", False)),
            )
            if not qdrant_gallery.is_healthy:
                raise RuntimeError(
                    f"Failed to connect to live Qdrant for online MTMC benchmark ({temp_collection})."
                )
            gallery = qdrant_gallery
        else:
            gallery = InMemoryVectorGallery(embedding_dim=pooler.expected_dim)

        uid_to_gid, overall_lat, ge_100_lat = _replay_online_chronological(
            cam_outputs=cam_outputs,
            topology=topology,
            st_graph=st_graph,
            pooler=pooler,
            gallery=gallery,
            online_cfg=online_cfg,
            record_ge_100=False,
        )

        # If natural window stayed below 100 items, run a dedicated >=100 seeded latency pass.
        if seed_min >= 100 and len(ge_100_lat) < min(10, len(overall_lat)):
            if gallery_override is None and qdrant_gallery is None:
                bench_gallery: VectorGallery = InMemoryVectorGallery(embedding_dim=pooler.expected_dim)
            elif qdrant_gallery is not None:
                qdrant_gallery.clear()
                bench_gallery = qdrant_gallery
            else:
                bench_gallery = InMemoryVectorGallery(embedding_dim=pooler.expected_dim)

            _seed_benign_gallery_entries(
                bench_gallery,
                cam_ids=sorted(cam_outputs),
                target_size=seed_min,
                embedding_dim=pooler.expected_dim,
            )
            _, _, ge_100_lat = _replay_online_chronological(
                cam_outputs=cam_outputs,
                topology=topology,
                st_graph=st_graph,
                pooler=pooler,
                gallery=bench_gallery,
                online_cfg=online_cfg,
                record_ge_100=True,
            )

        return uid_to_gid, overall_lat, ge_100_lat
    finally:
        if temp_collection is not None:
            if qdrant_gallery is not None:
                with suppress(Exception):
                    qdrant_gallery.close()
            with suppress(Exception):
                from qdrant_client import QdrantClient

                if online_raw_cfg.get("qdrant_url"):
                    c = QdrantClient(
                        url=str(online_raw_cfg["qdrant_url"]),
                        timeout=30.0,
                        check_compatibility=False,
                    )
                else:
                    c = QdrantClient(
                        host=str(online_raw_cfg.get("qdrant_host", "127.0.0.1")),
                        port=int(online_raw_cfg.get("qdrant_port", 6333)),
                        timeout=30.0,
                        check_compatibility=False,
                    )
                try:
                    c.delete_collection(temp_collection)
                finally:
                    c.close()


def _metrics_dict(res: MTMCEvalResult, *, fwd: int, skipped: int, bytes_per_cam_sec: float) -> dict[str, Any]:
    total_reid_evals = fwd + skipped
    skip_ratio = float(skipped) / float(total_reid_evals) if total_reid_evals > 0 else 0.0
    return {
        "idf1": res.idf1,
        "idp": res.idp,
        "idr": res.idr,
        "mota": res.mota,
        "hota": res.hota,
        "deta": res.deta,
        "assa": res.assa,
        "idtp": res.idtp,
        "idfp": res.idfp,
        "idfn": res.idfn,
        "total_idsw": res.total_idsw,
        "within_cam_idsw": res.within_cam_idsw,
        "cross_cam_idsw": res.cross_cam_idsw,
        "reid_forward_passes": fwd,
        "reid_skipped_boxes": skipped,
        "reid_skip_ratio": skip_ratio,
        "bytes_per_cam_per_sec": bytes_per_cam_sec,
    }


def run_mtmc_evaluation(
    config_path: Path | str,
    *,
    detector: BaseDetector | None = None,
    reid_embedder: BaseReIDEmbedder | None = None,
    scenes_override: Sequence[str] | None = None,
    gallery_override: VectorGallery | None = None,
    dataset_dir: Path | str | None = None,
    mode_override: str | None = None,
    tau_cluster_override: float | None = None,
    qdrant_url_override: str | None = None,
) -> dict[str, Any]:
    """Run MTMC evaluation across configured scenes and persist JSON provenance."""
    cfg_path = Path(config_path)
    cfg: dict[str, Any] = dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})

    experiment_id = str(cfg.get("experiment_id", cfg_path.stem))
    prepared_dir, dataset_name, scenes, dataset_cfg = _resolve_scenes_and_paths(
        cfg, dataset_dir=dataset_dir, scenes_override=scenes_override
    )

    mtmc_cfg = dict(cfg.get("mtmc", {}))
    mode = str(mode_override or mtmc_cfg.get("mode", "offline_hac")).strip().lower()
    if mode not in {"offline_hac", "online_sliding_window"}:
        raise ValueError(f"Unsupported mtmc.mode {mode!r}")

    det_obj, det_cache_meta, det_cache_key = _resolve_detector(cfg, detector)
    batch_size = max(1, int(cfg.get("detector", {}).get("batch_size", 4)))
    tracker_cfg = dict(cfg.get("tracker", {}))
    reid_obj, reid_meta = _resolve_reid_embedder(cfg, reid_embedder)
    gate_cfg = _build_quality_gate_config(cfg.get("quality_gate"))
    pooler = _build_pooler(cfg.get("pooling"))

    cache_base = Path(cfg.get("cache_dir", "eval/cache")) / dataset_name
    results_dir = Path(cfg.get("results_dir", "eval/results"))
    tmp_dir = Path(cfg.get("output_dir", "eval/tmp"))

    warm_state = {"det_warmed": False, "reid_warmed": False}
    scene_results: dict[str, dict[str, Any]] = {}

    combined_gt: dict[str, list[MTMCBox]] = {}
    combined_pred: dict[str, list[MTMCBox]] = {}
    combined_seq_lens: dict[str, int] = {}

    total_fwd = 0
    total_skipped = 0
    total_wire_bytes = 0
    total_cam_seconds = 0.0
    all_det_hits: list[bool] = []
    all_reid_hits: list[bool] = []
    online_overall_lat_ms: list[float] = []
    online_ge100_lat_ms: list[float] = []

    for scene_idx, scene_name in enumerate(scenes):
        scene_dir = prepared_dir / scene_name
        topology = CameraTopology.from_yaml(scene_dir / "topology.yaml")
        gt_per_cam = _load_scene_gt(scene_dir / "gt_mtmc.txt")
        cam_ids = sorted(topology.cameras.keys())

        cam_outputs: dict[str, _CameraPipelineOutput] = {}
        seq_lengths: dict[str, int] = {}
        for cam_id in cam_ids:
            out = _run_camera_pipeline(
                cam_id=cam_id,
                cam_dir=scene_dir / cam_id,
                cache_root=cache_base / scene_name,
                detector=det_obj,
                det_cache_meta=det_cache_meta,
                det_cache_key=det_cache_key,
                batch_size=batch_size,
                tracker_cfg=tracker_cfg,
                reid_embedder=reid_obj,
                reid_meta=reid_meta,
                gate_cfg=gate_cfg,
                topology=topology,
                pooler=pooler,
                state=warm_state,
            )
            cam_outputs[cam_id] = out
            seq_lengths[cam_id] = out.seq_length
            all_det_hits.append(out.det_cache_hit)
            all_reid_hits.append(out.reid_cache_hit)

        st_graph = _build_st_graph(topology, cfg.get("st_graph"))
        t_assoc0 = time.perf_counter()

        if mode == "offline_hac":
            off_raw = dict(mtmc_cfg.get("offline", {}))
            if tau_cluster_override is not None:
                off_raw["tau_cluster"] = float(tau_cluster_override)
            off_cfg = OfflineAssociatorConfig(
                use_spatio_temporal=bool(
                    off_raw.get("use_spatio_temporal", st_graph.use_cross_cam_st)
                ),
                use_reranking=bool(off_raw.get("use_reranking", True)),
                rerank_k1=int(off_raw.get("rerank_k1", 20)),
                rerank_k2=int(off_raw.get("rerank_k2", 6)),
                rerank_lambda=float(off_raw.get("rerank_lambda", 0.3)),
                alpha_st=float(off_raw.get("alpha_st", 0.25)),
                tau_cluster=float(off_raw.get("tau_cluster", 0.55)),
                m_block=float(off_raw.get("m_block", 10_000.0)),
            )
            associator = OfflineMTMCAssociator(st_graph=st_graph, config=off_cfg)
            all_summaries = [
                s for cam_id in cam_ids for s in cam_outputs[cam_id].tracklet_summaries
            ]
            uid_to_gid = associator.associate(all_summaries)
        else:
            on_raw = dict(mtmc_cfg.get("online", {}))
            if qdrant_url_override is not None:
                on_raw["qdrant_url"] = qdrant_url_override
            uid_to_gid, s_overall_lat, s_ge100_lat = _run_online_scene(
                cam_outputs=cam_outputs,
                topology=topology,
                st_graph=st_graph,
                pooler=pooler,
                online_raw_cfg=on_raw,
                gallery_override=gallery_override,
            )
            online_overall_lat_ms.extend(s_overall_lat)
            online_ge100_lat_ms.extend(s_ge100_lat)

        assoc_ms = (time.perf_counter() - t_assoc0) * 1000.0
        pred_per_cam = _build_pred_boxes(cam_outputs, uid_to_gid)
        scene_eval = evaluate_mtmc(
            gt_per_cam, pred_per_cam, seq_lengths, tmp_root=tmp_dir
        )

        scene_fwd = sum(o.reid_forward_passes for o in cam_outputs.values())
        scene_skip = sum(o.reid_skipped_boxes for o in cam_outputs.values())
        scene_bytes = sum(o.wire_bytes for o in cam_outputs.values())
        scene_cam_sec = sum(o.seq_length / o.fps for o in cam_outputs.values())
        scene_bps = scene_bytes / max(scene_cam_sec, 1e-9)

        total_fwd += scene_fwd
        total_skipped += scene_skip
        total_wire_bytes += scene_bytes
        total_cam_seconds += scene_cam_sec

        scene_block = _metrics_dict(
            scene_eval, fwd=scene_fwd, skipped=scene_skip, bytes_per_cam_sec=scene_bps
        )
        scene_block["assoc_ms"] = assoc_ms
        scene_block["num_cameras"] = len(cam_ids)
        scene_block["num_tracklets"] = sum(
            len(o.tracklet_summaries) + len(o.unembedded_local_ids) for o in cam_outputs.values()
        )
        scene_results[scene_name] = scene_block

        # Offset GT & Pred IDs per scene so pooled overall evaluation keeps scenes disjoint.
        id_base = (scene_idx + 1) * 1_000_000
        for cam_id in cam_ids:
            prefixed_cam = f"{scene_name}__{cam_id}"
            combined_seq_lens[prefixed_cam] = seq_lengths[cam_id]
            combined_gt[prefixed_cam] = [
                MTMCBox(
                    frame_id=b.frame_id,
                    track_id=id_base + b.track_id,
                    xywh=b.xywh,
                    conf=b.conf,
                    cls_id=b.cls_id,
                )
                for b in gt_per_cam.get(cam_id, ())
            ]
            combined_pred[prefixed_cam] = [
                MTMCBox(
                    frame_id=b.frame_id,
                    track_id=id_base + b.track_id,
                    xywh=b.xywh,
                    conf=b.conf,
                    cls_id=b.cls_id,
                )
                for b in pred_per_cam.get(cam_id, ())
            ]

    overall_eval = evaluate_mtmc(
        combined_gt, combined_pred, combined_seq_lens, tmp_root=tmp_dir
    )
    overall_bps = total_wire_bytes / max(total_cam_seconds, 1e-9)
    overall_block = _metrics_dict(
        overall_eval, fwd=total_fwd, skipped=total_skipped, bytes_per_cam_sec=overall_bps
    )

    now = datetime.now(UTC)
    repo_root = Path(__file__).resolve().parent.parent
    result: dict[str, Any] = {
        "experiment_id": experiment_id,
        "mode": mode,
        "git_sha": _get_git_sha(repo_root),
        "config_hash": _compute_config_hash(
            {"config": cfg, "dataset_config": dataset_cfg, "scenes": scenes, "mode": mode}
        ),
        "timestamp": now.isoformat(),
        "det_cache_hit": bool(all_det_hits and all(all_det_hits)),
        "det_cache_key": det_cache_key,
        "reid_cache_hit": bool(all_reid_hits and all(all_reid_hits)),
        "scenes": scene_results,
        "overall": overall_block,
    }
    if mode == "online_sliding_window":
        result["online_latency_ms"] = {
            "overall": _percentile_stats(online_overall_lat_ms),
            "gallery_ge_100": _percentile_stats(online_ge100_lat_ms),
        }

    results_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = now.strftime("%Y%m%dT%H%M%SZ")
    mode_suffix = "_online" if mode == "online_sliding_window" else ""
    result_path = results_dir / f"{experiment_id}{mode_suffix}_{ts_slug}.json"
    if result_path.exists():
        result_path = (
            results_dir / f"{experiment_id}{mode_suffix}_{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
        )
    result["result_path"] = str(result_path)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for MTMC evaluation."""
    parser = argparse.ArgumentParser(description="Run MTMC evaluation on prepared multi-cam scenes.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_MTMC_CONFIG,
        help="MTMC experiment YAML config path.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional prepared dataset directory override.",
    )
    parser.add_argument(
        "--mode",
        choices=["offline_hac", "online_sliding_window"],
        default=None,
        help="Override mtmc.mode from config.",
    )
    parser.add_argument(
        "--tau-cluster",
        type=float,
        default=None,
        help="Optional override for offline HAC tau_cluster.",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Optional Qdrant URL override for online_sliding_window mode.",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="Optional scene names override.",
    )
    args = parser.parse_args(argv)

    res = run_mtmc_evaluation(
        args.config,
        dataset_dir=args.dataset_dir,
        scenes_override=args.scenes,
        mode_override=args.mode,
        tau_cluster_override=args.tau_cluster,
        qdrant_url_override=args.qdrant_url,
    )
    ov = res["overall"]
    summary = (
        f"[{res['experiment_id']}|{res['mode']}] "
        f"IDF1={ov['idf1']:.4f} HOTA={ov['hota']:.4f} MOTA={ov['mota']:.4f} "
        f"IDSW={ov['total_idsw']}(w={ov['within_cam_idsw']}/x={ov['cross_cam_idsw']}) "
        f"ReID_fwd={ov['reid_forward_passes']} skip={ov['reid_skip_ratio']:.2%} "
        f"wire={ov['bytes_per_cam_per_sec']:.1f}B/s/cam "
        f"det_hit={res['det_cache_hit']} reid_hit={res['reid_cache_hit']}"
    )
    if "online_latency_ms" in res:
        lat_all = res["online_latency_ms"]["overall"]
        lat_100 = res["online_latency_ms"]["gallery_ge_100"]
        summary += (
            f" online_P50/P95/P99={lat_all['p50']:.2f}/{lat_all['p95']:.2f}/{lat_all['p99']:.2f}ms"
            f" ge100_P50/P95/P99={lat_100['p50']:.2f}/{lat_100['p95']:.2f}/{lat_100['p99']:.2f}ms"
        )
    print(f"{summary} -> {res['result_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
