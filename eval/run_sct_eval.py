"""Reproducible single-camera tracking evaluation runner using TrackEval."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import math
import subprocess
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from edge.detectors.base import BaseDetector
from edge.detectors.cached_detector import CachedDetector, compute_cache_key
from edge.detectors.trt_detector import TrtDetector
from edge.detectors.ultralytics_detector import UltralyticsDetector
from edge.ingest import ImageSequenceSource
from eval.class_mapping import CLASS_MAP_VERSION
from eval.trackeval_shim import import_trackeval
from eval.visdrone_dataset import VisDroneMot2DBox
from tracking.sct.cmc import (
    SparseOpticalFlowCMC,
    SparseOpticalFlowCMCCache,
    filter_cmc_mask_boxes,
)
from tracking.sct.factory import create_tracker
from tracking.types import Detection

_DEFAULT_TRACKER_CONFIG = Path("configs/trackers/b0_bytetrack_visdrone.yaml")
_DEFAULT_EVAL_SCOPE = (
    "6 mapped VisDrone classes, class-agnostic MOT, IoA>0.5 ignored_regions + distractor masked"
)


def _get_git_sha(repo_root: Path) -> str:
    """Return short HEAD git SHA, or ``'unknown'`` when unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        sha = proc.stdout.strip()
        return sha or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _compute_config_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _read_seqinfo(seq_dir: Path) -> tuple[float, int]:
    """Read ``(frameRate, seqLength)`` from ``seqinfo.ini``."""
    ini_path = seq_dir / "seqinfo.ini"
    if not ini_path.is_file():
        raise FileNotFoundError(f"Missing seqinfo.ini at {ini_path}")
    parser = configparser.ConfigParser()
    parser.read(ini_path, encoding="utf-8")
    if not parser.has_section("Sequence"):
        raise ValueError(f"Missing [Sequence] section in {ini_path}")
    seq_sec = parser["Sequence"]
    fps = float(seq_sec.get("frameRate", "30"))
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"Invalid frameRate {fps!r} in {ini_path}")
    seq_length = int(seq_sec["seqLength"])
    if seq_length <= 0:
        raise ValueError(f"Invalid seqLength {seq_length!r} in {ini_path}")
    return fps, seq_length


def _resolve_detector(
    tracker_cfg: dict[str, Any],
    detector: BaseDetector | None,
) -> tuple[BaseDetector, dict[str, Any], str]:
    det_cfg = dict(tracker_cfg.get("detector", {}))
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


def _resolve_dataset_and_sequences(
    tracker_cfg: dict[str, Any],
    dataset_dir: Path | str | None,
) -> tuple[Path, dict[str, Any], list[str]]:
    dataset_cfg_path = tracker_cfg.get("dataset_config")
    dataset_cfg: dict[str, Any] = {}
    if dataset_cfg_path:
        cfg_file = Path(dataset_cfg_path)
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Missing dataset_config file: {cfg_file}")
        dataset_cfg = dict(yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {})

    if dataset_dir is not None:
        dataset_path = Path(dataset_dir)
        if not dataset_path.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {dataset_path}")
        if "sequences" in tracker_cfg:
            seqs = list(tracker_cfg["sequences"])
        else:
            seqs = [
                p.name
                for p in sorted(dataset_path.iterdir())
                if p.is_dir() and (p / "seqinfo.ini").is_file()
            ]
    else:
        if "prepared_dir" not in dataset_cfg:
            raise ValueError("dataset_config must define 'prepared_dir' when dataset_dir is None.")
        dataset_path = Path(dataset_cfg["prepared_dir"])
        seqs = list(tracker_cfg.get("sequences") or dataset_cfg.get("sequences") or [])

    if not seqs:
        raise ValueError(f"No evaluation sequences resolved under {dataset_path}")

    for seq in seqs:
        if not (dataset_path / seq / "seqinfo.ini").is_file():
            raise FileNotFoundError(f"Missing prepared sequence seqinfo.ini for '{seq}' in {dataset_path}")

    return dataset_path, dataset_cfg, seqs


def _detect_sequence(
    seq_dir: Path,
    cam_id: str,
    detector: BaseDetector,
    batch_size: int,
) -> tuple[list[Detection], list[tuple[int, int]], float]:
    """Run batched detection over ``ImageSequenceSource`` and return detections, timings, and ms."""
    detections: list[Detection] = []
    timings: list[tuple[int, int]] = []
    batch_images: list[np.ndarray] = []
    det_sec = 0.0

    with ImageSequenceSource(seq_dir=seq_dir, cam_id=cam_id) as source:
        while (pkt := source.read()) is not None:
            timings.append((pkt.frame_id, pkt.ts_ms))
            batch_images.append(pkt.image_bgr)
            if len(batch_images) >= batch_size:
                t0 = time.perf_counter()
                detections.extend(detector.predict_batch(batch_images))
                det_sec += time.perf_counter() - t0
                batch_images.clear()

        if batch_images:
            t0 = time.perf_counter()
            detections.extend(detector.predict_batch(batch_images))
            det_sec += time.perf_counter() - t0

    return detections, timings, det_sec * 1000.0


def _resolve_tracker_fps(trk_cfg: Any, fallback_fps: float) -> float:
    """Resolve authoritative tracker fps from config ``frame_rate`` or sequence fallback."""
    if not isinstance(trk_cfg, Mapping):
        return float(fallback_fps)
    raw_fr = trk_cfg.get("frame_rate")
    if raw_fr is None:
        return float(fallback_fps)
    if isinstance(raw_fr, (bool, np.bool_)) or not isinstance(
        raw_fr, (int, float, np.integer, np.floating)
    ):
        return float(fallback_fps)
    fr_val = float(raw_fr)
    if not math.isfinite(fr_val) or fr_val <= 0.0:
        return float(fallback_fps)
    return fr_val


def _validate_tracker_config(
    tracker_cfg: dict[str, Any],
) -> tuple[bool, SparseOpticalFlowCMC | None]:
    """Fail-fast validate tracker config and lazily build CMC estimator when enabled."""
    raw_trk_cfg = tracker_cfg.get("tracker")
    create_tracker(raw_trk_cfg, fps=_resolve_tracker_fps(raw_trk_cfg, 30.0))
    use_cmc = bool(isinstance(raw_trk_cfg, Mapping) and raw_trk_cfg.get("use_cmc", False))
    if not use_cmc:
        return False, None
    assert isinstance(raw_trk_cfg, Mapping)
    return True, SparseOpticalFlowCMC.from_config(raw_trk_cfg.get("cmc"))


def _compute_sequence_cmc_warps(
    seq_dir: Path,
    seq_name: str,
    seq_length: int,
    detections: list[Detection],
    timings: list[tuple[int, int]],
    cmc_estimator: SparseOpticalFlowCMC,
) -> tuple[np.ndarray, float]:
    """Compute per-frame (N, 2, 3) float32 CMC warps, timing strictly ``estimate()``."""
    if len(detections) != seq_length or len(timings) != seq_length:
        raise ValueError(
            f"Detection/timing count ({len(detections)}/{len(timings)}) does not match "
            f"seqLength ({seq_length}) for sequence {seq_name!r}"
        )

    cmc_estimator.reset()
    warps_list: list[np.ndarray] = []
    cmc_sec = 0.0
    min_mask_conf = cmc_estimator.config.mask_conf_threshold

    with ImageSequenceSource(seq_dir=seq_dir, cam_id=seq_name) as source:
        while (pkt := source.read()) is not None:
            idx = len(warps_list)
            if idx >= seq_length:
                raise ValueError(
                    f"Sequence {seq_name!r} frame count exceeds seqLength {seq_length}"
                )
            if pkt.frame_id != timings[idx][0]:
                raise ValueError(
                    f"Frame alignment mismatch in {seq_name!r}: expected frame_id "
                    f"{timings[idx][0]}, got {pkt.frame_id}"
                )
            mask_boxes = filter_cmc_mask_boxes(detections[idx], min_conf=min_mask_conf)
            t0 = time.perf_counter()
            warp = cmc_estimator.estimate(
                pkt.image_bgr,
                mask_boxes,
                frame_id=pkt.frame_id,
                ts_ms=pkt.ts_ms,
            )
            cmc_sec += time.perf_counter() - t0
            warps_list.append(warp)

    if len(warps_list) != len(detections) or len(warps_list) != seq_length:
        raise ValueError(
            f"CMC warp count ({len(warps_list)}) does not match detections "
            f"({len(detections)}) / seqLength ({seq_length}) for {seq_name!r}"
        )

    warps = np.asarray(np.stack(warps_list, axis=0), dtype=np.float32)
    return warps, cmc_sec * 1000.0


def _resolve_sequence_cmc(
    seq_dir: Path,
    seq: str,
    seq_length: int,
    detections: list[Detection],
    timings: list[tuple[int, int]],
    cmc_estimator: SparseOpticalFlowCMC,
    cmc_cache: SparseOpticalFlowCMCCache,
    cmc_meta: dict[str, Any],
) -> tuple[np.ndarray, bool, float]:
    """Load cached CMC warps on valid hit or compute & save on miss/length-mismatch."""
    if cmc_cache.exists(seq):
        try:
            warps = cmc_cache.load_sequence(seq, expected_seq_length=seq_length)
            return warps, True, 0.0
        except ValueError as exc:
            if "Cached CMC length" not in str(exc):
                raise

    warps, seq_cmc_ms = _compute_sequence_cmc_warps(
        seq_dir=seq_dir,
        seq_name=seq,
        seq_length=seq_length,
        detections=detections,
        timings=timings,
        cmc_estimator=cmc_estimator,
    )
    cmc_cache.save_sequence(seq, warps, cmc_meta)
    return warps, False, seq_cmc_ms


def _track_sequence(
    detections: list[Detection],
    timings: list[tuple[int, int]],
    tracker_cfg: dict[str, Any],
    out_txt_path: Path,
    default_fps: float = 30.0,
    warps: np.ndarray | None = None,
) -> tuple[float, int]:
    """Run configured SCT tracker over sequence detections and write MOTChallenge output."""
    raw_trk = tracker_cfg.get("tracker")
    trk_params = dict(raw_trk) if isinstance(raw_trk, Mapping) else raw_trk
    tracker = create_tracker(trk_params, fps=_resolve_tracker_fps(trk_params, default_fps))

    if warps is not None and len(warps) != len(detections):
        raise ValueError(
            f"CMC warp count ({len(warps)}) does not match detections ({len(detections)})"
        )

    lines: list[str] = []
    trk_sec = 0.0
    for idx, (det, (frame_id, ts_ms)) in enumerate(zip(detections, timings, strict=True)):
        t0 = time.perf_counter()
        if warps is not None:
            active_tracks, _ = tracker.update(
                det,
                frame_id=frame_id,
                ts_ms=ts_ms,
                warp_matrix=warps[idx],
            )
        else:
            active_tracks, _ = tracker.update(det, frame_id=frame_id, ts_ms=ts_ms)
        trk_sec += time.perf_counter() - t0
        for tr in active_tracks:
            x, y, w, h = tr.bbox_xywh
            lines.append(
                f"{frame_id},{tr.local_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{tr.conf:.4f},-1,-1,-1"
            )

    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    out_txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return trk_sec * 1000.0, len(detections)


def _extract_metric_block(
    raw_block: dict[str, Any],
    num_frames: int,
    detector_ms: float,
    tracker_ms: float,
    *,
    cmc_ms: float = 0.0,
    sct_ms: float | None = None,
    cmc_cache_hit: bool = False,
    cmc_cache_key: str | None = None,
) -> dict[str, Any]:
    resolved_sct_ms = float(tracker_ms - cmc_ms) if sct_ms is None else float(sct_ms)
    resolved_tracker_ms = float(cmc_ms) + resolved_sct_ms
    total_sec = max((detector_ms + resolved_tracker_ms) / 1000.0, 1e-9)
    tracker_sec = max(resolved_tracker_ms / 1000.0, 1e-9)
    return {
        "HOTA": float(np.mean(raw_block["HOTA"]["HOTA"])),
        "DetA": float(np.mean(raw_block["HOTA"]["DetA"])),
        "AssA": float(np.mean(raw_block["HOTA"]["AssA"])),
        "IDF1": float(raw_block["Identity"]["IDF1"]),
        "MOTA": float(raw_block["CLEAR"]["MOTA"]),
        "IDSW": int(raw_block["CLEAR"]["IDSW"]),
        "Frag": int(raw_block["CLEAR"]["Frag"]),
        "effective_fps": float(num_frames / total_sec),
        "tracker_fps": float(num_frames / tracker_sec),
        "detector_ms": float(detector_ms),
        "cmc_ms": float(cmc_ms),
        "sct_ms": resolved_sct_ms,
        "tracker_ms": resolved_tracker_ms,
        "cmc_cache_hit": bool(cmc_cache_hit),
        "cmc_cache_key": cmc_cache_key,
    }


def run_sct_eval(
    config_path: Path | str,
    detector: BaseDetector | None = None,
    dataset_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run single-camera detection + configured SCT evaluation with caching and TrackEval."""
    cfg_path = Path(config_path)
    tracker_cfg: dict[str, Any] = dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
    use_cmc, cmc_estimator = _validate_tracker_config(tracker_cfg)
    dataset_path, dataset_cfg, seqs = _resolve_dataset_and_sequences(tracker_cfg, dataset_dir)

    experiment_id = str(tracker_cfg.get("experiment_id", "B0_visdrone_val"))
    tracker_name = experiment_id.lower()
    eval_scope = str(tracker_cfg.get("eval_scope", _DEFAULT_EVAL_SCOPE))
    batch_size = max(1, int(tracker_cfg.get("detector", {}).get("batch_size", 4)))

    resolved_detector, cache_meta, cache_key = _resolve_detector(tracker_cfg, detector)
    dataset_name = str(dataset_cfg.get("dataset_name", dataset_path.name))
    cache_root = Path(tracker_cfg.get("cache_dir", "eval/cache")) / dataset_name
    cached_detector = CachedDetector(
        cache_dir=cache_root,
        cache_key=cache_key,
        expected_meta=cache_meta,
    )

    cmc_cache: SparseOpticalFlowCMCCache | None = None
    cmc_meta: dict[str, Any] | None = None
    cmc_cache_det_key: str | None = None

    output_dir = Path(tracker_cfg.get("output_dir", "eval/tmp"))
    results_dir = Path(tracker_cfg.get("results_dir", "eval/results"))
    tracker_out_dir = output_dir / tracker_name

    warmed_up = False
    seq_stats: dict[str, dict[str, Any]] = {}
    total_frames = 0
    total_det_ms = 0.0
    total_cmc_ms = 0.0
    total_sct_ms = 0.0
    total_trk_ms = 0.0

    for seq in seqs:
        seq_dir = dataset_path / seq
        seq_fps, seq_length = _read_seqinfo(seq_dir)
        seq_cache_hit = False
        if cached_detector.exists(seq):
            loaded_dets = cached_detector.load_sequence(seq)
            if len(loaded_dets) == seq_length:
                detections = loaded_dets
                timings = [
                    (fid, round((fid - 1) * 1000.0 / seq_fps))
                    for fid in range(1, len(detections) + 1)
                ]
                seq_det_ms = 0.0
                seq_cache_hit = True

        if not seq_cache_hit:
            if not warmed_up:
                resolved_detector.warmup()
                warmed_up = True
                if cache_meta.get("weights_sha256_prefix") == "unhashed":
                    resolved_detector, cache_meta, cache_key = _resolve_detector(
                        tracker_cfg, resolved_detector
                    )
                    cached_detector = CachedDetector(
                        cache_dir=cache_root,
                        cache_key=cache_key,
                        expected_meta=cache_meta,
                    )
            detections, timings, seq_det_ms = _detect_sequence(
                seq_dir=seq_dir,
                cam_id=seq,
                detector=resolved_detector,
                batch_size=batch_size,
            )
            cached_detector.save_sequence(seq, detections, cache_meta)

        if use_cmc:
            assert cmc_estimator is not None
            if cmc_cache is None or cmc_cache_det_key != cache_key:
                cmc_meta = cmc_estimator.meta_dict(cache_key)
                cmc_cache = SparseOpticalFlowCMCCache(cache_root, expected_meta=cmc_meta)
                cmc_cache_det_key = cache_key
            assert cmc_meta is not None
            warps, seq_cmc_cache_hit, seq_cmc_ms = _resolve_sequence_cmc(
                seq_dir=seq_dir,
                seq=seq,
                seq_length=seq_length,
                detections=detections,
                timings=timings,
                cmc_estimator=cmc_estimator,
                cmc_cache=cmc_cache,
                cmc_meta=cmc_meta,
            )
            seq_cmc_cache_key: str | None = cmc_cache.cache_key
        else:
            warps = None
            seq_cmc_cache_hit = False
            seq_cmc_ms = 0.0
            seq_cmc_cache_key = None

        seq_sct_ms, n_frames = _track_sequence(
            detections=detections,
            timings=timings,
            tracker_cfg=tracker_cfg,
            out_txt_path=tracker_out_dir / f"{seq}.txt",
            default_fps=seq_fps,
            warps=warps,
        )
        seq_trk_ms = seq_cmc_ms + seq_sct_ms
        total_frames += n_frames
        total_det_ms += seq_det_ms
        total_cmc_ms += seq_cmc_ms
        total_sct_ms += seq_sct_ms
        total_trk_ms += seq_trk_ms
        seq_stats[seq] = {
            "num_frames": n_frames,
            "cache_hit": seq_cache_hit,
            "cmc_cache_hit": seq_cmc_cache_hit,
            "cmc_cache_key": seq_cmc_cache_key,
            "detector_ms": seq_det_ms,
            "cmc_ms": seq_cmc_ms,
            "sct_ms": seq_sct_ms,
            "tracker_ms": seq_trk_ms,
        }

    te, _ = import_trackeval()
    eval_dataset = VisDroneMot2DBox(
        {
            "SKIP_SPLIT_FOL": True,
            "GT_FOLDER": str(dataset_path),
            "TRACKERS_FOLDER": str(output_dir),
            "TRACKERS_TO_EVAL": [tracker_name],
            "TRACKER_SUB_FOLDER": "",
            "SEQ_INFO": {seq: None for seq in seqs},
            "DO_PREPROC": True,
            "CLASSES_TO_EVAL": ["pedestrian"],
            "PRINT_CONFIG": False,
        }
    )
    evaluator = te.Evaluator(
        {
            "USE_PARALLEL": False,
            "PLOT_CURVES": False,
            "PRINT_RESULTS": True,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_DETAILED": False,
            "LOG_ON_ERROR": None,
        }
    )
    metrics = [
        te.metrics.HOTA(),
        te.metrics.CLEAR({"PRINT_CONFIG": False}),
        te.metrics.Identity({"PRINT_CONFIG": False}),
    ]
    output_res, output_msg = evaluator.evaluate([eval_dataset], metrics)
    status = output_msg["VisDroneMot2DBox"][tracker_name]
    if status != "Success":
        raise RuntimeError(f"TrackEval evaluation failed for {tracker_name}: {status}")

    cmc_cache_key = cmc_cache.cache_key if cmc_cache is not None else None
    overall_cmc_cache_hit = bool(use_cmc and all(seq_stats[s]["cmc_cache_hit"] for s in seqs))

    tracker_res = output_res["VisDroneMot2DBox"][tracker_name]
    sequences_summary: dict[str, dict[str, Any]] = {}
    for seq in seqs:
        stats = seq_stats[seq]
        seq_metrics = _extract_metric_block(
            tracker_res[seq]["pedestrian"],
            num_frames=stats["num_frames"],
            detector_ms=stats["detector_ms"],
            tracker_ms=stats["tracker_ms"],
            cmc_ms=stats["cmc_ms"],
            sct_ms=stats["sct_ms"],
            cmc_cache_hit=stats["cmc_cache_hit"],
            cmc_cache_key=stats["cmc_cache_key"],
        )
        seq_metrics["num_frames"] = stats["num_frames"]
        seq_metrics["cache_hit"] = stats["cache_hit"]
        sequences_summary[seq] = seq_metrics

    combined_summary = _extract_metric_block(
        tracker_res["COMBINED_SEQ"]["pedestrian"],
        num_frames=total_frames,
        detector_ms=total_det_ms,
        tracker_ms=total_trk_ms,
        cmc_ms=total_cmc_ms,
        sct_ms=total_sct_ms,
        cmc_cache_hit=overall_cmc_cache_hit,
        cmc_cache_key=cmc_cache_key,
    )

    now = datetime.now(UTC)
    repo_root = Path(__file__).resolve().parent.parent
    result: dict[str, Any] = {
        "experiment_id": experiment_id,
        "git_sha": _get_git_sha(repo_root),
        "config_hash": _compute_config_hash(
            {"tracker_config": tracker_cfg, "dataset_config": dataset_cfg, "seqs": seqs}
        ),
        "timestamp": now.isoformat(),
        "eval_scope": eval_scope,
        "cache_hit": all(seq_stats[s]["cache_hit"] for s in seqs),
        "cache_key": cache_key,
        "cmc_cache_hit": overall_cmc_cache_hit,
        "cmc_cache_key": cmc_cache_key,
        "total_frames": total_frames,
        "detector_ms": total_det_ms,
        "cmc_ms": total_cmc_ms,
        "sct_ms": total_sct_ms,
        "tracker_ms": total_trk_ms,
        "tracker_fps": combined_summary["tracker_fps"],
        "effective_fps": combined_summary["effective_fps"],
        "sequences": sequences_summary,
        "COMBINED_SEQ": combined_summary,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = now.strftime("%Y%m%dT%H%M%SZ")
    result_path = results_dir / f"{experiment_id}_{ts_slug}.json"
    if result_path.exists():
        result_path = results_dir / f"{experiment_id}_{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    result["result_path"] = str(result_path)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running single-camera tracking evaluation."""
    parser = argparse.ArgumentParser(description="Run SCT evaluation with TrackEval.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_TRACKER_CONFIG,
        help="Tracker evaluation YAML config path.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional override for prepared dataset directory.",
    )
    args = parser.parse_args(argv)

    result = run_sct_eval(args.config, dataset_dir=args.dataset_dir)
    combined = result["COMBINED_SEQ"]
    print(
        f"[{result['experiment_id']}] "
        f"HOTA={combined['HOTA']:.4f} IDF1={combined['IDF1']:.4f} "
        f"MOTA={combined['MOTA']:.4f} IDSW={combined['IDSW']} "
        f"Frag={combined['Frag']} FPS={combined['effective_fps']:.2f} "
        f"tracker_FPS={combined['tracker_fps']:.2f} "
        f"(det_ms={combined['detector_ms']:.1f} "
        f"cmc_ms={combined['cmc_ms']:.1f} sct_ms={combined['sct_ms']:.1f} "
        f"trk_ms={combined['tracker_ms']:.1f} "
        f"det_cache_hit={result['cache_hit']} "
        f"cmc_cache_hit={result['cmc_cache_hit']} "
        f"cmc_cache_key={result['cmc_cache_key']}) "
        f"-> {result['result_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
