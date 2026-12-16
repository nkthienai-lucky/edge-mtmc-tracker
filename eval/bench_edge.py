"""M4 Edge TensorRT benchmark and 4-stream soak harness.

Modes:
  - ``precision``: VisDrone SCT (FP32 vs TRT FP16 vs TRT INT8 + CV_MODEL_004 gate),
    Synthehicle Town01-O-day MTMC + Re-ID cosine parity, and unthrottled B=4 throughput.
  - ``pipeline``: OpenCV CPU + PyTorch FP32 vs FFmpeg NVDEC + GPU Preprocess + TRT FP16
    at B=1 and B=4, plus max-stream capacity estimation under 6,656 MiB.
  - ``soak``: Live 4-stream C01..C04 RTSP->NVDEC->TRT->NATS->Central->Qdrant soak test
    scraping Edge + Central metrics and enforcing all 7 M4 soak gates.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import gc
import itertools
import json
import math
import os
import re
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml

from common.errors import ErrorCode
from common.logging import StructuredLogger, get_logger
from eval.class_mapping import VEHICLE_CANONICAL_CLS_IDS
from eval.run_mtmc_eval import run_mtmc_evaluation
from eval.run_sct_eval import run_sct_eval

_VRAM_BUDGET_MB = 6656.0
_CV_MODEL_004_MAX_HOTA_DROP = 0.015
_MIN_REID_COSINE_PARITY = 0.995
_CAM_IDS_4STREAM = ("C01", "C02", "C03", "C04")

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[+-]?Inf|NaN)(?:\s+\S+)?$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


@dataclass(frozen=True, slots=True)
class ParsedPrometheus:
    """Parsed scalar gauges/counters, labelled series, and histogram buckets."""

    scalars: dict[str, float]
    labelled: dict[str, dict[tuple[tuple[str, str], ...], float]]
    histograms: dict[str, list[tuple[float, float]]]


def _make_logger() -> StructuredLogger:
    return get_logger("eval.bench_edge")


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


def _read_process_rss_mb() -> float:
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


def _safe_read_gpu_vram_mb() -> float:
    try:
        from common.trt_runtime import read_gpu_device_vram_mb

        return float(read_gpu_device_vram_mb())
    except Exception:  # noqa: BLE001
        return 0.0


def _release_cuda_memory() -> None:
    gc.collect()
    with suppress(Exception):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _latency_summary(values_ms: Sequence[float]) -> dict[str, float]:
    if not values_ms:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(np.mean(arr)),
    }


def _persist_results(
    results_dir: Path,
    mode: str,
    payload: dict[str, Any],
    *,
    out_path: Path | None = None,
) -> tuple[Path, Path]:
    now = datetime.now(UTC)
    ts_slug = now.strftime("%Y%m%dT%H%M%SZ")
    canonical_path = out_path if out_path is not None else results_dir / f"M4_{mode}.json"
    target_dir = canonical_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = canonical_path.stem
    suffix = canonical_path.suffix or ".json"
    snapshot_path = target_dir / f"{stem}_{ts_slug}{suffix}"
    if snapshot_path.exists():
        snapshot_path = target_dir / f"{stem}_{now.strftime('%Y%m%dT%H%M%S%fZ')}{suffix}"
    out = dict(payload)
    out["timestamp"] = now.isoformat()
    out["result_path"] = str(canonical_path)
    out["snapshot_path"] = str(snapshot_path)
    text = json.dumps(out, indent=2) + "\n"
    canonical_path.write_text(text, encoding="utf-8")
    snapshot_path.write_text(text, encoding="utf-8")
    return canonical_path, snapshot_path


# ---------------------------------------------------------------------------
# Gate & math helpers (unit-tested directly)
# ---------------------------------------------------------------------------


def evaluate_precision_gate(
    hota_ref: float,
    hota_candidate: float,
    *,
    max_drop: float = _CV_MODEL_004_MAX_HOTA_DROP,
    logger: StructuredLogger | None = None,
    candidate_label: str = "trt_int8",
) -> dict[str, Any]:
    """Enforce CV_MODEL_004 gate: HOTA(ref) - HOTA(candidate) <= max_drop."""
    log = logger if logger is not None else _make_logger()
    delta_hota = float(hota_ref) - float(hota_candidate)
    if delta_hota > max_drop:
        log.error(
            f"{ErrorCode.CV_MODEL_004.value}: {candidate_label} HOTA drop "
            f"{delta_hota:.4f} exceeded max allowed {max_drop:.4f} "
            f"(ref={hota_ref:.4f}, candidate={hota_candidate:.4f}); "
            "promoted=false (fallback FP16)",
            error_code=ErrorCode.CV_MODEL_004,
            context={
                "candidate": candidate_label,
                "hota_ref": float(hota_ref),
                "hota_candidate": float(hota_candidate),
                "delta_hota": delta_hota,
                "max_drop": max_drop,
                "promoted": False,
                "fallback_precision": "fp16",
            },
        )
        return {
            "promoted": False,
            "fallback_precision": "fp16",
            "error_code": ErrorCode.CV_MODEL_004.value,
            "candidate_label": candidate_label,
            "hota_ref": float(hota_ref),
            "hota_candidate": float(hota_candidate),
            "delta_hota": delta_hota,
            "max_drop": float(max_drop),
        }

    return {
        "promoted": True,
        "fallback_precision": None,
        "error_code": None,
        "candidate_label": candidate_label,
        "hota_ref": float(hota_ref),
        "hota_candidate": float(hota_candidate),
        "delta_hota": delta_hota,
        "max_drop": float(max_drop),
    }


def estimate_max_streams_under_budget(
    vram_b1_mb: float,
    vram_b4_mb: float,
    *,
    budget_mb: float = _VRAM_BUDGET_MB,
) -> dict[str, Any]:
    """Extrapolate a VRAM-only ceiling: the largest N where baseline + N * delta < budget_mb.

    Compute, NVDEC, CPU and per-stream FPS are ignored, so this is not a measured stream capacity.
    """
    b1 = float(vram_b1_mb)
    b4 = float(vram_b4_mb)
    budget = float(budget_mb)
    per_stream_delta_mb = max(0.0, (b4 - b1) / 3.0)
    baseline_vram_mb = b1 - per_stream_delta_mb

    if per_stream_delta_mb <= 1e-6:
        max_streams: int | None = 0 if baseline_vram_mb >= budget else None
    else:
        n_est = max(0, math.floor((budget - baseline_vram_mb) / per_stream_delta_mb))
        while n_est > 0 and baseline_vram_mb + n_est * per_stream_delta_mb >= budget:
            n_est -= 1
        max_streams = int(n_est)

    return {
        "budget_mb": budget,
        "vram_b1_mb": b1,
        "vram_b4_mb": b4,
        "baseline_vram_mb": baseline_vram_mb,
        "per_stream_delta_mb": per_stream_delta_mb,
        "max_streams": max_streams,
    }


def parse_prometheus_text(text: str) -> ParsedPrometheus:
    """Parse Prometheus text exposition format into scalars, labelled metrics, and histograms."""
    scalars: dict[str, float] = {}
    labelled: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
    hist_raw: dict[str, list[tuple[float, float]]] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if match is None:
            continue
        metric_name, raw_labels, raw_val = match.groups()
        val = float(raw_val)
        if raw_labels is None:
            scalars[metric_name] = val
            continue

        labels = {
            k: v.replace('\\"', '"').replace("\\\\", "\\")
            for k, v in _PROM_LABEL_RE.findall(raw_labels)
        }
        if metric_name.endswith("_bucket") and "le" in labels:
            base_name = metric_name[: -len("_bucket")]
            le_raw = labels["le"]
            le_val = math.inf if le_raw == "+Inf" else float(le_raw)
            hist_raw.setdefault(base_name, []).append((le_val, val))
        else:
            key = tuple(sorted(labels.items()))
            labelled.setdefault(metric_name, {})[key] = val

    histograms = {
        name: sorted(buckets, key=lambda pair: pair[0]) for name, buckets in hist_raw.items()
    }
    return ParsedPrometheus(scalars=scalars, labelled=labelled, histograms=histograms)


def compute_histogram_quantile_ms(
    buckets: Sequence[tuple[float, float]],
    quantile: float = 0.95,
    *,
    baseline_buckets: Sequence[tuple[float, float]] | None = None,
) -> float:
    """Compute Prometheus histogram_quantile in milliseconds from cumulative second buckets."""
    if not buckets:
        return 0.0
    ordered = sorted(buckets, key=lambda pair: pair[0])
    if baseline_buckets:
        base_ordered = sorted(baseline_buckets, key=lambda pair: pair[0])
        base_total = float(base_ordered[-1][1])
        last_total = float(ordered[-1][1])
        if last_total >= base_total:
            base_map = {float(le): float(cnt) for le, cnt in base_ordered}
            ordered = [
                (float(le), max(0.0, float(cnt) - base_map.get(float(le), 0.0)))
                for le, cnt in ordered
            ]

    total = float(ordered[-1][1])
    if total <= 0.0:
        return 0.0

    rank = float(quantile) * total
    prev_bound = 0.0
    prev_count = 0.0
    for bound, count in ordered:
        if count >= rank:
            if math.isinf(bound):
                return float(prev_bound) * 1000.0
            span = count - prev_count
            if span <= 0.0:
                return float(bound) * 1000.0
            frac = (rank - prev_count) / span
            return (prev_bound + (bound - prev_bound) * frac) * 1000.0
        prev_bound = bound
        prev_count = count
    return float(ordered[-1][0] if not math.isinf(ordered[-1][0]) else prev_bound) * 1000.0


def _check_rss_stability(samples: Sequence[Mapping[str, Any]]) -> tuple[bool, float, float]:
    """Return ``(rss_stable, second_half_growth_mb, second_half_growth_pct)``."""
    second_half = [float(s["central_rss_mb"]) for s in samples[len(samples) // 2 :]]
    if len(second_half) < 2:
        return True, 0.0, 0.0
    growth_mb = second_half[-1] - second_half[0]
    growth_pct = (growth_mb / max(second_half[0], 1e-6)) * 100.0
    if len(second_half) >= 3:
        diffs = [b - a for a, b in itertools.pairwise(second_half)]
        non_decreasing = all(d >= -0.05 for d in diffs)
        rising_frac = sum(1 for d in diffs if d > 0.0) / len(diffs)
        monotonic_leak = non_decreasing and rising_frac >= 0.8 and growth_mb >= 5.0
    else:
        monotonic_leak = False
    unbounded_jump = growth_mb > 64.0 or growth_pct > 25.0
    return (not (monotonic_leak or unbounded_jump)), growth_mb, growth_pct


def _check_tracks_stability(samples: Sequence[Mapping[str, Any]]) -> bool:
    """Return True when active_global_tracks stays bounded rather than monotonically growing."""
    mid = len(samples) // 2
    second_half = [int(s["active_global_tracks"]) for s in samples[mid:]]
    if len(second_half) < 3:
        return True
    first_half_max = max((int(s["active_global_tracks"]) for s in samples[:mid]), default=1)
    diffs = [b - a for a, b in itertools.pairwise(second_half)]
    growth = second_half[-1] - second_half[0]
    non_decreasing = all(d >= 0 for d in diffs)
    rising_frac = sum(1 for d in diffs if d > 0) / len(diffs)
    return not (
        non_decreasing
        and rising_frac >= 0.8
        and growth >= 10
        and second_half[-1] >= 1.5 * max(1, first_half_max)
    )


def _histogram_total(buckets: Sequence[tuple[float, float]]) -> float:
    if not buckets:
        return 0.0
    ordered = sorted(buckets, key=lambda pair: float(pair[0]))
    return float(ordered[-1][1])


def evaluate_soak_gates(
    samples: Sequence[Mapping[str, Any]],
    *,
    num_cams: int = 4,
    warmup_sec: float = 20.0,
    min_fps_per_stream: float = 25.0,
    max_vram_mb: float = _VRAM_BUDGET_MB,
    max_wire_kbps_per_cam: float = 10.0,
    max_central_p95_ms: float = 50.0,
) -> dict[str, Any]:
    """Evaluate all 7 M4 soak pass/fail gates over collected time-series samples."""
    if not samples:
        return {
            "passed": False,
            "failed_gates": ["no_samples"],
            "avg_fps_per_stream": 0.0,
            "peak_total_gpu_used_mb": 0.0,
            "avg_wire_kbps_per_cam": 0.0,
            "central_keyframe_p95_ms": 0.0,
            "central_keyframe_delta": 0,
            "rss_stable": False,
            "tracks_stable": False,
            "rss_second_half_growth_mb": 0.0,
            "rss_second_half_growth_pct": 0.0,
        }

    post_warmup = [s for s in samples if float(s["elapsed_sec"]) >= warmup_sec]
    fps_window = post_warmup if post_warmup else list(samples)
    avg_fps_per_stream = float(
        np.mean([float(s["avg_fps_per_stream"]) for s in fps_window])
    )
    peak_total_gpu_used_mb = float(max(float(s["total_gpu_used_mb"]) for s in samples))

    bw_window = post_warmup if len(post_warmup) >= 2 else list(samples)
    if len(bw_window) >= 2:
        dt = float(bw_window[-1]["elapsed_sec"]) - float(bw_window[0]["elapsed_sec"])
        dbytes = max(
            0.0,
            float(bw_window[-1]["payload_bytes_total"]) - float(bw_window[0]["payload_bytes_total"]),
        )
        avg_wire_kbps_per_cam = (dbytes / max(dt, 1e-9)) / max(num_cams, 1) / 1024.0
    else:
        avg_wire_kbps_per_cam = 0.0

    last_buckets = samples[-1].get("keyframe_latency_buckets") or []
    first_buckets = samples[0].get("keyframe_latency_buckets") if len(samples) >= 2 else None
    last_total = _histogram_total(last_buckets)
    if first_buckets:
        base_total = _histogram_total(first_buckets)
        delta_val = last_total - base_total if last_total >= base_total else last_total
    else:
        delta_val = last_total
    central_keyframe_delta = round(max(0.0, delta_val))
    central_keyframe_p95_ms = compute_histogram_quantile_ms(
        last_buckets,
        0.95,
        baseline_buckets=first_buckets,
    )

    rss_stable, rss_growth_mb, rss_growth_pct = _check_rss_stability(samples)
    tracks_stable = _check_tracks_stability(samples)

    failed_gates: list[str] = []
    if avg_fps_per_stream < min_fps_per_stream:
        failed_gates.append("avg_fps_per_stream")
    if peak_total_gpu_used_mb >= max_vram_mb:
        failed_gates.append("peak_total_gpu_used_mb")
    if avg_wire_kbps_per_cam > max_wire_kbps_per_cam:
        failed_gates.append("avg_wire_kbps_per_cam")
    if central_keyframe_delta <= 0:
        failed_gates.append("central_keyframe_delta")
    if central_keyframe_p95_ms > max_central_p95_ms:
        failed_gates.append("central_keyframe_p95_ms")
    if not rss_stable:
        failed_gates.append("rss_stable")
    if not tracks_stable:
        failed_gates.append("tracks_stable")

    return {
        "passed": len(failed_gates) == 0,
        "failed_gates": failed_gates,
        "avg_fps_per_stream": avg_fps_per_stream,
        "peak_total_gpu_used_mb": peak_total_gpu_used_mb,
        "avg_wire_kbps_per_cam": avg_wire_kbps_per_cam,
        "central_keyframe_p95_ms": central_keyframe_p95_ms,
        "central_keyframe_delta": central_keyframe_delta,
        "rss_stable": rss_stable,
        "tracks_stable": tracks_stable,
        "rss_second_half_growth_mb": rss_growth_mb,
        "rss_second_half_growth_pct": rss_growth_pct,
        "thresholds": {
            "min_fps_per_stream": min_fps_per_stream,
            "max_vram_mb": max_vram_mb,
            "max_wire_kbps_per_cam": max_wire_kbps_per_cam,
            "max_central_p95_ms": max_central_p95_ms,
            "warmup_sec": warmup_sec,
        },
    }


# ---------------------------------------------------------------------------
# Mode 1: Precision benchmark
# ---------------------------------------------------------------------------


def _build_visdrone_detector_variants(
    fp32_pt: Path,
    fp16_engine: Path,
    int8_engine: Path,
    int8_mixed_engine: Path | None,
) -> list[tuple[str, dict[str, Any]]]:
    variants: list[tuple[str, dict[str, Any]]] = [
        ("fp32", {"type": "ultralytics", "model_path": str(fp32_pt), "use_half": False}),
        ("trt_fp16", {"type": "trt", "model_path": str(fp16_engine), "preprocess_mode": "gpu"}),
        ("trt_int8", {"type": "trt", "model_path": str(int8_engine), "preprocess_mode": "gpu"}),
    ]
    if int8_mixed_engine is not None and int8_mixed_engine.is_file():
        variants.append(
            (
                "trt_int8_mixed",
                {"type": "trt", "model_path": str(int8_mixed_engine), "preprocess_mode": "gpu"},
            )
        )
    return variants


def _run_visdrone_precision_sweep(
    *,
    visdrone_config: Path,
    fp32_pt: Path,
    fp16_engine: Path,
    int8_engine: Path,
    int8_mixed_engine: Path | None,
    logger: StructuredLogger,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    base_cfg = dict(yaml.safe_load(visdrone_config.read_text(encoding="utf-8")) or {})
    tracker_section = dict(base_cfg.get("tracker") or {})
    tracker_section["use_cmc"] = False
    base_cfg["tracker"] = tracker_section

    metrics_by_variant: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="m4_visdrone_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for label, det_override in _build_visdrone_detector_variants(
            fp32_pt, fp16_engine, int8_engine, int8_mixed_engine
        ):
            cfg = copy.deepcopy(base_cfg)
            cfg["experiment_id"] = f"M4_visdrone_{label}"
            det_cfg = dict(cfg.get("detector") or {})
            det_cfg.update(det_override)
            cfg["detector"] = det_cfg
            cfg_path = tmp_dir / f"{label}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            res = run_sct_eval(cfg_path)
            combined = res["COMBINED_SEQ"]
            metrics_by_variant[label] = {
                "HOTA": float(combined["HOTA"]),
                "DetA": float(combined["DetA"]),
                "AssA": float(combined["AssA"]),
                "IDF1": float(combined["IDF1"]),
                "MOTA": float(combined["MOTA"]),
                "IDSW": int(combined["IDSW"]),
                "effective_fps": float(combined["effective_fps"]),
                "detector_ms": float(combined["detector_ms"]),
                "result_path": res.get("result_path"),
            }
            _release_cuda_memory()

    gate = evaluate_precision_gate(
        metrics_by_variant["fp32"]["HOTA"],
        metrics_by_variant["trt_int8"]["HOTA"],
        logger=logger,
        candidate_label="trt_int8",
    )
    mixed_gate: dict[str, Any] | None = None
    if "trt_int8_mixed" in metrics_by_variant:
        mixed_gate = evaluate_precision_gate(
            metrics_by_variant["fp32"]["HOTA"],
            metrics_by_variant["trt_int8_mixed"]["HOTA"],
            logger=logger,
            candidate_label="trt_int8_mixed",
        )
    return metrics_by_variant, gate, mixed_gate


def _collect_sample_vehicle_crops(scene_dir: Path, max_crops: int = 32) -> list[np.ndarray]:
    """Extract deterministic BGR vehicle crops from Town01-O-day C01 GT or fallback noise."""
    video_path = scene_dir / "C01" / "video.mp4"
    gt_path = scene_dir / "gt_mtmc.txt"
    crops: list[np.ndarray] = []
    if video_path.is_file() and gt_path.is_file():
        import cv2

        boxes_by_frame: dict[int, list[tuple[int, int, int, int]]] = {}
        for line in gt_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) < 7 or parts[0] != "C01":
                continue
            if len(parts) >= 10 and int(float(parts[9])) not in VEHICLE_CANONICAL_CLS_IDS:
                continue
            fid = int(float(parts[2]))
            x, y, w, h = (
                int(float(parts[3])),
                int(float(parts[4])),
                int(float(parts[5])),
                int(float(parts[6])),
            )
            if w >= 24 and h >= 24:
                boxes_by_frame.setdefault(fid, []).append((x, y, w, h))

        cap = cv2.VideoCapture(str(video_path))
        try:
            fid = 0
            while len(crops) < max_crops:
                ok, frame = cap.read()
                if not ok:
                    break
                fid += 1
                img_h, img_w = frame.shape[:2]
                for x, y, w, h in boxes_by_frame.get(fid, ()):
                    x1 = max(0, x)
                    y1 = max(0, y)
                    x2 = min(img_w, x + w)
                    y2 = min(img_h, y + h)
                    if x2 - x1 >= 16 and y2 - y1 >= 16:
                        crops.append(frame[y1:y2, x1:x2].copy())
                        if len(crops) >= max_crops:
                            break
        finally:
            cap.release()

    if not crops:
        rng = np.random.default_rng(42)
        crops = [
            rng.integers(0, 255, size=(128, 96, 3), dtype=np.uint8) for _ in range(min(16, max_crops))
        ]
    return crops


def _check_reid_cosine_parity(
    *,
    reid_onnx: Path,
    reid_trt: Path,
    scene_dir: Path,
) -> dict[str, Any]:
    from tracking.reid.embedder import OnnxReIDEmbedder, TrtReIDEmbedder

    crops = _collect_sample_vehicle_crops(scene_dir, max_crops=32)
    onnx_emb = OnnxReIDEmbedder(model_path=reid_onnx, to_rgb=False)
    trt_emb = TrtReIDEmbedder(model_path=reid_trt, to_rgb=False, preprocess_mode="gpu")
    try:
        onnx_emb.warmup()
        trt_emb.warmup()
        v_onnx = onnx_emb.extract_batch(crops)
        v_trt = trt_emb.extract_batch(crops)
        cos_sims = np.sum(v_onnx * v_trt, axis=1)
        min_cos = float(np.min(cos_sims))
        mean_cos = float(np.mean(cos_sims))
        return {
            "num_crops": len(crops),
            "min_cosine": min_cos,
            "mean_cosine": mean_cos,
            "threshold": _MIN_REID_COSINE_PARITY,
            "passed": min_cos >= _MIN_REID_COSINE_PARITY,
        }
    finally:
        del onnx_emb, trt_emb
        _release_cuda_memory()


def _run_mtmc_precision_sweep(
    *,
    mtmc_config: Path,
    fp32_pt: Path,
    fp16_engine: Path,
    int8_engine: Path,
    int8_mixed_engine: Path | None,
    reid_pt: Path,
    reid_trt: Path,
) -> dict[str, dict[str, Any]]:
    base_cfg = dict(yaml.safe_load(mtmc_config.read_text(encoding="utf-8")) or {})
    st_cfg = dict(base_cfg.get("st_graph") or {})
    st_cfg["d_max_nominal_m"] = 4.5
    st_cfg["d_max_occluded_m"] = 6.5
    base_cfg["st_graph"] = st_cfg
    mtmc_section = dict(base_cfg.get("mtmc") or {})
    off_section = dict(mtmc_section.get("offline") or {})
    off_section["tau_cluster"] = 0.55
    off_section["use_spatio_temporal"] = True
    off_section["use_reranking"] = True
    mtmc_section["mode"] = "offline_hac"
    mtmc_section["offline"] = off_section
    base_cfg["mtmc"] = mtmc_section

    specs: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = [
        (
            "fp32_every_frame",
            {"type": "ultralytics", "model_path": str(fp32_pt), "use_half": False},
            {"backend": "torch", "model_path": str(reid_pt), "use_fp16": False, "to_rgb": False},
            False,
        ),
        (
            "trt_fp16_lazy",
            {"type": "trt", "model_path": str(fp16_engine), "preprocess_mode": "gpu"},
            {"backend": "trt", "model_path": str(reid_trt), "preprocess_mode": "gpu", "to_rgb": False},
            True,
        ),
        (
            "trt_int8_lazy",
            {"type": "trt", "model_path": str(int8_engine), "preprocess_mode": "gpu"},
            {"backend": "trt", "model_path": str(reid_trt), "preprocess_mode": "gpu", "to_rgb": False},
            True,
        ),
    ]
    if int8_mixed_engine is not None and int8_mixed_engine.is_file():
        specs.append(
            (
                "trt_int8_mixed_lazy",
                {"type": "trt", "model_path": str(int8_mixed_engine), "preprocess_mode": "gpu"},
                {"backend": "trt", "model_path": str(reid_trt), "preprocess_mode": "gpu", "to_rgb": False},
                True,
            )
        )

    out: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="m4_mtmc_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for label, det_ov, reid_ov, gate_enabled in specs:
            cfg = copy.deepcopy(base_cfg)
            cfg["experiment_id"] = f"M4_mtmc_{label}"
            det_cfg = dict(cfg.get("detector") or {})
            det_cfg.update(det_ov)
            cfg["detector"] = det_cfg

            reid_cfg = dict(cfg.get("reid") or {})
            reid_cfg.pop("providers", None)
            reid_cfg.update(reid_ov)
            cfg["reid"] = reid_cfg

            qg_cfg = dict(cfg.get("quality_gate") or {})
            qg_cfg["enabled"] = gate_enabled
            cfg["quality_gate"] = qg_cfg

            cfg_path = tmp_dir / f"{label}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            res = run_mtmc_evaluation(
                cfg_path,
                scenes_override=["Town01-O-day"],
                mode_override="offline_hac",
            )
            ov = res["overall"]
            out[label] = {
                "hota": float(ov["hota"]),
                "idf1": float(ov["idf1"]),
                "mota": float(ov["mota"]),
                "total_idsw": int(ov["total_idsw"]),
                "reid_forward_passes": int(ov["reid_forward_passes"]),
                "reid_skipped_boxes": int(ov["reid_skipped_boxes"]),
                "reid_skip_ratio": float(ov["reid_skip_ratio"]),
                "bytes_per_cam_per_sec": float(ov["bytes_per_cam_per_sec"]),
                "kbps_per_cam": float(ov["bytes_per_cam_per_sec"]) / 1024.0,
                "result_path": res.get("result_path"),
            }
            _release_cuda_memory()
    return out


def _build_edge_components(
    *,
    det_type: str,
    det_model: Path,
    reid_backend: str,
    reid_model: Path,
    preprocess_mode: str,
    use_half: bool,
) -> tuple[Any, Any]:
    if det_type == "ultralytics":
        from edge.detectors.ultralytics_detector import UltralyticsDetector

        detector = UltralyticsDetector(model_path=det_model, use_half=use_half)
    else:
        from edge.detectors.trt_detector import TrtDetector

        detector = TrtDetector(model_path=det_model, preprocess_mode=preprocess_mode)

    if reid_backend == "torch":
        from tracking.reid.embedder import TorchReIDEmbedder

        reid = TorchReIDEmbedder(model_path=reid_model, use_fp16=use_half, to_rgb=False)
    else:
        from tracking.reid.embedder import TrtReIDEmbedder

        reid = TrtReIDEmbedder(
            model_path=reid_model,
            preprocess_mode=preprocess_mode,
            to_rgb=False,
        )
    return detector, reid


def _wrap_preprocess_timer(
    component: Any,
    attr_name: str,
    acc_box: list[float],
    *,
    use_cuda_sync: bool,
    torch_mod: Any | None,
) -> Any:
    """Wrap a preprocessing method to accumulate elapsed ms (synchronizing CUDA if GPU-mode)."""
    orig_fn = getattr(component, attr_name, None)
    if not callable(orig_fn):
        return None

    def _timed(*args: Any, **kwargs: Any) -> Any:
        if use_cuda_sync and torch_mod is not None:
            torch_mod.cuda.synchronize()
            t0 = time.perf_counter()
            res = orig_fn(*args, **kwargs)
            torch_mod.cuda.synchronize()
            acc_box[0] += (time.perf_counter() - t0) * 1000.0
            return res
        t0 = time.perf_counter()
        res = orig_fn(*args, **kwargs)
        acc_box[0] += (time.perf_counter() - t0) * 1000.0
        return res

    setattr(component, attr_name, _timed)
    return orig_fn


def _run_batch_loop(
    *,
    cam_ids: Sequence[str],
    sources: Sequence[Any],
    detector: Any,
    reid: Any,
    lazy_reid_enabled: bool,
    max_frames: int | None = None,
    idle_vram_mb: float | None = None,
    tracker_backend: str = "python",
) -> dict[str, Any]:
    """Execute unthrottled synchronized batch inference/tracking/ReID and collect stage metrics."""
    from tracking.reid.embedder import extract_bbox_crop
    from tracking.reid.quality_gate import KeyframeCandidate, LazyQualityGate
    from tracking.sct.factory import create_tracker

    raw_fps = float(getattr(sources[0], "fps", 10.0)) if sources else 10.0
    stream_fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 10.0
    trackers = {
        cid: create_tracker(
            {
                "type": "improved",
                "backend": tracker_backend,
                "use_cmc": False,
                "frame_rate": stream_fps,
            },
            fps=stream_fps,
        )
        for cid in cam_ids
    }
    gates = {cid: LazyQualityGate() for cid in cam_ids} if lazy_reid_enabled else None

    det_prep_ms_box = [0.0]
    reid_prep_ms_box = [0.0]

    try:
        import torch as _torch

        cuda_avail = bool(_torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        _torch = None
        cuda_avail = False

    orig_det_prep = _wrap_preprocess_timer(
        detector,
        "_preprocess_chunk",
        det_prep_ms_box,
        use_cuda_sync=cuda_avail and getattr(detector, "_preprocess_mode", "cpu") == "gpu",
        torch_mod=_torch,
    )
    orig_reid_prep = _wrap_preprocess_timer(
        reid,
        "_preprocess_gpu_chunk",
        reid_prep_ms_box,
        use_cuda_sync=cuda_avail and getattr(reid, "_preprocess_mode", "gpu") == "gpu",
        torch_mod=_torch,
    )

    decode_ms_list: list[float] = []
    prep_ms_list: list[float] = []
    infer_track_ms_list: list[float] = []
    total_ms_list: list[float] = []
    frames_processed = 0
    ticks = 0
    peak_ram_mb = _read_process_rss_mb()
    nvdec_fallback_cams: list[str] = []
    read_pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=len(sources)) if len(sources) > 1 else None
    )

    try:
        baseline_vram_mb = (
            float(idle_vram_mb) if idle_vram_mb is not None else _safe_read_gpu_vram_mb()
        )
        for src in sources:
            src.open()
        detector.warmup()
        reid.warmup()
        peak_vram_mb = max(baseline_vram_mb, _safe_read_gpu_vram_mb())

        t_loop_start = time.perf_counter()
        while max_frames is None or ticks < max_frames:
            t_dec0 = time.perf_counter()
            if read_pool is not None:
                packets = list(read_pool.map(lambda s: s.read(), sources))
            else:
                packets = [src.read() for src in sources]
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            valid_packets = [pkt for pkt in packets if pkt is not None]
            if not valid_packets:
                break

            ticks += 1
            frames_processed += len(valid_packets)
            det_prep_ms_box[0] = 0.0
            reid_prep_ms_box[0] = 0.0

            t_det0 = time.perf_counter()
            dets = detector.predict_batch([pkt.image_bgr for pkt in valid_packets])
            det_ms = (time.perf_counter() - t_det0) * 1000.0

            t_trk0 = time.perf_counter()
            crops: list[np.ndarray] = []
            pending_commits: list[tuple[str, KeyframeCandidate]] = []
            for pkt, det in zip(valid_packets, dets, strict=True):
                active_tracks, closed_events = trackers[pkt.cam_id].update(
                    det, frame_id=pkt.frame_id, ts_ms=pkt.ts_ms
                )
                if gates is not None:
                    gate = gates[pkt.cam_id]
                    candidates = gate.evaluate(
                        active_tracks,
                        frame_id=pkt.frame_id,
                        ts_ms=pkt.ts_ms,
                        frame_wh=(pkt.image_bgr.shape[1], pkt.image_bgr.shape[0]),
                        frame_bgr=pkt.image_bgr,
                    )
                    gate.consume_fallback_updates()
                    gate.on_tracks_closed(closed_events)
                    for cand in candidates:
                        crop = extract_bbox_crop(pkt.image_bgr, cand.bbox_xywh)
                        if crop is not None:
                            crops.append(crop)
                            pending_commits.append((pkt.cam_id, cand))
                else:
                    for tr in active_tracks:
                        crop = extract_bbox_crop(pkt.image_bgr, tr.bbox_xywh)
                        if crop is not None:
                            crops.append(crop)
            trk_ms = (time.perf_counter() - t_trk0) * 1000.0

            t_reid0 = time.perf_counter()
            if crops:
                _ = reid.extract_batch(crops)
                if gates is not None:
                    for cid, cand in pending_commits:
                        gates[cid].commit_keyframe(
                            cand.local_id,
                            ts_ms=cand.ts_ms,
                            quality_score=cand.quality_score,
                            trigger_reason=cand.trigger_reason,
                        )
            reid_ms = (time.perf_counter() - t_reid0) * 1000.0

            prep_ms = det_prep_ms_box[0] + reid_prep_ms_box[0]
            infer_track_ms = max(0.0, det_ms + trk_ms + reid_ms - prep_ms)
            total_ms = decode_ms + det_ms + trk_ms + reid_ms

            decode_ms_list.append(decode_ms)
            prep_ms_list.append(prep_ms)
            infer_track_ms_list.append(infer_track_ms)
            total_ms_list.append(total_ms)

            if ticks == 1 or ticks % 20 == 0:
                peak_vram_mb = max(peak_vram_mb, _safe_read_gpu_vram_mb())
                peak_ram_mb = max(peak_ram_mb, _read_process_rss_mb())

        elapsed_sec = max(time.perf_counter() - t_loop_start, 1e-9)
        peak_vram_mb = max(peak_vram_mb, _safe_read_gpu_vram_mb())
        peak_ram_mb = max(peak_ram_mb, _read_process_rss_mb())
        nvdec_fallback_cams = [
            str(getattr(src, "cam_id", cid))
            for cid, src in zip(cam_ids, sources, strict=True)
            if bool(getattr(src, "using_opencv_fallback", False))
        ]
    finally:
        if read_pool is not None:
            read_pool.shutdown(wait=True)
        if callable(orig_det_prep):
            detector._preprocess_chunk = orig_det_prep
        if callable(orig_reid_prep):
            reid._preprocess_gpu_chunk = orig_reid_prep
        for src in sources:
            with suppress(Exception):
                src.close()

    total_fps = frames_processed / elapsed_sec
    return {
        "batch_size": len(cam_ids),
        "frames_processed": frames_processed,
        "elapsed_sec": elapsed_sec,
        "total_fps": total_fps,
        "per_stream_fps": total_fps / max(len(cam_ids), 1),
        "decode_ms": _latency_summary(decode_ms_list),
        "preprocess_ms": _latency_summary(prep_ms_list),
        "infer_track_ms": _latency_summary(infer_track_ms_list),
        "total_ms": _latency_summary(total_ms_list),
        "peak_ram_mb": peak_ram_mb,
        "baseline_vram_mb": baseline_vram_mb,
        "total_gpu_used_mb": peak_vram_mb,
        "pipeline_vram_delta_mb": max(0.0, peak_vram_mb - baseline_vram_mb),
        "nvdec_fallback_cams": nvdec_fallback_cams,
    }


def _run_4stream_throughput_sweep(
    *,
    scene_dir: Path,
    fp32_pt: Path,
    fp16_engine: Path,
    int8_engine: Path,
    int8_mixed_engine: Path | None,
    reid_pt: Path,
    reid_trt: Path,
    max_frames: int | None,
) -> dict[str, dict[str, Any]]:
    from edge.ingest import VideoFileSource

    specs: list[tuple[str, str, Path, str, Path, bool, bool]] = [
        ("fp32_every_frame", "ultralytics", fp32_pt, "torch", reid_pt, False, False),
        ("trt_fp16_lazy", "trt", fp16_engine, "trt", reid_trt, False, True),
        ("trt_int8_lazy", "trt", int8_engine, "trt", reid_trt, False, True),
    ]
    if int8_mixed_engine is not None and int8_mixed_engine.is_file():
        specs.append(
            ("trt_int8_mixed_lazy", "trt", int8_mixed_engine, "trt", reid_trt, False, True)
        )

    out: dict[str, dict[str, Any]] = {}
    for label, det_type, det_model, reid_backend, reid_model, use_half, lazy_enabled in specs:
        idle_vram_mb = _safe_read_gpu_vram_mb()
        sources = [
            VideoFileSource(scene_dir / cid / "video.mp4", cam_id=cid) for cid in _CAM_IDS_4STREAM
        ]
        detector, reid = _build_edge_components(
            det_type=det_type,
            det_model=det_model,
            reid_backend=reid_backend,
            reid_model=reid_model,
            preprocess_mode="cpu",
            use_half=use_half,
        )
        try:
            out[label] = _run_batch_loop(
                cam_ids=_CAM_IDS_4STREAM,
                sources=sources,
                detector=detector,
                reid=reid,
                lazy_reid_enabled=lazy_enabled,
                max_frames=max_frames,
                idle_vram_mb=idle_vram_mb,
            )
        finally:
            del detector, reid
            _release_cuda_memory()
    return out


def run_precision_benchmark(
    *,
    visdrone_config: Path,
    mtmc_config: Path,
    synthehicle_scene_dir: Path,
    fp32_pt: Path,
    fp16_engine: Path,
    int8_engine: Path,
    int8_mixed_engine: Path | None,
    reid_pt: Path,
    reid_onnx: Path,
    reid_trt: Path,
    results_dir: Path,
    out_path: Path | None = None,
    max_frames: int | None = None,
    skip_visdrone: bool = False,
    skip_mtmc: bool = False,
    skip_throughput: bool = False,
    logger: StructuredLogger | None = None,
) -> dict[str, Any]:
    """Execute M4 precision benchmark (VisDrone CV_MODEL_004 gate, MTMC parity, B=4 speed)."""
    log = logger if logger is not None else _make_logger()
    repo_root = Path(__file__).resolve().parent.parent

    visdrone_metrics: dict[str, dict[str, Any]] = {}
    visdrone_gate: dict[str, Any] = {
        "promoted": True,
        "fallback_precision": None,
        "error_code": None,
        "skipped": skip_visdrone,
    }
    visdrone_mixed_gate: dict[str, Any] | None = None
    if not skip_visdrone:
        visdrone_metrics, visdrone_gate, visdrone_mixed_gate = _run_visdrone_precision_sweep(
            visdrone_config=visdrone_config,
            fp32_pt=fp32_pt,
            fp16_engine=fp16_engine,
            int8_engine=int8_engine,
            int8_mixed_engine=int8_mixed_engine,
            logger=log,
        )

    reid_parity: dict[str, Any] = {"skipped": skip_mtmc}
    mtmc_metrics: dict[str, dict[str, Any]] = {}
    if not skip_mtmc:
        reid_parity = _check_reid_cosine_parity(
            reid_onnx=reid_onnx,
            reid_trt=reid_trt,
            scene_dir=synthehicle_scene_dir,
        )
        mtmc_metrics = _run_mtmc_precision_sweep(
            mtmc_config=mtmc_config,
            fp32_pt=fp32_pt,
            fp16_engine=fp16_engine,
            int8_engine=int8_engine,
            int8_mixed_engine=int8_mixed_engine,
            reid_pt=reid_pt,
            reid_trt=reid_trt,
        )

    throughput_metrics: dict[str, dict[str, Any]] = {}
    if not skip_throughput:
        throughput_metrics = _run_4stream_throughput_sweep(
            scene_dir=synthehicle_scene_dir,
            fp32_pt=fp32_pt,
            fp16_engine=fp16_engine,
            int8_engine=int8_engine,
            int8_mixed_engine=int8_mixed_engine,
            reid_pt=reid_pt,
            reid_trt=reid_trt,
            max_frames=max_frames,
        )

    payload: dict[str, Any] = {
        "mode": "precision",
        "git_sha": _get_git_sha(repo_root),
        "visdrone_sct": visdrone_metrics,
        "visdrone_gate": visdrone_gate,
        "reid_cosine_parity": reid_parity,
        "synthehicle_mtmc": mtmc_metrics,
        "throughput_b4": throughput_metrics,
    }
    if visdrone_mixed_gate is not None:
        payload["visdrone_mixed_gate"] = visdrone_mixed_gate

    canonical_path, _ = _persist_results(
        results_dir, "precision", payload, out_path=out_path
    )
    payload["result_path"] = str(canonical_path)
    return payload


# ---------------------------------------------------------------------------
# Mode 2: Pipeline benchmark (OpenCV+PyTorch FP32 vs NVDEC+GPU+TRT FP16)
# ---------------------------------------------------------------------------


def _run_pipeline_variant(
    *,
    variant: str,
    batch_size: int,
    scene_dir: Path,
    fp32_pt: Path,
    fp16_engine: Path,
    reid_pt: Path,
    reid_trt: Path,
    max_frames: int | None = None,
    logger: StructuredLogger | None = None,
    tracker_backend: str = "python",
) -> dict[str, Any]:
    from edge.ingest import FFmpegNVDECVideoSource, VideoFileSource

    log = logger if logger is not None else _make_logger()
    cam_ids = _CAM_IDS_4STREAM[:batch_size]
    idle_vram_mb = _safe_read_gpu_vram_mb()
    if variant == "opencv_pytorch_fp32":
        sources = [VideoFileSource(scene_dir / cid / "video.mp4", cam_id=cid) for cid in cam_ids]
        detector, reid = _build_edge_components(
            det_type="ultralytics",
            det_model=fp32_pt,
            reid_backend="torch",
            reid_model=reid_pt,
            preprocess_mode="cpu",
            use_half=False,
        )
    elif variant == "nvdec_gpu_trt_fp16":
        sources = [
            FFmpegNVDECVideoSource(scene_dir / cid / "video.mp4", cam_id=cid) for cid in cam_ids
        ]
        detector, reid = _build_edge_components(
            det_type="trt",
            det_model=fp16_engine,
            reid_backend="trt",
            reid_model=reid_trt,
            preprocess_mode="gpu",
            use_half=False,
        )
    else:
        raise ValueError(f"Unsupported pipeline variant: {variant!r}")

    try:
        res = _run_batch_loop(
            cam_ids=cam_ids,
            sources=sources,
            detector=detector,
            reid=reid,
            lazy_reid_enabled=True,
            max_frames=max_frames,
            idle_vram_mb=idle_vram_mb,
            tracker_backend=tracker_backend,
        )
        res["variant"] = variant
        res["tracker_backend"] = tracker_backend
        if variant == "nvdec_gpu_trt_fp16" and res.get("nvdec_fallback_cams"):
            log.warning(
                f"NVDEC fell back to OpenCV CPU decode on cameras: {res['nvdec_fallback_cams']}",
                error_code=ErrorCode.CV_INGEST_001,
                context={"nvdec_fallback_cams": res["nvdec_fallback_cams"]},
            )
        return res
    finally:
        del detector, reid
        _release_cuda_memory()


def run_pipeline_benchmark(
    *,
    synthehicle_scene_dir: Path,
    fp32_pt: Path,
    fp16_engine: Path,
    reid_pt: Path,
    reid_trt: Path,
    results_dir: Path,
    out_path: Path | None = None,
    max_frames: int | None = None,
    logger: StructuredLogger | None = None,
) -> dict[str, Any]:
    """Benchmark OpenCV+PyTorch FP32 vs FFmpeg NVDEC+GPU+TRT FP16 at B=1 and B=4."""
    repo_root = Path(__file__).resolve().parent.parent
    log = logger if logger is not None else _make_logger()

    base_b1 = _run_pipeline_variant(
        variant="opencv_pytorch_fp32",
        batch_size=1,
        scene_dir=synthehicle_scene_dir,
        fp32_pt=fp32_pt,
        fp16_engine=fp16_engine,
        reid_pt=reid_pt,
        reid_trt=reid_trt,
        max_frames=max_frames,
        logger=log,
    )
    base_b4 = _run_pipeline_variant(
        variant="opencv_pytorch_fp32",
        batch_size=4,
        scene_dir=synthehicle_scene_dir,
        fp32_pt=fp32_pt,
        fp16_engine=fp16_engine,
        reid_pt=reid_pt,
        reid_trt=reid_trt,
        max_frames=max_frames,
        logger=log,
    )
    target_b1 = _run_pipeline_variant(
        variant="nvdec_gpu_trt_fp16",
        batch_size=1,
        scene_dir=synthehicle_scene_dir,
        fp32_pt=fp32_pt,
        fp16_engine=fp16_engine,
        reid_pt=reid_pt,
        reid_trt=reid_trt,
        max_frames=max_frames,
        logger=log,
    )
    target_b4 = _run_pipeline_variant(
        variant="nvdec_gpu_trt_fp16",
        batch_size=4,
        scene_dir=synthehicle_scene_dir,
        fp32_pt=fp32_pt,
        fp16_engine=fp16_engine,
        reid_pt=reid_pt,
        reid_trt=reid_trt,
        max_frames=max_frames,
        logger=log,
    )

    payload = {
        "mode": "pipeline",
        "git_sha": _get_git_sha(repo_root),
        "baseline": {
            "b1": base_b1,
            "b4": base_b4,
            "stream_capacity": estimate_max_streams_under_budget(
                base_b1["total_gpu_used_mb"],
                base_b4["total_gpu_used_mb"],
            ),
        },
        "v1_target": {
            "b1": target_b1,
            "b4": target_b4,
            "stream_capacity": estimate_max_streams_under_budget(
                target_b1["total_gpu_used_mb"],
                target_b4["total_gpu_used_mb"],
            ),
        },
    }
    canonical_path, _ = _persist_results(
        results_dir, "pipeline", payload, out_path=out_path
    )
    payload["result_path"] = str(canonical_path)
    return payload


# ---------------------------------------------------------------------------
# Mode 3: 4-stream RTSP soak benchmark
# ---------------------------------------------------------------------------


def _bind_ephemeral_socket() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(32)
    return sock, int(sock.getsockname()[1])


def _probe_rtsp_ready(rtsp_url: str, timeout_sec: float = 2.0) -> bool:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-rtsp_transport",
        "tcp",
        "-timeout",
        str(int(timeout_sec * 1_000_000)),
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        rtsp_url,
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec + 1.5,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    if res.returncode != 0:
        return False
    try:
        payload = json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        return False
    streams = payload.get("streams")
    return isinstance(streams, list) and len(streams) > 0


def _spawn_stream_demo(
    stream_script: Path,
    repo_root: Path,
    rtsp_base: str,
    *,
    stderr_path: Path | None = None,
) -> subprocess.Popen[bytes]:
    env = {**os.environ, "RTSP_BASE": rtsp_base}
    cmd = ["bash", str(stream_script), "--cams", "4"]
    if stderr_path is None:
        return subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    with stderr_path.open("wb") as err_fh:
        return subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err_fh,
            start_new_session=True,
        )


def _read_stderr_tail(stderr_path: Path | None, max_chars: int = 2000) -> str:
    if stderr_path is None or not stderr_path.is_file():
        return ""
    with suppress(OSError):
        text = stderr_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return ""
        return text[-max_chars:]
    return ""


def _resolve_topology_path(raw_topology_path: Any, base_dir: Path) -> Path | None:
    if not raw_topology_path or isinstance(raw_topology_path, bool):
        return None
    topo_path = Path(str(raw_topology_path))
    if topo_path.is_file():
        return topo_path.resolve()
    if not topo_path.is_absolute():
        rel_candidate = base_dir / topo_path
        if rel_candidate.is_file():
            return rel_candidate.resolve()
    return topo_path


def _stop_process_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    with suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=3.0)


async def _wait_for_rtsp_streams(
    cam_ids: Sequence[str],
    rtsp_base: str,
    *,
    stream_proc: subprocess.Popen[bytes] | None = None,
    stream_stderr_path: Path | None = None,
    logger: StructuredLogger | None = None,
    timeout_sec: float = 20.0,
) -> None:
    deadline = time.monotonic() + timeout_sec
    ready: set[str] = set()
    while time.monotonic() < deadline:
        if stream_proc is not None and stream_proc.poll() is not None:
            stderr_tail = _read_stderr_tail(stream_stderr_path)
            msg = f"ops/stream_demo.sh exited early (rc={stream_proc.returncode})"
            if stderr_tail:
                msg = f"{msg}; stderr={stderr_tail}"
            if logger is not None:
                logger.error(msg, error_code=ErrorCode.CV_INGEST_001)
            raise RuntimeError(msg)
        for cam_id in cam_ids:
            if cam_id not in ready and await asyncio.to_thread(
                _probe_rtsp_ready, f"{rtsp_base.rstrip('/')}/{cam_id}"
            ):
                ready.add(cam_id)
        if len(ready) == len(cam_ids):
            return
        await asyncio.sleep(0.3)
    stderr_tail = _read_stderr_tail(stream_stderr_path)
    msg = f"Timed out waiting for RTSP streams {cam_ids}; ready={sorted(ready)}"
    if stderr_tail:
        msg = f"{msg}; stderr={stderr_tail}"
    raise TimeoutError(msg)


def _extract_edge_sample(edge_prom_text: str, cam_ids: Sequence[str]) -> tuple[dict[str, float], float, float]:
    parsed = parse_prometheus_text(edge_prom_text)
    fps_map = parsed.labelled.get("edge_fps", {})
    edge_fps_by_cam = {
        cid: float(fps_map.get((("cam_id", cid),), 0.0)) for cid in cam_ids
    }
    avg_fps = (
        float(sum(edge_fps_by_cam.values()) / len(cam_ids)) if cam_ids else 0.0
    )
    payload_bytes = float(parsed.scalars.get("payload_bytes_total", 0.0))
    return edge_fps_by_cam, avg_fps, payload_bytes


async def _scrape_soak_sample(
    edge_client: httpx.AsyncClient,
    central_client: httpx.AsyncClient,
) -> tuple[httpx.Response, httpx.Response, httpx.Response]:
    """Fetch edge /metrics plus central /metrics and /health with 1-retry on transient socket errors."""
    for attempt in range(2):
        try:
            edge_resp, central_m_resp, central_h_resp = await asyncio.gather(
                edge_client.get("/metrics"),
                central_client.get("/metrics"),
                central_client.get("/health"),
            )
            edge_resp.raise_for_status()
            central_m_resp.raise_for_status()
            if central_h_resp.status_code not in (200, 503):
                central_h_resp.raise_for_status()
            return edge_resp, central_m_resp, central_h_resp
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError):
            if attempt == 0:
                await asyncio.sleep(0.05)
                continue
            raise
    raise AssertionError("unreachable")  # pragma: no cover


async def _run_soak_async(
    *,
    edge_config: Path,
    duration_sec: float,
    sample_interval_sec: float,
    warmup_sec: float,
    central_url: str | None,
    edge_metrics_url: str | None,
    nats_url_override: str | None,
    qdrant_url_override: str | None,
    rtsp_base_override: str | None,
    spawn_streams: bool,
    results_dir: Path,
    out_path: Path | None = None,
    logger: StructuredLogger,
) -> dict[str, Any]:
    import nats
    import uvicorn

    from central.api import create_app
    from edge.main import EdgeWorker
    from tracking.mtmc import (
        CameraTopology,
        OnlineAssociatorConfig,
        OnlineMTMCAssociator,
        QdrantVectorGallery,
        SpatioTemporalGraph,
    )

    repo_root = Path(__file__).resolve().parent.parent
    raw_cfg: dict[str, Any] = dict(yaml.safe_load(edge_config.read_text(encoding="utf-8")) or {})
    cam_ids = [str(c["cam_id"]) for c in raw_cfg.get("cameras", [])] or list(_CAM_IDS_4STREAM)
    topology_path = _resolve_topology_path(raw_cfg.get("topology_path"), edge_config.parent)

    nats_cfg = dict(raw_cfg.get("nats") or {})
    nats_url = nats_url_override or str(nats_cfg.get("url", "nats://127.0.0.1:4222"))
    qdrant_url = qdrant_url_override or "http://127.0.0.1:6333"
    rtsp_base = rtsp_base_override or "rtsp://127.0.0.1:8554"

    ephemeral_central = central_url is None
    suffix = uuid.uuid4().hex[:8]
    ephemeral_collection = f"soak_m4_{suffix}"
    ephemeral_stream = f"MTMC_SOAK_{suffix}"
    ephemeral_prefix = f"mtmc_soak_{suffix}"

    gallery: QdrantVectorGallery | None = None
    sock: socket.socket | None = None
    server: uvicorn.Server | None = None
    server_task: asyncio.Task[None] | None = None
    worker: EdgeWorker | None = None
    worker_stop = asyncio.Event()
    worker_task: asyncio.Task[None] | None = None
    stream_proc: subprocess.Popen[bytes] | None = None
    stream_stderr_path: Path | None = None

    async def _stop_task(task: asyncio.Task[None] | None) -> None:
        if task is None:
            return
        with suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(task, timeout=5.0)
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(task, timeout=1.0)

    try:
        # 1. Start or connect to Central
        if ephemeral_central:
            topology = (
                CameraTopology.from_yaml(topology_path)
                if topology_path is not None and topology_path.is_file()
                else None
            )
            gallery = QdrantVectorGallery(
                url=qdrant_url,
                collection_name=ephemeral_collection,
                embedding_dim=512,
                auto_connect=False,
            )
            if not gallery.connect():
                raise RuntimeError(f"Failed to connect to Qdrant at {qdrant_url}")
            associator = OnlineMTMCAssociator(
                st_graph=SpatioTemporalGraph(
                    topology=topology,
                    d_max_nominal_m=4.5,
                    d_max_occluded_m=6.5,
                ),
                gallery=gallery,
                config=OnlineAssociatorConfig(tau_online=0.55),
            )
            app = create_app(
                nats_url=nats_url,
                stream_name=ephemeral_stream,
                subject_prefix=ephemeral_prefix,
                track_ttl_ms=60_000,
                cleanup_interval_sec=2.0,
                enable_nats=True,
                topology_path=(
                    topology_path if topology_path is not None and topology_path.is_file() else None
                ),
                associator=associator,
            )
            sock, central_port = _bind_ephemeral_socket()
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=central_port, log_level="warning")
            )
            server_task = asyncio.create_task(server.serve(sockets=[sock]))
            active_central_url = f"http://127.0.0.1:{central_port}"
        else:
            active_central_url = central_url.rstrip("/")

        async with httpx.AsyncClient(
            base_url=active_central_url,
            timeout=10.0,
            headers={"Connection": "close"},
        ) as central_client:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if server_task is not None and server_task.done():
                    await server_task
                    raise RuntimeError("Ephemeral Central server exited unexpectedly during startup")
                try:
                    resp = await central_client.get("/health")
                    if resp.status_code == 200 and resp.json().get("status") == "ok":
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.25)
            else:
                raise RuntimeError(f"Central server at {active_central_url} did not reach healthy /health 200")

            # 2. Ensure C01..C04 RTSP streams are live (spawn stream_demo.sh if requested & missing)
            streams_live = all(
                await asyncio.gather(
                    *(
                        asyncio.to_thread(_probe_rtsp_ready, f"{rtsp_base.rstrip('/')}/{cid}")
                        for cid in cam_ids
                    )
                )
            )
            if not streams_live and spawn_streams:
                stream_script = repo_root / "ops" / "stream_demo.sh"
                stream_stderr_path = Path(tempfile.gettempdir()) / f"m4_stream_demo_{suffix}.log"
                stream_proc = await asyncio.to_thread(
                    _spawn_stream_demo,
                    stream_script,
                    repo_root,
                    rtsp_base,
                    stderr_path=stream_stderr_path,
                )
                await _wait_for_rtsp_streams(
                    cam_ids,
                    rtsp_base,
                    stream_proc=stream_proc,
                    stream_stderr_path=stream_stderr_path,
                    logger=logger,
                    timeout_sec=25.0,
                )

            # 3. Start EdgeWorker unless external edge_metrics_url provided
            if edge_metrics_url is None:
                worker_cfg = copy.deepcopy(raw_cfg)
                nats_section = dict(worker_cfg.get("nats") or {})
                nats_section["url"] = nats_url
                if ephemeral_central:
                    nats_section["stream_name"] = ephemeral_stream
                    nats_section["subject_prefix"] = ephemeral_prefix
                worker_cfg["nats"] = nats_section
                if topology_path is not None:
                    worker_cfg["topology_path"] = str(topology_path)
                worker_cfg["cameras"] = [
                    {"cam_id": cid, "rtsp_url": f"{rtsp_base.rstrip('/')}/{cid}"}
                    for cid in cam_ids
                ]
                with tempfile.TemporaryDirectory(prefix="m4_soak_cfg_") as tmp_dir_str:
                    iso_cfg_path = Path(tmp_dir_str) / "edge_soak.yaml"
                    iso_cfg_path.write_text(
                        yaml.safe_dump(worker_cfg, sort_keys=False), encoding="utf-8"
                    )
                    worker = EdgeWorker.from_config(iso_cfg_path, metrics_port_override=0)
                worker_task = asyncio.create_task(worker.run(stop_event=worker_stop))
                port_deadline = time.monotonic() + 15.0
                while time.monotonic() < port_deadline:
                    if worker_task.done():
                        await worker_task
                        raise RuntimeError("EdgeWorker exited unexpectedly during soak startup")
                    if worker.metrics_port is not None and worker.metrics_port > 0:
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise TimeoutError(
                        f"Timed out waiting for EdgeWorker metrics_port > 0 (got {worker.metrics_port!r})"
                    )
                active_edge_url = f"http://127.0.0.1:{worker.metrics_port}"
            else:
                active_edge_url = edge_metrics_url.rstrip("/")

            # 4. Scrape loop
            samples: list[dict[str, Any]] = []
            t_start = time.monotonic()
            next_sample = t_start
            async with httpx.AsyncClient(
                base_url=active_edge_url,
                timeout=10.0,
                headers={"Connection": "close"},
            ) as edge_client:
                while True:
                    now = time.monotonic()
                    elapsed = now - t_start
                    if worker_task is not None and worker_task.done():
                        await worker_task
                        raise RuntimeError("EdgeWorker exited unexpectedly during soak")
                    if stream_proc is not None and stream_proc.poll() is not None:
                        stderr_tail = _read_stderr_tail(stream_stderr_path)
                        msg = (
                            f"ops/stream_demo.sh exited unexpectedly mid-soak "
                            f"(rc={stream_proc.returncode})"
                        )
                        if stderr_tail:
                            msg = f"{msg}; stderr={stderr_tail}"
                        logger.error(msg, error_code=ErrorCode.CV_INGEST_001)
                        raise RuntimeError(msg)

                    edge_resp, central_m_resp, central_h_resp = await _scrape_soak_sample(
                        edge_client, central_client
                    )
                    edge_fps_by_cam, avg_fps, payload_bytes = _extract_edge_sample(
                        edge_resp.text, cam_ids
                    )
                    c_parsed = parse_prometheus_text(central_m_resp.text)
                    h_json = central_h_resp.json()
                    vram_mb = _safe_read_gpu_vram_mb()

                    sample = {
                        "elapsed_sec": elapsed,
                        "edge_fps_by_cam": edge_fps_by_cam,
                        "avg_fps_per_stream": avg_fps,
                        "total_gpu_used_mb": vram_mb,
                        "payload_bytes_total": payload_bytes,
                        "central_rss_mb": float(
                            c_parsed.scalars.get(
                                "central_rss_mb", h_json.get("central_rss_mb") or 0.0
                            )
                        ),
                        "active_global_tracks": int(
                            c_parsed.scalars.get(
                                "active_global_tracks", h_json.get("active_global_tracks", 0)
                            )
                        ),
                        "gallery_size": int(h_json.get("gallery_size", 0)),
                        "keyframe_latency_buckets": c_parsed.histograms.get(
                            "mtmc_keyframe_process_duration_seconds", []
                        ),
                    }
                    samples.append(sample)
                    logger.info(
                        f"Soak sample t={elapsed:.1f}s fps={avg_fps:.2f} vram={vram_mb:.1f}MiB "
                        f"rss={sample['central_rss_mb']:.1f}MiB tracks={sample['active_global_tracks']}",
                        context={"elapsed_sec": elapsed, "avg_fps": avg_fps, "vram_mb": vram_mb},
                    )

                    if elapsed >= duration_sec:
                        break
                    next_sample += sample_interval_sec
                    remaining = max(0.0, duration_sec - (time.monotonic() - t_start))
                    sleep_for = min(remaining, max(0.05, next_sample - time.monotonic()))
                    await asyncio.sleep(sleep_for)

        summary = evaluate_soak_gates(
            samples,
            num_cams=len(cam_ids),
            warmup_sec=warmup_sec,
        )
        serializable_samples = [
            {
                **{k: v for k, v in s.items() if k != "keyframe_latency_buckets"},
                "keyframe_latency_buckets": [
                    ["+Inf" if math.isinf(le) else le, cnt]
                    for le, cnt in s["keyframe_latency_buckets"]
                ],
            }
            for s in samples
        ]
        payload = {
            "mode": "soak",
            "git_sha": _get_git_sha(repo_root),
            "duration_sec": duration_sec,
            "sample_interval_sec": sample_interval_sec,
            "num_cams": len(cam_ids),
            "central_url": active_central_url,
            "summary": summary,
            "samples": serializable_samples,
        }
        canonical_path, _ = _persist_results(
            results_dir, "soak", payload, out_path=out_path
        )
        payload["result_path"] = str(canonical_path)
        return payload
    finally:
        worker_stop.set()
        try:
            await _stop_task(worker_task)
            if worker is not None:
                with suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(worker.stop(), timeout=5.0)
        finally:
            try:
                if stream_proc is not None:
                    _stop_process_group(stream_proc)
                if stream_stderr_path is not None:
                    with suppress(OSError):
                        stream_stderr_path.unlink(missing_ok=True)
            finally:
                try:
                    if server_task is not None:
                        if server is not None:
                            server.should_exit = True
                        await _stop_task(server_task)
                finally:
                    if sock is not None:
                        with suppress(OSError):
                            sock.close()
                    if gallery is not None:
                        with suppress(Exception):
                            gallery.close()
                    if ephemeral_central:
                        with suppress(asyncio.CancelledError, Exception):
                            nc = await asyncio.wait_for(
                                nats.connect(
                                    nats_url,
                                    allow_reconnect=False,
                                    connect_timeout=2.0,
                                ),
                                timeout=2.0,
                            )
                            try:
                                await asyncio.wait_for(
                                    nc.jetstream().delete_stream(ephemeral_stream), timeout=2.0
                                )
                            finally:
                                with suppress(asyncio.CancelledError, Exception):
                                    await nc.close()
                        with suppress(Exception):
                            from qdrant_client import QdrantClient

                            qc = QdrantClient(url=qdrant_url, timeout=15.0, check_compatibility=False)
                            try:
                                qc.delete_collection(collection_name=ephemeral_collection)
                            finally:
                                qc.close()


def run_soak_benchmark(
    *,
    edge_config: Path,
    duration_sec: float,
    sample_interval_sec: float,
    warmup_sec: float,
    central_url: str | None,
    edge_metrics_url: str | None,
    nats_url_override: str | None,
    qdrant_url_override: str | None,
    rtsp_base_override: str | None,
    spawn_streams: bool,
    results_dir: Path,
    out_path: Path | None = None,
    logger: StructuredLogger | None = None,
) -> dict[str, Any]:
    """Run live 4-stream soak test synchronously via asyncio.run."""
    log = logger if logger is not None else _make_logger()
    return asyncio.run(
        _run_soak_async(
            edge_config=edge_config,
            duration_sec=duration_sec,
            sample_interval_sec=sample_interval_sec,
            warmup_sec=warmup_sec,
            central_url=central_url,
            edge_metrics_url=edge_metrics_url,
            nats_url_override=nats_url_override,
            qdrant_url_override=qdrant_url_override,
            rtsp_base_override=rtsp_base_override,
            spawn_streams=spawn_streams,
            results_dir=results_dir,
            out_path=out_path,
            logger=log,
        )
    )


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="M4 Edge TRT & 4-stream benchmark/soak harness.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["precision", "pipeline", "soak"],
        help="Benchmark mode to run.",
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="Return exit code 2 if precision CV_MODEL_004 gate or soak gates fail.",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=900.0,
        help="Soak test duration in seconds (default: 900).",
    )
    parser.add_argument(
        "--sample-interval-sec",
        type=float,
        default=10.0,
        help="Soak metric scrape interval in seconds (default: 10).",
    )
    parser.add_argument(
        "--warmup-sec",
        type=float,
        default=20.0,
        help="Soak warmup duration before enforcing FPS average gate (default: 20).",
    )
    parser.add_argument(
        "--central-url",
        type=str,
        default=None,
        help="Existing Central HTTP base URL (e.g. http://127.0.0.1:8000); launches ephemeral Central if omitted.",
    )
    parser.add_argument(
        "--edge-metrics-url",
        type=str,
        default=None,
        help="Optional external Edge /metrics base URL (launches in-process EdgeWorker if omitted).",
    )
    parser.add_argument(
        "--edge-config",
        type=Path,
        default=Path("configs/edge/sim_4cam_trt_fp16.yaml"),
        help="EdgeWorker YAML config for soak mode.",
    )
    parser.add_argument("--nats-url", type=str, default=None, help="Optional NATS URL override.")
    parser.add_argument("--qdrant-url", type=str, default=None, help="Optional Qdrant URL override.")
    parser.add_argument("--rtsp-base", type=str, default=None, help="Optional RTSP base URL override.")
    parser.add_argument(
        "--no-spawn-streams",
        action="store_true",
        help="Do not automatically spawn ops/stream_demo.sh --cams 4 if RTSP streams are not yet live.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("eval/results"),
        help="Directory for persisted M4_*.json artifacts.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional exact output JSON path (snapshot written alongside in parent dir).",
    )
    parser.add_argument(
        "--visdrone-config",
        type=Path,
        default=Path("configs/trackers/e2_nsa_kalman_visdrone.yaml"),
    )
    parser.add_argument(
        "--mtmc-config",
        type=Path,
        default=Path("configs/mtmc/e5_rerank_hac_synthehicle.yaml"),
    )
    parser.add_argument(
        "--synthehicle-scene-dir",
        type=Path,
        default=Path("data/prepared/synthehicle/Town01-O-day"),
    )
    parser.add_argument("--fp32-pt", type=Path, default=Path("models/yolo11s.pt"))
    parser.add_argument("--fp16-engine", type=Path, default=Path("models/yolo11s_fp16_b4.engine"))
    parser.add_argument("--int8-engine", type=Path, default=Path("models/yolo11s_int8_b4.engine"))
    parser.add_argument(
        "--int8-mixed-engine",
        type=Path,
        default=Path("models/yolo11s_int8_mixed_b4.engine"),
    )
    parser.add_argument(
        "--reid-pt",
        type=Path,
        default=Path("models/resnet34_veri776_deploy.pt"),
    )
    parser.add_argument("--reid-onnx", type=Path, default=Path("models/resnet34_veri776.onnx"))
    parser.add_argument("--reid-trt", type=Path, default=Path("models/resnet34_veri776_fp16.engine"))
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--skip-visdrone", action="store_true")
    parser.add_argument("--skip-mtmc", action="store_true")
    parser.add_argument("--skip-throughput", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for M4 Edge benchmark and soak harness."""
    args = _build_parser().parse_args(argv)
    log = _make_logger()

    if args.mode == "precision":
        res = run_precision_benchmark(
            visdrone_config=args.visdrone_config,
            mtmc_config=args.mtmc_config,
            synthehicle_scene_dir=args.synthehicle_scene_dir,
            fp32_pt=args.fp32_pt,
            fp16_engine=args.fp16_engine,
            int8_engine=args.int8_engine,
            int8_mixed_engine=args.int8_mixed_engine,
            reid_pt=args.reid_pt,
            reid_onnx=args.reid_onnx,
            reid_trt=args.reid_trt,
            results_dir=args.results_dir,
            out_path=args.out,
            max_frames=args.max_frames,
            skip_visdrone=args.skip_visdrone,
            skip_mtmc=args.skip_mtmc,
            skip_throughput=args.skip_throughput,
            logger=log,
        )
        promoted = bool(res["visdrone_gate"].get("promoted", True))
        if args.strict_gate and not promoted:
            return 2
        return 0

    if args.mode == "pipeline":
        run_pipeline_benchmark(
            synthehicle_scene_dir=args.synthehicle_scene_dir,
            fp32_pt=args.fp32_pt,
            fp16_engine=args.fp16_engine,
            reid_pt=args.reid_pt,
            reid_trt=args.reid_trt,
            results_dir=args.results_dir,
            out_path=args.out,
            max_frames=args.max_frames,
            logger=log,
        )
        return 0

    res = run_soak_benchmark(
        edge_config=args.edge_config,
        duration_sec=args.duration_sec,
        sample_interval_sec=args.sample_interval_sec,
        warmup_sec=args.warmup_sec,
        central_url=args.central_url,
        edge_metrics_url=args.edge_metrics_url,
        nats_url_override=args.nats_url,
        qdrant_url_override=args.qdrant_url,
        rtsp_base_override=args.rtsp_base,
        spawn_streams=not args.no_spawn_streams,
        results_dir=args.results_dir,
        out_path=args.out,
        logger=log,
    )
    if args.strict_gate and not bool(res["summary"].get("passed", False)):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
