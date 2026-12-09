"""M6 Rust PyO3 SCT parity (VisDrone2019-MOT-val) & NVDEC+TRT FP16 pipeline benchmark."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.logging import StructuredLogger, get_logger
from edge.detectors.cached_detector import CachedDetector
from eval.bench_edge import (
    _release_cuda_memory,
    _run_pipeline_variant,
    estimate_max_streams_under_budget,
)
from eval.bench_rules import _get_git_sha, _repo_rel_path
from eval.run_sct_eval import (
    _detect_sequence,
    _read_seqinfo,
    _resolve_dataset_and_sequences,
    _resolve_detector,
    _resolve_sequence_cmc,
    _resolve_tracker_fps,
    _validate_tracker_config,
)
from eval.trackeval_shim import import_trackeval
from eval.visdrone_dataset import VisDroneMot2DBox
from tracking.sct.cmc import SparseOpticalFlowCMCCache
from tracking.sct.factory import create_tracker
from tracking.types import ClosedTrackEvent, Detection, TrackState

_DEFAULT_VISDRONE_CONFIG = _REPO_ROOT / "configs" / "trackers" / "e2_cmc_visdrone.yaml"
_DEFAULT_SYNTHEHICLE_DIR = _REPO_ROOT / "data" / "prepared" / "synthehicle" / "Town01-O-day"
_DEFAULT_FP32_PT = _REPO_ROOT / "models" / "yolo11s.pt"
_DEFAULT_FP16_ENGINE = _REPO_ROOT / "models" / "yolo11s_fp16_b4.engine"
_DEFAULT_REID_PT = _REPO_ROOT / "models" / "resnet34_veri776_deploy.pt"
_DEFAULT_REID_TRT = _REPO_ROOT / "models" / "resnet34_veri776_fp16.engine"
_DEFAULT_OUT_JSON = _REPO_ROOT / "eval" / "results" / "M6_rust_sct_bench.json"


def _make_logger() -> StructuredLogger:
    return get_logger("eval.bench_rust_sct")


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _sanitize_json_payload(value: Any) -> Any:
    """Recursively convert non-finite floats to None so json.dumps(..., allow_nan=False) is RFC 8259 valid."""
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_payload(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _compare_frame_outputs(
    py_tracks: Sequence[TrackState],
    rs_tracks: Sequence[TrackState],
) -> tuple[bool, float | None]:
    """Compare active track local_id sets/order and max abs bbox_xywh diff for one frame."""
    py_ids = [tr.local_id for tr in py_tracks]
    rs_ids = [tr.local_id for tr in rs_tracks]
    if py_ids != rs_ids:
        return False, None
    if not py_tracks:
        return True, 0.0
    max_diff = 0.0
    for py_tr, rs_tr in zip(py_tracks, rs_tracks, strict=True):
        if py_tr.cls_id != rs_tr.cls_id or py_tr.is_occluded != rs_tr.is_occluded:
            return False, None
        bbox_diff = float(np.max(np.abs(np.asarray(py_tr.bbox_xywh) - np.asarray(rs_tr.bbox_xywh))))
        foot_diff = float(np.max(np.abs(np.asarray(py_tr.foot_xy) - np.asarray(rs_tr.foot_xy))))
        if not (math.isfinite(bbox_diff) and math.isfinite(foot_diff)):
            return False, None
        max_diff = max(max_diff, bbox_diff, foot_diff)
    return True, max_diff


def _run_tracker_over_sequence(
    *,
    detections: list[Detection],
    timings: list[tuple[int, int]],
    tracker_cfg: dict[str, Any],
    backend: str,
    default_fps: float,
    warps: np.ndarray | None,
    out_txt_path: Path,
) -> tuple[
    list[list[TrackState]],
    list[list[ClosedTrackEvent]],
    list[ClosedTrackEvent],
    float,
]:
    """Run one SCT backend over cached detections and warps, recording pure SCT-only ms."""
    raw_trk = tracker_cfg.get("tracker")
    trk_params = dict(raw_trk) if isinstance(raw_trk, Mapping) else {}
    trk_params["backend"] = backend
    tracker = create_tracker(trk_params, fps=_resolve_tracker_fps(trk_params, default_fps))

    if warps is not None and len(warps) != len(detections):
        raise ValueError(
            f"CMC warp count ({len(warps)}) does not match detections ({len(detections)})"
        )

    per_frame_tracks: list[list[TrackState]] = []
    per_frame_closed: list[list[ClosedTrackEvent]] = []
    lines: list[str] = []
    sct_sec = 0.0

    for idx, (det, (frame_id, ts_ms)) in enumerate(zip(detections, timings, strict=True)):
        t0 = time.perf_counter()
        if warps is not None:
            active_tracks, closed_events = tracker.update(
                det,
                frame_id=frame_id,
                ts_ms=ts_ms,
                warp_matrix=warps[idx],
            )
        else:
            active_tracks, closed_events = tracker.update(det, frame_id=frame_id, ts_ms=ts_ms)
        sct_sec += time.perf_counter() - t0

        per_frame_tracks.append(active_tracks)
        per_frame_closed.append(closed_events)
        for tr in active_tracks:
            x, y, w, h = tr.bbox_xywh
            lines.append(
                f"{frame_id},{tr.local_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{tr.conf:.4f},-1,-1,-1"
            )

    flushed_closed = tracker.flush_closed()
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    out_txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return per_frame_tracks, per_frame_closed, flushed_closed, sct_sec * 1000.0


def _evaluate_trackeval_pair(
    *,
    dataset_path: Path,
    seqs: list[str],
    output_dir: Path,
    py_tracker_name: str,
    rs_tracker_name: str,
) -> dict[str, dict[str, Any]]:
    """Run TrackEval VisDroneMot2DBox simultaneously for Python and Rust MOT outputs."""
    te, _ = import_trackeval()
    eval_dataset = VisDroneMot2DBox(
        {
            "SKIP_SPLIT_FOL": True,
            "GT_FOLDER": str(dataset_path),
            "TRACKERS_FOLDER": str(output_dir),
            "TRACKERS_TO_EVAL": [py_tracker_name, rs_tracker_name],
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
            "PRINT_RESULTS": False,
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
    for name in (py_tracker_name, rs_tracker_name):
        status = output_msg["VisDroneMot2DBox"][name]
        if status != "Success":
            raise RuntimeError(f"TrackEval evaluation failed for {name}: {status}")

    extracted: dict[str, dict[str, Any]] = {}
    for name in (py_tracker_name, rs_tracker_name):
        raw_tracker = output_res["VisDroneMot2DBox"][name]
        comb = raw_tracker["COMBINED_SEQ"]["pedestrian"]
        per_seq = {}
        for seq in seqs:
            blk = raw_tracker[seq]["pedestrian"]
            per_seq[seq] = {
                "HOTA": float(np.mean(blk["HOTA"]["HOTA"])),
                "DetA": float(np.mean(blk["HOTA"]["DetA"])),
                "AssA": float(np.mean(blk["HOTA"]["AssA"])),
                "IDF1": float(blk["Identity"]["IDF1"]),
                "MOTA": float(blk["CLEAR"]["MOTA"]),
                "IDSW": int(blk["CLEAR"]["IDSW"]),
                "Frag": int(blk["CLEAR"]["Frag"]),
            }
        extracted[name] = {
            "COMBINED_SEQ": {
                "HOTA": float(np.mean(comb["HOTA"]["HOTA"])),
                "DetA": float(np.mean(comb["HOTA"]["DetA"])),
                "AssA": float(np.mean(comb["HOTA"]["AssA"])),
                "IDF1": float(comb["Identity"]["IDF1"]),
                "MOTA": float(comb["CLEAR"]["MOTA"]),
                "IDSW": int(comb["CLEAR"]["IDSW"]),
                "Frag": int(comb["CLEAR"]["Frag"]),
            },
            "sequences": per_seq,
        }
    return extracted


def run_visdrone_parity(
    *,
    config_path: Path,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare ImprovedSCTTracker(backend='python') vs backend='rust' on VisDrone2019-MOT-val."""
    cfg_path = config_path if config_path.is_absolute() else _REPO_ROOT / config_path
    tracker_cfg: dict[str, Any] = dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
    if dataset_dir is None and "dataset_config" in tracker_cfg:
        ds_cfg_p = Path(tracker_cfg["dataset_config"])
        if not ds_cfg_p.is_absolute():
            tracker_cfg["dataset_config"] = str(_REPO_ROOT / ds_cfg_p)
    use_cmc, cmc_estimator = _validate_tracker_config(tracker_cfg)
    dataset_path, dataset_cfg, seqs = _resolve_dataset_and_sequences(tracker_cfg, dataset_dir)
    if not dataset_path.is_absolute():
        dataset_path = _REPO_ROOT / dataset_path

    det_cfg = dict(tracker_cfg.get("detector") or {})
    if "model_path" in det_cfg and not Path(str(det_cfg["model_path"])).is_absolute():
        det_cfg["model_path"] = str(_REPO_ROOT / str(det_cfg["model_path"]))
    tracker_cfg["detector"] = det_cfg
    batch_size = max(1, int(det_cfg.get("batch_size", 4)))

    resolved_detector, cache_meta, cache_key = _resolve_detector(tracker_cfg, None)
    dataset_name = str(dataset_cfg.get("dataset_name", dataset_path.name))
    raw_cache_dir = Path(tracker_cfg.get("cache_dir", "eval/cache"))
    cache_root = (raw_cache_dir if raw_cache_dir.is_absolute() else _REPO_ROOT / raw_cache_dir) / dataset_name
    cached_detector = CachedDetector(
        cache_dir=cache_root,
        cache_key=cache_key,
        expected_meta=cache_meta,
    )

    cmc_cache: SparseOpticalFlowCMCCache | None = None
    cmc_meta: dict[str, Any] | None = None
    if use_cmc:
        assert cmc_estimator is not None
        cmc_meta = cmc_estimator.meta_dict(cache_key)
        cmc_cache = SparseOpticalFlowCMCCache(cache_root, expected_meta=cmc_meta)

    warmed_up = False
    total_frames = 0
    matched_frames = 0
    matched_closed_steps = 0
    total_closed_steps = 0
    max_abs_bbox_diff: float | None = 0.0
    python_sct_ms = 0.0
    rust_sct_ms = 0.0
    all_det_cache_hit = True
    all_cmc_cache_hit = bool(use_cmc)
    per_seq_timing: dict[str, dict[str, Any]] = {}

    py_name = "m6_parity_python"
    rs_name = "m6_parity_rust"

    with tempfile.TemporaryDirectory(prefix="m6_visdrone_parity_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        py_out_dir = tmp_dir / py_name
        rs_out_dir = tmp_dir / rs_name

        for seq in seqs:
            seq_dir = dataset_path / seq
            seq_fps, seq_length = _read_seqinfo(seq_dir)

            seq_det_hit = False
            if cached_detector.exists(seq):
                loaded_dets = cached_detector.load_sequence(seq)
                if len(loaded_dets) == seq_length:
                    detections = loaded_dets
                    timings = [
                        (fid, round((fid - 1) * 1000.0 / seq_fps))
                        for fid in range(1, len(detections) + 1)
                    ]
                    seq_det_hit = True

            if not seq_det_hit:
                all_det_cache_hit = False
                if not warmed_up:
                    resolved_detector.warmup()
                    warmed_up = True
                detections, timings, _ = _detect_sequence(
                    seq_dir=seq_dir,
                    cam_id=seq,
                    detector=resolved_detector,
                    batch_size=batch_size,
                )
                cached_detector.save_sequence(seq, detections, cache_meta)

            if use_cmc:
                assert cmc_estimator is not None and cmc_cache is not None and cmc_meta is not None
                warps, seq_cmc_hit, _ = _resolve_sequence_cmc(
                    seq_dir=seq_dir,
                    seq=seq,
                    seq_length=seq_length,
                    detections=detections,
                    timings=timings,
                    cmc_estimator=cmc_estimator,
                    cmc_cache=cmc_cache,
                    cmc_meta=cmc_meta,
                )
                all_cmc_cache_hit = all_cmc_cache_hit and seq_cmc_hit
            else:
                warps = None

            py_tracks, py_closed, py_flushed, py_ms = _run_tracker_over_sequence(
                detections=detections,
                timings=timings,
                tracker_cfg=tracker_cfg,
                backend="python",
                default_fps=seq_fps,
                warps=warps,
                out_txt_path=py_out_dir / f"{seq}.txt",
            )
            rs_tracks, rs_closed, rs_flushed, rs_ms = _run_tracker_over_sequence(
                detections=detections,
                timings=timings,
                tracker_cfg=tracker_cfg,
                backend="rust",
                default_fps=seq_fps,
                warps=warps,
                out_txt_path=rs_out_dir / f"{seq}.txt",
            )

            seq_matched_frames = 0
            seq_max_diff: float | None = 0.0
            seq_matched_closed = 0
            for fr_py, fr_rs, cl_py, cl_rs in zip(
                py_tracks, rs_tracks, py_closed, rs_closed, strict=True
            ):
                ok_fr, fr_diff = _compare_frame_outputs(fr_py, fr_rs)
                if ok_fr and fr_diff is not None and math.isfinite(fr_diff):
                    seq_matched_frames += 1
                    if seq_max_diff is not None:
                        seq_max_diff = max(seq_max_diff, fr_diff)
                else:
                    seq_max_diff = None
                if cl_py == cl_rs:
                    seq_matched_closed += 1

            # Include end-of-sequence flush_closed() in closed_event_match_rate
            total_closed_steps += seq_length + 1
            matched_closed_steps += seq_matched_closed + (1 if py_flushed == rs_flushed else 0)

            total_frames += seq_length
            matched_frames += seq_matched_frames
            if seq_max_diff is None or max_abs_bbox_diff is None:
                max_abs_bbox_diff = None
            else:
                max_abs_bbox_diff = max(max_abs_bbox_diff, seq_max_diff)
            python_sct_ms += py_ms
            rust_sct_ms += rs_ms

            per_seq_timing[seq] = {
                "num_frames": seq_length,
                "exact_id_match_rate": seq_matched_frames / max(seq_length, 1),
                "max_abs_bbox_diff": seq_max_diff,
                "closed_event_match_rate": (
                    seq_matched_closed + (1 if py_flushed == rs_flushed else 0)
                )
                / (seq_length + 1),
                "python_sct_ms": py_ms,
                "rust_sct_ms": rs_ms,
                "python_sct_fps": seq_length / max(py_ms / 1000.0, 1e-9),
                "rust_sct_fps": seq_length / max(rs_ms / 1000.0, 1e-9),
                "speedup": py_ms / max(rs_ms, 1e-9),
            }

        te_metrics = _evaluate_trackeval_pair(
            dataset_path=dataset_path,
            seqs=seqs,
            output_dir=tmp_dir,
            py_tracker_name=py_name,
            rs_tracker_name=rs_name,
        )

    py_comb = te_metrics[py_name]["COMBINED_SEQ"]
    rs_comb = te_metrics[rs_name]["COMBINED_SEQ"]
    py_fps = total_frames / max(python_sct_ms / 1000.0, 1e-9)
    rs_fps = total_frames / max(rust_sct_ms / 1000.0, 1e-9)

    for seq in seqs:
        per_seq_timing[seq]["python_trackeval"] = te_metrics[py_name]["sequences"][seq]
        per_seq_timing[seq]["rust_trackeval"] = te_metrics[rs_name]["sequences"][seq]

    return {
        "config_path": _repo_rel_path(cfg_path, _REPO_ROOT),
        "dataset_dir": _repo_rel_path(dataset_path, _REPO_ROOT),
        "experiment_id": str(tracker_cfg.get("experiment_id", "visdrone_parity")),
        "use_cmc": bool(use_cmc),
        "det_cache_hit": all_det_cache_hit,
        "det_cache_key": cache_key,
        "cmc_cache_hit": all_cmc_cache_hit,
        "cmc_cache_key": cmc_cache.cache_key if cmc_cache is not None else None,
        "total_frames": total_frames,
        "exact_id_match_rate": matched_frames / max(total_frames, 1),
        "max_abs_bbox_diff": max_abs_bbox_diff,
        "closed_event_match_rate": matched_closed_steps / max(total_closed_steps, 1),
        "python_sct_ms": python_sct_ms,
        "rust_sct_ms": rust_sct_ms,
        "python_sct_fps": py_fps,
        "rust_sct_fps": rs_fps,
        "speedup": python_sct_ms / max(rust_sct_ms, 1e-9),
        "python_trackeval": py_comb,
        "rust_trackeval": rs_comb,
        "hota_diff": float(rs_comb["HOTA"] - py_comb["HOTA"]),
        "idf1_diff": float(rs_comb["IDF1"] - py_comb["IDF1"]),
        "idsw_diff": int(rs_comb["IDSW"] - py_comb["IDSW"]),
        "sequences": per_seq_timing,
    }


def run_rust_pipeline_benchmark(
    *,
    synthehicle_scene_dir: Path,
    fp32_pt: Path,
    fp16_engine: Path,
    reid_pt: Path,
    reid_trt: Path,
    max_frames: int | None = None,
    logger: StructuredLogger | None = None,
) -> dict[str, Any]:
    """Run FFmpeg NVDEC + GPU preprocess + TRT FP16 + Rust PyO3 SCT at B=1 and B=4."""
    log = logger if logger is not None else _make_logger()
    scene_dir = (
        synthehicle_scene_dir
        if synthehicle_scene_dir.is_absolute()
        else _REPO_ROOT / synthehicle_scene_dir
    )
    fp32_path = fp32_pt if fp32_pt.is_absolute() else _REPO_ROOT / fp32_pt
    fp16_path = fp16_engine if fp16_engine.is_absolute() else _REPO_ROOT / fp16_engine
    reid_pt_path = reid_pt if reid_pt.is_absolute() else _REPO_ROOT / reid_pt
    reid_trt_path = reid_trt if reid_trt.is_absolute() else _REPO_ROOT / reid_trt

    _release_cuda_memory()
    b1 = _run_pipeline_variant(
        variant="nvdec_gpu_trt_fp16",
        batch_size=1,
        scene_dir=scene_dir,
        fp32_pt=fp32_path,
        fp16_engine=fp16_path,
        reid_pt=reid_pt_path,
        reid_trt=reid_trt_path,
        max_frames=max_frames,
        logger=log,
        tracker_backend="rust",
    )
    b4 = _run_pipeline_variant(
        variant="nvdec_gpu_trt_fp16",
        batch_size=4,
        scene_dir=scene_dir,
        fp32_pt=fp32_path,
        fp16_engine=fp16_path,
        reid_pt=reid_pt_path,
        reid_trt=reid_trt_path,
        max_frames=max_frames,
        logger=log,
        tracker_backend="rust",
    )
    stream_capacity = estimate_max_streams_under_budget(
        b1["total_gpu_used_mb"],
        b4["total_gpu_used_mb"],
    )
    return {
        "scene_dir": _repo_rel_path(scene_dir, _REPO_ROOT),
        "fp16_engine": _repo_rel_path(fp16_path, _REPO_ROOT),
        "reid_trt": _repo_rel_path(reid_trt_path, _REPO_ROOT),
        "tracker_backend": "rust",
        "b1": b1,
        "b4": b4,
        "stream_capacity": stream_capacity,
    }


def evaluate_rust_sct_gates(
    *,
    parity: Mapping[str, Any] | None,
    pipeline: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Enforce strict M6 Rust SCT parity and NVDEC zero-fallback gates."""
    failed_gates: list[str] = []
    if parity is not None:
        exact_id = parity.get("exact_id_match_rate")
        if not _is_finite_number(exact_id) or float(exact_id) != 1.0:
            failed_gates.append("exact_id_match_rate")

        max_diff = parity.get("max_abs_bbox_diff")
        if not _is_finite_number(max_diff) or float(max_diff) < 0.0 or float(max_diff) > 1e-6:
            failed_gates.append("max_abs_bbox_diff")

        closed_match = parity.get("closed_event_match_rate")
        if not _is_finite_number(closed_match) or float(closed_match) != 1.0:
            failed_gates.append("closed_event_match_rate")

        hota_diff = parity.get("hota_diff")
        if not _is_finite_number(hota_diff) or abs(float(hota_diff)) > 1e-12:
            failed_gates.append("hota_diff")

        idf1_diff = parity.get("idf1_diff")
        if not _is_finite_number(idf1_diff) or abs(float(idf1_diff)) > 1e-12:
            failed_gates.append("idf1_diff")

        idsw_diff = parity.get("idsw_diff")
        if not _is_finite_number(idsw_diff) or float(idsw_diff) != 0.0:
            failed_gates.append("idsw_diff")

    if pipeline is not None:
        b1_fb = list(pipeline["b1"].get("nvdec_fallback_cams", []))
        b4_fb = list(pipeline["b4"].get("nvdec_fallback_cams", []))
        if b1_fb:
            failed_gates.append("b1_nvdec_fallback_cams")
        if b4_fb:
            failed_gates.append("b4_nvdec_fallback_cams")

    return {
        "passed": len(failed_gates) == 0,
        "failed_gates": failed_gates,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M6 Rust PyO3 SCT parity (VisDrone) and NVDEC+TRT FP16 pipeline benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=["all", "parity", "pipeline"],
        default="all",
        help="Benchmark mode to run (default: all).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=_DEFAULT_OUT_JSON,
        help="Output JSON path (default: eval/results/M6_rust_sct_bench.json).",
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="Return exit code 2 if any parity or NVDEC zero-fallback gate fails.",
    )
    parser.add_argument(
        "--visdrone-config",
        type=Path,
        default=_DEFAULT_VISDRONE_CONFIG,
        help="VisDrone SCT evaluation config YAML.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional VisDrone prepared dataset directory override.",
    )
    parser.add_argument(
        "--synthehicle-scene-dir",
        type=Path,
        default=_DEFAULT_SYNTHEHICLE_DIR,
        help="Synthehicle scene directory for pipeline benchmark.",
    )
    parser.add_argument("--fp32-pt", type=Path, default=_DEFAULT_FP32_PT)
    parser.add_argument("--fp16-engine", type=Path, default=_DEFAULT_FP16_ENGINE)
    parser.add_argument("--reid-pt", type=Path, default=_DEFAULT_REID_PT)
    parser.add_argument("--reid-trt", type=Path, default=_DEFAULT_REID_TRT)
    parser.add_argument("--max-frames", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for M6 Rust SCT parity and pipeline benchmarks."""
    args = _build_parser().parse_args(argv)
    log = _make_logger()

    parity_res: dict[str, Any] | None = None
    pipeline_res: dict[str, Any] | None = None

    if args.mode in ("all", "parity"):
        parity_res = run_visdrone_parity(
            config_path=args.visdrone_config,
            dataset_dir=args.dataset_dir,
        )
    if args.mode in ("all", "pipeline"):
        pipeline_res = run_rust_pipeline_benchmark(
            synthehicle_scene_dir=args.synthehicle_scene_dir,
            fp32_pt=args.fp32_pt,
            fp16_engine=args.fp16_engine,
            reid_pt=args.reid_pt,
            reid_trt=args.reid_trt,
            max_frames=args.max_frames,
            logger=log,
        )

    gate_res = evaluate_rust_sct_gates(parity=parity_res, pipeline=pipeline_res)

    out_path = args.out_json if args.out_json.is_absolute() else _REPO_ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "benchmark": "M6_rust_sct",
        "mode": args.mode,
        "git_sha": _get_git_sha(_REPO_ROOT),
        "timestamp": datetime.now(UTC).isoformat(),
        "result_path": _repo_rel_path(out_path, _REPO_ROOT),
        "parity": parity_res,
        "pipeline": pipeline_res,
        "strict_gate": gate_res,
    }
    safe_payload = _sanitize_json_payload(payload)
    out_path.write_text(json.dumps(safe_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if parity_res is not None:
        raw_max_diff = parity_res.get("max_abs_bbox_diff")
        max_diff_str = (
            f"{float(raw_max_diff):.3e}" if _is_finite_number(raw_max_diff) else "null"
        )
        print(
            "[M6 Parity] "
            f"frames={parity_res['total_frames']} "
            f"exact_id={parity_res['exact_id_match_rate']:.6f} "
            f"max_bbox_diff={max_diff_str} "
            f"closed_match={parity_res['closed_event_match_rate']:.6f} "
            f"HOTA={parity_res['rust_trackeval']['HOTA']:.6f} "
            f"IDF1={parity_res['rust_trackeval']['IDF1']:.6f} "
            f"IDSW={parity_res['rust_trackeval']['IDSW']} "
            f"py_fps={parity_res['python_sct_fps']:.2f} "
            f"rs_fps={parity_res['rust_sct_fps']:.2f} "
            f"speedup={parity_res['speedup']:.2f}x"
        )
    if pipeline_res is not None:
        b1 = pipeline_res["b1"]
        b4 = pipeline_res["b4"]
        cap = pipeline_res["stream_capacity"]
        print(
            "[M6 Pipeline Rust SCT] "
            f"B1={b1['per_stream_fps']:.2f} FPS ({b1['total_ms']['mean']:.2f} ms, fb={b1['nvdec_fallback_cams']}) "
            f"B4={b4['per_stream_fps']:.2f} FPS/stream ({b4['total_fps']:.2f} total, {b4['total_ms']['mean']:.2f} ms/batch, fb={b4['nvdec_fallback_cams']}) "
            f"max_streams={cap['max_streams']} peak_ram_b4={b4['peak_ram_mb']:.2f} MiB"
        )
    print(f"[M6 Gate] passed={gate_res['passed']} failed={gate_res['failed_gates']} -> {payload['result_path']}")

    if args.strict_gate and not gate_res["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
