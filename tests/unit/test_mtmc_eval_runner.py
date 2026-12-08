"""Unit tests for eval.run_mtmc_eval and MTMC ablation configs."""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from edge.detectors.base import BaseDetector
from tracking.mtmc.gallery import InMemoryVectorGallery
from tracking.reid.embedder import BaseReIDEmbedder
from tracking.types import Detection


class _FakeVehicleDetector(BaseDetector):
    """Deterministic detector returning boxes matching bright rectangles in synthetic frames."""

    def __init__(self, frame_boxes: dict[str, dict[int, list[tuple[float, float, float, float, int]]]]):
        self._frame_boxes = frame_boxes
        self.calls: int = 0
        self._cam_order: list[str] = []
        self._active_cam: str | None = None
        self._cursor: int = 0

    def set_active_camera(self, cam_id: str) -> None:
        self._active_cam = cam_id
        self._cursor = 0

    def cache_metadata(self) -> dict[str, Any]:
        return {
            "detector_class": "_FakeVehicleDetector",
            "version": "1",
        }

    def warmup(self) -> None:
        return None

    def predict_batch(self, images_bgr: Sequence[np.ndarray]) -> list[Detection]:
        self.calls += 1
        out: list[Detection] = []
        for img in images_bgr:
            # Infer boxes directly from colored patches so camera ordering never matters.
            # Red channel -> vehicle 1 (car=2); Blue channel -> vehicle 2 (car=2).
            xyxy_list: list[list[float]] = []
            conf_list: list[float] = []
            cls_list: list[int] = []
            for ch_idx, cls_id in ((2, 2), (0, 2)):
                mask = (img[:, :, ch_idx] > 200) & (img[:, :, 1] < 50)
                ys, xs = np.where(mask)
                if xs.size > 0 and ys.size > 0:
                    x1 = float(xs.min())
                    y1 = float(ys.min())
                    x2 = float(xs.max() + 1)
                    y2 = float(ys.max() + 1)
                    xyxy_list.append([x1, y1, x2, y2])
                    conf_list.append(0.92)
                    cls_list.append(cls_id)
            if xyxy_list:
                out.append(
                    Detection(
                        xyxy=np.asarray(xyxy_list, dtype=np.float32),
                        conf=np.asarray(conf_list, dtype=np.float32),
                        cls_id=np.asarray(cls_list, dtype=np.int32),
                    )
                )
            else:
                out.append(
                    Detection(
                        xyxy=np.zeros((0, 4), dtype=np.float32),
                        conf=np.zeros((0,), dtype=np.float32),
                        cls_id=np.zeros((0,), dtype=np.int32),
                    )
                )
        return out


class _FakeColorReIDEmbedder(BaseReIDEmbedder):
    """Deterministic Re-ID embedder mapping dominant red vs blue crop color to orthogonal unit vectors."""

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim
        self.extract_calls: int = 0
        self.total_crops: int = 0

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def input_size_hw(self) -> tuple[int, int]:
        return (64, 64)

    def warmup(self) -> None:
        return None

    def cache_metadata(self) -> dict[str, Any]:
        return {
            "backend": "fake",
            "embedding_dim": self._dim,
            "reid_model_hash": "fake_color_reid_v1",
            "reid_preprocess_version": "fake_v1",
        }

    def extract_batch(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        self.extract_calls += 1
        self.total_crops += len(crops_bgr)
        if not crops_bgr:
            return np.zeros((0, self._dim), dtype=np.float32)
        embs = np.zeros((len(crops_bgr), self._dim), dtype=np.float32)
        for idx, crop in enumerate(crops_bgr):
            mean_bgr = crop.reshape(-1, 3).mean(axis=0)
            if mean_bgr[2] >= mean_bgr[0]:
                embs[idx, 0] = 1.0
            else:
                embs[idx, 1] = 1.0
        return embs


def _write_synthetic_mp4(
    path: Path,
    *,
    num_frames: int,
    fps: float,
    width: int,
    height: int,
    box_traj: list[tuple[int, int, int, int, int, tuple[int, int, int]]],
) -> None:
    """Write a lossless-ish MP4 with crisp colored boxes for deterministic detection & ReID."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for fid in range(1, num_frames + 1):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            for start_f, end_f, x0, y0, dx, bgr in box_traj:
                if start_f <= fid <= end_f:
                    x1 = x0 + (fid - start_f) * dx
                    cv2.rectangle(frame, (x1, y0), (x1 + 40, y0 + 30), bgr, thickness=-1)
            writer.write(frame)
    finally:
        writer.release()


def _create_synthetic_2cam_scene(root: Path, scene_name: str = "Synth-2Cam") -> Path:
    scene_dir = root / scene_name
    scene_dir.mkdir(parents=True, exist_ok=True)
    width, height = 320, 240
    fps = 10.0
    num_frames = 30

    # Vehicle 1 (GID=1, Red=(0,0,255)): in C01 frames 1..12, in C02 frames 16..28
    # Vehicle 2 (GID=2, Blue=(255,0,0)): in C01 frames 1..12, in C02 frames 16..28
    c01_traj = [
        (1, 12, 20, 40, 6, (0, 0, 255)),
        (1, 12, 20, 140, 6, (255, 0, 0)),
    ]
    c02_traj = [
        (16, 28, 30, 50, 6, (0, 0, 255)),
        (16, 28, 30, 150, 6, (255, 0, 0)),
    ]

    for cam_id, traj in (("C01", c01_traj), ("C02", c02_traj)):
        cam_dir = scene_dir / cam_id
        _write_synthetic_mp4(
            cam_dir / "video.mp4",
            num_frames=num_frames,
            fps=fps,
            width=width,
            height=height,
            box_traj=traj,
        )
        (cam_dir / "seqinfo.ini").write_text(
            "[Sequence]\n"
            f"name={cam_id}\n"
            "imDir=.\n"
            "frameRate=10\n"
            f"seqLength={num_frames}\n"
            f"imWidth={width}\n"
            f"imHeight={height}\n"
            "imExt=.mp4\n",
            encoding="utf-8",
        )

    gt_rows: list[str] = []
    for cam_id, traj in (("C01", c01_traj), ("C02", c02_traj)):
        for gid_idx, (start_f, end_f, x0, y0, dx, _) in enumerate(traj, start=1):
            for fid in range(start_f, end_f + 1):
                x1 = x0 + (fid - start_f) * dx
                gt_rows.append(f"{cam_id},{gid_idx},{fid},{x1},{y0},40,30,10.0,10.0,2")
    (scene_dir / "gt_mtmc.txt").write_text("\n".join(gt_rows) + "\n", encoding="utf-8")

    # Simple identity-like ground plane homography and valid C01 -> C02 transition edge [100, 3000] ms
    topology_data = {
        "cameras": {
            "C01": {
                "homography_3x3": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
                "ground_z0": 0.0,
                "max_world_dist_m": 200.0,
            },
            "C02": {
                "homography_3x3": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
                "ground_z0": 0.0,
                "max_world_dist_m": 200.0,
            },
        },
        "overlap_pairs": [],
        "transition_edges": [
            {
                "from_cam": "C01",
                "to_cam": "C02",
                "t_min_ms": 100,
                "t_max_ms": 3000,
                "mu_ms": 400.0,
                "sigma_ms": 1000.0,
                "distance_m": 10.0,
            }
        ],
    }
    (scene_dir / "topology.yaml").write_text(yaml.safe_dump(topology_data), encoding="utf-8")
    return scene_dir


def _write_mtmc_config(
    cfg_path: Path,
    *,
    exp_id: str,
    prepared_dir: Path,
    cache_dir: Path,
    results_dir: Path,
    gate_enabled: bool,
    pooling_mode: str,
    use_st: bool,
    use_rerank: bool,
    mode: str = "offline_hac",
) -> Path:
    cfg = {
        "experiment_id": exp_id,
        "dataset_name": "synthetic_test",
        "prepared_dir": str(prepared_dir),
        "scenes": ["Synth-2Cam"],
        "cache_dir": str(cache_dir),
        "results_dir": str(results_dir),
        "detector": {
            "model_path": "models/yolo11s.pt",
            "imgsz": 640,
            "conf_floor": 0.10,
            "iou": 0.70,
            "max_det": 500,
            "agnostic_nms": True,
            "device": "cpu",
            "use_half": False,
            "batch_size": 4,
        },
        "tracker": {
            "type": "improved",
            "conf_low": 0.15,
            "track_activation_threshold": 0.55,
            "high_conf_det_threshold": 0.55,
            "minimum_consecutive_frames": 1,
            "frame_rate": 10.0,
            "buffer_seconds": 1.0,
            "cbiou_beta1": 0.50,
            "cbiou_beta2": 0.85,
            "size_ratio_max": 2.5,
            "stage1_iou_threshold": 0.20,
            "stage2_iou_threshold": 0.15,
            "stage3_iou_threshold": 0.20,
            "tentative_iou_threshold": 0.20,
            "use_nsa_kalman": True,
            "nsa_alpha_min": 0.15,
            "nsa_alpha_max": 4.0,
            "coasting_velocity_damping": 0.5,
            "use_cmc": False,
        },
        "reid": {
            "backend": "onnx",
            "model_path": "models/resnet34_veri776.onnx",
            "embedding_dim": 512,
            "input_size_hw": [256, 256],
            "max_batch_size": 32,
        },
        "quality_gate": {
            "enabled": gate_enabled,
            "min_quality": 0.45,
            "min_area_px": 400.0,
            "max_occlusion_iou": 0.45,
            "weights": [0.40, 0.35, 0.25, 0.00],
            "occlusion_high_iou": 0.35,
            "occlusion_clear_iou": 0.15,
            "quality_improve_delta": 0.10,
            "refresh_interval_ms": 2000,
            "max_keyframes_per_track": 8,
        },
        "pooling": {
            "mode": pooling_mode,
            "gamma": 3.0,
            "expected_dim": 512,
            "max_samples": None,
        },
        "st_graph": {
            "use_cross_cam_st": use_st,
            "allow_same_cam_relink": False,
            "same_cam_max_gap_ms": 2000,
            "max_sync_diff_ms": 500,
            "d_max_nominal_m": 2.5,
            "d_max_occluded_m": 4.5,
            "overlap_tolerance_ms": 500,
            "vehicle_group_compatible": True,
            "reject_unconnected_cameras": True,
        },
        "mtmc": {
            "mode": mode,
            "offline": {
                "use_spatio_temporal": use_st,
                "use_reranking": use_rerank,
                "rerank_k1": 10,
                "rerank_k2": 4,
                "rerank_lambda": 0.3,
                "alpha_st": 0.25,
                "tau_cluster": 0.55,
            },
            "online": {
                "tau_online": 0.55,
                "alpha_st": 0.25,
                "top_k": 50,
                "delta_window_ms": 120000,
                "seed_min_gallery_size": 100,
            },
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_run_mtmc_eval_parity_and_reid_skip_ratio_on_synthetic_2cam(tmp_path: Path) -> None:
    from eval.run_mtmc_eval import run_mtmc_evaluation

    prepared_dir = tmp_path / "prepared"
    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    _create_synthetic_2cam_scene(prepared_dir)

    m_base_cfg = _write_mtmc_config(
        tmp_path / "m_base.yaml",
        exp_id="M_Base_test",
        prepared_dir=prepared_dir,
        cache_dir=cache_dir,
        results_dir=results_dir,
        gate_enabled=False,
        pooling_mode="uniform_mean",
        use_st=False,
        use_rerank=False,
    )
    e3_cfg = _write_mtmc_config(
        tmp_path / "e3.yaml",
        exp_id="E3_test",
        prepared_dir=prepared_dir,
        cache_dir=cache_dir,
        results_dir=results_dir,
        gate_enabled=True,
        pooling_mode="quality_weighted",
        use_st=False,
        use_rerank=False,
    )

    det = _FakeVehicleDetector({})
    reid = _FakeColorReIDEmbedder()

    res_mbase = run_mtmc_evaluation(m_base_cfg, detector=det, reid_embedder=reid)
    assert res_mbase["overall"]["reid_skip_ratio"] == pytest.approx(0.0, abs=1e-9)
    assert res_mbase["overall"]["reid_forward_passes"] > 0
    assert res_mbase["overall"]["idf1"] == pytest.approx(1.0, abs=1e-6)
    assert res_mbase["overall"]["bytes_per_cam_per_sec"] > 0.0
    assert Path(res_mbase["result_path"]).is_file()

    crops_after_mbase = reid.total_crops
    det_calls_after_mbase = det.calls
    assert crops_after_mbase == res_mbase["overall"]["reid_forward_passes"]

    # Verify ReIDEmbeddingCache .npz files were written
    npz_files = list((cache_dir / "synthetic_test" / "Synth-2Cam").rglob("*.npz"))
    assert len(npz_files) >= 4  # 2 det + 2 reid

    # E3 must reuse cached detections and cached Re-ID embeddings (0 new embedder/detector calls)
    res_e3 = run_mtmc_evaluation(e3_cfg, detector=det, reid_embedder=reid)
    assert det.calls == det_calls_after_mbase
    assert reid.total_crops == crops_after_mbase
    assert res_e3["reid_cache_hit"] is True
    assert res_e3["det_cache_hit"] is True
    assert res_e3["overall"]["reid_skip_ratio"] >= 0.50
    assert res_e3["overall"]["reid_forward_passes"] < res_mbase["overall"]["reid_forward_passes"]
    assert res_e3["overall"]["idf1"] == pytest.approx(1.0, abs=1e-6)
    assert res_e3["overall"]["bytes_per_cam_per_sec"] < res_mbase["overall"]["bytes_per_cam_per_sec"]

    # Also verify cold E3 -> warm E3 cache population and hit
    cold_cache_dir = tmp_path / "cache_e3_only"
    e3_cold_cfg = _write_mtmc_config(
        tmp_path / "e3_cold.yaml",
        exp_id="E3_cold",
        prepared_dir=prepared_dir,
        cache_dir=cold_cache_dir,
        results_dir=results_dir,
        gate_enabled=True,
        pooling_mode="quality_weighted",
        use_st=False,
        use_rerank=False,
    )
    reid_cold = _FakeColorReIDEmbedder()
    det_cold = _FakeVehicleDetector({})
    res_cold = run_mtmc_evaluation(e3_cold_cfg, detector=det_cold, reid_embedder=reid_cold)
    assert res_cold["reid_cache_hit"] is False
    assert reid_cold.total_crops == res_cold["overall"]["reid_forward_passes"]
    crops_after_cold = reid_cold.total_crops

    res_warm = run_mtmc_evaluation(e3_cold_cfg, detector=det_cold, reid_embedder=reid_cold)
    assert res_warm["reid_cache_hit"] is True
    assert reid_cold.total_crops == crops_after_cold


def test_run_mtmc_eval_online_chronological_heap_and_stratified_latency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eval.run_mtmc_eval import run_mtmc_evaluation
    from tracking.mtmc.online_associator import OnlineMTMCAssociator

    prepared_dir = tmp_path / "prepared"
    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    _create_synthetic_2cam_scene(prepared_dir)

    # Make C02 also have overlapping timestamps with C01 (frames 1..15) so heap interleaves cameras
    c02_overlap_traj = [
        (5, 20, 30, 50, 6, (0, 0, 255)),
        (5, 20, 30, 150, 6, (255, 0, 0)),
    ]
    _write_synthetic_mp4(
        prepared_dir / "Synth-2Cam" / "C02" / "video.mp4",
        num_frames=30,
        fps=10.0,
        width=320,
        height=240,
        box_traj=c02_overlap_traj,
    )

    online_cfg = _write_mtmc_config(
        tmp_path / "e4_online.yaml",
        exp_id="E4_online_test",
        prepared_dir=prepared_dir,
        cache_dir=cache_dir,
        results_dir=results_dir,
        gate_enabled=True,
        pooling_mode="quality_weighted",
        use_st=False,
        use_rerank=False,
        mode="online_sliding_window",
    )

    observed_by_instance: dict[int, tuple[OnlineMTMCAssociator, list[tuple[int, str]]]] = {}
    orig_observe = OnlineMTMCAssociator.observe_tracklet_state
    orig_process = OnlineMTMCAssociator.process_keyframe

    def _spy_observe(self: Any, cam_id: str, local_id: int, cls_id: int, cls_name: str, ts_ms: int, *args: Any, **kwargs: Any) -> None:
        _, events = observed_by_instance.setdefault(id(self), (self, []))
        events.append((int(kwargs.get("received_ms", ts_ms)), cam_id))
        return orig_observe(self, cam_id, local_id, cls_id, cls_name, ts_ms, *args, **kwargs)

    def _spy_process(self: Any, **kwargs: Any) -> str:
        _, events = observed_by_instance.setdefault(id(self), (self, []))
        events.append((int(kwargs["received_ms"]), str(kwargs["cam_id"])))
        return orig_process(self, **kwargs)

    monkeypatch.setattr(OnlineMTMCAssociator, "observe_tracklet_state", _spy_observe)
    monkeypatch.setattr(OnlineMTMCAssociator, "process_keyframe", _spy_process)

    det = _FakeVehicleDetector({})
    reid = _FakeColorReIDEmbedder()
    gallery = InMemoryVectorGallery(embedding_dim=512)

    res = run_mtmc_evaluation(
        online_cfg,
        detector=det,
        reid_embedder=reid,
        gallery_override=gallery,
    )

    assert len(observed_by_instance) >= 1
    for _, events in observed_by_instance.values():
        timestamps = [ts for ts, _ in events]
        assert timestamps == sorted(timestamps), "Online associator must receive non-decreasing ts_ms"
        cams_seq = [cam for _, cam in events]
        switches = sum(1 for a, b in itertools.pairwise(cams_seq) if a != b)
        assert switches >= 2

    lat = res["online_latency_ms"]
    assert set(lat["overall"].keys()) >= {"p50", "p95", "p99", "count"}
    assert set(lat["gallery_ge_100"].keys()) >= {"p50", "p95", "p99", "count"}
    assert lat["overall"]["count"] > 0
    assert lat["gallery_ge_100"]["count"] > 0
    assert lat["overall"]["p50"] <= lat["overall"]["p95"] <= lat["overall"]["p99"]
    assert lat["gallery_ge_100"]["p50"] <= lat["gallery_ge_100"]["p95"] <= lat["gallery_ge_100"]["p99"]
    # Verify persisted JSON matches returned dict
    persisted = json.loads(Path(res["result_path"]).read_text(encoding="utf-8"))
    assert persisted["experiment_id"] == "E4_online_test"


def test_four_synthehicle_yaml_configs_share_identical_detector_and_tracker() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    names = [
        "m_base_synthehicle.yaml",
        "e3_lazy_reid_synthehicle.yaml",
        "e4_st_graph_synthehicle.yaml",
        "e5_rerank_hac_synthehicle.yaml",
    ]
    loaded = [
        yaml.safe_load((repo_root / "configs" / "mtmc" / name).read_text(encoding="utf-8"))
        for name in names
    ]
    base_det = loaded[0]["detector"]
    base_trk = loaded[0]["tracker"]
    for cfg in loaded[1:]:
        assert cfg["detector"] == base_det
        assert cfg["tracker"] == base_trk
        assert cfg["reid"] == loaded[0]["reid"]


def test_replay_online_chronological_preserves_is_occluded_on_keyframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eval.run_mtmc_eval import (
        _CameraPipelineOutput,
        _CommittedKeyframe,
        _replay_online_chronological,
    )
    from tracking.mtmc.online_associator import OnlineAssociatorConfig, OnlineMTMCAssociator
    from tracking.mtmc.pooling import QualityWeightedPooler
    from tracking.mtmc.topology import CameraTopology, SpatioTemporalGraph
    from tracking.types import TrackState

    eye3 = np.eye(3, dtype=float).tolist()
    topology = CameraTopology.from_dict(
        {
            "cameras": {"C01": {"homography_3x3": eye3}},
            "overlap_pairs": [],
            "transition_edges": [],
        }
    )
    st_graph = SpatioTemporalGraph(topology=topology, use_cross_cam_st=False)
    pooler = QualityWeightedPooler(expected_dim=512)
    gallery = InMemoryVectorGallery(embedding_dim=512)

    emb1 = np.zeros(512, dtype=np.float32)
    emb1[0] = 1.0
    emb2 = np.zeros(512, dtype=np.float32)
    emb2[1] = 1.0
    emb3 = np.zeros(512, dtype=np.float32)
    emb3[2] = 1.0

    # Track 1: update has is_occluded=True, keyframe has occlusion_iou=0.05 (<= 0.3) -> must preserve True
    # Track 2: update has is_occluded=False, keyframe has occlusion_iou=0.35 (> 0.3) -> must set True
    # Track 3: update has is_occluded=False, keyframe has occlusion_iou=0.05 (<= 0.3) -> must stay False
    tracks = [
        TrackState(
            local_id=1,
            bbox_xywh=(10.0, 10.0, 40.0, 30.0),
            foot_xy=(30.0, 40.0),
            conf=0.9,
            cls_id=2,
            cls_name="car",
            is_occluded=True,
        ),
        TrackState(
            local_id=2,
            bbox_xywh=(100.0, 10.0, 40.0, 30.0),
            foot_xy=(120.0, 40.0),
            conf=0.9,
            cls_id=2,
            cls_name="car",
            is_occluded=False,
        ),
        TrackState(
            local_id=3,
            bbox_xywh=(200.0, 10.0, 40.0, 30.0),
            foot_xy=(220.0, 40.0),
            conf=0.9,
            cls_id=2,
            cls_name="car",
            is_occluded=False,
        ),
    ]
    kfs = [
        _CommittedKeyframe(
            cam_id="C01",
            local_id=1,
            cls_id=2,
            cls_name="car",
            frame_id=1,
            ts_ms=0,
            trigger_reason="TRACK_BIRTH",
            quality_score=0.85,
            occlusion_iou=0.05,
            world_xy=(30.0, 40.0),
            embedding=emb1,
            is_fallback=False,
        ),
        _CommittedKeyframe(
            cam_id="C01",
            local_id=2,
            cls_id=2,
            cls_name="car",
            frame_id=1,
            ts_ms=0,
            trigger_reason="TRACK_BIRTH",
            quality_score=0.85,
            occlusion_iou=0.35,
            world_xy=(120.0, 40.0),
            embedding=emb2,
            is_fallback=False,
        ),
        _CommittedKeyframe(
            cam_id="C01",
            local_id=3,
            cls_id=2,
            cls_name="car",
            frame_id=1,
            ts_ms=0,
            trigger_reason="TRACK_BIRTH",
            quality_score=0.85,
            occlusion_iou=0.05,
            world_xy=(220.0, 40.0),
            embedding=emb3,
            is_fallback=False,
        ),
    ]
    cam_out = _CameraPipelineOutput(
        cam_id="C01",
        fps=10.0,
        seq_length=1,
        frame_wh=(320, 240),
        det_cache_hit=True,
        reid_cache_hit=True,
        reid_forward_passes=3,
        reid_skipped_boxes=0,
        wire_bytes=0,
        frame_tracks=[(1, 0, tracks, [])],
        flushed_closed=[],
        keyframes=kfs,
        tracklet_summaries=[],
        unembedded_local_ids=[],
    )

    recorded_occ: dict[int, bool] = {}
    orig_process = OnlineMTMCAssociator.process_keyframe

    def _spy_process(self: Any, **kwargs: Any) -> str:
        recorded_occ[int(kwargs["local_id"])] = bool(kwargs["is_occluded"])
        return orig_process(self, **kwargs)

    monkeypatch.setattr(OnlineMTMCAssociator, "process_keyframe", _spy_process)

    _replay_online_chronological(
        cam_outputs={"C01": cam_out},
        topology=topology,
        st_graph=st_graph,
        pooler=pooler,
        gallery=gallery,
        online_cfg=OnlineAssociatorConfig(use_cross_cam_st=False),
        record_ge_100=False,
    )

    assert recorded_occ == {1: True, 2: True, 3: False}
    by_local = {e.local_id: e.is_occluded for e in gallery.entries()}
    assert by_local == {1: True, 2: True, 3: False}


def test_qdrant_gallery_close_and_run_online_scene_cleanup_on_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    import qdrant_client

    from eval.run_mtmc_eval import _CameraPipelineOutput, _run_online_scene
    from tracking.mtmc.gallery import QdrantVectorGallery
    from tracking.mtmc.pooling import QualityWeightedPooler
    from tracking.mtmc.topology import CameraTopology, SpatioTemporalGraph

    # 1. Direct QdrantVectorGallery.close() contract
    injected = MagicMock()
    injected.close = MagicMock()
    gal = QdrantVectorGallery(collection_name="test_close", embedding_dim=512, client=injected)
    assert gal.is_healthy is True
    gal.close()
    assert gal.is_healthy is False
    assert gal._client is None
    injected.close.assert_called_once_with()
    gal.close()
    assert injected.close.call_count == 1

    # 2. _run_online_scene cleanup when (a) health check fails after collection creation,
    #    and (b) _replay_online_chronological raises after collection creation.
    eye3 = np.eye(3, dtype=float).tolist()
    topology = CameraTopology.from_dict(
        {
            "cameras": {"C01": {"homography_3x3": eye3}},
            "overlap_pairs": [],
            "transition_edges": [],
        }
    )
    st_graph = SpatioTemporalGraph(topology=topology, use_cross_cam_st=False)
    pooler = QualityWeightedPooler(expected_dim=512)
    cam_outputs = {
        "C01": _CameraPipelineOutput(
            cam_id="C01",
            fps=10.0,
            seq_length=1,
            frame_wh=(320, 240),
            det_cache_hit=True,
            reid_cache_hit=True,
            reid_forward_passes=0,
            reid_skipped_boxes=0,
            wire_bytes=0,
            frame_tracks=[],
            flushed_closed=[],
            keyframes=[],
            tracklet_summaries=[],
            unembedded_local_ids=[],
        )
    }

    created_cols: list[str] = []
    deleted_cols: list[str] = []
    closed_clients: list[Any] = []
    fail_on_index = True

    class _FakeQdrantClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def collection_exists(self, collection_name: str) -> bool:
            return collection_name in created_cols

        def create_collection(self, *, collection_name: str, **kwargs: Any) -> None:
            created_cols.append(collection_name)

        def create_payload_index(self, *, collection_name: str, **kwargs: Any) -> None:
            if fail_on_index:
                raise RuntimeError("boom during create_payload_index")

        def delete_collection(self, collection_name: str) -> None:
            deleted_cols.append(collection_name)

        def close(self) -> None:
            closed_clients.append(self)

    monkeypatch.setattr(qdrant_client, "QdrantClient", _FakeQdrantClient)
    close_calls: list[str] = []
    orig_gallery_close = QdrantVectorGallery.close

    def _spy_gallery_close(self: QdrantVectorGallery) -> None:
        close_calls.append(self.collection_name)
        orig_gallery_close(self)

    monkeypatch.setattr(QdrantVectorGallery, "close", _spy_gallery_close)

    # Case (a): create_payload_index fails -> is_healthy=False -> RuntimeError, must still cleanup
    with pytest.raises(RuntimeError, match="Failed to connect to live Qdrant"):
        _run_online_scene(
            cam_outputs=cam_outputs,
            topology=topology,
            st_graph=st_graph,
            pooler=pooler,
            online_raw_cfg={"qdrant_url": "http://127.0.0.1:6333", "collection_name": "eval_test"},
            gallery_override=None,
        )
    assert len(created_cols) == 1
    assert deleted_cols == created_cols
    assert close_calls == created_cols
    assert len(closed_clients) >= 2

    # Case (b): healthy Qdrant, but _replay_online_chronological raises -> must still cleanup
    created_cols.clear()
    deleted_cols.clear()
    close_calls.clear()
    closed_clients.clear()
    fail_on_index = False

    def _boom_replay(**kwargs: Any) -> Any:
        raise RuntimeError("boom during online replay")

    monkeypatch.setattr("eval.run_mtmc_eval._replay_online_chronological", _boom_replay)
    with pytest.raises(RuntimeError, match="boom during online replay"):
        _run_online_scene(
            cam_outputs=cam_outputs,
            topology=topology,
            st_graph=st_graph,
            pooler=pooler,
            online_raw_cfg={"qdrant_url": "http://127.0.0.1:6333", "collection_name": "eval_test"},
            gallery_override=None,
        )
    assert len(created_cols) == 1
    assert deleted_cols == created_cols
    assert close_calls == created_cols
    assert len(closed_clients) >= 2


def test_simulate_gate_fails_fast_when_sharpness_weight_nonzero() -> None:
    from eval.run_mtmc_eval import _simulate_gate_with_embeddings
    from tracking.mtmc.topology import CameraTopology
    from tracking.reid.quality_gate import QualityGateConfig

    topology = CameraTopology.from_dict({"cameras": {"C01": {}}, "overlap_pairs": [], "transition_edges": []})
    gate_cfg = QualityGateConfig(weights=(0.3, 0.3, 0.2, 0.2))
    with pytest.raises(ValueError, match="weights\\[3\\]"):
        _simulate_gate_with_embeddings(
            cam_id="C01",
            frame_records=[],
            flushed_closed=[],
            frame_wh=(320, 240),
            gate_cfg=gate_cfg,
            topology=topology,
            available_embeddings={},
            collect_missing_from_gate=True,
        )


def test_replay_online_chronological_preserves_fallback_and_closed_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eval.run_mtmc_eval import (
        _CameraPipelineOutput,
        _CommittedKeyframe,
        _replay_online_chronological,
    )
    from tracking.mtmc.online_associator import OnlineAssociatorConfig, OnlineMTMCAssociator
    from tracking.mtmc.pooling import QualityWeightedPooler
    from tracking.mtmc.topology import CameraTopology, SpatioTemporalGraph
    from tracking.types import ClosedTrackEvent

    eye3 = np.eye(3, dtype=float).tolist()
    topology = CameraTopology.from_dict(
        {
            "cameras": {"C01": {"homography_3x3": eye3}},
            "overlap_pairs": [],
            "transition_edges": [],
        }
    )
    st_graph = SpatioTemporalGraph(topology=topology, use_cross_cam_st=False)
    pooler = QualityWeightedPooler(expected_dim=512)
    gallery = InMemoryVectorGallery(embedding_dim=512)

    emb1 = np.zeros(512, dtype=np.float32)
    emb1[0] = 1.0
    emb2 = np.zeros(512, dtype=np.float32)
    emb2[1] = 1.0

    # local_id=1: fallback captured at ts_ms=100, closed at frame 25 (dispatch ts_ms=2400 > end_ts_ms=400)
    # local_id=2: fallback captured at ts_ms=1900, flushed at seq_length=30 (last_ts_ms=2900 > end_ts_ms=2100)
    kfs = [
        _CommittedKeyframe(
            cam_id="C01",
            local_id=1,
            cls_id=2,
            cls_name="car",
            frame_id=2,
            ts_ms=100,
            trigger_reason="FALLBACK_ON_CLOSE",
            quality_score=0.55,
            occlusion_iou=0.0,
            world_xy=(30.0, 40.0),
            embedding=emb1,
            is_fallback=True,
        ),
        _CommittedKeyframe(
            cam_id="C01",
            local_id=2,
            cls_id=2,
            cls_name="car",
            frame_id=20,
            ts_ms=1900,
            trigger_reason="FALLBACK_ON_CLOSE",
            quality_score=0.60,
            occlusion_iou=0.0,
            world_xy=(50.0, 60.0),
            embedding=emb2,
            is_fallback=True,
        ),
    ]
    cev1 = ClosedTrackEvent(local_id=1, start_ts_ms=0, end_ts_ms=400, total_frames=5)
    cev2 = ClosedTrackEvent(local_id=2, start_ts_ms=1800, end_ts_ms=2100, total_frames=4)
    cam_out = _CameraPipelineOutput(
        cam_id="C01",
        fps=10.0,
        seq_length=30,
        frame_wh=(320, 240),
        det_cache_hit=True,
        reid_cache_hit=True,
        reid_forward_passes=2,
        reid_skipped_boxes=0,
        wire_bytes=0,
        frame_tracks=[(25, 2400, [], [cev1])],
        flushed_closed=[cev2],
        keyframes=kfs,
        tracklet_summaries=[],
        unembedded_local_ids=[],
    )

    kf_calls: dict[int, tuple[int, int | None]] = {}
    closed_calls: dict[int, int | None] = {}
    orig_process = OnlineMTMCAssociator.process_keyframe
    orig_closed = OnlineMTMCAssociator.mark_closed

    def _spy_process(self: Any, **kwargs: Any) -> str:
        kf_calls[int(kwargs["local_id"])] = (int(kwargs["ts_ms"]), kwargs.get("received_ms"))
        return orig_process(self, **kwargs)

    def _spy_closed(self: Any, cam_id: str, local_id: int, *, end_ts_ms: int | None = None) -> None:
        closed_calls[int(local_id)] = end_ts_ms
        return orig_closed(self, cam_id, local_id, end_ts_ms=end_ts_ms)

    monkeypatch.setattr(OnlineMTMCAssociator, "process_keyframe", _spy_process)
    monkeypatch.setattr(OnlineMTMCAssociator, "mark_closed", _spy_closed)

    _replay_online_chronological(
        cam_outputs={"C01": cam_out},
        topology=topology,
        st_graph=st_graph,
        pooler=pooler,
        gallery=gallery,
        online_cfg=OnlineAssociatorConfig(use_cross_cam_st=False),
        record_ge_100=False,
    )

    assert kf_calls == {1: (100, 2400), 2: (1900, 2900)}
    assert closed_calls == {1: 400, 2: 2100}
    by_local = {e.local_id: (e.start_ts_ms, e.end_ts_ms, e.received_ms) for e in gallery.entries()}
    assert by_local == {1: (100, 400, 2400), 2: (1900, 2100, 2900)}
