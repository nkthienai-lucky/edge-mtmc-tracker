"""Unit tests for VisDrone dataset preparation and the B0 TrackEval evaluation runner."""

from __future__ import annotations

import configparser
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from edge.detectors.base import BaseDetector
from eval.prepare_datasets import (
    download_visdrone_archive,
    extract_visdrone_zip,
    prepare_visdrone_mot,
)
from eval.prepare_datasets import main as prepare_main
from eval.run_sct_eval import main as eval_main
from eval.run_sct_eval import run_sct_eval
from tracking.types import Detection


class _FakeCarDetector(BaseDetector):
    """Deterministic fake detector emitting one valid car and one ignored-region box."""

    def __init__(self) -> None:
        self.warmup_calls = 0
        self.predict_calls = 0

    def warmup(self) -> None:
        self.warmup_calls += 1

    def predict_batch(self, frames: Sequence[np.ndarray]) -> list[Detection]:
        self.predict_calls += 1
        outputs: list[Detection] = []
        for _ in frames:
            outputs.append(
                Detection(
                    xyxy=np.asarray(
                        [
                            [100.0, 100.0, 160.0, 140.0],  # Matches GT car (xywh: 100,100,60,40)
                            [420.0, 220.0, 460.0, 250.0],  # Inside ignored_region (400,200,180,120)
                        ],
                        dtype=np.float32,
                    ),
                    conf=np.asarray([0.92, 0.85], dtype=np.float32),
                    cls_id=np.asarray([2, 2], dtype=np.int32),
                )
            )
        return outputs


def _build_synthetic_raw_visdrone(
    raw_dir: Path,
    seq_name: str = "seq_a",
    num_frames: int = 5,
    width: int = 640,
    height: int = 360,
) -> None:
    seq_dir = raw_dir / "sequences" / seq_name
    ann_dir = raw_dir / "annotations"
    seq_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    blank = np.zeros((height, width, 3), dtype=np.uint8)
    ann_lines: list[str] = []
    for frame_idx in range(1, num_frames + 1):
        img_path = seq_dir / f"{frame_idx:07d}.jpg"
        assert cv2.imwrite(str(img_path), blank)
        # Valid VisDrone car (category=4, score=1, id=1)
        ann_lines.append(f"{frame_idx},1,100,100,60,40,1,4,0,0")
        # Ignored region (category=0, score=0, id=0) covering [400,200,180,120]
        ann_lines.append(f"{frame_idx},0,400,200,180,120,0,0,0,0")

    # Add a VisDrone distractor with id=0 (category=7, tricycle) on frame 1
    ann_lines.append("1,0,20,20,30,30,1,7,0,0")
    (ann_dir / f"{seq_name}.txt").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")


def _write_eval_config(tmp_path: Path) -> Path:
    cfg: dict[str, Any] = {
        "experiment_id": "B0_visdrone_val",
        "dataset_config": "configs/datasets/visdrone_mot_val.yaml",
        "eval_scope": (
            "6 mapped VisDrone classes, class-agnostic MOT, "
            "IoA>0.5 ignored_regions + distractor masked"
        ),
        "detector": {
            "model_path": "models/yolo11s.pt",
            "imgsz": 640,
            "conf_floor": 0.10,
            "iou": 0.70,
            "max_det": 500,
            "agnostic_nms": True,
            "device": "cpu",
            "use_half": False,
            "batch_size": 2,
        },
        "tracker": {
            "conf_low": 0.15,
            "track_activation_threshold": 0.55,
            "high_conf_det_threshold": 0.55,
            "minimum_iou_threshold": 0.20,
            "lost_track_buffer": 60,
            "frame_rate": 30.0,
            "minimum_consecutive_frames": 3,
        },
        "cache_dir": str(tmp_path / "eval" / "cache"),
        "output_dir": str(tmp_path / "eval" / "tmp"),
        "results_dir": str(tmp_path / "eval" / "results"),
    }
    cfg_path = tmp_path / "b0_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_prepare_visdrone_mot_writes_exact_seqinfo_and_converted_gt(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "prepared"
    _build_synthetic_raw_visdrone(raw_dir, seq_name="seq_a", num_frames=5, width=640, height=360)

    prepared_dirs = prepare_visdrone_mot(raw_dir, out_dir)
    assert len(prepared_dirs) == 1
    seq_out = out_dir / "seq_a"
    assert prepared_dirs[0] == seq_out

    ini = configparser.ConfigParser()
    ini.read(seq_out / "seqinfo.ini", encoding="utf-8")
    assert ini["Sequence"]["name"] == "seq_a"
    assert ini["Sequence"]["imDir"] == "img1"
    assert ini["Sequence"]["frameRate"] == "30"
    assert ini["Sequence"]["seqLength"] == "5"
    assert ini["Sequence"]["imWidth"] == "640"
    assert ini["Sequence"]["imHeight"] == "360"
    assert ini["Sequence"]["imExt"] == ".jpg"

    imgs = sorted((seq_out / "img1").glob("*.jpg"))
    assert [p.name for p in imgs] == [f"{i:07d}.jpg" for i in range(1, 6)]

    gt_lines = (seq_out / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
    assert "1,1,100,100,60,40,1,1,1" in gt_lines
    assert "1,-1,400,200,180,120,0,13,1" in gt_lines
    assert any(line.endswith(",0,8,1") and not line.startswith("1,0,") for line in gt_lines)


def test_extract_visdrone_zip_resolves_nested_root(tmp_path: Path) -> None:
    raw_dir = tmp_path / "src_bundle" / "VisDrone2019-MOT-val"
    _build_synthetic_raw_visdrone(raw_dir, seq_name="seq_a", num_frames=3, width=320, height=240)

    zip_path = tmp_path / "VisDrone2019-MOT-val.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for file_path in sorted(raw_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(tmp_path / "src_bundle")
                zf.write(file_path, arcname=arcname)

    resolved = extract_visdrone_zip(zip_path, tmp_path / "extracted")
    assert (resolved / "sequences" / "seq_a").is_dir()
    assert (resolved / "annotations" / "seq_a.txt").is_file()


def test_run_sct_eval_caches_detections_and_writes_result_json(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    _build_synthetic_raw_visdrone(raw_dir, seq_name="seq_a", num_frames=5, width=640, height=360)
    prepare_visdrone_mot(raw_dir, prepared_dir)

    cfg_path = _write_eval_config(tmp_path)
    detector = _FakeCarDetector()

    first_res = run_sct_eval(cfg_path, detector=detector, dataset_dir=prepared_dir)
    assert detector.warmup_calls == 1
    assert detector.predict_calls == 3  # 5 frames with batch_size=2 -> 3 batches
    assert first_res["cache_hit"] is False
    assert first_res["detector_ms"] >= 0.0
    assert first_res["tracker_ms"] >= 0.0

    npz_files = list((tmp_path / "eval" / "cache").rglob("seq_a.npz"))
    assert len(npz_files) == 1
    with np.load(npz_files[0], allow_pickle=False) as archive:
        assert "offsets" in archive
        assert "xyxy" in archive

    result_files = list((tmp_path / "eval" / "results").glob("B0_visdrone_val_*.json"))
    assert len(result_files) == 1
    saved = json.loads(result_files[0].read_text(encoding="utf-8"))
    for key in ("git_sha", "config_hash", "timestamp", "eval_scope", "cache_hit", "COMBINED_SEQ"):
        assert key in saved

    combined = saved["COMBINED_SEQ"]
    for metric_key in ("HOTA", "IDF1", "MOTA", "IDSW", "Frag", "effective_fps"):
        assert metric_key in combined
    assert combined["HOTA"] > 0.0
    assert combined["IDF1"] > 0.0
    assert combined["IDSW"] == 0
    assert combined["effective_fps"] > 0.0
    assert "seq_a" in saved["sequences"]

    # Second run must reuse the .npz cache without calling warmup or predict_batch again.
    second_res = run_sct_eval(cfg_path, detector=detector, dataset_dir=prepared_dir)
    assert detector.warmup_calls == 1
    assert detector.predict_calls == 3
    assert second_res["cache_hit"] is True
    assert second_res["COMBINED_SEQ"]["HOTA"] == pytest.approx(first_res["COMBINED_SEQ"]["HOTA"])
    assert second_res["COMBINED_SEQ"]["IDF1"] == pytest.approx(first_res["COMBINED_SEQ"]["IDF1"])


def test_default_dataset_and_b0_tracker_configs_have_exact_values() -> None:
    dataset_cfg = yaml.safe_load(
        Path("configs/datasets/visdrone_mot_val.yaml").read_text(encoding="utf-8")
    )
    assert dataset_cfg["prepared_dir"] == "data/prepared/visdrone_mot/val"
    assert dataset_cfg["sequences"] == [
        "uav0000086_00000_v",
        "uav0000117_02622_v",
        "uav0000137_00458_v",
        "uav0000182_00000_v",
        "uav0000268_05773_v",
        "uav0000305_00000_v",
        "uav0000339_00001_v",
    ]

    tracker_cfg = yaml.safe_load(
        Path("configs/trackers/b0_bytetrack_visdrone.yaml").read_text(encoding="utf-8")
    )
    assert tracker_cfg["experiment_id"] == "B0_visdrone_val"
    assert tracker_cfg["dataset_config"] == "configs/datasets/visdrone_mot_val.yaml"
    assert tracker_cfg["detector"]["conf_floor"] == pytest.approx(0.10)
    assert tracker_cfg["detector"]["imgsz"] == 640
    assert tracker_cfg["detector"]["iou"] == pytest.approx(0.70)
    assert tracker_cfg["detector"]["max_det"] == 500
    assert tracker_cfg["detector"]["agnostic_nms"] is True
    assert tracker_cfg["tracker"]["conf_low"] == pytest.approx(0.15)
    assert tracker_cfg["tracker"]["track_activation_threshold"] == pytest.approx(0.55)
    assert tracker_cfg["tracker"]["high_conf_det_threshold"] == pytest.approx(0.55)
    assert tracker_cfg["tracker"]["minimum_iou_threshold"] == pytest.approx(0.20)
    assert tracker_cfg["tracker"]["lost_track_buffer"] == 60
    assert tracker_cfg["tracker"]["frame_rate"] == pytest.approx(30.0)
    assert tracker_cfg["tracker"]["minimum_consecutive_frames"] == 3


def test_prepare_and_eval_cli_entrypoints_work_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    _build_synthetic_raw_visdrone(raw_dir, seq_name="seq_a", num_frames=5, width=480, height=270)

    ds_cfg_path = tmp_path / "ds.yaml"
    ds_cfg_path.write_text(
        yaml.safe_dump(
            {
                "dataset_name": "synth_visdrone",
                "frame_rate": 30,
                "prepared_dir": str(prepared_dir),
                "sequences": ["seq_a"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    assert (
        prepare_main(
            ["--config", str(ds_cfg_path), "--source-dir", str(raw_dir), "--out-dir", str(prepared_dir)]
        )
        == 0
    )
    assert (prepared_dir / "seq_a" / "seqinfo.ini").is_file()

    fake_detector = _FakeCarDetector()
    captured_kwargs: dict[str, Any] = {}

    def _fake_ultralytics_factory(**kwargs: Any) -> _FakeCarDetector:
        captured_kwargs.update(kwargs)
        return fake_detector

    monkeypatch.setattr("eval.run_sct_eval.UltralyticsDetector", _fake_ultralytics_factory)
    cfg_path = _write_eval_config(tmp_path)
    assert eval_main(["--config", str(cfg_path), "--dataset-dir", str(prepared_dir)]) == 0
    assert captured_kwargs["conf_floor"] == pytest.approx(0.10)
    assert captured_kwargs["max_det"] == 500
    assert captured_kwargs["agnostic_nms"] is True
    assert fake_detector.warmup_calls == 1
    assert len(list((tmp_path / "eval" / "results").glob("B0_visdrone_val_*.json"))) == 1


def test_prepare_visdrone_numeric_sort_reprep_cleanup_zipslip_and_atomic_download(
    tmp_path: Path,
) -> None:
    # 1. Numeric unpadded frame sorting (1.jpg..10.jpg) + stale frame cleanup on re-prep
    raw_dir = tmp_path / "raw"
    seq_dir = raw_dir / "sequences" / "seq_num"
    ann_dir = raw_dir / "annotations"
    seq_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    blank = np.zeros((32, 48, 3), dtype=np.uint8)
    for idx in range(1, 11):
        assert cv2.imwrite(str(seq_dir / f"{idx}.jpg"), blank)
    (ann_dir / "seq_num.txt").write_text("1,1,10,10,10,10,1,4,0,0\n", encoding="utf-8")

    prepared_dir = tmp_path / "prepared"
    stale_img = prepared_dir / "seq_num" / "img1" / "9999999.jpg"
    stale_img.parent.mkdir(parents=True)
    stale_img.write_bytes(b"stale")

    prepare_visdrone_mot(raw_dir, prepared_dir)
    assert not stale_img.exists()
    assert len(list((prepared_dir / "seq_num" / "img1").glob("*.jpg"))) == 10

    # 2. ZipSlip protection
    bad_zip = tmp_path / "zipslip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../evil.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe zip member"):
        extract_visdrone_zip(bad_zip, tmp_path / "extract_target")
    assert not (tmp_path / "evil.txt").exists()

    # 3. Download fallback error message when both gdrive_id and hf_mirror_url are unset
    dest_zip = tmp_path / "downloads" / "VisDrone2019-MOT-val.zip"
    with pytest.raises(RuntimeError, match="No gdrive_id or hf_mirror_url configured"):
        download_visdrone_archive(dest_zip, gdrive_id=None, hf_mirror_url=None)
    assert not dest_zip.exists()

    # 4. Atomic .zip.part download: non-zip response cleans .part and never creates dest_zip;
    # valid zip moves atomically from .part -> dest_zip
    import gdown

    orig_download = gdown.download
    seen_outputs: list[str] = []

    def fake_bad_gdown(*, id: str, output: str, quiet: bool) -> str:
        seen_outputs.append(output)
        Path(output).write_bytes(b"not-a-zip")
        return output

    gdown.download = fake_bad_gdown
    try:
        with pytest.raises(RuntimeError, match="non-zip"):
            download_visdrone_archive(dest_zip, gdrive_id="fake-id", hf_mirror_url=None)
    finally:
        gdown.download = orig_download
    assert seen_outputs == [f"{dest_zip}.part"]
    assert not Path(f"{dest_zip}.part").exists()
    assert not dest_zip.exists()

    def fake_good_gdown(*, id: str, output: str, quiet: bool) -> str:
        with zipfile.ZipFile(output, "w") as zf:
            zf.writestr("ok.txt", "ok")
        return output

    gdown.download = fake_good_gdown
    try:
        out = download_visdrone_archive(dest_zip, gdrive_id="fake-id", hf_mirror_url=None)
    finally:
        gdown.download = orig_download
    assert out == dest_zip
    assert dest_zip.is_file() and zipfile.is_zipfile(dest_zip)
    assert not Path(f"{dest_zip}.part").exists()


def test_run_sct_eval_validates_config_seqinfo_cache_len_tracker_fps_and_unhashed_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    _build_synthetic_raw_visdrone(raw_dir, seq_name="seq_a", num_frames=5, width=640, height=360)
    prepare_visdrone_mot(raw_dir, prepared_dir)

    # 1. Missing dataset_config raises FileNotFoundError immediately
    bad_cfg_path = _write_eval_config(tmp_path)
    bad_cfg = yaml.safe_load(bad_cfg_path.read_text(encoding="utf-8"))
    bad_cfg["dataset_config"] = str(tmp_path / "does_not_exist.yaml")
    bad_cfg_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="dataset_config"):
        run_sct_eval(bad_cfg_path, detector=_FakeCarDetector(), dataset_dir=prepared_dir)

    # 2. Invalid seq_fps <= 0 raises ValueError
    cfg_path = _write_eval_config(tmp_path)
    seqinfo_path = prepared_dir / "seq_a" / "seqinfo.ini"
    orig_seqinfo = seqinfo_path.read_text(encoding="utf-8")
    seqinfo_path.write_text(orig_seqinfo.replace("frameRate=30", "frameRate=0"), encoding="utf-8")
    with pytest.raises(ValueError, match="frameRate"):
        run_sct_eval(cfg_path, detector=_FakeCarDetector(), dataset_dir=prepared_dir)
    seqinfo_path.write_text(orig_seqinfo, encoding="utf-8")

    # 3. tracker_fps emitted + cache length mismatch triggers re-detect
    det = _FakeCarDetector()
    res1 = run_sct_eval(cfg_path, detector=det, dataset_dir=prepared_dir)
    assert "tracker_fps" in res1["COMBINED_SEQ"]
    assert res1["COMBINED_SEQ"]["tracker_fps"] > 0.0
    assert "tracker_fps" in res1["sequences"]["seq_a"]

    # Corrupt cache with wrong frame count (2 frames instead of 5) -> treated as miss & re-detected!
    npz_file = next((tmp_path / "eval" / "cache").rglob("seq_a.npz"))
    with np.load(npz_file, allow_pickle=False) as arc:
        np.savez(
            npz_file,
            offsets=np.array([0, 0, 0], dtype=np.int64),
            xyxy=np.zeros((0, 4), np.float32),
            conf=np.zeros((0,), np.float32),
            cls_id=np.zeros((0,), np.int32),
            meta_json=arc["meta_json"],
        )
    res2 = run_sct_eval(cfg_path, detector=det, dataset_dir=prepared_dir)
    assert res2["cache_hit"] is False
    assert det.predict_calls == 6  # re-ran 3 batches!

    # 4. Unhashed weights file materialized during warmup() refreshes cache_key
    from edge.detectors.ultralytics_detector import UltralyticsDetector

    weights_path = tmp_path / "lazy_yolo.pt"
    cfg_unhashed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_unhashed["detector"]["model_path"] = str(weights_path)
    cfg_unhashed["cache_dir"] = str(tmp_path / "eval_unhashed" / "cache")
    cfg_unhashed_path = tmp_path / "b0_unhashed.yaml"
    cfg_unhashed_path.write_text(yaml.safe_dump(cfg_unhashed, sort_keys=False), encoding="utf-8")

    class FakeMaterializingYOLO:
        def __init__(self, model_path: str) -> None:
            Path(model_path).write_bytes(b"downloaded-weights-content")

        def predict(self, source: list[np.ndarray], **kwargs: object) -> list[Any]:
            return [type("R", (), {"boxes": None})() for _ in source]

    monkeypatch.setattr("edge.detectors.ultralytics_detector.YOLO", FakeMaterializingYOLO)
    pre_key = UltralyticsDetector(
        model_path=weights_path, device="cpu", use_half=False
    ).cache_key()
    res3 = run_sct_eval(cfg_unhashed_path, detector=None, dataset_dir=prepared_dir)
    post_key = UltralyticsDetector(
        model_path=weights_path, device="cpu", use_half=False
    ).cache_key()
    assert pre_key != post_key
    assert res3["cache_key"] == post_key
    assert (Path(cfg_unhashed["cache_dir"]) / "visdrone_mot_val" / post_key / "seq_a.npz").is_file()


def test_m2_configs_share_exact_b0_detector_block_and_valid_schema() -> None:
    from edge.detectors.cached_detector import compute_cache_key
    from edge.detectors.ultralytics_detector import UltralyticsDetector
    from tracking.sct.bytetrack_adapter import VanillaByteTrackAdapter
    from tracking.sct.cmc import CMCConfig
    from tracking.sct.factory import create_tracker
    from tracking.sct.improved_tracker import ImprovedSCTTracker

    b0_cfg = yaml.safe_load(
        Path("configs/trackers/b0_bytetrack_visdrone.yaml").read_text(encoding="utf-8")
    )
    b0_det_block = b0_cfg["detector"]
    b0_det_kwargs = {k: v for k, v in b0_det_block.items() if k != "batch_size"}
    b0_det_key = UltralyticsDetector(**b0_det_kwargs).cache_key()

    b0_tracker = create_tracker(b0_cfg["tracker"], fps=30.0)
    assert isinstance(b0_tracker, VanillaByteTrackAdapter)
    assert b0_tracker.requires_frame_bgr is False

    expected_specs: dict[str, dict[str, Any]] = {
        "configs/trackers/e1_cbiou_visdrone.yaml": {
            "experiment_id": "E1_visdrone_val",
            "use_nsa_kalman": False,
            "coasting_velocity_damping": 1.0,
            "use_cmc": False,
        },
        "configs/trackers/e2_nsa_kalman_visdrone.yaml": {
            "experiment_id": "E2_visdrone_val",
            "use_nsa_kalman": True,
            "nsa_alpha_min": 0.15,
            "nsa_alpha_max": 4.0,
            "coasting_velocity_damping": 0.5,
            "use_cmc": False,
        },
        "configs/trackers/e2_cmc_visdrone.yaml": {
            "experiment_id": "E2_cmc_visdrone_val",
            "use_nsa_kalman": True,
            "nsa_alpha_min": 0.15,
            "nsa_alpha_max": 4.0,
            "coasting_velocity_damping": 0.5,
            "use_cmc": True,
        },
    }

    for path_str, expected in expected_specs.items():
        cfg_path = Path(path_str)
        assert cfg_path.is_file(), f"Missing M2 tracker config: {cfg_path}"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

        assert cfg["experiment_id"] == expected["experiment_id"]
        assert cfg["dataset_config"] == b0_cfg["dataset_config"]
        assert cfg["eval_scope"] == b0_cfg["eval_scope"]
        assert cfg["cache_dir"] == b0_cfg["cache_dir"]
        assert cfg["output_dir"] == b0_cfg["output_dir"]
        assert cfg["results_dir"] == b0_cfg["results_dir"]

        # Verbatim detector block parity & identical detector cache key.
        assert cfg["detector"] == b0_det_block
        assert compute_cache_key(cfg["detector"]) == compute_cache_key(b0_det_block)
        det_kwargs = {k: v for k, v in cfg["detector"].items() if k != "batch_size"}
        assert UltralyticsDetector(**det_kwargs).cache_key() == b0_det_key

        assert "cmc" not in cfg  # CMC config must live under tracker.cmc, never top-level.
        trk = cfg["tracker"]
        assert trk["type"] == "improved"
        assert trk["cbiou_beta1"] == pytest.approx(0.50)
        assert trk["cbiou_beta2"] == pytest.approx(0.85)
        assert trk["size_ratio_max"] == pytest.approx(2.5)
        assert trk["buffer_seconds"] == pytest.approx(2.0)
        assert trk["conf_low"] == pytest.approx(0.15)
        assert trk["track_activation_threshold"] == pytest.approx(0.55)
        assert trk["high_conf_det_threshold"] == pytest.approx(0.55)
        assert trk["stage1_iou_threshold"] == pytest.approx(0.20)
        assert trk["stage2_iou_threshold"] == pytest.approx(0.15)
        assert trk["stage3_iou_threshold"] == pytest.approx(0.20)
        assert trk["tentative_iou_threshold"] == pytest.approx(0.20)
        assert trk["minimum_consecutive_frames"] == 3
        assert trk["use_nsa_kalman"] is expected["use_nsa_kalman"]
        assert trk["coasting_velocity_damping"] == pytest.approx(
            expected["coasting_velocity_damping"]
        )
        assert trk["use_cmc"] is expected["use_cmc"]

        if "nsa_alpha_min" in expected:
            assert trk["nsa_alpha_min"] == pytest.approx(expected["nsa_alpha_min"])
            assert trk["nsa_alpha_max"] == pytest.approx(expected["nsa_alpha_max"])

        if expected["use_cmc"]:
            assert isinstance(trk.get("cmc"), dict)
            assert trk["cmc"] == {
                "downscale": 2,
                "max_corners": 100,
                "quality_level": 0.01,
                "min_distance": 10,
                "block_size": 3,
                "mask_margin_px": 8,
                "mask_conf_threshold": 0.15,
                "min_features": 10,
                "min_inliers": 8,
                "ransac_reproj_threshold": 3.0,
                "min_scale": 0.85,
                "max_scale": 1.15,
                "max_translation_ratio": 0.15,
                "max_gap_ms": 1000,
            }
            assert CMCConfig(**trk["cmc"]).downscale == 2

        tracker_inst = create_tracker(trk, fps=30.0)
        assert isinstance(tracker_inst, ImprovedSCTTracker)
        assert tracker_inst.requires_frame_bgr is expected["use_cmc"]
        assert tracker_inst.lost_track_buffer == 60


def _build_textured_shifting_sequence(
    raw_dir: Path,
    seq_name: str,
    *,
    num_frames: int = 6,
    width: int = 320,
    height: int = 240,
    shift_x: int = 6,
    shift_y: int = -3,
    seed: int = 42,
) -> None:
    """Create a VisDrone-format sequence with shifting textured background and a moving car."""
    seq_dir = raw_dir / "sequences" / seq_name
    ann_dir = raw_dir / "annotations"
    seq_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    pad = 80
    canvas = rng.integers(30, 220, size=(height + 2 * pad, width + 2 * pad, 3), dtype=np.uint8)
    for y in range(20, canvas.shape[0] - 20, 24):
        for x in range(20, canvas.shape[1] - 20, 24):
            cv2.rectangle(canvas, (x, y), (x + 6, y + 6), (255, 255, 255), -1)
            cv2.circle(canvas, (x + 12, y + 12), 3, (15, 15, 15), -1)

    ann_lines: list[str] = []
    for frame_idx in range(1, num_frames + 1):
        ox = pad - (frame_idx - 1) * shift_x
        oy = pad - (frame_idx - 1) * shift_y
        frame = canvas[oy : oy + height, ox : ox + width].copy()
        # Draw a tracked foreground vehicle at constant image coordinates (camera pans with it).
        cv2.rectangle(frame, (100, 90), (160, 130), (20, 20, 200), -1)
        assert cv2.imwrite(str(seq_dir / f"{frame_idx:07d}.jpg"), frame)
        ann_lines.append(f"{frame_idx},1,100,90,60,40,1,4,0,0")

    (ann_dir / f"{seq_name}.txt").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")


def test_run_sct_eval_cmc_timing_cache_and_sequence_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import eval.run_sct_eval as eval_runner
    from edge.ingest import ImageSequenceSource
    from tracking.sct.cmc import SparseOpticalFlowCMC
    from tracking.sct.improved_tracker import ImprovedSCTTracker

    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    _build_textured_shifting_sequence(raw_dir, "seq_a", num_frames=6, shift_x=6, shift_y=-3, seed=7)
    _build_textured_shifting_sequence(raw_dir, "seq_b", num_frames=6, shift_x=-5, shift_y=4, seed=19)
    prepare_visdrone_mot(raw_dir, prepared_dir)

    ds_cfg_path = tmp_path / "synth_ds.yaml"
    ds_cfg_path.write_text(
        yaml.safe_dump(
            {
                "dataset_name": "synth_cmc_val",
                "frame_rate": 30,
                "prepared_dir": str(prepared_dir),
                "sequences": ["seq_a", "seq_b"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    class _UnhashedRefreshDetector(BaseDetector):
        def __init__(self) -> None:
            self._hash = "unhashed"
            self.warmup_calls = 0

        def cache_metadata(self) -> dict[str, Any]:
            return {
                "model_name": "synth.pt",
                "weights_sha256_prefix": self._hash,
                "class_map_version": 1,
            }

        def warmup(self) -> None:
            self.warmup_calls += 1
            self._hash = "hashed9876543210"

        def predict_batch(self, frames: Sequence[np.ndarray]) -> list[Detection]:
            return [
                Detection(
                    xyxy=np.asarray([[100.0, 90.0, 160.0, 130.0]], dtype=np.float32),
                    conf=np.asarray([0.90], dtype=np.float32),
                    cls_id=np.asarray([2], dtype=np.int32),
                )
                for _ in frames
            ]

    cmc_params = {
        "downscale": 1,
        "max_corners": 100,
        "quality_level": 0.01,
        "min_distance": 10.0,
        "block_size": 3,
        "mask_margin_px": 4,
        "mask_conf_threshold": 0.15,
        "min_features": 6,
        "min_inliers": 4,
        "ransac_reproj_threshold": 3.0,
        "min_scale": 0.85,
        "max_scale": 1.15,
        "max_translation_ratio": 0.15,
        "max_gap_ms": 1000,
    }
    cache_dir = tmp_path / "eval" / "cache"
    cmc_cfg = {
        "experiment_id": "E2_cmc_synth",
        "dataset_config": str(ds_cfg_path),
        "detector": {"batch_size": 3},
        "tracker": {
            "type": "improved",
            "conf_low": 0.15,
            "track_activation_threshold": 0.55,
            "high_conf_det_threshold": 0.55,
            "minimum_consecutive_frames": 3,
            "buffer_seconds": 2.0,
            "cbiou_beta1": 0.50,
            "cbiou_beta2": 0.85,
            "size_ratio_max": 2.5,
            "stage1_iou_threshold": 0.20,
            "stage2_iou_threshold": 0.15,
            "stage3_iou_threshold": 0.20,
            "tentative_iou_threshold": 0.20,
            "use_nsa_kalman": True,
            "coasting_velocity_damping": 0.5,
            "use_cmc": True,
            "cmc": cmc_params,
        },
        "cache_dir": str(cache_dir),
        "output_dir": str(tmp_path / "eval" / "tmp"),
        "results_dir": str(tmp_path / "eval" / "results"),
    }
    cmc_cfg_path = tmp_path / "e2_cmc_synth.yaml"
    cmc_cfg_path.write_text(yaml.safe_dump(cmc_cfg, sort_keys=False), encoding="utf-8")

    # Instrument fake clock offset inside ImageSequenceSource.read() to ensure JPEG I/O is excluded.
    import time as real_time

    clock_offset_sec = 0.0

    class _OffsetClock:
        @staticmethod
        def perf_counter() -> float:
            return real_time.perf_counter() + clock_offset_sec

    orig_read = ImageSequenceSource.read

    def _slow_io_read(self: ImageSequenceSource) -> Any:
        nonlocal clock_offset_sec
        pkt = orig_read(self)
        clock_offset_sec += 5.0
        return pkt

    reset_calls: list[int] = []
    estimate_calls: list[tuple[int | None, str | None]] = []
    update_kwargs_seen: list[tuple[bool, bool]] = []

    orig_cmc_reset = SparseOpticalFlowCMC.reset
    orig_cmc_estimate = SparseOpticalFlowCMC.estimate
    orig_tracker_update = ImprovedSCTTracker.update

    def _spy_reset(self: SparseOpticalFlowCMC) -> None:
        reset_calls.append(1)
        orig_cmc_reset(self)

    def _spy_estimate(
        self: SparseOpticalFlowCMC,
        frame_bgr: np.ndarray,
        dets_xyxy: np.ndarray | None = None,
        *,
        frame_id: int | None = None,
        ts_ms: int | None = None,
    ) -> np.ndarray:
        warp = orig_cmc_estimate(self, frame_bgr, dets_xyxy, frame_id=frame_id, ts_ms=ts_ms)
        estimate_calls.append((frame_id, self.last_fallback_reason))
        return warp

    def _spy_update(
        self: ImprovedSCTTracker,
        detections: Detection,
        frame_id: int,
        ts_ms: int,
        *,
        frame_bgr: np.ndarray | None = None,
        warp_matrix: np.ndarray | None = None,
    ) -> Any:
        update_kwargs_seen.append((warp_matrix is not None, frame_bgr is None))
        return orig_tracker_update(
            self,
            detections,
            frame_id,
            ts_ms,
            frame_bgr=frame_bgr,
            warp_matrix=warp_matrix,
        )

    monkeypatch.setattr(eval_runner, "time", _OffsetClock)
    monkeypatch.setattr(ImageSequenceSource, "read", _slow_io_read)
    monkeypatch.setattr(SparseOpticalFlowCMC, "reset", _spy_reset)
    monkeypatch.setattr(SparseOpticalFlowCMC, "estimate", _spy_estimate)
    monkeypatch.setattr(ImprovedSCTTracker, "update", _spy_update)

    detector = _UnhashedRefreshDetector()
    from edge.detectors.cached_detector import compute_cache_key
    from tracking.sct.cmc import compute_cmc_cache_key

    pre_det_key = compute_cache_key(detector.cache_metadata())
    pre_cmc_key = compute_cmc_cache_key(
        SparseOpticalFlowCMC.from_config(cmc_params).meta_dict(pre_det_key)
    )

    # Run 1: detection miss ("unhashed" -> hashed) + CMC miss.
    res1 = run_sct_eval(cmc_cfg_path, detector=detector, dataset_dir=prepared_dir)
    post_det_key = compute_cache_key(detector.cache_metadata())
    expected_cmc_key = compute_cmc_cache_key(
        SparseOpticalFlowCMC.from_config(cmc_params).meta_dict(post_det_key)
    )

    assert detector.warmup_calls == 1
    assert post_det_key != pre_det_key
    assert expected_cmc_key != pre_cmc_key
    assert res1["cache_hit"] is False
    assert res1["cache_key"] == post_det_key
    assert res1["cmc_cache_hit"] is False
    assert res1["cmc_cache_key"] == expected_cmc_key
    assert res1["cmc_ms"] > 0.0
    assert res1["cmc_ms"] < 1000.0  # Must NOT include 5s/frame ImageSequenceSource.read() offset!
    assert res1["sct_ms"] > 0.0
    assert res1["tracker_ms"] == pytest.approx(res1["cmc_ms"] + res1["sct_ms"])
    assert res1["tracker_fps"] == pytest.approx(
        res1["total_frames"] / (res1["tracker_ms"] / 1000.0)
    )
    assert res1["effective_fps"] == pytest.approx(
        res1["total_frames"] / ((res1["detector_ms"] + res1["tracker_ms"]) / 1000.0)
    )

    assert len(reset_calls) >= 2  # Reset between seq_a and seq_b.
    assert len(estimate_calls) == 12  # 6 frames * 2 seqs, never recomputed inside tracker.update.
    assert all(reason is None for _, reason in estimate_calls)
    assert len(update_kwargs_seen) == 12
    assert all(has_warp and no_bgr for has_warp, no_bgr in update_kwargs_seen)

    for seq in ("seq_a", "seq_b"):
        seq_res = res1["sequences"][seq]
        assert seq_res["cmc_cache_hit"] is False
        assert seq_res["cmc_cache_key"] == expected_cmc_key
        assert 0.0 < seq_res["cmc_ms"] < 1000.0
        assert seq_res["sct_ms"] > 0.0
        assert seq_res["tracker_ms"] == pytest.approx(seq_res["cmc_ms"] + seq_res["sct_ms"])

        npz_path = cache_dir / "synth_cmc_val" / f"cmc_{expected_cmc_key}" / f"{seq}.npz"
        assert npz_path.is_file()
        with np.load(npz_path, allow_pickle=False) as arc:
            assert arc["warps"].shape == (6, 2, 3)
            assert arc["warps"].dtype == np.float32
            # Frame 2..6 warps must reflect real non-identity camera motion.
            assert np.max(np.abs(arc["warps"][1] - np.eye(2, 3, dtype=np.float32))) > 1.0

    # Run 2: detection cache hit + CMC cache hit.
    estimate_calls.clear()
    update_kwargs_seen.clear()
    res2 = run_sct_eval(cmc_cfg_path, detector=detector, dataset_dir=prepared_dir)

    assert detector.warmup_calls == 1
    assert len(estimate_calls) == 0  # Loaded entirely from CMC .npz cache.
    assert len(update_kwargs_seen) == 12
    assert all(has_warp and no_bgr for has_warp, no_bgr in update_kwargs_seen)
    assert res2["cache_hit"] is True
    assert res2["cmc_cache_hit"] is True
    assert res2["cmc_cache_key"] == res1["cmc_cache_key"]
    assert res2["cmc_ms"] == 0.0
    assert res2["tracker_ms"] == pytest.approx(res2["sct_ms"])
    assert res2["COMBINED_SEQ"]["cmc_cache_hit"] is True
    assert res2["COMBINED_SEQ"]["cmc_cache_key"] == res1["cmc_cache_key"]
    assert res2["COMBINED_SEQ"]["cmc_ms"] == 0.0
    assert res2["COMBINED_SEQ"]["tracker_ms"] == pytest.approx(res2["COMBINED_SEQ"]["sct_ms"])
    assert res1["COMBINED_SEQ"]["HOTA"] > 0.0
    assert res1["COMBINED_SEQ"]["IDF1"] > 0.0
    assert res1["COMBINED_SEQ"]["MOTA"] > 0.0
    for metric_key in ("HOTA", "IDF1", "MOTA", "IDSW", "Frag"):
        assert res2["COMBINED_SEQ"][metric_key] == pytest.approx(res1["COMBINED_SEQ"][metric_key])
    for seq in ("seq_a", "seq_b"):
        assert res2["sequences"][seq]["cmc_cache_hit"] is True
        assert res2["sequences"][seq]["cmc_cache_key"] == res1["cmc_cache_key"]
        assert res2["sequences"][seq]["cmc_ms"] == 0.0
        assert res2["sequences"][seq]["tracker_ms"] == pytest.approx(res2["sequences"][seq]["sct_ms"])

    # CMC length mismatch on seq_a must fall back to cache miss and overwrite valid warps.
    seq_a_npz = cache_dir / "synth_cmc_val" / f"cmc_{res1['cmc_cache_key']}" / "seq_a.npz"
    with np.load(seq_a_npz, allow_pickle=False) as arc:
        np.savez(
            seq_a_npz,
            warps=arc["warps"][:2].copy(),
            meta_json=arc["meta_json"].copy(),
        )
    estimate_calls.clear()
    res_len_fix = run_sct_eval(cmc_cfg_path, detector=detector, dataset_dir=prepared_dir)
    assert len(estimate_calls) == 6  # Recomputed seq_a only; seq_b hit cache.
    assert res_len_fix["sequences"]["seq_a"]["cmc_cache_hit"] is False
    assert res_len_fix["sequences"]["seq_b"]["cmc_cache_hit"] is True
    assert res_len_fix["cmc_cache_hit"] is False
    with np.load(seq_a_npz, allow_pickle=False) as arc:
        assert arc["warps"].shape == (6, 2, 3)

    # CLI entrypoint prints split tracker_FPS, cmc_ms, sct_ms, and cmc_cache_hit.
    monkeypatch.setattr("eval.run_sct_eval.UltralyticsDetector", lambda **_kwargs: detector)
    _ = capsys.readouterr()
    assert eval_main(["--config", str(cmc_cfg_path), "--dataset-dir", str(prepared_dir)]) == 0
    cli_out = capsys.readouterr().out
    assert "[E2_cmc_synth]" in cli_out
    assert "tracker_FPS=" in cli_out
    assert "cmc_ms=0.0" in cli_out
    assert "sct_ms=" in cli_out
    assert "cmc_cache_hit=True" in cli_out
    assert f"cmc_cache_key={res1['cmc_cache_key']}" in cli_out

    # Invalid tracker/CMC config must fail fast before touching detector warmup.
    bad_cmc_cfg = {
        **cmc_cfg,
        "tracker": {**cmc_cfg["tracker"], "cmc": {**cmc_params, "downscale": 0}},
    }
    bad_cmc_cfg_path = tmp_path / "bad_cmc.yaml"
    bad_cmc_cfg_path.write_text(yaml.safe_dump(bad_cmc_cfg, sort_keys=False), encoding="utf-8")
    fresh_det = _UnhashedRefreshDetector()
    with pytest.raises(ValueError, match="downscale"):
        run_sct_eval(bad_cmc_cfg_path, detector=fresh_det, dataset_dir=prepared_dir)
    assert fresh_det.warmup_calls == 0

    # Verify use_cmc=False emits explicit non-CMC defaults across sequences, top-level, COMBINED_SEQ.
    nocmc_cfg = {
        **cmc_cfg,
        "experiment_id": "E2_nocmc_synth",
        "tracker": {**cmc_cfg["tracker"], "use_cmc": False},
    }
    nocmc_cfg["tracker"].pop("cmc", None)
    nocmc_cfg_path = tmp_path / "e2_nocmc_synth.yaml"
    nocmc_cfg_path.write_text(yaml.safe_dump(nocmc_cfg, sort_keys=False), encoding="utf-8")

    res_nocmc = run_sct_eval(nocmc_cfg_path, detector=detector, dataset_dir=prepared_dir)
    for block in (
        res_nocmc,
        res_nocmc["COMBINED_SEQ"],
        res_nocmc["sequences"]["seq_a"],
        res_nocmc["sequences"]["seq_b"],
    ):
        assert block["cmc_cache_hit"] is False
        assert block["cmc_cache_key"] is None
        assert block["cmc_ms"] == 0.0
        assert block["sct_ms"] == pytest.approx(block["tracker_ms"])

    _ = capsys.readouterr()
    assert eval_main(["--config", str(nocmc_cfg_path), "--dataset-dir", str(prepared_dir)]) == 0
    cli_out_nocmc = capsys.readouterr().out
    assert "cmc_cache_key=None" in cli_out_nocmc

    # Per-sequence cmc_cache_key stays tied to each sequence's detector key when warmup refreshes mid-run.
    from edge.detectors.cached_detector import CachedDetector

    split_cache_dir = tmp_path / "split_eval" / "cache"
    split_cfg = {
        **cmc_cfg,
        "experiment_id": "E2_cmc_split_key",
        "cache_dir": str(split_cache_dir),
        "output_dir": str(tmp_path / "split_eval" / "tmp"),
        "results_dir": str(tmp_path / "split_eval" / "results"),
    }
    split_cfg_path = tmp_path / "e2_cmc_split.yaml"
    split_cfg_path.write_text(yaml.safe_dump(split_cfg, sort_keys=False), encoding="utf-8")

    det_split = _UnhashedRefreshDetector()
    pre_meta_split = det_split.cache_metadata()
    pre_det_key_split = compute_cache_key(pre_meta_split)
    pre_cmc_key_split = compute_cmc_cache_key(
        SparseOpticalFlowCMC.from_config(cmc_params).meta_dict(pre_det_key_split)
    )
    CachedDetector(
        cache_dir=split_cache_dir / "synth_cmc_val",
        cache_key=pre_det_key_split,
        expected_meta=pre_meta_split,
    ).save_sequence(
        "seq_a",
        det_split.predict_batch([np.zeros((1, 1, 3), dtype=np.uint8)] * 6),
        pre_meta_split,
    )

    res_split = run_sct_eval(split_cfg_path, detector=det_split, dataset_dir=prepared_dir)
    post_det_key_split = compute_cache_key(det_split.cache_metadata())
    post_cmc_key_split = compute_cmc_cache_key(
        SparseOpticalFlowCMC.from_config(cmc_params).meta_dict(post_det_key_split)
    )
    assert pre_cmc_key_split != post_cmc_key_split
    assert res_split["sequences"]["seq_a"]["cmc_cache_key"] == pre_cmc_key_split
    assert res_split["sequences"]["seq_b"]["cmc_cache_key"] == post_cmc_key_split


def test_run_sct_eval_rejects_tampered_cmc_metadata_and_propagates_seqinfo_framerate_to_buffer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import eval.run_sct_eval as eval_runner
    from tracking.sct.improved_tracker import ImprovedSCTTracker

    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    _build_textured_shifting_sequence(raw_dir, "seq_15", num_frames=5, shift_x=4, shift_y=0, seed=31)
    prepare_visdrone_mot(raw_dir, prepared_dir)

    # Set frameRate=15 in seqinfo.ini and ensure buffer_seconds=2.0 -> lost_track_buffer=30.
    seqinfo_path = prepared_dir / "seq_15" / "seqinfo.ini"
    seqinfo_path.write_text(
        seqinfo_path.read_text(encoding="utf-8").replace("frameRate=30", "frameRate=15"),
        encoding="utf-8",
    )

    ds_cfg_path = tmp_path / "ds15.yaml"
    ds_cfg_path.write_text(
        yaml.safe_dump(
            {
                "dataset_name": "synth_15fps",
                "frame_rate": 15,
                "prepared_dir": str(prepared_dir),
                "sequences": ["seq_15"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "e2_15fps.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "E2_15fps_test",
                "dataset_config": str(ds_cfg_path),
                "detector": {"batch_size": 2},
                "tracker": {
                    "type": "improved",
                    "buffer_seconds": 2.0,
                    "use_cmc": True,
                    "cmc": {"downscale": 1, "min_features": 6, "min_inliers": 4},
                },
                "cache_dir": str(tmp_path / "cache"),
                "output_dir": str(tmp_path / "tmp"),
                "results_dir": str(tmp_path / "results"),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    class _Det15(BaseDetector):
        def cache_metadata(self) -> dict[str, Any]:
            return {"model_name": "fake15", "weights_sha256_prefix": "abc123", "class_map_version": 1}

        def warmup(self) -> None:
            return None

        def predict_batch(self, frames: Sequence[np.ndarray]) -> list[Detection]:
            return [
                Detection(
                    xyxy=np.asarray([[100.0, 90.0, 160.0, 130.0]], dtype=np.float32),
                    conf=np.asarray([0.9], dtype=np.float32),
                    cls_id=np.asarray([2], dtype=np.int32),
                )
                for _ in frames
            ]

    seen_buffers: list[tuple[float, int]] = []
    orig_create = eval_runner.create_tracker

    def _spy_create_tracker(trk_cfg: Any, *, fps: float) -> Any:
        tracker = orig_create(trk_cfg, fps=fps)
        if isinstance(tracker, ImprovedSCTTracker):
            seen_buffers.append((tracker.frame_rate, tracker.lost_track_buffer))
        return tracker

    monkeypatch.setattr(eval_runner, "create_tracker", _spy_create_tracker)
    res = run_sct_eval(cfg_path, detector=_Det15(), dataset_dir=prepared_dir)
    # _validate_tracker_config uses default 30.0 -> 60, then _track_sequence uses seqinfo frameRate=15 -> 30.
    assert (15.0, 30) in seen_buffers

    # Tamper CMC cache metadata -> run_sct_eval must raise ValueError (not silently recompute).
    cmc_npz = (
        tmp_path
        / "cache"
        / "synth_15fps"
        / f"cmc_{res['cmc_cache_key']}"
        / "seq_15.npz"
    )
    with np.load(cmc_npz, allow_pickle=False) as arc:
        bad_meta = json.loads(arc["meta_json"].tobytes().decode("utf-8"))
        bad_meta["downscale"] = 4
        np.savez(
            cmc_npz,
            warps=arc["warps"].copy(),
            meta_json=np.frombuffer(json.dumps(bad_meta).encode("utf-8"), dtype=np.uint8),
        )

    with pytest.raises(ValueError, match="CMC cache metadata mismatch"):
        run_sct_eval(cfg_path, detector=_Det15(), dataset_dir=prepared_dir)
