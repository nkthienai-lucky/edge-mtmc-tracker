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
