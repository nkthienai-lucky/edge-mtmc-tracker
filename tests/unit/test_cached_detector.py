"""Unit tests for BaseDetector, CachedDetector, UltralyticsDetector, and ColorBoxDetector."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from edge.detectors.base import BaseDetector
from edge.detectors.cached_detector import CachedDetector, compute_cache_key
from edge.detectors.color_box_detector import ColorBoxDetector
from edge.detectors.ultralytics_detector import UltralyticsDetector
from eval.class_mapping import CLASS_MAP_VERSION, COCO_TARGET_CLASSES
from tracking.types import Detection


def test_cached_detector_roundtrip_no_pickle_and_key_invalidation(tmp_path: Path) -> None:
    meta = {
        "model_name": "yolo11s.pt",
        "weights_sha256_prefix": "abc",
        "ultralytics_version": "8.4.0",
        "imgsz": 640,
        "conf_floor": 0.10,
        "iou": 0.70,
        "max_det": 500,
        "agnostic_nms": True,
        "half": True,
        "class_map_version": "v1",
    }
    key = compute_cache_key(meta)
    assert key != compute_cache_key({**meta, "agnostic_nms": False})
    assert key != compute_cache_key({**meta, "iou": 0.50})
    assert key != compute_cache_key({**meta, "max_det": 300})
    assert key != compute_cache_key({**meta, "half": False})

    dets = [
        Detection(
            xyxy=np.array([[1, 2, 30, 40]], np.float32),
            conf=np.array([0.8], np.float32),
            cls_id=np.array([2], np.int32),
        ),
        Detection(
            xyxy=np.zeros((0, 4), np.float32),
            conf=np.zeros((0,), np.float32),
            cls_id=np.zeros((0,), np.int32),
        ),
    ]
    cd = CachedDetector(cache_dir=tmp_path, cache_key=key, expected_meta=meta)
    assert cd.exists("seq1") is False

    out_path = cd.save_sequence("seq1", dets, meta)
    assert cd.exists("seq1") is True
    assert out_path.is_file()

    # Verify raw .npz can be loaded with allow_pickle=False and contains flat arrays only.
    with np.load(out_path, allow_pickle=False) as raw:
        assert set(raw.files) == {"offsets", "xyxy", "conf", "cls_id", "meta_json"}
        assert raw["meta_json"].dtype == np.uint8

    loaded = cd.load_sequence("seq1")
    assert len(loaded) == 2
    assert np.allclose(loaded[0].xyxy, dets[0].xyxy)
    assert np.allclose(loaded[0].conf, dets[0].conf)
    assert np.array_equal(loaded[0].cls_id, dets[0].cls_id)
    assert loaded[1].xyxy.shape == (0, 4)
    assert loaded[1].conf.shape == (0,)
    assert loaded[1].cls_id.shape == (0,)

    with pytest.raises(ValueError):
        CachedDetector(
            cache_dir=tmp_path,
            cache_key=key,
            expected_meta={**meta, "iou": 0.5},
        ).load_sequence("seq1")


def test_cached_detector_handles_all_empty_frames_and_missing_file(tmp_path: Path) -> None:
    meta = {"imgsz": 640}
    key = compute_cache_key(meta)
    cd = CachedDetector(cache_dir=tmp_path, cache_key=key, expected_meta=meta)

    empty_dets = [
        Detection(
            xyxy=np.zeros((0, 4), np.float32),
            conf=np.zeros((0,), np.float32),
            cls_id=np.zeros((0,), np.int32),
        )
        for _ in range(3)
    ]
    cd.save_sequence("empty_seq", empty_dets, meta)
    loaded = cd.load_sequence("empty_seq")
    assert len(loaded) == 3
    assert all(len(d.xyxy) == 0 and d.xyxy.shape == (0, 4) for d in loaded)

    with pytest.raises(FileNotFoundError):
        cd.load_sequence("does_not_exist")


def test_color_box_detector_detects_bright_moving_box() -> None:
    detector = ColorBoxDetector()
    assert isinstance(detector, BaseDetector)
    detector.warmup()

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 60), (100, 120), (0, 255, 0), -1)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)

    dets = detector.predict_batch([img, blank])
    assert len(dets) == 2
    assert len(dets[0].xyxy) == 1
    assert dets[0].cls_id[0] == 2
    assert np.isclose(dets[0].conf[0], 0.90)
    assert dets[0].xyxy.dtype == np.float32
    assert dets[0].conf.dtype == np.float32
    assert dets[0].cls_id.dtype == np.int32
    assert len(dets[1].xyxy) == 0


def test_ultralytics_detector_calls_predict_never_track_and_maps_classes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    weights_file = tmp_path / "yolo11s.pt"
    weights_file.write_bytes(b"fake-weights-bytes")

    predict_calls: list[dict[str, object]] = []

    class FakeBoxes:
        def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
            self.xyxy = xyxy
            self.conf = conf
            self.cls = cls

        def __len__(self) -> int:
            return len(self.xyxy)

    class FakeYOLO:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

        def track(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("UltralyticsDetector must never call YOLO.track()")

        def predict(self, source: list[np.ndarray], **kwargs: object) -> list[SimpleNamespace]:
            predict_calls.append({"source_len": len(source), **kwargs})
            if len(source) == 1 and source[0].sum() == 0:
                return [SimpleNamespace(boxes=FakeBoxes(
                    xyxy=np.zeros((0, 4), np.float32),
                    conf=np.zeros((0,), np.float32),
                    cls=np.zeros((0,), np.float32),
                ))]
            # Frame 0: COCO cls 7 (truck -> canonical 3), COCO cls 3 (motorcycle -> canonical 5),
            # and an out-of-scope class 99 that should be dropped.
            frame0 = SimpleNamespace(
                boxes=FakeBoxes(
                    xyxy=np.array(
                        [[10, 20, 50, 60], [70, 80, 90, 110], [1, 1, 5, 5]],
                        dtype=np.float32,
                    ),
                    conf=np.array([0.85, 0.42, 0.99], dtype=np.float32),
                    cls=np.array([7, 3, 99], dtype=np.float32),
                )
            )
            frame1 = SimpleNamespace(boxes=None)
            return [frame0, frame1]

    monkeypatch.setattr("edge.detectors.ultralytics_detector.YOLO", FakeYOLO)

    det = UltralyticsDetector(
        model_path=weights_file,
        imgsz=640,
        conf_floor=0.10,
        iou=0.70,
        max_det=500,
        agnostic_nms=True,
        device="cuda:0",
        use_half=True,
    )
    meta = det.cache_metadata()
    assert meta["model_name"] == "yolo11s.pt"
    assert meta["class_map_version"] == CLASS_MAP_VERSION
    assert meta["half"] is True
    assert len(meta["weights_sha256_prefix"]) == 16
    assert det.cache_key() == compute_cache_key(meta)

    det.warmup()
    assert len(predict_calls) == 1

    frames = [np.ones((64, 64, 3), dtype=np.uint8), np.ones((64, 64, 3), dtype=np.uint8)]
    outputs = det.predict_batch(frames)
    assert len(predict_calls) == 2
    call = predict_calls[1]
    assert call["classes"] == COCO_TARGET_CLASSES
    assert call["iou"] == 0.70
    assert call["max_det"] == 500
    assert call["agnostic_nms"] is True
    assert call["half"] is True
    assert call["verbose"] is False

    assert len(outputs) == 2
    assert outputs[0].xyxy.shape == (2, 4)
    assert np.array_equal(outputs[0].cls_id, np.array([3, 5], dtype=np.int32))
    assert np.allclose(outputs[0].conf, np.array([0.85, 0.42], dtype=np.float32))
    assert len(outputs[1].xyxy) == 0

    cpu_det = UltralyticsDetector(model_path=weights_file, device="cpu", use_half=True)
    assert cpu_det.cache_metadata()["half"] is False
    assert det.predict_batch([]) == []


def test_detectors_package_lazy_loads_ultralytics_detector() -> None:
    code = (
        "import sys; "
        "import edge.detectors as dets; "
        "from edge.detectors import BaseDetector, CachedDetector, ColorBoxDetector; "
        "assert 'ultralytics' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "cls = dets.UltralyticsDetector; "
        "assert cls.__name__ == 'UltralyticsDetector'; "
        # `ultralytics` is an optional extra: it is only imported when installed.
        "import importlib.util; "
        "assert ('ultralytics' in sys.modules) == "
        "(importlib.util.find_spec('ultralytics') is not None)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_cached_detector_rejects_corrupt_or_mismatched_arrays(tmp_path: Path) -> None:
    meta = {"imgsz": 640}
    key = compute_cache_key(meta)
    cd = CachedDetector(cache_dir=tmp_path, cache_key=key, expected_meta=meta)

    with pytest.raises(ValueError):
        cd.save_sequence(
            "bad_len",
            [
                Detection(
                    xyxy=np.zeros((2, 4), np.float32),
                    conf=np.zeros((1,), np.float32),
                    cls_id=np.zeros((2,), np.int32),
                )
            ],
            meta,
        )

    with pytest.raises(ValueError):
        cd.save_sequence(
            "bad_shape",
            [
                Detection(
                    xyxy=np.zeros((2, 3), np.float32),
                    conf=np.zeros((2,), np.float32),
                    cls_id=np.zeros((2,), np.int32),
                )
            ],
            meta,
        )

    with pytest.raises(ValueError):
        cd.save_sequence(
            "bad_nan",
            [
                Detection(
                    xyxy=np.array([[1.0, np.nan, 3.0, 4.0]], np.float32),
                    conf=np.array([0.8], np.float32),
                    cls_id=np.array([0], np.int32),
                )
            ],
            meta,
        )

    meta_bytes = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    npz_path = tmp_path / key / "corrupt.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    # Non-monotonic offsets
    np.savez(
        npz_path,
        offsets=np.array([0, 2, 1], dtype=np.int64),
        xyxy=np.zeros((1, 4), np.float32),
        conf=np.zeros((1,), np.float32),
        cls_id=np.zeros((1,), np.int32),
        meta_json=meta_bytes,
    )
    with pytest.raises(ValueError):
        cd.load_sequence("corrupt")

    # Non-zero start offset
    np.savez(
        npz_path,
        offsets=np.array([1, 1], dtype=np.int64),
        xyxy=np.zeros((1, 4), np.float32),
        conf=np.zeros((1,), np.float32),
        cls_id=np.zeros((1,), np.int32),
        meta_json=meta_bytes,
    )
    with pytest.raises(ValueError):
        cd.load_sequence("corrupt")

    # offsets[-1] != len(xyxy)
    np.savez(
        npz_path,
        offsets=np.array([0, 2], dtype=np.int64),
        xyxy=np.zeros((1, 4), np.float32),
        conf=np.zeros((1,), np.float32),
        cls_id=np.zeros((1,), np.int32),
        meta_json=meta_bytes,
    )
    with pytest.raises(ValueError):
        cd.load_sequence("corrupt")

    # Non-finite xyxy
    np.savez(
        npz_path,
        offsets=np.array([0, 1], dtype=np.int64),
        xyxy=np.array([[1.0, 2.0, np.inf, 4.0]], np.float32),
        conf=np.array([0.9], np.float32),
        cls_id=np.array([2], np.int32),
        meta_json=meta_bytes,
    )
    with pytest.raises(ValueError):
        cd.load_sequence("corrupt")


def test_ultralytics_detector_convert_result_checks_finite_cls_and_lengths(
    tmp_path: Path,
) -> None:
    det = UltralyticsDetector(model_path=tmp_path / "m.pt", device="cpu", use_half=False)

    class FakeBoxes:
        def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
            self.xyxy = xyxy
            self.conf = conf
            self.cls = cls

        def __len__(self) -> int:
            return len(self.xyxy)

    # NaN / Inf in cls (e.g. NaN cast to int32 would previously become -2147483648!)
    res_nan_cls = SimpleNamespace(
        boxes=FakeBoxes(
            xyxy=np.array(
                [[10, 10, 50, 50], [20, 20, 60, 60], [30, 30, 70, 70]], dtype=np.float32
            ),
            conf=np.array([0.8, 0.9, 0.7], dtype=np.float32),
            cls=np.array([np.nan, np.inf, 2.0], dtype=np.float32),
        )
    )
    out = det._convert_result(res_nan_cls)
    assert len(out.xyxy) == 1
    assert int(out.cls_id[0]) == 2

    # Mismatched tensor lengths must raise ValueError
    res_bad_len = SimpleNamespace(
        boxes=FakeBoxes(
            xyxy=np.array([[10, 10, 50, 50], [20, 20, 60, 60]], dtype=np.float32),
            conf=np.array([0.8], dtype=np.float32),
            cls=np.array([2.0, 2.0], dtype=np.float32),
        )
    )
    with pytest.raises(ValueError):
        det._convert_result(res_bad_len)
