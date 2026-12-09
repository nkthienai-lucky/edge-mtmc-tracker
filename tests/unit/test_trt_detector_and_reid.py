"""Unit tests for TrtDetector, TrtReIDEmbedder, lazy exports, and eval 'trt' wiring."""

from __future__ import annotations

import logging
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from common.errors import ErrorCode
from common.trt_runtime import TrtEngineMeta
from eval.class_mapping import CLASS_MAP_VERSION, COCO_TO_CANONICAL

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_meta(
    *,
    model_role: str = "detect",
    precision: str = "fp16",
    trt_version: str = "10.16.1.11",
    engine_sha256: str = "a" * 64,
    input_name: str = "images",
    output_names: list[str] | None = None,
    max_batch: int = 4,
    spatial_hw: tuple[int, int] = (640, 640),
) -> TrtEngineMeta:
    h, w = spatial_hw
    return TrtEngineMeta(
        schema_version="1.0",
        model_role=model_role,
        precision=precision,
        trt_version=trt_version,
        sm_capability="12.0",
        onnx_sha256="b" * 64,
        engine_sha256=engine_sha256,
        input_name=input_name,
        output_names=output_names or ["output0"],
        input_shapes={
            "min": [1, 3, h, w],
            "opt": [min(max_batch, 4), 3, h, w],
            "max": [max_batch, 3, h, w],
        },
        preprocess={"to_rgb": True},
    )


class _FakeTrtRunner:
    """In-memory fake TrtEngineRunner recording input batches and returning scripted tensors."""

    def __init__(
        self,
        meta: TrtEngineMeta,
        infer_fn: Callable[[Any], dict[str, Any]],
        *,
        device: str = "cpu",
    ) -> None:
        self._meta = meta
        self._infer_fn = infer_fn
        self._device = device
        self.warmup_calls = 0
        self.seen_tensors: list[Any] = []
        self.seen_batch_sizes: list[int] = []

    @property
    def meta(self) -> TrtEngineMeta:
        return self._meta

    @property
    def max_batch_size(self) -> int:
        return int(self._meta.input_shapes["max"][0])

    @property
    def device(self) -> str:
        return self._device

    def warmup(self) -> None:
        self.warmup_calls += 1

    def infer(self, input_tensor: Any) -> dict[str, Any]:
        self.seen_tensors.append(input_tensor.detach().cpu().clone())
        self.seen_batch_sizes.append(int(input_tensor.shape[0]))
        return self._infer_fn(input_tensor)


def test_trt_detector_and_reid_lazy_imports() -> None:
    """Verify edge.detectors and tracking.reid lazy-export boundaries without eager heavy imports."""
    import ast

    for rel_path in (
        "edge/detectors/__init__.py",
        "edge/detectors/trt_detector.py",
        "tracking/reid/__init__.py",
        "tracking/reid/embedder.py",
    ):
        tree = ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        forbidden = {"tensorrt", "torch", "torchvision", "cv2", "ultralytics", "onnxruntime"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (
                        f"Top-level forbidden import {alias.name!r} in {rel_path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden, (
                    f"Top-level forbidden import from {node.module!r} in {rel_path}"
                )

    code_det = (
        "import sys; "
        "import edge.detectors as dets; "
        "heavy_det = ('tensorrt', 'torch', 'torchvision', 'ultralytics'); "
        "bad_det = [m for m in heavy_det if m in sys.modules]; "
        "assert not bad_det, f'edge.detectors loaded heavy modules: {bad_det}'; "
        "trt_det = dets.TrtDetector; "
        "assert trt_det.__name__ == 'TrtDetector'; "
        "bad_det2 = [m for m in heavy_det if m in sys.modules]; "
        "assert not bad_det2, f'TrtDetector resolution loaded heavy modules: {bad_det2}'"
    )
    proc_det = subprocess.run(
        [sys.executable, "-c", code_det],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_det.returncode == 0, f"stdout={proc_det.stdout}\nstderr={proc_det.stderr}"

    code_reid = (
        "import sys; "
        "import tracking.reid as reid; "
        "heavy = ('tensorrt', 'torch', 'torchvision', 'cv2', 'ultralytics', 'onnxruntime'); "
        "bad1 = [m for m in heavy if m in sys.modules]; "
        "assert not bad1, f'tracking.reid loaded heavy modules: {bad1}'; "
        "trt_reid = reid.TrtReIDEmbedder; "
        "assert trt_reid.__name__ == 'TrtReIDEmbedder'; "
        "bad2 = [m for m in heavy if m in sys.modules]; "
        "assert not bad2, f'TrtReIDEmbedder resolution loaded heavy modules: {bad2}'"
    )
    proc_reid = subprocess.run(
        [sys.executable, "-c", code_reid],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_reid.returncode == 0, f"stdout={proc_reid.stdout}\nstderr={proc_reid.stderr}"


def test_trt_detector_constructor_validation() -> None:
    """TrtDetector validates imgsz % 32 == 0, matching model_path/engine_path, and preprocess_mode."""
    from edge.detectors import TrtDetector

    meta = _make_meta()
    runner = _FakeTrtRunner(meta, lambda _x: {})

    with pytest.raises(ValueError, match="32"):
        TrtDetector(imgsz=641, runner=runner)

    with pytest.raises(ValueError, match="32"):
        TrtDetector(imgsz=0, runner=runner)

    with pytest.raises(ValueError, match="match"):
        TrtDetector(model_path="a.engine", engine_path="b.engine", runner=runner)

    with pytest.raises(ValueError, match="preprocess_mode"):
        TrtDetector(preprocess_mode="tpu", runner=runner)  # type: ignore[arg-type]

    det = TrtDetector(
        model_path="models/yolo11s.engine",
        engine_path="models/yolo11s.engine",
        imgsz=640,
        runner=runner,
    )
    det.warmup()
    assert runner.warmup_calls == 1
    assert det.predict_batch([]) == []
    assert runner.seen_batch_sizes == []


def test_trt_detector_decoding_mapping_nms_and_scale_boxes() -> None:
    """Verify strict > conf_floor, COCO->canonical 0..5, float32 NMS, and odd-size scale_boxes."""
    import torch

    from edge.detectors import TrtDetector

    orig_h, orig_w = 1071, 1904
    imgsz = 640
    gain = min(imgsz / orig_h, imgsz / orig_w)
    new_h = max(round(orig_h * gain), 1)
    new_w = max(round(orig_w * gain), 1)
    gain_y = new_h / orig_h
    gain_x = new_w / orig_w
    pad_x = round((imgsz - new_w) / 2 - 0.1)
    pad_y = round((imgsz - new_h) / 2 - 0.1)

    # Target box in original pixel coords -> encode into letterboxed 640x640 (cx, cy, w, h)
    gt_x1, gt_y1, gt_x2, gt_y2 = 123.5, 456.25, 323.5, 656.25
    lb_x1 = gt_x1 * gain_x + pad_x
    lb_y1 = gt_y1 * gain_y + pad_y
    lb_x2 = gt_x2 * gain_x + pad_x
    lb_y2 = gt_y2 * gain_y + pad_y
    cx = (lb_x1 + lb_x2) * 0.5
    cy = (lb_y1 + lb_y2) * 0.5
    bw = lb_x2 - lb_x1
    bh = lb_y2 - lb_y1

    # 9 anchors (0..8), 84 channels:
    # 0: COCO car (2 -> canonical 2) conf=0.85 at target box
    # 1: overlapping COCO truck (7 -> canonical 3) conf=0.75 at nearly identical box (tests agnostic vs class-aware NMS)
    # 2: overlapping COCO car (2 -> canonical 2) conf=0.65 at nearly identical box (suppressed by NMS)
    # 3: strict > conf_floor boundary: conf == 0.10 -> MUST be excluded
    # 4: strict > conf_floor boundary: conf == 0.105 (person 0 -> 0) -> included
    # 5: out-of-scope COCO class 16 (dog) conf=0.95 -> MUST be excluded
    # 6..8: remaining target classes bicycle(1->1), bus(5->4), motorcycle(3->5)
    logits = torch.zeros((1, 84, 9), dtype=torch.float16)
    entries = [
        (0, cx, cy, bw, bh, 2, 0.85),
        (1, cx + 0.5, cy + 0.5, bw, bh, 7, 0.75),
        (2, cx + 1.0, cy + 1.0, bw, bh, 2, 0.65),
        (3, 100.0, 100.0, 20.0, 20.0, 2, 0.10),
        (4, 150.0, 150.0, 20.0, 20.0, 0, 0.105),
        (5, 200.0, 200.0, 30.0, 30.0, 16, 0.95),
        (6, 260.0, 260.0, 25.0, 25.0, 1, 0.55),
        (7, 320.0, 320.0, 35.0, 35.0, 5, 0.60),
        (8, 380.0, 380.0, 30.0, 30.0, 3, 0.50),
    ]
    for idx, bx, by, w_, h_, coco_cls, conf in entries:
        logits[0, 0, idx] = bx
        logits[0, 1, idx] = by
        logits[0, 2, idx] = w_
        logits[0, 3, idx] = h_
        logits[0, 4 + coco_cls, idx] = conf

    meta = _make_meta(max_batch=4)
    runner = _FakeTrtRunner(meta, lambda _x: {"output0": logits.clone()})
    frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)

    det_agnostic = TrtDetector(
        imgsz=640,
        conf_floor=0.10,
        iou=0.70,
        agnostic_nms=True,
        device="cpu",
        preprocess_mode="cpu",
        runner=runner,
    )
    out_agnostic = det_agnostic.predict_batch([frame])
    assert len(out_agnostic) == 1
    d0 = out_agnostic[0]
    # Anchor 1 (truck) & Anchor 2 (car) suppressed by Anchor 0 (car); Anchor 3 (==0.10) & Anchor 5 (dog) excluded.
    # Surviving canonical classes: car(2), bus(4), bicycle(1), motorcycle(5), person(0) -> 5 detections.
    assert len(d0.xyxy) == 5
    assert set(d0.cls_id.tolist()) == {
        COCO_TO_CANONICAL[2],
        COCO_TO_CANONICAL[5],
        COCO_TO_CANONICAL[1],
        COCO_TO_CANONICAL[3],
        COCO_TO_CANONICAL[0],
    }
    assert d0.xyxy.dtype == np.float32
    assert d0.conf.dtype == np.float32
    assert d0.cls_id.dtype == np.int32
    # Float16 quantization tolerances are ~0.5px; check inverse scale_boxes precision
    assert np.allclose(d0.xyxy[0], np.array([gt_x1, gt_y1, gt_x2, gt_y2], dtype=np.float32), atol=1.5)

    # With agnostic_nms=False, truck (anchor 1, cls=3) survives alongside car (anchor 0, cls=2),
    # while overlapping car (anchor 2) is still suppressed -> 6 detections.
    det_class_aware = TrtDetector(
        imgsz=640,
        conf_floor=0.10,
        iou=0.70,
        agnostic_nms=False,
        device="cpu",
        preprocess_mode="cpu",
        runner=runner,
    )
    out_aware = det_class_aware.predict_batch([frame])
    assert len(out_aware[0].xyxy) == 6
    assert COCO_TO_CANONICAL[7] in out_aware[0].cls_id.tolist()


def test_trt_detector_chunking_empty_zero_anchors_and_cv_model_005(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify >max_batch chunking, zero-anchor empty_detection, NaN/Inf CV_MODEL_005 drop, and cache_metadata."""
    import torch

    from edge.detectors import TrtDetector

    meta = _make_meta(max_batch=4, engine_sha256="c" * 64, precision="int8")

    def _infer(x: Any) -> dict[str, Any]:
        b = int(x.shape[0])
        out = torch.zeros((b, 84, 4), dtype=torch.float32)
        if b == 4:
            # Frame 0: zero anchors > conf_floor -> empty_detection
            # Frame 1: NaN box -> dropped with CV_MODEL_005 + 1 valid box
            out[1, 0:4, 0] = torch.tensor([float("nan"), 100.0, 20.0, 20.0])
            out[1, 4 + 2, 0] = 0.90
            out[1, 0:4, 1] = torch.tensor([320.0, 320.0, 40.0, 40.0])
            out[1, 4 + 2, 1] = 0.80
            # Frame 2: Inf box -> dropped with CV_MODEL_005
            out[2, 0:4, 0] = torch.tensor([100.0, float("inf"), 20.0, 20.0])
            out[2, 4 + 0, 0] = 0.85
        else:
            # Second chunk (b == 2): valid box on last frame
            out[1, 0:4, 0] = torch.tensor([200.0, 200.0, 50.0, 60.0])
            out[1, 4 + 5, 0] = 0.75
        return {"output0": out}

    runner = _FakeTrtRunner(meta, _infer)
    det = TrtDetector(imgsz=640, device="cpu", preprocess_mode="cpu", runner=runner)
    frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(6)]

    with caplog.at_level(logging.WARNING):
        results = det.predict_batch(frames)

    assert runner.seen_batch_sizes == [4, 2]
    assert len(results) == 6
    assert len(results[0].xyxy) == 0
    assert len(results[1].xyxy) == 1
    assert np.all(np.isfinite(results[1].xyxy))
    assert len(results[2].xyxy) == 0
    assert len(results[5].xyxy) == 1
    assert results[5].cls_id.tolist() == [4]
    assert ErrorCode.CV_MODEL_005.value in caplog.text

    cmeta = det.cache_metadata()
    assert cmeta["engine_sha256"] == "c" * 64
    assert cmeta["precision"] == "int8"
    assert cmeta["preprocess_mode"] == "cpu"
    assert cmeta["class_map_version"] == CLASS_MAP_VERSION
    assert len(det.cache_key()) == 16

    # Verify pre-NMS 30,000 cap keeps top-scoring boxes without crashing
    big_logits = torch.zeros((1, 84, 30_005), dtype=torch.float32)
    big_logits[0, 0, :] = torch.linspace(20.0, 620.0, 30_005)
    big_logits[0, 1, :] = 320.0
    big_logits[0, 2, :] = 20.0
    big_logits[0, 3, :] = 20.0
    big_logits[0, 4 + 2, :] = torch.linspace(0.2, 0.9, 30_005)
    # Place highest confidence box at index 0 to ensure top-k sort selects it over index 30004
    big_logits[0, 4 + 2, 0] = 0.99
    cap_runner = _FakeTrtRunner(_make_meta(max_batch=1), lambda _x: {"output0": big_logits})
    cap_det = TrtDetector(imgsz=640, max_det=5, device="cpu", runner=cap_runner)
    cap_res = cap_det.predict_batch([np.zeros((640, 640, 3), dtype=np.uint8)])
    assert len(cap_res[0].xyxy) == 5
    assert float(cap_res[0].conf[0]) == pytest.approx(0.99, abs=1e-4)


def test_trt_detector_cpu_and_gpu_preprocess_parity() -> None:
    """CPU and GPU letterbox preprocessing produce matching normalized NCHW inputs."""
    import torch

    from edge.detectors import TrtDetector

    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, size=(1071, 1904, 3), dtype=np.uint8)
    meta = _make_meta(max_batch=2)

    cpu_runner = _FakeTrtRunner(meta, lambda x: {"output0": torch.zeros((int(x.shape[0]), 84, 1))})
    gpu_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_runner = _FakeTrtRunner(
        meta,
        lambda x: {"output0": torch.zeros((int(x.shape[0]), 84, 1), device=x.device)},
        device=gpu_device,
    )

    det_cpu = TrtDetector(imgsz=640, device="cpu", preprocess_mode="cpu", runner=cpu_runner)
    det_gpu = TrtDetector(imgsz=640, device=gpu_device, preprocess_mode="gpu", runner=gpu_runner)

    det_cpu.predict_batch([frame])
    det_gpu.predict_batch([frame])

    t_cpu = cpu_runner.seen_tensors[0]
    t_gpu = gpu_runner.seen_tensors[0]
    assert t_cpu.shape == (1, 3, 640, 640)
    assert t_gpu.shape == (1, 3, 640, 640)
    assert t_cpu.dtype == torch.float32
    assert t_gpu.dtype == torch.float32
    # OpenCV INTER_LINEAR and PyTorch bilinear agree closely (mean abs diff well under 0.02)
    assert float((t_cpu - t_gpu).abs().mean()) < 0.02


def test_trt_reid_embedder_cpu_gpu_bgr_batching_cv_mtmc_001_and_factory(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify TrtReIDEmbedder heterogeneous crops, BGR parity, micro-batching, CV_MTMC_001, and factory."""
    import torch

    from tracking.reid import BaseReIDEmbedder, TrtReIDEmbedder, create_reid_embedder
    from tracking.reid.embedder import normalize_and_validate_embeddings, preprocess_crops_nchw

    rng = np.random.default_rng(17)
    crops = [
        rng.integers(0, 256, size=(48, 80, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(111, 53, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(77, 99, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(64, 40, 3), dtype=np.uint8),
    ]

    meta = _make_meta(
        model_role="reid",
        engine_sha256="d" * 64,
        input_name="input",
        output_names=["output"],
        max_batch=3,
        spatial_hw=(64, 64),
    )

    def _reid_infer(x: Any) -> dict[str, Any]:
        # Deterministic linear projection of spatial channel averages -> (B, 512)
        b = int(x.shape[0])
        means = x.mean(dim=(2, 3))  # (B, 3)
        out = torch.zeros((b, 512), dtype=torch.float16, device=x.device)
        out[:, :3] = means.to(dtype=torch.float16)
        out[:, 3] = 1.0
        return {"output": out}

    cpu_runner = _FakeTrtRunner(meta, _reid_infer, device="cpu")
    gpu_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_runner = _FakeTrtRunner(meta, _reid_infer, device=gpu_device)

    emb_cpu = TrtReIDEmbedder(
        engine_path="models/reid.engine",
        embedding_dim=512,
        input_size_hw=(64, 64),
        max_batch_size=32,  # capped by runner.max_batch_size == 3
        device="cpu",
        preprocess_mode="cpu",
        to_rgb=False,
        runner=cpu_runner,
    )
    emb_gpu = TrtReIDEmbedder(
        engine_path="models/reid.engine",
        embedding_dim=512,
        input_size_hw=(64, 64),
        max_batch_size=2,
        device=gpu_device,
        preprocess_mode="gpu",
        to_rgb=False,
        runner=gpu_runner,
    )

    assert isinstance(emb_cpu, BaseReIDEmbedder)
    emb_cpu.warmup()
    assert cpu_runner.warmup_calls == 1
    assert emb_cpu.extract_batch([]).shape == (0, 512)

    out_cpu = emb_cpu.extract_batch(crops)
    out_gpu = emb_gpu.extract_batch(crops)

    assert cpu_runner.seen_batch_sizes == [3, 2]
    assert gpu_runner.seen_batch_sizes == [2, 2, 1]
    assert out_cpu.shape == (5, 512)
    assert out_gpu.shape == (5, 512)
    assert np.allclose(np.linalg.norm(out_cpu, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(out_gpu, axis=1), 1.0, atol=1e-5)
    # Cosine similarity between CPU BGR and GPU BGR paths should be > 0.999
    cosines = np.sum(out_cpu * out_gpu, axis=1)
    assert float(np.min(cosines)) > 0.999

    # Verify BGR channel order parity directly against preprocess_crops_nchw(to_rgb=False)
    ref_nchw = preprocess_crops_nchw(crops[:3], (64, 64), to_rgb=False)
    assert np.allclose(cpu_runner.seen_tensors[0].numpy(), ref_nchw, atol=1e-5)

    # CV_MTMC_001 norm-zero rejection
    def _zero_infer(x: Any) -> dict[str, Any]:
        b = int(x.shape[0])
        out = torch.zeros((b, 512), dtype=torch.float32)
        if b >= 2:
            out[1, 0] = 3.0
        return {"output": out}

    zero_runner = _FakeTrtRunner(meta, _zero_infer, device="cpu")
    zero_emb = TrtReIDEmbedder(
        engine_path="models/reid.engine",
        input_size_hw=(64, 64),
        device="cpu",
        runner=zero_runner,
    )
    with caplog.at_level(logging.WARNING):
        bad_out = zero_emb.extract_batch(crops[:2])
    _, valid_mask = normalize_and_validate_embeddings(bad_out, expected_dim=512)
    assert valid_mask.tolist() == [False, True]
    assert np.all(bad_out[0] == 0.0)
    assert ErrorCode.CV_MTMC_001.value in caplog.text

    cmeta = emb_cpu.cache_metadata()
    assert cmeta["backend"] == "trt"
    assert cmeta["reid_model_hash"] == "d" * 64
    assert cmeta["to_rgb"] is False
    assert "reid_preprocess_version" in cmeta

    # Factory tests: .engine extension inference, strict allowlist, mismatch rejection
    captured_cfg: dict[str, Any] = {}

    class _SpyTrtReID(TrtReIDEmbedder):
        def __init__(self, **kwargs: Any) -> None:
            captured_cfg.update(kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("tracking.reid.embedder.TrtReIDEmbedder", _SpyTrtReID)
        _ = create_reid_embedder({"model_path": "x.engine", "preprocess_mode": "gpu"})
        assert captured_cfg["model_path"] == "x.engine"
        assert captured_cfg["preprocess_mode"] == "gpu"

    with pytest.raises(ValueError):
        create_reid_embedder({"backend": "trt", "model_path": "x.engine", "bad_key": 1})

    with pytest.raises(ValueError):
        create_reid_embedder({"model_path": "a.engine", "engine_path": "b.engine"})

    with pytest.raises(ValueError, match="match"):
        TrtReIDEmbedder(model_path="a.engine", engine_path="b.engine", runner=cpu_runner)


def test_eval_resolve_detector_supports_trt_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """_resolve_detector in both SCT and MTMC eval runners instantiates TrtDetector for type='trt'."""
    from eval import run_mtmc_eval, run_sct_eval

    sct_calls: list[dict[str, Any]] = []
    mtmc_calls: list[dict[str, Any]] = []

    class _DummyDet:
        def cache_metadata(self) -> dict[str, Any]:
            return {"backend": "trt", "engine_sha256": "e" * 64}

        def cache_key(self) -> str:
            return "0123456789abcdef"

    def _fake_sct_trt(**kwargs: Any) -> _DummyDet:
        sct_calls.append(kwargs)
        return _DummyDet()

    def _fake_mtmc_trt(**kwargs: Any) -> _DummyDet:
        mtmc_calls.append(kwargs)
        return _DummyDet()

    monkeypatch.setattr(run_sct_eval, "TrtDetector", _fake_sct_trt)
    monkeypatch.setattr(run_mtmc_eval, "TrtDetector", _fake_mtmc_trt)

    cfg = {
        "detector": {
            "type": "trt",
            "model_path": "models/yolo11s_fp16_b4.engine",
            "imgsz": 640,
            "conf_floor": 0.10,
            "iou": 0.70,
            "max_det": 500,
            "agnostic_nms": True,
            "device": "cuda:0",
            "preprocess_mode": "gpu",
        }
    }

    det_sct, meta_sct, key_sct = run_sct_eval._resolve_detector(cfg, None)
    assert isinstance(det_sct, _DummyDet)
    assert meta_sct["backend"] == "trt"
    assert key_sct == "0123456789abcdef"
    assert sct_calls[0]["model_path"] == "models/yolo11s_fp16_b4.engine"
    assert sct_calls[0]["preprocess_mode"] == "gpu"

    det_mtmc, meta_mtmc, key_mtmc = run_mtmc_eval._resolve_detector(cfg, None)
    assert isinstance(det_mtmc, _DummyDet)
    assert meta_mtmc["backend"] == "trt"
    assert key_mtmc == "0123456789abcdef"
    assert mtmc_calls[0]["model_path"] == "models/yolo11s_fp16_b4.engine"
    assert mtmc_calls[0]["preprocess_mode"] == "gpu"

    with pytest.raises(ValueError, match="Unsupported detector type"):
        run_sct_eval._resolve_detector({"detector": {"type": "bogus"}}, None)
    with pytest.raises(ValueError, match="Unsupported detector type"):
        run_mtmc_eval._resolve_detector({"detector": {"type": "bogus"}}, None)

    # conf_floor: null -> fallback to conf_thres -> 0.10, and explicit 0.0 is preserved
    sct_calls.clear()
    mtmc_calls.clear()
    cfg_null_thres = {
        "detector": {
            "type": "trt",
            "model_path": "models/yolo11s_fp16_b4.engine",
            "conf_floor": None,
            "conf_thres": 0.25,
        }
    }
    run_sct_eval._resolve_detector(cfg_null_thres, None)
    run_mtmc_eval._resolve_detector(cfg_null_thres, None)
    assert sct_calls[-1]["conf_floor"] == pytest.approx(0.25)
    assert mtmc_calls[-1]["conf_floor"] == pytest.approx(0.25)

    cfg_both_null = {
        "detector": {
            "type": "trt",
            "model_path": "models/yolo11s_fp16_b4.engine",
            "conf_floor": None,
            "conf_thres": None,
        }
    }
    run_sct_eval._resolve_detector(cfg_both_null, None)
    run_mtmc_eval._resolve_detector(cfg_both_null, None)
    assert sct_calls[-1]["conf_floor"] == pytest.approx(0.10)
    assert mtmc_calls[-1]["conf_floor"] == pytest.approx(0.10)

    cfg_zero = {
        "detector": {
            "type": "trt",
            "model_path": "models/yolo11s_fp16_b4.engine",
            "conf_floor": 0.0,
            "conf_thres": 0.25,
        }
    }
    run_sct_eval._resolve_detector(cfg_zero, None)
    assert sct_calls[-1]["conf_floor"] == pytest.approx(0.0)


def test_eval_detector_resolver_shared_helper() -> None:
    """resolve_eval_detector handles lazy dispatch, common kwargs, and null conf_floor."""
    from eval.detector_resolver import resolve_eval_detector

    calls: list[dict[str, Any]] = []

    class _FakeDet:
        def cache_metadata(self) -> dict[str, Any]:
            return {"backend": "fake"}

        def cache_key(self) -> str:
            return "fedcba9876543210"

    def _fake_cls(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return _FakeDet()

    det, meta, key = resolve_eval_detector(
        {"detector": {"type": "trt", "engine_path": "e.engine", "conf_floor": None, "conf_thres": 0.2}},
        None,
        trt_cls=_fake_cls,
    )
    assert isinstance(det, _FakeDet)
    assert meta == {"backend": "fake"}
    assert key == "fedcba9876543210"
    assert calls[0]["conf_floor"] == pytest.approx(0.2)
    assert calls[0]["engine_path"] == "e.engine"


def test_trt_binding_mismatch_and_reid_all_invalid_and_cpu_chunking(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify explicit KeyError/ValueError on output binding mismatch, all-NaN ReID rows, CPU chunking, and device=''."""
    import torch

    from edge.detectors import TrtDetector
    from tracking.reid import TrtReIDEmbedder, create_reid_embedder
    from tracking.reid.embedder import normalize_and_validate_embeddings, preprocess_crops_nchw

    # 1. Binding mismatch raises KeyError in both TrtDetector and TrtReIDEmbedder
    det_meta = _make_meta(output_names=["output0"], max_batch=2)
    bad_det_runner = _FakeTrtRunner(
        det_meta, lambda x: {"wrong_binding": torch.zeros((int(x.shape[0]), 84, 1))}
    )
    det = TrtDetector(imgsz=640, device="cpu", preprocess_mode="cpu", runner=bad_det_runner)
    with pytest.raises(KeyError, match="output0"):
        det.predict_batch([np.zeros((64, 64, 3), dtype=np.uint8)])

    reid_meta = _make_meta(
        model_role="reid",
        input_name="input",
        output_names=["output"],
        max_batch=2,
        spatial_hw=(64, 64),
    )
    bad_reid_runner = _FakeTrtRunner(
        reid_meta, lambda x: {"wrong_output": torch.ones((int(x.shape[0]), 512))}
    )
    reid_emb = TrtReIDEmbedder(
        engine_path="models/reid.engine",
        input_size_hw=(64, 64),
        device="cpu",
        runner=bad_reid_runner,
    )
    crops = [np.full((32, 32, 3), 128, dtype=np.uint8) for _ in range(5)]
    with pytest.raises(KeyError, match="output"):
        reid_emb.extract_batch(crops[:1])

    # 2. All-rows invalid / NaN rows on TrtReIDEmbedder.extract_batch
    def _all_nan_infer(x: Any) -> dict[str, Any]:
        b = int(x.shape[0])
        out = torch.full((b, 512), float("nan"), dtype=torch.float32)
        return {"output": out}

    nan_runner = _FakeTrtRunner(reid_meta, _all_nan_infer, device="cpu")
    nan_emb = TrtReIDEmbedder(
        engine_path="models/reid.engine",
        input_size_hw=(64, 64),
        device="cpu",
        runner=nan_runner,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        nan_out = nan_emb.extract_batch(crops[:3])
    assert nan_out.shape == (3, 512)
    assert np.all(nan_out == 0.0)
    _, valid_mask = normalize_and_validate_embeddings(nan_out, expected_dim=512)
    assert valid_mask.tolist() == [False, False, False]
    assert ErrorCode.CV_MTMC_001.value in caplog.text

    # 3. CPU path slices crops_bgr into micro-batches <= effective_max_batch BEFORE preprocess_crops_nchw
    seen_chunk_lens: list[int] = []

    def _spy_preprocess(chunk_crops: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        seen_chunk_lens.append(len(chunk_crops))
        return preprocess_crops_nchw(chunk_crops, *args, **kwargs)

    ok_runner = _FakeTrtRunner(
        reid_meta, lambda x: {"output": torch.ones((int(x.shape[0]), 512), dtype=torch.float32)}
    )
    chunk_emb = TrtReIDEmbedder(
        engine_path="models/reid.engine",
        input_size_hw=(64, 64),
        max_batch_size=2,
        device="cpu",
        preprocess_mode="cpu",
        runner=ok_runner,
    )
    with monkeypatch.context() as mp:
        mp.setattr("tracking.reid.embedder.preprocess_crops_nchw", _spy_preprocess)
        chunk_out = chunk_emb.extract_batch(crops)
    assert chunk_out.shape == (5, 512)
    assert seen_chunk_lens == [2, 2, 1]

    # Invalid crop raises ValueError in both cpu and gpu modes
    bad_crop = np.zeros((10, 10, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="Crop at index 0"):
        chunk_emb.extract_batch([bad_crop])
    gpu_emb = TrtReIDEmbedder(
        engine_path="models/reid.engine",
        input_size_hw=(64, 64),
        max_batch_size=2,
        device="cpu",
        preprocess_mode="gpu",
        runner=ok_runner,
    )
    with pytest.raises(ValueError, match="Crop at index 0"):
        gpu_emb.extract_batch([bad_crop])

    # 4. create_reid_embedder preserves empty-string device="" instead of rewriting to "cuda:0"
    captured_cfg: dict[str, Any] = {}

    class _SpyTrt(TrtReIDEmbedder):
        def __init__(self, **kwargs: Any) -> None:
            captured_cfg.update(kwargs)

    with monkeypatch.context() as mp:
        mp.setattr("tracking.reid.embedder.TrtReIDEmbedder", _SpyTrt)
        create_reid_embedder({"model_path": "x.engine", "device": ""})
        assert captured_cfg["device"] == ""
        captured_cfg.clear()
        create_reid_embedder({"model_path": "x.engine", "device": None})
        assert captured_cfg["device"] == "cuda:0"


def test_trt_detector_gpu_preprocess_batched_homogeneous_vs_heterogeneous_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU _preprocess_chunk reuses preallocated uint8 buffer without np.stack and preserves padding."""
    import torch

    from edge.detectors import TrtDetector

    gpu_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    meta = _make_meta(max_batch=4)
    runner = _FakeTrtRunner(
        meta,
        lambda x: {"output0": torch.zeros((int(x.shape[0]), 84, 1), device=x.device)},
        device=gpu_device,
    )
    det = TrtDetector(imgsz=640, device=gpu_device, preprocess_mode="gpu", runner=runner)

    rng = np.random.default_rng(123)
    homog_frames = [
        rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8) for _ in range(4)
    ]
    portrait_frames = [
        rng.integers(0, 256, size=(1080, 960, 3), dtype=np.uint8) for _ in range(2)
    ]
    hetero_frames = [
        homog_frames[0],
        rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(540, 960, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8),
    ]

    # Single-frame reference via fallback-sized chunks
    per_frame_tensors: list[np.ndarray] = []
    per_frame_geoms: list[tuple[int, int, int, int, float, float]] = []
    for f in homog_frames:
        t_single, g_single = det._preprocess_chunk([f], torch)
        per_frame_tensors.append(t_single[0].detach().cpu().numpy())
        per_frame_geoms.extend(g_single)
    expected_homog_np = np.stack(per_frame_tensors, axis=0)

    orig_from_numpy = torch.from_numpy
    from_numpy_ndims: list[int] = []
    stack_calls = 0

    def _spy_from_numpy(arr: np.ndarray) -> Any:
        from_numpy_ndims.append(arr.ndim)
        return orig_from_numpy(arr)

    def _spy_stack(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal stack_calls
        stack_calls += 1
        raise AssertionError("np.stack must not be called on homogeneous GPU path")

    with monkeypatch.context() as mp:
        mp.setattr(torch, "from_numpy", _spy_from_numpy)
        mp.setattr(np, "stack", _spy_stack)
        t_homog, geom_homog = det._preprocess_chunk(homog_frames, torch)

    assert stack_calls == 0
    assert from_numpy_ndims == [3, 3, 3, 3]
    assert tuple(t_homog.shape) == (4, 3, 640, 640)
    assert geom_homog == per_frame_geoms
    assert np.allclose(t_homog.detach().cpu().numpy(), expected_homog_np, atol=5e-3)

    # Verify top/bottom border padding is 114.0 / 255.0
    _, _, pad_y, pad_x, _, _ = geom_homog[0]
    pad_val = 114.0 / 255.0
    assert pad_y > 0 and pad_x == 0
    t_homog_cpu = t_homog.detach().cpu().numpy()
    assert np.allclose(t_homog_cpu[:, :, :pad_y, :], pad_val, atol=1e-5)
    assert np.allclose(t_homog_cpu[:, :, 640 - pad_y :, :], pad_val, atol=1e-5)

    # Shape change (portrait 1080x960 has left/right padding instead of top/bottom)
    with monkeypatch.context() as mp:
        mp.setattr(np, "stack", _spy_stack)
        t_portrait, geom_portrait = det._preprocess_chunk(portrait_frames, torch)
    _, _, p_pad_y, p_pad_x, _, _ = geom_portrait[0]
    assert p_pad_y == 0 and p_pad_x > 0
    t_port_cpu = t_portrait.detach().cpu().numpy()
    assert np.allclose(t_port_cpu[:, :, :, :p_pad_x], pad_val, atol=1e-5)
    assert np.allclose(t_port_cpu[:, :, :, 640 - p_pad_x :], pad_val, atol=1e-5)

    # Return to 720x1280 landscape -> padding & values still exact
    t_homog_again, _ = det._preprocess_chunk(homog_frames, torch)
    assert np.allclose(t_homog_again.detach().cpu().numpy(), expected_homog_np, atol=5e-3)

    from_numpy_ndims.clear()
    with monkeypatch.context() as mp:
        mp.setattr(torch, "from_numpy", _spy_from_numpy)
        t_hetero, geom_hetero = det._preprocess_chunk(hetero_frames, torch)

    assert len(from_numpy_ndims) == 4
    assert geom_hetero[0] == geom_homog[0]
    assert np.allclose(
        t_hetero[0].detach().cpu().numpy(),
        t_homog[0].detach().cpu().numpy(),
        atol=5e-3,
    )


def test_trt_detector_postprocess_coco_lookup_cache_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_postprocess_chunk caches COCO-to-canonical lookup tensor per (device, lookup_size)."""
    import torch
    import torchvision.ops as tv_ops

    from edge.detectors import TrtDetector

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    meta = _make_meta(max_batch=2)
    runner = _FakeTrtRunner(meta, lambda _x: {}, device=device)
    det = TrtDetector(imgsz=640, conf_floor=0.10, device=device, preprocess_mode="gpu", runner=runner)

    assert det._coco_lookup_cache == {}

    raw_80 = torch.zeros((2, 84, 4), dtype=torch.float16, device=device)
    raw_80[0, 0:4, 0] = torch.tensor([320.0, 240.0, 80.0, 60.0], dtype=torch.float16, device=device)
    raw_80[0, 4 + 2, 0] = 0.85

    raw_81 = torch.zeros((2, 85, 4), dtype=torch.float16, device=device)
    raw_81[0, 0:4, 0] = torch.tensor([320.0, 240.0, 80.0, 60.0], dtype=torch.float16, device=device)
    raw_81[0, 4 + 2, 0] = 0.85

    geom = [(480, 640, 80, 0, 1.0, 1.0), (480, 640, 80, 0, 1.0, 1.0)]

    orig_full = torch.full
    full_calls: list[tuple[tuple[int, ...], str]] = []

    def _spy_full(size: Any, fill_value: Any, **kwargs: Any) -> Any:
        full_calls.append((tuple(size), str(kwargs.get("device", ""))))
        return orig_full(size, fill_value, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "full", _spy_full)
        out1 = det._postprocess_chunk(raw_80, geom, torch, tv_ops)
        assert len(full_calls) == 1
        cache_key_80 = (str(raw_80.device), 80)
        assert cache_key_80 in det._coco_lookup_cache
        cached_tensor = det._coco_lookup_cache[cache_key_80]

        out2 = det._postprocess_chunk(raw_80, geom, torch, tv_ops)
        assert len(full_calls) == 1
        assert det._coco_lookup_cache[cache_key_80] is cached_tensor

        out3 = det._postprocess_chunk(raw_81, geom, torch, tv_ops)
        assert len(full_calls) == 2
        assert (str(raw_81.device), 81) in det._coco_lookup_cache

    assert out1[0].cls_id.tolist() == [COCO_TO_CANONICAL[2]]
    assert out2[0].cls_id.tolist() == [COCO_TO_CANONICAL[2]]
    assert out3[0].cls_id.tolist() == [COCO_TO_CANONICAL[2]]
    assert np.allclose(out1[0].xyxy, out2[0].xyxy)


def test_trt_detector_postprocess_vectorized_batched_nms_parity() -> None:
    """Vectorized _postprocess_chunk calls tv_ops.batched_nms once and matches per-image reference."""
    import torch
    import torchvision.ops as tv_ops

    from edge.detectors import TrtDetector

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    meta = _make_meta(max_batch=4)
    runner = _FakeTrtRunner(meta, lambda _x: {}, device=device)

    # 4 images:
    # 0: 7 boxes (6 non-overlapping + 1 overlapping truck/car) with max_det=4
    # 1: 0 boxes above conf_floor
    # 2: 3 boxes including out-of-bounds box needing clipping + out-of-scope class
    # 3: 2 boxes (1 valid car, 1 below conf_floor)
    raw = torch.zeros((4, 84, 12), dtype=torch.float16, device=device)

    # Image 0: 6 non-overlapping cars + 1 overlapping truck at anchor 0 + 1 duplicate car
    for a_idx in range(6):
        cx = 80.0 + a_idx * 90.0
        cy = 120.0 + (a_idx % 2) * 180.0
        raw[0, 0:4, a_idx] = torch.tensor([cx, cy, 40.0, 40.0], dtype=torch.float16, device=device)
        raw[0, 4 + 2, a_idx] = 0.90 - a_idx * 0.05  # car -> canonical 2
    # Anchor 6 overlaps anchor 0 as truck (COCO 7 -> canonical 3)
    raw[0, 0:4, 6] = torch.tensor([80.5, 120.5, 40.0, 40.0], dtype=torch.float16, device=device)
    raw[0, 4 + 7, 6] = 0.88
    # Anchor 7 overlaps anchor 0 as car (suppressed in both modes)
    raw[0, 0:4, 7] = torch.tensor([81.0, 121.0, 40.0, 40.0], dtype=torch.float16, device=device)
    raw[0, 4 + 2, 7] = 0.70

    # Image 1: all <= conf_floor (0.10)
    raw[1, 0:4, 0] = torch.tensor([320.0, 320.0, 50.0, 50.0], dtype=torch.float16, device=device)
    raw[1, 4 + 2, 0] = 0.10

    # Image 2: person near left/top edge needing clip, bus, and ignored dog (16)
    raw[2, 0:4, 0] = torch.tensor([10.0, 80.0, 40.0, 40.0], dtype=torch.float16, device=device)
    raw[2, 4 + 0, 0] = 0.82
    raw[2, 0:4, 1] = torch.tensor([500.0, 360.0, 80.0, 60.0], dtype=torch.float16, device=device)
    raw[2, 4 + 5, 1] = 0.77
    raw[2, 0:4, 2] = torch.tensor([250.0, 250.0, 50.0, 50.0], dtype=torch.float16, device=device)
    raw[2, 4 + 16, 2] = 0.99

    # Image 3: 1 valid motorcycle (3 -> 5) and 1 low-conf box
    raw[3, 0:4, 0] = torch.tensor([300.0, 300.0, 60.0, 50.0], dtype=torch.float16, device=device)
    raw[3, 4 + 3, 0] = 0.65
    raw[3, 0:4, 1] = torch.tensor([120.0, 120.0, 30.0, 30.0], dtype=torch.float16, device=device)
    raw[3, 4 + 1, 1] = 0.05

    geom_list = [
        (1080, 1920, 140, 0, 640 / 1920, 640 / 1920),
        (1080, 1920, 140, 0, 640 / 1920, 640 / 1920),
        (480, 640, 80, 0, 1.0, 1.0),
        (720, 1280, 140, 0, 0.5, 0.5),
    ]

    class _NoBatchTvOps:
        """Reference tv_ops lacking batched_nms to compute per-image reference outputs."""

        @staticmethod
        def nms(boxes: Any, scores: Any, iou: float) -> Any:
            return tv_ops.nms(boxes, scores, iou)

    class _SpyTvOps:
        def __init__(self) -> None:
            self.batched_nms_calls = 0
            self.nms_calls = 0

        def batched_nms(self, boxes: Any, scores: Any, idxs: Any, iou: float) -> Any:
            self.batched_nms_calls += 1
            return tv_ops.batched_nms(boxes, scores, idxs, iou)

        def nms(self, boxes: Any, scores: Any, iou: float) -> Any:
            self.nms_calls += 1
            return tv_ops.nms(boxes, scores, iou)

    for agnostic in (True, False):
        det = TrtDetector(
            imgsz=640,
            conf_floor=0.10,
            iou=0.70,
            max_det=4,
            agnostic_nms=agnostic,
            device=device,
            preprocess_mode="gpu",
            runner=runner,
        )
        spy_ops = _SpyTvOps()
        vec_out = det._postprocess_chunk(raw, geom_list, torch, spy_ops)

        assert spy_ops.batched_nms_calls == 1
        assert spy_ops.nms_calls == 0

        # Compute per-image reference using exact per-image loop semantics
        ref_out = []
        for idx, geom in enumerate(geom_list):
            if agnostic:
                ref_out.extend(det._postprocess_chunk(raw[idx : idx + 1], [geom], torch, _NoBatchTvOps()))
            else:
                ref_out.extend(det._postprocess_chunk(raw[idx : idx + 1], [geom], torch, tv_ops))

        assert len(vec_out) == 4
        assert len(vec_out[0].xyxy) == 4  # enforced max_det=4
        assert len(vec_out[1].xyxy) == 0  # 0 above-threshold boxes
        if agnostic:
            # Anchor 6 (truck, 0.88) suppressed by anchor 0 (car, 0.90)
            assert COCO_TO_CANONICAL[7] not in vec_out[0].cls_id.tolist()
        else:
            # Anchor 6 (truck, 0.88) survives alongside anchor 0 (car, 0.90)
            assert COCO_TO_CANONICAL[7] in vec_out[0].cls_id.tolist()

        for v_det, r_det in zip(vec_out, ref_out, strict=True):
            assert np.array_equal(v_det.cls_id, r_det.cls_id)
            assert np.allclose(v_det.conf, r_det.conf, atol=1e-6)
            assert np.allclose(v_det.xyxy, r_det.xyxy, atol=1e-4)


def test_trt_detector_gpu_u8_buf_grows_on_batch_increase_same_hw() -> None:
    """_preprocess_chunk grows _gpu_u8_buf cleanly when batch size increases 2 -> 4 on same (H, W)."""
    import torch

    from edge.detectors import TrtDetector

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    meta = _make_meta(max_batch=4)
    runner = _FakeTrtRunner(meta, lambda _x: {}, device=device)
    det = TrtDetector(imgsz=640, device=device, preprocess_mode="gpu", runner=runner)

    rng = np.random.default_rng(77)
    frames_4 = [rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8) for _ in range(4)]

    t2, g2 = det._preprocess_chunk(frames_4[:2], torch)
    assert det._gpu_u8_buf is not None
    assert tuple(det._gpu_u8_buf.shape) == (2, 480, 640, 3)
    assert tuple(t2.shape) == (2, 3, 640, 640)
    assert len(g2) == 2

    t4, g4 = det._preprocess_chunk(frames_4, torch)
    assert tuple(det._gpu_u8_buf.shape) == (4, 480, 640, 3)
    assert tuple(t4.shape) == (4, 3, 640, 640)
    assert len(g4) == 4
    assert np.allclose(t4[:2].detach().cpu().numpy(), t2.detach().cpu().numpy(), atol=1e-5)

    for idx in (2, 3):
        t_single, _ = det._preprocess_chunk([frames_4[idx]], torch)
        assert np.allclose(t4[idx].detach().cpu().numpy(), t_single[0].detach().cpu().numpy(), atol=5e-3)


def test_trt_detector_postprocess_huge_coords_and_dense_batch_no_starvation() -> None:
    """Vectorized _postprocess_chunk resists huge finite coords and >_MAX_NMS_BOXES without starving sibling images."""
    import torch
    import torchvision.ops as tv_ops

    from edge.detectors import TrtDetector
    from edge.detectors.trt_detector import _MAX_NMS_BOXES

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    meta = _make_meta(max_batch=2)
    runner = _FakeTrtRunner(meta, lambda _x: {}, device=device)
    geom_list = [(480, 640, 80, 0, 1.0, 1.0), (480, 640, 80, 0, 1.0, 1.0)]

    class _NoBatchTvOps:
        @staticmethod
        def nms(boxes: Any, scores: Any, iou: float) -> Any:
            return tv_ops.nms(boxes, scores, iou)

    # 1. Huge diverging finite coords (>= 10000) in two different batch elements must NOT collide in batched_nms
    raw_huge = torch.zeros((2, 84, 2), dtype=torch.float32, device=device)
    raw_huge[0, 0:4, 0] = torch.tensor([1e12, 1e12, 40.0, 40.0], dtype=torch.float32, device=device)
    raw_huge[0, 4 + 2, 0] = 0.95
    raw_huge[1, 0:4, 0] = torch.tensor([1e12, 1e12, 40.0, 40.0], dtype=torch.float32, device=device)
    raw_huge[1, 4 + 2, 0] = 0.85

    for agnostic in (True, False):
        det = TrtDetector(
            imgsz=640,
            conf_floor=0.10,
            iou=0.70,
            max_det=10,
            agnostic_nms=agnostic,
            device=device,
            preprocess_mode="gpu",
            runner=runner,
        )
        vec_huge = det._postprocess_chunk(raw_huge, geom_list, torch, tv_ops)
        assert len(vec_huge[0].xyxy) == 1
        assert len(vec_huge[1].xyxy) == 1
        ref_huge = [
            det._postprocess_chunk(
                raw_huge[idx : idx + 1], [geom], torch, _NoBatchTvOps() if agnostic else tv_ops
            )[0]
            for idx, geom in enumerate(geom_list)
        ]
        for v_det, r_det in zip(vec_huge, ref_huge, strict=True):
            assert np.array_equal(v_det.cls_id, r_det.cls_id)
            assert np.allclose(v_det.conf, r_det.conf, atol=1e-6)
            assert np.allclose(v_det.xyxy, r_det.xyxy, atol=1e-4)

    # 2. >_MAX_NMS_BOXES high-scoring boxes in image 0 must NOT starve image 1
    num_anchors = _MAX_NMS_BOXES * 2 + 10
    raw_dense = torch.zeros((2, 84, num_anchors), dtype=torch.float32, device=device)
    raw_dense[0, 0, :] = 320.0
    raw_dense[0, 1, :] = 320.0
    raw_dense[0, 2, :] = 20.0
    raw_dense[0, 3, :] = 20.0
    raw_dense[0, 4 + 2, :] = 0.90

    raw_dense[1, 0:4, 0] = torch.tensor([200.0, 200.0, 40.0, 40.0], dtype=torch.float32, device=device)
    raw_dense[1, 4 + 2, 0] = 0.50

    det_dense = TrtDetector(
        imgsz=640,
        conf_floor=0.10,
        iou=0.70,
        max_det=10,
        agnostic_nms=True,
        device=device,
        preprocess_mode="gpu",
        runner=runner,
    )
    vec_dense = det_dense._postprocess_chunk(raw_dense, geom_list, torch, tv_ops)
    ref_dense = [
        det_dense._postprocess_chunk(raw_dense[idx : idx + 1], [geom], torch, _NoBatchTvOps())[0]
        for idx, geom in enumerate(geom_list)
    ]
    assert len(vec_dense[1].xyxy) == 1
    for v_det, r_det in zip(vec_dense, ref_dense, strict=True):
        assert np.array_equal(v_det.cls_id, r_det.cls_id)
        assert np.allclose(v_det.conf, r_det.conf, atol=1e-6)
        assert np.allclose(v_det.xyxy, r_det.xyxy, atol=1e-4)

    # 3. Negative coords (partially entering border and off-canvas) must shift >= 0 before batched_nms
    # so neither sibling images nor distinct classes suppress each other, while output stays clipped.
    recorded_batched_boxes: list[Any] = []

    class _SpyTvOps:
        @staticmethod
        def batched_nms(boxes: Any, scores: Any, idxs: Any, iou: float) -> Any:
            recorded_batched_boxes.append(boxes.detach().cpu().clone())
            return tv_ops.batched_nms(boxes, scores, idxs, iou)

        @staticmethod
        def nms(boxes: Any, scores: Any, iou: float) -> Any:
            return tv_ops.nms(boxes, scores, iou)

    geom_neg = [(640, 640, 0, 0, 1.0, 1.0), (640, 640, 0, 0, 1.0, 1.0)]
    raw_neg = torch.zeros((2, 84, 2), dtype=torch.float32, device=device)
    # xyxy = [-250, -250, 50, 50] -> cx=-100, cy=-100, w=300, h=300
    raw_neg[0, 0:4, 0] = torch.tensor([-100.0, -100.0, 300.0, 300.0], dtype=torch.float32, device=device)
    raw_neg[0, 4 + 2, 0] = 0.90  # car (canonical 0)
    raw_neg[1, 0:4, 0] = torch.tensor([-100.0, -100.0, 300.0, 300.0], dtype=torch.float32, device=device)
    raw_neg[1, 4 + 2, 0] = 0.80  # car (canonical 0)
    raw_neg[1, 0:4, 1] = torch.tensor([-100.0, -100.0, 300.0, 300.0], dtype=torch.float32, device=device)
    raw_neg[1, 4 + 0, 1] = 0.75  # person (canonical 2)

    for agnostic, exp_img1_len in ((True, 1), (False, 2)):
        recorded_batched_boxes.clear()
        det_neg = TrtDetector(
            imgsz=640,
            conf_floor=0.10,
            iou=0.50,
            max_det=10,
            agnostic_nms=agnostic,
            device=device,
            preprocess_mode="gpu",
            runner=runner,
        )
        out_neg = det_neg._postprocess_chunk(raw_neg, geom_neg, torch, _SpyTvOps())
        assert len(recorded_batched_boxes) == 1
        assert float(recorded_batched_boxes[0].min().item()) >= 0.0
        assert len(out_neg[0].xyxy) == 1
        assert len(out_neg[1].xyxy) == exp_img1_len
        assert np.allclose(out_neg[0].xyxy[0], np.array([0.0, 0.0, 50.0, 50.0], dtype=np.float32), atol=1e-4)
        for box in out_neg[1].xyxy:
            assert np.allclose(box, np.array([0.0, 0.0, 50.0, 50.0], dtype=np.float32), atol=1e-4)

    # Off-canvas boxes with max <= -1 must not cross-suppress across batch elements
    raw_off = torch.zeros((2, 84, 1), dtype=torch.float32, device=device)
    # xyxy = [-1280, -1280, -1, -1] -> cx=-640.5, cy=-640.5, w=1279.0, h=1279.0
    raw_off[0, 0:4, 0] = torch.tensor([-640.5, -640.5, 1279.0, 1279.0], dtype=torch.float32, device=device)
    raw_off[0, 4 + 2, 0] = 0.90
    raw_off[1, 0:4, 0] = torch.tensor([-640.5, -640.5, 1279.0, 1279.0], dtype=torch.float32, device=device)
    raw_off[1, 4 + 2, 0] = 0.85
    recorded_batched_boxes.clear()
    det_off = TrtDetector(
        imgsz=640,
        conf_floor=0.10,
        iou=0.70,
        max_det=10,
        agnostic_nms=True,
        device=device,
        preprocess_mode="gpu",
        runner=runner,
    )
    out_off = det_off._postprocess_chunk(raw_off, geom_neg, torch, _SpyTvOps())
    assert len(recorded_batched_boxes) == 1
    assert float(recorded_batched_boxes[0].min().item()) >= 0.0
    assert len(out_off[0].xyxy) == 1
    assert len(out_off[1].xyxy) == 1
    assert np.allclose(out_off[0].xyxy[0], np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32), atol=1e-4)
    assert np.allclose(out_off[1].xyxy[0], np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32), atol=1e-4)

    # Non-agnostic fallback (> _MAX_NMS_BOXES) with different classes on [-250, -250, 50, 50]
    raw_fb_neg = torch.zeros((1, 84, _MAX_NMS_BOXES + 2), dtype=torch.float32, device=device)
    raw_fb_neg[0, 0:4, 0] = torch.tensor([-100.0, -100.0, 300.0, 300.0], dtype=torch.float32, device=device)
    raw_fb_neg[0, 4 + 2, 0] = 0.90  # car (canonical 0)
    raw_fb_neg[0, 0:4, 1] = torch.tensor([-100.0, -100.0, 300.0, 300.0], dtype=torch.float32, device=device)
    raw_fb_neg[0, 4 + 0, 1] = 0.85  # person (canonical 2)
    raw_fb_neg[0, 0, 2:] = 310.0
    raw_fb_neg[0, 1, 2:] = 310.0
    raw_fb_neg[0, 2, 2:] = 20.0
    raw_fb_neg[0, 3, 2:] = 20.0
    raw_fb_neg[0, 4 + 2, 2:] = 0.20

    recorded_batched_boxes.clear()
    det_fb_neg = TrtDetector(
        imgsz=640,
        conf_floor=0.10,
        iou=0.50,
        max_det=10,
        agnostic_nms=False,
        device=device,
        preprocess_mode="gpu",
        runner=_FakeTrtRunner(_make_meta(max_batch=1), lambda _x: {}, device=device),
    )
    out_fb_neg = det_fb_neg._postprocess_chunk(raw_fb_neg, [geom_neg[0]], torch, _SpyTvOps())
    assert len(recorded_batched_boxes) == 1
    assert float(recorded_batched_boxes[0].min().item()) >= 0.0
    assert len(out_fb_neg[0].xyxy) == 3  # car@[-250..50], person@[-250..50], plus 1 survivor at [300..320]
    assert set(out_fb_neg[0].cls_id[:2].tolist()) == {0, 2}
    assert np.allclose(out_fb_neg[0].xyxy[0], np.array([0.0, 0.0, 50.0, 50.0], dtype=np.float32), atol=1e-4)
    assert np.allclose(out_fb_neg[0].xyxy[1], np.array([0.0, 0.0, 50.0, 50.0], dtype=np.float32), atol=1e-4)


def test_config_and_batch_validation_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate max_batch_size>=1, extract_detector_common_kwargs, detector: null, and create_reid_embedder nulls."""
    from edge.detectors import TrtDetector
    from edge.detectors.base import extract_detector_common_kwargs
    from eval.detector_resolver import resolve_eval_detector
    from tracking.reid import TrtReIDEmbedder, create_reid_embedder

    # 1. TrtDetector & TrtReIDEmbedder reject max_batch_size=0 (runner & arg)
    zero_meta = _make_meta(max_batch=0)
    zero_runner = _FakeTrtRunner(zero_meta, lambda _x: {}, device="cpu")
    with pytest.raises(ValueError, match="max_batch_size"):
        TrtDetector(imgsz=640, device="cpu", preprocess_mode="cpu", runner=zero_runner)

    ok_reid_meta = _make_meta(model_role="reid", max_batch=4, spatial_hw=(256, 256))
    ok_reid_runner = _FakeTrtRunner(ok_reid_meta, lambda _x: {}, device="cpu")
    with pytest.raises(ValueError, match="max_batch_size"):
        TrtReIDEmbedder(engine_path="x.engine", max_batch_size=0, device="cpu", runner=ok_reid_runner)

    zero_reid_runner = _FakeTrtRunner(
        _make_meta(model_role="reid", max_batch=0, spatial_hw=(256, 256)),
        lambda _x: {},
        device="cpu",
    )
    with pytest.raises(ValueError, match="max_batch_size"):
        TrtReIDEmbedder(engine_path="x.engine", max_batch_size=4, device="cpu", runner=zero_reid_runner)

    # 2. extract_detector_common_kwargs rejects bool/str for numeric/bool fields while allowing int->float
    with pytest.raises((TypeError, ValueError)):
        extract_detector_common_kwargs({"conf_floor": True})
    with pytest.raises((TypeError, ValueError)):
        extract_detector_common_kwargs({"conf_floor": "0.2"})
    with pytest.raises((TypeError, ValueError)):
        extract_detector_common_kwargs({"iou": False})
    with pytest.raises((TypeError, ValueError)):
        extract_detector_common_kwargs({"imgsz": True})
    with pytest.raises((TypeError, ValueError)):
        extract_detector_common_kwargs({"max_det": "500"})
    with pytest.raises((TypeError, ValueError)):
        extract_detector_common_kwargs({"agnostic_nms": "false"})

    valid_common = extract_detector_common_kwargs({"conf_floor": 0, "iou": 1, "imgsz": 640, "max_det": 100})
    assert valid_common["conf_floor"] == 0.0
    assert valid_common["iou"] == 1.0

    # 3. resolve_eval_detector handles detector: null
    calls: list[dict[str, Any]] = []

    class _FakeDet:
        def cache_metadata(self) -> dict[str, Any]:
            return {"backend": "fake"}

        def cache_key(self) -> str:
            return "0123456789abcdef"

    def _fake_ultra(**kwargs: Any) -> _FakeDet:
        calls.append(kwargs)
        return _FakeDet()

    det_null, meta_null, _ = resolve_eval_detector({"detector": None}, None, ultralytics_cls=_fake_ultra)
    assert isinstance(det_null, _FakeDet)
    assert meta_null["backend"] == "fake"
    assert calls[0]["model_path"] == "models/yolo11s.pt"

    # 4. create_reid_embedder handles mean: null, std: null, preprocess_mode: null and rejects input_size_hw: "256"
    captured: dict[str, Any] = {}

    class _SpyTrtReID(TrtReIDEmbedder):
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    with monkeypatch.context() as mp:
        mp.setattr("tracking.reid.embedder.TrtReIDEmbedder", _SpyTrtReID)
        create_reid_embedder(
            {
                "backend": "trt",
                "engine_path": "x.engine",
                "mean": None,
                "std": None,
                "preprocess_mode": None,
            }
        )
    assert captured["mean"] == (0.485, 0.456, 0.406)
    assert captured["std"] == (0.229, 0.224, 0.225)
    assert captured["preprocess_mode"] == "cpu"

    with pytest.raises((TypeError, ValueError)):
        create_reid_embedder({"backend": "trt", "engine_path": "x.engine", "input_size_hw": "256"})
    with pytest.raises((TypeError, ValueError)):
        create_reid_embedder({"backend": "trt", "engine_path": "x.engine", "mean": "0.5"})
    with pytest.raises((TypeError, ValueError)):
        create_reid_embedder({"backend": "trt", "engine_path": "x.engine", "std": "0.2"})


