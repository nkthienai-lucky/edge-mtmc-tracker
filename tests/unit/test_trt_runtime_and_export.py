"""Unit tests for common.trt_runtime and ops.export_trt (TensorRT 10.x runtime & export CLI)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from common.errors import AppError, ErrorCode


def _write_engine_and_meta(
    tmp_path: Path,
    *,
    engine_bytes: bytes = b"fake-trt-engine-bytes",
    sm_capability: str = "12.0",
    trt_version: str = "10.16.1.11",
    override_sha: str | None = None,
    precision: str = "fp16",
) -> tuple[Path, Path]:
    engine_path = tmp_path / "model.engine"
    engine_path.write_bytes(engine_bytes)
    sha = override_sha or hashlib.sha256(engine_bytes).hexdigest()
    meta_path = tmp_path / "model.engine.meta.json"
    meta = {
        "schema_version": "1.0",
        "model_role": "detect",
        "precision": precision,
        "trt_version": trt_version,
        "sm_capability": sm_capability,
        "onnx_sha256": "0" * 64,
        "engine_sha256": sha,
        "input_name": "images",
        "output_names": ["output0"],
        "input_shapes": {
            "min": [1, 3, 640, 640],
            "opt": [4, 3, 640, 640],
            "max": [4, 3, 640, 640],
        },
        "preprocess": {"imgsz": 640, "to_rgb": True, "scale": 1.0 / 255.0},
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return engine_path, meta_path


class _FakeDataType:
    FLOAT = "FLOAT"
    HALF = "HALF"
    INT32 = "INT32"
    INT64 = "INT64"
    UINT8 = "UINT8"
    BOOL = "BOOL"
    INT8 = "INT8"


class _FakeLayerType:
    CONVOLUTION = "CONVOLUTION"
    DECONVOLUTION = "DECONVOLUTION"
    ACTIVATION = "ACTIVATION"
    SOFTMAX = "SOFTMAX"
    SHAPE = "SHAPE"
    GATHER = "GATHER"
    SLICE = "SLICE"
    CONSTANT = "CONSTANT"
    CONCATENATION = "CONCATENATION"
    SHUFFLE = "SHUFFLE"


def test_common_trt_runtime_lazy_imports() -> None:
    """Importing common, common.schemas, and common.trt_runtime must not load heavy libs."""
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys, common, common.schemas, common.trt_runtime; "
        "heavy = [m for m in ('tensorrt', 'torch', 'torchvision', 'cv2') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_trt_runner_validates_meta_checksum_and_sm_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TrtEngineRunner fails closed with CV_MODEL_002 on missing/corrupt files and CV_MODEL_001 on arch/version mismatch."""
    import torch

    from common.trt_runtime import TrtEngineRunner

    # 1. Missing engine file -> CV_MODEL_002
    with pytest.raises(AppError) as exc_missing:
        TrtEngineRunner(tmp_path / "does_not_exist.engine")
    assert exc_missing.value.code is ErrorCode.CV_MODEL_002

    # 2. Missing sidecar meta file -> CV_MODEL_002
    engine_only = tmp_path / "only.engine"
    engine_only.write_bytes(b"abc")
    with pytest.raises(AppError) as exc_no_meta:
        TrtEngineRunner(engine_only)
    assert exc_no_meta.value.code is ErrorCode.CV_MODEL_002

    # 3. Corrupted / mismatched engine SHA-256 -> CV_MODEL_002
    bad_sha_engine, _ = _write_engine_and_meta(tmp_path, override_sha="deadbeef" * 8)
    with pytest.raises(AppError) as exc_sha:
        TrtEngineRunner(bad_sha_engine)
    assert exc_sha.value.code is ErrorCode.CV_MODEL_002

    # Mock CUDA + fake TRT for SM / TRT major version mismatch checks
    fake_trt = SimpleNamespace(
        __version__="10.16.1.11",
        DataType=_FakeDataType,
        Logger=SimpleNamespace(WARNING="WARNING"),
    )
    monkeypatch.setattr("common.trt_runtime._import_tensorrt", lambda: fake_trt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (12, 0))

    # 4. SM capability mismatch ("8.9" vs (12, 0)) -> CV_MODEL_001
    sm_engine, _ = _write_engine_and_meta(tmp_path, sm_capability="8.9")
    with pytest.raises(AppError) as exc_sm:
        TrtEngineRunner(sm_engine)
    assert exc_sm.value.code is ErrorCode.CV_MODEL_001

    # 5. TRT major version mismatch ("9.3.0.1" vs "10.16.1.11") -> CV_MODEL_001
    ver_engine, _ = _write_engine_and_meta(tmp_path, sm_capability="12.0", trt_version="9.3.0.1")
    with pytest.raises(AppError) as exc_ver:
        TrtEngineRunner(ver_engine)
    assert exc_ver.value.code is ErrorCode.CV_MODEL_001


def test_trt_runner_execution_sequence_with_fake_trt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify TRT 10 tensor-address execution sequence, explicit dtype mapping, and singleton logger."""
    import torch

    import common.trt_runtime as trt_rt

    # Reset singleton logger for test isolation
    monkeypatch.setattr(trt_rt, "_TRT_LOGGER", None)

    calls: list[tuple[str, object]] = []
    logger_inits: list[object] = []

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...], dtype: object, data_ptr_val: int = 1000) -> None:
            self.shape = tuple(shape)
            self.dtype = dtype
            self._ptr = data_ptr_val
            self._contiguous = True

        def numel(self) -> int:
            prod = 1
            for d in self.shape:
                prod *= d
            return prod

        def is_contiguous(self) -> bool:
            return self._contiguous

        def contiguous(self) -> FakeTensor:
            return self

        def to(self, *, device: object = None, dtype: object = None) -> FakeTensor:
            new_dtype = dtype if dtype is not None else self.dtype
            return FakeTensor(self.shape, new_dtype, self._ptr + 1)

        def view(self, *shape: int | tuple[int, ...]) -> FakeTensor:
            if len(shape) == 1 and isinstance(shape[0], tuple):
                return FakeTensor(shape[0], self.dtype, self._ptr)
            if len(shape) == 1 and shape[0] == -1:
                return FakeTensor((self.numel(),), self.dtype, self._ptr)
            return FakeTensor(tuple(int(d) for d in shape), self.dtype, self._ptr)

        def __getitem__(self, item: slice) -> FakeTensor:
            assert isinstance(item, slice)
            stop = item.stop if item.stop is not None else self.numel()
            return FakeTensor((stop,), self.dtype, self._ptr)

        def data_ptr(self) -> int:
            return self._ptr

        def clone(self) -> FakeTensor:
            return FakeTensor(self.shape, self.dtype, self._ptr + 100)

    class FakeContext:
        def __init__(self) -> None:
            self._batch = 1

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            calls.append(("set_input_shape", (name, shape)))
            self._batch = shape[0]
            return True

        def get_tensor_shape(self, name: str) -> tuple[int, ...]:
            calls.append(("get_tensor_shape", name))
            if name == "output0":
                return (self._batch, 84, 8400)
            raise KeyError(name)

        def set_tensor_address(self, name: str, ptr: int) -> bool:
            calls.append(("set_tensor_address", (name, ptr)))
            return True

        def execute_async_v3(self, *, stream_handle: int) -> bool:
            calls.append(("execute_async_v3", stream_handle))
            return True

    class FakeEngine:
        def get_tensor_dtype(self, name: str) -> str:
            if name == "images":
                return _FakeDataType.HALF
            if name == "output0":
                return _FakeDataType.FLOAT
            raise KeyError(name)

        def create_execution_context(self) -> FakeContext:
            return FakeContext()

    class FakeRuntime:
        def __init__(self, logger: object) -> None:
            self.logger = logger

        def deserialize_cuda_engine(self, data: bytes) -> FakeEngine:
            assert data == b"fake-trt-engine-bytes"
            return FakeEngine()

    class FakeLogger:
        WARNING = "WARNING"

        def __init__(self, level: object) -> None:
            logger_inits.append(level)

    fake_trt = SimpleNamespace(
        __version__="10.16.1.11",
        DataType=_FakeDataType,
        Logger=FakeLogger,
        Runtime=FakeRuntime,
    )

    class FakeStream:
        cuda_stream = 777

        def synchronize(self) -> None:
            calls.append(("stream_synchronize", 777))

    monkeypatch.setattr(trt_rt, "_import_tensorrt", lambda: fake_trt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (12, 0))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream())
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype=None, device=None: FakeTensor(tuple(shape), dtype, 9000),
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=None, device=None: FakeTensor(tuple(shape), dtype, 8000),
    )

    # Explicit dtype map rejects unsupported dtype instead of falling back to trt.nptype
    assert trt_rt._trt_dtype_to_torch(_FakeDataType.FLOAT, torch, fake_trt) is torch.float32
    assert trt_rt._trt_dtype_to_torch(_FakeDataType.HALF, torch, fake_trt) is torch.float16
    assert trt_rt._trt_dtype_to_torch(_FakeDataType.INT32, torch, fake_trt) is torch.int32
    assert trt_rt._trt_dtype_to_torch(_FakeDataType.INT64, torch, fake_trt) is torch.int64
    assert trt_rt._trt_dtype_to_torch(_FakeDataType.UINT8, torch, fake_trt) is torch.uint8
    assert trt_rt._trt_dtype_to_torch(_FakeDataType.BOOL, torch, fake_trt) is torch.bool
    assert trt_rt._trt_dtype_to_torch(_FakeDataType.INT8, torch, fake_trt) is torch.int8
    with pytest.raises(ValueError, match="Unsupported TensorRT DataType"):
        trt_rt._trt_dtype_to_torch("BF16_UNKNOWN", torch, fake_trt)

    engine_path, _ = _write_engine_and_meta(tmp_path)
    runner1 = trt_rt.TrtEngineRunner(engine_path, device="cuda:0")
    runner2 = trt_rt.TrtEngineRunner(engine_path, device="cuda:0")

    # Logger is a process-lifetime singleton
    assert len(logger_inits) == 1
    assert runner1.input_name == "images"
    assert runner1.input_dtype is torch.float16
    assert runner1.max_batch_size == 4
    assert runner2.max_batch_size == 4

    calls.clear()
    fake_input = FakeTensor((2, 3, 640, 640), torch.float32, 4242)
    outputs = runner1.infer(fake_input)
    assert "output0" in outputs
    assert outputs["output0"].shape == (2, 84, 8400)
    assert outputs["output0"].dtype is torch.float32

    call_names = [name for name, _ in calls]
    assert call_names == [
        "set_input_shape",
        "get_tensor_shape",
        "set_tensor_address",
        "set_tensor_address",
        "execute_async_v3",
        "stream_synchronize",
    ]
    assert calls[0] == ("set_input_shape", ("images", (2, 3, 640, 640)))
    assert calls[4] == ("execute_async_v3", 777)

    # Warmup runs infer at opt shape (4, 3, 640, 640)
    calls.clear()
    runner1.warmup()
    assert calls[0] == ("set_input_shape", ("images", (4, 3, 640, 640)))

    # CUDA OOM during infer calls empty_cache() and raises CV_MODEL_003
    cache_emptied = False

    def _fake_empty_cache() -> None:
        nonlocal cache_emptied
        cache_emptied = True

    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)
    monkeypatch.setattr(
        runner1._context,
        "execute_async_v3",
        lambda *, stream_handle: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("CUDA OOM")),
    )
    with pytest.raises(AppError) as exc_oom:
        runner1.infer(fake_input)
    assert exc_oom.value.code is ErrorCode.CV_MODEL_003
    assert cache_emptied is True

    # read_gpu_device_vram_mb uses torch.cuda.mem_get_info()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx=0: (2048 * 1024 * 1024, 8192 * 1024 * 1024))
    assert trt_rt.read_gpu_device_vram_mb(0) == pytest.approx(6144.0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert trt_rt.read_gpu_device_vram_mb(0) == 0.0


def test_export_trt_calib_discovery_head_regex_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 500-img calib cap, /model.23 regex + layer.type filtering, 0-layer error, and CLI flags."""
    from ops.export_trt import (
        DEFAULT_HEAD_FP16_PATTERN,
        discover_calibration_images,
        parse_args,
        select_head_fp16_layers,
    )

    # 1. Calibration image discovery is deterministic and caps at 500
    calib_dir = tmp_path / "calib"
    (calib_dir / "seq_a").mkdir(parents=True)
    (calib_dir / "seq_b").mkdir(parents=True)
    for idx in range(300):
        (calib_dir / "seq_a" / f"img_{idx:04d}.jpg").write_bytes(b"jpg")
    for idx in range(300):
        (calib_dir / "seq_b" / f"img_{idx:04d}.png").write_bytes(b"png")
    (calib_dir / "seq_b" / "notes.txt").write_text("ignore", encoding="utf-8")

    sampled_1 = discover_calibration_images(calib_dir, max_images=500)
    sampled_2 = discover_calibration_images(calib_dir, max_images=500)
    assert len(sampled_1) == 500
    assert sampled_1 == sampled_2
    assert all(p.suffix.lower() in {".jpg", ".png"} for p in sampled_1)

    # 2. Head FP16 regex + layer.type filter skips SHAPE/GATHER/SLICE/CONCATENATION/SHUFFLE
    class FakeOutputTensor:
        def __init__(self, dtype: str) -> None:
            self.dtype = dtype

    class FakeLayer:
        def __init__(self, name: str, layer_type: str, out_dtype: str = _FakeDataType.FLOAT) -> None:
            self.name = name
            self.type = layer_type
            self.num_outputs = 1
            self._out = FakeOutputTensor(out_dtype)

        def get_output(self, idx: int) -> FakeOutputTensor:
            assert idx == 0
            return self._out

    class FakeNetwork:
        def __init__(self, layers: list[FakeLayer]) -> None:
            self._layers = layers
            self.num_layers = len(layers)

        def get_layer(self, idx: int) -> FakeLayer:
            return self._layers[idx]

    monkeypatch.setattr("ops.export_trt._import_tensorrt", lambda: SimpleNamespace(LayerType=_FakeLayerType, DataType=_FakeDataType))

    layers = [
        FakeLayer("/model.23/cv2.0/cv2.0.2/Conv", _FakeLayerType.CONVOLUTION),
        FakeLayer("/model.23/dfl/Softmax", _FakeLayerType.SOFTMAX),
        FakeLayer("/model.23/dfl/conv/Conv", _FakeLayerType.CONVOLUTION),
        FakeLayer("/model.23/Sigmoid", _FakeLayerType.ACTIVATION),
        # Must NOT match: nested /conv/ inside cv2 or non-compute SHAPE/GATHER/SLICE/CONCAT/SHUFFLE
        FakeLayer("/model.23/cv2.0/conv/Conv", _FakeLayerType.CONVOLUTION),
        FakeLayer("/model.23/Shape", _FakeLayerType.SHAPE, _FakeDataType.INT64),
        FakeLayer("/model.23/Gather", _FakeLayerType.GATHER, _FakeDataType.INT64),
        FakeLayer("/model.23/Slice", _FakeLayerType.SLICE, _FakeDataType.INT32),
        FakeLayer("/model.23/Concat", _FakeLayerType.CONCATENATION, _FakeDataType.FLOAT),
        FakeLayer("/model.23/Reshape", _FakeLayerType.SHUFFLE, _FakeDataType.FLOAT),
        # Even if name matched Sigmoid, integer output or SHUFFLE type must be skipped
        FakeLayer("/model.23/Sigmoid_int", _FakeLayerType.SHUFFLE, _FakeDataType.INT32),
        # Backbone layer must not match
        FakeLayer("/model.10/cv1/Conv", _FakeLayerType.CONVOLUTION),
    ]
    selected = select_head_fp16_layers(FakeNetwork(layers), DEFAULT_HEAD_FP16_PATTERN)
    assert [layer.name for layer in selected] == [
        "/model.23/cv2.0/cv2.0.2/Conv",
        "/model.23/dfl/Softmax",
        "/model.23/dfl/conv/Conv",
        "/model.23/Sigmoid",
    ]

    # Raises ValueError if 0 layers match
    with pytest.raises(ValueError, match="0 layers matched"):
        select_head_fp16_layers(
            FakeNetwork([FakeLayer("/model.10/cv1/Conv", _FakeLayerType.CONVOLUTION)]),
            DEFAULT_HEAD_FP16_PATTERN,
        )

    # 3. CLI parser accepts both detect + int8 + mixed head and reid + fp16
    detect_args = parse_args(
        [
            "--task",
            "detect",
            "--weights",
            "models/yolo11s.pt",
            "--onnx-out",
            "models/yolo11s_b4.onnx",
            "--engine-out",
            "models/yolo11s_int8_b4.engine",
            "--precision",
            "int8",
            "--mixed-precision-head-fp16",
        ]
    )
    assert detect_args.task == "detect"
    assert detect_args.precision == "int8"
    assert detect_args.mixed_precision_head_fp16 is True
    assert detect_args.max_calib_images == 500

    reid_args = parse_args(
        [
            "--task",
            "reid",
            "--onnx",
            "models/resnet34_veri776.onnx",
            "--engine-out",
            "models/resnet34_veri776_fp16.engine",
            "--precision",
            "fp16",
        ]
    )
    assert reid_args.task == "reid"
    assert reid_args.precision == "fp16"

    # 4. EntropyCalibrator2 preprocesses image batches and writes/reads calibration cache
    import cv2

    from ops.export_trt import EntropyCalibrator2

    img_path = tmp_path / "sample.jpg"
    cv2.imwrite(str(img_path), np.zeros((32, 48, 3), dtype=np.uint8))
    cache_path = tmp_path / "calib.cache"
    calibrator = EntropyCalibrator2([img_path], cache_file=cache_path, batch_size=2, imgsz=64, device="cpu")
    assert calibrator.get_batch_size() == 2
    assert calibrator.read_calibration_cache() is None
    ptrs = calibrator.get_batch(["images"])
    assert ptrs is not None and len(ptrs) == 1 and isinstance(ptrs[0], int)
    assert calibrator._device_input.shape == (2, 3, 64, 64)
    assert calibrator.get_batch(["images"]) is None
    calibrator.write_calibration_cache(b"TRT-10-CALIB-TABLE")
    assert calibrator.read_calibration_cache() == b"TRT-10-CALIB-TABLE"
