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


def test_build_trt_engine_precision_flags_head_constraints_and_calib_cache_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BuilderFlag selection, head FP32/FP16 constraints, calib-cache skip, and CLI flags."""
    from ops import export_trt

    class _FakeBuilderFlag:
        FP16 = "FP16"
        INT8 = "INT8"
        PREFER_PRECISION_CONSTRAINTS = "PREFER_PRECISION_CONSTRAINTS"

    class _FakeMemoryPoolType:
        WORKSPACE = "WORKSPACE"

    class _FakeOutputTensor:
        def __init__(self, name: str, dtype: str = _FakeDataType.FLOAT) -> None:
            self.name = name
            self.dtype = dtype

    class _FakeLayer:
        def __init__(self, name: str, layer_type: str, out_dtype: str = _FakeDataType.FLOAT) -> None:
            self.name = name
            self.type = layer_type
            self.num_outputs = 1
            self._out = _FakeOutputTensor(f"{name}:0", out_dtype)
            self.precision: str | None = None
            self.output_types: dict[int, str] = {}

        def get_output(self, idx: int) -> _FakeOutputTensor:
            assert idx == 0
            return self._out

        def set_output_type(self, idx: int, dtype: str) -> None:
            self.output_types[idx] = dtype

    class _FakeNetwork:
        def __init__(self) -> None:
            self._layers = [
                _FakeLayer("/model.10/cv1/Conv", _FakeLayerType.CONVOLUTION),
                _FakeLayer("/model.23/cv2.0/cv2.0.2/Conv", _FakeLayerType.CONVOLUTION),
                _FakeLayer("/model.23/dfl/Softmax", _FakeLayerType.SOFTMAX),
                _FakeLayer("/model.23/Sigmoid", _FakeLayerType.ACTIVATION),
            ]
            self.num_layers = len(self._layers)
            self.num_inputs = 1
            self.num_outputs = 1
            self._input = _FakeOutputTensor("images", _FakeDataType.FLOAT)
            self._output = _FakeOutputTensor("output0", _FakeDataType.FLOAT)

        def get_layer(self, idx: int) -> _FakeLayer:
            return self._layers[idx]

        def get_input(self, idx: int) -> _FakeOutputTensor:
            assert idx == 0
            return self._input

        def get_output(self, idx: int) -> _FakeOutputTensor:
            assert idx == 0
            return self._output

    class _FakeProfile:
        def __init__(self) -> None:
            self.shapes: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

        def set_shape(
            self,
            name: str,
            min_s: tuple[int, ...],
            opt_s: tuple[int, ...],
            max_s: tuple[int, ...],
        ) -> None:
            self.shapes.append((name, min_s, opt_s, max_s))

    class _FakeConfig:
        def __init__(self) -> None:
            self.flags: set[str] = set()
            self.int8_calibrator: object | None = None
            self.workspace_limit: int | None = None
            self.profiles: list[_FakeProfile] = []

        def set_memory_pool_limit(self, pool_type: str, limit: int) -> None:
            assert pool_type == _FakeMemoryPoolType.WORKSPACE
            self.workspace_limit = limit

        def add_optimization_profile(self, profile: _FakeProfile) -> None:
            self.profiles.append(profile)

        def set_flag(self, flag: str) -> None:
            self.flags.add(flag)

    records: list[tuple[_FakeNetwork, _FakeConfig]] = []

    class _FakeParser:
        num_errors = 0

        def __init__(self, network: _FakeNetwork, logger: object) -> None:
            self._network = network
            self._logger = logger

        def parse_from_file(self, path: str) -> bool:
            assert Path(path).is_file()
            return True

    class _FakeBuilder:
        def __init__(self, logger: object) -> None:
            self._logger = logger

        def create_network(self, flags: int) -> _FakeNetwork:
            assert flags == 0
            return _FakeNetwork()

        def create_builder_config(self) -> _FakeConfig:
            return _FakeConfig()

        def create_optimization_profile(self) -> _FakeProfile:
            return _FakeProfile()

        def build_serialized_network(self, network: _FakeNetwork, config: _FakeConfig) -> bytes:
            records.append((network, config))
            return b"fake-trt-engine-payload"

    fake_trt = SimpleNamespace(
        __version__="10.16.1.11",
        BuilderFlag=_FakeBuilderFlag,
        MemoryPoolType=_FakeMemoryPoolType,
        LayerType=_FakeLayerType,
        DataType=_FakeDataType,
        Builder=_FakeBuilder,
        OnnxParser=_FakeParser,
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda idx=0: (12, 0),
        )
    )
    monkeypatch.setattr(export_trt, "_import_tensorrt", lambda: fake_trt)
    monkeypatch.setattr(export_trt, "_import_torch", lambda: fake_torch)
    monkeypatch.setattr(export_trt, "_get_trt_logger", lambda: object())

    onnx_file = tmp_path / "yolo11s.onnx"
    onnx_file.write_bytes(b"fake-onnx")
    calib_dir = tmp_path / "calib_imgs"
    calib_dir.mkdir()
    (calib_dir / "frame_0001.jpg").write_bytes(b"jpg")

    # 1. precision="fp16" -> FP16 only (no INT8)
    _, fp16_meta_path = export_trt.build_trt_engine(
        onnx_path=onnx_file,
        engine_out=tmp_path / "yolo_fp16.engine",
        model_role="detect",
        precision="fp16",
    )
    _, fp16_cfg = records[-1]
    assert _FakeBuilderFlag.FP16 in fp16_cfg.flags
    assert _FakeBuilderFlag.INT8 not in fp16_cfg.flags
    assert json.loads(fp16_meta_path.read_text(encoding="utf-8"))["precision"] == "fp16"

    # 2. precision="int8" (default int8_allow_fp16=False) -> INT8 only (NO FP16)
    _, int8_meta_path = export_trt.build_trt_engine(
        onnx_path=onnx_file,
        engine_out=tmp_path / "yolo_int8.engine",
        model_role="detect",
        precision="int8",
        calib_dir=calib_dir,
        calib_cache=tmp_path / "new.calib",
    )
    _, int8_cfg = records[-1]
    assert _FakeBuilderFlag.INT8 in int8_cfg.flags
    assert _FakeBuilderFlag.FP16 not in int8_cfg.flags
    assert int8_cfg.int8_calibrator is not None
    assert json.loads(int8_meta_path.read_text(encoding="utf-8"))["precision"] == "int8"

    # 3. precision="int8" + mixed_precision_head_fp16=True (int8_allow_fp16=False) ->
    #    INT8 + PREFER_PRECISION_CONSTRAINTS, NO FP16, /model.23 head constrained to DataType.FLOAT
    _, mixed_fp32_meta_path = export_trt.build_trt_engine(
        onnx_path=onnx_file,
        engine_out=tmp_path / "yolo_int8_mixed_fp32.engine",
        model_role="detect",
        precision="int8",
        calib_dir=calib_dir,
        calib_cache=tmp_path / "new2.calib",
        mixed_precision_head_fp16=True,
    )
    mixed_fp32_net, mixed_fp32_cfg = records[-1]
    assert _FakeBuilderFlag.INT8 in mixed_fp32_cfg.flags
    assert _FakeBuilderFlag.PREFER_PRECISION_CONSTRAINTS in mixed_fp32_cfg.flags
    assert _FakeBuilderFlag.FP16 not in mixed_fp32_cfg.flags
    assert json.loads(mixed_fp32_meta_path.read_text(encoding="utf-8"))["precision"] == "int8_mixed"
    backbone_layer = mixed_fp32_net.get_layer(0)
    assert backbone_layer.precision is None
    assert backbone_layer.output_types == {}
    for idx in (1, 2, 3):
        head_layer = mixed_fp32_net.get_layer(idx)
        assert head_layer.precision == _FakeDataType.FLOAT
        assert head_layer.output_types == {0: _FakeDataType.FLOAT}

    # 4. precision="int8" + mixed_precision_head_fp16=True + int8_allow_fp16=True ->
    #    INT8 + FP16 + PREFER_PRECISION_CONSTRAINTS, /model.23 head constrained to DataType.HALF
    _, mixed_fp16_meta_path = export_trt.build_trt_engine(
        onnx_path=onnx_file,
        engine_out=tmp_path / "yolo_int8_mixed_fp16.engine",
        model_role="detect",
        precision="int8",
        calib_dir=calib_dir,
        calib_cache=tmp_path / "new3.calib",
        mixed_precision_head_fp16=True,
        int8_allow_fp16=True,
    )
    mixed_fp16_net, mixed_fp16_cfg = records[-1]
    assert _FakeBuilderFlag.INT8 in mixed_fp16_cfg.flags
    assert _FakeBuilderFlag.FP16 in mixed_fp16_cfg.flags
    assert _FakeBuilderFlag.PREFER_PRECISION_CONSTRAINTS in mixed_fp16_cfg.flags
    assert json.loads(mixed_fp16_meta_path.read_text(encoding="utf-8"))["precision"] == "int8_mixed"
    for idx in (1, 2, 3):
        head_layer = mixed_fp16_net.get_layer(idx)
        assert head_layer.precision == _FakeDataType.HALF
        assert head_layer.output_types == {0: _FakeDataType.HALF}

    # 5. Existing calib_cache skips discover_calibration_images even when calib_dir is provided or None
    existing_cache = tmp_path / "existing.calib"
    existing_cache.write_bytes(b"TRT-10-CACHE")
    monkeypatch.setattr(
        export_trt,
        "discover_calibration_images",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not discover images when cache exists")),
    )
    export_trt.build_trt_engine(
        onnx_path=onnx_file,
        engine_out=tmp_path / "yolo_cached.engine",
        model_role="detect",
        precision="int8",
        calib_dir=tmp_path / "nonexistent_dir",
        calib_cache=existing_cache,
    )
    export_trt.build_trt_engine(
        onnx_path=onnx_file,
        engine_out=tmp_path / "yolo_cached_none.engine",
        model_role="detect",
        precision="int8",
        calib_dir=None,
        calib_cache=existing_cache,
    )

    # 6. CLI flags --int8-allow-fp16 and --mixed-precision-head-fp32
    default_args = export_trt.parse_args(
        ["--task", "detect", "--engine-out", "models/yolo.engine", "--precision", "int8"]
    )
    assert default_args.int8_allow_fp16 is False
    assert default_args.mixed_precision_head_fp16 is False

    fp32_head_args = export_trt.parse_args(
        [
            "--task",
            "detect",
            "--engine-out",
            "models/yolo.engine",
            "--precision",
            "int8",
            "--mixed-precision-head-fp32",
            "--int8-allow-fp16",
        ]
    )
    assert fp32_head_args.mixed_precision_head_fp16 is True
    assert fp32_head_args.int8_allow_fp16 is True

    # 7. _atomic_write_bytes cleans up temporary file on failure
    target = tmp_path / "fail.bin"
    monkeypatch.setattr(
        export_trt.os,
        "replace",
        lambda src, dst: (_ for _ in ()).throw(OSError("disk error")),
    )
    with pytest.raises(OSError, match="disk error"):
        export_trt._atomic_write_bytes(target, b"data")
    assert list(tmp_path.glob("fail.bin.*.tmp")) == []


def test_trt_engine_meta_from_dict_strict_validation() -> None:
    """TrtEngineMeta.from_dict rejects malformed field types/values with AppError(CV_MODEL_001)."""
    from common.trt_runtime import TrtEngineMeta

    base: dict[str, object] = {
        "schema_version": "1.0",
        "model_role": "detect",
        "precision": "fp16",
        "trt_version": "10.16.1.11",
        "sm_capability": "12.0",
        "onnx_sha256": "0" * 64,
        "engine_sha256": "1" * 64,
        "input_name": "images",
        "output_names": ["output0"],
        "input_shapes": {
            "min": [1, 3, 640, 640],
            "opt": [4, 3, 640, 640],
            "max": [4, 3, 640, 640],
        },
        "preprocess": {"imgsz": 640, "to_rgb": True},
    }

    bad_payloads = [
        {**base, "output_names": "output0"},
        {**base, "output_names": b"x"},
        {**base, "output_names": []},
        {**base, "output_names": ["   "]},
        {**base, "input_name": ""},
        {**base, "input_name": "   "},
        {**base, "input_name": 123},
        {**base, "input_shapes": {"min": ["1", 3, 640, 640], "opt": [4, 3, 640, 640], "max": [4, 3, 640, 640]}},
        {**base, "input_shapes": {"min": [True, 3, 640, 640], "opt": [4, 3, 640, 640], "max": [4, 3, 640, 640]}},
        {**base, "input_shapes": {"min": [0, 3, 640, 640], "opt": [4, 3, 640, 640], "max": [4, 3, 640, 640]}},
        {**base, "input_shapes": {"min": [1, 3, -1, 640], "opt": [4, 3, 640, 640], "max": [4, 3, 640, 640]}},
        {**base, "preprocess": "not-a-mapping"},
        {**base, "preprocess": ["imgsz"]},
    ]
    for bad in bad_payloads:
        with pytest.raises(AppError) as exc_info:
            TrtEngineMeta.from_dict(bad)
        assert exc_info.value.code is ErrorCode.CV_MODEL_001


def test_trt_runner_wraps_get_device_capability_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TrtEngineRunner.__init__ wraps get_device_capability errors (e.g. cuda:99) in AppError(CV_MODEL_001)."""
    import torch

    from common.trt_runtime import TrtEngineRunner

    engine_path, _ = _write_engine_and_meta(tmp_path)
    fake_trt = SimpleNamespace(
        __version__="10.16.1.11",
        DataType=_FakeDataType,
        Logger=SimpleNamespace(WARNING="WARNING"),
    )
    monkeypatch.setattr("common.trt_runtime._import_tensorrt", lambda: fake_trt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _bad_cap(device_index: int) -> tuple[int, int]:
        raise RuntimeError(f"invalid device ordinal {device_index}")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _bad_cap)
    with pytest.raises(AppError) as exc_info:
        TrtEngineRunner(engine_path, device="cuda:99")
    assert exc_info.value.code is ErrorCode.CV_MODEL_001


def test_export_trt_main_plumbing_and_missing_calib_dir_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ops.export_trt.main() plumbs --int8-allow-fp16/--mixed-precision-head-fp32 and build_trt_engine requires calib_dir."""
    from ops import export_trt

    onnx_file = tmp_path / "yolo11s.onnx"
    onnx_file.write_bytes(b"fake-onnx")

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda idx=0: (12, 0),
        )
    )

    class _MinParser:
        num_errors = 0

        def __init__(self, *_a: object) -> None:
            return None

        def parse_from_file(self, _path: str) -> bool:
            return True

    class _MinNet:
        num_inputs = 1
        num_outputs = 1

        def get_input(self, _idx: int) -> SimpleNamespace:
            return SimpleNamespace(name="images")

        def get_output(self, _idx: int) -> SimpleNamespace:
            return SimpleNamespace(name="output0")

    class _MinConfig:
        def set_memory_pool_limit(self, *_a: object) -> None:
            return None

        def add_optimization_profile(self, *_a: object) -> None:
            return None

    class _MinBuilder:
        def __init__(self, *_a: object) -> None:
            return None

        def create_network(self, _flags: int) -> _MinNet:
            return _MinNet()

        def create_builder_config(self) -> _MinConfig:
            return _MinConfig()

        def create_optimization_profile(self) -> SimpleNamespace:
            return SimpleNamespace(set_shape=lambda *_a: None)

    monkeypatch.setattr(
        export_trt,
        "_import_tensorrt",
        lambda: SimpleNamespace(
            __version__="10.16.1.11",
            Builder=_MinBuilder,
            OnnxParser=_MinParser,
            MemoryPoolType=SimpleNamespace(WORKSPACE="WORKSPACE"),
        ),
    )
    monkeypatch.setattr(export_trt, "_import_torch", lambda: fake_torch)
    monkeypatch.setattr(export_trt, "_get_trt_logger", lambda: object())

    with pytest.raises(ValueError, match="calib-dir"):
        export_trt.build_trt_engine(
            onnx_path=onnx_file,
            engine_out=tmp_path / "out.engine",
            model_role="detect",
            precision="int8",
            calib_dir=None,
            calib_cache=tmp_path / "missing.calib",
        )

    captured: list[dict[str, object]] = []

    def _spy_build(**kwargs: object) -> tuple[Path, Path]:
        captured.append(dict(kwargs))
        return tmp_path / "e.engine", tmp_path / "e.engine.meta.json"

    monkeypatch.setattr(export_trt, "build_trt_engine", _spy_build)
    rc = export_trt.main(
        [
            "--task",
            "detect",
            "--onnx",
            str(onnx_file),
            "--engine-out",
            str(tmp_path / "out.engine"),
            "--precision",
            "int8",
            "--int8-allow-fp16",
            "--mixed-precision-head-fp32",
        ]
    )
    assert rc == 0
    assert captured[0]["int8_allow_fp16"] is True
    assert captured[0]["mixed_precision_head_fp16"] is True
