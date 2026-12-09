"""Shared TensorRT 10.x runtime helper with lazy imports and fail-closed validation."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from common.errors import AppError, ErrorCode

_TRT_LOGGER: Any = None
_TRT_LOGGER_LOCK = threading.Lock()


def _import_tensorrt() -> Any:
    """Lazily import tensorrt only when TensorRT runtime is actually required."""
    import tensorrt as trt

    return trt


def _import_torch() -> Any:
    """Lazily import torch only when CUDA/tensor execution is actually required."""
    import torch

    return torch


def _get_trt_logger() -> Any:
    """Return the process-lifetime singleton trt.Logger to prevent GC UAF."""
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        with _TRT_LOGGER_LOCK:
            if _TRT_LOGGER is None:
                trt = _import_tensorrt()
                _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    return _TRT_LOGGER


def sha256_file(path: Path | str) -> str:
    """Compute full SHA-256 hex digest of a file in 1 MiB streaming chunks."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def meta_path_for_engine(engine_path: Path | str) -> Path:
    """Return the sidecar ``<engine_path>.meta.json`` path."""
    path = Path(engine_path)
    return path.with_name(f"{path.name}.meta.json")


def _trt_dtype_to_torch(trt_dtype: Any, torch_mod: Any, trt_mod: Any) -> Any:
    """Map TensorRT DataType explicitly to torch.dtype without trt.nptype()."""
    dt = trt_mod.DataType
    mapping = {
        dt.FLOAT: torch_mod.float32,
        dt.HALF: torch_mod.float16,
        dt.INT32: torch_mod.int32,
        dt.INT64: torch_mod.int64,
        dt.UINT8: torch_mod.uint8,
        dt.BOOL: torch_mod.bool,
        dt.INT8: torch_mod.int8,
    }
    if trt_dtype not in mapping:
        raise ValueError(f"Unsupported TensorRT DataType: {trt_dtype!r}")
    return mapping[trt_dtype]


def _parse_cuda_device_index(device: str) -> int:
    """Parse ``cuda`` or ``cuda:N`` into a non-negative CUDA device index."""
    if device == "cuda":
        return 0
    if device.startswith("cuda:"):
        idx_str = device.split(":", 1)[1]
        if idx_str.isdigit():
            return int(idx_str)
    raise AppError(
        ErrorCode.CV_MODEL_001,
        f"Invalid CUDA device specification for TensorRT runner: {device!r}",
        {"device": device},
    )


def _is_cuda_oom(exc: BaseException, torch_mod: Any) -> bool:
    """Detect CUDA out-of-memory exceptions across PyTorch/TRT layers."""
    oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def read_gpu_device_vram_mb(device_index: int = 0) -> float:
    """Return total GPU device VRAM currently in use (MiB) via torch.cuda.mem_get_info()."""
    torch = _import_torch()
    if not torch.cuda.is_available():
        return 0.0
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    return float(total_bytes - free_bytes) / (1024.0 * 1024.0)


@dataclass(frozen=True, slots=True)
class TrtEngineMeta:
    """Sidecar metadata describing a serialized TensorRT engine and preprocessing contract."""

    schema_version: str
    model_role: str
    precision: str
    trt_version: str
    sm_capability: str
    onnx_sha256: str
    engine_sha256: str
    input_name: str
    output_names: list[str]
    input_shapes: dict[str, list[int]]
    preprocess: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrtEngineMeta:
        """Validate and construct TrtEngineMeta from a parsed JSON dictionary."""
        if not isinstance(payload, Mapping):
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Engine metadata payload must be a mapping, got {type(payload).__name__}",
            )
        required = (
            "schema_version",
            "model_role",
            "precision",
            "trt_version",
            "sm_capability",
            "onnx_sha256",
            "engine_sha256",
            "input_name",
            "output_names",
            "input_shapes",
            "preprocess",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Missing required engine metadata fields: {missing}",
                {"missing": missing},
            )

        raw_input_name = payload["input_name"]
        if not isinstance(raw_input_name, str) or not raw_input_name.strip():
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Engine metadata input_name must be a non-empty string, got {raw_input_name!r}",
            )

        raw_output_names = payload["output_names"]
        if not isinstance(raw_output_names, Sequence) or isinstance(
            raw_output_names, (str, bytes, bytearray)
        ):
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Engine metadata output_names must be a sequence of strings, got {type(raw_output_names).__name__}",
            )
        output_names: list[str] = []
        for name in raw_output_names:
            if not isinstance(name, str) or not name.strip():
                raise AppError(
                    ErrorCode.CV_MODEL_001,
                    f"Engine metadata output_names entries must be non-empty strings, got {name!r}",
                )
            output_names.append(name)
        if not output_names:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                "Engine metadata output_names must not be empty",
            )

        raw_shapes = payload["input_shapes"]
        if not isinstance(raw_shapes, Mapping) or not all(
            k in raw_shapes for k in ("min", "opt", "max")
        ):
            raise AppError(
                ErrorCode.CV_MODEL_001,
                "Engine metadata input_shapes must be a mapping containing 'min', 'opt', 'max'",
            )
        input_shapes: dict[str, list[int]] = {}
        for key in ("min", "opt", "max"):
            raw_dims = raw_shapes[key]
            if not isinstance(raw_dims, Sequence) or isinstance(
                raw_dims, (str, bytes, bytearray)
            ) or not raw_dims:
                raise AppError(
                    ErrorCode.CV_MODEL_001,
                    f"Engine metadata input_shapes[{key!r}] must be a non-empty sequence of positive ints",
                )
            dims: list[int] = []
            for dim in raw_dims:
                if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                    raise AppError(
                        ErrorCode.CV_MODEL_001,
                        f"Engine metadata input_shapes[{key!r}] dims must be positive non-bool ints, got {dim!r}",
                    )
                dims.append(int(dim))
            input_shapes[key] = dims

        raw_preprocess = payload["preprocess"]
        if not isinstance(raw_preprocess, Mapping):
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Engine metadata preprocess must be a mapping, got {type(raw_preprocess).__name__}",
            )

        return cls(
            schema_version=str(payload["schema_version"]),
            model_role=str(payload["model_role"]),
            precision=str(payload["precision"]),
            trt_version=str(payload["trt_version"]),
            sm_capability=str(payload["sm_capability"]),
            onnx_sha256=str(payload["onnx_sha256"]),
            engine_sha256=str(payload["engine_sha256"]),
            input_name=raw_input_name,
            output_names=output_names,
            input_shapes=input_shapes,
            preprocess=dict(raw_preprocess),
        )


class TrtEngineRunner:
    """TensorRT 10.x inference runner with SHA-256/SM/version gates and preallocated buffers."""

    def __init__(self, engine_path: Path | str, *, device: str = "cuda:0") -> None:
        self._engine_path = Path(engine_path)
        self._meta_path = meta_path_for_engine(self._engine_path)

        if not self._engine_path.is_file():
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"TensorRT engine file not found: {self._engine_path}",
                {"engine_path": str(self._engine_path)},
            )
        if not self._meta_path.is_file():
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"TensorRT engine metadata file not found: {self._meta_path}",
                {"meta_path": str(self._meta_path)},
            )

        try:
            meta_payload = json.loads(self._meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta_payload, dict):
                raise TypeError("Metadata JSON root must be an object")
            self._meta = TrtEngineMeta.from_dict(meta_payload)
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"Invalid TensorRT engine metadata at {self._meta_path}: {exc}",
                {"meta_path": str(self._meta_path)},
            ) from exc

        actual_sha = sha256_file(self._engine_path)
        if actual_sha != self._meta.engine_sha256:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"TensorRT engine SHA-256 mismatch for {self._engine_path}",
                {
                    "engine_path": str(self._engine_path),
                    "expected_sha256": self._meta.engine_sha256,
                    "actual_sha256": actual_sha,
                },
            )

        device_index = _parse_cuda_device_index(device)
        self._device_index = device_index
        self._device = f"cuda:{device_index}"

        torch = _import_torch()
        trt = _import_tensorrt()

        if not torch.cuda.is_available():
            raise AppError(
                ErrorCode.CV_MODEL_001,
                "CUDA is not available for TensorRT engine execution",
                {"device": self._device},
            )

        try:
            major, minor = torch.cuda.get_device_capability(device_index)
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Failed to query CUDA device capability for {self._device}: {exc}",
                {"device": self._device, "device_index": device_index},
            ) from exc
        runtime_sm = f"{major}.{minor}"
        if self._meta.sm_capability != runtime_sm:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                (
                    f"TensorRT engine SM capability {self._meta.sm_capability!r} "
                    f"does not match runtime GPU {runtime_sm!r}"
                ),
                {"expected_sm": self._meta.sm_capability, "runtime_sm": runtime_sm},
            )

        meta_trt_major = self._meta.trt_version.split(".", 1)[0]
        runtime_trt_major = str(trt.__version__).split(".", 1)[0]
        if meta_trt_major != runtime_trt_major:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                (
                    f"TensorRT major version {self._meta.trt_version!r} "
                    f"does not match runtime TensorRT {trt.__version__!r}"
                ),
                {
                    "expected_trt_version": self._meta.trt_version,
                    "runtime_trt_version": str(trt.__version__),
                },
            )

        self._torch_device = (
            torch.device(self._device) if hasattr(torch, "device") else self._device
        )

        engine_bytes = self._engine_path.read_bytes()
        try:
            logger = _get_trt_logger()
            self._runtime = trt.Runtime(logger)
            self._engine = self._runtime.deserialize_cuda_engine(engine_bytes)
            if self._engine is None:
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Failed to deserialize TensorRT engine: {self._engine_path}",
                    {"engine_path": str(self._engine_path)},
                )
            self._context = self._engine.create_execution_context()
            if self._context is None:
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Failed to create TensorRT execution context: {self._engine_path}",
                    {"engine_path": str(self._engine_path)},
                )

            self._input_dtype = _trt_dtype_to_torch(
                self._engine.get_tensor_dtype(self._meta.input_name),
                torch,
                trt,
            )
            self._output_dtypes: dict[str, Any] = {
                out_name: _trt_dtype_to_torch(
                    self._engine.get_tensor_dtype(out_name),
                    torch,
                    trt,
                )
                for out_name in self._meta.output_names
            }

            max_in_shape = tuple(int(d) for d in self._meta.input_shapes["max"])
            self._context.set_input_shape(self._meta.input_name, max_in_shape)
            self._output_buffers: dict[str, Any] = {}
            for out_name in self._meta.output_names:
                max_out_shape = tuple(int(d) for d in self._context.get_tensor_shape(out_name))
                if not max_out_shape or any(d < 0 for d in max_out_shape):
                    raise AppError(
                        ErrorCode.CV_MODEL_002,
                        f"Unresolved max output shape for {out_name!r}: {max_out_shape}",
                        {"output_name": out_name, "shape": list(max_out_shape)},
                    )
                self._output_buffers[out_name] = torch.empty(
                    (math.prod(max_out_shape),),
                    dtype=self._output_dtypes[out_name],
                    device=self._device,
                )
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc, torch):
                if hasattr(torch.cuda, "empty_cache"):
                    torch.cuda.empty_cache()
                raise AppError(
                    ErrorCode.CV_MODEL_003,
                    f"CUDA out of memory loading TensorRT engine {self._engine_path}: {exc}",
                    {"engine_path": str(self._engine_path)},
                ) from exc
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"Failed to initialize TensorRT runner for {self._engine_path}: {exc}",
                {"engine_path": str(self._engine_path)},
            ) from exc

    @property
    def meta(self) -> TrtEngineMeta:
        """Return validated engine metadata."""
        return self._meta

    @property
    def input_name(self) -> str:
        """Return input tensor binding name."""
        return self._meta.input_name

    @property
    def input_dtype(self) -> Any:
        """Return expected torch.dtype for input tensors."""
        return self._input_dtype

    @property
    def max_batch_size(self) -> int:
        """Return maximum supported batch size from optimization profile."""
        return int(self._meta.input_shapes["max"][0])

    @property
    def device(self) -> str:
        """Return target CUDA device string (e.g. 'cuda:0')."""
        return self._device

    def warmup(self) -> None:
        """Run a single dummy inference at opt shape to warm CUDA/TensorRT kernels."""
        torch = _import_torch()
        opt_shape = tuple(int(d) for d in self._meta.input_shapes["opt"])
        dummy = torch.zeros(opt_shape, dtype=self._input_dtype, device=self._device)
        self.infer(dummy)

    def infer(self, input_tensor: Any) -> dict[str, Any]:
        """Execute asynchronous TensorRT v3 inference and return cloned CUDA output tensors."""
        torch = _import_torch()
        try:
            tensor = input_tensor
            tensor_device = getattr(tensor, "device", None)
            needs_device_move = tensor_device is not None and tensor_device != self._torch_device
            needs_dtype_cast = tensor.dtype != self._input_dtype
            if needs_device_move or needs_dtype_cast:
                tensor = tensor.to(device=self._device, dtype=self._input_dtype)
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()

            input_shape = tuple(int(d) for d in tensor.shape)
            ok_shape = self._context.set_input_shape(self._meta.input_name, input_shape)
            if ok_shape is False:
                raise ValueError(
                    f"Failed to set input shape {input_shape} on tensor {self._meta.input_name!r}"
                )

            bound_outputs: dict[str, Any] = {}
            for out_name in self._meta.output_names:
                out_shape = tuple(int(d) for d in self._context.get_tensor_shape(out_name))
                if not out_shape or any(d < 0 for d in out_shape):
                    raise RuntimeError(
                        f"TensorRT output {out_name!r} has unresolved dynamic shape {out_shape}"
                    )
                numel = math.prod(out_shape)
                buf = self._output_buffers[out_name]
                if numel > buf.numel():
                    buf = torch.empty(
                        (numel,),
                        dtype=self._output_dtypes[out_name],
                        device=self._device,
                    )
                    self._output_buffers[out_name] = buf
                bound_outputs[out_name] = buf.view(-1)[:numel].view(out_shape)

            self._context.set_tensor_address(self._meta.input_name, int(tensor.data_ptr()))
            for out_name, out_view in bound_outputs.items():
                self._context.set_tensor_address(out_name, int(out_view.data_ptr()))

            stream = torch.cuda.current_stream(self._torch_device)
            ok_exec = self._context.execute_async_v3(stream_handle=int(stream.cuda_stream))
            if not ok_exec:
                raise RuntimeError("TensorRT context.execute_async_v3 returned False")
            stream.synchronize()
            return {out_name: out_view.clone() for out_name, out_view in bound_outputs.items()}
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc, torch):
                if hasattr(torch.cuda, "empty_cache"):
                    torch.cuda.empty_cache()
                raise AppError(
                    ErrorCode.CV_MODEL_003,
                    f"CUDA out of memory during TensorRT inference: {exc}",
                    {"engine_path": str(self._engine_path)},
                ) from exc
            raise
