"""Re-ID embedding extractors (ONNX / PyTorch), preprocessing, f16 wire codec, and validation."""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from common.errors import ErrorCode

if TYPE_CHECKING:
    from common.trt_runtime import TrtEngineRunner

logger = logging.getLogger(__name__)

REID_PREPROCESS_VERSION = "v1"

_COMMON_FACTORY_KEYS: frozenset[str] = frozenset(
    {
        "backend",
        "model_path",
        "embedding_dim",
        "input_size_hw",
        "max_batch_size",
        "to_rgb",
        "mean",
        "std",
    }
)
_ONNX_FACTORY_KEYS: frozenset[str] = _COMMON_FACTORY_KEYS | {"providers"}
_TORCH_FACTORY_KEYS: frozenset[str] = _COMMON_FACTORY_KEYS | {"device", "use_fp16"}
_TRT_FACTORY_KEYS: frozenset[str] = _COMMON_FACTORY_KEYS | {
    "engine_path",
    "preprocess_mode",
    "device",
}


def _validate_bool(value: Any, name: str) -> bool:
    """Validate a strict Python/NumPy boolean."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__} ({value!r})")
    return bool(value)


def _validate_int(value: Any, name: str, *, min_value: int) -> int:
    """Validate a non-boolean integer >= ``min_value``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__} ({value!r})")
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return val


def _validate_float(value: Any, name: str) -> float:
    """Validate a non-boolean finite float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_hw(input_size_hw: Sequence[int] | tuple[int, int]) -> tuple[int, int]:
    """Validate ``(height, width)`` as two positive non-boolean integers."""
    if not isinstance(input_size_hw, Sequence) or isinstance(input_size_hw, (str, bytes)):
        raise TypeError(f"input_size_hw must be a 2-tuple of ints, got {type(input_size_hw).__name__}")
    if len(input_size_hw) != 2:
        raise ValueError(f"input_size_hw must have length 2, got {len(input_size_hw)}")
    return (
        _validate_int(input_size_hw[0], "input_size_hw[0]", min_value=1),
        _validate_int(input_size_hw[1], "input_size_hw[1]", min_value=1),
    )


def _validate_rgb_triple(
    values: Sequence[float] | tuple[float, float, float],
    name: str,
    *,
    strictly_positive: bool = False,
) -> tuple[float, float, float]:
    """Validate 3-channel normalization statistics."""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a 3-tuple of floats, got {type(values).__name__}")
    if len(values) != 3:
        raise ValueError(f"{name} must have length 3, got {len(values)}")
    parsed = tuple(_validate_float(v, f"{name}[{idx}]") for idx, v in enumerate(values))
    if strictly_positive and any(v <= 0.0 for v in parsed):
        raise ValueError(f"All elements of {name} must be > 0.0, got {parsed!r}")
    return (parsed[0], parsed[1], parsed[2])


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a model file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def extract_bbox_crop(
    frame_bgr: np.ndarray,
    bbox_xywh: tuple[float, float, float, float],
) -> np.ndarray | None:
    """Clamp XYWH bbox to a 3-channel uint8 BGR frame and return a contiguous crop or None."""
    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.dtype != np.uint8
        or frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or frame_bgr.size == 0
    ):
        return None
    if not isinstance(bbox_xywh, Sequence) or isinstance(bbox_xywh, (str, bytes)):
        return None
    if len(bbox_xywh) != 4:
        return None
    for val in bbox_xywh:
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
            return None
        if not math.isfinite(float(val)):
            return None

    x, y, w, h = (float(bbox_xywh[0]), float(bbox_xywh[1]), float(bbox_xywh[2]), float(bbox_xywh[3]))
    if w <= 0.0 or h <= 0.0:
        return None

    img_h, img_w = frame_bgr.shape[:2]
    x1 = max(0, math.floor(x))
    y1 = max(0, math.floor(y))
    x2 = min(img_w, math.ceil(x + w))
    y2 = min(img_h, math.ceil(y + h))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    return np.ascontiguousarray(frame_bgr[y1:y2, x1:x2].copy())


def _validate_crop_bgr(crop: np.ndarray, idx: int) -> None:
    """Validate that a crop is a non-empty 3-channel uint8 BGR ndarray."""
    if (
        not isinstance(crop, np.ndarray)
        or crop.dtype != np.uint8
        or crop.ndim != 3
        or crop.shape[2] != 3
        or crop.shape[0] < 1
        or crop.shape[1] < 1
    ):
        raise ValueError(
            f"Crop at index {idx} must be a non-empty 3-channel uint8 ndarray, "
            f"got {type(crop).__name__}"
        )


def preprocess_crops_nchw(
    crops_bgr: Sequence[np.ndarray],
    input_size_hw: tuple[int, int],
    *,
    to_rgb: bool = True,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Resize BGR uint8 crops and normalize to contiguous ``(N, 3, H, W)`` float32 tensor."""
    target_h, target_w = _validate_hw(input_size_hw)
    use_rgb = _validate_bool(to_rgb, "to_rgb")
    mean_vals = _validate_rgb_triple(mean, "mean")
    std_vals = _validate_rgb_triple(std, "std", strictly_positive=True)

    if len(crops_bgr) == 0:
        return np.zeros((0, 3, target_h, target_w), dtype=np.float32)

    import cv2

    mean_arr = np.asarray(mean_vals, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std_vals, dtype=np.float32).reshape(1, 1, 3)
    batch = np.empty((len(crops_bgr), 3, target_h, target_w), dtype=np.float32)

    for idx, crop in enumerate(crops_bgr):
        _validate_crop_bgr(crop, idx)
        resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        if use_rgb:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normed = (resized.astype(np.float32) / 255.0 - mean_arr) / std_arr
        batch[idx] = np.transpose(normed, (2, 0, 1))

    return np.ascontiguousarray(batch, dtype=np.float32)


def normalize_and_validate_embeddings(
    raw: np.ndarray,
    expected_dim: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize ``(N, D)`` embeddings and flag NaN/Inf, wrong-dim, or zero-norm rows."""
    dim = _validate_int(expected_dim, "expected_dim", min_value=1)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array (N, {dim}), got shape {arr.shape}")

    n_rows = arr.shape[0]
    if arr.shape[1] != dim:
        return (
            np.zeros((n_rows, dim), dtype=np.float32),
            np.zeros((n_rows,), dtype=bool),
        )
    if n_rows == 0:
        return (
            np.zeros((0, dim), dtype=np.float32),
            np.zeros((0,), dtype=bool),
        )

    finite_mask = np.isfinite(arr).all(axis=1)
    safe_arr = np.where(finite_mask[:, None], arr, 0.0).astype(np.float64)
    norms = np.linalg.norm(safe_arr, axis=1)
    valid_mask = np.asarray(finite_mask & (norms >= 1e-6), dtype=bool)

    normed = np.zeros((n_rows, dim), dtype=np.float32)
    if np.any(valid_mask):
        unit = safe_arr[valid_mask] / norms[valid_mask, None]
        normed[valid_mask] = unit.astype(np.float32)
    return normed, valid_mask


def encode_embedding_f16_b64(vec: np.ndarray, expected_dim: int = 512) -> str:
    """L2-normalize a 1D embedding and encode as little-endian float16 Base64."""
    dim = _validate_int(expected_dim, "expected_dim", min_value=1)
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != dim:
        raise ValueError(f"Expected 1D embedding of length {dim}, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Embedding contains NaN or Inf values")

    arr_f64 = arr.astype(np.float64)
    norm = float(np.linalg.norm(arr_f64))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError(f"Embedding norm must be >= 1e-6, got {norm!r}")

    unit_f16 = (arr_f64 / norm).astype(np.dtype("<f2"))
    if not np.isfinite(unit_f16).all():
        raise ValueError("Float16 conversion produced non-finite values")
    return base64.b64encode(unit_f16.tobytes()).decode("ascii")


def decode_embedding_f16_b64(b64: str, expected_dim: int = 512) -> np.ndarray:
    """Decode little-endian float16 Base64 into a finite L2-normalized float32 vector."""
    dim = _validate_int(expected_dim, "expected_dim", min_value=1)
    if not isinstance(b64, str) or not b64:
        raise ValueError("emb_b64 must be a non-empty Base64 string")
    try:
        raw_bytes = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid Base64 encoding for embedding") from exc

    expected_bytes = dim * 2
    if len(raw_bytes) != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} bytes for {dim}-dim float16 embedding, got {len(raw_bytes)}"
        )

    arr_f32 = np.frombuffer(raw_bytes, dtype=np.dtype("<f2")).astype(np.float32)
    if not np.isfinite(arr_f32).all():
        raise ValueError("Decoded embedding contains NaN or Inf values")

    arr_f64 = arr_f32.astype(np.float64)
    norm = float(np.linalg.norm(arr_f64))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError(f"Decoded embedding norm must be >= 1e-6, got {norm!r}")

    return (arr_f64 / norm).astype(np.float32)


def detect_embedding_collapse(
    embeddings: np.ndarray,
    threshold: float = 0.95,
) -> tuple[bool, float]:
    """Flag batch collapse when >= 4 valid tracks have mean pairwise cosine > ``threshold``."""
    thr = _validate_float(threshold, "threshold")
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array (M, D), got shape {arr.shape}")
    if arr.shape[0] == 0:
        return False, 0.0

    finite_mask = np.isfinite(arr).all(axis=1)
    safe_arr = np.where(finite_mask[:, None], arr, 0.0).astype(np.float64)
    norms = np.linalg.norm(safe_arr, axis=1)
    valid_mask = finite_mask & (norms >= 1e-6)
    valid_count = int(np.sum(valid_mask))
    if valid_count < 2:
        return False, 0.0

    unit = safe_arr[valid_mask] / norms[valid_mask, None]
    sim = unit @ unit.T
    triu_r, triu_c = np.triu_indices(valid_count, k=1)
    mean_cos = float(sim[triu_r, triu_c].mean())
    collapsed = bool(valid_count >= 4 and mean_cos > thr)
    return collapsed, mean_cos


class BaseReIDEmbedder(ABC):
    """Abstract interface shared by ONNX, PyTorch, and future TensorRT Re-ID embedders."""

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Output embedding dimensionality (typically 512)."""

    @property
    @abstractmethod
    def input_size_hw(self) -> tuple[int, int]:
        """Expected ``(height, width)`` crop dimensions."""

    @abstractmethod
    def warmup(self) -> None:
        """Initialize runtime provider and run a dummy forward pass."""

    @abstractmethod
    def extract_batch(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Extract ``(N, embedding_dim)`` float32 L2-normalized embeddings from BGR crops."""

    def cache_metadata(self) -> dict[str, Any]:
        """Return deterministic preprocessing/model metadata for ReIDEmbeddingCache."""
        return {
            "backend": type(self).__name__,
            "embedding_dim": self.embedding_dim,
            "input_size_hw": list(self.input_size_hw),
            "reid_model_hash": "unknown",
            "reid_preprocess_version": REID_PREPROCESS_VERSION,
        }


class OnnxReIDEmbedder(BaseReIDEmbedder):
    """ONNX Runtime Re-ID embedder supporting static and dynamic batch dimensions."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        embedding_dim: int = 512,
        default_input_size_hw: tuple[int, int] = (256, 256),
        max_batch_size: int = 32,
        providers: Sequence[str] | None = None,
        to_rgb: bool = True,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self._model_path = Path(model_path)
        if not self._model_path.is_file():
            raise FileNotFoundError(f"ONNX Re-ID model not found: {self._model_path}")

        self._embedding_dim = _validate_int(embedding_dim, "embedding_dim", min_value=1)
        default_hw = _validate_hw(default_input_size_hw)
        self._max_batch_size = _validate_int(max_batch_size, "max_batch_size", min_value=1)
        self._to_rgb = _validate_bool(to_rgb, "to_rgb")
        self._mean = _validate_rgb_triple(mean, "mean")
        self._std = _validate_rgb_triple(std, "std", strictly_positive=True)
        self._model_hash: str | None = None

        import onnxruntime as ort

        if providers is None:
            avail = ort.get_available_providers()
            req_providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
        else:
            req_providers = [str(p) for p in providers]
            if not req_providers:
                raise ValueError("providers must not be empty")

        if "CUDAExecutionProvider" in req_providers and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        self._session = ort.InferenceSession(str(self._model_path), providers=req_providers)
        inp = self._session.get_inputs()[0]
        self._input_name = str(inp.name)
        in_shape = list(inp.shape)

        batch_dim = in_shape[0] if len(in_shape) >= 1 else None
        if isinstance(batch_dim, int) and not isinstance(batch_dim, bool) and batch_dim > 0:
            self._static_batch_size: int | None = int(batch_dim)
            self._effective_max_batch = int(batch_dim)
        else:
            self._static_batch_size = None
            self._effective_max_batch = self._max_batch_size

        h = default_hw[0]
        w = default_hw[1]
        if len(in_shape) == 4:
            if isinstance(in_shape[2], int) and not isinstance(in_shape[2], bool) and in_shape[2] > 0:
                h = int(in_shape[2])
            if isinstance(in_shape[3], int) and not isinstance(in_shape[3], bool) and in_shape[3] > 0:
                w = int(in_shape[3])
        self._input_size_hw = (h, w)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def input_size_hw(self) -> tuple[int, int]:
        return self._input_size_hw

    @property
    def effective_max_batch(self) -> int:
        """Maximum batch size accepted per ONNX Runtime invocation."""
        return self._effective_max_batch

    @property
    def providers(self) -> list[str]:
        """Active ONNX Runtime execution providers on the session."""
        return list(self._session.get_providers())

    def warmup(self) -> None:
        """Preload DLLs if needed and run a dummy forward pass to verify active providers."""
        import onnxruntime as ort

        if "CUDAExecutionProvider" in self.providers and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        batch_n = self._static_batch_size if self._static_batch_size is not None else 1
        h, w = self._input_size_hw
        dummy = np.zeros((batch_n, 3, h, w), dtype=np.float32)
        raw = np.asarray(self._session.run(None, {self._input_name: dummy})[0], dtype=np.float32)
        if raw.ndim != 2 or raw.shape != (batch_n, self._embedding_dim):
            raise ValueError(
                f"ONNX warmup output shape mismatch: expected ({batch_n}, {self._embedding_dim}), "
                f"got {raw.shape}"
            )
        if not np.isfinite(raw).all():
            raise ValueError("ONNX warmup output contains non-finite values")

    def extract_batch(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Extract ``(N, embedding_dim)`` L2-normalized embeddings honoring batch constraints."""
        if len(crops_bgr) == 0:
            return np.zeros((0, self._embedding_dim), dtype=np.float32)

        tensor = preprocess_crops_nchw(
            crops_bgr,
            self._input_size_hw,
            to_rgb=self._to_rgb,
            mean=self._mean,
            std=self._std,
        )

        step = self._effective_max_batch
        parts: list[np.ndarray] = []
        for start in range(0, len(tensor), step):
            chunk = tensor[start : start + step]
            actual_len = len(chunk)
            if self._static_batch_size is not None and actual_len < self._static_batch_size:
                padded = np.zeros(
                    (self._static_batch_size, 3, self._input_size_hw[0], self._input_size_hw[1]),
                    dtype=np.float32,
                )
                padded[:actual_len] = chunk
                out = np.asarray(
                    self._session.run(None, {self._input_name: padded})[0], dtype=np.float32
                )
                parts.append(out[:actual_len])
            else:
                out = np.asarray(
                    self._session.run(None, {self._input_name: np.ascontiguousarray(chunk)})[0],
                    dtype=np.float32,
                )
                parts.append(out)

        raw = np.concatenate(parts, axis=0)
        normed, _ = normalize_and_validate_embeddings(raw, expected_dim=self._embedding_dim)
        return normed

    def cache_metadata(self) -> dict[str, Any]:
        """Return model hash and preprocessing parameters for ReID cache keying."""
        if self._model_hash is None:
            self._model_hash = _sha256_file(self._model_path)
        return {
            "backend": "onnx",
            "embedding_dim": self._embedding_dim,
            "input_size_hw": list(self._input_size_hw),
            "to_rgb": self._to_rgb,
            "mean": list(self._mean),
            "std": list(self._std),
            "reid_model_hash": self._model_hash,
            "reid_preprocess_version": (
                f"{REID_PREPROCESS_VERSION}:{'rgb' if self._to_rgb else 'bgr'}:"
                f"{self._input_size_hw[0]}x{self._input_size_hw[1]}"
            ),
        }


_SUPPORTED_TORCHVISION_RESNETS = frozenset({"resnet18", "resnet34", "resnet50", "resnet101", "resnet152"})


def _build_torch_model_from_state_dict(
    ckpt: dict[str, Any],
    *,
    embedding_dim: int,
    model_path: Path,
    jit_exc: Exception,
) -> Any:
    """Reconstruct a backbone nn.Module from a deploy state_dict checkpoint."""
    import torch
    import torchvision.models as tv_models

    model_name = ckpt.get("model_name")
    state_dict = ckpt.get("state_dict")
    if not isinstance(model_name, str) or model_name not in _SUPPORTED_TORCHVISION_RESNETS:
        raise TypeError(
            f"Unsupported PyTorch checkpoint at {model_path}: expected TorchScript, "
            f"nn.Module, or supported state_dict checkpoint (got model_name={model_name!r})"
        ) from jit_exc
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Unsupported PyTorch checkpoint at {model_path}: missing dict state_dict"
        ) from jit_exc
    feat_dim = ckpt.get("feat_dim")
    if feat_dim is not None:
        parsed_feat_dim = _validate_int(feat_dim, "feat_dim", min_value=1)
        if parsed_feat_dim != embedding_dim:
            raise ValueError(
                f"Checkpoint feat_dim={parsed_feat_dim} does not match embedding_dim={embedding_dim}"
            )

    builder = getattr(tv_models, model_name)
    model = builder(weights=None)
    fc_in_features = getattr(getattr(model, "fc", None), "in_features", None)
    if fc_in_features is None or int(fc_in_features) != embedding_dim:
        raise ValueError(
            f"Backbone {model_name!r} fc.in_features={fc_in_features} does not match "
            f"embedding_dim={embedding_dim}"
        )
    model.fc = torch.nn.Identity()
    cleaned_sd = {
        k.removeprefix("module."): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned_sd, strict=True)
    return model


class TorchReIDEmbedder(BaseReIDEmbedder):
    """PyTorch Re-ID embedder with CUDA FP16 autocast support (e.g. RTX 5060 sm_120)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        model: Any | None = None,
        embedding_dim: int = 512,
        input_size_hw: tuple[int, int] = (256, 256),
        max_batch_size: int = 32,
        device: str | None = None,
        use_fp16: bool = True,
        to_rgb: bool = True,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        if model is None and model_path is None:
            raise ValueError("Either model_path or model must be provided for TorchReIDEmbedder")

        self._model_path = Path(model_path) if model_path is not None else None
        if self._model_path is not None and not self._model_path.is_file():
            raise FileNotFoundError(f"PyTorch Re-ID model not found: {self._model_path}")

        self._embedding_dim = _validate_int(embedding_dim, "embedding_dim", min_value=1)
        self._input_size_hw = _validate_hw(input_size_hw)
        self._max_batch_size = _validate_int(max_batch_size, "max_batch_size", min_value=1)
        self._use_fp16 = _validate_bool(use_fp16, "use_fp16")
        self._to_rgb = _validate_bool(to_rgb, "to_rgb")
        self._mean = _validate_rgb_triple(mean, "mean")
        self._std = _validate_rgb_triple(std, "std", strictly_positive=True)
        self._model_hash: str | None = None

        import torch

        if model is not None:
            loaded_model = model
        else:
            assert self._model_path is not None
            try:
                loaded_model = torch.jit.load(str(self._model_path), map_location="cpu")
            except RuntimeError as jit_exc:
                obj = torch.load(str(self._model_path), map_location="cpu", weights_only=False)
                if isinstance(obj, torch.nn.Module):
                    loaded_model = obj
                elif isinstance(obj, dict):
                    loaded_model = _build_torch_model_from_state_dict(
                        obj,
                        embedding_dim=self._embedding_dim,
                        model_path=self._model_path,
                        jit_exc=jit_exc,
                    )
                else:
                    raise TypeError(
                        f"Unsupported PyTorch checkpoint at {self._model_path}: expected "
                        "TorchScript, nn.Module, or supported state_dict checkpoint"
                    ) from jit_exc

        resolved_device = (
            device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self._device = torch.device(resolved_device)
        self._model = loaded_model.eval().to(self._device)
        self._autocast_enabled = bool(self._use_fp16 and self._device.type == "cuda")

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def input_size_hw(self) -> tuple[int, int]:
        return self._input_size_hw

    @property
    def device(self) -> str:
        """Resolved PyTorch device string."""
        return str(self._device)

    def _forward_chunk(self, chunk: np.ndarray) -> np.ndarray:
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(chunk)).to(self._device)
        with torch.inference_mode():
            if self._autocast_enabled:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self._model(tensor)
            else:
                out = self._model(tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.detach().to(dtype=torch.float32, device="cpu").numpy()

    def warmup(self) -> None:
        """Run a dummy forward pass to warm up CUDA kernels / autocast context."""
        h, w = self._input_size_hw
        dummy = np.zeros((1, 3, h, w), dtype=np.float32)
        raw = self._forward_chunk(dummy)
        if raw.ndim != 2 or raw.shape != (1, self._embedding_dim):
            raise ValueError(
                f"Torch warmup output shape mismatch: expected (1, {self._embedding_dim}), "
                f"got {raw.shape}"
            )
        if not np.isfinite(raw).all():
            raise ValueError("Torch warmup output contains non-finite values")

    def extract_batch(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Extract ``(N, embedding_dim)`` L2-normalized embeddings via micro-batches."""
        if len(crops_bgr) == 0:
            return np.zeros((0, self._embedding_dim), dtype=np.float32)

        tensor = preprocess_crops_nchw(
            crops_bgr,
            self._input_size_hw,
            to_rgb=self._to_rgb,
            mean=self._mean,
            std=self._std,
        )
        parts: list[np.ndarray] = []
        for start in range(0, len(tensor), self._max_batch_size):
            chunk = tensor[start : start + self._max_batch_size]
            parts.append(self._forward_chunk(chunk))

        raw = np.concatenate(parts, axis=0)
        normed, _ = normalize_and_validate_embeddings(raw, expected_dim=self._embedding_dim)
        return normed

    def cache_metadata(self) -> dict[str, Any]:
        """Return model hash and preprocessing parameters for ReID cache keying."""
        if self._model_hash is None:
            self._model_hash = (
                _sha256_file(self._model_path)
                if self._model_path is not None
                else "in_memory_module"
            )
        return {
            "backend": "torch",
            "embedding_dim": self._embedding_dim,
            "input_size_hw": list(self._input_size_hw),
            "to_rgb": self._to_rgb,
            "mean": list(self._mean),
            "std": list(self._std),
            "reid_model_hash": self._model_hash,
            "reid_preprocess_version": (
                f"{REID_PREPROCESS_VERSION}:{'rgb' if self._to_rgb else 'bgr'}:"
                f"{self._input_size_hw[0]}x{self._input_size_hw[1]}"
            ),
        }


def _resolve_trt_engine_path(
    model_path: str | Path | None,
    engine_path: str | Path | None,
    runner: Any | None,
) -> Path | None:
    """Validate and resolve model_path/engine_path for TensorRT Re-ID embedders."""
    if (
        model_path is not None
        and engine_path is not None
        and Path(model_path).resolve() != Path(engine_path).resolve()
    ):
        raise ValueError(
            f"model_path ({model_path!r}) and engine_path ({engine_path!r}) do not match"
        )
    resolved = engine_path if engine_path is not None else model_path
    if resolved is None and runner is None:
        raise ValueError(
            "Either model_path, engine_path, or runner must be provided for TrtReIDEmbedder"
        )
    return Path(resolved) if resolved is not None else None


class TrtReIDEmbedder(BaseReIDEmbedder):
    """TensorRT 10.x Re-ID embedder with CPU/GPU preprocessing and micro-batching."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        engine_path: str | Path | None = None,
        embedding_dim: int = 512,
        input_size_hw: tuple[int, int] = (256, 256),
        max_batch_size: int = 32,
        device: str = "cuda:0",
        preprocess_mode: Literal["cpu", "gpu"] = "cpu",
        to_rgb: bool = True,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        runner: TrtEngineRunner | None = None,
    ) -> None:
        self._engine_path = _resolve_trt_engine_path(model_path, engine_path, runner)

        self._embedding_dim = _validate_int(embedding_dim, "embedding_dim", min_value=1)
        self._input_size_hw = _validate_hw(input_size_hw)
        self._max_batch_size = _validate_int(max_batch_size, "max_batch_size", min_value=1)
        self._device = str(device)
        if preprocess_mode not in ("cpu", "gpu"):
            raise ValueError(
                f"preprocess_mode must be 'cpu' or 'gpu', got {preprocess_mode!r}"
            )
        self._preprocess_mode: Literal["cpu", "gpu"] = preprocess_mode
        self._to_rgb = _validate_bool(to_rgb, "to_rgb")
        self._mean = _validate_rgb_triple(mean, "mean")
        self._std = _validate_rgb_triple(std, "std", strictly_positive=True)

        if runner is None:
            from common.trt_runtime import TrtEngineRunner

            assert self._engine_path is not None
            self._runner: Any = TrtEngineRunner(self._engine_path, device=self._device)
        else:
            self._runner = runner

        raw_runner_max_batch = getattr(self._runner, "max_batch_size", None)
        if raw_runner_max_batch is None:
            raw_runner_max_batch = self._runner.meta.input_shapes["max"][0]
        runner_max_batch = _validate_int(raw_runner_max_batch, "max_batch_size", min_value=1)
        self._effective_max_batch = min(self._max_batch_size, runner_max_batch)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def input_size_hw(self) -> tuple[int, int]:
        return self._input_size_hw

    @property
    def effective_max_batch(self) -> int:
        """Maximum batch size executed per TensorRT inference call."""
        return self._effective_max_batch

    @property
    def device(self) -> str:
        """Target execution device string."""
        return str(getattr(self._runner, "device", self._device))

    def warmup(self) -> None:
        """Warm TensorRT Re-ID kernels via TrtEngineRunner."""
        self._runner.warmup()

    def _preprocess_gpu_chunk(
        self,
        crops_chunk: Sequence[np.ndarray],
        torch_mod: Any,
        f_mod: Any,
    ) -> Any:
        target_h, target_w = self._input_size_hw
        target_device = self.device
        batch_t = torch_mod.empty(
            (len(crops_chunk), 3, target_h, target_w),
            dtype=torch_mod.float32,
            device=target_device,
        )
        mean_t = torch_mod.tensor(
            self._mean, dtype=torch_mod.float32, device=target_device
        ).view(1, 3, 1, 1)
        std_t = torch_mod.tensor(
            self._std, dtype=torch_mod.float32, device=target_device
        ).view(1, 3, 1, 1)

        for idx, crop in enumerate(crops_chunk):
            _validate_crop_bgr(crop, idx)
            t = torch_mod.from_numpy(np.ascontiguousarray(crop)).to(device=target_device)
            if self._to_rgb:
                t = t.flip(-1)
            t = t.permute(2, 0, 1).unsqueeze(0).to(dtype=torch_mod.float32) * (1.0 / 255.0)
            if (crop.shape[0], crop.shape[1]) != (target_h, target_w):
                t = f_mod.interpolate(
                    t,
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )
            batch_t[idx] = ((t - mean_t) / std_t)[0]
        return batch_t

    def _infer_and_validate_chunk(self, chunk_tensor: Any, torch_mod: Any) -> np.ndarray:
        output_names = self._runner.meta.output_names
        if not output_names:
            raise ValueError("TensorRT Re-ID runner metadata has empty output_names")
        output_name = output_names[0]
        outputs = self._runner.infer(chunk_tensor)
        if output_name not in outputs:
            raise KeyError(
                f"Expected TensorRT output binding {output_name!r} in runner outputs, "
                f"got {sorted(outputs.keys())}"
            )
        raw_out = outputs[output_name]
        raw_np = raw_out.detach().to(dtype=torch_mod.float32, device="cpu").numpy()
        normed, valid_mask = normalize_and_validate_embeddings(
            raw_np, expected_dim=self._embedding_dim
        )
        if not bool(np.all(valid_mask)):
            logger.warning(
                "%s: rejected %d/%d invalid TensorRT Re-ID embedding(s) (zero-norm/non-finite/wrong-dim)",
                ErrorCode.CV_MTMC_001.value,
                int((~valid_mask).sum()),
                len(valid_mask),
            )
        return normed

    def extract_batch(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Extract ``(N, embedding_dim)`` L2-normalized embeddings via TensorRT micro-batches."""
        if len(crops_bgr) == 0:
            return np.zeros((0, self._embedding_dim), dtype=np.float32)

        import torch

        step = self._effective_max_batch
        parts: list[np.ndarray] = []

        if self._preprocess_mode == "cpu":
            for start in range(0, len(crops_bgr), step):
                chunk_crops = crops_bgr[start : start + step]
                chunk_np = preprocess_crops_nchw(
                    chunk_crops,
                    self._input_size_hw,
                    to_rgb=self._to_rgb,
                    mean=self._mean,
                    std=self._std,
                )
                parts.append(self._infer_and_validate_chunk(torch.from_numpy(chunk_np), torch))
        else:
            import torch.nn.functional as F

            for start in range(0, len(crops_bgr), step):
                chunk_crops = crops_bgr[start : start + step]
                chunk_t = self._preprocess_gpu_chunk(chunk_crops, torch, F)
                parts.append(self._infer_and_validate_chunk(chunk_t, torch))

        return np.concatenate(parts, axis=0)

    def cache_metadata(self) -> dict[str, Any]:
        """Return engine hash and preprocessing parameters for ReID cache keying."""
        meta = self._runner.meta
        return {
            "backend": "trt",
            "embedding_dim": self._embedding_dim,
            "input_size_hw": list(self._input_size_hw),
            "to_rgb": self._to_rgb,
            "mean": list(self._mean),
            "std": list(self._std),
            "reid_model_hash": meta.engine_sha256,
            "reid_preprocess_version": (
                f"{REID_PREPROCESS_VERSION}:{'rgb' if self._to_rgb else 'bgr'}:"
                f"{self._input_size_hw[0]}x{self._input_size_hw[1]}"
            ),
        }


def _cfg_value(cfg: Mapping[str, Any], key: str, default: Any) -> Any:
    val = cfg.get(key)
    return default if val is None else val


def _cfg_seq(cfg: Mapping[str, Any], key: str, default: tuple[Any, ...]) -> Any:
    val = cfg.get(key)
    if val is None:
        return default
    if isinstance(val, (str, bytes)):
        return val
    if isinstance(val, Sequence):
        return tuple(val)
    return val


def create_reid_embedder(cfg: Mapping[str, Any]) -> BaseReIDEmbedder:
    """Construct an ONNX, PyTorch, or TensorRT Re-ID embedder from a validated config mapping."""
    if not isinstance(cfg, Mapping):
        raise TypeError(f"Re-ID embedder config must be a Mapping, got {type(cfg).__name__}")

    model_path = cfg.get("model_path")
    engine_path = cfg.get("engine_path")
    raw_backend = cfg.get("backend")
    if raw_backend is None:
        inferred_path = engine_path if engine_path is not None else model_path
        if inferred_path is None:
            raise ValueError("Re-ID embedder config must specify 'backend' or 'model_path'")
        suffix = Path(inferred_path).suffix.lower()
        if suffix == ".onnx":
            backend = "onnx"
        elif suffix in {".pt", ".pth", ".ts"}:
            backend = "torch"
        elif suffix == ".engine":
            backend = "trt"
        else:
            raise ValueError(
                f"Cannot infer Re-ID backend from model_path extension {suffix!r}; "
                "set 'backend' explicitly"
            )
    else:
        backend = str(raw_backend).strip().lower()

    if backend == "onnx":
        unknown = set(cfg.keys()) - _ONNX_FACTORY_KEYS
        if unknown:
            raise ValueError(f"Unknown config keys for ONNX Re-ID embedder: {sorted(unknown)}")
        if model_path is None:
            raise ValueError("'model_path' is required for ONNX Re-ID embedder")
        return OnnxReIDEmbedder(
            model_path=model_path,
            embedding_dim=_cfg_value(cfg, "embedding_dim", 512),
            default_input_size_hw=_cfg_seq(cfg, "input_size_hw", (256, 256)),
            max_batch_size=_cfg_value(cfg, "max_batch_size", 32),
            providers=cfg.get("providers"),
            to_rgb=_cfg_value(cfg, "to_rgb", True),
            mean=_cfg_seq(cfg, "mean", (0.485, 0.456, 0.406)),
            std=_cfg_seq(cfg, "std", (0.229, 0.224, 0.225)),
        )

    if backend == "torch":
        unknown = set(cfg.keys()) - _TORCH_FACTORY_KEYS
        if unknown:
            raise ValueError(f"Unknown config keys for Torch Re-ID embedder: {sorted(unknown)}")
        if model_path is None:
            raise ValueError("'model_path' is required for Torch Re-ID embedder")
        return TorchReIDEmbedder(
            model_path=model_path,
            embedding_dim=_cfg_value(cfg, "embedding_dim", 512),
            input_size_hw=_cfg_seq(cfg, "input_size_hw", (256, 256)),
            max_batch_size=_cfg_value(cfg, "max_batch_size", 32),
            device=cfg.get("device"),
            use_fp16=_cfg_value(cfg, "use_fp16", True),
            to_rgb=_cfg_value(cfg, "to_rgb", True),
            mean=_cfg_seq(cfg, "mean", (0.485, 0.456, 0.406)),
            std=_cfg_seq(cfg, "std", (0.229, 0.224, 0.225)),
        )

    if backend == "trt":
        unknown = set(cfg.keys()) - _TRT_FACTORY_KEYS
        if unknown:
            raise ValueError(f"Unknown config keys for TRT Re-ID embedder: {sorted(unknown)}")
        raw_device = _cfg_value(cfg, "device", "cuda:0")
        return TrtReIDEmbedder(
            model_path=model_path,
            engine_path=engine_path,
            embedding_dim=_cfg_value(cfg, "embedding_dim", 512),
            input_size_hw=_cfg_seq(cfg, "input_size_hw", (256, 256)),
            max_batch_size=_cfg_value(cfg, "max_batch_size", 32),
            device=str(raw_device),
            preprocess_mode=_cfg_value(cfg, "preprocess_mode", "cpu"),
            to_rgb=_cfg_value(cfg, "to_rgb", True),
            mean=_cfg_seq(cfg, "mean", (0.485, 0.456, 0.406)),
            std=_cfg_seq(cfg, "std", (0.229, 0.224, 0.225)),
        )

    raise ValueError(f"Unsupported Re-ID embedder backend: {backend!r}")
