"""ONNX export and TensorRT 10.x FP16/INT8 PTQ engine builder CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from common.optional_deps import ultralytics_missing_error
from common.trt_runtime import (
    TrtEngineMeta,
    _get_trt_logger,
    _parse_cuda_device_index,
    meta_path_for_engine,
    sha256_file,
)

DEFAULT_HEAD_FP16_PATTERN = (
    r".*/model\.23/((?!.*/conv/).*/Conv(Transpose)?$|dfl/(Softmax|conv/Conv)|Sigmoid$)"
)
_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def _import_tensorrt() -> Any:
    """Lazily import tensorrt."""
    import tensorrt as trt

    return trt


def _import_torch() -> Any:
    """Lazily import torch."""
    import torch

    return torch


def _import_cv2() -> Any:
    """Lazily import OpenCV."""
    import cv2

    return cv2


try:
    import tensorrt as _trt_for_base

    _CalibratorBase: type[Any] = _trt_for_base.IInt8EntropyCalibrator2
except ImportError:  # pragma: no cover - fallback before tensorrt is installed
    _CalibratorBase = object


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write raw bytes via a sibling temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a sibling temporary file + os.replace."""
    _atomic_write_bytes(path, content.encode("utf-8"))


def discover_calibration_images(calib_dir: Path | str, *, max_images: int = 500) -> list[Path]:
    """Deterministically discover and uniformly sample up to ``max_images`` images."""
    if max_images < 1:
        raise ValueError(f"max_images must be >= 1, got {max_images}")
    root = Path(calib_dir)
    if not root.exists():
        raise FileNotFoundError(f"Calibration directory does not exist: {root}")

    candidates = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not candidates:
        raise FileNotFoundError(f"No calibration images found under {root}")
    if len(candidates) <= max_images:
        return candidates
    indices = [int(i * len(candidates) / max_images) for i in range(max_images)]
    return [candidates[idx] for idx in indices]


def _letterbox_bgr(frame_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    """Letterbox BGR uint8 image to square ``(imgsz, imgsz, 3)`` matching Ultralytics."""
    cv2 = _import_cv2()
    h, w = frame_bgr.shape[:2]
    ratio = min(imgsz / float(h), imgsz / float(w))
    new_w = round(w * ratio)
    new_h = round(h * ratio)
    if (w, h) != (new_w, new_h):
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame_bgr

    dw = imgsz - new_w
    dh = imgsz - new_h
    left = round(dw / 2.0 - 0.1)
    right = dw - left
    top = round(dh / 2.0 - 0.1)
    bottom = dh - top
    return cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )


class EntropyCalibrator2(_CalibratorBase):  # type: ignore[misc,valid-type]
    """TensorRT IInt8EntropyCalibrator2 with letterbox RGB preprocessing and disk cache."""

    def __init__(
        self,
        image_paths: Sequence[Path | str],
        *,
        cache_file: Path | str,
        batch_size: int = 4,
        imgsz: int = 640,
        device: str = "cuda:0",
    ) -> None:
        if _CalibratorBase is not object:
            super().__init__()
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if imgsz <= 0 or imgsz % 32 != 0:
            raise ValueError(f"imgsz must be a positive multiple of 32, got {imgsz}")
        self._image_paths = [Path(p) for p in image_paths]
        self._cache_file = Path(cache_file)
        self._batch_size = int(batch_size)
        self._imgsz = int(imgsz)
        self._device = str(device)
        self._index = 0
        self._device_input: Any = None

    def get_batch_size(self) -> int:
        """Return calibration batch size expected by TensorRT."""
        return self._batch_size

    def _preprocess_one(self, path: Path) -> np.ndarray:
        cv2 = _import_cv2()
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read calibration image: {path}")
        padded = _letterbox_bgr(bgr, self._imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
        return np.ascontiguousarray(chw, dtype=np.float32)

    def get_batch(self, names: Sequence[str]) -> list[int] | None:
        """Return CUDA device pointers for the next calibration batch or None when exhausted."""
        del names
        if self._index >= len(self._image_paths):
            return None
        batch_paths = self._image_paths[self._index : self._index + self._batch_size]
        self._index += len(batch_paths)

        samples = [self._preprocess_one(p) for p in batch_paths]
        while len(samples) < self._batch_size:
            samples.append(samples[-1])

        batch_np = np.ascontiguousarray(np.stack(samples, axis=0), dtype=np.float32)
        torch = _import_torch()
        self._device_input = torch.from_numpy(batch_np).to(device=self._device).contiguous()
        return [int(self._device_input.data_ptr())]

    def read_calibration_cache(self) -> bytes | None:
        """Read serialized calibration table from disk if it already exists."""
        if self._cache_file.is_file():
            return self._cache_file.read_bytes()
        return None

    def write_calibration_cache(self, cache: Any) -> None:
        """Atomically persist serialized calibration cache to disk."""
        _atomic_write_bytes(self._cache_file, bytes(cache))


def select_head_fp16_layers(
    network: Any,
    pattern: str = DEFAULT_HEAD_FP16_PATTERN,
) -> list[Any]:
    """Select compute layers in the YOLO11s detect head for FP32 (default) or FP16 (--int8-allow-fp16) constraints during INT8."""
    trt = _import_tensorrt()
    regex = re.compile(pattern)

    allowed_types: set[Any] = {
        trt.LayerType.CONVOLUTION,
        trt.LayerType.ACTIVATION,
        trt.LayerType.SOFTMAX,
    }
    deconv_type = getattr(trt.LayerType, "DECONVOLUTION", None)
    if deconv_type is not None:
        allowed_types.add(deconv_type)

    float_dtypes = {trt.DataType.FLOAT, trt.DataType.HALF}
    selected: list[Any] = []

    for idx in range(int(network.num_layers)):
        layer = network.get_layer(idx)
        name = getattr(layer, "name", "") or ""
        if getattr(layer, "type", None) not in allowed_types:
            continue
        if not regex.search(name):
            continue
        num_outputs = int(getattr(layer, "num_outputs", 0))
        if num_outputs <= 0:
            continue
        outputs_are_float = all(
            layer.get_output(out_idx).dtype in float_dtypes for out_idx in range(num_outputs)
        )
        if not outputs_are_float:
            continue
        selected.append(layer)

    if not selected:
        raise ValueError(
            f"0 layers matched mixed-precision head FP16 pattern {pattern!r} "
            "after filtering compute layer types"
        )
    return selected


def export_yolo_onnx(
    weights_path: Path | str,
    onnx_out: Path | str,
    *,
    imgsz: int = 640,
    opset: int = 17,
    slim: bool = True,
) -> Path:
    """Export Ultralytics YOLO11s weights directly to batch-dynamic ONNX at ``onnx_out``."""
    if imgsz <= 0 or imgsz % 32 != 0:
        raise ValueError(f"imgsz must be a positive multiple of 32, got {imgsz}")
    weights = Path(weights_path)
    if not weights.is_file():
        raise FileNotFoundError(f"YOLO weights file not found: {weights}")

    out_path = Path(onnx_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")

    torch = _import_torch()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ultralytics_missing_error() from exc

    yolo = YOLO(str(weights))
    inner_model = yolo.model
    inner_model.eval()
    inner_model.to("cpu")
    model_seq = getattr(inner_model, "model", None)
    if model_seq is not None and len(model_seq) > 0:
        model_seq[-1].export = True

    dummy = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32, device="cpu")
    try:
        with torch.no_grad():
            torch.onnx.export(
                inner_model,
                dummy,
                str(tmp_onnx),
                opset_version=opset,
                dynamo=False,
                do_constant_folding=True,
                input_names=["images"],
                output_names=["output0"],
                dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}},
            )
        if slim:
            try:
                import onnx
                import onnxslim

                slimmed_model = onnxslim.slim(str(tmp_onnx))
                onnx.save(slimmed_model, str(tmp_onnx))
            except (ImportError, RuntimeError, ValueError, TypeError, OSError, AssertionError) as exc:
                print(
                    f"[export_trt] Warning: onnxslim failed ({exc}); keeping raw ONNX.",
                    file=sys.stderr,
                )
        os.replace(tmp_onnx, out_path)
    finally:
        if tmp_onnx.exists():
            tmp_onnx.unlink(missing_ok=True)

    return out_path


def _default_shapes_for_role(
    model_role: str,
    *,
    imgsz: int,
    min_batch: int | None,
    opt_batch: int | None,
    max_batch: int | None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if model_role == "detect":
        b_min = 1 if min_batch is None else int(min_batch)
        b_opt = 4 if opt_batch is None else int(opt_batch)
        b_max = 4 if max_batch is None else int(max_batch)
        return (
            (b_min, 3, imgsz, imgsz),
            (b_opt, 3, imgsz, imgsz),
            (b_max, 3, imgsz, imgsz),
        )
    if model_role == "reid":
        b_min = 1 if min_batch is None else int(min_batch)
        b_opt = 8 if opt_batch is None else int(opt_batch)
        b_max = 32 if max_batch is None else int(max_batch)
        return (
            (b_min, 3, 256, 256),
            (b_opt, 3, 256, 256),
            (b_max, 3, 256, 256),
        )
    raise ValueError(f"Unsupported model_role: {model_role!r}")


def build_trt_engine(
    *,
    onnx_path: Path | str,
    engine_out: Path | str,
    model_role: str,
    precision: str = "fp16",
    imgsz: int = 640,
    min_shape: tuple[int, ...] | None = None,
    opt_shape: tuple[int, ...] | None = None,
    max_shape: tuple[int, ...] | None = None,
    min_batch: int | None = None,
    opt_batch: int | None = None,
    max_batch: int | None = None,
    calib_dir: Path | str | None = None,
    calib_cache: Path | str | None = None,
    max_calib_images: int = 500,
    mixed_precision_head_fp16: bool = False,
    int8_allow_fp16: bool = False,
    head_fp16_pattern: str = DEFAULT_HEAD_FP16_PATTERN,
    workspace_mb: int = 2048,
    device: str = "cuda:0",
) -> tuple[Path, Path]:
    """Compile an ONNX model into a TensorRT 10.x engine and write atomic sidecar metadata."""
    if precision not in {"fp16", "int8"}:
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp16' or 'int8'")
    if model_role not in {"detect", "reid"}:
        raise ValueError(f"Unsupported model_role {model_role!r}; expected 'detect' or 'reid'")
    if model_role == "detect" and (imgsz <= 0 or imgsz % 32 != 0):
        raise ValueError(f"imgsz must be a positive multiple of 32, got {imgsz}")

    onnx_file = Path(onnx_path)
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_file}")
    engine_path = Path(engine_out)

    trt = _import_tensorrt()
    torch = _import_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to build a TensorRT engine")

    device_index = _parse_cuda_device_index(device)
    major, minor = torch.cuda.get_device_capability(device_index)
    sm_capability = f"{major}.{minor}"

    default_min, default_opt, default_max = _default_shapes_for_role(
        model_role,
        imgsz=imgsz,
        min_batch=min_batch,
        opt_batch=opt_batch,
        max_batch=max_batch,
    )
    resolved_min = tuple(min_shape) if min_shape is not None else default_min
    resolved_opt = tuple(opt_shape) if opt_shape is not None else default_opt
    resolved_max = tuple(max_shape) if max_shape is not None else default_max

    logger = _get_trt_logger()
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_file)):
        errors = [str(parser.get_error(i)) for i in range(int(parser.num_errors))]
        raise RuntimeError(f"Failed to parse ONNX {onnx_file}: {errors}")

    if int(network.num_inputs) < 1 or int(network.num_outputs) < 1:
        raise RuntimeError(
            f"ONNX network must have >=1 input and >=1 output, got "
            f"inputs={network.num_inputs}, outputs={network.num_outputs}"
        )

    input_name = str(network.get_input(0).name)
    output_names = [str(network.get_output(i).name) for i in range(int(network.num_outputs))]

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * 1024 * 1024)

    profile = builder.create_optimization_profile()
    profile.set_shape(input_name, resolved_min, resolved_opt, resolved_max)
    config.add_optimization_profile(profile)
    if precision == "fp16" or (precision == "int8" and int8_allow_fp16):
        config.set_flag(trt.BuilderFlag.FP16)

    effective_precision = "fp16"
    calibrator: EntropyCalibrator2 | None = None
    if precision == "int8":
        if model_role != "detect":
            raise ValueError("INT8 PTQ calibration is only configured for --task detect")
        cache_path = (
            Path(calib_cache) if calib_cache is not None else engine_path.with_suffix(".calib")
        )
        if cache_path.is_file():
            calib_images = []
        elif calib_dir is not None:
            calib_images = discover_calibration_images(calib_dir, max_images=max_calib_images)
        else:
            raise ValueError("--calib-dir is required for INT8 build when no --calib-cache exists")

        calibrator = EntropyCalibrator2(
            calib_images,
            cache_file=cache_path,
            batch_size=int(resolved_opt[0]),
            imgsz=int(resolved_opt[2]),
            device=device,
        )
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = calibrator
        effective_precision = "int8"

        if mixed_precision_head_fp16:
            config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
            head_dtype = trt.DataType.HALF if int8_allow_fp16 else trt.DataType.FLOAT
            head_layers = select_head_fp16_layers(network, head_fp16_pattern)
            for layer in head_layers:
                layer.precision = head_dtype
                for out_idx in range(int(layer.num_outputs)):
                    if layer.get_output(out_idx).dtype in (trt.DataType.FLOAT, trt.DataType.HALF):
                        layer.set_output_type(out_idx, head_dtype)
            effective_precision = "int8_mixed"

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(
            f"TensorRT build_serialized_network returned None for {onnx_file} "
            f"({effective_precision})"
        )
    engine_bytes = bytes(serialized)
    del serialized
    if not engine_bytes:
        raise RuntimeError(f"TensorRT produced empty engine bytes for {onnx_file}")

    onnx_sha = sha256_file(onnx_file)
    engine_sha = hashlib.sha256(engine_bytes).hexdigest()

    if model_role == "detect":
        preprocess: dict[str, Any] = {
            "imgsz": int(resolved_opt[2]),
            "to_rgb": True,
            "scale": 1.0 / 255.0,
            "letterbox_pad": 114,
        }
    else:
        preprocess = {
            "input_size_hw": [int(resolved_opt[2]), int(resolved_opt[3])],
            "to_rgb": False,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }

    meta = TrtEngineMeta(
        schema_version="1.0",
        model_role=model_role,
        precision=effective_precision,
        trt_version=str(trt.__version__),
        sm_capability=sm_capability,
        onnx_sha256=onnx_sha,
        engine_sha256=engine_sha,
        input_name=input_name,
        output_names=output_names,
        input_shapes={
            "min": list(resolved_min),
            "opt": list(resolved_opt),
            "max": list(resolved_max),
        },
        preprocess=preprocess,
    )

    _atomic_write_bytes(engine_path, engine_bytes)
    meta_path = meta_path_for_engine(engine_path)
    _atomic_write_text(meta_path, json.dumps(meta.to_dict(), indent=2) + "\n")
    return engine_path, meta_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ONNX export and TensorRT engine build."""
    parser = argparse.ArgumentParser(
        description="Export ONNX and build TensorRT 10.x FP16/INT8 engines with sidecar metadata."
    )
    parser.add_argument(
        "--task",
        choices=("detect", "reid"),
        required=True,
        help="Model role to export/compile ('detect' for YOLO11s, 'reid' for ResNet34).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/yolo11s.pt"),
        help="PyTorch weights path for --task detect when exporting ONNX.",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=None,
        help="Existing ONNX path (skips PyTorch ONNX export when provided).",
    )
    parser.add_argument(
        "--onnx-out",
        type=Path,
        default=None,
        help="Output ONNX path when exporting from PyTorch weights.",
    )
    parser.add_argument(
        "--engine-out",
        type=Path,
        required=True,
        help="Destination TensorRT .engine file path.",
    )
    parser.add_argument(
        "--precision",
        choices=("fp16", "int8"),
        default="fp16",
        help="Target TensorRT precision.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Detector square input resolution (multiple of 32).",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=Path("data/prepared/visdrone_mot"),
        help="Calibration image directory for --precision int8.",
    )
    parser.add_argument(
        "--calib-cache",
        type=Path,
        default=None,
        help="Optional calibration cache path (defaults to <engine-out>.calib).",
    )
    parser.add_argument(
        "--max-calib-images",
        type=int,
        default=500,
        help="Maximum calibration images sampled deterministically from --calib-dir.",
    )
    parser.add_argument(
        "--mixed-precision-head-fp16",
        "--mixed-precision-head-fp32",
        dest="mixed_precision_head_fp16",
        action="store_true",
        help=(
            "Keep YOLO11s detect head Conv/DFL/Sigmoid layers in FP32 (default) "
            "or FP16 (when --int8-allow-fp16 is set) during INT8 build."
        ),
    )
    parser.add_argument(
        "--int8-allow-fp16",
        action="store_true",
        default=False,
        help=(
            "Also set BuilderFlag.FP16 during --precision int8 builds. "
            "Disabled by default because TRT 10.16 on Blackwell (sm_120) hits a "
            "MyelinCheckException when FP16 and INT8+calibrator are combined."
        ),
    )
    parser.add_argument(
        "--head-fp16-pattern",
        type=str,
        default=DEFAULT_HEAD_FP16_PATTERN,
        help="Regex matching detect head layers kept in FP32 (default during INT8) or FP16 (when --int8-allow-fp16 is set).",
    )
    parser.add_argument(
        "--min-batch",
        type=int,
        default=None,
        help="Override min optimization profile batch size.",
    )
    parser.add_argument(
        "--opt-batch",
        type=int,
        default=None,
        help="Override opt optimization profile batch size.",
    )
    parser.add_argument(
        "--max-batch",
        type=int,
        default=None,
        help="Override max optimization profile batch size.",
    )
    parser.add_argument(
        "--workspace-mb",
        type=int,
        default=2048,
        help="TensorRT builder workspace limit in MiB.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Target CUDA device (e.g. cuda:0).",
    )
    parser.add_argument(
        "--no-slim",
        action="store_true",
        help="Disable onnxslim optimization after YOLO ONNX export.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for exporting ONNX and compiling TensorRT engines."""
    args = parse_args(argv)

    if args.task == "detect":
        if args.onnx is not None:
            onnx_path = args.onnx
        else:
            onnx_out = args.onnx_out or args.engine_out.with_suffix(".onnx")
            onnx_path = export_yolo_onnx(
                args.weights,
                onnx_out,
                imgsz=args.imgsz,
                slim=not args.no_slim,
            )
    else:
        onnx_path = args.onnx or Path("models/resnet34_veri776.onnx")

    engine_path, meta_path = build_trt_engine(
        onnx_path=onnx_path,
        engine_out=args.engine_out,
        model_role=args.task,
        precision=args.precision,
        imgsz=args.imgsz,
        min_batch=args.min_batch,
        opt_batch=args.opt_batch,
        max_batch=args.max_batch,
        calib_dir=args.calib_dir if args.precision == "int8" else None,
        calib_cache=args.calib_cache,
        max_calib_images=args.max_calib_images,
        mixed_precision_head_fp16=args.mixed_precision_head_fp16,
        int8_allow_fp16=args.int8_allow_fp16,
        head_fp16_pattern=args.head_fp16_pattern,
        workspace_mb=args.workspace_mb,
        device=args.device,
    )
    print(f"Built TensorRT engine: {engine_path}")
    print(f"Wrote engine metadata: {meta_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
