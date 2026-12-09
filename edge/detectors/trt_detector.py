"""TensorRT 10.x object detector backend with CPU/GPU letterbox preprocessing and float32 NMS."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from common.errors import ErrorCode
from edge.detectors.base import BaseDetector, empty_detection
from edge.detectors.cached_detector import compute_cache_key
from eval.class_mapping import CLASS_MAP_VERSION, COCO_TO_CANONICAL
from tracking.types import Detection

if TYPE_CHECKING:
    from common.trt_runtime import TrtEngineRunner

logger = logging.getLogger(__name__)

_MAX_NMS_BOXES = 30_000


def _validate_int(value: Any, name: str, *, min_value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__} ({value!r})")
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return val


def _validate_unit_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    return val


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__} ({value!r})")
    return bool(value)


def _resolve_engine_path(
    model_path: str | Path | None,
    engine_path: str | Path | None,
    runner: Any | None,
) -> Path | None:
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
        raise ValueError("Either model_path, engine_path, or runner must be provided for TrtDetector")
    return Path(resolved) if resolved is not None else None


def _compute_letterbox(
    orig_h: int,
    orig_w: int,
    imgsz: int,
) -> tuple[int, int, int, int, float, float]:
    """Compute Ultralytics-compatible letterbox resize and padding parameters."""
    gain = min(imgsz / orig_h, imgsz / orig_w)
    new_h = max(round(orig_h * gain), 1)
    new_w = max(round(orig_w * gain), 1)
    gain_y = new_h / orig_h
    gain_x = new_w / orig_w
    pad_x = round((imgsz - new_w) / 2 - 0.1)
    pad_y = round((imgsz - new_h) / 2 - 0.1)
    return new_h, new_w, pad_y, pad_x, gain_y, gain_x


def _validate_frame(frame: np.ndarray, idx: int) -> tuple[int, int]:
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.shape[0] < 1
        or frame.shape[1] < 1
    ):
        raise ValueError(
            f"Frame at index {idx} must be a non-empty 3-channel uint8 BGR ndarray, "
            f"got {type(frame).__name__}"
        )
    return int(frame.shape[0]), int(frame.shape[1])


def _xywh_to_finite_xyxy(
    boxes_xywh: Any,
    scores: Any,
    canonical_cls: Any,
    torch_mod: Any,
    b_idx: Any | None = None,
) -> tuple[Any, Any, Any, Any | None]:
    """Convert xywh boxes to float32 xyxy and filter non-finite rows with CV_MODEL_005 warning."""
    boxes_f32 = boxes_xywh.to(dtype=torch_mod.float32)
    scores_f32 = scores.to(dtype=torch_mod.float32)
    half_w = boxes_f32[:, 2] * 0.5
    half_h = boxes_f32[:, 3] * 0.5
    boxes_xyxy = torch_mod.stack(
        (
            boxes_f32[:, 0] - half_w,
            boxes_f32[:, 1] - half_h,
            boxes_f32[:, 0] + half_w,
            boxes_f32[:, 1] + half_h,
        ),
        dim=1,
    )
    finite_t = torch_mod.isfinite(boxes_xyxy).all(dim=1) & torch_mod.isfinite(scores_f32)
    if not bool(finite_t.all()):
        dropped = int((~finite_t).sum().item())
        logger.warning(
            "%s: dropped %d non-finite detection box(es) before NMS",
            ErrorCode.CV_MODEL_005.value,
            dropped,
        )
        boxes_xyxy = boxes_xyxy[finite_t]
        scores_f32 = scores_f32[finite_t]
        canonical_cls = canonical_cls[finite_t]
        if b_idx is not None:
            b_idx = b_idx[finite_t]
    return boxes_xyxy, scores_f32, canonical_cls, b_idx


def _package_image_detection(
    xyxy_np: np.ndarray,
    conf_np: np.ndarray,
    cls_np: np.ndarray,
    geom: tuple[int, int, int, int, float, float],
) -> Detection:
    """Un-letterbox, clip to original image bounds, drop non-finite boxes, and package Detection."""
    if xyxy_np.shape[0] == 0:
        return empty_detection()
    orig_h, orig_w, pad_y, pad_x, gain_y, gain_x = geom
    scaled = xyxy_np.astype(np.float32, copy=True)
    scaled[:, 0::2] = np.clip((scaled[:, 0::2] - pad_x) / gain_x, 0.0, float(orig_w))
    scaled[:, 1::2] = np.clip((scaled[:, 1::2] - pad_y) / gain_y, 0.0, float(orig_h))
    conf_f32 = conf_np.astype(np.float32, copy=False)
    cls_i32 = cls_np.astype(np.int32, copy=False)

    finite_np = np.isfinite(scaled).all(axis=1) & np.isfinite(conf_f32)
    if not bool(np.all(finite_np)):
        logger.warning(
            "%s: dropped %d non-finite scaled detection box(es)",
            ErrorCode.CV_MODEL_005.value,
            int((~finite_np).sum()),
        )
        scaled = scaled[finite_np]
        conf_f32 = conf_f32[finite_np]
        cls_i32 = cls_i32[finite_np]

    if len(scaled) == 0:
        return empty_detection()
    return Detection(
        xyxy=np.ascontiguousarray(scaled, dtype=np.float32),
        conf=np.ascontiguousarray(conf_f32, dtype=np.float32),
        cls_id=np.ascontiguousarray(cls_i32, dtype=np.int32),
    )


class TrtDetector(BaseDetector):
    """Decoupled TensorRT 10.x YOLO detector emitting canonical 6-class detections."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        engine_path: str | Path | None = None,
        imgsz: int = 640,
        conf_floor: float = 0.10,
        iou: float = 0.70,
        max_det: int = 500,
        agnostic_nms: bool = True,
        device: str = "cuda:0",
        preprocess_mode: Literal["cpu", "gpu"] = "cpu",
        runner: TrtEngineRunner | None = None,
    ) -> None:
        self._engine_path = _resolve_engine_path(model_path, engine_path, runner)
        imgsz_val = _validate_int(imgsz, "imgsz", min_value=32)
        if imgsz_val % 32 != 0:
            raise ValueError(f"imgsz must be divisible by 32, got {imgsz_val!r}")
        self._imgsz = imgsz_val
        self._conf_floor = _validate_unit_float(conf_floor, "conf_floor")
        self._iou = _validate_unit_float(iou, "iou")
        self._max_det = _validate_int(max_det, "max_det", min_value=1)
        self._agnostic_nms = _validate_bool(agnostic_nms, "agnostic_nms")
        self._device = str(device)
        if preprocess_mode not in ("cpu", "gpu"):
            raise ValueError(
                f"preprocess_mode must be 'cpu' or 'gpu', got {preprocess_mode!r}"
            )
        self._preprocess_mode: Literal["cpu", "gpu"] = preprocess_mode

        if runner is None:
            from common.trt_runtime import TrtEngineRunner

            assert self._engine_path is not None
            self._runner: Any = TrtEngineRunner(self._engine_path, device=self._device)
        else:
            self._runner = runner

        raw_max_batch = getattr(self._runner, "max_batch_size", None)
        if raw_max_batch is None:
            raw_max_batch = self._runner.meta.input_shapes["max"][0]
        self._max_batch = _validate_int(raw_max_batch, "max_batch_size", min_value=1)
        self._coco_lookup_cache: dict[tuple[str, int], Any] = {}
        self._gpu_u8_buf: Any = None
        self._gpu_u8_key: tuple[str, int, int] | None = None

    def cache_metadata(self) -> dict[str, Any]:
        """Return cache-invalidating metadata dictionary for this TensorRT detector."""
        meta = self._runner.meta
        return {
            "backend": "trt",
            "engine_sha256": meta.engine_sha256,
            "trt_version": meta.trt_version,
            "precision": meta.precision,
            "preprocess_mode": self._preprocess_mode,
            "imgsz": self._imgsz,
            "conf_floor": self._conf_floor,
            "iou": self._iou,
            "max_det": self._max_det,
            "agnostic_nms": self._agnostic_nms,
            "class_map_version": CLASS_MAP_VERSION,
        }

    def cache_key(self) -> str:
        """Compute deterministic 16-char SHA-256 cache key for this detector configuration."""
        return compute_cache_key(self.cache_metadata())

    def warmup(self) -> None:
        """Warm TensorRT kernels via the underlying TrtEngineRunner."""
        self._runner.warmup()

    def _preprocess_chunk(
        self,
        chunk: Sequence[np.ndarray],
        torch_mod: Any,
    ) -> tuple[Any, list[tuple[int, int, int, int, float, float]]]:
        imgsz = self._imgsz
        geom_list: list[tuple[int, int, int, int, float, float]] = []

        if self._preprocess_mode == "cpu":
            import cv2

            batch_np = np.empty((len(chunk), 3, imgsz, imgsz), dtype=np.float32)
            for idx, frame in enumerate(chunk):
                orig_h, orig_w = _validate_frame(frame, idx)
                new_h, new_w, pad_y, pad_x, gain_y, gain_x = _compute_letterbox(
                    orig_h, orig_w, imgsz
                )
                geom_list.append((orig_h, orig_w, pad_y, pad_x, gain_y, gain_x))
                resized = (
                    cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    if (new_h, new_w) != (orig_h, orig_w)
                    else frame
                )
                bottom = imgsz - new_h - pad_y
                right = imgsz - new_w - pad_x
                padded = cv2.copyMakeBorder(
                    resized,
                    pad_y,
                    bottom,
                    pad_x,
                    right,
                    cv2.BORDER_CONSTANT,
                    value=(114, 114, 114),
                )
                rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
                batch_np[idx] = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
            return torch_mod.from_numpy(np.ascontiguousarray(batch_np)), geom_list

        import torch.nn.functional as F

        shapes = [_validate_frame(frame, idx) for idx, frame in enumerate(chunk)]
        target_device = str(getattr(self._runner, "device", self._device))
        batch_t = torch_mod.full(
            (len(chunk), 3, imgsz, imgsz),
            114.0 / 255.0,
            dtype=torch_mod.float32,
            device=target_device,
        )
        if not shapes:
            return batch_t, geom_list

        if len(set(shapes)) == 1:
            orig_h, orig_w = shapes[0]
            new_h, new_w, pad_y, pad_x, gain_y, gain_x = _compute_letterbox(
                orig_h, orig_w, imgsz
            )
            geom = (orig_h, orig_w, pad_y, pad_x, gain_y, gain_x)
            geom_list.extend([geom] * len(chunk))

            buf_key = (target_device, orig_h, orig_w)
            gpu_u8_full = self._gpu_u8_buf
            if (
                gpu_u8_full is None
                or self._gpu_u8_key != buf_key
                or int(gpu_u8_full.shape[0]) < len(chunk)
            ):
                gpu_u8_full = torch_mod.empty(
                    (len(chunk), orig_h, orig_w, 3),
                    dtype=torch_mod.uint8,
                    device=target_device,
                )
                self._gpu_u8_buf = gpu_u8_full
                self._gpu_u8_key = buf_key
            gpu_u8 = gpu_u8_full[: len(chunk)]

            is_cuda = target_device.startswith("cuda")
            for idx, frame in enumerate(chunk):
                contig = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
                src_t = torch_mod.from_numpy(contig)
                if hasattr(gpu_u8[idx], "copy_"):
                    gpu_u8[idx].copy_(src_t, non_blocking=is_cuda)
                else:
                    gpu_u8[idx] = src_t.to(device=target_device)

            work_dtype = torch_mod.float16 if is_cuda else torch_mod.float32
            t = gpu_u8.permute(0, 3, 1, 2).to(dtype=work_dtype)
            if (new_h, new_w) != (orig_h, orig_w):
                t = F.interpolate(
                    t,
                    size=(new_h, new_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )
            batch_t[:, :, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = (
                t.flip(1).to(dtype=torch_mod.float32).mul_(1.0 / 255.0)
            )
            return batch_t, geom_list

        for idx, (frame, (orig_h, orig_w)) in enumerate(zip(chunk, shapes, strict=True)):
            new_h, new_w, pad_y, pad_x, gain_y, gain_x = _compute_letterbox(
                orig_h, orig_w, imgsz
            )
            geom_list.append((orig_h, orig_w, pad_y, pad_x, gain_y, gain_x))
            t = torch_mod.from_numpy(np.ascontiguousarray(frame)).to(device=target_device)
            t = t.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch_mod.float32) * (
                1.0 / 255.0
            )
            if (new_h, new_w) != (orig_h, orig_w):
                t = F.interpolate(
                    t,
                    size=(new_h, new_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )
            batch_t[idx, :, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = t[0]
        return batch_t, geom_list

    def _postprocess_chunk(
        self,
        raw_output: Any,
        geom_list: list[tuple[int, int, int, int, float, float]],
        torch_mod: Any,
        tv_ops: Any,
    ) -> list[Detection]:
        preds = raw_output.to(dtype=torch_mod.float32)
        if preds.ndim != 3 or preds.shape[0] != len(geom_list) or preds.shape[1] < 5:
            raise ValueError(
                f"Expected TensorRT detector output shape ({len(geom_list)}, >=5, N), "
                f"got {tuple(preds.shape)}"
            )
        preds = preds.transpose(1, 2)  # (B, N, 4 + num_classes)
        num_classes = int(preds.shape[2]) - 4
        lookup_size = max(num_classes, max(COCO_TO_CANONICAL) + 1)
        cache_key = (str(preds.device), lookup_size)
        coco_lookup = self._coco_lookup_cache.get(cache_key)
        if coco_lookup is None:
            coco_lookup = torch_mod.full(
                (lookup_size,), -1, dtype=torch_mod.int64, device=preds.device
            )
            for coco_id, canonical_id in COCO_TO_CANONICAL.items():
                if coco_id < lookup_size:
                    coco_lookup[coco_id] = canonical_id
            self._coco_lookup_cache[cache_key] = coco_lookup

        coord_min = -float(self._imgsz) * 2.0
        coord_max = float(self._imgsz) * 3.0
        class_stride = max(8, max(COCO_TO_CANONICAL.values(), default=0) + 1)

        if hasattr(tv_ops, "batched_nms") and hasattr(preds, "nonzero"):
            scores, coco_cls = preds[:, :, 4:].max(dim=2)
            canonical_cls = coco_lookup[coco_cls]
            valid_mask = (scores > self._conf_floor) & (canonical_cls >= 0)
            per_image_counts = valid_mask.sum(dim=1)
            max_per_image = int(per_image_counts.max().item()) if len(geom_list) > 0 else 0
            if max_per_image == 0:
                return [empty_detection() for _ in geom_list]
            if max_per_image <= _MAX_NMS_BOXES:
                nz = valid_mask.nonzero(as_tuple=False)
                b_idx = nz[:, 0]
                n_idx = nz[:, 1]
                boxes_xywh = preds[b_idx, n_idx, :4]
                sel_scores = scores[b_idx, n_idx]
                sel_cls = canonical_cls[b_idx, n_idx]

                boxes_xyxy, sel_scores, sel_cls, b_idx = _xywh_to_finite_xyxy(
                    boxes_xywh, sel_scores, sel_cls, torch_mod, b_idx=b_idx
                )
                assert b_idx is not None
                if boxes_xyxy.shape[0] == 0:
                    return [empty_detection() for _ in geom_list]
                boxes_xyxy = boxes_xyxy.clamp(min=coord_min, max=coord_max)
                nms_boxes = boxes_xyxy - coord_min

                nms_idxs = b_idx if self._agnostic_nms else (b_idx * class_stride + sel_cls)
                keep = tv_ops.batched_nms(nms_boxes, sel_scores, nms_idxs, self._iou)
                if int(keep.numel()) == 0:
                    return [empty_detection() for _ in geom_list]

                keep_b_np = b_idx[keep].detach().cpu().numpy()
                keep_xyxy_np = boxes_xyxy[keep].detach().cpu().numpy().astype(np.float32, copy=False)
                keep_conf_np = sel_scores[keep].detach().cpu().numpy().astype(np.float32, copy=False)
                keep_cls_np = sel_cls[keep].detach().cpu().numpy().astype(np.int32, copy=False)

                return [
                    _package_image_detection(
                        keep_xyxy_np[sel],
                        keep_conf_np[sel],
                        keep_cls_np[sel],
                        geom,
                    )
                    for idx, geom in enumerate(geom_list)
                    for sel in (np.flatnonzero(keep_b_np == idx)[: self._max_det],)
                ]

        detections: list[Detection] = []
        for idx, geom in enumerate(geom_list):
            pred_i = preds[idx]
            scores, coco_cls = pred_i[:, 4:].max(dim=1)
            conf_mask = scores > self._conf_floor
            if not bool(conf_mask.any()):
                detections.append(empty_detection())
                continue

            boxes_xywh = pred_i[conf_mask, :4]
            scores = scores[conf_mask]
            canonical_cls = coco_lookup[coco_cls[conf_mask]]
            target_mask = canonical_cls >= 0
            if not bool(target_mask.any()):
                detections.append(empty_detection())
                continue

            boxes_xywh = boxes_xywh[target_mask]
            scores = scores[target_mask]
            canonical_cls = canonical_cls[target_mask]

            if int(scores.numel()) > _MAX_NMS_BOXES:
                top_idx = scores.argsort(descending=True)[:_MAX_NMS_BOXES]
                boxes_xywh = boxes_xywh[top_idx]
                scores = scores[top_idx]
                canonical_cls = canonical_cls[top_idx]

            boxes_xyxy, scores, canonical_cls, _ = _xywh_to_finite_xyxy(
                boxes_xywh, scores, canonical_cls, torch_mod
            )
            if boxes_xyxy.shape[0] == 0:
                detections.append(empty_detection())
                continue
            boxes_xyxy = boxes_xyxy.clamp(min=coord_min, max=coord_max)

            if self._agnostic_nms:
                keep = tv_ops.nms(boxes_xyxy, scores, self._iou)
            else:
                keep = tv_ops.batched_nms(boxes_xyxy - coord_min, scores, canonical_cls, self._iou)
            keep = keep[: self._max_det]

            xyxy_np = boxes_xyxy[keep].detach().cpu().numpy().astype(np.float32, copy=False)
            conf_np = scores[keep].detach().cpu().numpy().astype(np.float32, copy=False)
            cls_np = canonical_cls[keep].detach().cpu().numpy().astype(np.int32, copy=False)
            detections.append(_package_image_detection(xyxy_np, conf_np, cls_np, geom))
        return detections

    def predict_batch(self, frames: Sequence[np.ndarray]) -> list[Detection]:
        """Run TensorRT detection in max_batch-sized chunks and return canonical Detections."""
        if not frames:
            return []

        import torch
        import torchvision.ops as tv_ops

        output_names = self._runner.meta.output_names
        if not output_names:
            raise ValueError("TensorRT detector runner metadata has empty output_names")
        output_name = output_names[0]
        results: list[Detection] = []
        for start in range(0, len(frames), self._max_batch):
            chunk = frames[start : start + self._max_batch]
            batch_tensor, geom_list = self._preprocess_chunk(chunk, torch)
            outputs = self._runner.infer(batch_tensor)
            if output_name not in outputs:
                raise KeyError(
                    f"Expected TensorRT output binding {output_name!r} in runner outputs, "
                    f"got {sorted(outputs.keys())}"
                )
            raw_out = outputs[output_name]
            results.extend(self._postprocess_chunk(raw_out, geom_list, torch, tv_ops))
        return results
