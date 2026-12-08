"""Buffered IoU (C-BIoU), Size-Ratio Guard, and finite Hungarian matching."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

_DISALLOWED_COST: float = 1e6
_MIN_RATIO_SIZE: float = 1e-3


def _validate_boxes(boxes: np.ndarray, name: str) -> np.ndarray:
    """Validate an (N, 4) finite XYXY box array and return a float64 view/copy."""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"{name} must have shape (N, 4), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return arr


def _to_finite_float(value: float, name: str) -> float:
    """Convert a non-bool numeric value to a finite float."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_beta(beta: float) -> float:
    """Validate that expansion factor beta is finite and >= 0.0."""
    val = _to_finite_float(beta, "beta")
    if val < 0.0:
        raise ValueError(f"beta must be >= 0.0, got {beta!r}")
    return val


def _validate_min_biou(min_biou: float) -> float:
    """Validate that min_biou is finite and in (0.0, 1.0]."""
    val = _to_finite_float(min_biou, "min_biou")
    if val <= 0.0 or val > 1.0:
        raise ValueError(f"min_biou must be in (0.0, 1.0], got {min_biou!r}")
    return val


def _validate_size_ratio_max(size_ratio_max: float | None) -> float | None:
    """Validate size_ratio_max: None or <= 0 disables guard; otherwise >= 1.0."""
    if size_ratio_max is None:
        return None
    val = _to_finite_float(size_ratio_max, "size_ratio_max")
    if val <= 0.0:
        return None
    if val < 1.0:
        raise ValueError(
            f"size_ratio_max must be None, <= 0.0, or >= 1.0, got {size_ratio_max!r}"
        )
    return val


def _extract_safe_wh(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract non-negative widths and heights from (N, 4) XYXY boxes."""
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return w, h


def _expand_boxes(boxes: np.ndarray, beta: float) -> np.ndarray:
    """Expand boxes symmetrically around their centers without boundary clipping."""
    if beta == 0.0:
        return boxes
    w, h = _extract_safe_wh(boxes)
    xc = 0.5 * (boxes[:, 0] + boxes[:, 2])
    yc = 0.5 * (boxes[:, 1] + boxes[:, 3])
    half_w = 0.5 * w * (1.0 + beta)
    half_h = 0.5 * h * (1.0 + beta)
    return np.stack((xc - half_w, yc - half_h, xc + half_w, yc + half_h), axis=1)


def _pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (N, M) safely for zero-area/inverted boxes."""
    w_a, h_a = _extract_safe_wh(boxes_a)
    w_b, h_b = _extract_safe_wh(boxes_b)
    area_a = w_a * h_a
    area_b = w_b * h_b

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(inter_x2 - inter_x1, 0.0)
    inter_h = np.maximum(inter_y2 - inter_y1, 0.0)
    inter = inter_w * inter_h

    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.zeros_like(union, dtype=np.float64)
    np.divide(inter, union, out=iou, where=union > 0.0)
    np.clip(iou, 0.0, 1.0, out=iou)
    return iou


def _size_ratio_rejection_core(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    ratio_limit: float,
) -> np.ndarray:
    """Compute boolean (N, M) rejection mask for excessive width or height ratio."""
    w_a, h_a = _extract_safe_wh(boxes_a)
    w_b, h_b = _extract_safe_wh(boxes_b)

    w_a_safe = np.maximum(w_a, _MIN_RATIO_SIZE)[:, None]
    h_a_safe = np.maximum(h_a, _MIN_RATIO_SIZE)[:, None]
    w_b_safe = np.maximum(w_b, _MIN_RATIO_SIZE)[None, :]
    h_b_safe = np.maximum(h_b, _MIN_RATIO_SIZE)[None, :]

    w_ratio = np.maximum(w_a_safe / w_b_safe, w_b_safe / w_a_safe)
    h_ratio = np.maximum(h_a_safe / h_b_safe, h_b_safe / h_a_safe)
    return (w_ratio > ratio_limit) | (h_ratio > ratio_limit)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute standard pairwise IoU matrix of shape (N, M) for XYXY boxes."""
    return compute_biou_matrix(boxes_a, boxes_b, beta=0.0)


def compute_biou_matrix(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    beta: float = 0.0,
) -> np.ndarray:
    """Compute center-preserving Buffered IoU matrix of shape (N, M) for XYXY boxes."""
    arr_a = _validate_boxes(boxes_a, "boxes_a")
    arr_b = _validate_boxes(boxes_b, "boxes_b")
    beta_val = _validate_beta(beta)

    n, m = arr_a.shape[0], arr_b.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)

    return _pairwise_iou(_expand_boxes(arr_a, beta_val), _expand_boxes(arr_b, beta_val))


def compute_size_ratio_rejection(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    size_ratio_max: float | None,
) -> np.ndarray:
    """Compute boolean (N, M) mask where width or height ratio exceeds size_ratio_max."""
    arr_a = _validate_boxes(boxes_a, "boxes_a")
    arr_b = _validate_boxes(boxes_b, "boxes_b")
    ratio_limit = _validate_size_ratio_max(size_ratio_max)

    n, m = arr_a.shape[0], arr_b.shape[0]
    if ratio_limit is None or n == 0 or m == 0:
        return np.zeros((n, m), dtype=bool)

    return _size_ratio_rejection_core(arr_a, arr_b, ratio_limit)


def linear_match(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    *,
    beta: float = 0.0,
    min_biou: float = 0.20,
    size_ratio_max: float | None = 2.5,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match two (N, 4)/(M, 4) XYXY box sets via finite Hungarian assignment.

    Returns (matched_pairs, unmatched_row_indices, unmatched_col_indices) with
    all index lists sorted ascending.
    """
    arr_a = _validate_boxes(boxes_a, "boxes_a")
    arr_b = _validate_boxes(boxes_b, "boxes_b")
    beta_val = _validate_beta(beta)
    min_biou_val = _validate_min_biou(min_biou)
    ratio_limit = _validate_size_ratio_max(size_ratio_max)

    n, m = arr_a.shape[0], arr_b.shape[0]
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))

    biou = _pairwise_iou(_expand_boxes(arr_a, beta_val), _expand_boxes(arr_b, beta_val))
    if ratio_limit is not None:
        size_rejected = _size_ratio_rejection_core(arr_a, arr_b, ratio_limit)
    else:
        size_rejected = np.zeros((n, m), dtype=bool)

    invalid_mask = (biou <= 0.0) | (biou < min_biou_val) | size_rejected
    cost = 1.0 - biou
    cost[invalid_mask] = _DISALLOWED_COST

    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    for r_raw, c_raw in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        r = int(r_raw)
        c = int(c_raw)
        if not invalid_mask[r, c]:
            matched.append((r, c))
            matched_rows.add(r)
            matched_cols.add(c)

    unmatched_rows = [i for i in range(n) if i not in matched_rows]
    unmatched_cols = [j for j in range(m) if j not in matched_cols]
    return matched, unmatched_rows, unmatched_cols
