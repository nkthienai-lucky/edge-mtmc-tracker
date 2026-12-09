"""Dual-Learning-Rate Moving Object Detection (MOD) for static abandoned-object candidates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from common.schemas import AbandonedCandidateItem, CoordSpace


def _lazy_cv2() -> Any:
    """Import OpenCV lazily so CPU-only Central imports remain cv2-free."""
    import cv2

    return cv2


@dataclass(slots=True)
class DualRateCandidate:
    """Persistent static foreground blob emitted by ``DualRateMODDetector``."""

    blob_id: str
    cam_id: str
    ts_ms: int
    bbox_xyxy: tuple[float, float, float, float]
    centroid_xy: tuple[float, float]
    foot_xy: tuple[float, float]
    area_px: float
    frames_static: int

    def to_schema(
        self,
        *,
        world_xy: tuple[float, float] | None = None,
        coord_space: CoordSpace = "pixel",
    ) -> AbandonedCandidateItem:
        """Convert this candidate into an ``AbandonedCandidateItem`` wire schema."""
        return AbandonedCandidateItem(
            blob_id=self.blob_id,
            bbox_xyxy=list(self.bbox_xyxy),
            centroid_xy=list(self.centroid_xy),
            foot_xy=list(self.foot_xy),
            world_xy=list(world_xy) if world_xy is not None else None,
            coord_space=coord_space,
            area_px=self.area_px,
        )


def _validate_bool(value: Any, name: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must not be a boolean")


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    min_exclusive: bool = False,
    max_val: float | None = None,
) -> float:
    _validate_bool(value, name)
    if not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if min_exclusive and val <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {val}")
        if not min_exclusive and val < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def _validate_int_bound(value: Any, name: str, *, min_val: int = 0) -> int:
    _validate_bool(value, name)
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool integer, got {type(value).__name__}")
    val = int(value)
    if val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return val


@dataclass(slots=True)
class _TrackedBlob:
    """Internal per-blob temporal continuity state across frames."""

    blob_id: str
    bbox_xyxy: tuple[float, float, float, float]
    centroid_xy: tuple[float, float]
    foot_xy: tuple[float, float]
    area_px: float
    frames_static: int = 1
    missed_frames: int = 0

    def to_candidate(self, cam_id: str, ts_ms: int) -> DualRateCandidate:
        """Build a public ``DualRateCandidate`` snapshot for the current frame."""
        return DualRateCandidate(
            blob_id=self.blob_id,
            cam_id=cam_id,
            ts_ms=ts_ms,
            bbox_xyxy=self.bbox_xyxy,
            centroid_xy=self.centroid_xy,
            foot_xy=self.foot_xy,
            area_px=self.area_px,
            frames_static=self.frames_static,
        )


def _bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute intersection-over-union between two ``(x1, y1, x2, y2)`` boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _normalize_active_bboxes(
    active_bboxes_xyxy: Sequence[Sequence[float]] | np.ndarray | None,
) -> list[tuple[float, float, float, float]]:
    """Validate and normalize active tracker bboxes to finite ``(x1, y1, x2, y2)`` tuples."""
    if active_bboxes_xyxy is None:
        return []
    normalized: list[tuple[float, float, float, float]] = []
    for raw in active_bboxes_xyxy:
        if len(raw) != 4:
            continue
        for coord in raw:
            if isinstance(coord, (bool, np.bool_)):
                raise TypeError("active_bboxes_xyxy coordinates must not be boolean")
        x1, y1, x2, y2 = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
        if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        normalized.append((x1, y1, x2, y2))
    return normalized


def _mean_sobel_magnitude(cv2_mod: Any, patch: np.ndarray) -> float:
    """Compute mean Sobel gradient magnitude over a 2D float32 image patch."""
    if patch.size == 0 or patch.shape[0] < 2 or patch.shape[1] < 2:
        return 0.0
    gx = cv2_mod.Sobel(patch, cv2_mod.CV_32F, 1, 0, ksize=3, borderType=cv2_mod.BORDER_REPLICATE)
    gy = cv2_mod.Sobel(patch, cv2_mod.CV_32F, 0, 1, ksize=3, borderType=cv2_mod.BORDER_REPLICATE)
    return float(np.mean(np.hypot(gx, gy)))


class DualRateMODDetector:
    """Dual-EMA Moving Object Detector retaining dropped static objects past 750+ frames."""

    def __init__(
        self,
        cam_id: str,
        alpha_fast: float = 0.05,
        alpha_slow: float = 0.0005,
        alpha_slow_fg_leak: float = 0.0001,
        diff_thresh: float = 20.0,
        warmup_frames: int = 30,
        min_area_px: int = 120,
        max_area_px: int = 25000,
        candidate_min_frames: int = 5,
        track_suppress_iou: float = 0.4,
        *,
        ghost_gradient_ratio_thresh: float = 0.35,
        ghost_min_bg_gradient: float = 2.0,
        ghost_bbox_margin_px: int = 3,
        blob_match_iou: float = 0.25,
        blob_match_max_dist_px: float = 35.0,
        blob_max_missed_frames: int = 3,
    ) -> None:
        if not cam_id or not cam_id.strip():
            raise ValueError("cam_id must be a non-empty string")
        af = _validate_finite_float(
            alpha_fast, "alpha_fast", min_val=0.0, min_exclusive=True, max_val=1.0
        )
        aslow = _validate_finite_float(
            alpha_slow, "alpha_slow", min_val=0.0, min_exclusive=True, max_val=1.0
        )
        aleak = _validate_finite_float(
            alpha_slow_fg_leak, "alpha_slow_fg_leak", min_val=0.0, max_val=aslow
        )
        dthresh = _validate_finite_float(diff_thresh, "diff_thresh", min_val=0.0, min_exclusive=True)
        wframes = _validate_int_bound(warmup_frames, "warmup_frames", min_val=0)
        min_a = _validate_int_bound(min_area_px, "min_area_px", min_val=1)
        max_a = _validate_int_bound(max_area_px, "max_area_px", min_val=min_a)
        cand_min = _validate_int_bound(candidate_min_frames, "candidate_min_frames", min_val=1)
        sup_iou = _validate_finite_float(
            track_suppress_iou, "track_suppress_iou", min_val=0.0, max_val=1.0
        )
        g_ratio = _validate_finite_float(
            ghost_gradient_ratio_thresh, "ghost_gradient_ratio_thresh", min_val=0.0
        )
        g_min_bg = _validate_finite_float(
            ghost_min_bg_gradient, "ghost_min_bg_gradient", min_val=0.0
        )
        g_margin = _validate_int_bound(ghost_bbox_margin_px, "ghost_bbox_margin_px", min_val=0)
        bm_iou = _validate_finite_float(blob_match_iou, "blob_match_iou", min_val=0.0, max_val=1.0)
        bm_dist = _validate_finite_float(
            blob_match_max_dist_px, "blob_match_max_dist_px", min_val=0.0
        )
        bm_miss = _validate_int_bound(blob_max_missed_frames, "blob_max_missed_frames", min_val=0)

        self._cam_id = cam_id.strip()
        self._alpha_fast = af
        self._alpha_slow = aslow
        self._alpha_slow_fg_leak = aleak
        self._diff_thresh = dthresh
        self._warmup_frames = wframes
        self._min_area_px = min_a
        self._max_area_px = max_a
        self._candidate_min_frames = cand_min
        self._track_suppress_iou = sup_iou

        self._ghost_gradient_ratio_thresh = g_ratio
        self._ghost_min_bg_gradient = g_min_bg
        self._ghost_bbox_margin_px = g_margin
        self._blob_match_iou = bm_iou
        self._blob_match_max_dist_px = bm_dist
        self._blob_max_missed_frames = bm_miss

        self._b_fast: np.ndarray | None = None
        self._b_slow: np.ndarray | None = None
        self._frame_count: int = 0
        self._tracked_blobs: list[_TrackedBlob] = []
        self._next_blob_seq: int = 1
        self._morph_kernel: np.ndarray | None = None

    @property
    def cam_id(self) -> str:
        """Camera identifier associated with this detector."""
        return self._cam_id

    @property
    def frame_count(self) -> int:
        """Total number of frames processed since initialization or last reset."""
        return self._frame_count

    def reset(self) -> None:
        """Clear background models and tracked candidate state."""
        self._b_fast = None
        self._b_slow = None
        self._frame_count = 0
        self._tracked_blobs.clear()
        self._next_blob_seq = 1

    def update(
        self,
        frame_bgr: np.ndarray,
        ts_ms: int,
        active_bboxes_xyxy: Sequence[Sequence[float]] | np.ndarray | None = None,
    ) -> list[DualRateCandidate]:
        """Update dual background models with ``frame_bgr`` and return static candidates."""
        ts_val = _validate_int_bound(ts_ms, "ts_ms", min_val=0)
        cv2 = _lazy_cv2()
        gray = self._preprocess_gray(cv2, frame_bgr)

        if self._b_fast is None or self._b_slow is None or self._b_fast.shape != gray.shape:
            self._b_fast = gray.copy()
            self._b_slow = gray.copy()
            self._tracked_blobs.clear()
            self._frame_count = 1
            return []

        if self._frame_count < self._warmup_frames:
            warmup_alpha = 0.1
            self._b_fast = (1.0 - warmup_alpha) * self._b_fast + warmup_alpha * gray
            self._b_slow = (1.0 - warmup_alpha) * self._b_slow + warmup_alpha * gray
            self._frame_count += 1
            return []

        fg_slow = np.abs(gray - self._b_slow) > self._diff_thresh
        fg_fast = np.abs(gray - self._b_fast) > self._diff_thresh
        static_mask = fg_slow & (~fg_fast)

        track_boxes = _normalize_active_bboxes(active_bboxes_xyxy)
        detections = self._extract_filtered_components(cv2, gray, static_mask, track_boxes)

        # Update fast model unconditionally and slow model selectively with small fg leakage
        self._b_fast = (1.0 - self._alpha_fast) * self._b_fast + self._alpha_fast * gray
        bg_mask = ~fg_slow
        self._b_slow[bg_mask] = (
            (1.0 - self._alpha_slow) * self._b_slow[bg_mask] + self._alpha_slow * gray[bg_mask]
        )
        if np.any(fg_slow):
            self._b_slow[fg_slow] = (
                (1.0 - self._alpha_slow_fg_leak) * self._b_slow[fg_slow]
                + self._alpha_slow_fg_leak * gray[fg_slow]
            )

        self._frame_count += 1
        return self._update_blob_tracker(detections, ts_val)

    def _preprocess_gray(self, cv2_mod: Any, frame_bgr: np.ndarray) -> np.ndarray:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim not in (2, 3):
            raise ValueError("frame_bgr must be a 2D or 3D numpy ndarray")
        if frame_bgr.dtype != np.uint8:
            raise ValueError(f"frame_bgr must have dtype uint8, got {frame_bgr.dtype}")
        if frame_bgr.shape[0] <= 0 or frame_bgr.shape[1] <= 0:
            raise ValueError("frame_bgr height and width must be > 0")
        if frame_bgr.ndim == 2:
            gray_u8 = frame_bgr
        elif frame_bgr.shape[2] == 3:
            gray_u8 = cv2_mod.cvtColor(frame_bgr, cv2_mod.COLOR_BGR2GRAY)
        elif frame_bgr.shape[2] == 4:
            gray_u8 = cv2_mod.cvtColor(frame_bgr, cv2_mod.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported channel count {frame_bgr.shape[2]} for frame_bgr")
        return cv2_mod.GaussianBlur(gray_u8, (5, 5), 0).astype(np.float32)

    def _extract_filtered_components(
        self,
        cv2_mod: Any,
        gray: np.ndarray,
        static_mask: np.ndarray,
        track_boxes: list[tuple[float, float, float, float]],
    ) -> list[tuple[tuple[float, float, float, float], tuple[float, float], tuple[float, float], float]]:
        if not np.any(static_mask):
            return []

        if self._morph_kernel is None:
            self._morph_kernel = np.ones((3, 3), dtype=np.uint8)
        mask_u8 = (static_mask.astype(np.uint8)) * 255
        closed_mask = cv2_mod.morphologyEx(mask_u8, cv2_mod.MORPH_CLOSE, self._morph_kernel)

        num_labels, _labels, stats, centroids = cv2_mod.connectedComponentsWithStats(
            closed_mask, connectivity=8
        )
        if num_labels <= 1:
            return []

        h_img, w_img = gray.shape
        assert self._b_slow is not None
        accepted: list[
            tuple[tuple[float, float, float, float], tuple[float, float], tuple[float, float], float]
        ] = []

        for idx in range(1, num_labels):
            area = float(stats[idx, cv2_mod.CC_STAT_AREA])
            if area < self._min_area_px or area > self._max_area_px:
                continue

            x = int(stats[idx, cv2_mod.CC_STAT_LEFT])
            y = int(stats[idx, cv2_mod.CC_STAT_TOP])
            w = int(stats[idx, cv2_mod.CC_STAT_WIDTH])
            h = int(stats[idx, cv2_mod.CC_STAT_HEIGHT])
            if w <= 0 or h <= 0:
                continue

            bbox = (float(x), float(y), float(x + w), float(y + h))
            if any(_bbox_iou(bbox, tb) >= self._track_suppress_iou for tb in track_boxes):
                continue

            if self._is_ghost_hole(cv2_mod, gray, self._b_slow, x, y, x + w, y + h, w_img, h_img):
                continue

            centroid = (float(centroids[idx, 0]), float(centroids[idx, 1]))
            foot = (float(x + 0.5 * w), float(y + h))
            accepted.append((bbox, centroid, foot, area))

        return accepted

    def _is_ghost_hole(
        self,
        cv2_mod: Any,
        gray: np.ndarray,
        b_slow: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        img_w: int,
        img_h: int,
    ) -> bool:
        """Reject empty-asphalt ghost holes using dilated bbox boundary gradient energy."""
        margin = self._ghost_bbox_margin_px
        rx1 = max(0, x1 - margin)
        ry1 = max(0, y1 - margin)
        rx2 = min(img_w, x2 + margin)
        ry2 = min(img_h, y2 + margin)

        curr_patch = gray[ry1:ry2, rx1:rx2]
        bg_patch = b_slow[ry1:ry2, rx1:rx2]
        grad_bg = _mean_sobel_magnitude(cv2_mod, bg_patch)
        if grad_bg < self._ghost_min_bg_gradient:
            return False
        grad_curr = _mean_sobel_magnitude(cv2_mod, curr_patch)
        return (grad_curr / (grad_bg + 1e-6)) < self._ghost_gradient_ratio_thresh

    def _update_blob_tracker(
        self,
        detections: list[
            tuple[tuple[float, float, float, float], tuple[float, float], tuple[float, float], float]
        ],
        ts_ms: int,
    ) -> list[DualRateCandidate]:
        candidate_pairs: list[tuple[float, int, int]] = []
        for blob_idx, blob in enumerate(self._tracked_blobs):
            for det_idx, (bbox, centroid, _foot, _area) in enumerate(detections):
                iou = _bbox_iou(blob.bbox_xyxy, bbox)
                dist = math.hypot(
                    centroid[0] - blob.centroid_xy[0], centroid[1] - blob.centroid_xy[1]
                )
                if iou >= self._blob_match_iou or dist <= self._blob_match_max_dist_px:
                    score = iou + max(0.0, 1.0 - dist / max(1.0, self._blob_match_max_dist_px)) * 0.25
                    candidate_pairs.append((score, blob_idx, det_idx))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        matched_blobs: dict[int, int] = {}
        matched_dets: set[int] = set()
        for _score, blob_idx, det_idx in candidate_pairs:
            if blob_idx in matched_blobs or det_idx in matched_dets:
                continue
            matched_blobs[blob_idx] = det_idx
            matched_dets.add(det_idx)

        updated_blobs: list[_TrackedBlob] = []
        emitted: list[DualRateCandidate] = []

        for blob_idx, blob in enumerate(self._tracked_blobs):
            det_idx = matched_blobs.get(blob_idx)
            if det_idx is not None:
                bbox, centroid, foot, area = detections[det_idx]
                blob.bbox_xyxy = bbox
                blob.centroid_xy = centroid
                blob.foot_xy = foot
                blob.area_px = area
                blob.frames_static += 1
                blob.missed_frames = 0
                updated_blobs.append(blob)
                if blob.frames_static >= self._candidate_min_frames:
                    emitted.append(blob.to_candidate(self._cam_id, ts_ms))
            else:
                blob.missed_frames += 1
                if blob.missed_frames <= self._blob_max_missed_frames:
                    updated_blobs.append(blob)

        for det_idx, (bbox, centroid, foot, area) in enumerate(detections):
            if det_idx in matched_dets:
                continue
            blob_id = f"{self._cam_id}_blob_{self._next_blob_seq}"
            self._next_blob_seq += 1
            new_blob = _TrackedBlob(
                blob_id=blob_id,
                bbox_xyxy=bbox,
                centroid_xy=centroid,
                foot_xy=foot,
                area_px=area,
                frames_static=1,
                missed_frames=0,
            )
            updated_blobs.append(new_blob)
            if new_blob.frames_static >= self._candidate_min_frames:
                emitted.append(new_blob.to_candidate(self._cam_id, ts_ms))

        self._tracked_blobs = updated_blobs
        return emitted
