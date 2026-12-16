"""Pure NumPy/SciPy + TrackEval MTMC evaluator without py-motmetrics."""

from __future__ import annotations

import math
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from eval.class_mapping import VEHICLE_CANONICAL_CLS_IDS
from eval.trackeval_shim import import_trackeval

_IOU_MATCH_THRESHOLD = 0.5
_DISALLOWED_COST = 1e6


def _validate_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__}")
    val = int(value)
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _validate_finite_float(value: Any, name: str, *, min_value: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


@dataclass(frozen=True, slots=True)
class MTMCBox:
    """Single detection/track box in a camera frame for MTMC evaluation."""

    frame_id: int
    track_id: int
    xywh: tuple[float, float, float, float]
    conf: float = 1.0
    cls_id: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_id", _validate_int(self.frame_id, "frame_id", min_value=1))
        object.__setattr__(self, "track_id", _validate_int(self.track_id, "track_id"))
        object.__setattr__(self, "cls_id", _validate_int(self.cls_id, "cls_id"))
        object.__setattr__(
            self, "conf", _validate_finite_float(self.conf, "conf", min_value=0.0)
        )
        if len(self.xywh) != 4:
            raise ValueError(f"xywh must have 4 elements, got {len(self.xywh)}")
        x = _validate_finite_float(self.xywh[0], "xywh[0]")
        y = _validate_finite_float(self.xywh[1], "xywh[1]")
        w = _validate_finite_float(self.xywh[2], "xywh[2]", min_value=0.0)
        h = _validate_finite_float(self.xywh[3], "xywh[3]", min_value=0.0)
        object.__setattr__(self, "xywh", (x, y, w, h))


@dataclass(frozen=True, slots=True)
class MTMCEvalResult:
    """Combined multi-camera MTMC evaluation metrics.

    See :func:`evaluate_mtmc` for the exact definitions, in particular of the IDSW fields.
    """

    idf1: float
    idp: float
    idr: float
    mota: float
    idtp: int
    idfp: int
    idfn: int
    total_idsw: int
    within_cam_idsw: int
    cross_cam_idsw: int
    hota: float
    deta: float
    assa: float


def _prepare_cam_boxes(
    per_cam: Mapping[str, Sequence[MTMCBox]],
    seq_lengths: Mapping[str, int],
    *,
    role: str,
    filter_vehicle_classes: bool,
) -> tuple[dict[str, dict[int, list[MTMCBox]]], int]:
    unknown = set(per_cam) - set(seq_lengths)
    if unknown:
        raise ValueError(f"{role} contains cameras not present in seq_lengths: {sorted(unknown)}")

    grouped: dict[str, dict[int, list[MTMCBox]]] = {}
    total_boxes = 0
    for cam_id in sorted(seq_lengths):
        seq_len = seq_lengths[cam_id]
        by_frame: dict[int, list[MTMCBox]] = defaultdict(list)
        seen_per_frame: dict[int, set[int]] = defaultdict(set)
        for box in per_cam.get(cam_id, ()):
            if box.frame_id > seq_len:
                raise ValueError(
                    f"{role} box frame_id={box.frame_id} exceeds seq_length={seq_len} for {cam_id!r}"
                )
            if filter_vehicle_classes and box.cls_id not in VEHICLE_CANONICAL_CLS_IDS:
                continue
            seen_ids = seen_per_frame[box.frame_id]
            if box.track_id in seen_ids:
                raise ValueError(
                    f"Duplicate {role} global_id/track_id={box.track_id} in "
                    f"cam_id={cam_id!r}, frame_id={box.frame_id}"
                )
            seen_ids.add(box.track_id)
            by_frame[box.frame_id].append(box)
            total_boxes += 1
        grouped[cam_id] = dict(by_frame)
    return grouped, total_boxes


def _compute_iou_matrix(gt_boxes: Sequence[MTMCBox], pred_boxes: Sequence[MTMCBox]) -> np.ndarray:
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)
    if n_gt == 0 or n_pred == 0:
        return np.zeros((n_gt, n_pred), dtype=np.float64)

    gt_arr = np.asarray([b.xywh for b in gt_boxes], dtype=np.float64)
    pr_arr = np.asarray([b.xywh for b in pred_boxes], dtype=np.float64)

    gx1, gy1 = gt_arr[:, 0:1], gt_arr[:, 1:2]
    gx2, gy2 = gx1 + gt_arr[:, 2:3], gy1 + gt_arr[:, 3:4]
    px1, py1 = pr_arr[:, 0][None, :], pr_arr[:, 1][None, :]
    px2, py2 = px1 + pr_arr[:, 2][None, :], py1 + pr_arr[:, 3][None, :]

    iw = np.maximum(0.0, np.minimum(gx2, px2) - np.maximum(gx1, px1))
    ih = np.maximum(0.0, np.minimum(gy2, py2) - np.maximum(gy1, py1))
    inter = iw * ih

    gt_area = gt_arr[:, 2:3] * gt_arr[:, 3:4]
    pr_area = (pr_arr[:, 2] * pr_arr[:, 3])[None, :]
    union = gt_area + pr_area - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def _write_mot_challenge_file(
    out_path: Path,
    per_cam_frames: Mapping[str, Mapping[int, Sequence[MTMCBox]]],
    offsets: Mapping[str, int],
) -> None:
    lines: list[str] = []
    for cam_id in sorted(offsets):
        offset = offsets[cam_id]
        frames_map = per_cam_frames.get(cam_id, {})
        for frame_id in sorted(frames_map):
            global_frame = offset + frame_id
            for box in frames_map[frame_id]:
                x, y, w, h = box.xywh
                # Filtered vehicle rows are mapped to class=1, conf=1, vis=1 for MotChallenge2DBox.
                lines.append(
                    f"{global_frame},{box.track_id},{x:.6f},{y:.6f},{w:.6f},{h:.6f},1,1,1"
                )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _compute_trackeval_hota(
    gt_frames: Mapping[str, Mapping[int, Sequence[MTMCBox]]],
    pred_frames: Mapping[str, Mapping[int, Sequence[MTMCBox]]],
    offsets: Mapping[str, int],
    total_frames: int,
    tmp_root: Path | None,
) -> tuple[float, float, float]:
    if tmp_root is not None:
        tmp_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp_dir_str:
        base_dir = Path(tmp_dir_str)
        gt_dir = base_dir / "gt"
        trk_dir = base_dir / "trackers"
        _write_mot_challenge_file(gt_dir / "mtmc_combined" / "gt" / "gt.txt", gt_frames, offsets)
        _write_mot_challenge_file(trk_dir / "mtmc" / "mtmc_combined.txt", pred_frames, offsets)

        te, mot_cls = import_trackeval()
        dataset = mot_cls(
            {
                "SKIP_SPLIT_FOL": True,
                "GT_FOLDER": str(gt_dir),
                "TRACKERS_FOLDER": str(trk_dir),
                "TRACKERS_TO_EVAL": ["mtmc"],
                "TRACKER_SUB_FOLDER": "",
                "SEQ_INFO": {"mtmc_combined": total_frames},
                "DO_PREPROC": True,
                "CLASSES_TO_EVAL": ["pedestrian"],
                "PRINT_CONFIG": False,
            }
        )
        evaluator = te.Evaluator(
            {
                "USE_PARALLEL": False,
                "PLOT_CURVES": False,
                "PRINT_RESULTS": False,
                "PRINT_CONFIG": False,
                "TIME_PROGRESS": False,
                "OUTPUT_SUMMARY": False,
                "OUTPUT_DETAILED": False,
                "LOG_ON_ERROR": None,
            }
        )
        out_res, out_msg = evaluator.evaluate([dataset], [te.metrics.HOTA()])
        status = out_msg["MotChallenge2DBox"]["mtmc"]
        if status != "Success":
            raise RuntimeError(f"TrackEval HOTA evaluation failed: {status}")

        hota_block = out_res["MotChallenge2DBox"]["mtmc"]["mtmc_combined"]["pedestrian"]["HOTA"]
        return (
            float(np.mean(hota_block["HOTA"])),
            float(np.mean(hota_block["DetA"])),
            float(np.mean(hota_block["AssA"])),
        )


def evaluate_mtmc(
    gt_per_cam: Mapping[str, Sequence[MTMCBox]],
    pred_per_cam: Mapping[str, Sequence[MTMCBox]],
    seq_lengths: Mapping[str, int],
    *,
    filter_vehicle_classes: bool = True,
    run_trackeval_hota: bool = True,
    tmp_root: Path | None = None,
) -> MTMCEvalResult:
    """Evaluate multi-camera tracking on the camera-concatenated timeline.

    Definitions (track IDs are global IDs, shared by all cameras):

    * ``idtp/idfp/idfn/idf1/idp/idr``: the standard Identity metric (Ristani et al.), identical
      to TrackEval's ``Identity``. In every frame, every GT/pred pair with IoU >= 0.5 counts
      towards that (GT ID, pred ID) pair; there is no per-frame matching. One global one-to-one
      ID assignment then maximises IDTP. Independent of camera names.
    * ``hota/deta/assa``: stock TrackEval HOTA on the concatenated timeline.
    * IDSW and MOTA use a per-frame IoU Hungarian match. Unlike TrackEval's ``CLEAR``, that match
      has no bonus for keeping the previous frame's pairing, so these are not guaranteed to equal
      TrackEval CLEAR when several predictions overlap one GT box.
    * ``within_cam_idsw``: the GT ID's matched pred ID differs from its previous match *in the
      same camera*. Independent of camera names.
    * ``cross_cam_idsw``: cameras are walked one after another in sorted-name order, with one
      ``last_matched`` shared by all of them. A cross-camera switch is counted when the pred ID
      at a GT ID's first match in a camera differs from the pred ID at its last match in the
      nearest earlier camera *by name* that matched it. It is at most (cameras - 1) per GT ID,
      it is NOT a count of temporal handoffs (cameras are time-synchronised but are not
      interleaved by timestamp), and renaming cameras can change it.
    * ``total_idsw`` is the sum of the two and ``mota = 1 - (FP + FN + total_idsw) / GT``, so
      both inherit the camera-name dependence of ``cross_cam_idsw``.

    Empty GT with empty predictions is defined here as a perfect score (IDF1, IDP, IDR, MOTA and,
    if requested, HOTA/DetA/AssA are 1.0). TrackEval returns 0.0 for that case.
    """
    validated_lengths = {
        cam_id: _validate_int(length, f"seq_lengths[{cam_id!r}]", min_value=0)
        for cam_id, length in seq_lengths.items()
    }
    gt_frames, total_gt = _prepare_cam_boxes(
        gt_per_cam,
        validated_lengths,
        role="GT",
        filter_vehicle_classes=filter_vehicle_classes,
    )
    pred_frames, total_pred = _prepare_cam_boxes(
        pred_per_cam,
        validated_lengths,
        role="pred",
        filter_vehicle_classes=filter_vehicle_classes,
    )

    if total_gt == 0 and total_pred == 0:
        return MTMCEvalResult(
            idf1=1.0,
            idp=1.0,
            idr=1.0,
            mota=1.0,
            idtp=0,
            idfp=0,
            idfn=0,
            total_idsw=0,
            within_cam_idsw=0,
            cross_cam_idsw=0,
            hota=1.0 if run_trackeval_hota else 0.0,
            deta=1.0 if run_trackeval_hota else 0.0,
            assa=1.0 if run_trackeval_hota else 0.0,
        )
    if total_gt == 0:
        return MTMCEvalResult(
            idf1=0.0,
            idp=0.0,
            idr=0.0,
            mota=0.0,
            idtp=0,
            idfp=total_pred,
            idfn=0,
            total_idsw=0,
            within_cam_idsw=0,
            cross_cam_idsw=0,
            hota=0.0,
            deta=0.0,
            assa=0.0,
        )
    if total_pred == 0:
        return MTMCEvalResult(
            idf1=0.0,
            idp=0.0,
            idr=0.0,
            mota=0.0,
            idtp=0,
            idfp=0,
            idfn=total_gt,
            total_idsw=0,
            within_cam_idsw=0,
            cross_cam_idsw=0,
            hota=0.0,
            deta=0.0,
            assa=0.0,
        )

    offsets: dict[str, int] = {}
    cursor = 0
    for cam_id in sorted(validated_lengths):
        offsets[cam_id] = cursor
        cursor += validated_lengths[cam_id]

    cooccur: dict[tuple[int, int], int] = defaultdict(int)
    gt_id_set: set[int] = set()
    pred_id_set: set[int] = set()
    last_matched: dict[int, tuple[int, str]] = {}

    tp = 0
    fp = 0
    fn = 0
    within_cam_idsw = 0
    cross_cam_idsw = 0

    for cam_id in sorted(validated_lengths):
        cam_gt = gt_frames[cam_id]
        cam_pred = pred_frames[cam_id]
        active_frames = sorted(set(cam_gt) | set(cam_pred))
        for frame_id in active_frames:
            gt_list = cam_gt.get(frame_id, ())
            pred_list = cam_pred.get(frame_id, ())
            for box in gt_list:
                gt_id_set.add(box.track_id)
            for box in pred_list:
                pred_id_set.add(box.track_id)

            if not gt_list:
                fp += len(pred_list)
                continue
            if not pred_list:
                fn += len(gt_list)
                continue

            iou = _compute_iou_matrix(gt_list, pred_list)

            # Identity metric: every overlapping pair counts, before any per-frame matching.
            for r, c in zip(*np.nonzero(iou >= _IOU_MATCH_THRESHOLD), strict=True):
                cooccur[(gt_list[r].track_id, pred_list[c].track_id)] += 1

            # CLEAR metrics (TP/FP/FN, IDSW): one-to-one match within the frame.
            cost = np.where(iou >= _IOU_MATCH_THRESHOLD, 1.0 - iou, _DISALLOWED_COST)
            row_ind, col_ind = linear_sum_assignment(cost)

            matched_pairs = [
                (int(r), int(c))
                for r, c in zip(row_ind, col_ind, strict=True)
                if iou[r, c] >= _IOU_MATCH_THRESHOLD
            ]
            num_matches = len(matched_pairs)
            tp += num_matches
            fn += len(gt_list) - num_matches
            fp += len(pred_list) - num_matches

            for r, c in matched_pairs:
                gt_tid = gt_list[r].track_id
                pred_tid = pred_list[c].track_id

                prev = last_matched.get(gt_tid)
                if prev is not None and prev[0] != pred_tid:
                    if prev[1] == cam_id:
                        within_cam_idsw += 1
                    else:
                        cross_cam_idsw += 1
                last_matched[gt_tid] = (pred_tid, cam_id)

    gt_ids = sorted(gt_id_set)
    pred_ids = sorted(pred_id_set)
    cooccur_mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
    gt_idx_map = {gid: i for i, gid in enumerate(gt_ids)}
    pred_idx_map = {pid: j for j, pid in enumerate(pred_ids)}
    for (gid, pid), count in cooccur.items():
        cooccur_mat[gt_idx_map[gid], pred_idx_map[pid]] = count

    id_rows, id_cols = linear_sum_assignment(-cooccur_mat)
    idtp = int(cooccur_mat[id_rows, id_cols].sum())
    idfp = int(total_pred - idtp)
    idfn = int(total_gt - idtp)
    idp = float(idtp) / float(total_pred)
    idr = float(idtp) / float(total_gt)
    idf1 = float(2 * idtp) / float(total_gt + total_pred)

    total_idsw = within_cam_idsw + cross_cam_idsw
    mota = 1.0 - float(fp + fn + total_idsw) / float(total_gt)

    if run_trackeval_hota:
        hota, deta, assa = _compute_trackeval_hota(
            gt_frames=gt_frames,
            pred_frames=pred_frames,
            offsets=offsets,
            total_frames=cursor,
            tmp_root=tmp_root,
        )
    else:
        hota, deta, assa = 0.0, 0.0, 0.0

    return MTMCEvalResult(
        idf1=idf1,
        idp=idp,
        idr=idr,
        mota=mota,
        idtp=idtp,
        idfp=idfp,
        idfn=idfn,
        total_idsw=total_idsw,
        within_cam_idsw=within_cam_idsw,
        cross_cam_idsw=cross_cam_idsw,
        hota=hota,
        deta=deta,
        assa=assa,
    )
