"""Unit tests for the NumPy-2 MTMC evaluator (eval/mtmc_metrics.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eval.mtmc_metrics import MTMCBox, MTMCEvalResult, evaluate_mtmc
from eval.trackeval_shim import import_trackeval


def test_cross_cam_idsw_depends_on_camera_name_order_while_idf1_and_within_do_not() -> None:
    """Pins the documented meaning of cross_cam_idsw: it follows sorted camera names."""
    box = (10.0, 10.0, 40.0, 30.0)
    gt_cam = [MTMCBox(f, 1, box) for f in range(1, 5)]
    switching = [MTMCBox(f, 10 if f <= 2 else 20, box) for f in range(1, 5)]
    steady = [MTMCBox(f, 10, box) for f in range(1, 5)]

    def _eval(switching_name: str, steady_name: str) -> MTMCEvalResult:
        return evaluate_mtmc(
            {switching_name: gt_cam, steady_name: gt_cam},
            {switching_name: switching, steady_name: steady},
            {switching_name: 4, steady_name: 4},
            run_trackeval_hota=False,
        )

    switching_first = _eval("C01", "C02")  # ... 20 | 10 ...  -> one boundary switch
    steady_first = _eval("C02", "C01")  # ... 10 | 10 ...  -> no boundary switch

    assert switching_first.within_cam_idsw == steady_first.within_cam_idsw == 1
    assert switching_first.cross_cam_idsw == 1
    assert steady_first.cross_cam_idsw == 0
    assert switching_first.idf1 == pytest.approx(steady_first.idf1)


def _run_trackeval_clear_idsw(
    tmp_path: Path,
    gt_per_cam: dict[str, list[MTMCBox]],
    pred_per_cam: dict[str, list[MTMCBox]],
    seq_lengths: dict[str, int],
) -> int:
    clear = _run_trackeval_metric("CLEAR", tmp_path, gt_per_cam, pred_per_cam, seq_lengths)
    return int(clear["IDSW"])


def _run_trackeval_metric(
    metric_name: str,
    tmp_path: Path,
    gt_per_cam: dict[str, list[MTMCBox]],
    pred_per_cam: dict[str, list[MTMCBox]],
    seq_lengths: dict[str, int],
) -> dict:
    """Run one stock TrackEval metric on the camera-concatenated timeline."""
    te, mot_cls = import_trackeval()
    gt_dir = tmp_path / "te_gt"
    trk_dir = tmp_path / "te_trk"
    (gt_dir / "mtmc_combined" / "gt").mkdir(parents=True, exist_ok=True)
    (trk_dir / "mtmc").mkdir(parents=True, exist_ok=True)

    offsets: dict[str, int] = {}
    cursor = 0
    for cam_id in sorted(seq_lengths):
        offsets[cam_id] = cursor
        cursor += seq_lengths[cam_id]

    def _write_rows(path: Path, per_cam: dict[str, list[MTMCBox]]) -> None:
        lines: list[str] = []
        for cam_id in sorted(seq_lengths):
            offset = offsets[cam_id]
            for box in per_cam.get(cam_id, []):
                x, y, w, h = box.xywh
                lines.append(
                    f"{offset + box.frame_id},{box.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,1,1"
                )
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    _write_rows(gt_dir / "mtmc_combined" / "gt" / "gt.txt", gt_per_cam)
    _write_rows(trk_dir / "mtmc" / "mtmc_combined.txt", pred_per_cam)

    dataset = mot_cls(
        {
            "SKIP_SPLIT_FOL": True,
            "GT_FOLDER": str(gt_dir),
            "TRACKERS_FOLDER": str(trk_dir),
            "TRACKERS_TO_EVAL": ["mtmc"],
            "TRACKER_SUB_FOLDER": "",
            "SEQ_INFO": {"mtmc_combined": cursor},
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
    metric = getattr(te.metrics, metric_name)({"PRINT_CONFIG": False})
    out_res, out_msg = evaluator.evaluate([dataset], [metric])
    assert out_msg["MotChallenge2DBox"]["mtmc"] == "Success"
    return out_res["MotChallenge2DBox"]["mtmc"]["mtmc_combined"]["pedestrian"][metric_name]


def test_evaluate_mtmc_idf1_counts_every_overlapping_pair_like_trackeval(tmp_path: Path) -> None:
    """A short, tighter duplicate must not steal ID credit from the long prediction.

    TrackEval's Identity metric counts every GT/pred pair with IoU >= 0.5 in a frame and only
    then solves one global ID assignment. Matching per frame first gives IDTP=6 / IDF1=0.5 here.
    """
    seq_lengths = {"C01": 10}
    gt_per_cam = {
        "C01": [MTMCBox(f, 1, (0.0, 0.0, 100.0, 100.0)) for f in range(1, 11)],
    }
    pred_per_cam = {
        "C01": [MTMCBox(f, 10, (0.0, 0.0, 65.0, 100.0)) for f in range(1, 11)]  # IoU 0.65
        + [MTMCBox(f, 20, (0.0, 0.0, 95.0, 100.0)) for f in range(1, 5)],  # IoU 0.95
    }

    res = evaluate_mtmc(gt_per_cam, pred_per_cam, seq_lengths, run_trackeval_hota=False)
    ref = _run_trackeval_metric("Identity", tmp_path, gt_per_cam, pred_per_cam, seq_lengths)

    assert (int(ref["IDTP"]), int(ref["IDFP"]), int(ref["IDFN"])) == (10, 4, 0)
    assert (res.idtp, res.idfp, res.idfn) == (10, 4, 0)
    assert res.idf1 == pytest.approx(float(ref["IDF1"]))
    assert res.idf1 == pytest.approx(20.0 / 24.0)
    assert res.idp == pytest.approx(float(ref["IDP"]))
    assert res.idr == pytest.approx(float(ref["IDR"]))


@pytest.mark.parametrize("seed", range(8))
def test_evaluate_mtmc_identity_counts_match_trackeval_on_crowded_multicam_scenes(
    tmp_path: Path, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    seq_lengths = {"C01": 12, "C02": 9, "C03": 7}
    gt_per_cam: dict[str, list[MTMCBox]] = {}
    pred_per_cam: dict[str, list[MTMCBox]] = {}
    for cam_id, length in seq_lengths.items():
        gt_boxes: list[MTMCBox] = []
        pred_boxes: list[MTMCBox] = []
        for frame_id in range(1, length + 1):
            # Ground-truth boxes packed closely enough that one box can overlap two of them.
            for gt_id in rng.choice(np.arange(1, 7), size=4, replace=False):
                x = float(20 * int(gt_id) + rng.integers(0, 8))
                gt_boxes.append(MTMCBox(frame_id, int(gt_id), (x, 10.0, 80.0, 60.0)))
            for pred_id in rng.choice(np.arange(1, 10), size=6, replace=False):
                x = float(rng.integers(10, 130))
                w = float(rng.integers(60, 100))
                pred_boxes.append(MTMCBox(frame_id, int(pred_id), (x, 10.0, w, 60.0)))
        gt_per_cam[cam_id] = gt_boxes
        pred_per_cam[cam_id] = pred_boxes

    res = evaluate_mtmc(gt_per_cam, pred_per_cam, seq_lengths, run_trackeval_hota=False)
    ref = _run_trackeval_metric("Identity", tmp_path, gt_per_cam, pred_per_cam, seq_lengths)

    assert (res.idtp, res.idfp, res.idfn) == (int(ref["IDTP"]), int(ref["IDFP"]), int(ref["IDFN"]))
    assert res.idf1 == pytest.approx(float(ref["IDF1"]))


def test_evaluate_mtmc_gt_self_test_is_perfect_one(tmp_path: Path) -> None:
    gt_per_cam = {
        "C01": [
            MTMCBox(frame_id=1, track_id=1, xywh=(10.0, 20.0, 50.0, 40.0), cls_id=2),
            MTMCBox(frame_id=2, track_id=1, xywh=(15.0, 20.0, 50.0, 40.0), cls_id=2),
            MTMCBox(frame_id=1, track_id=2, xywh=(120.0, 40.0, 60.0, 45.0), cls_id=3),
            # Non-vehicle class (person=0) should be filtered out when filter_vehicle_classes=True
            MTMCBox(frame_id=2, track_id=99, xywh=(250.0, 80.0, 20.0, 40.0), cls_id=0),
        ],
        "C02": [
            MTMCBox(frame_id=1, track_id=1, xywh=(30.0, 35.0, 52.0, 42.0), cls_id=2),
            MTMCBox(frame_id=3, track_id=1, xywh=(45.0, 35.0, 52.0, 42.0), cls_id=2),
            MTMCBox(frame_id=2, track_id=3, xywh=(200.0, 90.0, 40.0, 30.0), cls_id=5),
        ],
    }
    seq_lengths = {"C01": 4, "C02": 4}

    res = evaluate_mtmc(gt_per_cam, gt_per_cam, seq_lengths, tmp_root=tmp_path)

    assert isinstance(res, MTMCEvalResult)
    assert res.idf1 == pytest.approx(1.0)
    assert res.idp == pytest.approx(1.0)
    assert res.idr == pytest.approx(1.0)
    assert res.mota == pytest.approx(1.0)
    assert res.hota == pytest.approx(1.0)
    assert res.deta == pytest.approx(1.0)
    assert res.assa == pytest.approx(1.0)
    assert res.total_idsw == 0
    assert res.within_cam_idsw == 0
    assert res.cross_cam_idsw == 0
    assert res.idtp == 6
    assert res.idfp == 0
    assert res.idfn == 0


def test_evaluate_mtmc_splits_within_and_cross_cam_idsw_and_matches_trackeval_idsw(
    tmp_path: Path,
) -> None:
    gt_per_cam = {
        "C01": [
            MTMCBox(frame_id=f, track_id=1, xywh=(10.0 * f, 20.0, 40.0, 30.0), cls_id=2)
            for f in range(1, 7)
        ],
        "C02": [
            MTMCBox(frame_id=f, track_id=1, xywh=(100.0 + 10.0 * f, 40.0, 40.0, 30.0), cls_id=2)
            for f in range(1, 7)
        ],
    }
    # Pred switches 10 -> 20 within C01 at frame 4 (within_cam_idsw = 1),
    # then uses 30 in C02 (cross_cam_idsw = 1).
    pred_per_cam = {
        "C01": [
            MTMCBox(
                frame_id=f,
                track_id=(10 if f <= 3 else 20),
                xywh=(10.0 * f, 20.0, 40.0, 30.0),
                cls_id=2,
            )
            for f in range(1, 7)
        ],
        "C02": [
            MTMCBox(
                frame_id=f,
                track_id=30,
                xywh=(100.0 + 10.0 * f, 40.0, 40.0, 30.0),
                cls_id=2,
            )
            for f in range(1, 7)
        ],
    }
    seq_lengths = {"C01": 6, "C02": 6}

    res = evaluate_mtmc(gt_per_cam, pred_per_cam, seq_lengths, tmp_root=tmp_path)
    trackeval_idsw = _run_trackeval_clear_idsw(tmp_path, gt_per_cam, pred_per_cam, seq_lengths)

    assert res.within_cam_idsw == 1
    assert res.cross_cam_idsw == 1
    assert res.total_idsw == 2
    assert res.total_idsw == trackeval_idsw
    # Best global bipartite assignment pairs GT=1 with Pred=30 (6 co-occurrences out of 12 total GT/Pred)
    assert res.idtp == 6
    assert res.idfp == 6
    assert res.idfn == 6
    assert res.idf1 == pytest.approx(0.5)
    assert res.mota == pytest.approx(1.0 - 2.0 / 12.0)


def test_evaluate_mtmc_rejects_duplicate_same_frame_global_id_and_handles_empty(
    tmp_path: Path,
) -> None:
    gt_dup = {
        "C01": [
            MTMCBox(frame_id=1, track_id=5, xywh=(10.0, 10.0, 40.0, 30.0)),
            MTMCBox(frame_id=1, track_id=5, xywh=(100.0, 100.0, 40.0, 30.0)),
        ]
    }
    pred_ok = {"C01": [MTMCBox(frame_id=1, track_id=1, xywh=(10.0, 10.0, 40.0, 30.0))]}
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_mtmc(gt_dup, pred_ok, {"C01": 2}, run_trackeval_hota=False)

    gt_ok = {"C01": [MTMCBox(frame_id=1, track_id=1, xywh=(10.0, 10.0, 40.0, 30.0))]}
    pred_dup = {
        "C01": [
            MTMCBox(frame_id=1, track_id=7, xywh=(10.0, 10.0, 40.0, 30.0)),
            MTMCBox(frame_id=1, track_id=7, xywh=(80.0, 80.0, 40.0, 30.0)),
        ]
    }
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_mtmc(gt_ok, pred_dup, {"C01": 2}, run_trackeval_hota=False)

    # Empty GT and empty Pred -> 1.0
    both_empty = evaluate_mtmc({}, {}, {"C01": 5, "C02": 5}, tmp_root=tmp_path)
    assert both_empty.idf1 == pytest.approx(1.0)
    assert both_empty.idp == pytest.approx(1.0)
    assert both_empty.idr == pytest.approx(1.0)
    assert both_empty.mota == pytest.approx(1.0)
    assert both_empty.hota == pytest.approx(1.0)
    assert both_empty.total_idsw == 0

    # Empty GT, non-empty Pred -> 0.0
    gt_empty = evaluate_mtmc({}, pred_ok, {"C01": 2}, tmp_root=tmp_path)
    assert gt_empty.idf1 == pytest.approx(0.0)
    assert gt_empty.idp == pytest.approx(0.0)
    assert gt_empty.idr == pytest.approx(0.0)
    assert gt_empty.hota == pytest.approx(0.0)

    # Non-empty GT, empty Pred -> 0.0
    pred_empty = evaluate_mtmc(gt_ok, {}, {"C01": 2}, tmp_root=tmp_path)
    assert pred_empty.idf1 == pytest.approx(0.0)
    assert pred_empty.idp == pytest.approx(0.0)
    assert pred_empty.idr == pytest.approx(0.0)
    assert pred_empty.mota == pytest.approx(0.0)
    assert pred_empty.hota == pytest.approx(0.0)
