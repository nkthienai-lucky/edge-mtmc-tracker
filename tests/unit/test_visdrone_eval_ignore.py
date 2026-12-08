"""Unit tests for TrackEval NumPy 2.x shim and VisDroneMot2DBox ignore/distractor pruning."""

from __future__ import annotations

import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest

from eval.class_mapping import convert_visdrone_gt_lines
from eval.trackeval_shim import import_trackeval
from eval.visdrone_dataset import VisDroneMot2DBox, _TrackEvalException


def _write_seq(
    tmp_path: Path,
    seq: str,
    seq_length: int,
    gt_lines: list[str],
    pred_lines: list[str],
) -> VisDroneMot2DBox:
    gt_dir = tmp_path / "gt" / seq / "gt"
    tr_dir = tmp_path / "tr" / "b0"
    gt_dir.mkdir(parents=True, exist_ok=True)
    tr_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "gt" / seq / "seqinfo.ini").write_text(
        f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=30\nseqLength={seq_length}\n"
        "imWidth=1920\nimHeight=1080\nimExt=.jpg\n",
        encoding="utf-8",
    )
    (gt_dir / "gt.txt").write_text("\n".join(gt_lines), encoding="utf-8")
    (tr_dir / f"{seq}.txt").write_text("\n".join(pred_lines), encoding="utf-8")
    return VisDroneMot2DBox(
        {
            "SKIP_SPLIT_FOL": True,
            "GT_FOLDER": str(tmp_path / "gt"),
            "TRACKERS_FOLDER": str(tmp_path / "tr"),
            "TRACKERS_TO_EVAL": ["b0"],
            "TRACKER_SUB_FOLDER": "",
            "SEQ_INFO": {seq: None},
            "DO_PREPROC": True,
            "PRINT_CONFIG": False,
        }
    )


def test_trackeval_shim_patches_numpy_aliases_without_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        te, mot_cls = import_trackeval()

    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert future_warnings == []
    assert hasattr(te, "Evaluator")
    assert mot_cls.__name__ == "MotChallenge2DBox"
    for alias in ("int", "float", "bool", "object", "str"):
        assert hasattr(np, alias)


def test_visdrone_dataset_prunes_many_boxes_inside_ignored_region_and_handles_empty_gt(
    tmp_path: Path,
) -> None:
    # Frame 1: 1 valid GT outside + 1 giant ignored_region; Frame 2: empty gt_ids + 1 giant ignored_region
    gt_lines = [
        "1,1,10,10,30,30,1,1,1",
        "1,-1,500,500,400,200,0,13,1",
        "2,-1,500,500,400,200,0,13,1",
    ]
    # Tracker predicts 1 TP + 5 small boxes inside ignored_region on frame 1, and 2 small boxes inside ignored_region on frame 2
    preds = ["1,1,10,10,30,30,1,-1,-1,-1"] + [
        f"1,{10 + i},{520 + i * 40},520,25,20,1,-1,-1,-1" for i in range(5)
    ]
    preds += ["2,20,520,520,25,20,1,-1,-1,-1", "2,21,600,520,25,20,1,-1,-1,-1"]
    ds = _write_seq(tmp_path, "seq1", 2, gt_lines, preds)

    data = ds.get_preprocessed_seq_data(ds.get_raw_seq_data("b0", "seq1"), "pedestrian")
    assert len(data["tracker_ids"][0]) == 1  # all 5 inside ignored_region pruned!
    assert len(data["tracker_ids"][1]) == 0  # Review Focus #1: frame 2 empty gt_ids still pruned!


def test_visdrone_dataset_prunes_distractors_keeps_matched_tp_and_respects_ioa_threshold(
    tmp_path: Path,
) -> None:
    gt_lines = [
        # Frame 1: valid GT overlapping ignored_region; distractor outside; ignored_region
        "1,1,500,500,100,100,1,1,1",
        "1,10000001,100,100,40,40,0,8,1",
        "1,-1,500,500,400,400,0,13,1",
        # Frame 2: no valid GT, only ignored_region at [500, 500, 400, 400]
        "2,-1,500,500,400,400,0,13,1",
    ]
    preds = [
        # Frame 1:
        # id=1 matches valid GT (1) despite IoA=1.0 with ignored_region -> MUST BE KEPT
        "1,1,500,500,100,100,1,-1,-1,-1",
        # id=2 matches distractor -> MUST BE PRUNED
        "1,2,100,100,40,40,1,-1,-1,-1",
        # Frame 2:
        # id=3 has IoA = 0.50 (box [450, 500, 100, 100] overlaps [500, 500, 400, 400] by 50x100) -> NOT > 0.5, KEPT as FP
        "2,3,450,500,100,100,1,-1,-1,-1",
        # id=4 has IoA = 0.60 (box [460, 500, 100, 100] overlaps [500, 500, 400, 400] by 60x100) -> > 0.5, PRUNED
        "2,4,460,500,100,100,1,-1,-1,-1",
    ]
    ds = _write_seq(tmp_path, "seq1", 2, gt_lines, preds)

    data = ds.get_preprocessed_seq_data(ds.get_raw_seq_data("b0", "seq1"), "pedestrian")
    assert len(data["gt_ids"][0]) == 1
    assert len(data["tracker_ids"][0]) == 1
    assert len(data["gt_ids"][1]) == 0
    assert len(data["tracker_ids"][1]) == 1


def test_visdrone_dataset_end_to_end_with_trackeval_evaluator(tmp_path: Path) -> None:
    te, _ = import_trackeval()
    raw_visdrone_gt = [
        # Frame 1: valid car + two id=0 distractors + ignored region
        "1,7,10,10,40,40,1,4,0,0",
        "1,0,200,200,30,30,1,7,0,0",
        "1,0,260,200,30,30,1,11,0,0",
        "1,0,500,500,300,300,0,0,0,0",
        # Frame 2: only ignored region (empty gt_ids)
        "2,0,500,500,300,300,0,0,0,0",
    ]
    gt_lines = convert_visdrone_gt_lines(raw_visdrone_gt)
    preds = [
        "1,1,10,10,40,40,1,-1,-1,-1",
        "1,2,200,200,30,30,1,-1,-1,-1",  # matches distractor -> pruned
        "1,3,550,550,20,20,1,-1,-1,-1",  # inside ignored region -> pruned
        "2,4,600,600,20,20,1,-1,-1,-1",  # inside ignored region on empty-GT frame -> pruned
    ]
    ds = _write_seq(tmp_path, "seq1", 2, gt_lines, preds)

    evaluator = te.Evaluator(
        {
            "USE_PARALLEL": False,
            "PLOT_CURVES": False,
            "PRINT_RESULTS": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_DETAILED": False,
        }
    )
    metrics = [te.metrics.HOTA(), te.metrics.CLEAR(), te.metrics.Identity()]
    output_res, output_msg = evaluator.evaluate([ds], metrics)
    assert output_msg["VisDroneMot2DBox"]["b0"] == "Success"
    combined = output_res["VisDroneMot2DBox"]["b0"]["COMBINED_SEQ"]["pedestrian"]
    assert np.isclose(float(np.mean(combined["HOTA"]["HOTA"])), 1.0)
    assert np.isclose(float(combined["CLEAR"]["MOTA"]), 1.0)
    assert np.isclose(float(combined["Identity"]["IDF1"]), 1.0)
    assert int(combined["CLEAR"]["IDSW"]) == 0


def test_visdrone_dataset_evaluates_zero_indexed_valid_gt_ids(tmp_path: Path) -> None:
    te, _ = import_trackeval()
    raw_visdrone_gt = [
        "1,0,10,10,40,40,1,4,0,0",
        "1,1,100,100,30,60,1,1,0,0",
        "1,2,200,200,30,30,1,7,0,0",
        "1,0,260,200,30,30,1,11,0,0",
        "2,0,12,10,40,40,1,4,0,0",
        "2,1,102,100,30,60,1,1,0,0",
        "2,2,202,200,30,30,1,7,0,0",
    ]
    gt_lines = convert_visdrone_gt_lines(raw_visdrone_gt)
    emitted_ids = [int(line.split(",")[1]) for line in gt_lines]
    assert all(obj_id >= 1 for obj_id in emitted_ids)
    assert len({int(line.split(",")[1]) for line in gt_lines[:4]}) == 4

    preds = [
        "1,1,10,10,40,40,1,-1,-1,-1",
        "1,2,100,100,30,60,1,-1,-1,-1",
        "1,3,200,200,30,30,1,-1,-1,-1",  # matches distractor -> pruned
        "2,1,12,10,40,40,1,-1,-1,-1",
        "2,2,102,100,30,60,1,-1,-1,-1",
        "2,3,202,200,30,30,1,-1,-1,-1",  # matches distractor -> pruned
    ]
    ds = _write_seq(tmp_path, "seq_zero", 2, gt_lines, preds)
    evaluator = te.Evaluator(
        {
            "USE_PARALLEL": False,
            "PLOT_CURVES": False,
            "PRINT_RESULTS": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_DETAILED": False,
        }
    )
    output_res, output_msg = evaluator.evaluate(
        [ds], [te.metrics.HOTA(), te.metrics.CLEAR(), te.metrics.Identity()]
    )
    assert output_msg["VisDroneMot2DBox"]["b0"] == "Success"
    combined = output_res["VisDroneMot2DBox"]["b0"]["COMBINED_SEQ"]["pedestrian"]
    assert np.isclose(float(np.mean(combined["HOTA"]["HOTA"])), 1.0)
    assert np.isclose(float(combined["CLEAR"]["MOTA"]), 1.0)
    assert np.isclose(float(combined["Identity"]["IDF1"]), 1.0)
    assert int(combined["CLEAR"]["IDSW"]) == 0


def test_visdrone_dataset_rejects_truncated_tracker_cols_and_handles_huge_and_zipped_ids(
    tmp_path: Path,
) -> None:
    # 1. Truncated tracker file (< 7 columns) raises TrackEvalException
    ds_trunc = _write_seq(
        tmp_path / "trunc",
        "seq1",
        1,
        ["1,1,10,10,30,30,1,1,1"],
        ["1,1,10,10,30,30"],  # only 6 columns
    )
    with pytest.raises(_TrackEvalException):
        ds_trunc.get_raw_seq_data("b0", "seq1")

    # 2. Huge sparse IDs (10**12) and negative relabeling work via np.searchsorted without OOM
    id_lists = [
        np.array([10_000_000_000, -5], dtype=np.int64),
        np.array([10_000_000_000], dtype=np.int64),
    ]
    n_unique = VisDroneMot2DBox._relabel_contiguous_ids(id_lists)
    assert n_unique == 2
    assert np.array_equal(id_lists[0], np.array([1, 0]))
    assert np.array_equal(id_lists[1], np.array([1]))

    # 3. data_is_zipped=True loads GT and tracker sequences cleanly
    zip_root = tmp_path / "zipped"
    gt_seq_dir = zip_root / "gt" / "seq1"
    gt_seq_dir.mkdir(parents=True)
    (gt_seq_dir / "seqinfo.ini").write_text(
        "[Sequence]\nname=seq1\nimDir=img1\nframeRate=30\nseqLength=1\n"
        "imWidth=640\nimHeight=480\nimExt=.jpg\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(zip_root / "gt" / "data.zip", "w") as zf:
        zf.writestr("seq1.txt", "1,1,10,10,40,40,1,1,1\n")

    tr_dir = zip_root / "tr" / "b0"
    tr_dir.mkdir(parents=True)
    with zipfile.ZipFile(tr_dir / "data.zip", "w") as zf:
        zf.writestr("seq1.txt", "1,5000000000,10,10,40,40,0.9,-1,-1,-1\n")

    ds_zip = VisDroneMot2DBox(
        {
            "SKIP_SPLIT_FOL": True,
            "INPUT_AS_ZIP": True,
            "GT_FOLDER": str(zip_root / "gt"),
            "TRACKERS_FOLDER": str(zip_root / "tr"),
            "TRACKERS_TO_EVAL": ["b0"],
            "TRACKER_SUB_FOLDER": "data",
            "SEQ_INFO": {"seq1": None},
            "DO_PREPROC": True,
            "PRINT_CONFIG": False,
        }
    )
    pre = ds_zip.get_preprocessed_seq_data(ds_zip.get_raw_seq_data("b0", "seq1"), "pedestrian")
    assert pre["num_gt_ids"] == 1
    assert pre["num_tracker_ids"] == 1
