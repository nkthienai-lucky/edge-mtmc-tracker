"""Unit tests for M6 Rust SCT parity & pipeline benchmark gates and helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest


def test_bench_rust_sct_gate_and_helpers(tmp_path: Path) -> None:
    from eval.bench_rust_sct import (
        _repo_rel_path,
        evaluate_rust_sct_gates,
    )

    repo_root = Path(__file__).resolve().parents[2]
    assert (
        _repo_rel_path(repo_root / "configs" / "trackers" / "e2_cmc_visdrone.yaml", repo_root)
        == "configs/trackers/e2_cmc_visdrone.yaml"
    )
    assert (
        _repo_rel_path(repo_root / "data" / "prepared" / "synthehicle" / "Town01-O-day", repo_root)
        == "data/prepared/synthehicle/Town01-O-day"
    )

    passing = evaluate_rust_sct_gates(
        parity={
            "exact_id_match_rate": 1.0,
            "max_abs_bbox_diff": 0.0,
            "closed_event_match_rate": 1.0,
            "hota_diff": 0.0,
            "idf1_diff": 0.0,
            "idsw_diff": 0,
        },
        pipeline={
            "b1": {"nvdec_fallback_cams": []},
            "b4": {"nvdec_fallback_cams": []},
        },
    )
    assert passing["passed"] is True
    assert passing["failed_gates"] == []

    failing = evaluate_rust_sct_gates(
        parity={
            "exact_id_match_rate": 0.99,
            "max_abs_bbox_diff": 2e-6,
            "closed_event_match_rate": 0.95,
            "hota_diff": 1e-4,
            "idf1_diff": -1e-4,
            "idsw_diff": 1,
        },
        pipeline={
            "b1": {"nvdec_fallback_cams": ["C01"]},
            "b4": {"nvdec_fallback_cams": []},
        },
    )
    assert failing["passed"] is False
    assert set(failing["failed_gates"]) == {
        "exact_id_match_rate",
        "max_abs_bbox_diff",
        "closed_event_match_rate",
        "hota_diff",
        "idf1_diff",
        "idsw_diff",
        "b1_nvdec_fallback_cams",
    }

    # Verify CLI --mode choices and --help cleanly
    from eval.bench_rust_sct import _build_parser

    parser = _build_parser()
    args = parser.parse_args(["--mode", "parity", "--out-json", str(tmp_path / "out.json"), "--strict-gate"])
    assert args.mode == "parity"
    assert args.strict_gate is True
    with pytest.raises(SystemExit):
        parser.parse_args(["--mode", "invalid"])


def test_bench_rust_sct_rejects_nan_inf_and_emits_rfc8259_json() -> None:
    from eval.bench_rust_sct import (
        _compare_frame_outputs,
        _sanitize_json_payload,
        evaluate_rust_sct_gates,
    )
    from tracking.types import TrackState

    base_parity = {
        "exact_id_match_rate": 1.0,
        "max_abs_bbox_diff": 0.0,
        "closed_event_match_rate": 1.0,
        "hota_diff": 0.0,
        "idf1_diff": 0.0,
        "idsw_diff": 0,
    }
    for key in (
        "exact_id_match_rate",
        "max_abs_bbox_diff",
        "closed_event_match_rate",
        "hota_diff",
        "idf1_diff",
        "idsw_diff",
    ):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            mutated = dict(base_parity)
            mutated[key] = bad_val
            res = evaluate_rust_sct_gates(parity=mutated, pipeline=None)
            assert res["passed"] is False, f"{key}={bad_val!r} should fail gate"
            assert key in res["failed_gates"]

    # None max_abs_bbox_diff (from frame ID mismatch) must also fail strict gate
    none_diff = dict(base_parity)
    none_diff["max_abs_bbox_diff"] = None
    res_none = evaluate_rust_sct_gates(parity=none_diff, pipeline=None)
    assert res_none["passed"] is False
    assert "max_abs_bbox_diff" in res_none["failed_gates"]

    # _compare_frame_outputs must NEVER return non-finite float("inf") / NaN
    t1 = TrackState(
        local_id=1,
        cls_id=2,
        cls_name="car",
        conf=0.9,
        bbox_xywh=(10.0, 20.0, 30.0, 40.0),
        foot_xy=(25.0, 60.0),
    )
    t2 = TrackState(
        local_id=2,
        cls_id=2,
        cls_name="car",
        conf=0.9,
        bbox_xywh=(10.0, 20.0, 30.0, 40.0),
        foot_xy=(25.0, 60.0),
    )
    ok, diff = _compare_frame_outputs([t1], [t2])
    assert ok is False
    assert diff is None or math.isfinite(diff)

    t_nan = TrackState(
        local_id=1,
        cls_id=2,
        cls_name="car",
        conf=0.9,
        bbox_xywh=(float("nan"), 20.0, 30.0, 40.0),
        foot_xy=(25.0, 60.0),
    )
    ok_nan, diff_nan = _compare_frame_outputs([t1], [t_nan])
    assert ok_nan is False
    assert diff_nan is None or math.isfinite(diff_nan)

    # Sanitizer produces RFC 8259 compliant JSON (allow_nan=False)
    sanitized = _sanitize_json_payload(
        {"a": float("inf"), "b": [float("nan"), 1.5], "c": {"d": float("-inf")}}
    )
    dumped = json.dumps(sanitized, allow_nan=False)
    assert json.loads(dumped) == {"a": None, "b": [None, 1.5], "c": {"d": None}}
