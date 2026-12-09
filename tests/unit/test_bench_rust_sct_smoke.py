"""Unit tests for M6 Rust SCT parity & pipeline benchmark gates and helpers."""

from __future__ import annotations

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
