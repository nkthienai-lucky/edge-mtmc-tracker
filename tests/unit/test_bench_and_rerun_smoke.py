"""Unit smoke tests for M5 anti-false-alarm benchmark and Rerun .rrd exporter."""

from __future__ import annotations

from pathlib import Path

from eval.bench_rules import compute_reduction_pct, run_controlled_suite
from eval.export_rerun import export_rerun_rrd, read_seq_fps


def test_read_seq_fps_and_fallback(tmp_path: Path) -> None:
    seq_dir = tmp_path / "Town01-O-day"
    cam_dir = seq_dir / "C01"
    cam_dir.mkdir(parents=True)
    assert read_seq_fps(seq_dir, default_fps=10.0) == 10.0

    (cam_dir / "seqinfo.ini").write_text(
        "[Sequence]\nname = Test\nframerate = 10\nseqlength = 5\n",
        encoding="utf-8",
    )
    assert read_seq_fps(seq_dir, default_fps=25.0) == 10.0


def test_export_rerun_rrd_smoke(tmp_path: Path) -> None:
    seq_dir = tmp_path / "Town01-O-day"
    cam_dir = seq_dir / "C01"
    cam_dir.mkdir(parents=True)
    (cam_dir / "seqinfo.ini").write_text(
        "[Sequence]\nname = Town01-O-day-C01\nframerate = 10\nseqlength = 20\nimwidth = 1920\nimheight = 1080\n",
        encoding="utf-8",
    )
    (seq_dir / "topology.yaml").write_text(
        "cameras:\n  C01:\n    cam_origin_xyz: [90.45, 184.94, 6.31]\n",
        encoding="utf-8",
    )
    (seq_dir / "gt_mtmc.txt").write_text(
        "C01,809,1,976,315,42,40,92.11,226.12,2\n"
        "C01,809,2,976,315,42,40,92.12,226.15,2\n"
        "C01,810,2,100,100,30,30,nan,inf,2\n"
        "C01,809,3,976,315,42,40,92.14,226.18,2\n",
        encoding="utf-8",
    )

    out_rrd = tmp_path / "out" / "smoke.rrd"
    rules_cfg = Path(__file__).resolve().parents[2] / "configs" / "rules" / "synthehicle_town01_rules.yaml"
    summary = export_rerun_rrd(
        seq_dir=seq_dir,
        rules_config=rules_cfg,
        out_rrd=out_rrd,
        max_frames=5,
    )

    assert out_rrd.is_file()
    raw = out_rrd.read_bytes()
    assert len(raw) > 4
    assert raw[:4] == b"RRF2"
    assert summary["fps"] == 10.0
    assert summary["header_magic"] == "RRF2"
    assert summary["nonfinite_rows_filtered"] == 1
    assert summary["frames_logged"] >= 3


def test_bench_rules_reduction_math_and_smoke() -> None:
    assert compute_reduction_pct(0, 0) == 0.0
    assert compute_reduction_pct(0, 5) == 0.0
    assert compute_reduction_pct(10, 2) == 80.0
    assert compute_reduction_pct(10, 0) == 100.0

    suite = run_controlled_suite(include_mod_1000=False)
    assert suite["episode_false_alarm_reduction_pct"] >= 70.0
    assert suite["frame_false_alarm_reduction_pct"] >= 70.0
    assert suite["true_event_recall"] >= 0.95
    assert suite["cross_cam_dedup_rate"] == 1.0
    assert "ILLEGAL_PARKING" in suite["per_rule"]
    assert "INTRUSION" in suite["per_rule"]
    assert "LOITERING" in suite["per_rule"]
    assert "ABANDONED_OBJECT" in suite["per_rule"]
    assert suite["rule_eval_latency_ms"]["p95"] <= 5.0

    from eval.bench_rules import (
        _DEFAULT_SEQ_DIR,
        _REPO_ROOT,
        _repo_rel_path,
        _run_dual_rate_mod_retention_1000f,
    )

    rel = _repo_rel_path(_REPO_ROOT / "configs" / "rules" / "synthehicle_town01_rules.yaml", _REPO_ROOT)
    assert rel == "configs/rules/synthehicle_town01_rules.yaml"
    assert _repo_rel_path(_DEFAULT_SEQ_DIR, _REPO_ROOT) == "data/prepared/synthehicle/Town01-O-day"
    mod_res = _run_dual_rate_mod_retention_1000f()
    assert mod_res["dual_rate_retention_frames"] >= 750
    assert mod_res["dual_rate_ghost_false_alarms"] == 0
