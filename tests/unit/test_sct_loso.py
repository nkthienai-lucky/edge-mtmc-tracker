"""Leave-one-sequence-out config selection for the SCT ablation."""

from __future__ import annotations

from eval.run_sct_loso import SeqCounts, select_leave_one_out


def _counts(idtp: int, idfp: int, idfn: int, idsw: int, frames: int = 100) -> SeqCounts:
    return SeqCounts(idtp=idtp, idfp=idfp, idfn=idfn, idsw=idsw, frames=frames)


def test_selection_for_a_sequence_never_looks_at_that_sequence() -> None:
    # "flashy" is perfect on s3 only. On the full set it wins, but the choice *for s3* is made
    # from s1 + s2, where "steady" is better.
    counts = {
        "steady": {
            "s1": _counts(60, 40, 40, 5),
            "s2": _counts(60, 40, 40, 5),
            "s3": _counts(10, 990, 990, 5),
        },
        "flashy": {
            "s1": _counts(50, 50, 50, 5),
            "s2": _counts(50, 50, 50, 5),
            "s3": _counts(1000, 0, 0, 5),
        },
    }

    chosen = select_leave_one_out(counts)

    assert chosen["s3"] == "steady"
    assert chosen["s1"] == "flashy"
    assert chosen["s2"] == "flashy"


def test_idf1_is_pooled_from_counts_not_averaged_over_sequences() -> None:
    counts = {
        "a": {"big": _counts(900, 100, 100, 0), "tiny": _counts(0, 10, 10, 0), "x": _counts(1, 1, 1, 0)},
        "b": {"big": _counts(500, 500, 500, 0), "tiny": _counts(10, 0, 0, 0), "x": _counts(1, 1, 1, 0)},
    }

    assert select_leave_one_out(counts)["x"] == "a"


def test_idsw_budget_is_pro_rated_to_the_frames_used_for_selection() -> None:
    counts = {
        "base": {s: _counts(40, 60, 60, 10) for s in ("s1", "s2", "s3", "s4")},
        "loose": {s: _counts(80, 20, 20, 60) for s in ("s1", "s2", "s3", "s4")},
    }

    assert set(select_leave_one_out(counts).values()) == {"loose"}
    # Selection sees 3 of 4 equal-length sequences, so a total budget of 190 allows 142.5 switches;
    # "loose" has 180 there.
    assert set(select_leave_one_out(counts, idsw_budget=190).values()) == {"base"}
    assert set(select_leave_one_out(counts, idsw_budget=250).values()) == {"loose"}


def test_falls_back_to_the_first_config_when_nothing_fits_the_budget() -> None:
    counts = {
        "base": {s: _counts(40, 60, 60, 500) for s in ("s1", "s2")},
        "loose": {s: _counts(80, 20, 20, 900) for s in ("s1", "s2")},
    }

    assert select_leave_one_out(counts, idsw_budget=190) == {"s1": "base", "s2": "base"}
