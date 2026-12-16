"""Low-confidence association ablation with leave-one-sequence-out config selection.

Runs every config in ``GRID`` through ``eval.run_sct_eval``, then picks the config for each
sequence using only the *other* sequences and scores those held-out outputs together. Picking
the best row of the full-set table instead would tune on the evaluation sequences.

    CUDA_VISIBLE_DEVICES="" python -m eval.run_sct_loso
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from eval.run_sct_eval import _get_git_sha, run_sct_eval
from eval.trackeval_shim import import_trackeval
from eval.visdrone_dataset import VisDroneMot2DBox

# Overrides on the base config's ``tracker`` block. The first entry is the unmodified baseline and
# is the fallback when no config fits the IDSW budget. track_activation_threshold stays at 0.55.
GRID: dict[str, dict[str, Any]] = {
    "base": {},
    "a_lost": {"stage4_low_include_lost": True},
    "b_high040": {"high_conf_det_threshold": 0.40},
    "b_high035": {"high_conf_det_threshold": 0.35},
    "c_high040_lost": {"high_conf_det_threshold": 0.40, "stage4_low_include_lost": True},
    "c_high035_lost": {"high_conf_det_threshold": 0.35, "stage4_low_include_lost": True},
}


@dataclass(frozen=True, slots=True)
class SeqCounts:
    """Additive per-sequence counts needed to select a config."""

    idtp: int
    idfp: int
    idfn: int
    idsw: int
    frames: int


def select_leave_one_out(
    counts: Mapping[str, Mapping[str, SeqCounts]],
    *,
    idsw_budget: int | None = None,
) -> dict[str, str]:
    """Map each sequence to the config with the best pooled IDF1 over all *other* sequences.

    With ``idsw_budget`` (a limit on the full set), only configs whose pooled IDSW stays within
    the budget pro-rated by frame count are eligible; if none is, the first config is used.
    """
    configs = list(counts)
    sequences = list(counts[configs[0]])
    chosen: dict[str, str] = {}
    for held_out in sequences:
        rest = [s for s in sequences if s != held_out]
        best_name, best_idf1 = configs[0], -1.0
        for name in configs:
            per_seq = counts[name]
            if idsw_budget is not None:
                frame_share = sum(per_seq[s].frames for s in rest) / sum(
                    per_seq[s].frames for s in sequences
                )
                if sum(per_seq[s].idsw for s in rest) > idsw_budget * frame_share:
                    continue
            idtp = sum(per_seq[s].idtp for s in rest)
            errors = sum(per_seq[s].idfp + per_seq[s].idfn for s in rest)
            idf1 = 2 * idtp / max(1, 2 * idtp + errors)
            if idf1 > best_idf1:
                best_name, best_idf1 = name, idf1
        chosen[held_out] = best_name
    return chosen


def _trackeval_per_sequence(
    gt_dir: Path, trackers_dir: Path, tracker_name: str, sequences: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Raw per-sequence TrackEval results (kept raw so subsets can be combined exactly)."""
    te, _ = import_trackeval()
    with contextlib.redirect_stdout(io.StringIO()):
        dataset = VisDroneMot2DBox(
            {
                "SKIP_SPLIT_FOL": True,
                "GT_FOLDER": str(gt_dir),
                "TRACKERS_FOLDER": str(trackers_dir),
                "TRACKERS_TO_EVAL": [tracker_name],
                "TRACKER_SUB_FOLDER": "",
                "SEQ_INFO": {seq: None for seq in sequences},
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
        res, msg = evaluator.evaluate(
            [dataset],
            [
                te.metrics.HOTA(),
                te.metrics.CLEAR({"PRINT_CONFIG": False}),
                te.metrics.Identity({"PRINT_CONFIG": False}),
            ],
        )
    if msg["VisDroneMot2DBox"][tracker_name] != "Success":
        raise RuntimeError(f"TrackEval failed for {tracker_name}: {msg}")
    block = res["VisDroneMot2DBox"][tracker_name]
    return {seq: block[seq]["pedestrian"] for seq in sequences}


def _combine(per_seq: Mapping[str, Mapping[str, Any]]) -> dict[str, float | int]:
    """Combine raw per-sequence results with TrackEval's own combiners."""
    te, _ = import_trackeval()
    with contextlib.redirect_stdout(io.StringIO()):
        hota = te.metrics.HOTA().combine_sequences({s: r["HOTA"] for s, r in per_seq.items()})
        clear = te.metrics.CLEAR({"PRINT_CONFIG": False}).combine_sequences(
            {s: r["CLEAR"] for s, r in per_seq.items()}
        )
        ident = te.metrics.Identity({"PRINT_CONFIG": False}).combine_sequences(
            {s: r["Identity"] for s, r in per_seq.items()}
        )
    return {
        "HOTA": float(hota["HOTA"].mean()),
        "DetA": float(hota["DetA"].mean()),
        "AssA": float(hota["AssA"].mean()),
        "IDF1": float(ident["IDF1"]),
        "MOTA": float(clear["MOTA"]),
        "IDSW": int(clear["IDSW"]),
        "Frag": int(clear["Frag"]),
    }


def run_loso(base_config: Path, out_dir: Path, idsw_budget: int) -> dict[str, Any]:
    base = dict(yaml.safe_load(base_config.read_text(encoding="utf-8")))
    dataset_cfg = dict(yaml.safe_load(Path(base["dataset_config"]).read_text(encoding="utf-8")))
    gt_dir = Path(dataset_cfg["prepared_dir"])
    sequences: list[str] = list(dataset_cfg["sequences"])
    out_dir.mkdir(parents=True, exist_ok=False)

    raw: dict[str, dict[str, dict[str, Any]]] = {}
    counts: dict[str, dict[str, SeqCounts]] = {}
    configs: dict[str, dict[str, Any]] = {}
    for name, overrides in GRID.items():
        cfg = {
            **base,
            "experiment_id": f"loso_{name}",
            "tracker": {**base["tracker"], **overrides},
            "output_dir": str(out_dir / "tracks"),
            "results_dir": str(out_dir),
        }
        cfg_path = out_dir / f"{name}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            res = run_sct_eval(cfg_path)
        raw[name] = _trackeval_per_sequence(gt_dir, out_dir / "tracks", f"loso_{name}", sequences)
        counts[name] = {
            seq: SeqCounts(
                idtp=int(r["Identity"]["IDTP"]),
                idfp=int(r["Identity"]["IDFP"]),
                idfn=int(r["Identity"]["IDFN"]),
                idsw=int(r["CLEAR"]["IDSW"]),
                frames=int(res["sequences"][seq]["num_frames"]),
            )
            for seq, r in raw[name].items()
        }
        configs[name] = {
            "overrides": overrides,
            "result_path": res["result_path"],
            "cache_key": res["cache_key"],
            "cache_hit": res["cache_hit"],
            "cmc_cache_hit": res["cmc_cache_hit"],
            "combined": _combine(raw[name]),
            "sequences": {seq: _combine({seq: r}) for seq, r in raw[name].items()},
        }
        c = configs[name]["combined"]
        print(
            f"{name:16s} HOTA={100 * c['HOTA']:6.2f}  IDF1={100 * c['IDF1']:6.2f}  "
            f"MOTA={100 * c['MOTA']:6.2f}  IDSW={c['IDSW']:4d}",
            flush=True,
        )

    loso: dict[str, Any] = {}
    for rule, budget in (("max_idf1", None), ("max_idf1_within_idsw_budget", idsw_budget)):
        chosen = select_leave_one_out(counts, idsw_budget=budget)
        combined = _combine({seq: raw[chosen[seq]][seq] for seq in sequences})
        loso[rule] = {"idsw_budget": budget, "chosen": chosen, "combined": combined}
        print(
            f"LOSO {rule:28s} HOTA={100 * combined['HOTA']:6.2f}  IDF1={100 * combined['IDF1']:6.2f}  "
            f"MOTA={100 * combined['MOTA']:6.2f}  IDSW={combined['IDSW']:4d}  {chosen}",
            flush=True,
        )

    summary = {
        "git_sha": _get_git_sha(Path(__file__).resolve().parent.parent),
        "timestamp": datetime.now(UTC).isoformat(),
        "base_config": str(base_config),
        "sequences": sequences,
        "configs": configs,
        "leave_one_sequence_out": loso,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"-> {summary_path}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path("configs/trackers/e2_cmc_visdrone.yaml")
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="New directory for configs, tracks and result JSONs (must not exist).",
    )
    parser.add_argument("--idsw-budget", type=int, default=190)
    args = parser.parse_args(argv)
    out_dir = args.out_dir or Path(
        f"eval/results/sct_lowconf_loso_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    )
    run_loso(args.config, out_dir, args.idsw_budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
