"""Honest M5 anti-false-alarm benchmark across real Town01-O-day replay and 4-rule adversarial suite."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analytics.dual_rate_mod import DualRateMODDetector
from analytics.geometry import ZoneROI, point_in_polygon, segments_cross
from analytics.rules import RuleEngine, load_rule_config
from analytics.state_machine import AlertRecord, RuleObservation
from common.schemas import AlertRuleType
from edge.detectors.cached_detector import CachedDetector
from eval.export_rerun import read_seq_fps
from tracking.mtmc.topology import CameraTopology
from tracking.sct.factory import create_tracker
from tracking.types import CANONICAL_ID_TO_NAME

_DEFAULT_SEQ_DIR = _REPO_ROOT / "data" / "prepared" / "synthehicle" / "Town01-O-day"
_DEFAULT_RULES_CFG = _REPO_ROOT / "configs" / "rules" / "synthehicle_town01_rules.yaml"
_DEFAULT_DET_CACHE_DIR = _REPO_ROOT / "eval" / "cache" / "synthehicle_val" / "Town01-O-day"
_DEFAULT_DET_CACHE_KEY = "det_063a048ee68f033f"


def _repo_rel_path(path: Path | str, repo_root: Path) -> str:
    """Convert path to a clean repo-relative POSIX string without leaking worktree prefixes."""
    raw = Path(os.path.abspath(os.fspath(path)))
    root_abs = Path(os.path.abspath(os.fspath(repo_root)))
    for candidate_path, candidate_root in (
        (raw, root_abs),
        (raw, repo_root.resolve()),
        (Path(path).resolve(), repo_root.resolve()),
    ):
        try:
            return candidate_path.relative_to(candidate_root).as_posix()
        except ValueError:
            continue
    return Path(path).as_posix()


def compute_reduction_pct(baseline: float, observed: float) -> float:
    """Compute false-alarm reduction percentage safely without division by zero."""
    if baseline <= 0:
        return 0.0
    return 100.0 * float(baseline - observed) / float(baseline)


def _get_git_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _latency_stats(values_ms: list[float]) -> dict[str, float | int]:
    if not values_ms:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _naive_zone_hit(
    obs: RuleObservation,
    prev_pt: tuple[float, float] | None,
    zone: ZoneROI,
    *,
    allow_person_for_abandon: bool = False,
) -> bool:
    """Stateless per-frame baseline: fires whenever a matching class enters/crosses an ROI."""
    if not zone.enabled:
        return False
    cls_lower = obs.cls_name.lower()
    if zone.target_classes is not None:
        if cls_lower not in {c.lower() for c in zone.target_classes}:
            return False
    elif zone.zone_type == "no_parking":
        if cls_lower not in {"car", "truck", "bus", "motorcycle"}:
            return False
    elif zone.zone_type in ("restricted_zone", "virtual_fence", "sensitive_zone"):
        if cls_lower != "person":
            return False
    elif zone.zone_type == "abandon_zone" and not allow_person_for_abandon and cls_lower not in {
        "suitcase",
        "backpack",
        "handbag",
        "box",
        "package",
    }:
        return False

    pt = obs.point_for_zone(zone)
    if pt is None:
        return False
    if zone.zone_type == "virtual_fence":
        if prev_pt is None or len(zone.vertices) < 2:
            return False
        return any(
            segments_cross(prev_pt, pt, zone.vertices[i], zone.vertices[i + 1])
            for i in range(len(zone.vertices) - 1)
        )
    return point_in_polygon(pt, zone.vertices)


def _naive_cand_hit(cand: Mapping[str, Any], zone: ZoneROI) -> bool:
    """Stateless per-frame baseline for an abandoned-object candidate against an abandon_zone."""
    if not zone.enabled or zone.zone_type != "abandon_zone":
        return False
    raw_pt = cand.get("world_xy") if zone.coord_space == "world" else cand.get("foot_xy")
    if raw_pt is None or len(raw_pt) != 2:
        return False
    pt = (float(raw_pt[0]), float(raw_pt[1]))
    if not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
        return False
    return point_in_polygon(pt, zone.vertices)


def _record_naive_hits(
    *,
    cam_id: str,
    rois: Sequence[ZoneROI],
    obs_list: Sequence[RuleObservation],
    cands: Sequence[Mapping[str, Any]],
    prev_pts: dict[tuple[str, int, str], tuple[float, float]],
    naive_episodes: set[tuple[str, int | str, str]],
) -> int:
    """Evaluate stateless per-frame ROI baseline across observations and candidates."""
    hits = 0
    for obs in obs_list:
        for zone in rois:
            pt = obs.point_for_zone(zone)
            pkey = (cam_id, obs.local_id, zone.zone_id)
            if _naive_zone_hit(obs, prev_pts.get(pkey), zone):
                hits += 1
                naive_episodes.add((cam_id, obs.local_id, zone.zone_id))
            if pt is not None:
                prev_pts[pkey] = pt
    for cand in cands:
        blob_id = str(cand.get("blob_id", "")).strip()
        if not blob_id:
            continue
        for zone in rois:
            if _naive_cand_hit(cand, zone):
                hits += 1
                naive_episodes.add((cam_id, f"blob:{blob_id}", zone.zone_id))
    return hits


@dataclass(slots=True)
class _ScenarioSpec:
    name: str
    rule_type: AlertRuleType
    is_true_event: bool
    dual_cam: bool
    expected_alerts: int
    frames: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]]


def _obs(
    gid: str,
    cam: str,
    lid: int,
    cls_name: str,
    ts_ms: int,
    wxy: tuple[float, float],
    bbox: tuple[float, float, float, float] = (100.0, 100.0, 50.0, 40.0),
) -> RuleObservation:
    return RuleObservation(
        global_id=gid,
        cam_id=cam,
        local_id=lid,
        cls_name=cls_name,
        ts_ms=ts_ms,
        foot_xy=(bbox[0] + 0.5 * bbox[2], bbox[1] + bbox[3]),
        world_xy=wxy,
        coord_space="world",
        bbox_xywh=bbox,
    )


def _build_controlled_scenarios() -> list[_ScenarioSpec]:
    scenarios: list[_ScenarioSpec] = []

    # --- RULE 1: ILLEGAL_PARKING (np_north_approach on C01/C03: x in [89,96.5], y in [212,245]) ---
    # 1. Decoy: transient drive-through (5s < 30s)
    frames_ip_pass: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(50):
        ts = 1000 + i * 100
        y = 213.0 + i * 0.6
        frames_ip_pass.append(("C01", ts, [_obs("ip_pass", "C01", 1, "car", ts, (92.0, y))], []))
    scenarios.append(
        _ScenarioSpec(
            name="ip_decoy_transient_drive_through",
            rule_type="ILLEGAL_PARKING",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_ip_pass,
        )
    )

    # 2. Decoy: traffic-light congestion (stopped 40s surrounded by 2 stopped neighbors)
    frames_ip_cong: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(400):
        ts = 1000 + i * 100
        obs = [
            _obs("ip_cong_subj", "C01", 1, "car", ts, (92.0, 225.0)),
            _obs("ip_cong_n1", "C01", 2, "car", ts, (86.0, 225.0)),  # outside zone, <20m
            _obs("ip_cong_n2", "C01", 3, "car", ts, (99.0, 225.0)),  # outside zone, <20m
        ]
        frames_ip_cong.append(("C01", ts, obs, []))
    scenarios.append(
        _ScenarioSpec(
            name="ip_decoy_traffic_congestion",
            rule_type="ILLEGAL_PARKING",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_ip_cong,
        )
    )

    # 3. Decoy: short track flicker (< min_persist_frames=10)
    frames_ip_flicker: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(6):
        ts = 1000 + i * 100
        frames_ip_flicker.append(("C01", ts, [_obs("ip_flick", "C01", 1, "car", ts, (92.0, 225.0))], []))
    scenarios.append(
        _ScenarioSpec(
            name="ip_decoy_short_flicker",
            rule_type="ILLEGAL_PARKING",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_ip_flicker,
        )
    )

    # 4. Decoy: slow creep exceeding max_anchor_drift_m=2.0 while staying within displacement window
    # 0.012 m/frame @ 10 FPS = 0.12 m/s -> 0.60 m in 5s (<= 0.8 m), but >2.0 m anchor drift at ~16.7s (<30s)
    frames_ip_creep: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(450):
        ts = 1000 + i * 100
        y = 213.0 + (i * 0.012) % 28.0
        frames_ip_creep.append(("C01", ts, [_obs("ip_creep", "C01", 1, "car", ts, (92.0, y))], []))
    scenarios.append(
        _ScenarioSpec(
            name="ip_decoy_slow_creep_anchor_drift",
            rule_type="ILLEGAL_PARKING",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_ip_creep,
        )
    )

    # 5. True event: Dual-cam C01+C03 parked car for 35s with moving ambient traffic
    frames_ip_true: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(360):
        ts = 1000 + i * 100
        amb_y = 210.0 + (i * 0.35) % 40.0
        frames_ip_true.append(
            (
                "C01",
                ts,
                [
                    _obs("ip_true_veh", "C01", 1, "car", ts, (92.0, 225.0)),
                    _obs("ip_amb_1", "C01", 2, "car", ts, (86.0, amb_y)),
                ],
                [],
            )
        )
        frames_ip_true.append(
            (
                "C03",
                ts,
                [
                    _obs("ip_true_veh", "C03", 101, "car", ts, (92.2, 225.1)),
                    _obs("ip_amb_2", "C03", 102, "car", ts, (86.0, amb_y)),
                ],
                [],
            )
        )
    scenarios.append(
        _ScenarioSpec(
            name="ip_true_dual_cam_parked",
            rule_type="ILLEGAL_PARKING",
            is_true_event=True,
            dual_cam=True,
            expected_alerts=1,
            frames=frames_ip_true,
        )
    )

    # --- RULE 2: INTRUSION (rz_north_median C01/C04 & vf_east_gate C02/C03) ---
    # 6. Decoy: 4-frame glitch in restricted_zone (< min_persist_frames=10)
    frames_in_glitch: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(4):
        ts = 1000 + i * 100
        frames_in_glitch.append(("C01", ts, [_obs("in_glitch", "C01", 1, "person", ts, (102.0, 212.0))], []))
    scenarios.append(
        _ScenarioSpec(
            name="intr_decoy_transient_glitch",
            rule_type="INTRUSION",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_in_glitch,
        )
    )

    # 7. Decoy: wrong-direction crossing over virtual_fence (left_to_right when rule=right_to_left)
    frames_in_wrong_dir: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(25):
        ts = 1000 + i * 100
        y = 192.0 if i < 12 else 184.0
        frames_in_wrong_dir.append(("C02", ts, [_obs("in_wrong", "C02", 1, "person", ts, (130.0, y))], []))
    scenarios.append(
        _ScenarioSpec(
            name="intr_decoy_wrong_direction_fence",
            rule_type="INTRUSION",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_in_wrong_dir,
        )
    )

    # 8. Decoy: rapid fence bounce-back before confirm_sec=1.5s
    frames_in_bounce: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(25):
        ts = 1000 + i * 100
        y = 185.0 if (i < 10 or i >= 16) else 191.0  # crosses at i=10, bounces back at i=16 (0.6s < 1.5s)
        frames_in_bounce.append(("C02", ts, [_obs("in_bounce", "C02", 1, "person", ts, (130.0, y))], []))
    scenarios.append(
        _ScenarioSpec(
            name="intr_decoy_fence_bounce",
            rule_type="INTRUSION",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_in_bounce,
        )
    )

    # 9. True event: Dual-cam C01+C04 restricted_zone intrusion
    frames_in_poly_true: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(35):
        ts = 1000 + i * 100
        frames_in_poly_true.append(("C01", ts, [_obs("in_true_poly", "C01", 1, "person", ts, (102.0, 212.0))], []))
        frames_in_poly_true.append(("C04", ts, [_obs("in_true_poly", "C04", 101, "person", ts, (102.1, 212.1))], []))
    scenarios.append(
        _ScenarioSpec(
            name="intr_true_dual_cam_restricted_zone",
            rule_type="INTRUSION",
            is_true_event=True,
            dual_cam=True,
            expected_alerts=1,
            frames=frames_in_poly_true,
        )
    )

    # 10. True event: Dual-cam C02+C03 directed virtual_fence crossing (right_to_left)
    frames_in_fence_true: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(35):
        ts = 1000 + i * 100
        y = 185.0 if i < 11 else 191.0
        frames_in_fence_true.append(("C02", ts, [_obs("in_true_fence", "C02", 1, "person", ts, (130.0, y))], []))
        frames_in_fence_true.append(("C03", ts, [_obs("in_true_fence", "C03", 101, "person", ts, (130.1, y))], []))
    scenarios.append(
        _ScenarioSpec(
            name="intr_true_dual_cam_virtual_fence",
            rule_type="INTRUSION",
            is_true_event=True,
            dual_cam=True,
            expected_alerts=1,
            frames=frames_in_fence_true,
        )
    )

    # --- RULE 3: LOITERING (sz_junction_corner on C01/C02: x in [87.5,96.5], y in [191,202]) ---
    # 11. Decoy: brief walk-through (10s < 45s)
    frames_lo_walk: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(100):
        ts = 1000 + i * 100
        frames_lo_walk.append(("C01", ts, [_obs("lo_walk", "C01", 1, "person", ts, (92.0, 196.0))], []))
    scenarios.append(
        _ScenarioSpec(
            name="loit_decoy_brief_walkthrough",
            rule_type="LOITERING",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_lo_walk,
        )
    )

    # 12. Decoy: two 25s visits separated by 8s gap (> max_gap_sec=5.0s -> resets dwell!)
    frames_lo_gap_reset: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    ts = 1000
    for _ in range(10):
        frames_lo_gap_reset.append(("C01", ts, [_obs("lo_gap", "C01", 1, "person", ts, (92.0, 196.0))], []))
        ts += 100
    for _ in range(25):
        ts += 1000
        frames_lo_gap_reset.append(("C01", ts, [_obs("lo_gap", "C01", 1, "person", ts, (92.0, 196.0))], []))
    # Leave zone for 8 seconds (outside at x=80.0)
    for _ in range(8):
        ts += 1000
        frames_lo_gap_reset.append(("C01", ts, [_obs("lo_gap", "C01", 1, "person", ts, (80.0, 196.0))], []))
    # Second 25s visit
    for _ in range(25):
        ts += 1000
        frames_lo_gap_reset.append(("C01", ts, [_obs("lo_gap", "C01", 1, "person", ts, (92.0, 196.0))], []))
    scenarios.append(
        _ScenarioSpec(
            name="loit_decoy_gap_reset_separate_visits",
            rule_type="LOITERING",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_lo_gap_reset,
        )
    )

    # 13. True event: Dual-cam C01+C02 loitering 25s + 3.0s brief exit (<=5.0s gap) + 23s = 48s >= 45s
    frames_lo_true: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    ts = 1000
    for _ in range(10):
        frames_lo_true.append(("C01", ts, [_obs("lo_true", "C01", 1, "person", ts, (92.0, 196.0))], []))
        frames_lo_true.append(("C02", ts, [_obs("lo_true", "C02", 101, "person", ts, (92.1, 196.1))], []))
        ts += 100
    for _ in range(25):
        ts += 1000
        frames_lo_true.append(("C01", ts, [_obs("lo_true", "C01", 1, "person", ts, (92.0, 196.0))], []))
        frames_lo_true.append(("C02", ts, [_obs("lo_true", "C02", 101, "person", ts, (92.1, 196.1))], []))
    for _ in range(2):
        ts += 1000
        frames_lo_true.append(("C01", ts, [_obs("lo_true", "C01", 1, "person", ts, (80.0, 196.0))], []))
        frames_lo_true.append(("C02", ts, [_obs("lo_true", "C02", 101, "person", ts, (80.1, 196.1))], []))
    for _ in range(23):
        ts += 1000
        frames_lo_true.append(("C01", ts, [_obs("lo_true", "C01", 1, "person", ts, (92.0, 196.0))], []))
        frames_lo_true.append(("C02", ts, [_obs("lo_true", "C02", 101, "person", ts, (92.1, 196.1))], []))
    scenarios.append(
        _ScenarioSpec(
            name="loit_true_dual_cam_with_short_gap",
            rule_type="LOITERING",
            is_true_event=True,
            dual_cam=True,
            expected_alerts=1,
            frames=frames_lo_true,
        )
    )

    # --- RULE 4: ABANDONED_OBJECT (az_bus_bay on C01/C02: x in [100,110], y in [193,204]) ---
    def _cand(blob_id: str, wxy: tuple[float, float]) -> dict[str, Any]:
        return {
            "blob_id": blob_id,
            "bbox_xyxy": [500.0, 350.0, 530.0, 380.0],
            "centroid_xy": [515.0, 365.0],
            "foot_xy": [515.0, 380.0],
            "world_xy": [wxy[0], wxy[1]],
            "coord_space": "world",
            "area_px": 900.0,
        }

    # 14. Decoy: owner stays nearby within 3.0m for 30s
    frames_ab_owner_near: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(30):
        ts = 1000 + i * 1000
        frames_ab_owner_near.append(
            (
                "C01",
                ts,
                [_obs("ab_owner_near", "C01", 1, "person", ts, (105.0, 198.0))],
                [_cand("blob_near", (105.5, 198.2))],
            )
        )
    scenarios.append(
        _ScenarioSpec(
            name="ab_decoy_owner_present_nearby",
            rule_type="ABANDONED_OBJECT",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_ab_owner_near,
        )
    )

    # 15. Decoy: static scene prop with NO prior owner
    frames_ab_no_owner: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(30):
        ts = 1000 + i * 1000
        frames_ab_no_owner.append(("C01", ts, [], [_cand("blob_no_owner", (105.0, 198.0))]))
    scenarios.append(
        _ScenarioSpec(
            name="ab_decoy_static_prop_no_owner",
            rule_type="ABANDONED_OBJECT",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_ab_no_owner,
        )
    )

    # 16. Decoy: owner returns within 12s (< confirm_sec=20s)
    frames_ab_return: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(10):
        ts = 1000 + i * 100
        frames_ab_return.append(("C01", ts, [_obs("ab_ret_owner", "C01", 1, "person", ts, (105.0, 198.0))], []))
    for i in range(25):
        ts = 2000 + i * 1000
        owner_pt = (112.0, 198.0) if i < 12 else (105.2, 198.1)
        frames_ab_return.append(
            (
                "C01",
                ts,
                [_obs("ab_ret_owner", "C01", 1, "person", ts, owner_pt)],
                [_cand("blob_ret", (105.0, 198.0))],
            )
        )
    scenarios.append(
        _ScenarioSpec(
            name="ab_decoy_owner_returns_before_confirm",
            rule_type="ABANDONED_OBJECT",
            is_true_event=False,
            dual_cam=False,
            expected_alerts=0,
            frames=frames_ab_return,
        )
    )

    # 17. True event: Dual-cam C01+C02 abandoned bag with owner walking away >3m for 25s
    frames_ab_true: list[tuple[str, int, list[RuleObservation], list[dict[str, Any]]]] = []
    for i in range(10):
        ts = 1000 + i * 100
        frames_ab_true.append(("C01", ts, [_obs("ab_true_owner", "C01", 1, "person", ts, (105.0, 198.0))], []))
        frames_ab_true.append(("C02", ts, [_obs("ab_true_owner", "C02", 101, "person", ts, (105.1, 198.1))], []))
    for i in range(26):
        ts = 2000 + i * 1000
        frames_ab_true.append(
            ("C01", ts, [_obs("ab_true_owner", "C01", 1, "person", ts, (112.0, 198.0))], [])
        )
        frames_ab_true.append(
            ("C02", ts, [_obs("ab_true_owner", "C02", 101, "person", ts, (112.1, 198.1))], [])
        )
        frames_ab_true.append(
            ("C01", ts, [], [_cand("blob_true_c01", (105.0, 198.0))])
        )
        frames_ab_true.append(
            ("C02", ts, [], [_cand("blob_true_c02", (105.2, 198.1))])
        )
    scenarios.append(
        _ScenarioSpec(
            name="ab_true_dual_cam_abandoned_bag",
            rule_type="ABANDONED_OBJECT",
            is_true_event=True,
            dual_cam=True,
            expected_alerts=1,
            frames=frames_ab_true,
        )
    )

    return scenarios


def _make_textured_bg(height: int = 240, width: int = 320, seed: int = 20261209) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(95, 130, size=(height, width), dtype=np.uint8)
    # Subtle textured edges on asphalt so Sobel gradient tests ghost rejection cleanly.
    for x in range(20, width, 40):
        base[:, x : x + 2] = 155
    for y in range(20, height, 40):
        base[y : y + 2, :] = 150
    return np.stack([base, base, base], axis=-1)


def _run_dual_rate_mod_retention_1000f() -> dict[str, Any]:
    """Run 1,000-frame @ 30 FPS Dual-Rate vs Single-Rate MOD retention and ghost-hole test."""
    bg = _make_textured_bg()
    bag_box = (140, 100, 176, 130)  # 36x30 px = 1080 px^2
    bag_patch = np.full((30, 36, 3), 25, dtype=np.uint8)
    bag_patch[4:26, 4:32] = 225  # High-contrast textured suitcase

    dual = DualRateMODDetector(
        cam_id="C01",
        alpha_fast=0.05,
        alpha_slow=0.0005,
        alpha_slow_fg_leak=0.0001,
        diff_thresh=20.0,
        warmup_frames=30,
        min_area_px=120,
        max_area_px=25000,
        candidate_min_frames=5,
        track_suppress_iou=0.4,
    )
    single_bg: np.ndarray | None = None
    single_retention = 0
    dual_retention = 0

    for fr in range(1000):
        ts_ms = round(fr * 1000.0 / 30.0)
        frame = bg.copy()
        active_boxes: list[list[float]] | None = None
        if fr >= 60:
            x1, y1, x2, y2 = bag_box
            frame[y1:y2, x1:x2] = bag_patch
            if fr < 90:
                # Owner standing over the bag for 1 second (frames 60..89)
                active_boxes = [[135.0, 95.0, 180.0, 135.0]]

        cands = dual.update(frame, ts_ms, active_bboxes_xyxy=active_boxes)
        if fr >= 90 and cands:
            dual_retention += 1

        # Single-rate fast-EMA baseline (alpha=0.05) on same gray frames
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(
            np.float32
        )
        if single_bg is None:
            single_bg = gray.copy()
        elif fr < 30:
            single_bg = 0.9 * single_bg + 0.1 * gray
        else:
            fg = np.abs(gray - single_bg) > 20.0
            if fr >= 90:
                y1, y2 = bag_box[1], bag_box[3]
                x1, x2 = bag_box[0], bag_box[2]
                if int(np.count_nonzero(fg[y1:y2, x1:x2])) >= 120:
                    single_retention += 1
            single_bg = 0.95 * single_bg + 0.05 * gray

    # Ghost-hole rejection test: textured object baked into background, then removed at frame 60
    # revealing the underlying textured floor `bg`.
    ghost_bg = bg.copy()
    ghost_bg[bag_box[1] : bag_box[3], bag_box[0] : bag_box[2]] = bag_patch
    dual_ghost = DualRateMODDetector(
        cam_id="C01",
        alpha_fast=0.05,
        alpha_slow=0.0005,
        alpha_slow_fg_leak=0.0001,
        diff_thresh=20.0,
        warmup_frames=30,
        min_area_px=120,
        max_area_px=25000,
        candidate_min_frames=5,
    )
    naive_ghost_bg: np.ndarray | None = None
    morph_kernel = np.ones((3, 3), dtype=np.uint8)
    ghost_false_alarms = 0
    naive_ghost_frames = 0
    for fr in range(150):
        ts_ms = round(fr * 1000.0 / 30.0)
        frame = ghost_bg.copy() if fr < 60 else bg.copy()
        cands = dual_ghost.update(frame, ts_ms)
        if fr >= 60 and cands:
            ghost_false_alarms += 1

        # Naive slow-background subtraction WITHOUT ghost gradient suppression
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(
            np.float32
        )
        if naive_ghost_bg is None:
            naive_ghost_bg = gray.copy()
        elif fr < 30:
            naive_ghost_bg = 0.9 * naive_ghost_bg + 0.1 * gray
        else:
            fg_naive = np.abs(gray - naive_ghost_bg) > 20.0
            if fr >= 60 and np.any(fg_naive):
                closed_mask = cv2.morphologyEx(
                    fg_naive.astype(np.uint8) * 255, cv2.MORPH_CLOSE, morph_kernel
                )
                num_labels, _lbls, stats, _ = cv2.connectedComponentsWithStats(
                    closed_mask, connectivity=8
                )
                if any(
                    120.0 <= float(stats[idx, cv2.CC_STAT_AREA]) <= 25000.0
                    for idx in range(1, num_labels)
                ):
                    naive_ghost_frames += 1
            bg_mask = ~fg_naive
            naive_ghost_bg[bg_mask] = 0.9995 * naive_ghost_bg[bg_mask] + 0.0005 * gray[bg_mask]
            if np.any(fg_naive):
                naive_ghost_bg[fg_naive] = (
                    0.9999 * naive_ghost_bg[fg_naive] + 0.0001 * gray[fg_naive]
                )

    return {
        "total_frames": 1000,
        "fps": 30.0,
        "bag_static_frames": 910,
        "dual_rate_retention_frames": dual_retention,
        "single_rate_retention_frames": single_retention,
        "dual_rate_ghost_test_frames": 90,
        "dual_rate_ghost_false_alarms": ghost_false_alarms,
        "naive_ghost_false_alarm_frames": naive_ghost_frames,
    }


def _dict_to_candidate(raw: dict[str, Any]) -> Any:
    class _Cand:
        def __init__(self, d: dict[str, Any]) -> None:
            self.blob_id = d["blob_id"]
            self.bbox_xyxy = d["bbox_xyxy"]
            self.centroid_xy = d["centroid_xy"]
            self.foot_xy = d["foot_xy"]
            self.world_xy = d["world_xy"]
            self.coord_space = d["coord_space"]
            self.area_px = d["area_px"]

    return _Cand(raw)


def run_controlled_suite(
    rules_config: Path | str = _DEFAULT_RULES_CFG,
    *,
    include_mod_1000: bool = True,
) -> dict[str, Any]:
    """Run the 4-rule adversarial benchmark + optional 1,000-frame DualRateMOD retention test."""
    base_cfg = load_rule_config(rules_config)
    scenarios = _build_controlled_scenarios()

    per_scenario: list[dict[str, Any]] = []
    per_rule: dict[str, dict[str, Any]] = {
        rule: {
            "naive_fa_frames": 0,
            "naive_fa_episodes": 0,
            "engine_fa_frames": 0,
            "engine_fa_episodes": 0,
            "true_events": 0,
            "true_events_detected": 0,
        }
        for rule in ("ILLEGAL_PARKING", "INTRUSION", "LOITERING", "ABANDONED_OBJECT")
    }
    latencies_ms: list[float] = []

    total_naive_fa_frames = 0
    total_naive_fa_episodes = 0
    total_engine_fa_frames = 0
    total_engine_fa_episodes = 0
    true_events_total = 0
    true_events_detected = 0
    dual_cam_true_total = 0
    dual_cam_true_deduped = 0

    for sc in scenarios:
        engine = RuleEngine(base_cfg)
        prev_pts: dict[tuple[str, int, str], tuple[float, float]] = {}
        naive_frames = 0
        naive_ep_set: set[tuple[str, int | str, str]] = set()
        alerts: list[AlertRecord] = []

        for cam_id, ts_ms, obs_list, cands in sc.frames:
            rois = base_cfg.cameras.get(cam_id, [])
            naive_frames += _record_naive_hits(
                cam_id=cam_id,
                rois=rois,
                obs_list=obs_list,
                cands=cands,
                prev_pts=prev_pts,
                naive_episodes=naive_ep_set,
            )

            t0 = time.perf_counter()
            alerts.extend(engine.process_observations(cam_id, ts_ms, obs_list))
            if cands:
                alerts.extend(
                    engine.evaluate_abandoned_candidates(
                        cam_id, ts_ms, [_dict_to_candidate(c) for c in cands]
                    )
                )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        naive_episodes = len(naive_ep_set)
        matching_alerts = [a for a in alerts if a.rule_type == sc.rule_type]

        if sc.is_true_event:
            true_events_total += 1
            per_rule[sc.rule_type]["true_events"] += 1
            if len(matching_alerts) >= 1:
                true_events_detected += 1
                per_rule[sc.rule_type]["true_events_detected"] += 1
            if sc.dual_cam:
                dual_cam_true_total += 1
                if len(matching_alerts) == 1:
                    dual_cam_true_deduped += 1
            # On true dual-cam events, extra duplicate alerts count as episode FA
            extra_dup = max(0, len(matching_alerts) - sc.expected_alerts)
            engine_ep = extra_dup
            engine_fr = extra_dup
        else:
            engine_ep = len(matching_alerts)
            engine_fr = len(matching_alerts)
            total_naive_fa_frames += naive_frames
            total_naive_fa_episodes += naive_episodes
            total_engine_fa_frames += engine_fr
            total_engine_fa_episodes += engine_ep
            per_rule[sc.rule_type]["naive_fa_frames"] += naive_frames
            per_rule[sc.rule_type]["naive_fa_episodes"] += naive_episodes
            per_rule[sc.rule_type]["engine_fa_frames"] += engine_fr
            per_rule[sc.rule_type]["engine_fa_episodes"] += engine_ep

        per_scenario.append(
            {
                "name": sc.name,
                "rule_type": sc.rule_type,
                "is_true_event": sc.is_true_event,
                "dual_cam": sc.dual_cam,
                "naive_frames": naive_frames,
                "naive_episodes": naive_episodes,
                "expected_alerts": sc.expected_alerts,
                "actual_alerts": len(matching_alerts),
                "deduped": (len(matching_alerts) == 1) if (sc.is_true_event and sc.dual_cam) else None,
            }
        )

    mod_metrics: dict[str, Any]
    if include_mod_1000:
        mod_metrics = _run_dual_rate_mod_retention_1000f()
        total_naive_fa_frames += int(mod_metrics["naive_ghost_false_alarm_frames"])
        total_naive_fa_episodes += 1
        total_engine_fa_frames += int(mod_metrics["dual_rate_ghost_false_alarms"])
        total_engine_fa_episodes += 1 if mod_metrics["dual_rate_ghost_false_alarms"] > 0 else 0
        per_rule["ABANDONED_OBJECT"]["naive_fa_frames"] += int(
            mod_metrics["naive_ghost_false_alarm_frames"]
        )
        per_rule["ABANDONED_OBJECT"]["naive_fa_episodes"] += 1
        per_rule["ABANDONED_OBJECT"]["engine_fa_frames"] += int(
            mod_metrics["dual_rate_ghost_false_alarms"]
        )
        per_rule["ABANDONED_OBJECT"]["engine_fa_episodes"] += (
            1 if mod_metrics["dual_rate_ghost_false_alarms"] > 0 else 0
        )
        per_scenario.append(
            {
                "name": "ab_decoy_ghost_hole_150f_30fps",
                "rule_type": "ABANDONED_OBJECT",
                "is_true_event": False,
                "dual_cam": False,
                "naive_frames": int(mod_metrics["naive_ghost_false_alarm_frames"]),
                "naive_episodes": 1,
                "expected_alerts": 0,
                "actual_alerts": int(mod_metrics["dual_rate_ghost_false_alarms"]),
                "deduped": None,
            }
        )
    else:
        mod_metrics = {
            "total_frames": 0,
            "fps": 30.0,
            "bag_static_frames": 0,
            "dual_rate_retention_frames": 0,
            "single_rate_retention_frames": 0,
            "dual_rate_ghost_test_frames": 0,
            "dual_rate_ghost_false_alarms": 0,
            "naive_ghost_false_alarm_frames": 0,
        }

    for rule_stats in per_rule.values():
        rule_stats["episode_false_alarm_reduction_pct"] = round(
            compute_reduction_pct(rule_stats["naive_fa_episodes"], rule_stats["engine_fa_episodes"]),
            2,
        )
        rule_stats["frame_false_alarm_reduction_pct"] = round(
            compute_reduction_pct(rule_stats["naive_fa_frames"], rule_stats["engine_fa_frames"]),
            2,
        )

    ep_red = round(compute_reduction_pct(total_naive_fa_episodes, total_engine_fa_episodes), 2)
    fr_red = round(compute_reduction_pct(total_naive_fa_frames, total_engine_fa_frames), 2)
    recall = round(
        float(true_events_detected) / float(true_events_total) if true_events_total > 0 else 0.0,
        4,
    )
    dedup_rate = round(
        float(dual_cam_true_deduped) / float(dual_cam_true_total)
        if dual_cam_true_total > 0
        else 0.0,
        4,
    )

    return {
        "episode_false_alarm_reduction_pct": ep_red,
        "frame_false_alarm_reduction_pct": fr_red,
        "naive_fa_episodes": total_naive_fa_episodes,
        "engine_fa_episodes": total_engine_fa_episodes,
        "naive_fa_frames": total_naive_fa_frames,
        "engine_fa_frames": total_engine_fa_frames,
        "true_event_recall": recall,
        "true_events_detected": true_events_detected,
        "true_events_total": true_events_total,
        "cross_cam_dedup_rate": dedup_rate,
        "dual_cam_true_deduped": dual_cam_true_deduped,
        "dual_cam_true_total": dual_cam_true_total,
        "dual_rate_retention_frames": int(mod_metrics["dual_rate_retention_frames"]),
        "single_rate_retention_frames": int(mod_metrics["single_rate_retention_frames"]),
        "mod_1000f": mod_metrics,
        "per_rule": per_rule,
        "per_scenario": per_scenario,
        "rule_eval_latency_ms": _latency_stats(latencies_ms),
        "_raw_latencies_ms": latencies_ms,
    }


def run_town01_replay(
    *,
    seq_dir: Path | str = _DEFAULT_SEQ_DIR,
    rules_config: Path | str = _DEFAULT_RULES_CFG,
    det_cache_dir: Path | str = _DEFAULT_DET_CACHE_DIR,
    det_cache_key: str = _DEFAULT_DET_CACHE_KEY,
) -> dict[str, Any]:
    """Replay real Town01-O-day GT + cached YOLO11s dets + ImprovedSCTTracker through RuleEngine."""
    seq_path = Path(seq_dir)
    fps = read_seq_fps(seq_path, default_fps=10.0)
    topology = CameraTopology.from_yaml(seq_path / "topology.yaml")
    rule_cfg = load_rule_config(rules_config)

    # 1) Parse finite gt_mtmc.txt rows
    gt_path = seq_path / "gt_mtmc.txt"
    gt_rows_total = 0
    gt_nonfinite_filtered = 0
    gt_by_frame_cam: dict[int, dict[str, list[RuleObservation]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for raw_line in gt_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 10:
            continue
        gt_rows_total += 1
        cam_id = parts[0]
        try:
            gid = int(float(parts[1]))
            fr = int(float(parts[2]))
            x, y, w, h = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
            wx, wy = float(parts[7]), float(parts[8])
            cls_id = int(float(parts[9]))
        except ValueError:
            gt_nonfinite_filtered += 1
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h, wx, wy)) or w <= 0.0 or h <= 0.0:
            gt_nonfinite_filtered += 1
            continue
        ts_ms = round((fr - 1) * 1000.0 / fps)
        gt_by_frame_cam[fr][cam_id].append(
            RuleObservation(
                global_id=f"gt_{gid}",
                cam_id=cam_id,
                local_id=gid,
                cls_name=CANONICAL_ID_TO_NAME.get(cls_id, "car"),
                ts_ms=ts_ms,
                foot_xy=(x + 0.5 * w, y + h),
                world_xy=(wx, wy),
                coord_space="world",
                bbox_xywh=(x, y, w, h),
            )
        )

    gt_engine = RuleEngine(rule_cfg)
    gt_naive_frames = 0
    gt_naive_episodes: set[tuple[str, int | str, str]] = set()
    gt_alerts: list[AlertRecord] = []
    gt_prev_pts: dict[tuple[str, int, str], tuple[float, float]] = {}

    for fr in sorted(gt_by_frame_cam):
        ts_ms = round((fr - 1) * 1000.0 / fps)
        for cam_id in sorted(gt_by_frame_cam[fr]):
            obs_list = gt_by_frame_cam[fr][cam_id]
            rois = rule_cfg.cameras.get(cam_id, [])
            gt_naive_frames += _record_naive_hits(
                cam_id=cam_id,
                rois=rois,
                obs_list=obs_list,
                cands=(),
                prev_pts=gt_prev_pts,
                naive_episodes=gt_naive_episodes,
            )
            gt_alerts.extend(gt_engine.process_observations(cam_id, ts_ms, obs_list))

    # 2) Replay cached YOLO11s detections (det_063a048ee68f033f) + ImprovedSCTTracker
    cd = CachedDetector(cache_dir=det_cache_dir, cache_key=det_cache_key)
    cams = sorted(cam for cam in ("C01", "C02", "C03", "C04") if cd.exists(cam))
    dets_by_cam = {cam: cd.load_sequence(cam) for cam in cams}
    num_frames = min((len(dets_by_cam[c]) for c in cams), default=0)
    trackers = {
        cam: create_tracker({"type": "improved", "frame_rate": fps, "use_cmc": False}, fps=fps)
        for cam in cams
    }

    det_engine = RuleEngine(rule_cfg)
    det_latencies_ms: list[float] = []
    det_naive_frames = 0
    det_naive_episodes: set[tuple[str, int | str, str]] = set()
    det_prev_pts: dict[tuple[str, int, str], tuple[float, float]] = {}
    det_alerts: list[AlertRecord] = []
    total_observations = 0

    for idx in range(num_frames):
        fr = idx + 1
        ts_ms = round(idx * 1000.0 / fps)
        for cam_id in cams:
            tracks, closed = trackers[cam_id].update(dets_by_cam[cam_id][idx], frame_id=fr, ts_ms=ts_ms)
            rois = rule_cfg.cameras.get(cam_id, [])
            obs_list: list[RuleObservation] = []
            for trk in tracks:
                wpt = topology.project_foot_to_world(cam_id, trk.foot_xy)
                obs_list.append(
                    RuleObservation(
                        global_id=f"{cam_id}:{trk.local_id}",
                        cam_id=cam_id,
                        local_id=trk.local_id,
                        cls_name=trk.cls_name,
                        ts_ms=ts_ms,
                        foot_xy=trk.foot_xy,
                        world_xy=wpt,
                        coord_space="world" if wpt is not None else "pixel",
                        bbox_xywh=trk.bbox_xywh,
                        is_occluded=trk.is_occluded,
                    )
                )
            det_naive_frames += _record_naive_hits(
                cam_id=cam_id,
                rois=rois,
                obs_list=obs_list,
                cands=(),
                prev_pts=det_prev_pts,
                naive_episodes=det_naive_episodes,
            )

            total_observations += len(obs_list)
            t0 = time.perf_counter()
            emitted = det_engine.process_observations(cam_id, ts_ms, obs_list)
            det_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            det_alerts.extend(emitted)
            for cl in closed:
                det_engine.on_track_closed(cam_id, cl.local_id, ts_ms=cl.end_ts_ms)

    return {
        "seq_dir": _repo_rel_path(seq_path, _REPO_ROOT),
        "fps": fps,
        "cameras": cams,
        "frames_per_cam": num_frames,
        "gt_rows_total": gt_rows_total,
        "gt_rows_finite": gt_rows_total - gt_nonfinite_filtered,
        "gt_nonfinite_filtered": gt_nonfinite_filtered,
        "gt_replay": {
            "naive_frame_hits": gt_naive_frames,
            "naive_episodes": len(gt_naive_episodes),
            "rule_engine_alerts": len(gt_alerts),
            "alerts_by_rule": dict(Counter(a.rule_type for a in gt_alerts)),
            "episode_suppression_pct": round(
                compute_reduction_pct(len(gt_naive_episodes), len(gt_alerts)), 2
            ),
            "frame_suppression_pct": round(
                compute_reduction_pct(gt_naive_frames, len(gt_alerts)), 2
            ),
        },
        "cached_yolo11s_sct_replay": {
            "det_cache_key": det_cache_key,
            "total_track_observations": total_observations,
            "naive_frame_hits": det_naive_frames,
            "naive_episodes": len(det_naive_episodes),
            "rule_engine_alerts": len(det_alerts),
            "alerts_by_rule": dict(Counter(a.rule_type for a in det_alerts)),
            "episode_suppression_pct": round(
                compute_reduction_pct(len(det_naive_episodes), len(det_alerts)), 2
            ),
            "frame_suppression_pct": round(
                compute_reduction_pct(det_naive_frames, len(det_alerts)), 2
            ),
            "rule_eval_latency_ms": _latency_stats(det_latencies_ms),
        },
        "_raw_latencies_ms": det_latencies_ms,
    }


def run_benchmark(
    *,
    seq_dir: Path | str = _DEFAULT_SEQ_DIR,
    rules_config: Path | str = _DEFAULT_RULES_CFG,
    det_cache_dir: Path | str = _DEFAULT_DET_CACHE_DIR,
    det_cache_key: str = _DEFAULT_DET_CACHE_KEY,
    strict_gate: bool = False,
) -> dict[str, Any]:
    """Run full M5 benchmark (real Town01-O-day replay + controlled 4-rule + DualRateMOD suite)."""
    suite = run_controlled_suite(rules_config=rules_config, include_mod_1000=True)
    town01 = run_town01_replay(
        seq_dir=seq_dir,
        rules_config=rules_config,
        det_cache_dir=det_cache_dir,
        det_cache_key=det_cache_key,
    )

    combined_latencies = list(town01.pop("_raw_latencies_ms", [])) + list(
        suite.pop("_raw_latencies_ms", [])
    )
    overall_latency = _latency_stats(combined_latencies)

    gates = {
        "episode_false_alarm_reduction_pct_ge_70": suite["episode_false_alarm_reduction_pct"] >= 70.0,
        "frame_false_alarm_reduction_pct_ge_70": suite["frame_false_alarm_reduction_pct"] >= 70.0,
        "true_event_recall_ge_0_95": suite["true_event_recall"] >= 0.95,
        "cross_cam_dedup_rate_eq_1_0": suite["cross_cam_dedup_rate"] == 1.0,
        "dual_rate_retention_frames_ge_750": suite["dual_rate_retention_frames"] >= 750,
        "rule_eval_p95_ms_le_5_0": float(overall_latency["p95"]) <= 5.0,
    }

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "milestone": "M5",
        "git_sha": _get_git_sha(_REPO_ROOT),
        "rules_config": _repo_rel_path(rules_config, _REPO_ROOT),
        "episode_false_alarm_reduction_pct": suite["episode_false_alarm_reduction_pct"],
        "frame_false_alarm_reduction_pct": suite["frame_false_alarm_reduction_pct"],
        "true_event_recall": suite["true_event_recall"],
        "cross_cam_dedup_rate": suite["cross_cam_dedup_rate"],
        "dual_rate_retention_frames": suite["dual_rate_retention_frames"],
        "single_rate_retention_frames": suite["single_rate_retention_frames"],
        "rule_eval_latency_ms": overall_latency,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "controlled_suite": suite,
        "town01_o_day_replay": town01,
    }
    if strict_gate and not payload["all_gates_passed"]:
        failed = [k for k, v in gates.items() if not v]
        raise SystemExit(f"Strict M5 benchmark gate failed: {failed}")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M5 anti-false-alarm rule benchmark")
    parser.add_argument("--seq-dir", type=Path, default=_DEFAULT_SEQ_DIR)
    parser.add_argument("--rules-config", type=Path, default=_DEFAULT_RULES_CFG)
    parser.add_argument("--det-cache-dir", type=Path, default=_DEFAULT_DET_CACHE_DIR)
    parser.add_argument("--det-cache-key", type=str, default=_DEFAULT_DET_CACHE_KEY)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--strict-gate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        result = run_benchmark(
            seq_dir=args.seq_dir,
            rules_config=args.rules_config,
            det_cache_dir=args.det_cache_dir,
            det_cache_key=args.det_cache_key,
            strict_gate=False,
        )
    except Exception as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        raise

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "git_sha": result["git_sha"],
                "episode_false_alarm_reduction_pct": result["episode_false_alarm_reduction_pct"],
                "frame_false_alarm_reduction_pct": result["frame_false_alarm_reduction_pct"],
                "true_event_recall": result["true_event_recall"],
                "cross_cam_dedup_rate": result["cross_cam_dedup_rate"],
                "dual_rate_retention_frames": result["dual_rate_retention_frames"],
                "single_rate_retention_frames": result["single_rate_retention_frames"],
                "rule_eval_latency_ms": result["rule_eval_latency_ms"],
                "gates": result["gates"],
                "all_gates_passed": result["all_gates_passed"],
            },
            indent=2,
        )
    )
    if args.strict_gate and not result["all_gates_passed"]:
        failed = [k for k, v in result["gates"].items() if not v]
        raise SystemExit(f"Strict M5 benchmark gate failed: {failed}")


if __name__ == "__main__":
    main()
