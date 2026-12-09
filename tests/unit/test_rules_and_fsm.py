"""Unit tests for M5 2-tier anti-false-alarm FSM, 4 Smart City rules, and Town01 config."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from common.errors import AppError, ErrorCode
from common.schemas import AbandonedCandidateItem


@dataclass
class _DuckCandidate:
    """Duck-typed MOD candidate matching Task 3 DualRateCandidate attributes."""

    blob_id: str
    cam_id: str
    ts_ms: int
    bbox_xyxy: tuple[float, float, float, float]
    centroid_xy: tuple[float, float]
    foot_xy: tuple[float, float]
    area_px: float
    world_xy: tuple[float, float] | None = None
    coord_space: str = "world"


def _make_zone(
    zone_id: str,
    zone_type: str,
    vertices: list[tuple[float, float]],
    *,
    coord_space: str = "world",
    target_classes: list[str] | None = None,
    params: dict | None = None,
):
    from analytics.geometry import ZoneROI

    return ZoneROI(
        zone_id=zone_id,
        zone_type=zone_type,  # type: ignore[arg-type]
        coord_space=coord_space,  # type: ignore[arg-type]
        vertices=vertices,
        target_classes=target_classes,
        enabled=True,
        params=params or {},
    )


def test_analytics_rules_and_fsm_lazy_import_purity() -> None:
    """Importing analytics.state_machine and analytics.rules must not load cv2 or torch."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, analytics.state_machine, analytics.rules; "
                "assert 'cv2' not in sys.modules, 'cv2 loaded eagerly'; "
                "assert 'torch' not in sys.modules, 'torch loaded eagerly'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"


def test_persistence_gate_cross_cam_isolation_and_id_reuse() -> None:
    """5-frame flicker across two cameras must not combine; track close resets reused IDs."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import PersistenceTracker, RuleEngineConfig, RuleObservation

    # Direct PersistenceTracker check: 5 frames on C01 + 5 frames on C02 stay non-persistent
    tracker = PersistenceTracker(min_frames=10, min_ms=800)
    for i in range(5):
        assert tracker.update("C01", 1, i * 100) is False
        assert tracker.update("C02", 1, i * 100 + 50) is False
    # Out-of-order / duplicate timestamp must not inflate obs_count
    assert tracker.update("C01", 1, 400) is False
    assert tracker.update("C01", 1, 300) is False
    # Reaching 800 ms span passes persistence
    assert tracker.update("C01", 1, 800) is True

    # End-to-end RuleEngine check: 5 frames on C01 + 5 frames on C02 inside restricted_zone
    cfg = RuleEngineConfig(intrusion_confirm_sec=0.3, min_persist_frames=10, min_persist_ms=800)
    engine = RuleEngine(cfg)
    rz = _make_zone("rz_1", "restricted_zone", [(0, 0), (10, 0), (10, 10), (0, 10)])
    engine.set_camera_rois("C01", [rz])
    engine.set_camera_rois("C02", [rz])

    alerts = []
    for i in range(5):
        ts = i * 100
        alerts.extend(
            engine.process_observations(
                "C01",
                ts,
                [
                    RuleObservation(
                        global_id="G1",
                        cam_id="C01",
                        local_id=7,
                        cls_name="person",
                        ts_ms=ts,
                        world_xy=(5.0, 5.0),
                        coord_space="world",
                    )
                ],
            )
        )
        alerts.extend(
            engine.process_observations(
                "C02",
                ts + 50,
                [
                    RuleObservation(
                        global_id="G1",
                        cam_id="C02",
                        local_id=9,
                        cls_name="person",
                        ts_ms=ts + 50,
                        world_xy=(5.2, 5.1),
                        coord_space="world",
                    )
                ],
            )
        )
    assert alerts == []

    # Close track and reuse same (cam_id, local_id) with fresh global_id: must start from 0!
    engine.on_track_closed("C01", 7, "G1", 400)
    # Stale timestamp <= closed_ts (400) is ignored
    stale = engine.process_observations(
        "C01",
        400,
        [
            RuleObservation(
                global_id="G2",
                cam_id="C01",
                local_id=7,
                cls_name="person",
                ts_ms=400,
                world_xy=(5.0, 5.0),
                coord_space="world",
            )
        ],
    )
    assert stale == []
    # Reused tracklet starts from zero persistence/dwell (needs full 10 frames / 800 ms)
    for i in range(6):
        ts = 500 + i * 100
        res = engine.process_observations(
            "C01",
            ts,
            [
                RuleObservation(
                    global_id="G2",
                    cam_id="C01",
                    local_id=7,
                    cls_name="person",
                    ts_ms=ts,
                    world_xy=(5.0, 5.0),
                    coord_space="world",
                )
            ],
        )
        assert res == []


def test_hysteresis_entry_and_exit_flicker_resets_cleanly() -> None:
    """enter=2, exit=3 hysteresis ignores 1-frame flickers and exits after 3 outside frames."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=100,
        enter_hysteresis=2,
        exit_hysteresis=3,
        intrusion_confirm_sec=1.0,
        cooldown_sec=2.0,
    )
    engine = RuleEngine(cfg)
    rz = _make_zone("rz_hyst", "restricted_zone", [(0, 0), (10, 0), (10, 10), (0, 10)])
    engine.set_camera_rois("C01", [rz])

    def _obs(ts: int, x: float, y: float) -> list[RuleObservation]:
        return [
            RuleObservation(
                global_id="G_hyst",
                cam_id="C01",
                local_id=1,
                cls_name="person",
                ts_ms=ts,
                world_xy=(x, y),
                coord_space="world",
            )
        ]

    # Build persistence outside
    assert engine.process_observations("C01", 0, _obs(0, -5.0, 5.0)) == []
    assert engine.process_observations("C01", 100, _obs(100, -5.0, 5.0)) == []

    # 1-frame entry flicker -> outside -> must reset entry timer
    assert engine.process_observations("C01", 200, _obs(200, 5.0, 5.0)) == []
    assert engine.process_observations("C01", 300, _obs(300, -5.0, 5.0)) == []

    # Enter for real at t=400, 500
    assert engine.process_observations("C01", 400, _obs(400, 5.0, 5.0)) == []
    assert engine.process_observations("C01", 500, _obs(500, 5.0, 5.0)) == []
    # 1-frame exit flicker at t=900 must NOT reset PENDING
    assert engine.process_observations("C01", 900, _obs(900, -2.0, 5.0)) == []
    # Back inside at t=1400 -> confirms (1400 - 400 = 1000 ms >= 1000 ms)
    confirmed = engine.process_observations("C01", 1400, _obs(1400, 5.0, 5.0))
    assert len(confirmed) == 1
    assert confirmed[0].rule_type == "INTRUSION"

    # 3 consecutive outside frames trigger COOLDOWN, then cooldown expiry resolves
    assert engine.process_observations("C01", 1500, _obs(1500, -5.0, 5.0)) == []
    assert engine.process_observations("C01", 1600, _obs(1600, -5.0, 5.0)) == []
    assert engine.process_observations("C01", 1700, _obs(1700, -5.0, 5.0)) == []
    assert engine.consume_resolved_alerts() == []

    engine.tick_camera("C01", 3800)
    resolved = engine.consume_resolved_alerts()
    assert resolved == [confirmed[0].alert_id]


def test_illegal_parking_multicam_interleave_and_back_anchor() -> None:
    """Alternating C01/C02 observations with 2.0m offset confirm 1 alert at 30s back-anchored."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(parking_confirm_sec=30.0)
    engine = RuleEngine(cfg)
    np_zone = _make_zone("np_overlap", "no_parking", [(85, 190), (115, 190), (115, 220), (85, 220)])
    engine.set_camera_rois("C01", [np_zone])
    engine.set_camera_rois("C02", [np_zone])

    emitted = []
    # 10 Hz alternating C01 (at 95.0, 200.0) and C02 (at 97.0, 200.0 -> 2.0m offset!)
    for step in range(400):  # 0 .. 39.9s
        ts_c01 = step * 100
        ts_c02 = step * 100 + 50
        emitted.extend(
            engine.process_observations(
                "C01",
                ts_c01,
                [
                    RuleObservation(
                        global_id="G_car1",
                        cam_id="C01",
                        local_id=10,
                        cls_name="car",
                        ts_ms=ts_c01,
                        world_xy=(95.0, 200.0),
                        coord_space="world",
                    )
                ],
            )
        )
        emitted.extend(
            engine.process_observations(
                "C02",
                ts_c02,
                [
                    RuleObservation(
                        global_id="G_car1",
                        cam_id="C02",
                        local_id=20,
                        cls_name="car",
                        ts_ms=ts_c02,
                        world_xy=(97.0, 200.0),
                        coord_space="world",
                    )
                ],
            )
        )

    assert len(emitted) == 1
    alert = emitted[0]
    assert alert.rule_type == "ILLEGAL_PARKING"
    assert alert.global_id == "G_car1"
    assert alert.confirmed_ts_ms == 30_000
    assert alert.triggered_ts_ms == 0
    assert alert.dwell_sec == pytest.approx(30.0)
    assert alert.evidence_meta["zone_type"] == "no_parking"

    # If C02 leaves while C01 remains parked, global_condition stays True -> no duplicate fire
    engine.on_track_closed("C02", 20, "G_car1", 40_000)
    extra = engine.process_observations(
        "C01",
        40_100,
        [
            RuleObservation(
                global_id="G_car1",
                cam_id="C01",
                local_id=10,
                cls_name="car",
                ts_ms=40_100,
                world_xy=(95.0, 200.0),
                coord_space="world",
            )
        ],
    )
    assert extra == []


def test_illegal_parking_red_light_ambient_flow_and_no_self_suppression() -> None:
    """Red-light queue outside zone suppresses parking; parked cars inside zone do not self-suppress."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    np_zone = _make_zone("np_1", "no_parking", [(90, 210), (96, 210), (96, 240), (90, 240)])

    # Scenario A: 2 stopped cars < 0.5 m/s within 20m OUTSIDE zone + 3 fast cross-traffic cars at 3 m/s
    engine_jam = RuleEngine(RuleEngineConfig(parking_confirm_sec=30.0))
    engine_jam.set_camera_rois("C01", [np_zone])
    alerts_jam = []
    for step in range(360):
        ts = step * 100
        t_sec = ts / 1000.0
        obs = [
            # Subject inside zone
            RuleObservation("G_subj", "C01", 1, "car", ts, world_xy=(93.0, 220.0), coord_space="world"),
            # Two stopped neighbors outside zone (within 20m)
            RuleObservation("G_n1", "C01", 2, "car", ts, world_xy=(93.0, 200.0), coord_space="world"),
            RuleObservation("G_n2", "C01", 3, "car", ts, world_xy=(93.0, 205.0), coord_space="world"),
            # Three perpendicular cars moving at 3.0 m/s (raising median > 1.0 m/s!)
            RuleObservation("G_p1", "C01", 4, "car", ts, world_xy=(80.0 + 3.0 * t_sec, 195.0), coord_space="world"),
            RuleObservation("G_p2", "C01", 5, "car", ts, world_xy=(85.0 + 3.0 * t_sec, 197.0), coord_space="world"),
            RuleObservation("G_p3", "C01", 6, "car", ts, world_xy=(90.0 + 3.0 * t_sec, 199.0), coord_space="world"),
        ]
        alerts_jam.extend(engine_jam.process_observations("C01", ts, obs))
    assert alerts_jam == []

    # Scenario B: 2+ parked cars INSIDE no_parking on an otherwise empty street MUST NOT self-suppress
    engine_park = RuleEngine(RuleEngineConfig(parking_confirm_sec=30.0))
    engine_park.set_camera_rois("C01", [np_zone])
    alerts_park = []
    for step in range(320):
        ts = step * 100
        obs = [
            RuleObservation("G_park1", "C01", 11, "car", ts, world_xy=(92.0, 215.0), coord_space="world"),
            RuleObservation("G_park2", "C01", 12, "car", ts, world_xy=(94.0, 225.0), coord_space="world"),
            RuleObservation("G_park3", "C01", 13, "car", ts, world_xy=(93.0, 235.0), coord_space="world"),
        ]
        alerts_park.extend(engine_park.process_observations("C01", ts, obs))
    assert len(alerts_park) == 3
    assert {a.global_id for a in alerts_park} == {"G_park1", "G_park2", "G_park3"}


def test_illegal_parking_slow_crawl_caught_and_confirmed_survives_congestion() -> None:
    """0.15 m/s slow crawl resets via anchor drift; CONFIRMED car stays CONFIRMED during congestion."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    np_zone = _make_zone("np_long", "no_parking", [(0, 0), (100, 0), (100, 20), (0, 20)])

    # Slow crawl at 0.15 m/s (0.75m per 5s <= 0.8m window threshold, but > 2.0m anchor drift!)
    engine = RuleEngine(RuleEngineConfig(parking_confirm_sec=30.0))
    engine.set_camera_rois("C01", [np_zone])
    crawl_alerts = []
    for step in range(450):  # 45s
        ts = step * 100
        x = 5.0 + 0.15 * (ts / 1000.0)
        crawl_alerts.extend(
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_crawl", "C01", 1, "car", ts, world_xy=(x, 10.0), coord_space="world")],
            )
        )
    assert crawl_alerts == []

    # Confirmed car remains CONFIRMED across transient congestion without double-firing
    engine2 = RuleEngine(RuleEngineConfig(parking_confirm_sec=10.0, cooldown_sec=5.0))
    engine2.set_camera_rois("C01", [np_zone])
    alerts = []
    for step in range(110):  # 0..10.9s -> confirms at 10.0s
        ts = step * 100
        alerts.extend(
            engine2.process_observations(
                "C01",
                ts,
                [RuleObservation("G_stay", "C01", 1, "car", ts, world_xy=(50.0, 10.0), coord_space="world")],
            )
        )
    assert len(alerts) == 1

    # Transient congestion arrives for 10s (11.0s .. 21.0s) then clears (21.0s .. 35.0s)
    for step in range(110, 350):
        ts = step * 100
        obs = [RuleObservation("G_stay", "C01", 1, "car", ts, world_xy=(50.0, 10.0), coord_space="world")]
        if step < 210:
            obs.extend(
                [
                    RuleObservation("G_jam1", "C01", 2, "car", ts, world_xy=(50.0, -5.0), coord_space="world"),
                    RuleObservation("G_jam2", "C01", 3, "car", ts, world_xy=(55.0, -5.0), coord_space="world"),
                ]
            )
        assert engine2.process_observations("C01", ts, obs) == []
    assert engine2.consume_resolved_alerts() == []


def test_intrusion_restricted_zone_and_directed_virtual_fence() -> None:
    """Restricted zone >=1.5s fires; directed fence latches +1, cancels bounce & vertex-touch."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(intrusion_confirm_sec=1.5, min_persist_frames=5, min_persist_ms=400)
    engine = RuleEngine(cfg)
    # Fence from (0, 10) -> (20, 10): left side (y > 10) is "right_to_left" (+1), right side (y < 10)
    fence_rtl = _make_zone(
        "vf_rtl",
        "virtual_fence",
        [(0.0, 10.0), (20.0, 10.0)],
        params={"direction": "right_to_left"},
    )
    fence_any = _make_zone(
        "vf_any",
        "virtual_fence",
        [(0.0, 50.0), (20.0, 50.0)],
        params={"direction": "any"},
    )
    engine.set_camera_rois("C01", [fence_rtl, fence_any])

    # 1. Outward crossing (y=12 -> y=8) on right_to_left fence is ignored
    outward_alerts = []
    for i, y in enumerate([12.0, 11.5, 11.0, 10.5, 9.5, 8.0, 7.0] + [7.0] * 20):
        ts = i * 100
        outward_alerts.extend(
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_out", "C01", 1, "person", ts, world_xy=(10.0, y), coord_space="world")],
            )
        )
    assert outward_alerts == []

    # 2. Touching a fence vertex/segment without entering protected side never falsely confirms
    touch_alerts = []
    for i, y in enumerate([8.0, 8.5, 9.0, 9.5, 10.0, 10.0] + [10.0] * 20):
        ts = i * 100
        touch_alerts.extend(
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_touch", "C01", 2, "person", ts, world_xy=(10.0, y), coord_space="world")],
            )
        )
    assert touch_alerts == []

    # 3. Reverse bounce within 1.5s cancels latch (both directed and direction="any"!)
    bounce_alerts = []
    # Crosses at t=600 (y=9 -> y=11), stays inside to t=1500, bounces back y=9 at t=1600, stays outside
    ys_bounce = [8.0, 8.2, 8.5, 8.7, 9.0, 9.5, 11.0, 11.2, 11.3, 11.4, 9.0, 8.5, 8.5]
    for i, y in enumerate(ys_bounce):
        ts = i * 100
        bounce_alerts.extend(
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_bounce", "C01", 3, "person", ts, world_xy=(10.0, y), coord_space="world")],
            )
        )
    assert bounce_alerts == []

    # Also test direction="any" reverse bounce
    ys_any_bounce = [48.0, 48.2, 48.5, 49.0, 49.5, 51.0, 51.2, 51.3, 49.0, 48.5, 48.5]
    for i, y in enumerate(ys_any_bounce):
        ts = i * 100
        assert (
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_any_b", "C01", 4, "person", ts, world_xy=(10.0, y), coord_space="world")],
            )
            == []
        )

    # 4. Inward crossing (1-frame crossing event, bypassing enter_hysteresis=2) + 1.5s sustained inside -> confirms!
    inward_alerts = []
    # Persistent approach outside, single-step jump across at t=600 (9.0 -> 11.0), stay at 11.0..12.0 through t=2200
    ys_in = [8.0, 8.2, 8.5, 8.7, 9.0, 9.0, 11.0] + [11.5] * 17
    for i, y in enumerate(ys_in):
        ts = i * 100
        inward_alerts.extend(
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_in", "C01", 5, "person", ts, world_xy=(10.0, y), coord_space="world")],
            )
        )
    assert len(inward_alerts) == 1
    assert inward_alerts[0].rule_type == "INTRUSION"
    assert inward_alerts[0].zone_id == "vf_rtl"
    assert inward_alerts[0].triggered_ts_ms == 600
    assert inward_alerts[0].confirmed_ts_ms == 2100

    # 5. Restricted zone polygon containment >= 1.5s fires INTRUSION
    rz = _make_zone(
        "rz_poly",
        "restricted_zone",
        [(100.0, 100.0), (120.0, 100.0), (120.0, 120.0), (100.0, 120.0)],
    )
    engine.set_camera_rois("C02", [rz])
    rz_alerts = []
    for i in range(25):  # 0 .. 2.4s at 10 Hz
        ts = i * 100
        rz_alerts.extend(
            engine.process_observations(
                "C02",
                ts,
                [
                    RuleObservation(
                        "G_rz",
                        "C02",
                        1,
                        "person",
                        ts,
                        world_xy=(110.0, 110.0),
                        coord_space="world",
                    )
                ],
            )
        )
    assert len(rz_alerts) == 1
    assert rz_alerts[0].rule_type == "INTRUSION"
    assert rz_alerts[0].zone_id == "rz_poly"
    assert rz_alerts[0].confirmed_ts_ms - rz_alerts[0].triggered_ts_ms == 1500
    assert rz_alerts[0].dwell_sec == pytest.approx(1.5)


def test_loitering_gap_tolerant_no_double_count_and_skew_safe() -> None:
    """Inside 25s + outside 4.5s + inside 20s confirms at 45s inside; oscillation & >5s gap never trigger."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(loitering_confirm_sec=45.0, loitering_max_gap_sec=5.0)
    engine = RuleEngine(cfg)
    sz = _make_zone("sz_1", "sensitive_zone", [(0, 0), (10, 0), (10, 10), (0, 10)])
    engine.set_camera_rois("C01", [sz])

    def _p(gid: str, lid: int, ts: int, inside: bool) -> list[RuleObservation]:
        pt = (5.0, 5.0) if inside else (25.0, 25.0)
        return [RuleObservation(gid, "C01", lid, "person", ts, world_xy=pt, coord_space="world")]

    # Case 1: Inside 25s (0..25_000 in 1000ms steps), outside 4.5s (25_500..29_500), re-enter at 29_500
    # Re-entry frame has dt_ms=0! Then inside 20s (29_500..49_500) -> confirms at 49_500!
    alerts = []
    for ts in range(0, 25_001, 1000):
        alerts.extend(engine.process_observations("C01", ts, _p("G_loit", 1, ts, True)))
    # Out-of-order skew packet <= last_obs_ts_ms must be ignored
    assert engine.process_observations("C01", 24_000, _p("G_loit", 1, 24_000, True)) == []
    assert engine.process_observations("C01", 25_000, _p("G_loit", 1, 25_000, True)) == []

    # Outside for 4.5s (last_in_zone=25_000; re-enter at 29_500 -> gap 4_500 <= 5_000)
    for ts in [26_000, 27_000, 28_000, 29_000]:
        assert engine.process_observations("C01", ts, _p("G_loit", 1, ts, False)) == []

    # Re-enter at 29_500 (dt=0, cum still 25_000), then +20s -> 49_500
    for ts in range(29_500, 49_501, 1000):
        alerts.extend(engine.process_observations("C01", ts, _p("G_loit", 1, ts, True)))

    assert len(alerts) == 1
    assert alerts[0].rule_type == "LOITERING"
    assert alerts[0].confirmed_ts_ms == 49_500
    assert alerts[0].dwell_sec == pytest.approx(45.0)

    # Case 2: Oscillating 100ms in / 4.9s out for 10 cycles MUST NOT trigger (10 * 100ms = 1.0s << 45s)
    osc_alerts = []
    t = 0
    for _ in range(10):
        osc_alerts.extend(engine.process_observations("C01", t, _p("G_osc", 2, t, True)))
        osc_alerts.extend(engine.process_observations("C01", t + 100, _p("G_osc", 2, t + 100, True)))
        osc_alerts.extend(engine.process_observations("C01", t + 2500, _p("G_osc", 2, t + 2500, False)))
        t += 5000  # gap from t+100 to t+5000 is 4.9s <= 5.0s
    assert osc_alerts == []

    # Case 3: Un-observed > 5s gap resets dwell on next observation (even if inside!)
    gap_alerts = []
    for ts in range(0, 30_001, 1000):
        gap_alerts.extend(engine.process_observations("C01", ts, _p("G_gap", 3, ts, True)))
    # Jump straight to ts=36_000 (gap = 6_000 > 5_000, zero outside frames!) -> resets to 0 & clears stale trigger
    # Stay 35s more (36_000..71_000): cumulative is 35s < 45s -> NO alert yet; confirm at 81_000 with triggered_ts_ms == 36_000!
    for ts in range(36_000, 71_001, 1000):
        gap_alerts.extend(engine.process_observations("C01", ts, _p("G_gap", 3, ts, True)))
    assert gap_alerts == []
    for ts in range(72_000, 81_001, 1000):
        gap_alerts.extend(engine.process_observations("C01", ts, _p("G_gap", 3, ts, True)))
    assert len(gap_alerts) == 1
    assert gap_alerts[0].triggered_ts_ms == 36_000
    assert gap_alerts[0].confirmed_ts_ms == 81_000


def test_abandoned_object_world_vs_pixel_owner_and_cross_cam_dedup() -> None:
    """World separation uses 3.0m (not 2.5*50px), requires prior owner, cancels on return, dedups cross-cam."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(
        abandoned_confirm_sec=20.0,
        abandoned_min_separation_m=3.0,
        abandoned_owner_attach_dist_m=2.5,
        abandoned_owner_history_window_sec=10.0,
        abandoned_require_prior_owner=True,
    )
    engine = RuleEngine(cfg)
    az = _make_zone("az_1", "abandon_zone", [(90, 190), (115, 190), (115, 215), (90, 215)])
    engine.set_camera_rois("C01", [az])
    engine.set_camera_rois("C02", [az])

    # 1. Candidate with NO prior owner -> ignored (stays IDLE)
    orphan_cand = AbandonedCandidateItem(
        blob_id="orphan",
        bbox_xyxy=[100.0, 100.0, 150.0, 150.0],  # 50px wide!
        centroid_xy=[125.0, 125.0],
        foot_xy=[125.0, 150.0],
        world_xy=[100.0, 200.0],
        coord_space="world",
        area_px=2500.0,
    )
    for ts in range(0, 25_001, 1000):
        assert engine.evaluate_abandoned_candidates("C01", ts, [orphan_cand]) == []

    # 2. Owner drops bag at (100.0, 200.0) at t=5000, separates 3.5m (> 3.0m, well under 2.5*50=125!)
    #    at t=6000; bag candidate appears on BOTH C01 and C02 (1.5m apart!) -> confirms 1 deduped alert at t=26000!
    engine.process_observations(
        "C01",
        5000,
        [RuleObservation("G_owner", "C01", 1, "person", 5000, world_xy=(100.5, 200.0), foot_xy=(125.0, 150.0), coord_space="world")],
    )
    engine.process_observations(
        "C01",
        6000,
        [RuleObservation("G_owner", "C01", 1, "person", 6000, world_xy=(103.5, 200.0), foot_xy=(300.0, 150.0), coord_space="world")],
    )

    cand_c01 = _DuckCandidate(
        blob_id="bag_c01",
        cam_id="C01",
        ts_ms=6000,
        bbox_xyxy=(100.0, 100.0, 150.0, 150.0),
        centroid_xy=(125.0, 125.0),
        foot_xy=(125.0, 150.0),
        area_px=2500.0,
        world_xy=(100.0, 200.0),
        coord_space="world",
    )
    cand_c02 = AbandonedCandidateItem(
        blob_id="bag_c02",
        bbox_xyxy=[200.0, 200.0, 240.0, 240.0],
        centroid_xy=[220.0, 220.0],
        foot_xy=[220.0, 240.0],
        world_xy=[101.2, 200.9],  # 1.5m away from (100.0, 200.0) <= 2.5m
        coord_space="world",
        area_px=1600.0,
    )

    ab_alerts = []
    for ts in range(6000, 27_001, 1000):
        # Owner stays away at 104.0, 200.0
        engine.process_observations(
            "C01",
            ts,
            [RuleObservation("G_owner", "C01", 1, "person", ts, world_xy=(104.0, 200.0), foot_xy=(320.0, 150.0), coord_space="world")],
        )
        ab_alerts.extend(engine.evaluate_abandoned_candidates("C01", ts, [cand_c01]))
        ab_alerts.extend(engine.evaluate_abandoned_candidates("C02", ts + 50, [cand_c02]))

    assert len(ab_alerts) == 1
    assert ab_alerts[0].rule_type == "ABANDONED_OBJECT"
    assert ab_alerts[0].evidence_meta["owner_global_id"] == "G_owner"
    assert ab_alerts[0].confirmed_ts_ms == 26_000

    # 3. Returning owner cancels timer before confirm_sec
    engine.process_observations(
        "C01",
        50_000,
        [RuleObservation("G_ret_owner", "C01", 2, "person", 50_000, world_xy=(110.0, 200.0), coord_space="world")],
    )
    ret_cand = _DuckCandidate(
        blob_id="bag_ret",
        cam_id="C01",
        ts_ms=51_000,
        bbox_xyxy=(10.0, 10.0, 40.0, 40.0),
        centroid_xy=(25.0, 25.0),
        foot_xy=(25.0, 40.0),
        area_px=900.0,
        world_xy=(110.0, 200.0),
        coord_space="world",
    )
    ret_alerts = []
    for ts in range(51_000, 75_001, 1000):
        # Owner separates until ts=65_000, then returns within <= 3.0m at ts=65_000!
        ox = 114.0 if ts < 65_000 else 111.5
        engine.process_observations(
            "C01",
            ts,
            [RuleObservation("G_ret_owner", "C01", 2, "person", ts, world_xy=(ox, 200.0), coord_space="world")],
        )
        ret_alerts.extend(engine.evaluate_abandoned_candidates("C01", ts, [ret_cand]))
    assert ret_alerts == []


def test_rebind_aliases_storm_mute_and_yaml_config_loader() -> None:
    """rebind_global_id forwards stale IDs without duplicates; storm triggers CV_RULE_001; Town01 YAML loads."""
    from analytics.rules import RuleEngine, load_rule_config
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    muted_cams: list[str] = []
    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=100,
        enter_hysteresis=1,
        exit_hysteresis=2,
        intrusion_confirm_sec=0.5,
        cooldown_sec=1.0,
        max_alerts_per_min_per_cam=3,
        auto_mute_cooldown_sec=30.0,
    )
    engine = RuleEngine(cfg, on_storm_muted=muted_cams.append)
    rz = _make_zone("rz_storm", "restricted_zone", [(0, 0), (50, 0), (50, 50), (0, 50)])
    engine.set_camera_rois("C01", [rz])

    # Rebind test: G_temp -> G_final mid-PENDING, then stale obs with G_temp must NOT duplicate
    alerts_rebind = []
    for ts in [0, 100, 200, 300]:
        alerts_rebind.extend(
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_temp", "C01", 1, "person", ts, world_xy=(5.0, 5.0), coord_space="world")],
            )
        )
    engine.rebind_global_id("G_temp", "G_final")
    # Stale G_temp observation arrives at t=500 -> confirms once as G_final; follow-up G_final at t=600 -> 0 extra!
    alerts_rebind.extend(
        engine.process_observations(
            "C01",
            500,
            [RuleObservation("G_temp", "C01", 1, "person", 500, world_xy=(5.0, 5.0), coord_space="world")],
        )
    )
    alerts_rebind.extend(
        engine.process_observations(
            "C01",
            600,
            [RuleObservation("G_final", "C01", 1, "person", 600, world_xy=(5.0, 5.0), coord_space="world")],
        )
    )
    assert len(alerts_rebind) == 1
    assert alerts_rebind[0].global_id == "G_final"

    # Storm protection: already 1 alert emitted on C01; emit 2 more (reaches max=3) -> mutes C01 & suppresses 4th+
    for idx in range(2, 6):
        gid = f"G_storm_{idx}"
        for ts in [1000, 1100, 1600]:
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation(gid, "C01", idx, "person", ts, world_xy=(10.0, 10.0), coord_space="world")],
            )
    assert muted_cams == ["C01"]
    assert engine.is_camera_muted("C01", 1700) is True
    assert engine.is_camera_muted("C01", 32_000) is False

    # Town01 YAML config loader check
    yaml_path = Path("configs/rules/synthehicle_town01_rules.yaml")
    loaded_cfg = load_rule_config(yaml_path)
    yaml_engine = RuleEngine(loaded_cfg)
    all_rois = yaml_engine.get_all_rois()
    assert set(all_rois.keys()) >= {"C01", "C02", "C03", "C04"}
    zone_types = {roi.zone_type for rois in all_rois.values() for roi in rois}
    assert {"no_parking", "restricted_zone", "virtual_fence", "sensitive_zone", "abandon_zone"} <= zone_types
    for rois in all_rois.values():
        for roi in rois:
            for vx, vy in roi.vertices:
                assert -9.0 <= vx <= 175.0
                assert 101.0 <= vy <= 285.0

    # Invalid geometry in duplicate zone_id raises AppError(CV_RULE_002)
    with pytest.raises(AppError) as exc_info:
        yaml_engine.set_camera_rois("C01", [rz, rz])
    assert exc_info.value.code == ErrorCode.CV_RULE_002


def test_abandoned_object_pixel_mode_and_storm_callback_lock_release() -> None:
    """Pixel-mode AbandonedObject scales D_sep by 2.5*max(w,h) px; on_storm_muted runs unlocked."""
    import threading

    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    # Pixel-mode D_sep = max(60, 2.5 * 50) = 125 px
    cfg = RuleEngineConfig(abandoned_confirm_sec=5.0)
    engine = RuleEngine(cfg)
    az_px = _make_zone(
        "az_px",
        "abandon_zone",
        [(0.0, 0.0), (500.0, 0.0), (500.0, 500.0), (0.0, 500.0)],
        coord_space="pixel",
    )
    engine.set_camera_rois("C01", [az_px])
    engine.process_observations(
        "C01",
        0,
        [RuleObservation("G_px", "C01", 1, "person", 0, foot_xy=(125.0, 150.0), coord_space="pixel")],
    )
    cand_px = AbandonedCandidateItem(
        blob_id="bag_px",
        bbox_xyxy=[100.0, 100.0, 150.0, 150.0],  # 50x50 px -> D_sep = 125 px
        centroid_xy=[125.0, 125.0],
        foot_xy=[125.0, 150.0],
        coord_space="pixel",
        area_px=2500.0,
    )
    # Owner stays 100px away (<= 125px) -> must NOT confirm!
    for ts in range(1000, 8001, 1000):
        engine.process_observations(
            "C01",
            ts,
            [RuleObservation("G_px", "C01", 1, "person", ts, foot_xy=(225.0, 150.0), coord_space="pixel")],
        )
        assert engine.evaluate_abandoned_candidates("C01", ts, [cand_px]) == []

    # Owner moves 140px away (> 125px) at ts=9000 -> confirms at ts=14_000!
    px_alerts = []
    for ts in range(9000, 14_001, 1000):
        engine.process_observations(
            "C01",
            ts,
            [RuleObservation("G_px", "C01", 1, "person", ts, foot_xy=(265.0, 150.0), coord_space="pixel")],
        )
        px_alerts.extend(engine.evaluate_abandoned_candidates("C01", ts, [cand_px]))
    assert len(px_alerts) == 1
    assert px_alerts[0].evidence_meta["owner_global_id"] == "G_px"

    # Verify on_storm_muted is called AFTER releasing RuleEngine._lock (another thread can acquire it)
    lock_free_in_callback: list[bool] = []
    storm_engine_holder: list[RuleEngine] = []

    def _on_muted(_cam_id: str) -> None:
        acquired_in_worker: list[bool] = []

        def _probe() -> None:
            acquired_in_worker.append(storm_engine_holder[0]._lock.acquire(timeout=0.5))
            if acquired_in_worker[0]:
                storm_engine_holder[0]._lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=1.0)
        lock_free_in_callback.append(bool(acquired_in_worker and acquired_in_worker[0]))

    storm_engine = RuleEngine(
        RuleEngineConfig(
            min_persist_frames=1,
            min_persist_ms=0,
            enter_hysteresis=1,
            intrusion_confirm_sec=0.0,
            max_alerts_per_min_per_cam=1,
        ),
        on_storm_muted=_on_muted,
    )
    storm_engine_holder.append(storm_engine)
    storm_engine.set_camera_rois(
        "C01", [_make_zone("rz_s", "restricted_zone", [(0, 0), (10, 0), (10, 10), (0, 10)])]
    )
    emitted = storm_engine.process_observations(
        "C01",
        100,
        [RuleObservation("G_s1", "C01", 1, "person", 100, world_xy=(5.0, 5.0), coord_space="world")],
    )
    assert len(emitted) == 1
    assert lock_free_in_callback == [True]


def test_abandoned_object_cross_cam_owner_return_only_on_c01_cancels() -> None:
    """World AbandonedObject seen on C01+C02 must cancel when owner returns <3m on C01 only."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(
        abandoned_confirm_sec=20.0,
        abandoned_min_separation_m=3.0,
        abandoned_owner_attach_dist_m=2.5,
        abandoned_owner_history_window_sec=10.0,
        abandoned_require_prior_owner=True,
    )
    engine = RuleEngine(cfg)
    az = _make_zone("az_shared", "abandon_zone", [(90, 190), (115, 190), (115, 215), (90, 215)])
    engine.set_camera_rois("C01", [az])
    engine.set_camera_rois("C02", [az])

    # Owner drops bag on C01 at t=5000, separates >3.0m at t=6000
    engine.process_observations(
        "C01",
        5000,
        [RuleObservation("G_owner", "C01", 1, "person", 5000, world_xy=(100.0, 200.0), coord_space="world")],
    )
    engine.process_observations(
        "C01",
        6000,
        [RuleObservation("G_owner", "C01", 1, "person", 6000, world_xy=(104.0, 200.0), coord_space="world")],
    )

    cand_c01 = _DuckCandidate(
        blob_id="bag1",
        cam_id="C01",
        ts_ms=6000,
        bbox_xyxy=(100.0, 100.0, 140.0, 140.0),
        centroid_xy=(120.0, 120.0),
        foot_xy=(120.0, 140.0),
        area_px=1600.0,
        world_xy=(100.0, 200.0),
        coord_space="world",
    )
    cand_c02 = _DuckCandidate(
        blob_id="bag2",
        cam_id="C02",
        ts_ms=6050,
        bbox_xyxy=(200.0, 200.0, 240.0, 240.0),
        centroid_xy=(220.0, 220.0),
        foot_xy=(220.0, 240.0),
        area_px=1600.0,
        world_xy=(101.0, 200.5),  # 1.12m away -> joins C01's shared FSM
        coord_space="world",
    )

    alerts = []
    # t=6s..18s owner is away; at t=19s..30s owner returns within <3.0m ONLY on C01!
    for ts in range(6000, 31_000, 1000):
        ox = 104.0 if ts < 19_000 else 101.5
        engine.process_observations(
            "C01",
            ts,
            [RuleObservation("G_owner", "C01", 1, "person", ts, world_xy=(ox, 200.0), coord_space="world")],
        )
        alerts.extend(engine.evaluate_abandoned_candidates("C01", ts, [cand_c01]))
        alerts.extend(engine.evaluate_abandoned_candidates("C02", ts + 50, [cand_c02]))

    assert alerts == []


def test_illegal_parking_congestion_clears_stale_pending_anchor() -> None:
    """Congestion clearing at t=46s must not immediately confirm using stale t=5s anchor."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(parking_confirm_sec=30.0)
    engine = RuleEngine(cfg)
    np_zone = _make_zone("np_reg", "no_parking", [(90, 210), (96, 210), (96, 240), (90, 240)])
    engine.set_camera_rois("C01", [np_zone])

    # t=0..9.9s: solo car enters PENDING (stationary since t=0, enters PENDING at t=4.1s)
    for step in range(100):
        ts = step * 100
        assert (
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_car", "C01", 1, "car", ts, world_xy=(93.0, 220.0), coord_space="world")],
            )
            == []
        )

    # t=10s..45s: red-light congestion suppresses parking
    for step in range(100, 451):
        ts = step * 100
        obs = [
            RuleObservation("G_car", "C01", 1, "car", ts, world_xy=(93.0, 220.0), coord_space="world"),
            RuleObservation("G_n1", "C01", 2, "car", ts, world_xy=(93.0, 200.0), coord_space="world"),
            RuleObservation("G_n2", "C01", 3, "car", ts, world_xy=(93.0, 205.0), coord_space="world"),
        ]
        assert engine.process_observations("C01", ts, obs) == []

    # t=46s..55s: congestion clears; car MUST NOT immediately confirm at t=46s!
    early_alerts = []
    for step in range(460, 560):
        ts = step * 100
        early_alerts.extend(
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_car", "C01", 1, "car", ts, world_xy=(93.0, 220.0), coord_space="world")],
            )
        )
    assert early_alerts == []


def test_virtual_fence_boundary_touch_and_same_side_retreat_never_latches() -> None:
    """Touching fence line y=10 and retreating back to the SAME side must not trigger INTRUSION."""
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(intrusion_confirm_sec=1.0, min_persist_frames=3, min_persist_ms=200)
    engine = RuleEngine(cfg)
    fence_any = _make_zone("vf_any_b", "virtual_fence", [(0.0, 10.0), (20.0, 10.0)], params={"direction": "any"})
    fence_dir = _make_zone(
        "vf_dir_b",
        "virtual_fence",
        [(0.0, 30.0), (20.0, 30.0)],
        params={"direction": "right_to_left"},
    )
    engine.set_camera_rois("C01", [fence_any, fence_dir])

    # Outside side (y=8) -> touches fence (y=10) -> retreats to SAME outside side (y=8) under direction="any"
    ys_outside_retreat = [8.0, 8.5, 9.0, 10.0, 8.0] + [8.0] * 15
    for i, y in enumerate(ys_outside_retreat):
        ts = i * 100
        assert (
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_b1", "C01", 1, "person", ts, world_xy=(10.0, y), coord_space="world")],
            )
            == []
        )

    # Protected side (y=32) -> touches fence (y=30) -> retreats to SAME protected side (y=32) under right_to_left
    ys_inside_retreat = [32.0, 31.5, 31.0, 30.0, 32.0] + [32.0] * 15
    for i, y in enumerate(ys_inside_retreat):
        ts = i * 100
        assert (
            engine.process_observations(
                "C01",
                ts,
                [RuleObservation("G_b2", "C01", 2, "person", ts, world_xy=(10.0, y), coord_space="world")],
            )
            == []
        )


def test_set_camera_rois_clears_modified_disabled_and_orphan_confirmed_fsms() -> None:
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(
        min_persist_frames=2,
        min_persist_ms=100,
        enter_hysteresis=1,
        exit_hysteresis=2,
        intrusion_confirm_sec=0.5,
    )
    engine = RuleEngine(cfg)
    rz = _make_zone("rz_mod", "restricted_zone", [(0, 0), (10, 0), (10, 10), (0, 10)])
    engine.set_camera_rois("C01", [rz])

    # Build PENDING state then modify geometry -> stale PENDING cleared
    for ts in (0, 100, 300):
        assert engine.process_observations(
            "C01", ts, [RuleObservation("G1", "C01", 1, "person", ts, world_xy=(5.0, 5.0), coord_space="world")]
        ) == []
    assert len(engine._fsms) == 1
    rz_shifted = _make_zone("rz_mod", "restricted_zone", [(50, 50), (60, 50), (60, 60), (50, 60)])
    engine.set_camera_rois("C01", [rz_shifted])
    assert engine._fsms == {}
    assert engine._intrusion_poly_states == {}

    # Trigger CONFIRMED on rz_mod, then remove rz_mod -> orphan CONFIRMED FSM pruned & alert resolved
    emitted = []
    for ts in (400, 500, 1100):
        emitted.extend(
            engine.process_observations(
                "C01", ts, [RuleObservation("G1", "C01", 1, "person", ts, world_xy=(55.0, 55.0), coord_space="world")]
            )
        )
    assert len(emitted) == 1
    engine.set_camera_rois("C01", [])
    assert engine._fsms == {}
    assert engine.consume_resolved_alerts() == [emitted[0].alert_id]


def test_rule_engine_ttl_pruning_and_tick_camera_none() -> None:
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    muted: list[str] = []
    cfg = RuleEngineConfig(
        min_persist_frames=1,
        min_persist_ms=0,
        enter_hysteresis=1,
        abandoned_require_prior_owner=False,
        abandoned_confirm_sec=100.0,
        abandoned_candidate_stale_ms=5000,
    )
    engine = RuleEngine(cfg)
    engine.set_on_storm_muted(muted.append)
    az = _make_zone("az_prune", "abandon_zone", [(0, 0), (20, 0), (20, 20), (0, 20)])
    engine.set_camera_rois("C01", [az])

    engine.process_observations(
        "C01", 1000, [RuleObservation("G_own", "C01", 1, "person", 1000, world_xy=(5.0, 5.0), coord_space="world")]
    )
    engine.on_track_closed("C01", 1, "G_own", 1000)
    engine.process_observations(
        "C01", 1100, [RuleObservation("G_own2", "C01", 2, "person", 1100, world_xy=(5.0, 5.0), coord_space="world")]
    )
    engine.evaluate_abandoned_candidates(
        "C01",
        1100,
        [
            AbandonedCandidateItem(
                blob_id="b_stale",
                bbox_xyxy=[0.0, 0.0, 10.0, 10.0],
                centroid_xy=[5.0, 5.0],
                foot_xy=[5.0, 10.0],
                world_xy=[5.0, 5.0],
                coord_space="world",
                area_px=100.0,
            )
        ],
    )
    assert ("C01", 1) in engine._closed_ts
    assert "G_own2" in engine._latest_owner_state.get("C01", {})
    assert ("C01", "blob:b_stale", "az_prune") in engine._abandoned_states

    # Advance camera well past TTLs
    ret = engine.tick_camera("C01", 1_000_000)
    assert ret is None
    assert ("C01", 1) not in engine._closed_ts
    assert "G_own2" not in engine._latest_owner_state.get("C01", {})
    assert ("C01", "blob:b_stale", "az_prune") not in engine._abandoned_states


def test_abandoned_object_no_premature_pin_and_same_cam_zone_isolation() -> None:
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(
        abandoned_confirm_sec=5.0,
        abandoned_min_separation_m=3.0,
        abandoned_owner_attach_dist_m=2.5,
        abandoned_cross_cam_dedup_radius_m=3.0,
    )
    engine = RuleEngine(cfg)
    az = _make_zone("az_s", "abandon_zone", [(90, 190), (115, 190), (115, 215), (90, 215)])
    engine.set_camera_rois("C01", [az])
    engine.set_camera_rois("C02", [az])

    # Owner near bag on C01 at t=1000; C01 evaluates candidate while owner is still near (owner_near=True)
    engine.process_observations(
        "C01", 1000, [RuleObservation("G_o", "C01", 1, "person", 1000, world_xy=(100.0, 200.0), coord_space="world")]
    )
    cand1 = _DuckCandidate("b1", "C01", 1000, (0, 0, 10, 10), (5, 5), (5, 10), 100, (100.0, 200.0), "world")
    cand2 = _DuckCandidate("b2", "C02", 2000, (0, 0, 10, 10), (5, 5), (5, 10), 100, (100.5, 200.5), "world")
    assert engine.evaluate_abandoned_candidates("C01", 1000, [cand1]) == []

    # Owner walks away at t=2000..8000; C02 evaluates first -> must merge cleanly with C01 (1 alert total)
    alerts = []
    for ts in range(2000, 9000, 1000):
        engine.process_observations(
            "C01", ts, [RuleObservation("G_o", "C01", 1, "person", ts, world_xy=(106.0, 200.0), coord_space="world")]
        )
        alerts.extend(engine.evaluate_abandoned_candidates("C02", ts, [cand2]))
        alerts.extend(engine.evaluate_abandoned_candidates("C01", ts, [cand1]))
    assert len(alerts) == 1

    # Same-camera zone isolation: two abandon_zones on C03 within 1m must NOT cross-merge
    engine2 = RuleEngine(RuleEngineConfig(abandoned_confirm_sec=2.0, abandoned_require_prior_owner=False))
    az_a = _make_zone("az_a", "abandon_zone", [(0, 0), (10, 0), (10, 10), (0, 10)])
    az_b = _make_zone("az_b", "abandon_zone", [(0, 0), (10, 0), (10, 10), (0, 10)])
    engine2.set_camera_rois("C03", [az_a, az_b])
    ca = _DuckCandidate("ba", "C03", 1000, (0, 0, 10, 10), (5, 5), (5, 10), 100, (5.0, 5.0), "world")
    cb = _DuckCandidate("bb", "C03", 1000, (0, 0, 10, 10), (5, 5), (5, 10), 100, (5.5, 5.0), "world")
    ab2 = []
    for ts in (1000, 2000, 3500):
        ab2.extend(engine2.evaluate_abandoned_candidates("C03", ts, [ca, cb]))
    assert {a.zone_id for a in ab2} == {"az_a", "az_b"}


def test_fsm_merge_from_preserves_superseded_alert_ids_to_resolved() -> None:
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(
        min_persist_frames=1,
        min_persist_ms=0,
        enter_hysteresis=1,
        exit_hysteresis=1,
        intrusion_confirm_sec=0.5,
        cooldown_sec=1.0,
    )
    engine = RuleEngine(cfg)
    rz = _make_zone("rz_merge", "restricted_zone", [(0, 0), (20, 0), (20, 20), (0, 20)])
    engine.set_camera_rois("C01", [rz])
    engine.set_camera_rois("C02", [rz])

    a1 = []
    a2 = []
    for ts in (1000, 1600):
        a1.extend(
            engine.process_observations(
                "C01", ts, [RuleObservation("G_old", "C01", 1, "person", ts, world_xy=(5.0, 5.0), coord_space="world")]
            )
        )
        a2.extend(
            engine.process_observations(
                "C02", ts, [RuleObservation("G_new", "C02", 2, "person", ts, world_xy=(5.5, 5.5), coord_space="world")]
            )
        )
    assert len(a1) == 1 and len(a2) == 1

    engine.rebind_global_id("G_old", "G_new", ts_ms=1700)
    engine.on_track_closed("C01", 1, "G_old", 1800)
    engine.on_track_closed("C02", 2, "G_new", 1800)
    engine.tick_camera("C02", 3000)

    resolved = set(engine.consume_resolved_alerts())
    assert resolved == {a1[0].alert_id, a2[0].alert_id}


def test_illegal_parking_long_parked_neighbors_slow_creep_006_and_confirmed_hysteresis() -> None:
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    np_zone = _make_zone("np_t", "no_parking", [(90, 210), (96, 210), (96, 260), (90, 260)])

    # 1. Two neighbors statically parked outside zone for > 60s (0..70s) do NOT blind the zone at 70..105s
    eng_park = RuleEngine(RuleEngineConfig(parking_confirm_sec=30.0))
    eng_park.set_camera_rois("C01", [np_zone])
    for step in range(700):
        ts = step * 100
        eng_park.process_observations(
            "C01",
            ts,
            [
                RuleObservation("G_bay1", "C01", 2, "car", ts, world_xy=(85.0, 220.0), coord_space="world"),
                RuleObservation("G_bay2", "C01", 3, "car", ts, world_xy=(85.0, 225.0), coord_space="world"),
            ],
        )
    alerts_park = []
    for step in range(700, 1050):
        ts = step * 100
        alerts_park.extend(
            eng_park.process_observations(
                "C01",
                ts,
                [
                    RuleObservation("G_violator", "C01", 1, "car", ts, world_xy=(93.0, 220.0), coord_space="world"),
                    RuleObservation("G_bay1", "C01", 2, "car", ts, world_xy=(85.0, 220.0), coord_space="world"),
                    RuleObservation("G_bay2", "C01", 3, "car", ts, world_xy=(85.0, 225.0), coord_space="world"),
                ],
            )
        )
    assert len(alerts_park) == 1

    # 2. Slow creep at 0.06 m/s (0.3m in 5s, 1.8m in 30s) must NEVER confirm over 45s
    eng_creep = RuleEngine(RuleEngineConfig(parking_confirm_sec=30.0))
    eng_creep.set_camera_rois("C01", [np_zone])
    creep_alerts = []
    for step in range(450):
        ts = step * 100
        y = 212.0 + 0.06 * (ts / 1000.0)
        creep_alerts.extend(
            eng_creep.process_observations(
                "C01",
                ts,
                [RuleObservation("G_creep006", "C01", 1, "car", ts, world_xy=(93.0, y), coord_space="world")],
            )
        )
    assert creep_alerts == []

    # 3. Single-frame >2.0m glitch on CONFIRMED car does NOT exit (requires exit_hysteresis=3)
    eng_hyst = RuleEngine(RuleEngineConfig(parking_confirm_sec=10.0, exit_hysteresis=3, cooldown_sec=1.0))
    eng_hyst.set_camera_rois("C01", [np_zone])
    conf = []
    for step in range(110):
        ts = step * 100
        conf.extend(
            eng_hyst.process_observations(
                "C01", ts, [RuleObservation("G_stay", "C01", 1, "car", ts, world_xy=(93.0, 220.0), coord_space="world")]
            )
        )
    assert len(conf) == 1
    # Single-frame glitch to (93.0, 225.0) (>2m drift) then back to (93.0, 220.0)
    eng_hyst.process_observations(
        "C01", 11_000, [RuleObservation("G_stay", "C01", 1, "car", 11_000, world_xy=(93.0, 225.0), coord_space="world")]
    )
    eng_hyst.process_observations(
        "C01", 11_100, [RuleObservation("G_stay", "C01", 1, "car", 11_100, world_xy=(93.0, 220.0), coord_space="world")]
    )
    eng_hyst.tick_camera("C01", 13_000)
    assert eng_hyst.consume_resolved_alerts() == []


def test_virtual_fence_oob_pt_none_clears_prev_pt_preventing_teleport_crossing() -> None:
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation

    cfg = RuleEngineConfig(min_persist_frames=2, min_persist_ms=100, intrusion_confirm_sec=0.5)
    engine = RuleEngine(cfg)
    fence = _make_zone("vf_oob", "virtual_fence", [(0.0, 10.0), (20.0, 10.0)], params={"direction": "any"})
    engine.set_camera_rois("C01", [fence])

    # Persistent outside at y=8.0, then OOB (world_xy=None), then re-appears at y=12.0 -> no fake crossing!
    for ts in (0, 100, 200):
        assert engine.process_observations(
            "C01", ts, [RuleObservation("G_oob", "C01", 1, "person", ts, world_xy=(10.0, 8.0), coord_space="world")]
        ) == []
    assert engine.process_observations(
        "C01", 300, [RuleObservation("G_oob", "C01", 1, "person", 300, world_xy=None, coord_space="world")]
    ) == []
    for ts in range(400, 1500, 100):
        assert engine.process_observations(
            "C01", ts, [RuleObservation("G_oob", "C01", 1, "person", ts, world_xy=(10.0, 12.0), coord_space="world")]
        ) == []
