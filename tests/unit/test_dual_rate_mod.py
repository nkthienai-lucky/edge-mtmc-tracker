"""Unit tests for Dual-Learning-Rate MOD detector and RuleEngine AbandonedObject bridge."""

from __future__ import annotations

import subprocess
import sys

import numpy as np


def _make_textured_patch(h: int, w: int, seed: int = 42) -> np.ndarray:
    """Create a deterministic high-contrast textured BGR patch for synthetic objects."""
    rng = np.random.default_rng(seed)
    base = rng.integers(150, 235, size=(h, w, 3), dtype=np.uint8)
    # Add checkerboard stripe contrast so interior has realistic texture
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    mask = ((yy // 4 + xx // 4) % 2) == 0
    base[mask] = np.clip(base[mask].astype(np.int16) - 65, 20, 255).astype(np.uint8)
    return base


def _make_floor_frame(h: int = 240, w: int = 320, bg_val: int = 75) -> np.ndarray:
    """Create a uniform-asphalt BGR frame."""
    return np.full((h, w, 3), bg_val, dtype=np.uint8)


def test_dual_rate_mod_lazy_cv2_import() -> None:
    """Importing analytics.dual_rate_mod must not load cv2 or torch eagerly."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, analytics.dual_rate_mod; "
                "assert 'cv2' not in sys.modules, 'cv2 loaded eagerly'; "
                "assert 'torch' not in sys.modules, 'torch loaded eagerly'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"


def test_dual_rate_sustains_900_plus_frames_vs_single_rate_absorption() -> None:
    """Dropped 20x20 bag stays detected >= 750 frames while single-rate alpha=0.01 absorbs < 350."""
    import cv2

    from analytics.dual_rate_mod import DualRateMODDetector

    detector = DualRateMODDetector(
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

    bag_patch = _make_textured_patch(20, 20, seed=7)
    person_patch = _make_textured_patch(44, 20, seed=99)

    # Single-rate EMA baseline (alpha=0.01) for fair comparison
    b_single: np.ndarray | None = None
    single_rate_bag_frames = 0
    dual_rate_bag_frames = 0

    bag_x1, bag_y1 = 120, 120
    bag_x2, bag_y2 = bag_x1 + 20, bag_y1 + 20

    for frame_idx in range(1000):
        ts_ms = round(frame_idx * (1000.0 / 30.0))
        frame = _make_floor_frame(240, 320, bg_val=75)

        active_bboxes: list[list[float]] = []

        # Person enters near (120, 120) at frame 40..79, drops bag at frame 80, exits by frame 120
        if 40 <= frame_idx < 80:
            px = 60 + round((frame_idx - 40) * 1.5)
            py = 100
            frame[py : py + 44, px : px + 20] = person_patch
            active_bboxes.append([float(px), float(py), float(px + 20), float(py + 44)])
        elif 80 <= frame_idx < 120:
            frame[bag_y1:bag_y2, bag_x1:bag_x2] = bag_patch
            px = 145 + round((frame_idx - 80) * 3.5)
            py = 100
            if px + 20 <= 320:
                frame[py : py + 44, px : px + 20] = person_patch
                active_bboxes.append([float(px), float(py), float(px + 20), float(py + 44)])
        elif frame_idx >= 120:
            frame[bag_y1:bag_y2, bag_x1:bag_x2] = bag_patch

        cands = detector.update(frame, ts_ms, active_bboxes_xyxy=active_bboxes)
        if frame_idx >= 120 and any(
            abs(c.centroid_xy[0] - 130.0) <= 10.0 and abs(c.centroid_xy[1] - 130.0) <= 10.0
            for c in cands
        ):
            dual_rate_bag_frames += 1

        # Single-rate alpha=0.01 baseline update
        gray = cv2.GaussianBlur(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0
        ).astype(np.float32)
        if b_single is None:
            b_single = gray.copy()
        elif frame_idx < 30:
            b_single = 0.9 * b_single + 0.1 * gray
        else:
            fg_single = np.abs(gray - b_single) > 20.0
            b_single = 0.99 * b_single + 0.01 * gray
            if frame_idx >= 120:
                bag_fg_px = int(np.count_nonzero(fg_single[bag_y1:bag_y2, bag_x1:bag_x2]))
                if bag_fg_px >= 120:
                    single_rate_bag_frames += 1

    assert dual_rate_bag_frames >= 750, (
        f"Expected >= 750 frames sustained by dual-rate MOD, got {dual_rate_bag_frames}"
    )
    assert single_rate_bag_frames < 350, (
        f"Expected single-rate alpha=0.01 to absorb < 350 frames, got {single_rate_bag_frames}"
    )


def test_active_track_suppression_iou_threshold() -> None:
    """Static car bbox in active_bboxes_xyxy with IoU >= 0.4 yields zero DualRateCandidate."""
    from analytics.dual_rate_mod import DualRateMODDetector

    detector = DualRateMODDetector(
        cam_id="C01",
        warmup_frames=30,
        min_area_px=120,
        candidate_min_frames=5,
        track_suppress_iou=0.4,
    )
    car_patch = _make_textured_patch(40, 60, seed=11)

    # Warmup on empty road
    for i in range(35):
        detector.update(_make_floor_frame(240, 320, bg_val=70), i * 33)

    # Car stops at (100, 100, 160, 140) with matching active tracker bbox (IoU ~ 1.0 >= 0.4)
    all_cands = []
    for i in range(35, 130):
        frame = _make_floor_frame(240, 320, bg_val=70)
        frame[100:140, 100:160] = car_patch
        cands = detector.update(
            frame,
            i * 33,
            active_bboxes_xyxy=[[100.0, 100.0, 160.0, 140.0]],
        )
        all_cands.extend(cands)

    assert all_cands == []

    # Low-IoU (< 0.4) active track nearby does NOT suppress; matching IoU >= 0.4 suppresses
    untracked_cands = []
    for i in range(130, 145):
        frame = _make_floor_frame(240, 320, bg_val=70)
        frame[100:140, 100:160] = car_patch
        untracked_cands.extend(
            detector.update(frame, i * 33, active_bboxes_xyxy=[[145.0, 100.0, 205.0, 140.0]])
        )
    assert len(untracked_cands) > 0


def test_ghost_rejection_when_warmup_car_drives_off_vs_uniform_dropped_bag() -> None:
    """Empty-asphalt hole after warmup vehicle leaves is rejected; real uniform bag is retained."""
    from analytics.dual_rate_mod import DualRateMODDetector

    detector = DualRateMODDetector(
        cam_id="C01",
        warmup_frames=30,
        min_area_px=120,
        candidate_min_frames=5,
    )
    parked_car = _make_textured_patch(45, 70, seed=23)

    # Frames 0..45: parked car is present during warmup and initial frames
    for i in range(46):
        frame = _make_floor_frame(240, 320, bg_val=75)
        frame[90:135, 110:180] = parked_car
        detector.update(frame, i * 33)

    # Frames 46..160: parked car drives off -> empty smooth asphalt left behind (ghost!)
    ghost_cands = []
    for i in range(46, 160):
        frame = _make_floor_frame(240, 320, bg_val=75)
        ghost_cands.extend(detector.update(frame, i * 33))

    assert ghost_cands == [], f"Expected ghost hole to be rejected, got {ghost_cands}"

    # Now drop a uniform-interior bright box on the same empty asphalt:
    # dilated bbox margin (+3 px) retains boundary gradient vs empty asphalt -> MUST detect!
    detector.reset()
    for i in range(35):
        detector.update(_make_floor_frame(240, 320, bg_val=75), i * 33)

    uniform_cands = []
    for i in range(35, 120):
        frame = _make_floor_frame(240, 320, bg_val=75)
        frame[120:144, 150:174] = 210  # Uniform interior 24x24 box
        uniform_cands.extend(detector.update(frame, i * 33))

    assert len(uniform_cands) > 0, "Uniform-interior dropped object must retain boundary gradient"


def test_dual_rate_mod_to_rule_engine_abandoned_object_bridge() -> None:
    """Bridge DualRateCandidate + owner track into RuleEngine -> ABANDONED_OBJECT alert."""
    from analytics.dual_rate_mod import DualRateMODDetector
    from analytics.geometry import ZoneROI
    from analytics.rules import RuleEngine
    from analytics.state_machine import RuleEngineConfig, RuleObservation
    from common.schemas import AbandonedCandidateItem

    detector = DualRateMODDetector(
        cam_id="C01",
        warmup_frames=30,
        min_area_px=120,
        candidate_min_frames=5,
    )
    engine = RuleEngine(
        RuleEngineConfig(
            abandoned_confirm_sec=5.0,
            abandoned_min_separation_px=60.0,
            abandoned_owner_attach_dist_px=90.0,
            abandoned_owner_history_window_sec=10.0,
            abandoned_require_prior_owner=True,
        )
    )
    engine.set_camera_rois(
        "C01",
        [
            ZoneROI(
                zone_id="az_1",
                zone_type="abandon_zone",
                coord_space="pixel",
                vertices=[(50.0, 50.0), (280.0, 50.0), (280.0, 220.0), (50.0, 220.0)],
            )
        ],
    )

    bag_patch = _make_textured_patch(20, 20, seed=5)
    person_patch = _make_textured_patch(40, 20, seed=8)

    alerts = []
    schema_checked = False

    # 30 FPS for 300 frames (10s)
    for frame_idx in range(300):
        ts_ms = round(frame_idx * (1000.0 / 30.0))
        frame = _make_floor_frame(240, 320, bg_val=75)
        active_bboxes: list[list[float]] = []

        if 35 <= frame_idx < 55:
            # Person stands near (130, 140) where bag will be dropped
            frame[100:140, 120:140] = person_patch
            active_bboxes.append([120.0, 100.0, 140.0, 140.0])
            engine.process_observations(
                "C01",
                ts_ms,
                [
                    RuleObservation(
                        global_id="G_owner_1",
                        cam_id="C01",
                        local_id=1,
                        cls_name="person",
                        ts_ms=ts_ms,
                        foot_xy=(130.0, 140.0),
                        coord_space="pixel",
                    )
                ],
            )
        elif frame_idx >= 55:
            # Bag remains stationary at (120, 120, 140, 140); person walks away (> 100 px)
            frame[120:140, 120:140] = bag_patch
            px = min(295, 160 + (frame_idx - 55) * 4)
            frame[100:140, px : px + 20] = person_patch
            active_bboxes.append([float(px), 100.0, float(px + 20), 140.0])
            engine.process_observations(
                "C01",
                ts_ms,
                [
                    RuleObservation(
                        global_id="G_owner_1",
                        cam_id="C01",
                        local_id=1,
                        cls_name="person",
                        ts_ms=ts_ms,
                        foot_xy=(float(px + 10), 140.0),
                        coord_space="pixel",
                    )
                ],
            )

        cands = detector.update(frame, ts_ms, active_bboxes_xyxy=active_bboxes)
        if cands and not schema_checked:
            schema_item = cands[0].to_schema()
            assert isinstance(schema_item, AbandonedCandidateItem)
            assert schema_item.blob_id == cands[0].blob_id
            schema_checked = True

        if frame_idx >= 55:
            alerts.extend(engine.evaluate_abandoned_candidates("C01", ts_ms, cands))

    assert schema_checked is True
    assert len(alerts) == 1
    assert alerts[0].rule_type == "ABANDONED_OBJECT"
    assert alerts[0].zone_id == "az_1"
    assert alerts[0].evidence_meta.get("owner_global_id") == "G_owner_1"


def test_dual_rate_mod_input_and_bounds_hardening() -> None:
    import pytest

    from analytics.dual_rate_mod import DualRateMODDetector, _TrackedBlob

    assert not hasattr(_TrackedBlob, "last_ts_ms")

    bad_kwargs = [
        {"alpha_fast": True},
        {"alpha_fast": float("nan")},
        {"alpha_slow": float("inf")},
        {"alpha_slow_fg_leak": True},
        {"diff_thresh": float("nan")},
        {"warmup_frames": True},
        {"min_area_px": False},
        {"candidate_min_frames": True},
        {"track_suppress_iou": float("nan")},
        {"ghost_gradient_ratio_thresh": -0.1},
        {"ghost_gradient_ratio_thresh": float("nan")},
        {"ghost_gradient_ratio_thresh": True},
        {"ghost_min_bg_gradient": -1.0},
        {"ghost_min_bg_gradient": True},
        {"ghost_bbox_margin_px": True},
        {"blob_match_iou": 1.5},
        {"blob_match_iou": -0.1},
        {"blob_match_iou": True},
        {"blob_match_max_dist_px": -1.0},
        {"blob_match_max_dist_px": float("inf")},
        {"blob_max_missed_frames": -1},
        {"blob_max_missed_frames": True},
    ]
    for kw in bad_kwargs:
        with pytest.raises((ValueError, TypeError)):
            DualRateMODDetector(cam_id="C01", **kw)  # type: ignore[arg-type]

    det = DualRateMODDetector(cam_id="C01", warmup_frames=0)
    with pytest.raises(ValueError):
        det.update(np.zeros((64, 64, 3), dtype=np.float32), 0)
    with pytest.raises(ValueError):
        det.update(np.zeros((0, 64, 3), dtype=np.uint8), 0)
    with pytest.raises((ValueError, TypeError)):
        det.update(np.zeros((64, 64, 3), dtype=np.uint8), True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        det.update(np.zeros((64, 64, 3), dtype=np.uint8), -1)

    det.update(np.zeros((64, 64, 3), dtype=np.uint8), 0)
    with pytest.raises((ValueError, TypeError)):
        det.update(
            np.zeros((64, 64, 3), dtype=np.uint8),
            33,
            active_bboxes_xyxy=[[True, 0.0, 10.0, 10.0]],  # type: ignore[list-item]
        )


def test_ghost_rejection_on_textured_background_when_warmup_car_leaves() -> None:
    """Revealing textured floor after warmup car leaves must be rejected; real box still detected."""
    from analytics.dual_rate_mod import DualRateMODDetector

    rng = np.random.default_rng(20261209)
    base = rng.integers(95, 130, size=(240, 320), dtype=np.uint8)
    for x in range(20, 320, 40):
        base[:, x : x + 2] = 155
    for y in range(20, 240, 40):
        base[y : y + 2, :] = 150
    bg = np.stack([base, base, base], axis=-1)

    bag_patch = np.full((30, 36, 3), 25, dtype=np.uint8)
    bag_patch[4:26, 4:32] = 225

    det = DualRateMODDetector(
        cam_id="C01",
        warmup_frames=30,
        min_area_px=120,
        max_area_px=25000,
        candidate_min_frames=5,
    )
    ghost_bg = bg.copy()
    ghost_bg[100:130, 140:176] = bag_patch

    for fr in range(60):
        det.update(ghost_bg.copy(), fr * 33)

    ghost_cands = []
    for fr in range(60, 150):
        ghost_cands.extend(det.update(bg.copy(), fr * 33))
    assert ghost_cands == [], f"Ghost hole on textured bg falsely emitted: {ghost_cands}"

    # Uniform bright box dropped on the same textured bg MUST still be detected
    det.reset()
    for fr in range(40):
        det.update(bg.copy(), fr * 33)
    uniform_cands = []
    for fr in range(40, 100):
        frame = bg.copy()
        frame[100:124, 140:164] = 220
        uniform_cands.extend(det.update(frame, fr * 33))
    assert len(uniform_cands) > 0
