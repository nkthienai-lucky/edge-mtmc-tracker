"""Unit tests for LazyQualityGate and PEP 562 lazy exports in tracking.reid."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tracking.reid import (
    FallbackKeyframeCandidate,
    KeyframeCandidate,
    LazyQualityGate,
    QualityGateConfig,
)
from tracking.types import ClosedTrackEvent, TrackState


def _make_track(
    local_id: int = 1,
    bbox_xywh: tuple[float, float, float, float] = (100.0, 100.0, 64.0, 64.0),
    conf: float = 0.9,
    cls_id: int = 2,
    cls_name: str = "car",
    is_occluded: bool = False,
    foot_xy: tuple[float, float] | None = None,
) -> TrackState:
    x, y, w, h = bbox_xywh
    foot = foot_xy if foot_xy is not None else (x + 0.5 * w, y + h)
    return TrackState(
        local_id=local_id,
        bbox_xywh=bbox_xywh,
        foot_xy=foot,
        conf=conf,
        cls_id=cls_id,
        cls_name=cls_name,
        is_occluded=is_occluded,
    )


def test_quality_score_weighted_and_rejects_small_or_heavily_occluded_boxes() -> None:
    """Verify weighted Q_t, area/occlusion hard rejections, and strict config validation."""
    gate = LazyQualityGate(QualityGateConfig())

    # Dense scene: Track 1 (64x64=4096) and Track 2 overlap moderately (IoU = 0.25 <= 0.45).
    # Horizontal overlap of 64x64 at x=100 and x=138.4:
    # inter_w = 164 - 138.4 = 25.6 => inter = 25.6 * 64, union = 2*4096 - 25.6*64 = 6553.6
    # IoU = 1638.4 / 6553.6 = 0.25 exactly.
    t1 = _make_track(local_id=1, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.80, cls_id=2)
    t2 = _make_track(local_id=2, bbox_xywh=(138.4, 100.0, 64.0, 64.0), conf=0.90, cls_id=2)
    # Track 3 is too small: 19 * 20 = 380 < 400.0.
    t_small = _make_track(local_id=3, bbox_xywh=(500.0, 500.0, 19.0, 20.0), conf=0.99, cls_id=2)

    cands = gate.evaluate([t1, t2, t_small], frame_id=1, ts_ms=100)
    by_id = {c.local_id: c for c in cands}

    assert set(by_id.keys()) == {1, 2}
    # Expected Q_t(1) = 0.40 * 0.80 + 0.35 * (1 - 0.25) + 0.25 * (4096/4096) = 0.32 + 0.2625 + 0.25 = 0.8325
    assert by_id[1].occlusion_iou == pytest.approx(0.25, abs=1e-6)
    assert by_id[1].quality_score == pytest.approx(0.8325, abs=1e-6)
    assert by_id[1].trigger_reason == "TRACK_BIRTH"
    assert by_id[1].needs_crop_cache is True

    # Heavy occlusion rejection: IoU > 0.45 (overlap 44.8 * 64 = 2867.2, union = 5324.8 -> IoU = 0.53846)
    gate_occ = LazyQualityGate(QualityGateConfig())
    t_a = _make_track(local_id=10, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.95)
    t_b = _make_track(local_id=11, bbox_xywh=(119.2, 100.0, 64.0, 64.0), conf=0.95)
    assert gate_occ.evaluate([t_a, t_b], frame_id=1, ts_ms=100) == []

    # Config validation: bool rejection & numeric bounds.
    with pytest.raises(TypeError):
        QualityGateConfig(min_quality=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        QualityGateConfig(max_keyframes_per_track=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        QualityGateConfig(refresh_interval_ms=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        QualityGateConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        QualityGateConfig(weights=(0.5, 0.3, 0.1, 0.0))  # sum != 1.0
    with pytest.raises(ValueError):
        QualityGateConfig(min_area_px=0.0)
    with pytest.raises(ValueError):
        QualityGateConfig(min_quality=1.1)
    with pytest.raises(ValueError):
        QualityGateConfig(occlusion_clear_iou=0.40, occlusion_high_iou=0.30)
    with pytest.raises(ValueError):
        QualityGateConfig(max_keyframes_per_track=0)

    # Fail-fast checks on evaluate() for w_s > 0 without frame_bgr and normalized exit_rois without frame_wh.
    sharp_gate = LazyQualityGate(QualityGateConfig(weights=(0.35, 0.30, 0.20, 0.15)))
    with pytest.raises(ValueError):
        sharp_gate.evaluate([t1], frame_id=1, ts_ms=100, frame_bgr=None)

    # Sharp crop scores higher than uniform flat crop when w_s > 0.
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    # Checkerboard inside (10, 10, 64, 64) for high Laplacian variance.
    patch = img[10:74, 10:74]
    patch[::2, ::2] = 255
    patch[1::2, 1::2] = 255
    t_sharp = _make_track(local_id=20, bbox_xywh=(10.0, 10.0, 64.0, 64.0), conf=0.8)
    t_flat = _make_track(local_id=21, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.8)
    sharp_cands = {c.local_id: c for c in sharp_gate.evaluate([t_sharp, t_flat], frame_id=1, ts_ms=100, frame_bgr=img)}
    assert sharp_cands[20].quality_score > sharp_cands[21].quality_score

    roi_gate = LazyQualityGate(
        QualityGateConfig(
            exit_rois=[[(0.0, 0.8), (1.0, 0.8), (1.0, 1.0), (0.0, 1.0)]],
            exit_rois_normalized=True,
        )
    )
    with pytest.raises(ValueError):
        roi_gate.evaluate([t1], frame_id=1, ts_ms=100, frame_wh=None)


def test_lazy_gate_triggers_birth_occlusion_recovery_lost_gap_and_exit_roi_reservation() -> None:
    """Verify all 4 triggers, pre-skip occlusion flag, LOST gap recovery, and EXIT_ROI slot reservation."""
    cfg = QualityGateConfig(
        min_quality=0.45,
        max_occlusion_iou=0.45,
        occlusion_high_iou=0.35,
        occlusion_clear_iou=0.15,
        quality_improve_delta=0.10,
        refresh_interval_ms=2000,
        max_keyframes_per_track=8,
        exit_rois=[[(0.0, 0.8), (1.0, 0.8), (1.0, 1.0), (0.0, 1.0)]],
        exit_rois_normalized=True,
    )
    gate = LazyQualityGate(cfg)
    frame_wh = (1000, 1000)

    # 1) Frame 1 (t=0): TRACK_BIRTH with moderate quality (conf=0.50, occ=0, area=4096 => Q=0.20+0.35+0.25=0.80?
    # Let's use conf=0.40, area=1024 -> Q = 0.40*0.40 + 0.35*1.0 + 0.25*0.25 = 0.16 + 0.35 + 0.0625 = 0.5725)
    t = _make_track(local_id=1, bbox_xywh=(100.0, 100.0, 32.0, 32.0), conf=0.40)
    c1 = gate.evaluate([t], frame_id=1, ts_ms=0, frame_wh=frame_wh)
    assert len(c1) == 1
    assert c1[0].trigger_reason == "TRACK_BIRTH"
    gate.commit_keyframe(1, ts_ms=0, quality_score=c1[0].quality_score, trigger_reason=c1[0].trigger_reason)
    assert gate.keyframes_sent(1) == 1

    # 2) Frame 2 (t=100): Heavy occlusion (occ_iou > 0.45 -> skipped!), MUST set was_occluded_or_lost BEFORE skip.
    t_occ = _make_track(local_id=1, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.90)
    t_blocker = _make_track(local_id=2, bbox_xywh=(110.0, 100.0, 64.0, 64.0), conf=0.90)
    c2 = gate.evaluate([t_occ, t_blocker], frame_id=2, ts_ms=100, frame_wh=frame_wh)
    assert all(c.local_id != 1 for c in c2)

    # 3) Frame 3 (t=200): Track 1 clears occlusion (occ_iou <= 0.15) -> OCCLUSION_RECOVERY.
    t_clear = _make_track(local_id=1, bbox_xywh=(100.0, 100.0, 32.0, 32.0), conf=0.40)
    c3 = gate.evaluate([t_clear], frame_id=3, ts_ms=200, frame_wh=frame_wh)
    assert len(c3) == 1
    assert c3[0].trigger_reason == "OCCLUSION_RECOVERY"
    gate.commit_keyframe(1, ts_ms=200, quality_score=c3[0].quality_score, trigger_reason=c3[0].trigger_reason)
    assert gate.keyframes_sent(1) == 2

    # 4) Frame 4 (t=300): Same quality and within refresh interval -> no trigger.
    assert gate.evaluate([t_clear], frame_id=4, ts_ms=300, frame_wh=frame_wh) == []

    # 5) Frame 5 (t=400): Quality improves by >= 0.10 -> QUALITY_REFRESH.
    t_better = _make_track(local_id=1, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.95)
    c5 = gate.evaluate([t_better], frame_id=5, ts_ms=400, frame_wh=frame_wh)
    assert len(c5) == 1
    assert c5[0].trigger_reason == "QUALITY_REFRESH"
    gate.commit_keyframe(1, ts_ms=400, quality_score=c5[0].quality_score, trigger_reason=c5[0].trigger_reason)
    assert gate.keyframes_sent(1) == 3

    # 6) Consecutive frames 6..10 (no trigger), then LOST for frames 11..14, returns at frame 15!
    for fid in range(6, 11):
        assert gate.evaluate([t_better], frame_id=fid, ts_ms=500 + (fid - 6) * 20, frame_wh=frame_wh) == []
    c15 = gate.evaluate([t_better], frame_id=15, ts_ms=1000, frame_wh=frame_wh)
    assert len(c15) == 1
    assert c15[0].trigger_reason == "OCCLUSION_RECOVERY"
    gate.commit_keyframe(1, ts_ms=1000, quality_score=c15[0].quality_score, trigger_reason=c15[0].trigger_reason)
    assert gate.keyframes_sent(1) == 4

    # 7) Periodic QUALITY_REFRESH at >= 2000ms intervals up to slot 7 (M_max - 1 = 7), then reserve slot 8 for EXIT_ROI.
    ts = 3000
    for fid in (16, 17, 18):
        c_ref = gate.evaluate([t_better], frame_id=fid, ts_ms=ts, frame_wh=frame_wh)
        assert len(c_ref) == 1
        assert c_ref[0].trigger_reason == "QUALITY_REFRESH"
        gate.commit_keyframe(1, ts_ms=ts, quality_score=c_ref[0].quality_score, trigger_reason=c_ref[0].trigger_reason)
        ts += 2000

    assert gate.keyframes_sent(1) == 7

    # At keyframes_sent == 7 (with exit_rois configured and not yet sent), QUALITY_REFRESH and OCCLUSION_RECOVERY
    # MUST be blocked to reserve the 8th slot for EXIT_ROI!
    assert gate.evaluate([t_better], frame_id=19, ts_ms=ts, frame_wh=frame_wh) == []
    # Even after a LOST frame gap (19 -> 25), OCCLUSION_RECOVERY must NOT consume the reserved EXIT_ROI slot.
    assert gate.evaluate([t_better], frame_id=25, ts_ms=ts + 5000, frame_wh=frame_wh) == []

    # Now foot_xy enters the bottom Exit ROI (y >= 800 on 1000x1000 frame) -> fires EXIT_ROI on the 8th slot!
    t_exit = _make_track(
        local_id=1,
        bbox_xywh=(400.0, 800.0, 64.0, 64.0),
        foot_xy=(432.0, 864.0),
        conf=0.95,
    )
    c_exit = gate.evaluate([t_exit], frame_id=26, ts_ms=ts + 5100, frame_wh=frame_wh)
    assert len(c_exit) == 1
    assert c_exit[0].trigger_reason == "EXIT_ROI"
    gate.commit_keyframe(1, ts_ms=ts + 5100, quality_score=c_exit[0].quality_score, trigger_reason=c_exit[0].trigger_reason)
    assert gate.keyframes_sent(1) == 8

    # At M_max = 8, no further keyframes are emitted.
    assert gate.evaluate([t_exit], frame_id=27, ts_ms=ts + 10000, frame_wh=frame_wh) == []

    # Also verify TrackState.is_occluded=True sets was_occluded_or_lost and recovers when cleared.
    occ_flag_gate = LazyQualityGate(QualityGateConfig(refresh_interval_ms=10_000))
    t_b = _make_track(local_id=2, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.90, is_occluded=False)
    cb = occ_flag_gate.evaluate([t_b], frame_id=1, ts_ms=0)
    assert cb[0].trigger_reason == "TRACK_BIRTH"
    occ_flag_gate.commit_keyframe(2, ts_ms=0, quality_score=cb[0].quality_score, trigger_reason="TRACK_BIRTH")
    t_b_occ = _make_track(local_id=2, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.90, is_occluded=True)
    assert occ_flag_gate.evaluate([t_b_occ], frame_id=2, ts_ms=100) == []
    t_b_rec = _make_track(local_id=2, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.90, is_occluded=False)
    crec = occ_flag_gate.evaluate([t_b_rec], frame_id=3, ts_ms=200)
    assert len(crec) == 1
    assert crec[0].trigger_reason == "OCCLUSION_RECOVERY"


def test_lazy_gate_separates_evaluate_and_commit_on_failure() -> None:
    """Calling evaluate() without commit_keyframe() (e.g. CV_MTMC_001) preserves keyframes_sent == 0."""
    gate = LazyQualityGate(QualityGateConfig())
    t = _make_track(local_id=7, bbox_xywh=(50.0, 50.0, 64.0, 64.0), conf=0.9)

    c1 = gate.evaluate([t], frame_id=1, ts_ms=100)
    assert len(c1) == 1
    assert c1[0].trigger_reason == "TRACK_BIRTH"
    # Simulate Re-ID embedding extraction failure: do NOT call commit_keyframe().
    assert gate.keyframes_sent(7) == 0

    # Next valid frame must STILL trigger TRACK_BIRTH.
    c2 = gate.evaluate([t], frame_id=2, ts_ms=200)
    assert len(c2) == 1
    assert c2[0].trigger_reason == "TRACK_BIRTH"
    assert gate.keyframes_sent(7) == 0

    gate.commit_keyframe(7, ts_ms=200, quality_score=c2[0].quality_score, trigger_reason=c2[0].trigger_reason)
    assert gate.keyframes_sent(7) == 1


def test_lazy_gate_zero_keyframe_close_fallback_and_m_base_disabled_mode() -> None:
    """Closed tracks with 0 keyframes emit best sub-threshold fallback; enabled=False acts as M-Base."""
    # Sub-threshold track: conf=0.05, occ_iou=0.0, area=400 (20x20), cls_id=2 (ref=4096)
    # Q_t = 0.40*0.05 + 0.35*1.0 + 0.25*(400/4096) = 0.02 + 0.35 + 0.0244 = 0.3944 < min_quality (0.45)
    gate = LazyQualityGate(QualityGateConfig(min_quality=0.45))

    t_f1 = _make_track(local_id=42, bbox_xywh=(10.0, 10.0, 20.0, 20.0), conf=0.05, cls_id=2)
    t_f2 = _make_track(local_id=42, bbox_xywh=(10.0, 10.0, 25.0, 25.0), conf=0.10, cls_id=2)  # higher Q
    t_f3 = _make_track(local_id=42, bbox_xywh=(10.0, 10.0, 20.0, 20.0), conf=0.02, cls_id=2)  # lower Q

    assert gate.evaluate([t_f1], frame_id=1, ts_ms=100) == []
    assert [fb.frame_id for fb in gate.consume_fallback_updates()] == [1]
    assert gate.evaluate([t_f2], frame_id=2, ts_ms=200) == []
    assert [fb.frame_id for fb in gate.consume_fallback_updates()] == [2]
    assert gate.evaluate([t_f3], frame_id=3, ts_ms=300) == []
    assert gate.consume_fallback_updates() == []
    assert gate.keyframes_sent(42) == 0

    # Also test a track that DID send >= 1 keyframe emits no fallback on close.
    t_good = _make_track(local_id=43, bbox_xywh=(200.0, 200.0, 64.0, 64.0), conf=0.95)
    c_good = gate.evaluate([t_good], frame_id=4, ts_ms=400)
    assert len(c_good) == 1
    gate.commit_keyframe(43, ts_ms=400, quality_score=c_good[0].quality_score, trigger_reason=c_good[0].trigger_reason)

    closed = [
        ClosedTrackEvent(local_id=42, start_ts_ms=100, end_ts_ms=300, total_frames=3, keyframes_sent=0),
        ClosedTrackEvent(local_id=43, start_ts_ms=400, end_ts_ms=400, total_frames=1, keyframes_sent=0),
    ]
    fallbacks, sent_counts = gate.on_tracks_closed(closed)

    assert sent_counts == {42: 0, 43: 1}
    assert len(fallbacks) == 1
    fb = fallbacks[0]
    assert isinstance(fb, FallbackKeyframeCandidate)
    assert fb.local_id == 42
    assert fb.frame_id == 2
    assert fb.ts_ms == 200
    assert fb.trigger_reason == "QUALITY_REFRESH"
    assert fb.quality_score == pytest.approx(0.40 * 0.10 + 0.35 + 0.25 * (625.0 / 4096.0), abs=1e-6)

    # State must be cleaned up after close: reusing local_id=42 starts fresh with TRACK_BIRTH.
    assert gate.keyframes_sent(42) == 0
    assert gate.keyframes_sent(43) == 0
    fallbacks_again, sent_again = gate.on_tracks_closed([closed[0]])
    assert fallbacks_again == []
    assert sent_again == {42: 0}

    c_reused = gate.evaluate([_make_track(local_id=42, conf=0.95)], frame_id=10, ts_ms=1000)
    assert len(c_reused) == 1
    assert c_reused[0].trigger_reason == "TRACK_BIRTH"

    # When EXIT_ROI fires before M_max - 1, the final slot is no longer reserved and allows QUALITY_REFRESH.
    early_roi_gate = LazyQualityGate(
        QualityGateConfig(
            max_keyframes_per_track=3,
            refresh_interval_ms=100,
            exit_rois=[[(0.0, 0.8), (1.0, 0.8), (1.0, 1.0), (0.0, 1.0)]],
            exit_rois_normalized=True,
        )
    )
    t_normal = _make_track(local_id=50, bbox_xywh=(100.0, 100.0, 64.0, 64.0), conf=0.9)
    t_in_roi = _make_track(local_id=50, bbox_xywh=(100.0, 820.0, 64.0, 64.0), foot_xy=(132.0, 884.0), conf=0.9)
    c_b = early_roi_gate.evaluate([t_normal], frame_id=1, ts_ms=0, frame_wh=(1000, 1000))
    assert c_b[0].trigger_reason == "TRACK_BIRTH"
    early_roi_gate.commit_keyframe(50, ts_ms=0, quality_score=c_b[0].quality_score, trigger_reason="TRACK_BIRTH")
    c_e = early_roi_gate.evaluate([t_in_roi], frame_id=2, ts_ms=100, frame_wh=(1000, 1000))
    assert c_e[0].trigger_reason == "EXIT_ROI"
    early_roi_gate.commit_keyframe(50, ts_ms=100, quality_score=c_e[0].quality_score, trigger_reason="EXIT_ROI")
    c_q = early_roi_gate.evaluate([t_normal], frame_id=3, ts_ms=200, frame_wh=(1000, 1000))
    assert len(c_q) == 1
    assert c_q[0].trigger_reason == "QUALITY_REFRESH"
    early_roi_gate.reset()
    assert early_roi_gate.keyframes_sent(50) == 0

    # M-Base (enabled=False): emits every frame >= min_area_px regardless of occlusion, quality, or M_max.
    mbase_gate = LazyQualityGate(QualityGateConfig(enabled=False, max_keyframes_per_track=2, min_quality=0.99))
    t_m1 = _make_track(local_id=99, bbox_xywh=(10.0, 10.0, 64.0, 64.0), conf=0.10)
    t_m2 = _make_track(local_id=100, bbox_xywh=(15.0, 10.0, 64.0, 64.0), conf=0.10)  # heavy IoU > 0.45
    t_tiny = _make_track(local_id=101, bbox_xywh=(500.0, 500.0, 10.0, 10.0), conf=0.99)  # area 100 < 400

    for fid in range(1, 13):
        cands = mbase_gate.evaluate([t_m1, t_m2, t_tiny], frame_id=fid, ts_ms=fid * 100)
        assert {c.local_id for c in cands} == {99, 100}
        assert all(isinstance(c, KeyframeCandidate) for c in cands)
        for c in cands:
            mbase_gate.commit_keyframe(
                c.local_id, ts_ms=c.ts_ms, quality_score=c.quality_score, trigger_reason=c.trigger_reason
            )
    assert mbase_gate.keyframes_sent(99) == 12
    assert mbase_gate.keyframes_sent(100) == 12


def test_lazy_gate_has_no_heavy_top_level_imports() -> None:
    """Importing tracking.reid and tracking.reid.quality_gate must not eagerly load heavy deps."""
    code = (
        "import sys\n"
        "import tracking.reid\n"
        "import tracking.reid.quality_gate\n"
        "forbidden = {'cv2', 'torch', 'onnxruntime', 'qdrant_client', 'ultralytics', 'nats', 'fastapi', 'eval', 'edge', 'central'}\n"
        "loaded = sorted(forbidden.intersection(sys.modules.keys()))\n"
        "assert not loaded, f'Unexpected top-level imports: {loaded}'\n"
        "from tracking.reid import LazyQualityGate, QualityGateConfig\n"
        "assert LazyQualityGate.__name__ == 'LazyQualityGate'\n"
        "assert QualityGateConfig.__name__ == 'QualityGateConfig'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"

    # Verify PEP 562 __dir__ and AttributeError on unknown attribute.
    import tracking.reid as reid_pkg

    assert "LazyQualityGate" in dir(reid_pkg)
    with pytest.raises(AttributeError):
        _ = reid_pkg.DoesNotExist  # type: ignore[attr-defined]

    # Verify top-level AST imports in quality_gate.py contain zero heavy/cross-layer dependencies.
    repo_root = Path(__file__).resolve().parents[2]
    tree = ast.parse((repo_root / "tracking" / "reid" / "quality_gate.py").read_text(encoding="utf-8"))
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            top_level_imports.add(node.module.split(".")[0])
    assert top_level_imports <= {
        "__future__",
        "collections",
        "cv_edge_sdk",
        "dataclasses",
        "math",
        "numpy",
        "tracking",
        "typing",
    }
