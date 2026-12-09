"""Lazy adapter for the Rust PyO3 SCT core (`edge_mtmc_sct_rs`)."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from tracking.types import ClosedTrackEvent, TrackState


def is_rust_sct_available() -> bool:
    """Return True if the compiled ``edge_mtmc_sct_rs`` extension can be imported."""
    try:
        mod = importlib.import_module("edge_mtmc_sct_rs")
    except (ImportError, OSError):
        return False
    return hasattr(mod, "PyRustSCTCore")


def load_rust_sct_module() -> Any:
    """Import ``edge_mtmc_sct_rs`` or raise standard ``RuntimeError`` when missing."""
    try:
        mod = importlib.import_module("edge_mtmc_sct_rs")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Rust SCT backend requested ('edge_mtmc_sct_rs'), but the extension could not be "
            "imported. Build it with `maturin develop --release -m crates/sct-rs/Cargo.toml` "
            "or use backend='python'."
        ) from exc
    if not hasattr(mod, "PyRustSCTCore"):
        raise RuntimeError("Imported 'edge_mtmc_sct_rs' module does not expose 'PyRustSCTCore'.")
    return mod


def _tuples_to_closed_events(closed_tuples: list[tuple[int, int, int, int]]) -> list[ClosedTrackEvent]:
    """Convert raw PyO3 closed-event tuples into ``ClosedTrackEvent`` dataclasses."""
    return [
        ClosedTrackEvent(
            local_id=int(local_id),
            start_ts_ms=int(start_ts_ms),
            end_ts_ms=int(end_ts_ms),
            total_frames=int(total_frames),
        )
        for local_id, start_ts_ms, end_ts_ms, total_frames in closed_tuples
    ]


class RustSCTCoreAdapter:
    """Stateful wrapper around ``edge_mtmc_sct_rs.PyRustSCTCore``."""

    def __init__(
        self,
        *,
        conf_low: float,
        track_activation_threshold: float,
        high_conf_det_threshold: float,
        minimum_consecutive_frames: int,
        frame_rate: float,
        lost_track_buffer: int | None,
        buffer_seconds: float | None,
        cbiou_beta1: float,
        cbiou_beta2: float,
        size_ratio_max: float | None,
        stage1_iou_threshold: float,
        stage2_iou_threshold: float,
        stage3_iou_threshold: float,
        tentative_iou_threshold: float,
        occlusion_iou_threshold: float,
        use_nsa_kalman: bool,
        nsa_alpha_min: float,
        nsa_alpha_max: float,
        coasting_velocity_damping: float,
        sigma_p: float = 0.05,
        sigma_s: float = 0.05,
        sigma_qp: float = 0.05,
        sigma_qs: float = 0.05,
        sigma_qv: float = 0.00625,
        sigma_qvs: float = 0.00625,
    ) -> None:
        mod = load_rust_sct_module()
        self._core = mod.PyRustSCTCore(
            conf_low=conf_low,
            track_activation_threshold=track_activation_threshold,
            high_conf_det_threshold=high_conf_det_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
            frame_rate=frame_rate,
            lost_track_buffer=lost_track_buffer,
            buffer_seconds=buffer_seconds,
            cbiou_beta1=cbiou_beta1,
            cbiou_beta2=cbiou_beta2,
            size_ratio_max=size_ratio_max,
            stage1_iou_threshold=stage1_iou_threshold,
            stage2_iou_threshold=stage2_iou_threshold,
            stage3_iou_threshold=stage3_iou_threshold,
            tentative_iou_threshold=tentative_iou_threshold,
            occlusion_iou_threshold=occlusion_iou_threshold,
            use_nsa_kalman=use_nsa_kalman,
            nsa_alpha_min=nsa_alpha_min,
            nsa_alpha_max=nsa_alpha_max,
            coasting_velocity_damping=coasting_velocity_damping,
            sigma_p=sigma_p,
            sigma_s=sigma_s,
            sigma_qp=sigma_qp,
            sigma_qs=sigma_qs,
            sigma_qv=sigma_qv,
            sigma_qvs=sigma_qvs,
        )

    @property
    def frame_rate(self) -> float:
        """Configured frame rate in frames per second."""
        return float(self._core.frame_rate)

    @property
    def lost_track_buffer(self) -> int:
        """Maximum missed frames before an active LOST track expires."""
        return int(self._core.lost_track_buffer)

    @property
    def alive_track_count(self) -> int:
        """Number of confirmed tracks currently alive (TRACKED + LOST)."""
        return int(self._core.alive_track_count)

    @property
    def pending_track_count(self) -> int:
        """Number of unconfirmed TENTATIVE tracks awaiting confirmation."""
        return int(self._core.pending_track_count)

    def step(
        self,
        bboxes_xyxy: np.ndarray,
        scores: np.ndarray,
        cls_ids: np.ndarray,
        *,
        frame_id: int,
        ts_ms: int,
        warp_matrix: np.ndarray | None = None,
    ) -> tuple[list[TrackState], list[ClosedTrackEvent]]:
        """Execute one frame step in Rust and map returned tuples to Python dataclasses."""
        active_tuples, closed_tuples = self._core.step(
            bboxes_xyxy,
            scores,
            cls_ids,
            ts_ms,
            frame_id=frame_id,
            warp_matrix=warp_matrix,
        )
        active_tracks = [
            TrackState(
                local_id=int(local_id),
                bbox_xywh=(float(bx), float(by), float(bw), float(bh)),
                foot_xy=(float(fx), float(fy)),
                conf=float(conf),
                cls_id=int(cls_id),
                cls_name=str(cls_name),
                is_occluded=bool(is_occluded),
            )
            for local_id, (bx, by, bw, bh), (fx, fy), conf, cls_id, cls_name, is_occluded in active_tuples
        ]
        return active_tracks, _tuples_to_closed_events(closed_tuples)

    def flush_closed(self) -> list[ClosedTrackEvent]:
        """Emit ClosedTrackEvent for remaining TRACKED/LOST tracks and clear state."""
        return _tuples_to_closed_events(self._core.flush_closed())

    def reset(self) -> None:
        """Reset Rust tracker state and restart 1-based local_id allocation."""
        self._core.reset()
