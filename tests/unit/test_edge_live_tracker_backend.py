"""The shipped live 4-camera config must run the Rust SCT backend when it is installed."""

from __future__ import annotations

import io
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

import edge.main as edge_main
from common.logging import get_logger
from edge.detectors.base import BaseDetector, empty_detection
from edge.main import EdgeWorker
from tracking.sct.improved_tracker import ImprovedSCTTracker
from tracking.sct.rust_backend import is_rust_sct_available

_requires_rust_wheel = pytest.mark.skipif(
    not is_rust_sct_available(), reason="cv_edge_sdk_rs wheel is not installed"
)

_LIVE_CONFIG = Path(__file__).resolve().parents[2] / "configs/edge/sim_4cam_trt_fp16.yaml"


class _NoopDetector(BaseDetector):
    def warmup(self) -> None:
        return None

    def predict_batch(self, frames: list[np.ndarray]) -> list[Any]:
        return [empty_detection() for _ in frames]


def _build_live_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EdgeWorker:
    """Build the worker from the shipped YAML, minus the GPU engines and the dataset topology."""
    cfg = yaml.safe_load(_LIVE_CONFIG.read_text(encoding="utf-8"))
    cfg.pop("topology_path")
    path = tmp_path / "live.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(
        edge_main, "create_reid_embedder", lambda _cfg: SimpleNamespace(embedding_dim=512)
    )
    return EdgeWorker.from_config(
        path, detector_override=_NoopDetector(), metrics_port_override=None
    )


@_requires_rust_wheel
def test_live_config_resolves_every_camera_to_the_rust_tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _build_live_worker(tmp_path, monkeypatch)

    assert {cam: trk.backend for cam, trk in worker._trackers.items()} == {
        "C01": "rust",
        "C02": "rust",
        "C03": "rust",
        "C04": "rust",
    }


def test_live_config_still_starts_on_python_when_the_rust_wheel_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cv_edge_sdk.tracking.tracker._load_rust_tracker_cls", lambda: None)

    worker = _build_live_worker(tmp_path, monkeypatch)

    assert {trk.backend for trk in worker._trackers.values()} == {"python"}


class _BrokenRustTracker:
    """A wheel that imports fine but cannot build a tracker (e.g. built from another SDK)."""

    def __init__(self, _config: Any) -> None:
        raise ValueError("unknown field `stage4_low_include_lost`")


def test_live_config_falls_back_to_python_when_the_rust_constructor_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "cv_edge_sdk.tracking.tracker._load_rust_tracker_cls", lambda: _BrokenRustTracker
    )
    stream = io.StringIO()
    monkeypatch.setattr(edge_main, "get_logger", partial(get_logger, stream=stream))

    worker = _build_live_worker(tmp_path, monkeypatch)

    assert {trk.backend for trk in worker._trackers.values()} == {"python"}
    records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    failures = [r for r in records if "falling back to python" in r["msg"]]
    assert failures
    assert failures[0]["level"] == "WARNING"
    assert "unknown field `stage4_low_include_lost`" in failures[0]["msg"]


def test_explicit_rust_backend_does_not_fall_back_when_the_constructor_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cv_edge_sdk.tracking.tracker._load_rust_tracker_cls", lambda: _BrokenRustTracker
    )
    monkeypatch.setattr("tracking.sct.rust_backend.load_rust_sct_module", lambda: None)

    with pytest.raises(ValueError, match="unknown field"):
        ImprovedSCTTracker(backend="rust")


@pytest.mark.parametrize(
    ("wheel_present", "expected"),
    [pytest.param(True, "rust", marks=_requires_rust_wheel), (False, "python")],
)
def test_worker_logs_the_resolved_tracker_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wheel_present: bool, expected: str
) -> None:
    """`auto` may fall back, so the log must say which backend is really running."""
    if not wheel_present:
        monkeypatch.setattr("cv_edge_sdk.tracking.tracker._load_rust_tracker_cls", lambda: None)
    stream = io.StringIO()
    monkeypatch.setattr(edge_main, "get_logger", partial(get_logger, stream=stream))

    _build_live_worker(tmp_path, monkeypatch)

    records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    matching = [r for r in records if r["msg"] == "SCT tracker backend resolved"]
    assert len(matching) == 1
    assert matching[0]["context"] == {
        "requested": "auto",
        "resolved": {cam: expected for cam in ("C01", "C02", "C03", "C04")},
    }
