"""Lazy adapter for the Rust PyO3 tracker extension (`cv_edge_sdk_rs`)."""

from __future__ import annotations

import importlib
from typing import Any


def is_rust_sct_available() -> bool:
    """Return True if the compiled ``cv_edge_sdk_rs`` extension can be imported."""
    try:
        mod = importlib.import_module("cv_edge_sdk_rs")
    except (ImportError, OSError):
        return False
    return hasattr(mod, "PyRustUnifiedTracker")


def load_rust_sct_module() -> Any:
    """Import ``cv_edge_sdk_rs`` or raise standard ``RuntimeError`` when missing."""
    try:
        mod = importlib.import_module("cv_edge_sdk_rs")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Rust SCT backend requested ('cv_edge_sdk_rs'), but the extension could not be "
            "imported. Build crates/cv-edge-sdk-rs wheel or use backend='python'."
        ) from exc
    if not hasattr(mod, "PyRustUnifiedTracker"):
        raise RuntimeError(
            "Imported 'cv_edge_sdk_rs' module does not expose 'PyRustUnifiedTracker'."
        )
    return mod
