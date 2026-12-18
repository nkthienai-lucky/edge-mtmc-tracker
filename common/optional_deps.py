"""Messages for optional, opt-in dependencies (kept out of the default install)."""

from __future__ import annotations

ULTRALYTICS_MISSING_MESSAGE = (
    "The 'ultralytics' package is not installed. It is AGPL-3.0 licensed and is therefore an "
    "optional extra, not part of the default install. It is required by UltralyticsDetector "
    "(detector type 'ultralytics', the edge default) and by ops/export_trt.py when exporting "
    ".pt weights to ONNX. Install it explicitly: `uv sync --extra yolo` "
    "(or `pip install 'edge-mtmc-tracker[yolo]'` / `pip install 'ultralytics>=8.3.0'`). "
    "To avoid it, use `--detector trt` with a pre-exported engine or `--detector color_box`."
)


def ultralytics_missing_error() -> ImportError:
    """Return the actionable ImportError raised when the ``yolo`` extra is absent."""
    return ImportError(ULTRALYTICS_MISSING_MESSAGE, name="ultralytics")
