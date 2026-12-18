"""`ultralytics` (AGPL-3.0) is an optional `yolo` extra: the default install must not need it."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ACTIONABLE = re.compile(r"uv sync --extra yolo.*\[yolo\]", re.DOTALL)


def _load_detector_module_without_ultralytics(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """Import a private copy of the detector module while `ultralytics` is unimportable."""
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # `import ultralytics` -> ImportError
    path = _REPO_ROOT / "edge" / "detectors" / "ultralytics_detector.py"
    spec = importlib.util.spec_from_file_location("_ultralytics_detector_probe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_detector_without_ultralytics_raises_actionable_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _load_detector_module_without_ultralytics(monkeypatch)
    assert module.YOLO is None and module.ultralytics is None

    # Construction and cache bookkeeping stay usable (weights are not loaded yet) ...
    det = module.UltralyticsDetector(model_path=tmp_path / "m.pt", device="cpu", use_half=False)
    assert det.cache_metadata()["ultralytics_version"] == "not-installed"
    assert det.predict_batch([]) == []

    # ... but anything that needs the weights fails loudly and says how to fix it.
    for call in (det.warmup, lambda: det.predict_batch([object()])):
        with pytest.raises(ImportError, match=r"ultralytics") as excinfo:
            call()
        assert _ACTIONABLE.search(str(excinfo.value)), str(excinfo.value)
        assert excinfo.value.name == "ultralytics"
        assert isinstance(excinfo.value.__cause__, ImportError)


def test_export_yolo_onnx_without_ultralytics_raises_actionable_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from ops.export_trt import export_yolo_onnx

    weights = tmp_path / "w.pt"
    weights.write_bytes(b"not-a-real-checkpoint")
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(ImportError) as excinfo:
        export_yolo_onnx(weights, tmp_path / "out.onnx")
    assert _ACTIONABLE.search(str(excinfo.value)), str(excinfo.value)


def test_rest_of_package_imports_without_ultralytics() -> None:
    code = (
        "import sys; sys.modules['ultralytics'] = None; "
        "import edge.detectors, edge.main, eval.run_sct_eval, eval.run_mtmc_eval, "
        "ops.export_trt; "
        "from edge.detectors import ColorBoxDetector; ColorBoxDetector(); "
        "from edge.detectors.ultralytics_detector import UltralyticsDetector; "
        "UltralyticsDetector(device='cpu')"  # constructing must not need the package
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_ultralytics_is_only_an_optional_extra_in_pyproject_and_lock() -> None:
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    core = [str(dep).lower() for dep in project["dependencies"]]
    assert not [dep for dep in core if dep.startswith("ultralytics")], core
    extras = project["optional-dependencies"]
    assert any(dep.lower().startswith("ultralytics") for dep in extras["yolo"])

    lock = tomllib.loads((_REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    root = next(pkg for pkg in lock["package"] if pkg["name"] == project["name"])
    default_deps = {dep["name"] for dep in root["dependencies"]}
    assert "ultralytics" not in default_deps
    assert {dep["name"] for dep in root["optional-dependencies"]["yolo"]} == {"ultralytics"}
    # Nothing else in the lock may depend on it (it would re-enter the default install).
    dependents = {
        pkg["name"]
        for pkg in lock["package"]
        if pkg["name"] != project["name"]
        and any(dep["name"] == "ultralytics" for dep in pkg.get("dependencies", []))
    }
    assert dependents == set()
