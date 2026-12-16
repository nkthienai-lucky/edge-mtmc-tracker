"""The central image installs cv-edge-sdk with plain pip, so its pin can drift from uv.lock."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SDK_GIT_URL = "https://github.com/nkthienai-lucky/cv-edge-sdk.git"


def _uv_lock_sdk_commit() -> str:
    lock = tomllib.loads((_REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    sources = [p["source"] for p in lock["package"] if p["name"] == "cv-edge-sdk"]
    assert len(sources) == 1, sources
    git_source = sources[0]["git"]
    assert git_source.startswith(_SDK_GIT_URL), git_source
    commit = git_source.rpartition("#")[2]
    assert re.fullmatch(r"[0-9a-f]{40}", commit), git_source
    return commit


def test_dockerfile_central_pins_the_sdk_commit_resolved_by_uv_lock() -> None:
    dockerfile = (_REPO_ROOT / "ops" / "Dockerfile.central").read_text(encoding="utf-8")
    refs = re.findall(
        rf"cv-edge-sdk\s*@\s*git\+{re.escape(_SDK_GIT_URL)}@([^\s\"'#]+)", dockerfile
    )
    assert refs == [_uv_lock_sdk_commit()], (
        "ops/Dockerfile.central must install exactly the cv-edge-sdk commit that uv.lock "
        "resolves (use the full 40-character SHA, not a tag or branch)"
    )
