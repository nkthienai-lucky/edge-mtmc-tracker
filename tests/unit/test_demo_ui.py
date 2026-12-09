"""Unit tests for the zero-build air-gapped 2D Tactical Map Demo UI."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from central.api import create_app


class _ScriptAndAttrCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[str] = []
        self.external_attrs: list[tuple[str, str, str]] = []
        self.inline_event_attrs: list[tuple[str, str]] = []
        self._in_script = False
        self._script_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        for attr_name, attr_val in attrs:
            name_lower = attr_name.lower()
            val = attr_val or ""
            if name_lower.startswith("on"):
                self.inline_event_attrs.append((tag_lower, name_lower))
            if name_lower in {"src", "href"} and re.search(r"https?://", val, re.IGNORECASE):
                self.external_attrs.append((tag_lower, name_lower, val))
        if tag_lower == "script":
            self._in_script = True
            self._script_chunks = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self._in_script = False
            self.scripts.append("".join(self._script_chunks))
            self._script_chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_chunks.append(data)


def _fetch_ui_html() -> str:
    app = create_app(enable_nats=False)
    with TestClient(app) as client:
        res_root = client.get("/")
        assert res_root.status_code == 200
        assert "text/html" in res_root.headers.get("content-type", "")

        res_ui = client.get("/ui")
        assert res_ui.status_code == 200
        assert "text/html" in res_ui.headers.get("content-type", "")
        assert res_root.text == res_ui.text
        return res_root.text


def test_demo_ui_served_and_airgapped() -> None:
    html = _fetch_ui_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)

    assert len(parser.scripts) >= 1, "Expected embedded <script> block in index.html"
    assert parser.external_attrs == [], f"External CDN URLs forbidden: {parser.external_attrs}"
    assert not re.search(r"https?://", html, re.IGNORECASE), (
        "Air-gapped UI must contain zero http:// or https:// URLs"
    )
    assert not re.search(r"@import\s+url\(", html, re.IGNORECASE)


def test_demo_ui_strict_dom_xss_guards() -> None:
    html = _fetch_ui_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)

    assert parser.inline_event_attrs == [], (
        f"Inline event handler attributes forbidden: {parser.inline_event_attrs}"
    )
    html_without_scripts = re.sub(
        r"<script\b[^>]*>.*?</script>",
        "",
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    assert not re.search(r"\bon[a-z]+\s*=", html_without_scripts, re.IGNORECASE)

    forbidden_patterns = (
        r"\.innerHTML\b",
        r"\.outerHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\b",
        r"\beval\s*\(",
        r"\bnew\s+Function\b",
    )
    for pattern in forbidden_patterns:
        assert not re.search(pattern, html), f"Forbidden DOM-XSS sink matched: {pattern}"

    script_src = "\n".join(parser.scripts)
    assert "document.createElement" in script_src
    assert ".textContent" in script_src
    assert "addEventListener" in script_src
    assert "encodeURIComponent" in script_src


def test_demo_ui_required_endpoints_canvas_and_ws_resilience() -> None:
    html = _fetch_ui_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)
    script_src = "\n".join(parser.scripts)

    required_substrings = [
        "/api/v1/cameras/topology",
        "/api/v1/cameras/",
        "/rois",
        "/api/v1/alerts",
        "/api/v1/tracks/global/",
        "/ws/live-map",
        "devicePixelRatio",
        "ResizeObserver",
        "wss:",
        "ws:",
        "onopen",
        "zone_id",
        "no_parking",
        "restricted_zone",
        "virtual_fence",
        "sensitive_zone",
        "abandon_zone",
        "owner_global_id",
        "CONFIRMED",
        "false_positive",
    ]
    for token in required_substrings:
        assert token in script_src or token in html, f"Missing required UI capability token: {token}"

    # Verify zero-span world bounds clamping (at least 20.0 m) and [0, 100] fallback
    assert re.search(r"Math\.max\([^)]*20(?:\.0)?\)", script_src), (
        "Expected Math.max(..., 20.0) world span guard against division-by-zero"
    )
    assert "100" in script_src

    # Verify drawTracks filters out non-world tracks (matches collectWorldBoundsPoints/drawRois)
    draw_tracks_match = re.search(
        r"function\s+drawTracks\s*\([^)]*\)\s*\{.*?\n {6}\}",
        script_src,
        re.DOTALL,
    )
    assert draw_tracks_match is not None
    assert 'coord_space !== "world"' in draw_tracks_match.group(0)

    # Verify fetchAlerts uses monotonic alertsFetchSeq + AbortController without wiping alertsById
    fetch_alerts_match = re.search(
        r"async\s+function\s+fetchAlerts\s*\(\)\s*\{.*?\n {6}\}",
        script_src,
        re.DOTALL,
    )
    assert fetch_alerts_match is not None
    fetch_alerts_body = fetch_alerts_match.group(0)
    assert "/api/v1/alerts?limit=500" in fetch_alerts_body
    assert "state.alertsById.clear()" not in fetch_alerts_body
    assert "alertsFetchSeq" in fetch_alerts_body
    assert "AbortController" in fetch_alerts_body

    # Verify filterRuleType / filterState do NOT issue redundant fetchAlerts() calls
    for filter_name in ("filterRuleType", "filterState"):
        m = re.search(
            rf"dom\.{filter_name}\.addEventListener\(\s*\"change\".*?\n\s*\}}\);",
            script_src,
            re.DOTALL,
        )
        assert m is not None
        assert "fetchAlerts(" not in m.group(0)

    # Verify ROI delete/toggle controls, per-camera polygon preservation, and pixel-space mode
    assert "toggleRoiEnabled" in script_src
    assert "deleteRoi" in script_src
    assert "viewCoordSpace" in script_src
    assert '"pixel"' in script_src
    assert "renderedWorldZoneIds.has(roi.zone_id)" not in script_src

    # Verify MONO_FONT is cached once rather than calling getComputedStyle per frame
    assert "const MONO_FONT" in script_src
    assert script_src.count("getComputedStyle(") == 1


def test_demo_ui_javascript_syntax_valid() -> None:
    html = _fetch_ui_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)
    assert parser.scripts, "Expected at least one <script> block"

    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node binary not installed on host")

    script_src = "\n".join(parser.scripts)
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", encoding="utf-8", delete=False) as tmp:
        tmp.write(script_src)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [node_bin, "--check", str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}\n{proc.stdout}"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_demo_ui_m6_config_and_go2rtc_live_cameras_panel() -> None:
    html = _fetch_ui_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)
    script_src = "\n".join(parser.scripts)

    required_m6_tokens = [
        "/api/v1/ui/config",
        "/go2rtc/api/ws",
        "/go2rtc/api/frame.jpeg",
        "live-cameras-panel",
        "liveCamerasGrid",
        "btn-toggle-cameras",
        "sanitizeGo2rtcBaseUrl",
        "stopLiveCameras",
        "MediaSource",
    ]
    for token in required_m6_tokens:
        assert token in script_src or token in html, f"Missing M6 Live Cameras UI token: {token}"

    # Verify MSE flushQueue trims buffer with early return BEFORE sb.appendBuffer
    flush_match = re.search(
        r"const\s+flushQueue\s*=\s*\(\)\s*=>\s*\{.*?\n\s{8}\};",
        script_src,
        re.DOTALL,
    )
    assert flush_match is not None, "Expected flushQueue definition inside startMseCameraStream"
    flush_body = flush_match.group(0)
    assert "session.disposed" in flush_body
    assert 'session.mode !== "mse"' in flush_body
    assert "sb.updating" in flush_body

    remove_match = re.search(r"sb\.remove\([^;]+\);\s*return;", flush_body, re.DOTALL)
    append_match = re.search(r"sb\.appendBuffer\(", flush_body)
    assert remove_match is not None, "Expected sb.remove(...); return; in flushQueue"
    assert append_match is not None, "Expected sb.appendBuffer(...) in flushQueue"
    assert remove_match.end() < append_match.start(), (
        "sb.remove(...) + early return must execute before sb.appendBuffer(...)"
    )

    # Verify sourceopen guards against disposed or non-mse session
    sourceopen_match = re.search(
        r'ms\.addEventListener\(\s*"sourceopen"\s*,\s*\(\)\s*=>\s*\{.*?\n\s{8}\}\);',
        script_src,
        re.DOTALL,
    )
    assert sourceopen_match is not None
    sourceopen_head = sourceopen_match.group(0)[:200]
    assert "session.disposed" in sourceopen_head
    assert 'session.mode !== "mse"' in sourceopen_head

    # Verify startJpegFallback pauses/clears video via releaseMseMedia before revoking objectUrl
    release_match = re.search(
        r"function\s+releaseMseMedia\s*\([^)]*\)\s*\{.*?\n\s{6}\}",
        script_src,
        re.DOTALL,
    )
    assert release_match is not None
    release_body = release_match.group(0)
    pause_idx = release_body.find("session.video.pause()")
    revoke_idx = release_body.find("URL.revokeObjectURL")
    assert pause_idx != -1 and revoke_idx != -1 and pause_idx < revoke_idx

    jpeg_fallback_match = re.search(
        r"function\s+startJpegFallback\s*\([^)]*\)\s*\{.*?\n\s{6}\}",
        script_src,
        re.DOTALL,
    )
    assert jpeg_fallback_match is not None
    assert "releaseMseMedia(session)" in jpeg_fallback_match.group(0)

    # Verify fetchTopology sorts camera IDs consistently before comparing liveCameraIdsKey
    topo_match = re.search(
        r"async\s+function\s+fetchTopology\s*\([^)]*\)\s*\{.*?\n\s{6}\}",
        script_src,
        re.DOTALL,
    )
    assert topo_match is not None
    assert ".sort(" in topo_match.group(0)


def test_demo_ui_m6_tier2_verdict_and_merged_events() -> None:
    html = _fetch_ui_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)
    script_src = "\n".join(parser.scripts)

    required_m6_tokens = [
        "tier2_verdict",
        "Tier-2 Confirmed",
        "Tier-2 Suppressed",
        "Tier-2 Local Fallback",
        "merged_events",
        "global_id.merged",
        "source_global_id",
        "target_global_id",
        "handleMergedEvents",
    ]
    for token in required_m6_tokens:
        assert token in script_src or token in html, f"Missing M6 Tier-2/Merge UI token: {token}"

