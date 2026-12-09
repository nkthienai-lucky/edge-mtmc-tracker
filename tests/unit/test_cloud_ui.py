"""Unit tests for the zero-build air-gapped Cloud Tactical Dashboard UI."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

PUBLIC_DIR = Path(__file__).resolve().parents[2] / "cloud" / "worker" / "public"
INDEX_HTML = PUBLIC_DIR / "index.html"
REDIRECTS_FILE = PUBLIC_DIR / "_redirects"
HEADERS_FILE = PUBLIC_DIR / "_headers"


class _ScriptAndAttrCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[str] = []
        self.styles: list[str] = []
        self.external_attrs: list[tuple[str, str, str]] = []
        self.inline_event_attrs: list[tuple[str, str]] = []
        self.password_inputs: list[dict[str, str]] = []
        self._in_script = False
        self._in_style = False
        self._script_chunks: list[str] = []
        self._style_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        attr_map: dict[str, str] = {}
        for attr_name, attr_val in attrs:
            name_lower = attr_name.lower()
            val = attr_val or ""
            attr_map[name_lower] = val
            if name_lower.startswith("on"):
                self.inline_event_attrs.append((tag_lower, name_lower))
            if name_lower in {"src", "href"} and (
                re.search(r"https?://", val, re.IGNORECASE) or val.strip().startswith("//")
            ):
                self.external_attrs.append((tag_lower, name_lower, val))
        if tag_lower == "input" and attr_map.get("type", "").lower() == "password":
            self.password_inputs.append(attr_map)
        if tag_lower == "script":
            self._in_script = True
            self._script_chunks = []
        if tag_lower == "style":
            self._in_style = True
            self._style_chunks = []

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower == "script" and self._in_script:
            self._in_script = False
            self.scripts.append("".join(self._script_chunks))
            self._script_chunks = []
        if tag_lower == "style" and self._in_style:
            self._in_style = False
            self.styles.append("".join(self._style_chunks))
            self._style_chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_chunks.append(data)
        if self._in_style:
            self._style_chunks.append(data)


def _read_cloud_html() -> str:
    assert INDEX_HTML.is_file(), f"Missing Cloud UI file: {INDEX_HTML}"
    return INDEX_HTML.read_text(encoding="utf-8")


def test_cloud_public_redirects_and_security_headers() -> None:
    assert REDIRECTS_FILE.is_file(), f"Missing {REDIRECTS_FILE}"
    redirects_txt = REDIRECTS_FILE.read_text(encoding="utf-8")
    assert re.search(r"^/ui\s+/\s+302\s*$", redirects_txt, re.MULTILINE), (
        f"Expected '/ui / 302' in {REDIRECTS_FILE}"
    )

    assert HEADERS_FILE.is_file(), f"Missing {HEADERS_FILE}"
    headers_txt = HEADERS_FILE.read_text(encoding="utf-8")
    assert "X-Content-Type-Options: nosniff" in headers_txt
    assert "X-Frame-Options: DENY" in headers_txt
    assert "Referrer-Policy: no-referrer" in headers_txt
    assert "Content-Security-Policy:" in headers_txt
    assert "img-src 'self' blob: data: https:" in headers_txt
    assert "default-src 'self'" in headers_txt
    assert "media-src 'self' blob: https:" in headers_txt
    assert "connect-src 'self' https: wss:" in headers_txt


def test_cloud_ui_airgapped_zero_external_cdns_or_http_literals() -> None:
    html = _read_cloud_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)

    assert len(parser.scripts) >= 1, "Expected inline <script> block in cloud index.html"
    assert len(parser.styles) >= 1, "Expected inline <style> block in cloud index.html"
    assert parser.external_attrs == [], f"External CDN URLs forbidden: {parser.external_attrs}"
    assert not re.search(r"https?://", html, re.IGNORECASE), (
        "Cloud UI HTML/JS must contain zero literal http:// or https:// strings"
    )
    assert not re.search(r"@import\s+url\(", html, re.IGNORECASE)


def test_cloud_ui_strict_dom_xss_guards_and_token_hygiene() -> None:
    html = _read_cloud_html()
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
    for required_api in (
        "document.createElement",
        ".textContent",
        "addEventListener",
        "encodeURIComponent",
        "URL.createObjectURL",
        "URL.revokeObjectURL",
        "sessionStorage",
        "Authorization",
        "Bearer",
    ):
        assert required_api in script_src, f"Missing required safe API usage: {required_api}"

    assert len(parser.password_inputs) >= 1, "Expected password input for OPERATOR_API_TOKEN"
    assert not re.search(
        r"\.value\s*=[^;]*sessionStorage\.getItem",
        script_src,
    ), "Must NEVER auto-fill any input value from sessionStorage"
    assert "Session token active" in html


def _extract_js_block(script_src: str, header_pattern: str) -> str:
    match = re.search(header_pattern, script_src, re.DOTALL)
    assert match is not None, f"Missing JS block matching: {header_pattern}"
    start = match.start()
    brace_start = script_src.find("{", match.end() - 1)
    assert brace_start != -1, f"Missing opening brace for: {header_pattern}"
    depth = 0
    in_str: str | None = None
    escaped = False
    for idx in range(brace_start, len(script_src)):
        ch = script_src[idx]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in {'"', "'", "`"}:
            in_str = ch
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return script_src[start : idx + 1]
    raise AssertionError(f"Unbalanced braces in JS block: {header_pattern}")


def test_cloud_ui_required_endpoints_canvas_evidence_reid_and_mse() -> None:
    html = _read_cloud_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)
    script_src = "\n".join(parser.scripts)

    required_tokens = [
        "/api/v1/ui/config",
        "/api/v1/cameras/topology",
        "/api/v1/alerts",
        "/api/v1/tracks/global",
        "/api/v1/search/reid",
        "/evidence/",
        "/go2rtc/api/ws",
        "/go2rtc/api/frame.jpeg",
        "sanitizeLiveTunnelUrl",
        "tier2_verdict",
        "has_embedding",
        "tracklet_uid",
        "alertsRenderSeq",
        "isConnected",
        "Search Similar",
        "devicePixelRatio",
        "ResizeObserver",
        "beforeunload",
        "MediaSource",
    ]
    for token in required_tokens:
        assert token in script_src or token in html, f"Missing Cloud UI capability token: {token}"

    assert re.search(
        r"\^\(crops\|replays\)\\\/\[A-Za-z0-9_-\]\{1,96\}\\\.\(jpg\|jpeg\|rrd\)\$",
        script_src,
    ), "Expected evidenceKey validation regex matching ^(crops|replays)/[A-Za-z0-9_-]{1,96}\\.(jpg|jpeg|rrd)$"

    assert re.search(r"Math\.max\([^)]*20(?:\.0)?\)", script_src), (
        "Expected Math.max(..., 20.0) world span guard against division-by-zero"
    )

    flush_body = _extract_js_block(script_src, r"const\s+flushQueue\s*=\s*\(\)\s*=>\s*\{")
    remove_match = re.search(r"sb\.remove\([^;]+\);\s*return;", flush_body, re.DOTALL)
    append_match = re.search(r"sb\.appendBuffer\(", flush_body)
    assert remove_match is not None, "Expected sb.remove(...); return; in flushQueue"
    assert append_match is not None, "Expected sb.appendBuffer(...) in flushQueue"
    assert remove_match.end() < append_match.start(), (
        "sb.remove(...) + early return must run before sb.appendBuffer(...)"
    )


def test_cloud_ui_javascript_syntax_and_url_sanitizer_harness() -> None:
    html = _read_cloud_html()
    parser = _ScriptAndAttrCollector()
    parser.feed(html)
    assert parser.scripts, "Expected at least one <script> block"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary must be installed to validate Cloud UI JavaScript"

    script_src = "\n".join(parser.scripts)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        script_path = tmp_dir / "cloud_ui.mjs"
        script_path.write_text(script_src, encoding="utf-8")

        syntax_proc = subprocess.run(
            [node_bin, "--check", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax_proc.returncode == 0, (
            f"node --check failed:\n{syntax_proc.stderr}\n{syntax_proc.stdout}"
        )

        harness_path = tmp_dir / "harness.mjs"
        harness_path.write_text(
            f"""
import assert from "node:assert/strict";
let exported = null;
globalThis.__CLOUD_UI_TEST_HOOK__ = (api) => {{ exported = api; }};
await import({json.dumps(script_path.as_uri())});
assert.ok(exported && typeof exported.sanitizeLiveTunnelUrl === "function", "sanitizeLiveTunnelUrl exported");
assert.ok(typeof exported.isValidEvidenceKey === "function", "isValidEvidenceKey exported");

const {{ sanitizeLiveTunnelUrl, isValidEvidenceKey }} = exported;
assert.equal(sanitizeLiveTunnelUrl("//evil.com"), null);
assert.equal(sanitizeLiveTunnelUrl("https://user:pass@host"), null);
assert.equal(sanitizeLiveTunnelUrl("http://plain"), null);
assert.equal(sanitizeLiveTunnelUrl("javascript:alert(1)"), null);
assert.equal(sanitizeLiveTunnelUrl("https://cam.example.com?token=1"), null);
assert.equal(sanitizeLiveTunnelUrl("https://cam.example.com#frag"), null);
assert.equal(sanitizeLiveTunnelUrl("/go2rtc/../etc"), null);
assert.equal(sanitizeLiveTunnelUrl("/go2rtc"), "/go2rtc");
assert.equal(sanitizeLiveTunnelUrl("https://cam.example.com"), "https://cam.example.com");
assert.equal(sanitizeLiveTunnelUrl("https://cam.example.com/go2rtc/"), "https://cam.example.com/go2rtc");

assert.equal(isValidEvidenceKey("crops/alrt_cam01_001.jpg"), true);
assert.equal(isValidEvidenceKey("replays/trk-42.rrd"), true);
assert.equal(isValidEvidenceKey("../secret.jpg"), false);
assert.equal(isValidEvidenceKey("crops/nested/a.jpg"), false);
assert.equal(isValidEvidenceKey("crops/bad.png"), false);
console.log("CLOUD_UI_NODE_HARNESS_OK");
""",
            encoding="utf-8",
        )

        harness_proc = subprocess.run(
            [node_bin, str(harness_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert harness_proc.returncode == 0, (
            f"Node harness failed:\n{harness_proc.stderr}\n{harness_proc.stdout}"
        )
        assert "CLOUD_UI_NODE_HARNESS_OK" in harness_proc.stdout
