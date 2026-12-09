import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType

from common.errors import ErrorCode
from common.logging import get_logger, scrub_secrets


def test_scrub_secrets_and_rate_limiter_with_fake_clock():
    raw = {
        "rtsp": "rtsp://admin:s3cr3t@10.0.0.5:554/s1",
        "nested": [{"nats": "nats://u:pw@host:4222", "api_key": "abc"}],
    }
    cleaned = scrub_secrets(raw)
    assert (
        "s3cr3t" not in json.dumps(cleaned)
        and "pw" not in json.dumps(cleaned)
        and cleaned["nested"][0]["api_key"] == "[REDACTED]"
    )

    now = [0.0]
    buf = io.StringIO()
    log = get_logger("edge-node", edge_node_id="edge-01", clock=lambda: now[0], stream=buf)
    for _ in range(50):
        log.error(
            "timeout rtsp://admin:pass@host/1",
            cam_id="cam_01",
            error_code=ErrorCode.CV_INGEST_001,
        )
    log.info("info1")
    log.info("info2")
    now[0] = 10.5
    log.error("timeout again", cam_id="cam_01", error_code=ErrorCode.CV_INGEST_001)
    lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert len(lines) == 4  # 1st error + 2 INFOs (never suppressed!) + 2nd error after 10s
    assert lines[0]["suppressed_count"] == 0 and lines[3]["suppressed_count"] == 49
    assert "pass" not in lines[0]["msg"]


def test_scrub_secrets_uris_bearer_and_sensitive_keys():
    payload = {
        "valkey": "valkey://:vpass@redis:6379/0",
        "postgres": "postgres://pguser:pgpass@db:5432/mtmc",
        "auth": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig",
        "header": "api-key: supersecretkey123",
        "Password": "my-password",
        "nested": {
            "PASSWD": "x",
            "secret": "y",
            "token": "z",
            "Authorization": "Bearer abc",
            "DSN": "postgres://a:b@c/d",
        },
    }
    cleaned = scrub_secrets(payload)
    dumped = json.dumps(cleaned)
    for forbidden in ("vpass", "pgpass", "eyJhbGciOi", "supersecretkey123", "my-password"):
        assert forbidden not in dumped
    assert cleaned["Password"] == "[REDACTED]"
    assert cleaned["nested"]["PASSWD"] == "[REDACTED]"
    assert cleaned["nested"]["secret"] == "[REDACTED]"
    assert cleaned["nested"]["token"] == "[REDACTED]"
    assert cleaned["nested"]["Authorization"] == "[REDACTED]"
    assert cleaned["nested"]["DSN"] == "[REDACTED]"


def test_rate_limiter_scopes_by_cam_and_error_code_and_logs_schema_fields():
    now = [100.0]
    buf = io.StringIO()
    log = get_logger("central-api", clock=lambda: now[0], stream=buf)

    log.warning(
        "corrupt frame",
        cam_id="cam_01",
        frame_id=42,
        error_code=ErrorCode.CV_INGEST_002,
        latency_ms=3.5,
        trace_id="tr_123",
        context={"token": "secret-val", "attempt": 1},
    )
    # Different error_code on same cam -> NOT suppressed
    log.error("bus timeout", cam_id="cam_01", error_code=ErrorCode.CV_BUS_001)
    # Same error_code on different cam -> NOT suppressed
    log.warning("corrupt frame cam2", cam_id="cam_02", error_code=ErrorCode.CV_INGEST_002)

    lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert len(lines) == 3
    first = lines[0]
    for field in (
        "ts_iso",
        "level",
        "service",
        "edge_node_id",
        "cam_id",
        "frame_id",
        "trace_id",
        "error_code",
        "msg",
        "latency_ms",
        "suppressed_count",
        "context",
    ):
        assert field in first
    assert first["level"] == "WARNING"
    assert first["service"] == "central-api"
    assert first["context"]["token"] == "[REDACTED]"
    assert first["context"]["attempt"] == 1


def test_scrub_secrets_redacts_quoted_and_unquoted_inline_kv_secrets():
    line = (
        "connect user=alice password=\"my secret\" token='abc 123' "
        'api_key="foo", authorization=\'short\' passwd="a \\"b\\" c" '
        'secret="x,y;z" dsn="" password=unquoted_pw '
        'payload={"token": "json_secret"} next=ok'
    )
    scrubbed = scrub_secrets(line)
    for leaked in (
        "my secret",
        "abc 123",
        "foo",
        "short",
        'a \\"b\\" c',
        "x,y;z",
        "unquoted_pw",
        "json_secret",
    ):
        assert leaked not in scrubbed
    assert "user=alice" in scrubbed
    assert "next=ok" in scrubbed
    assert scrubbed.count("[REDACTED]") == 9


def test_scrub_secrets_handles_mapping_set_exception_bytes_and_json_fallback() -> None:
    class _SecretStringer:
        def __str__(self) -> str:
            return "Bearer custom_obj_secret rtsp://u:p@ss@host/1"

    proxy = MappingProxyType(
        {
            "api_key": "secret-1",
            "urls": {"rtsp://admin:pass@10.0.0.1/s1", "Bearer set_tok_123"},
            "frozen": frozenset({b"token=bytes_tok_123"}),
            "err": ValueError("DB_PASSWORD=exc_pw_999"),
            "raw": b"Authorization: Basic dXNlcjpwYXNz \xff",
        }
    )
    cleaned = scrub_secrets(proxy)
    assert isinstance(cleaned, dict)
    assert cleaned["api_key"] == "[REDACTED]"
    assert isinstance(cleaned["urls"], set)
    assert all("pass" not in item and "set_tok_123" not in item for item in cleaned["urls"])
    assert isinstance(cleaned["frozen"], frozenset)
    assert all("bytes_tok_123" not in item for item in cleaned["frozen"])
    assert isinstance(cleaned["err"], str) and "exc_pw_999" not in cleaned["err"]
    assert isinstance(cleaned["raw"], str) and "dXNlcjpwYXNz" not in cleaned["raw"]

    buf = io.StringIO()
    log = get_logger("edge.worker", stream=buf)
    log.error(
        ValueError("CLOUDFLARE_API_TOKEN=cf_tok_123"),  # type: ignore[arg-type]
        context={"custom": _SecretStringer(), "set_val": {"GEMINI_API_KEY=gem_123"}},
    )
    log.warning(_SecretStringer())  # type: ignore[arg-type]
    raw_out = buf.getvalue()
    for leaked in ("cf_tok_123", "custom_obj_secret", "p@ss", "gem_123"):
        assert leaked not in raw_out
    lines = [json.loads(line) for line in raw_out.strip().splitlines()]
    assert len(lines) == 2
    assert "[REDACTED]" in lines[0]["msg"]
    assert "[REDACTED]" in lines[0]["context"]["custom"]
    assert "[REDACTED]" in lines[1]["msg"]


def test_scrub_secrets_prefixed_env_basic_auth_uri_at_and_query_params() -> None:
    msg = (
        "GEMINI_API_KEY=AIzaSySecret123 CLOUDFLARE_API_TOKEN=cf_secret_456 "
        "access_token=abc&next=1 DB_PASSWORD=dbpass secret_key=sk_123 "
        "Authorization: Basic dXNlcjpwYXNz "
        "Authorization: Bearer tok:with/special!chars "
        "rtsp://admin:p@ss:w0rd@10.0.0.5:554/s1?email=a@b.com "
        "https://example.com/hook?email=a@b.com&token=qtok&next=2"
    )
    scrubbed = scrub_secrets(msg)
    for leaked in (
        "AIzaSySecret123",
        "cf_secret_456",
        "abc",
        "dbpass",
        "sk_123",
        "dXNlcjpwYXNz",
        "tok:with/special!chars",
        "p@ss:w0rd",
        "qtok",
    ):
        assert leaked not in scrubbed
    assert "GEMINI_API_KEY=[REDACTED]" in scrubbed
    assert "CLOUDFLARE_API_TOKEN=[REDACTED]" in scrubbed
    assert "access_token=[REDACTED]&next=1" in scrubbed
    assert "DB_PASSWORD=[REDACTED]" in scrubbed
    assert "secret_key=[REDACTED]" in scrubbed
    assert "Authorization: [REDACTED]" in scrubbed
    assert "rtsp://***:***@10.0.0.5:554/s1?email=a@b.com" in scrubbed
    assert "https://example.com/hook?email=a@b.com&token=[REDACTED]&next=2" in scrubbed
    # Verify idempotency on already-redacted strings
    assert scrub_secrets(scrubbed) == scrubbed


def test_structured_logger_multithread_rate_limit_contention() -> None:
    now = [0.0]
    now_lock = threading.Lock()
    buf = io.StringIO()

    def clock() -> float:
        with now_lock:
            return now[0]

    log = get_logger("edge.ingest", clock=clock, stream=buf)
    barrier = threading.Barrier(8)

    def worker(idx: int) -> None:
        barrier.wait(timeout=2.0)
        for j in range(25):
            log.error(
                f"worker {idx} iter {j}",
                cam_id="cam_01",
                error_code=ErrorCode.CV_INGEST_001,
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, i) for i in range(8)]
        for fut in futures:
            fut.result()
    lines_before = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert len(lines_before) == 1
    assert lines_before[0]["suppressed_count"] == 0

    with now_lock:
        now[0] = 11.0
    log.error("recovered", cam_id="cam_01", error_code=ErrorCode.CV_INGEST_001)
    lines_after = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
    assert len(lines_after) == 2
    assert lines_after[1]["suppressed_count"] == (8 * 25) - 1


def test_scrub_secrets_redacts_standalone_basic_auth_token() -> None:
    raw = "upstream rejected header Basic dXNlcjpzZWNyZXQ= with 401; retry basic Zm9vOmJhcg=="
    cleaned = scrub_secrets(raw)
    assert "dXNlcjpzZWNyZXQ=" not in cleaned
    assert "Zm9vOmJhcg==" not in cleaned
    assert cleaned == "upstream rejected header Basic [REDACTED] with 401; retry basic [REDACTED]"
    # Pure-alpha unpadded base64 ("user:pass" & 3-byte "a:b") and already-redacted strings
    assert scrub_secrets("Basic dXNlcjpwYXNz") == "Basic [REDACTED]"
    assert scrub_secrets("Basic YTpi") == "Basic [REDACTED]"
    assert scrub_secrets(cleaned) == cleaned
    assert scrub_secrets("Basic [REDACTED]") == "Basic [REDACTED]"
    assert scrub_secrets("Authorization: Basic dXNlcjpzZWNyZXQ=") == "Authorization: [REDACTED]"

    # Negative cases: ordinary English prose after "Basic"/"basic" must stay UNCHANGED
    for prose in (
        "Basic summary",
        "basic auth",
        "Basic non-HTTPS endpoint",
        "Basic info: ready",
        "Basic Authentication failed",
    ):
        assert scrub_secrets(prose) == prose
