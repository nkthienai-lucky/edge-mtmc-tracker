import io
import json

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
