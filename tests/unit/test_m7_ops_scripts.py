"""Unit and shell smoke tests for M7 Cloudflare ops scripts and Compose wiring."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
OPS_DIR = REPO_ROOT / "ops"
WORKER_DIR = REPO_ROOT / "cloud" / "worker"
RUN_TUNNEL_SH = OPS_DIR / "run_cloud_tunnel.sh"
DEPLOY_CF_SH = OPS_DIR / "deploy_cloudflare.sh"
COMPOSE_YML = OPS_DIR / "docker-compose.yml"
DEPLOY_CONFIG = WORKER_DIR / ".wrangler.deploy.jsonc"


def _make_stub(directory: Path, name: str, body: str) -> Path:
    stub = directory / name
    stub.write_text(body, encoding="utf-8")
    stub.chmod(0o755)
    return stub


def test_ops_scripts_exist_executable_bash_syntax_and_hardening() -> None:
    for script in (RUN_TUNNEL_SH, DEPLOY_CF_SH):
        assert script.is_file(), f"Missing script: {script}"
        mode = script.stat().st_mode
        assert mode & stat.S_IXUSR, f"Script must be executable: {script}"

        text = script.read_text(encoding="utf-8")
        assert "set -euo pipefail" in text, f"Expected 'set -euo pipefail' in {script.name}"
        assert "set -x" not in text, f"Debug tracing 'set -x' forbidden in {script.name}"

        res = subprocess.run(
            ["bash", "-n", str(script)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert res.returncode == 0, f"bash -n failed for {script.name}: {res.stderr}"


def test_run_cloud_tunnel_help_and_unknown_flag_without_cloudflared(tmp_path: Path) -> None:
    # Even when PATH has no cloudflared, --help and -h must succeed cleanly.
    clean_env = {"PATH": "/usr/bin:/bin"}
    for flag in ("--help", "-h"):
        res = subprocess.run(
            [str(RUN_TUNNEL_SH), flag],
            env=clean_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert res.returncode == 0, f"{flag} failed: {res.stderr}"
        assert "--quick" in res.stdout
        assert "--token" in res.stdout
        assert "--local-url" in res.stdout

    bad = subprocess.run(
        [str(RUN_TUNNEL_SH), "--unknown-flag"],
        env=clean_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert bad.returncode != 0
    assert "unknown" in bad.stderr.lower() or "usage" in bad.stderr.lower()

    missing_val = subprocess.run(
        [str(RUN_TUNNEL_SH), "--local-url"],
        env=clean_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert missing_val.returncode != 0


def test_run_cloud_tunnel_quick_mode_prints_warning_and_passes_local_url(tmp_path: Path) -> None:
    log_file = tmp_path / "cloudflared_call.json"
    _make_stub(
        tmp_path,
        "cloudflared",
        (
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            f"with open({str(log_file)!r}, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'argv': sys.argv[1:], 'tunnel_token': os.environ.get('TUNNEL_TOKEN')}, f)\n"
        ),
    )

    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    res = subprocess.run(
        [str(RUN_TUNNEL_SH), "--local-url", "http://127.0.0.1:8080"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"stderr: {res.stderr}"
    combined = res.stdout + "\n" + res.stderr
    assert "Quick Tunnel" in combined
    assert "PUT /rois" in combined
    assert "PATCH /alerts" in combined
    assert "/go2rtc/api/ws" in combined

    recorded = json.loads(log_file.read_text(encoding="utf-8"))
    assert recorded["argv"] == ["tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8080"]


def test_run_cloud_tunnel_token_mode_uses_env_only_never_argv(tmp_path: Path) -> None:
    log_file = tmp_path / "cloudflared_token_call.json"
    _make_stub(
        tmp_path,
        "cloudflared",
        (
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            f"with open({str(log_file)!r}, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'argv': sys.argv[1:], 'tunnel_token': os.environ.get('TUNNEL_TOKEN')}, f)\n"
        ),
    )

    secret = "cf-tunnel-secret-never-on-argv-98765"
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "CLOUDFLARE_TUNNEL_TOKEN": secret,
    }
    res = subprocess.run(
        [str(RUN_TUNNEL_SH), "--token"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"stderr: {res.stderr}"
    assert secret not in res.stdout
    assert secret not in res.stderr

    recorded = json.loads(log_file.read_text(encoding="utf-8"))
    assert recorded["argv"] == ["tunnel", "--no-autoupdate", "run"]
    assert all(secret not in arg for arg in recorded["argv"])
    assert recorded["tunnel_token"] == secret


def test_run_cloud_tunnel_token_mode_fails_without_token_or_missing_binary(
    tmp_path: Path,
) -> None:
    # Missing cloudflared binary when running in non-help mode
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    missing_bin = subprocess.run(
        [str(RUN_TUNNEL_SH), "--quick"],
        env={"PATH": str(empty_bin)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert missing_bin.returncode != 0

    # Present stub, but missing token in --token mode
    _make_stub(tmp_path, "cloudflared", "#!/usr/bin/env bash\nexit 0\n")
    no_token = subprocess.run(
        [str(RUN_TUNNEL_SH), "--token"],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert no_token.returncode != 0
    assert "TUNNEL_TOKEN" in no_token.stderr

    bad_url = subprocess.run(
        [str(RUN_TUNNEL_SH), "--local-url", "-malicious-flag"],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert bad_url.returncode != 0
    assert "http://" in bad_url.stderr


def test_deploy_cloudflare_help_and_unknown_flag() -> None:
    for flag in ("--help", "-h"):
        res = subprocess.run(
            [str(DEPLOY_CF_SH), flag],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert res.returncode == 0, f"{flag} failed: {res.stderr}"
        for expected in ("--check", "--local", "--deploy", "--with-r2"):
            assert expected in res.stdout

    bad = subprocess.run(
        [str(DEPLOY_CF_SH), "--nonexistent-option"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert bad.returncode != 0


def test_deploy_cloudflare_check_mode_dry_run_and_clean_tree() -> None:
    res = subprocess.run(
        [str(DEPLOY_CF_SH), "--check"],
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert res.returncode == 0, f"--check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert not DEPLOY_CONFIG.exists(), ".wrangler.deploy.jsonc must never be left behind"


def test_deploy_cloudflare_deploy_mode_renders_ephemeral_config_and_scrubs_secrets(
    tmp_path: Path,
) -> None:
    calls_log = tmp_path / "npx_calls.jsonl"
    captured_cfg = tmp_path / "captured_deploy_config.json"

    _make_stub(
        tmp_path,
        "npx",
        f"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
stdin_data = sys.stdin.read() if args[:3] == ["wrangler", "secret", "put"] else ""
with open({str(calls_log)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"args": args, "stdin": stdin_data}}) + "\\n")

if args[:2] == ["wrangler", "--version"]:
    print("4.172.1")
elif args[:2] == ["wrangler", "whoami"]:
    print("Logged in as test@example.com")
elif args[:3] == ["wrangler", "d1", "list"]:
    print("[warn] noisy wrangler prefix")
    print(json.dumps([
        {{"uuid": "00000000-0000-0000-0000-000000000001", "name": "gw-unrelated-db"}},
        {{"uuid": "11111111-2222-3333-4444-555555555555", "name": "edge-mtmc-db"}},
    ]))
elif args[:3] == ["wrangler", "vectorize", "list"]:
    print(json.dumps([
        {{"name": "lingo-live-sync", "dimensions": 384, "metric": "cosine"}},
    ]))
elif args[:3] == ["wrangler", "vectorize", "create"]:
    print("Created index edge-mtmc-reid")
elif args[:3] == ["wrangler", "vectorize", "create-metadata-index"]:
    if "--propertyName=cls_name" in args:
        print("Error: Index Already Exists", file=sys.stderr)
        sys.exit(1)
    print("Metadata index created")
elif args[:3] == ["wrangler", "r2", "bucket"]:
    print("Error: Bucket Already Exists", file=sys.stderr)
    sys.exit(1)
elif args[:2] == ["wrangler", "deploy"]:
    import stat as _st
    cfg_idx = args.index("--config") + 1
    cfg_path = Path(args[cfg_idx])
    mode = _st.S_IMODE(cfg_path.stat().st_mode)
    if mode != 0o600:
        print(f"expected mode 0o600 got {{oct(mode)}}", file=sys.stderr)
        sys.exit(2)
    Path({str(captured_cfg)!r}).write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    print("Deployed edge-mtmc-cloud")
elif args[:3] == ["wrangler", "d1", "migrations"] or args[:3] == ["wrangler", "secret", "put"]:
    print("ok")
else:
    print("unexpected:", args, file=sys.stderr)
    sys.exit(1)
""",
    )
    _make_stub(tmp_path, "npm", "#!/usr/bin/env bash\nexit 0\n")

    sync_secret = "super-hmac-secret-0001"
    op_token = "operator-bearer-token-0002"
    env = dict(os.environ)
    env["PATH"] = f"{tmp_path}:{env.get('PATH', '/usr/bin:/bin')}"
    env["CLOUD_SYNC_SECRET"] = sync_secret
    env["OPERATOR_API_TOKEN"] = op_token
    env["LIVE_TUNNEL_URL"] = "https://live-demo.example.com"
    env["CLOUD_PUBLIC_READ"] = "false"

    res = subprocess.run(
        [str(DEPLOY_CF_SH), "--deploy", "--with-r2"],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"--deploy stub failed:\n{res.stdout}\n{res.stderr}"
    assert not DEPLOY_CONFIG.exists(), ".wrangler.deploy.jsonc must be removed on trap EXIT"
    assert sync_secret not in res.stdout + res.stderr
    assert op_token not in res.stdout + res.stderr

    calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
    arg_lists = [c["args"] for c in calls]

    # Never touches unrelated resources
    for args in arg_lists:
        joined = " ".join(args)
        assert "gw-unrelated-db" not in joined
        assert "lingo-live-sync" not in joined
        assert sync_secret not in joined
        assert op_token not in joined

    assert ["wrangler", "whoami"] in arg_lists
    assert [
        "wrangler",
        "vectorize",
        "create",
        "edge-mtmc-reid",
        "--dimensions=512",
        "--metric=cosine",
    ] in arg_lists

    for prop, prop_type in (
        ("cls_name", "string"),
        ("cam_id", "string"),
        ("start_ts_ms", "number"),
        ("end_ts_ms", "number"),
    ):
        assert [
            "wrangler",
            "vectorize",
            "create-metadata-index",
            "edge-mtmc-reid",
            f"--propertyName={prop}",
            f"--type={prop_type}",
        ] in arg_lists

    assert [
        "wrangler",
        "d1",
        "migrations",
        "apply",
        "edge-mtmc-db",
        "--remote",
        "-y",
        "--config",
        "cloud/worker/.wrangler.deploy.jsonc",
    ] in arg_lists

    deploy_idx = arg_lists.index(["wrangler", "deploy", "--config", "cloud/worker/.wrangler.deploy.jsonc"])
    secret_put_indices = [i for i, a in enumerate(arg_lists) if a[:3] == ["wrangler", "secret", "put"]]
    assert len(secret_put_indices) == 2
    assert all(deploy_idx < idx for idx in secret_put_indices)

    secret_puts = {
        c["args"][3]: c["stdin"]
        for c in calls
        if c["args"][:3] == ["wrangler", "secret", "put"]
    }
    assert secret_puts == {
        "CLOUD_SYNC_SECRET": sync_secret,
        "OPERATOR_API_TOKEN": op_token,
    }

    rendered = json.loads(captured_cfg.read_text(encoding="utf-8"))
    assert rendered["d1_databases"][0]["database_name"] == "edge-mtmc-db"
    assert rendered["d1_databases"][0]["database_id"] == "11111111-2222-3333-4444-555555555555"
    assert rendered["r2_buckets"][0]["binding"] == "EVIDENCE_BUCKET"
    assert rendered["vars"]["LIVE_TUNNEL_URL"] == "https://live-demo.example.com"
    assert rendered["vars"]["CLOUD_PUBLIC_READ"] == "false"
    assert sync_secret not in json.dumps(rendered)
    assert op_token not in json.dumps(rendered)


def test_docker_compose_m7_cloud_sync_otlp_and_cloudflared_profile() -> None:
    data = yaml.safe_load(COMPOSE_YML.read_text(encoding="utf-8"))
    services = data["services"]

    central_env = services["central-mtmc"]["environment"]
    for key in (
        "CLOUD_SYNC_URL",
        "CLOUD_SYNC_SECRET",
        "CLOUD_SYNC_CROP_ENABLED",
        "CLOUD_SYNC_MAX_CROP_BYTES",
        "GRAFANA_OTLP_ENDPOINT",
        "GRAFANA_INSTANCE_ID",
        "GRAFANA_API_TOKEN",
        "GRAFANA_OTLP_INTERVAL_SEC",
    ):
        assert key in central_env, f"Missing {key} in central-mtmc.environment"

    cf = services["cloudflared"]
    assert cf["image"] == "cloudflare/cloudflared:2026.12.0"
    assert cf["profiles"] == ["cloud"]
    assert "central-mtmc" in cf["depends_on"]
    assert cf["command"] == ["tunnel", "--no-autoupdate", "run"]
    assert cf["environment"]["TUNNEL_TOKEN"] == "${CLOUDFLARE_TUNNEL_TOKEN:-}"
    assert cf["environment"]["NO_AUTOUPDATE"] == "true"
    assert cf["restart"] == "unless-stopped"

    res = subprocess.run(
        [
            "docker",
            "compose",
            "-p",
            "ops",
            "-f",
            str(COMPOSE_YML),
            "--profile",
            "central",
            "--profile",
            "live",
            "--profile",
            "cloud",
            "config",
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"docker compose config failed: {res.stderr}"
