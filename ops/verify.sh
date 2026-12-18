#!/usr/bin/env bash
# Local gate for the CPU-only CI jobs of .github/workflows/ci.yml: `lint` (Ruff),
# `python-unit` (pytest tests/unit -m "not gpu") and `worker` (typecheck + tests).
# Same commands, same markers, same CPU-only environment (ops/ci/sync_cpu_env.sh,
# Rust wheel built from cv-edge-sdk). Keep the two in sync when either changes.
#
# NOT covered: the `python-integration` job (needs Docker: NATS + Qdrant + MediaMTX
# + ffmpeg); run it with the commands in .github/workflows/ci.yml if you need it.
#
# The CPU environment is created in .venv-ci (not .venv), so a local GPU .venv with
# the CUDA wheels of torch / TensorRT is never touched. Needs: uv, node 22 + npm,
# a Rust toolchain (cargo) and network access.
#
# Usage: ./ops/verify.sh
set -euo pipefail

# Keep in sync with `ref:` of the cv-edge-sdk checkout in ci.yml (python-unit job).
SDK_REPO="https://github.com/nkthienai-lucky/cv-edge-sdk.git"
SDK_REF="v0.6.2"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -d "$HOME/.cargo/bin" ] && export PATH="$HOME/.cargo/bin:$PATH"

# Same job-level env as ci.yml: no GPU on the runner, no Wrangler telemetry.
export CUDA_VISIBLE_DEVICES=""
export WRANGLER_SEND_METRICS="false"
export UV_PROJECT_ENVIRONMENT=".venv-ci"
VENV="$UV_PROJECT_ENVIRONMENT"

for tool in uv node npm cargo git; do
  command -v "$tool" >/dev/null || { echo "ERROR: '$tool' not found in PATH" >&2; exit 1; }
done

echo "[verify] 1/6 cv-edge-sdk ${SDK_REF} source (.sdk-src)"
if [ ! -d .sdk-src ]; then
  git clone --quiet --depth 1 --branch "$SDK_REF" "$SDK_REPO" .sdk-src
fi
if [ "$(git -C .sdk-src describe --tags --exact-match 2>/dev/null || true)" != "$SDK_REF" ]; then
  echo "ERROR: .sdk-src is not at ${SDK_REF}; delete it and re-run." >&2
  exit 1
fi

echo "[verify] 2/6 CPU-only Python environment from uv.lock (ops/ci/sync_cpu_env.sh)"
./ops/ci/sync_cpu_env.sh

echo "[verify] 3/6 ruff check"
"$VENV/bin/ruff" check .

echo "[verify] 4/6 Rust SDK extension (cv_edge_sdk_rs)"
wheels="$(mktemp -d)"
trap 'rm -rf "$wheels"' EXIT
"$VENV/bin/maturin" build --release --locked \
  -m .sdk-src/crates/cv-edge-sdk-rs/Cargo.toml \
  --interpreter "$VENV/bin/python" -o "$wheels"
uv pip install --python "$VENV/bin/python" --reinstall "$wheels"/*.whl

echo "[verify] 5/6 pytest tests/unit -m 'not gpu'"
# test_m7_ops_scripts.py runs ./ops/deploy_cloudflare.sh --check, which needs the
# Worker's node_modules.
(cd cloud/worker && npm ci)
"$VENV/bin/pytest" tests/unit -m "not gpu" -ra -q

echo "[verify] 6/6 Cloudflare Worker: typecheck + tests"
(cd cloud/worker && npm run typecheck && npm test)

echo "[verify] OK"
