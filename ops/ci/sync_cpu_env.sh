#!/usr/bin/env bash
# Build a CPU-only .venv from uv.lock for CI (GitHub-hosted runners have no GPU
# and ~14 GB of free disk).
#
# Every package is installed at the exact version pinned in uv.lock, except:
#   * CUDA / TensorRT wheels (nvidia-*-cu12, cuda-*, tensorrt-cu12*, triton) are
#     not installed at all;
#   * torch / torchvision are replaced by the CPU build of the *same* version
#     from the official PyTorch CPU index.
#
# onnxruntime-gpu stays as locked: it runs with CPUExecutionProvider when no
# CUDA runtime is present.
#
# The environment lives in $UV_PROJECT_ENVIRONMENT (default: .venv, as in CI).
# ops/verify.sh points it at .venv-ci so a local GPU .venv is never rewritten.
#
# Afterwards, do not call `uv run` / `uv sync` without `--no-sync`: that would
# re-install the CUDA wheels. Use `.venv/bin/<tool>` or `uv run --no-sync`.
set -euo pipefail

cd "$(dirname "$0")/../.."

VENV="${UV_PROJECT_ENVIRONMENT:-.venv}"

# Derive CUDA/TensorRT/Torch exclusions dynamically from uv.lock so new nvidia-*
# or tensorrt-* transitive deps are excluded without maintaining a hardcoded list.
mapfile -t SKIP_PACKAGES < <(
  uv export --locked --no-hashes --extra rust --format requirements-txt \
    | grep -E '^(torch|torchvision|triton|tensorrt-cu12[^=]*|cuda-[^=]*|nvidia-[^=]*)==' \
    | sed -E 's/==.*//' \
    | sort -u
)
if [ "${#SKIP_PACKAGES[@]}" -eq 0 ]; then
  echo "ERROR: failed to resolve CUDA/Torch skip list from uv.lock" >&2
  exit 1
fi

args=()
for pkg in "${SKIP_PACKAGES[@]}"; do
  args+=(--no-install-package "$pkg")
done

uv sync --locked --extra rust "${args[@]}" "$@"

# Same torch/torchvision versions as uv.lock, CPU build.
locked_version() {
  uv export --locked --no-hashes --extra rust --format requirements-txt \
    | grep -E "^$1==" | head -n1 | sed -E "s/^$1==([^+ ;]+).*/\1/"
}
TORCH_VERSION="$(locked_version torch)"
TORCHVISION_VERSION="$(locked_version torchvision)"
echo "Installing CPU torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION}"
uv pip install --python "${VENV}/bin/python" --no-deps \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch==${TORCH_VERSION}+cpu" "torchvision==${TORCHVISION_VERSION}+cpu"
