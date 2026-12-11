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
# Afterwards, do not call `uv run` / `uv sync` without `--no-sync`: that would
# re-install the CUDA wheels. Use `.venv/bin/<tool>` or `uv run --no-sync`.
set -euo pipefail

cd "$(dirname "$0")/../.."

SKIP_PACKAGES=(
  torch torchvision triton
  tensorrt-cu12 tensorrt-cu12-bindings tensorrt-cu12-libs
  cuda-bindings cuda-pathfinder cuda-toolkit
  nvidia-cublas-cu12 nvidia-cuda-cupti-cu12 nvidia-cuda-nvrtc-cu12
  nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12
  nvidia-cufile-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12
  nvidia-cusparse-cu12 nvidia-cusparselt-cu12 nvidia-nccl-cu12
  nvidia-nvjitlink-cu12 nvidia-nvshmem-cu12 nvidia-nvtx-cu12
)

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
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch==${TORCH_VERSION}+cpu" "torchvision==${TORCHVISION_VERSION}+cpu"
