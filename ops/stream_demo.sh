#!/usr/bin/env bash
set -euo pipefail

# Push 2 looping video clips or VisDrone JPEG sequences into MediaMTX over RTSP TCP.
# Usage:
#   ./ops/stream_demo.sh [cam_01_input] [cam_02_input]
# Defaults generate synthetic clips into samples/cam_01.mp4 and samples/cam_02.mp4.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RTSP_BASE="${RTSP_BASE:-rtsp://localhost:8554}"

PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3 || true)"
fi

CAM1_INPUT="${1:-${ROOT_DIR}/samples/cam_01.mp4}"
CAM2_INPUT="${2:-${ROOT_DIR}/samples/cam_02.mp4}"

if [[ ( "$#" -lt 1 && ! -e "${CAM1_INPUT}" ) || ( "$#" -lt 2 && ! -e "${CAM2_INPUT}" ) ]]; then
  if [[ -z "${PYTHON_BIN}" ]]; then
    echo "Error: neither .venv/bin/python nor python3 found to generate sample clips" >&2
    exit 1
  fi
  "${PYTHON_BIN}" -m eval.generate_sample_clips --out-dir "${ROOT_DIR}/samples"
fi

if [[ ! -e "${CAM1_INPUT}" ]]; then
  echo "Error: cam_01 input path does not exist: ${CAM1_INPUT}" >&2
  exit 1
fi
if [[ ! -e "${CAM2_INPUT}" ]]; then
  echo "Error: cam_02 input path does not exist: ${CAM2_INPUT}" >&2
  exit 1
fi

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

push_stream() {
  local input="$1"
  local cam_id="$2"
  local url="${RTSP_BASE}/${cam_id}"

  if [[ -d "${input}" ]]; then
    local img_dir="${input}"
    if [[ -d "${input}/img1" ]]; then
      img_dir="${input}/img1"
    fi
    local pattern="%07d.jpg"
    if [[ ! -f "${img_dir}/0000001.jpg" ]]; then
      if [[ -f "${img_dir}/000001.jpg" ]]; then
        pattern="%06d.jpg"
      elif [[ -f "${img_dir}/1.jpg" ]]; then
        pattern="%d.jpg"
      fi
    fi
    ffmpeg -loglevel warning -re -framerate 15 -stream_loop -1 -i "${img_dir}/${pattern}" \
      -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 15 -bf 0 \
      -f rtsp -rtsp_transport tcp "${url}" &
  else
    ffmpeg -loglevel warning -re -stream_loop -1 -fflags +genpts -i "${input}" \
      -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 15 -bf 0 \
      -f rtsp -rtsp_transport tcp "${url}" &
  fi
  PIDS+=("$!")
}

push_stream "${CAM1_INPUT}" "cam_01"
push_stream "${CAM2_INPUT}" "cam_02"

echo "Streaming cam_01 (${CAM1_INPUT}) and cam_02 (${CAM2_INPUT}) to ${RTSP_BASE} (Ctrl+C to stop)"
status=0
if ! wait -n "${PIDS[@]}"; then
  status=$?
elif ! wait "${PIDS[@]}"; then
  status=$?
fi
cleanup
exit "${status}"
