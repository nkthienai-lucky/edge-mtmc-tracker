#!/usr/bin/env bash
set -euo pipefail

# Push 2 looping video clips or VisDrone JPEG sequences into MediaMTX over RTSP TCP.
# Usage:
#   ./ops/stream_demo.sh [cam_01_input] [cam_02_input]
# Defaults generate synthetic clips into samples/cam_01.mp4 and samples/cam_02.mp4.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RTSP_BASE="${RTSP_BASE:-rtsp://localhost:8554}"

CAM1_INPUT="${1:-${ROOT_DIR}/samples/cam_01.mp4}"
CAM2_INPUT="${2:-${ROOT_DIR}/samples/cam_02.mp4}"

if [[ "$#" -eq 0 && ( ! -e "${CAM1_INPUT}" || ! -e "${CAM2_INPUT}" ) ]]; then
  "${ROOT_DIR}/.venv/bin/python" -m eval.generate_sample_clips --out-dir "${ROOT_DIR}/samples"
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
    local pattern="%07d.jpg"
    if [[ ! -f "${input}/0000001.jpg" && -f "${input}/000001.jpg" ]]; then
      pattern="%06d.jpg"
    fi
    ffmpeg -loglevel warning -re -framerate 15 -stream_loop -1 -i "${input}/${pattern}" \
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
wait
