#!/usr/bin/env bash
set -euo pipefail

# Push 2 looping video clips (cam_01, cam_02) or 4-stream Synthehicle clips (C01..C04) into MediaMTX over RTSP TCP.
# Usage:
#   ./ops/stream_demo.sh [cam_01_input] [cam_02_input]
#   ./ops/stream_demo.sh --cams 2 [cam_01_input] [cam_02_input]
#   ./ops/stream_demo.sh --cams 4 [C01_input C02_input C03_input C04_input]
# Legacy 2-cam defaults generate synthetic clips into samples/cam_01.mp4 and samples/cam_02.mp4.
# 4-cam defaults stream data/prepared/synthehicle/Town01-O-day/C01..C04/video.mp4 at STREAM_READRATE (default 3.0).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RTSP_BASE="${RTSP_BASE:-rtsp://localhost:8554}"
STREAM_READRATE="${STREAM_READRATE:-3.0}"

PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3 || true)"
fi

CAMS=2
POSITIONAL=()
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --cams)
      if [[ "$#" -lt 2 ]]; then
        echo "Error: --cams requires a value (2 or 4)" >&2
        exit 1
      fi
      CAMS="$2"
      shift 2
      ;;
    --cams=*)
      CAMS="${1#--cams=}"
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--cams 2|4] [inputs...]"
      exit 0
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ "${CAMS}" != "2" && "${CAMS}" != "4" ]]; then
  echo "Error: unsupported --cams value '${CAMS}'; expected 2 or 4" >&2
  exit 1
fi

PIDS=()
_is_pid_live() {
  local pid="$1"
  local stat
  stat="$(ps -o stat= -p "${pid}" 2>/dev/null || true)"
  stat="${stat//[[:space:]]/}"
  [[ -n "${stat}" && "${stat}" != Z* ]]
}

cleanup() {
  trap - EXIT INT TERM
  if [[ "${#PIDS[@]}" -gt 0 ]]; then
    for pid in "${PIDS[@]:-}"; do
      [[ -n "${pid}" ]] || continue
      if _is_pid_live "${pid}"; then
        kill -TERM "${pid}" 2>/dev/null || true
      fi
    done
    local attempt=0
    while [[ "${attempt}" -lt 20 ]]; do
      local any_alive=0
      for pid in "${PIDS[@]:-}"; do
        [[ -n "${pid}" ]] || continue
        if _is_pid_live "${pid}"; then
          any_alive=1
          break
        fi
      done
      [[ "${any_alive}" -eq 0 ]] && break
      sleep 0.1
      attempt=$((attempt + 1))
    done
    for pid in "${PIDS[@]:-}"; do
      [[ -n "${pid}" ]] || continue
      if _is_pid_live "${pid}"; then
        kill -KILL "${pid}" 2>/dev/null || true
      fi
      wait "${pid}" 2>/dev/null || true
    done
  fi
  PIDS=()
}
trap cleanup EXIT INT TERM

push_stream() {
  local input="$1"
  local cam_id="$2"
  local rate_mode="$3"
  local url="${RTSP_BASE}/${cam_id}"

  local -a rate_args=()
  if [[ "${rate_mode}" == "readrate" ]]; then
    rate_args=("-readrate" "${STREAM_READRATE}")
  else
    rate_args=("-re")
  fi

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
    ffmpeg -loglevel warning "${rate_args[@]}" -framerate 15 -stream_loop -1 -i "${img_dir}/${pattern}" \
      -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 15 -bf 0 \
      -f rtsp -rtsp_transport tcp "${url}" &
  else
    local codec_name
    codec_name="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of default=nw=1:nk=1 "${input}" 2>/dev/null || true)"
    if [[ "${codec_name}" == "h264" ]]; then
      ffmpeg -loglevel warning "${rate_args[@]}" -stream_loop -1 -fflags +genpts -i "${input}" \
        -an -c:v copy -bsf:v h264_mp4toannexb,dump_extra=freq=all -f rtsp -rtsp_transport tcp "${url}" &
    else
      ffmpeg -loglevel warning "${rate_args[@]}" -stream_loop -1 -fflags +genpts -i "${input}" \
        -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 15 -bf 0 \
        -f rtsp -rtsp_transport tcp "${url}" &
    fi
  fi
  PIDS+=("$!")
}

if [[ "${CAMS}" == "2" ]]; then
  CAM1_INPUT="${POSITIONAL[0]:-${ROOT_DIR}/samples/cam_01.mp4}"
  CAM2_INPUT="${POSITIONAL[1]:-${ROOT_DIR}/samples/cam_02.mp4}"

  if [[ ( "${#POSITIONAL[@]}" -lt 1 && ! -e "${CAM1_INPUT}" ) || ( "${#POSITIONAL[@]}" -lt 2 && ! -e "${CAM2_INPUT}" ) ]]; then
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

  push_stream "${CAM1_INPUT}" "cam_01" "re"
  push_stream "${CAM2_INPUT}" "cam_02" "re"
  echo "Streaming cam_01 (${CAM1_INPUT}) and cam_02 (${CAM2_INPUT}) to ${RTSP_BASE} (Ctrl+C to stop)"
else
  SYNTH_DIR="${ROOT_DIR}/data/prepared/synthehicle/Town01-O-day"
  CAM_IDS=("C01" "C02" "C03" "C04")
  CAM_INPUTS=(
    "${POSITIONAL[0]:-${SYNTH_DIR}/C01/video.mp4}"
    "${POSITIONAL[1]:-${SYNTH_DIR}/C02/video.mp4}"
    "${POSITIONAL[2]:-${SYNTH_DIR}/C03/video.mp4}"
    "${POSITIONAL[3]:-${SYNTH_DIR}/C04/video.mp4}"
  )

  for idx in "${!CAM_IDS[@]}"; do
    if [[ ! -e "${CAM_INPUTS[$idx]}" ]]; then
      echo "Error: ${CAM_IDS[$idx]} input path does not exist: ${CAM_INPUTS[$idx]}" >&2
      exit 1
    fi
  done

  for idx in "${!CAM_IDS[@]}"; do
    push_stream "${CAM_INPUTS[$idx]}" "${CAM_IDS[$idx]}" "readrate"
  done
  echo "Streaming C01..C04 at readrate=${STREAM_READRATE} to ${RTSP_BASE} (Ctrl+C to stop)"
fi

status=0
if [[ "${#PIDS[@]}" -gt 0 ]]; then
  wait -n "${PIDS[@]}" || status=$?
  echo "Error: looping RTSP stream child exited unexpectedly (status=${status})" >&2
  if [[ "${status}" -eq 0 ]]; then
    status=1
  fi
fi
cleanup
exit "${status}"
