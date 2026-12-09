#!/usr/bin/env bash
set -euo pipefail

# One-command live demo launcher for Edge-MTMC + Central Server + go2rtc Live Cameras UI.
# Usage:
#   ./ops/run_live_demo.sh [options]
#
# Options:
#   --cams 2|4          Number of camera streams (default: 4)
#   --rust-sct          Use compiled Rust PyO3 SCT backend (--tracker-backend rust)
#   --with-verifier     Enable Tier-2 DecisionVerifier (ENABLE_DECISION_VERIFIER=true)
#   --public-demo       Set ALLOW_PUBLIC_DEMO_VERIFIER=true for public demo clips only
#   --readrate <rate>   RTSP feeder readrate passed to stream_demo.sh (default: 1.0)
#   --no-build          Pass --no-build to docker compose up
#   --keep-infra        Keep Docker Compose services running when script exits
#   --status            Show Docker Compose and HTTP service health status
#   --stop              Stop running live demo processes and Docker Compose services (preserves volumes)
#   -h, --help          Show this help message

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMPOSE_FILE="${ROOT_DIR}/ops/docker-compose.yml"
COMPOSE_CMD=(docker compose -p ops -f "${COMPOSE_FILE}" --profile central --profile live)
STATE_USER="${USER:-$(id -un 2>/dev/null || id -u)}"
RUNTIME_STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/edge-mtmc-live-demo-${STATE_USER}"
PID_FILE="${RUNTIME_STATE_DIR}/live_demo.pids"

CAMS=4
RUST_SCT=0
WITH_VERIFIER=0
PUBLIC_DEMO=0
READRATE="1.0"
NO_BUILD=0
KEEP_INFRA=0
MODE="run"

usage() {
  cat <<'EOF'
Usage: ./ops/run_live_demo.sh [options]

Options:
  --cams 2|4          Number of camera streams (default: 4)
  --rust-sct          Use Rust PyO3 SCT tracker backend (--tracker-backend rust)
  --with-verifier     Enable Tier-2 DecisionVerifier (ENABLE_DECISION_VERIFIER=true)
  --public-demo       Set ALLOW_PUBLIC_DEMO_VERIFIER=true (public demo clips only)
  --readrate <rate>   RTSP stream readrate for stream_demo.sh (default: 1.0)
  --no-build          Skip rebuilding Docker images on startup
  --keep-infra        Leave Docker Compose services running on exit
  --status            Print status of Compose services and health endpoints
  --stop              Stop demo processes and Compose services (without deleting volumes)
  -h, --help          Show this help message and exit
EOF
}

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
    --rust-sct)
      RUST_SCT=1
      shift
      ;;
    --with-verifier)
      WITH_VERIFIER=1
      shift
      ;;
    --public-demo)
      PUBLIC_DEMO=1
      shift
      ;;
    --readrate)
      if [[ "$#" -lt 2 ]]; then
        echo "Error: --readrate requires a numeric value" >&2
        exit 1
      fi
      READRATE="$2"
      shift 2
      ;;
    --readrate=*)
      READRATE="${1#--readrate=}"
      shift
      ;;
    --no-build)
      NO_BUILD=1
      shift
      ;;
    --keep-infra)
      KEEP_INFRA=1
      shift
      ;;
    --status)
      MODE="status"
      shift
      ;;
    --stop)
      MODE="stop"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "${CAMS}" != "2" && "${CAMS}" != "4" ]]; then
  echo "Error: unsupported --cams value '${CAMS}'; expected 2 or 4" >&2
  exit 1
fi

if [[ ! "${READRATE}" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "${READRATE}" == "0" ]] || [[ "${READRATE}" == "0.0" ]]; then
  echo "Error: --readrate must be a positive number, got '${READRATE}'" >&2
  exit 1
fi

require_compose() {
  if ! docker compose version >/dev/null 2>&1; then
    echo "Error: 'docker compose' plugin is required but not available" >&2
    exit 1
  fi
}

probe_http() {
  local label="$1"
  local url="$2"
  if command -v curl >/dev/null 2>&1; then
    local body
    if body="$(curl -fsS --max-time 2 "${url}" 2>/dev/null)"; then
      echo "[OK]   ${label}: ${body}"
    else
      echo "[DOWN] ${label}: unreachable (${url})"
    fi
  elif [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
    local body
    if body="$("${ROOT_DIR}/.venv/bin/python" -c "import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1], timeout=2).read().decode('utf-8', 'replace'))" "${url}" 2>/dev/null)"; then
      echo "[OK]   ${label}: ${body}"
    else
      echo "[DOWN] ${label}: unreachable (${url})"
    fi
  fi
}

ensure_runtime_state_dir() {
  if [[ -L "${RUNTIME_STATE_DIR}" ]]; then
    echo "Error: unsafe symlink at runtime state dir ${RUNTIME_STATE_DIR}" >&2
    exit 1
  fi
  if [[ ! -d "${RUNTIME_STATE_DIR}" ]]; then
    mkdir -p -m 700 "${RUNTIME_STATE_DIR}"
  fi
  if [[ ! -O "${RUNTIME_STATE_DIR}" ]]; then
    echo "Error: runtime state dir ${RUNTIME_STATE_DIR} is not owned by current user" >&2
    exit 1
  fi
  chmod 700 "${RUNTIME_STATE_DIR}"
}

stop_recorded_pids() {
  if [[ -d "${RUNTIME_STATE_DIR}" && ! -L "${RUNTIME_STATE_DIR}" && -O "${RUNTIME_STATE_DIR}" && -f "${PID_FILE}" && ! -L "${PID_FILE}" ]]; then
    while IFS= read -r pid; do
      [[ -n "${pid}" ]] || continue
      if kill -0 "${pid}" 2>/dev/null; then
        kill -TERM "${pid}" 2>/dev/null || true
      fi
    done < "${PID_FILE}"
    sleep 1
    while IFS= read -r pid; do
      [[ -n "${pid}" ]] || continue
      if kill -0 "${pid}" 2>/dev/null; then
        kill -KILL "${pid}" 2>/dev/null || true
      fi
    done < "${PID_FILE}"
    rm -f "${PID_FILE}"
  fi
}

if [[ "${MODE}" == "status" ]]; then
  require_compose
  "${COMPOSE_CMD[@]}" ps
  echo ""
  probe_http "Central /health" "http://localhost:8000/health"
  probe_http "Central /api/v1/ui/config" "http://localhost:8000/api/v1/ui/config"
  probe_http "Edge Crop /health" "http://localhost:9102/health"
  exit 0
fi

if [[ "${MODE}" == "stop" ]]; then
  require_compose
  stop_recorded_pids
  "${COMPOSE_CMD[@]}" down
  if [[ -d "${RUNTIME_STATE_DIR}" && ! -L "${RUNTIME_STATE_DIR}" && -O "${RUNTIME_STATE_DIR}" ]]; then
    if [[ -d "${RUNTIME_STATE_DIR}/cams2" && ! -L "${RUNTIME_STATE_DIR}/cams2" ]]; then
      rm -rf "${RUNTIME_STATE_DIR}/cams2"
    fi
  fi
  echo "Stopped live demo processes and Docker Compose services (volumes preserved)."
  exit 0
fi

# Verify runtime dependencies for full live demo run
require_compose
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Error: 'ffmpeg' is required but not installed in PATH" >&2
  exit 1
fi
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: virtualenv python not found at ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -x "${ROOT_DIR}/ops/stream_demo.sh" ]]; then
  echo "Error: stream script not executable at ${ROOT_DIR}/ops/stream_demo.sh" >&2
  exit 1
fi

if [[ "${WITH_VERIFIER}" -eq 1 ]]; then
  export ENABLE_DECISION_VERIFIER="true"
else
  export ENABLE_DECISION_VERIFIER="${ENABLE_DECISION_VERIFIER:-false}"
fi

if [[ "${PUBLIC_DEMO}" -eq 1 ]]; then
  export ALLOW_PUBLIC_DEMO_VERIFIER="true"
  echo "Notice: --public-demo enabled (ALLOW_PUBLIC_DEMO_VERIFIER=true). Use ONLY with public demo clips; never enable for private CCTV feeds."
fi

export GO2RTC_INTERNAL_URL="${GO2RTC_INTERNAL_URL:-http://go2rtc:1984}"
export GO2RTC_PUBLIC_URL="${GO2RTC_PUBLIC_URL:-/go2rtc}"
export EDGE_CROP_URLS="${EDGE_CROP_URLS:-http://host.docker.internal:9102}"

if [[ "${CAMS}" == "4" ]]; then
  BASE_EDGE_CFG="${ROOT_DIR}/configs/edge/sim_4cam_trt_fp16.yaml"
else
  BASE_EDGE_CFG="${ROOT_DIR}/configs/edge/walking_skeleton_2cam.yaml"
fi

if [[ ! -f "${BASE_EDGE_CFG}" ]]; then
  echo "Error: base Edge config not found at ${BASE_EDGE_CFG}" >&2
  exit 1
fi

TEMP_CFG=""
TEMP_2CAM_DIR=""
STREAM_PID=""
EDGE_PID=""
CLEANED_UP=0
INTERRUPTED=0

terminate_pid() {
  local pid="$1"
  [[ -n "${pid}" ]] || return 0
  if kill -0 "${pid}" 2>/dev/null; then
    kill -TERM "${pid}" 2>/dev/null || true
    local attempt=0
    while [[ "${attempt}" -lt 25 ]]; do
      if ! kill -0 "${pid}" 2>/dev/null; then
        break
      fi
      sleep 0.1
      attempt=$((attempt + 1))
    done
    if kill -0 "${pid}" 2>/dev/null; then
      kill -KILL "${pid}" 2>/dev/null || true
    fi
    wait "${pid}" 2>/dev/null || true
  fi
}

cleanup() {
  if [[ "${CLEANED_UP}" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  trap - EXIT INT TERM

  terminate_pid "${EDGE_PID}"
  terminate_pid "${STREAM_PID}"
  if [[ -n "${TEMP_CFG}" ]]; then
    rm -f "${TEMP_CFG}"
  fi
  if [[ "${KEEP_INFRA}" -eq 0 && -n "${TEMP_2CAM_DIR}" && ! -L "${TEMP_2CAM_DIR}" ]]; then
    rm -rf "${TEMP_2CAM_DIR}"
  fi
  if [[ -d "${RUNTIME_STATE_DIR}" && ! -L "${RUNTIME_STATE_DIR}" && -O "${RUNTIME_STATE_DIR}" ]]; then
    rm -f "${PID_FILE}"
  fi

  if [[ "${KEEP_INFRA}" -eq 0 ]]; then
    echo "Shutting down Docker Compose services (preserving persistent volumes)..."
    "${COMPOSE_CMD[@]}" down >/dev/null 2>&1 || true
  else
    echo "Keeping Docker Compose services running (--keep-infra)."
  fi
}

on_signal() {
  local exit_code="${1:-130}"
  INTERRUPTED=1
  cleanup
  exit "${exit_code}"
}

trap cleanup EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

ensure_runtime_state_dir
if [[ "${CAMS}" == "2" && -z "${CENTRAL_TOPOLOGY_HOST_PATH:-}" ]]; then
  TEMP_2CAM_DIR="${RUNTIME_STATE_DIR}/cams2"
  if [[ -L "${TEMP_2CAM_DIR}" ]]; then
    echo "Error: unsafe symlink at ${TEMP_2CAM_DIR}" >&2
    exit 1
  fi
  rm -rf "${TEMP_2CAM_DIR}"
  mkdir -p -m 755 "${TEMP_2CAM_DIR}"
  cat > "${TEMP_2CAM_DIR}/topology.yaml" <<'YAML'
cameras:
  cam_01: {}
  cam_02: {}
overlap_pairs: []
transition_edges: []
YAML
  chmod 644 "${TEMP_2CAM_DIR}/topology.yaml"
  export CENTRAL_TOPOLOGY_HOST_PATH="${TEMP_2CAM_DIR}/topology.yaml"

  if [[ -z "${CENTRAL_RULES_DIR_HOST_PATH:-}" ]]; then
    mkdir -p -m 755 "${TEMP_2CAM_DIR}/rules"
    cat > "${TEMP_2CAM_DIR}/rules/synthehicle_town01_rules.yaml" <<'YAML'
schema_version: "1.0"
dataset: walking_skeleton_2cam
fps: 15.0
cameras:
  cam_01: []
  cam_02: []
YAML
    chmod 644 "${TEMP_2CAM_DIR}/rules/synthehicle_town01_rules.yaml"
    export CENTRAL_RULES_DIR_HOST_PATH="${TEMP_2CAM_DIR}/rules"
  fi
fi

TEMP_CFG="$(mktemp "${RUNTIME_STATE_DIR}/edge_mtmc_live_XXXXXX.yaml")"
chmod 600 "${TEMP_CFG}"

PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON_BIN}" - "${BASE_EDGE_CFG}" "${TEMP_CFG}" "${RUST_SCT}" <<'PY'
import sys
from pathlib import Path
import yaml

from tracking.sct.factory import _IMPROVED_ALLOWED_KEYS

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
rust_sct = sys.argv[3] == "1"
cfg = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
worker = cfg.setdefault("worker", {})
worker["crop_http_port"] = 9102
worker["crop_http_host"] = "0.0.0.0"

if rust_sct:
    tracker = dict(cfg.get("tracker") or {})
    if "minimum_iou_threshold" in tracker:
        min_iou = tracker.pop("minimum_iou_threshold")
        tracker.setdefault("stage1_iou_threshold", min_iou)
    tracker["type"] = "improved"
    tracker["backend"] = "rust"
    cfg["tracker"] = {k: v for k, v in tracker.items() if k in _IMPROVED_ALLOWED_KEYS}

dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

UP_ARGS=(-d)
if [[ "${NO_BUILD}" -eq 1 ]]; then
  UP_ARGS+=(--no-build)
else
  UP_ARGS+=(--build)
fi

echo "Starting MediaMTX, NATS, Qdrant, go2rtc, and central-mtmc..."
"${COMPOSE_CMD[@]}" up "${UP_ARGS[@]}" mediamtx nats qdrant go2rtc central-mtmc

echo "Waiting for Central Server health endpoint..."
CENTRAL_READY=0
for _attempt in $(seq 1 30); do
  if "${PYTHON_BIN}" -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)" >/dev/null 2>&1; then
    CENTRAL_READY=1
    break
  fi
  sleep 1
done
if [[ "${CENTRAL_READY}" -ne 1 ]]; then
  echo "Warning: Central Server /health did not become ready after 30 checks; continuing startup." >&2
fi

echo "Starting ${CAMS}-camera RTSP feeder (readrate=${READRATE})..."
STREAM_READRATE="${READRATE}" "${ROOT_DIR}/ops/stream_demo.sh" --cams "${CAMS}" &
STREAM_PID="$!"

sleep 2

EDGE_ARGS=(-m edge.main --config "${TEMP_CFG}" --crop-http-port 9102 --crop-http-host 0.0.0.0)
if [[ "${RUST_SCT}" -eq 1 ]]; then
  EDGE_ARGS+=(--tracker-backend rust)
fi

echo "Starting EdgeWorker (cams=${CAMS}, rust_sct=${RUST_SCT}, verifier=${ENABLE_DECISION_VERIFIER})..."
cd "${ROOT_DIR}"
"${PYTHON_BIN}" "${EDGE_ARGS[@]}" &
EDGE_PID="$!"

TMP_PID_FILE="$(mktemp "${RUNTIME_STATE_DIR}/live_demo.pids.XXXXXX")"
printf '%s\n%s\n' "${STREAM_PID}" "${EDGE_PID}" > "${TMP_PID_FILE}"
mv -f "${TMP_PID_FILE}" "${PID_FILE}"

echo ""
echo "Live Demo Stack Running:"
echo "  - Tactical Map + Live Cameras UI : http://localhost:8000/"
echo "  - go2rtc Web UI                  : http://localhost:1984/"
echo "  - Edge Crop Server Health        : http://localhost:9102/health"
echo "Press Ctrl+C to stop."

STATUS=0
wait -n "${STREAM_PID}" "${EDGE_PID}" || STATUS=$?
if [[ "${INTERRUPTED}" -eq 0 && "${STATUS}" -ne 0 && "${STATUS}" -ne 130 && "${STATUS}" -ne 143 ]]; then
  echo "Error: a live demo subprocess exited with status ${STATUS}" >&2
fi
exit "${STATUS}"
