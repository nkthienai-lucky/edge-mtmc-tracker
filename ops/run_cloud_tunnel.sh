#!/usr/bin/env bash
set -euo pipefail

# Expose local Central UI + go2rtc WebSocket/MSE streams via Cloudflare Tunnel.
# Usage:
#   ./ops/run_cloud_tunnel.sh [--quick | --token] [--local-url <url>] [-h|--help]

MODE="quick"
LOCAL_URL="http://127.0.0.1:8000"

usage() {
  cat <<'EOF'
Usage: ./ops/run_cloud_tunnel.sh [options]

Options:
  --quick              Start an unauthenticated Quick Tunnel (*.trycloudflare.com) [default]
  --token              Run a named Cloudflare Tunnel using CLOUDFLARE_TUNNEL_TOKEN or TUNNEL_TOKEN env
  --local-url <url>    Local Central/UI URL to expose in --quick mode (default: http://127.0.0.1:8000)
  -h, --help           Show this help message and exit

Security Notes:
  - In --token mode, the tunnel token is read ONLY from CLOUDFLARE_TUNNEL_TOKEN or TUNNEL_TOKEN
    and exported via TUNNEL_TOKEN env (never passed on argv).
  - Quick Tunnels expose local REST/UI/go2rtc endpoints to the public Internet.
EOF
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --quick)
      MODE="quick"
      shift
      ;;
    --token)
      MODE="token"
      shift
      ;;
    --local-url)
      if [[ "$#" -lt 2 ]] || [[ -z "${2}" ]]; then
        echo "Error: --local-url requires a non-empty URL" >&2
        exit 1
      fi
      LOCAL_URL="$2"
      shift 2
      ;;
    --local-url=*)
      LOCAL_URL="${1#--local-url=}"
      if [[ -z "${LOCAL_URL}" ]]; then
        echo "Error: --local-url requires a non-empty URL" >&2
        exit 1
      fi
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

if [[ "${MODE}" == "quick" ]] && [[ ! "${LOCAL_URL}" =~ ^https?://[^[:space:]]+$ ]]; then
  echo "Error: --local-url must start with http:// or https://" >&2
  exit 1
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "Error: 'cloudflared' is required but not installed in PATH" >&2
  exit 1
fi

if [[ "${MODE}" == "token" ]]; then
  RESOLVED_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-${TUNNEL_TOKEN:-}}"
  if [[ -z "${RESOLVED_TOKEN}" ]]; then
    echo "Error: --token mode requires CLOUDFLARE_TUNNEL_TOKEN or TUNNEL_TOKEN to be set in environment" >&2
    exit 1
  fi
  export TUNNEL_TOKEN="${RESOLVED_TOKEN}"
  export NO_AUTOUPDATE="true"
  echo "Starting named Cloudflare Tunnel via TUNNEL_TOKEN environment variable..."
  exec cloudflared tunnel --no-autoupdate run
fi

cat >&2 <<EOF
WARNING: Quick Tunnel exposes local REST, UI, and go2rtc endpoints publicly!
  Exposed local target : ${LOCAL_URL}
  Sensitive endpoints  : PUT /rois, PATCH /alerts, /go2rtc/api/ws
  Recommendation       : Enable Central operator auth/read-only mode or Cloudflare Access before sharing.
EOF

exec cloudflared tunnel --no-autoupdate --url "${LOCAL_URL}"
