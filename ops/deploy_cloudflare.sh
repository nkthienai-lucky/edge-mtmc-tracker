#!/usr/bin/env bash
set -euo pipefail

# Validate, migrate locally, or deploy the Cloudflare Worker (D1 + Vectorize + optional R2).
# Usage:
#   ./ops/deploy_cloudflare.sh [--check | --local | --deploy] [--with-r2] [-h|--help]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKER_DIR="${ROOT_DIR}/cloud/worker"
BASE_CONFIG="${WORKER_DIR}/wrangler.jsonc"
DEPLOY_CONFIG_REL="cloud/worker/.wrangler.deploy.jsonc"
DEPLOY_CONFIG="${ROOT_DIR}/${DEPLOY_CONFIG_REL}"

D1_DB_NAME="edge-mtmc-db"
VECTORIZE_INDEX_NAME="edge-mtmc-reid"
R2_BUCKET_NAME="${R2_BUCKET_NAME:-edge-mtmc-evidence}"

MODE="check"
WITH_R2=0

usage() {
  cat <<'EOF'
Usage: ./ops/deploy_cloudflare.sh [options]

Options:
  --check      Verify node/npm/wrangler, run Worker npm test, typecheck, and dry-run [default]
  --local      Run Worker npm test and apply local D1 migrations (Miniflare)
  --deploy     Provision/verify edge-mtmc-db + edge-mtmc-reid, migrate D1, sync secrets, and deploy
  --with-r2    Bind optional R2 bucket (EVIDENCE_BUCKET) during --deploy
  -h, --help   Show this help message and exit

Optional Env Vars for --deploy:
  CLOUD_SYNC_SECRET   Synced via stdin to Worker secret CLOUD_SYNC_SECRET (never on argv)
  OPERATOR_API_TOKEN  Synced via stdin to Worker secret OPERATOR_API_TOKEN (never on argv)
  LIVE_TUNNEL_URL     Injected into ephemeral .wrangler.deploy.jsonc vars if set
  CLOUD_PUBLIC_READ   Injected into ephemeral .wrangler.deploy.jsonc vars if set
  R2_BUCKET_NAME      Override R2 bucket name when --with-r2 is set (default: edge-mtmc-evidence)
EOF
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --check)
      MODE="check"
      shift
      ;;
    --local)
      MODE="local"
      shift
      ;;
    --deploy)
      MODE="deploy"
      shift
      ;;
    --with-r2)
      WITH_R2=1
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

require_cmd() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "Error: '${cmd}' is required but not installed in PATH" >&2
    exit 1
  fi
}

require_cmd node
require_cmd npm
require_cmd npx

if [[ ! -d "${WORKER_DIR}" || ! -f "${BASE_CONFIG}" ]]; then
  echo "Error: Cloudflare Worker project not found at ${WORKER_DIR}" >&2
  exit 1
fi

export PATH="${PATH}:${WORKER_DIR}/node_modules/.bin"

if ! (cd "${WORKER_DIR}" && npx wrangler --version >/dev/null 2>&1); then
  echo "Error: 'npx wrangler' is not available in ${WORKER_DIR}" >&2
  exit 1
fi

cleanup() {
  rm -f "${DEPLOY_CONFIG}"
}

parse_json_find_d1_uuid() {
  local target_name="$1"
  node -e '
const fs = require("fs");
const raw = fs.readFileSync(0, "utf8").trim();
let data = null;
const re = /^\s*[\[{]/gm;
let m;
while ((m = re.exec(raw)) !== null) {
  try {
    data = JSON.parse(raw.slice(m.index));
    break;
  } catch {}
}
if (data === null) data = JSON.parse(raw);
const items = Array.isArray(data) ? data : (Array.isArray(data.result) ? data.result : []);
const found = items.find((item) => item && item.name === process.argv[1]);
if (found && (found.uuid || found.database_id)) {
  process.stdout.write(String(found.uuid || found.database_id));
}
' "${target_name}"
}

parse_json_has_named_item() {
  local target_name="$1"
  node -e '
const fs = require("fs");
const raw = fs.readFileSync(0, "utf8").trim();
let data = null;
const re = /^\s*[\[{]/gm;
let m;
while ((m = re.exec(raw)) !== null) {
  try {
    data = JSON.parse(raw.slice(m.index));
    break;
  } catch {}
}
if (data === null) data = JSON.parse(raw);
const items = Array.isArray(data) ? data : (Array.isArray(data.result) ? data.result : []);
const found = items.some((item) => item && item.name === process.argv[1]);
process.stdout.write(found ? "1" : "0");
' "${target_name}"
}

render_deploy_config() {
  local d1_uuid="$1"
  local with_r2="$2"
  local bucket_name="$3"
  rm -f "${DEPLOY_CONFIG}"
  node -e '
const fs = require("fs");
const [basePath, outPath, dbName, dbUuid, withR2, bucketName] = process.argv.slice(1);
function stripJsonComments(src) {
  let out = "";
  let inStr = false;
  let escaped = false;
  for (let i = 0; i < src.length; i += 1) {
    const ch = src[i];
    const next = src[i + 1];
    if (inStr) {
      out += ch;
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === "\"") {
        inStr = false;
      }
      continue;
    }
    if (ch === "\"") {
      inStr = true;
      out += ch;
      continue;
    }
    if (ch === "/" && next === "/") {
      i += 2;
      while (i < src.length && src[i] !== "\n") i += 1;
      out += "\n";
      continue;
    }
    if (ch === "/" && next === "*") {
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) i += 1;
      i += 1;
      continue;
    }
    out += ch;
  }
  return out;
}
const cfg = JSON.parse(stripJsonComments(fs.readFileSync(basePath, "utf8")));

if (!Array.isArray(cfg.d1_databases)) {
  throw new Error("wrangler.jsonc missing d1_databases array");
}
let matchedD1 = false;
cfg.d1_databases = cfg.d1_databases.map((db) => {
  if (db && db.database_name === dbName) {
    matchedD1 = true;
    return { ...db, database_id: dbUuid };
  }
  return db;
});
if (!matchedD1) {
  throw new Error(`Could not find D1 binding for ${dbName}`);
}

if (withR2 === "1") {
  cfg.r2_buckets = [{ binding: "EVIDENCE_BUCKET", bucket_name: bucketName }];
}

cfg.vars = { ...(cfg.vars || {}) };
if (process.env.LIVE_TUNNEL_URL) {
  cfg.vars.LIVE_TUNNEL_URL = process.env.LIVE_TUNNEL_URL;
}
if (process.env.CLOUD_PUBLIC_READ) {
  cfg.vars.CLOUD_PUBLIC_READ = process.env.CLOUD_PUBLIC_READ;
}

fs.writeFileSync(outPath, JSON.stringify(cfg, null, 2) + "\n", { mode: 0o600 });
' "${BASE_CONFIG}" "${DEPLOY_CONFIG}" "${D1_DB_NAME}" "${d1_uuid}" "${with_r2}" "${bucket_name}"
  chmod 600 "${DEPLOY_CONFIG}"
}

create_metadata_index_idempotent() {
  local prop_name="$1"
  local prop_type="$2"
  local out=""
  local rc=0
  out="$(npx wrangler vectorize create-metadata-index "${VECTORIZE_INDEX_NAME}" \
    "--propertyName=${prop_name}" "--type=${prop_type}" 2>&1)" || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    local out_lower="${out,,}"
    if [[ "${out_lower}" == *"already exists"* || "${out_lower}" == *"alreadyexists"* || "${out_lower}" == *"duplicate"* ]]; then
      echo "Metadata index '${prop_name}' (${prop_type}) already exists on ${VECTORIZE_INDEX_NAME}."
    else
      echo "${out}" >&2
      return "${rc}"
    fi
  fi
}

if [[ "${MODE}" == "check" ]]; then
  echo "Running Cloudflare Worker checks in ${WORKER_DIR}..."
  (
    cd "${WORKER_DIR}"
    npm test
    npm run typecheck
    npx wrangler deploy --dry-run
  )
  echo "Cloudflare Worker checks passed."
  exit 0
fi

if [[ "${MODE}" == "local" ]]; then
  echo "Running local Worker tests and applying local D1 migrations..."
  (
    cd "${WORKER_DIR}"
    npm test
    npx wrangler d1 migrations apply "${D1_DB_NAME}" --local -y
  )
  echo "Local Worker tests and D1 migrations completed."
  exit 0
fi

# --deploy mode
trap cleanup EXIT INT TERM

cd "${ROOT_DIR}"

echo "Verifying Cloudflare authentication..."
npx wrangler whoami

echo "Checking D1 database '${D1_DB_NAME}'..."
D1_LIST_JSON="$(npx wrangler d1 list --json)"
D1_UUID="$(printf '%s' "${D1_LIST_JSON}" | parse_json_find_d1_uuid "${D1_DB_NAME}")"
if [[ -z "${D1_UUID}" ]]; then
  echo "Creating D1 database '${D1_DB_NAME}'..."
  npx wrangler d1 create "${D1_DB_NAME}"
  D1_LIST_JSON="$(npx wrangler d1 list --json)"
  D1_UUID="$(printf '%s' "${D1_LIST_JSON}" | parse_json_find_d1_uuid "${D1_DB_NAME}")"
fi
if [[ -z "${D1_UUID}" ]]; then
  echo "Error: failed to resolve UUID for D1 database '${D1_DB_NAME}'" >&2
  exit 1
fi

echo "Checking Vectorize index '${VECTORIZE_INDEX_NAME}'..."
VEC_LIST_JSON="$(npx wrangler vectorize list --json)"
VEC_EXISTS="$(printf '%s' "${VEC_LIST_JSON}" | parse_json_has_named_item "${VECTORIZE_INDEX_NAME}")"
if [[ "${VEC_EXISTS}" != "1" ]]; then
  echo "Creating Vectorize index '${VECTORIZE_INDEX_NAME}' (512-dim cosine)..."
  npx wrangler vectorize create "${VECTORIZE_INDEX_NAME}" --dimensions=512 --metric=cosine
fi

echo "Ensuring Vectorize metadata indexes on '${VECTORIZE_INDEX_NAME}'..."
create_metadata_index_idempotent "cls_name" "string"
create_metadata_index_idempotent "cam_id" "string"
create_metadata_index_idempotent "start_ts_ms" "number"
create_metadata_index_idempotent "end_ts_ms" "number"

if [[ "${WITH_R2}" -eq 1 ]]; then
  echo "Ensuring R2 bucket '${R2_BUCKET_NAME}'..."
  R2_OUT=""
  R2_RC=0
  R2_OUT="$(npx wrangler r2 bucket create "${R2_BUCKET_NAME}" 2>&1)" || R2_RC=$?
  R2_OUT_LOWER="${R2_OUT,,}"
  if [[ "${R2_RC}" -ne 0 ]] && [[ "${R2_OUT_LOWER}" != *"already exists"* && "${R2_OUT_LOWER}" != *"alreadyexists"* ]]; then
    echo "${R2_OUT}" >&2
    exit "${R2_RC}"
  fi
fi

echo "Rendering ephemeral deploy config ${DEPLOY_CONFIG_REL}..."
render_deploy_config "${D1_UUID}" "${WITH_R2}" "${R2_BUCKET_NAME}"

echo "Applying remote D1 migrations to '${D1_DB_NAME}'..."
npx wrangler d1 migrations apply "${D1_DB_NAME}" --remote -y --config "${DEPLOY_CONFIG_REL}"

echo "Deploying Cloudflare Worker 'edge-mtmc-cloud'..."
npx wrangler deploy --config "${DEPLOY_CONFIG_REL}"

if [[ -n "${CLOUD_SYNC_SECRET:-}" ]]; then
  echo "Updating Worker secret CLOUD_SYNC_SECRET via stdin..."
  printf '%s' "${CLOUD_SYNC_SECRET}" | npx wrangler secret put CLOUD_SYNC_SECRET --config "${DEPLOY_CONFIG_REL}"
fi

if [[ -n "${OPERATOR_API_TOKEN:-}" ]]; then
  echo "Updating Worker secret OPERATOR_API_TOKEN via stdin..."
  printf '%s' "${OPERATOR_API_TOKEN}" | npx wrangler secret put OPERATOR_API_TOKEN --config "${DEPLOY_CONFIG_REL}"
fi

echo "Deployment complete."
