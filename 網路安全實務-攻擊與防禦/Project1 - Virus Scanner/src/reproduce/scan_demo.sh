#!/usr/bin/env bash
# Scan the bundled EICAR demo directory and pretty-print the response.
# Requires run_backend.sh to be running in another shell.
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
DEMO_DIR="${REPO_ROOT}/demo"
BACKEND_URL="${BACKEND_URL:-http://localhost:8000}"

if ! command -v jq >/dev/null 2>&1; then
  echo "warning: jq not installed — raw JSON will be printed instead of pretty output" >&2
  PRETTY="cat"
else
  PRETTY="jq"
fi

echo ">>> POST ${BACKEND_URL}/scan  (directory_path=${DEMO_DIR})"
curl -fsS -X POST "${BACKEND_URL}/scan" \
  -H "Content-Type: application/json" \
  -d "{\"directory_path\": \"${DEMO_DIR}\"}" \
  | ${PRETTY}
