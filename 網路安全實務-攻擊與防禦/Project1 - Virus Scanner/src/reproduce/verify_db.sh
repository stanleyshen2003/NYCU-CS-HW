#!/usr/bin/env bash
# Verify backend/sentinel.db is in the expected state.
#   default        → expect exactly 1 EICAR threat from the demo scan
#   --empty        → expect 0 scans, 0 threats (post-clean state)
#   --dump         → dump all rows; no assertions
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
DB_PATH="${REPO_ROOT}/backend/sentinel.db"

if [[ ! -f "${DB_PATH}" ]]; then
  echo "ERROR: ${DB_PATH} does not exist — run reproduce/clean_db.sh first" >&2
  exit 1
fi

MODE="${1:-demo}"

cd "${REPO_ROOT}/backend"
exec uv run python "${REPO_ROOT}/reproduce/verify_db.py" "${DB_PATH}" "${MODE}"
