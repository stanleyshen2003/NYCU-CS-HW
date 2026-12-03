#!/usr/bin/env bash
# Wipe backend/sentinel.db and recreate the schema fresh.
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
DB_PATH="${REPO_ROOT}/backend/sentinel.db"

if [[ -f "${DB_PATH}" ]]; then
  rm -f "${DB_PATH}"
  echo "Removed ${DB_PATH}"
else
  echo "No existing DB at ${DB_PATH} (already clean)"
fi

cd "${REPO_ROOT}/backend"
uv run python -c "import db; db.init_db(); print('Initialized fresh schema at', db.DB_PATH)"
