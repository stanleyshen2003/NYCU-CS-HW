#!/usr/bin/env bash
# Start the FastAPI backend on http://localhost:8000 in the foreground.
# Leave this running and use scan_demo.sh in another shell.
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "${REPO_ROOT}/backend"

echo ">>> Starting backend on http://localhost:8000  (Ctrl-C to stop)"
exec uv run python main.py
