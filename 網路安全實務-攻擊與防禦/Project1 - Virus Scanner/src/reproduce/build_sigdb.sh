#!/usr/bin/env bash
# Rebuild backend/data/sigdb/ from public sources fetched over the network.
# Fetches: MalwareBazaar full CSV + ClamAV main.hdb + ClamAV main.ndb + YARA-Forge Core.
# Nothing is hardcoded; running this offline will fail at the first fetch step.
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "${REPO_ROOT}/backend"

mkdir -p data/raw

echo ">>> Fetching MalwareBazaar full hash CSV"
uv run python -m scripts.fetch_malwarebazaar --output data/raw/malwarebazaar.csv

echo ">>> Fetching ClamAV main.hdb (MD5 sigs)"
uv run python -m scripts.fetch_clamav --output data/raw/main.hdb

echo ">>> Fetching ClamAV main.ndb (byte patterns)"
uv run python -m scripts.fetch_clamav_ndb --output data/raw/main.ndb

echo ">>> Fetching YARA-Forge Core rules"
uv run python -m scripts.fetch_yara_forge --output data/raw/yara-forge

echo ">>> Building combined SignatureDB + PatternDB + YaraRules + TLSHRef"
uv run python -m scripts.build_sigdb \
    --mb-csv         data/raw/malwarebazaar.csv \
    --clamav-hdb     data/raw/main.hdb \
    --clamav-ndb     data/raw/main.ndb \
    --yara-rules-dir data/raw/yara-forge \
    --output         data/sigdb

echo
echo "Built artifacts under backend/data/sigdb/:"
ls -lh data/sigdb/
