# Reproduce — clean the DB and run Sentinel Scanner end-to-end

This folder is the **single source of truth** for clearing state, rebuilding the
signature database from public sources, starting the backend, and verifying the
canonical EICAR demo end-to-end.

Everything here is reproducible and safe — only **hashes and signature rules**
are downloaded. The only malware-shaped file in the repo is the canonical EICAR
test string under `demo/eicar.txt`.

---

## TL;DR

```bash
cd ~/sentinel-scanner

# 1. Clean: wipe the SQLite app DB
./reproduce/clean_db.sh

# 2. Rebuild signature DB from public sources (seed mode — no external fetch)
./reproduce/build_sigdb.sh

# 3. Run the backend
./reproduce/run_backend.sh
#    (leave this running; in another shell continue below)

# 4. Scan the bundled EICAR demo and print the result
./reproduce/scan_demo.sh

# 5. Verify the DB ends in a clean, expected state
./reproduce/verify_db.sh
```

Expected after step 5:

```
scans=1, threats=1
threat: demo/eicar.txt  →  tier=high
        evidence: [{kind: identity, detector: signature_db, ...}]
OK: EICAR detected by signature_db at tier=high
```

---

## Prerequisites

- Python 3.11+
- [`uv`](https://github.com/astral-sh/uv) (Python package manager)
- `curl` (required) and `jq` (optional, pretty-prints `scan_demo.sh` output)

`verify_db.sh` shells out to Python's built-in `sqlite3` module — no extra CLI
needed.

Backend deps are installed automatically via `uv sync` (run once):

```bash
cd ~/sentinel-scanner/backend
uv sync
```

---

## What each script does

| Script              | Purpose |
|---------------------|---------|
| `clean_db.sh`       | Deletes `backend/sentinel.db` and recreates the schema fresh (0 scans, 0 threats). |
| `build_sigdb.sh`    | Rebuilds `backend/data/sigdb/` (Bloom + HashMap + Aho-Corasick + YARA cache + TLSH refs). Seed-only by default — pass `--full` to pull MalwareBazaar / ClamAV / YARA-Forge. |
| `run_backend.sh`    | Starts the FastAPI backend on `http://localhost:8000`. |
| `scan_demo.sh`      | POSTs `/scan` for `demo/`, pretty-prints the result via `jq`. |
| `verify_db.sh`      | Asserts the SQLite DB contains exactly the expected post-demo state. |

All scripts run from any directory — they resolve paths relative to the repo
root (`$(git rev-parse --show-toplevel)`).

---

## Full pipeline mode (optional — needs network)

The seed-mode signature DB is sufficient to detect EICAR and exercise every
layer. To rebuild with the full public corpus:

```bash
# Optional: free MalwareBazaar key from https://auth.abuse.ch/
export MB_AUTH_KEY=<your-key>

# Optional: ClamAV for .hdb / .ndb sources
sudo apt-get install -y clamav clamav-freshclam     # Debian/Ubuntu
# brew install clamav                                # macOS

./reproduce/build_sigdb.sh --full
```

`--full` fetches:

- MalwareBazaar hash CSV → SHA256 entries for L3
- ClamAV `main.hdb` → SHA256 entries for L3
- ClamAV `main.ndb` → byte patterns for L4 (Aho-Corasick)
- YARA-Forge Core rules → L5 detection

These downloads are **hash/signature-only**, never live malware.

---

## What "clean DB" means

`reproduce/clean_db.sh` clears the **application** database
(`backend/sentinel.db`), which stores scan history and threat findings. It does
**not** touch:

- `backend/data/sigdb/` — the signature database (rebuild with `build_sigdb.sh`)
- `demo/eicar.txt` — the canonical EICAR test artifact

After `clean_db.sh`, `verify_db.sh` (with `--empty`) expects `scans=0,
threats=0`.

---

## Expected final state

After running steps 1–5 once, the DB should contain exactly:

- **1 scan record** — pointing at `demo/`
- **1 threat record** — EICAR at `tier=high`, `skipped_reason=NULL`,
  `evidence_json` containing one record with `kind="identity"`,
  `detector="signature_db"`, and payload `sha256=275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f`

Any deviation (extra rows, wrong tier, missing identity evidence) means
something is wrong — re-run from step 1 and check the backend logs.
