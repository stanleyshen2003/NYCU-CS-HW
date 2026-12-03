# Sentinel Scanner

A signature-based virus scanner with Python FastAPI backend and Next.js frontend.

## Features

- **Directory scanning** — recurse a tree and classify each file.
- **Independent detectors** — SHA256 identity, ClamAV byte patterns (Aho-Corasick), YARA rules, TLSH similarity, Shannon entropy, PE anomalies. No "layer ordering" or first-match-wins.
- **Single classifier** — four tiers (`high` / `suspicious` / `clean` / `skipped`) assigned by one 5-line policy; `IDENTITY` (SHA256 match) short-circuits to `high`.
- **Streaming results** — NDJSON over HTTP, with per-file `evidence` lists.
- **SQLite history** — persistent scan list + per-scan threat detail.

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, Pydantic, uv
- **Frontend:** Next.js 14+, React 18+, TypeScript, Tailwind CSS
- **Testing:** pytest (backend), all tests passing

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- uv (Python package manager)

### Installation

```bash
cd ~/sentinel-scanner

# Backend
cd backend
uv sync

# Frontend
cd ../frontend
npm install
```

### Run

**Terminal 1 - Backend:**
```bash
cd ~/sentinel-scanner/backend
uv run python main.py
# Runs on http://localhost:8000
```

**Terminal 2 - Frontend:**
```bash
cd ~/sentinel-scanner/frontend
npm run dev
# Runs on http://localhost:3000
```

Visit `http://localhost:3000` to use the scanner.

## API Endpoints

### POST /scan
Scan a server-side directory and stream results as NDJSON.

```bash
curl -X POST http://localhost:8000/scan \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/path/to/scan"}'
```

### POST /scan/upload
Upload a `.zip` archive (up to 100 MB) and scan its contents. The backend extracts the zip safely, runs the same scanner, and streams NDJSON results with paths reported as `<filename>.zip/<entry>`. Nested zips are recursively unpacked up to 8 levels deep.

```bash
curl -X POST http://localhost:8000/scan/upload \
  -F "file=@/path/to/archive.zip"
```

### GET /scans
Paginated list of past scans (most-recent first), each with a summary of `high_count`, `suspicious_count`, `clean_count`, and `skipped_count`.

### GET /scan/{id}
Full detail for one scan — includes the complete threat list with per-file `evidence` arrays.

### GET /health
Health check endpoint.

```bash
curl http://localhost:8000/health
```

## Signature Database

The `signature_db` detector (SHA256 exact match) is backed by a Bloom-filter + HashMap, persisted under `backend/data/sigdb/`. The DB is **regeneratable** — never committed — and built reproducibly from public, hash-only sources only (MalwareBazaar, ClamAV `main.hdb` / `main.ndb`, YARA-Forge). Nothing is hardcoded in the codebase; running the build with no source flags produces an empty DB.

### One-time setup

```bash
# 1. Register a free Auth-Key at https://auth.abuse.ch/ for the MalwareBazaar CSV.
export MB_AUTH_KEY=<your-key>

# 2. (Optional) Install ClamAV to pull main.hdb
sudo apt-get install -y clamav clamav-freshclam   # Debian/Ubuntu
# brew install clamav                              # macOS

cd backend

# 3. Fetch MalwareBazaar CSV (~hundreds of MB; HASHES only, never malware)
uv run python -m scripts.fetch_malwarebazaar --output data/raw/malwarebazaar.csv

# 4. Fetch ClamAV main.hdb (~MB; signatures only, never malware)
uv run python -m scripts.fetch_clamav --output data/raw/main.hdb

# 4b. (Optional) Fetch ClamAV main.ndb (~5-10 MB; byte patterns, never malware)
uv run python -m scripts.fetch_clamav_ndb --output data/raw/main.ndb

# 4c. (Optional) Fetch YARA-Forge Core rules (~MB; signature rules, never malware)
uv run python -m scripts.fetch_yara_forge --output data/raw/yara-forge

# 5. Build the persisted SignatureDB + PatternDB + YaraRules
uv run python -m scripts.build_sigdb \
    --mb-csv data/raw/malwarebazaar.csv \
    --clamav-hdb data/raw/main.hdb \
    --clamav-ndb data/raw/main.ndb \
    --yara-rules-dir data/raw/yara-forge \
    --output data/sigdb
```

### Safety

These scripts only download **hashes and signatures**, never live malware. The only malware-shaped artifact in the repo is the EICAR test file under `demo/` — used as a target for scans, not as a signature source.

### Pattern wildcards

The `pattern_db` detector uses Aho-Corasick over ClamAV `.ndb` byte patterns. The current implementation supports:

- **Fixed hex patterns** — loaded directly into the automaton.
- **`*` wildcard** — pattern split on `*` into fragments; fragments must appear in order in the scanned file.

Patterns containing `??`, `{n}`, `{n-m}`, alternation `(aa|bb)`, character classes `[aa-bb]`, or negation `!aa` are **skipped** at build time and counted in `PatternDB.skipped_count`. ClamAV target-type filter is `{0 any, 1 PE, 7 ASCII text}` to keep memory bounded.

### YARA rules

The `yara` detector runs YARA rules against each file via `yara-python`. Rules come from the YARA-Forge "Core" weekly release (cleaned of external-variable dependencies). Each matched rule emits a `CONTENT` evidence record with the rule name, namespace, and tags — multiple rule hits each count toward the classifier's `>=2 → high` rule.

Rules are cached as `data/sigdb/yara_rules.cache` (yara-python's native binary format). Regenerate after upgrading yara-python across major versions:

```bash
cd backend
uv run python -m scripts.fetch_yara_forge --output data/raw/yara-forge
uv run python -m scripts.build_sigdb --yara-rules-dir data/raw/yara-forge --output data/sigdb
```

### Similarity & anomaly detectors

Three more detectors run on every file:

- **`tlsh`** — each file's TLSH digest is compared against MalwareBazaar's pre-computed reference set. Distance < 70 emits a `SIMILARITY` evidence record.
- **`entropy`** — entropy > 7.2 bits/byte emits an `ANOMALY` record (likely packed/encrypted).
- **`pe_anomaly`** — MZ-prefixed files run through `pefile`; structural oddities (section count, RWX sections, implausible timestamps) emit an `ANOMALY` record.

A single record yields `tier="suspicious"`; combined with any other detector (or with `signature_db`), the file lands at `tier="high"`. The TLSH reference set is built opportunistically from the MalwareBazaar CSV — no extra fetch step required.

## Demo

Two fixtures cover both scan paths.

### Directory scan (`POST /scan`) — `demo/eicar.txt`

1. Start the backend and frontend (see [Run](#run))
2. Open `http://localhost:3000`
3. Enter the demo directory path: `~/sentinel-scanner/demo`
4. Click **Start Scan**

The scanner should report one threat:

- **File:** `~/sentinel-scanner/demo/eicar.txt`
- **Tier:** `high`
- **Evidence:** two records — `identity / signature_db` (MD5 match against ClamAV's `Eicar-Test-Signature` from `main.hdb`, routed through the MD5-only index — see design §8) plus `content / yara` (e.g. `TRELLIX_ARC_Malw_Eicar` from YARA-Forge). The IDENTITY hit alone short-circuits the classifier to `tier=high`; the YARA hit corroborates.
- **SHA256:** `275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f`  ·  **MD5:** `44d88612fea8a8f36de82e1278abb02f` (both shown for reference; neither is hardcoded in the codebase — both originate from external public feeds at sigdb-build time)

You can also hit the API directly:

```bash
curl -X POST http://localhost:8000/scan \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/home/stanley/sentinel-scanner/demo"}'
```

### Zip upload scan (`POST /scan/upload`) — `demo/eicar-complex.zip`

Switch to the **Upload zip** tab in the frontend and upload `demo/eicar-complex.zip`. This 42 KB fixture exercises every tier the scanner can assign at practical sizes:

| Path (as displayed) | Tier | Evidence |
|---|---|---|
| `00-readme.txt` | `clean` | No detector fired — confirms no false positives |
| `10-known-bad/eicar.txt` | `high` | `signature_db` IDENTITY + `yara` CONTENT |
| `20-nested/outer.zip/deeper.zip/eicar-buried.txt` | `high` | Same EICAR signals two levels deep (recursive unpacker) |
| `20-nested/outer.zip/locked.zip` | `suspicious` | ZipCrypto-locked; unpacker leaves it opaque — `entropy` ANOMALY fires |
| `30-encrypted/payload.aes` | `suspicious` | 32 KB high-entropy bytes — `entropy` ANOMALY fires; no signature can match |

The fixture can be regenerated at any time:

```bash
python3 demo/build_complex_zip.py
```

## Project Structure

```
sentinel-scanner/
├── backend/           # FastAPI server
│   ├── main.py        # API endpoints + NDJSON streaming
│   ├── upload.py      # Zip upload helpers: validate, extract, nested-zip unpacker
│   ├── models.py      # Pydantic models
│   ├── scanner.py     # Size gate → fan-out → classifier orchestration
│   ├── classifier.py  # Tier enum + 5-line classify()
│   ├── evidence.py    # Evidence + EvidenceKind
│   ├── detectors/     # One thin wrapper per engine
│   ├── sigdb/         # SignatureDB, PatternDB, YaraRules, TLSHRef engines
│   ├── analyzers/     # shannon_entropy, pe_anomalies
│   ├── pyproject.toml
│   └── tests/         # pytest tests
├── frontend/         # Next.js app
│   ├── app/          # App router pages
│   ├── components/   # React components
│   ├── types/        # TypeScript types
│   └── package.json
├── docs/             # Design & implementation docs
├── demo/             # EICAR test file
└── README.md
```

## Testing

**Backend:**
```bash
cd backend
uv run pytest tests/ -v
```

All 102 tests passing ✅

**Frontend Build:**
```bash
cd frontend
npm run build
```

## Implementation Status

✅ Backend complete (all tests passing)
✅ Frontend complete (components + pages)
✅ Demo EICAR file included
✅ Comprehensive documentation
✅ Git history with clear commits

## Author

Implemented with Claude Code
