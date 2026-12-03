# Sentinel Scanner — Design Document

**Project:** Sentinel Scanner (NS Project)
**Revised:** 2026-05-31
**Status:** **Implemented.** The evidence-classifier refactor (Plan 6) landed on 2026-05-27. The **zip upload scan** feature (§9.2 / §18) and the **`skipped` tier split** (§4 / §6) landed on 2026-05-28. **Recursive nested-zip unpacking** and a five-row multi-tier demo fixture (§14, §18) landed on 2026-05-31. The code under `backend/` and `frontend/` matches this design. See §16 for residual open work.

---

## 1. Project Overview

The **Sentinel Scanner** scans a directory tree for known malware and suspicious files. Each file is run through a set of **independent detectors**; the evidence each detector produces is aggregated, and a single **classifier** assigns one of four tiers — `high`, `suspicious`, `clean`, or `skipped` — to the file.

There is no "layer" ordering and no "first match wins" precedence. All detectors are free to fire on the same file; the classifier sees the full set of evidence.

**Core goals:**
- Accurate detection of known malware via exact-hash, byte-pattern, and YARA signatures
- Fuzzy detection of variants via TLSH locality-sensitive hashing
- Heuristic flagging via Shannon entropy + PE-header anomalies
- A single, easily-tunable classification policy (one function)
- Streaming, real-time NDJSON results
- Persistent scan history in SQLite

---

## 2. Architecture

### High-level diagram

```
┌─────────────────────────────────────────────────────────┐
│                    Next.js Frontend                      │
│  • Scan UI + real-time NDJSON feed                       │
│  • Scan history list + detail view                       │
└────────────────┬────────────────────────────────────────┘
                 │ HTTP — NDJSON streaming
                 ↓
┌─────────────────────────────────────────────────────────┐
│              Python FastAPI Backend                      │
│  • POST /scan          — stream results as NDJSON        │
│  • POST /scan/upload   — same stream, source is a .zip   │
│  • GET  /scans         — paginated scan history          │
│  • GET  /scan/{id}     — full detail for one scan        │
│  • GET  /health        — liveness                        │
│  • SQLite persistence via db.py                          │
└──────────────┬──────────────────────────────────────────┘
               │
    ┌──────────▼─────────────────────────────────────────┐
    │           Scanner (scanner.py)                     │
    │                                                    │
    │       ┌──────────────────────────┐                 │
    │       │       file bytes         │                 │
    │       └─────────────┬────────────┘                 │
    │                     ↓                              │
    │       ┌──────────────────────────┐                 │
    │       │   size gate              │ ── too big ──→ │ tier="skipped"
    │       └─────────────┬────────────┘                 │
    │                     ↓                              │
    │   ┌─────────────────────────────────┐              │
    │   │       Detector fan-out          │              │
    │   │  (cheap detectors first as      │              │
    │   │   perf gate; architecturally    │              │
    │   │   unordered)                    │              │
    │   └──┬──────┬────────┬───────┬──────┘              │
    │      │      │        │       │                     │
    │      ↓      ↓        ↓       ↓                     │
    │  identity content similar  anomaly                 │
    │  (hash)  (AC/YARA) (TLSH) (entropy, PE)            │
    │      │      │        │       │                     │
    │      └──────┴────┬───┴───────┘                     │
    │                  ↓                                 │
    │       ┌──────────────────────┐                     │
    │       │  Evidence aggregator │  list[Evidence]     │
    │       └──────────┬───────────┘                     │
    │                  ↓                                 │
    │       ┌────────────────────────────────────────┐   │
    │       │  Tier classifier                       │   │
    │       │   skipped=True        → skipped        │   │
    │       │   any IDENTITY        → high           │   │
    │       │   len(evidence) >= 2  → high           │   │
    │       │   len(evidence) == 1  → suspicious     │   │
    │       │   len(evidence) == 0  → clean          │   │
    │       └──────────┬─────────────────────────────┘   │
    │                  ↓                                 │
    │         ThreatResult / NDJSON event                │
    └────────────────────────────────────────────────────┘

    ┌────────────────────────────────────────────────────┐
    │     Signature Database (data/sigdb/)               │
    │  hashes.json + hashes.bloom   (SHA256 → identity)  │
    │  patterns.json                (Aho-Corasick)       │
    │  yara_rules.cache             (yara-python binary) │
    │  tlsh_ref.json                (TLSH reference set) │
    └────────────────────────────────────────────────────┘
```

### Block-to-data map (data provenance)

Every detector matches the scanned file's data against a **public reference dataset**. The table below names the upstream source for each block — that is what we are actually comparing against — alongside the local artifact under `data/sigdb/` that holds the indexed form, and the rule that decides whether evidence is emitted.

| Block | What the block computes from the file | Reference dataset (public source) | Local artifact (built by `build_sigdb.py`) | Match rule / threshold |
|-------|---------------------------------------|------------------------------------|--------------------------------------------|------------------------|
| **size gate** | `os.stat().st_size` | *(no external dataset)* | *(none)* | size > `SIZE_LIMIT_BYTES` (default 256 MB) → `tier="skipped"`, no detectors run |
| `signature_db` detector | SHA256 of file bytes | **MalwareBazaar** full hash CSV (`abuse.ch`, free — column 0)  ·  **ClamAV `main.hdb`** (Cisco/Talos signature feed — MD5) | `hashes.bloom` (Bloom filter, fast reject) → `hashes.json` (HashMap, confirm) | exact SHA256 hit → `IDENTITY` evidence |
| `pattern_db` detector | raw file bytes | **ClamAV `main.ndb`** — Cisco/Talos *Extended Signature Format* byte-pattern feed (target types 0 / 1 / 7 only) | `patterns.json` (rebuilt into `pyahocorasick` automaton on load) | Aho-Corasick fragment match → `CONTENT` evidence |
| `yara` detector | raw file bytes | **YARA-Forge "Core" weekly release** — community-curated YARA rule pack ([github.com/YARAHQ/yara-forge](https://github.com/YARAHQ/yara-forge)) | `yara_rules.cache` (`yara-python` compiled binary) | any rule match → `CONTENT` evidence (one per matched rule) |
| `tlsh` detector | TLSH digest of file bytes (`tlsh.hash`) | **MalwareBazaar** full CSV column 13 (`tlsh`) — TLSH digests pre-computed by abuse.ch over their malware corpus | `tlsh_ref.json` (linear-scan reference set: `[(tlsh_digest, family_name), …]`) | nearest distance < 70 → `SIMILARITY` evidence |
| `entropy` detector | Shannon entropy (bits/byte) of file bytes | *(no external dataset — pure heuristic)* | *(none)* | entropy > 7.2 → `ANOMALY` evidence |
| `pe_anomaly` detector | PE structural fields (`pefile.PE`) — section count, section RWX flags, `TimeDateStamp` | *(no external dataset — well-known PE-format invariants)* | *(none)* | section count ∉ [1..16] **or** RWX section present **or** implausible `TimeDateStamp` → `ANOMALY` evidence |
| **evidence aggregator** | — | — | — | concatenates per-detector outputs into `list[Evidence]` |
| **tier classifier** | — | — | — | `skipped=True` → `SKIPPED`; else `IDENTITY` present → `HIGH`; else `len ≥ 2` → `HIGH`; else `len == 1` → `SUSPICIOUS`; else `CLEAN` |
| **result emitter** | `file_path`, `file_size_bytes`, `tier`, `evidence` | — | — | `ThreatResult` / NDJSON stream event (every scanned file is emitted, including `clean` and `skipped`) |

### Source attributions

| Public source | Provider | What we use it for | Fetch script |
|---------------|----------|---------------------|--------------|
| **MalwareBazaar** full CSV | abuse.ch (Swiss CERT / Spamhaus partner) | SHA256 hashes (`signature_db`) **and** TLSH digests (`tlsh`) | `scripts/fetch_malwarebazaar.py` |
| **ClamAV `main.hdb`** | Cisco / Talos | MD5 hash entries for `signature_db` (parsed; MD5 lookup path not yet wired — see §16) | `scripts/fetch_clamav.py` |
| **ClamAV `main.ndb`** | Cisco / Talos | Byte-pattern feed for `pattern_db` | `scripts/fetch_clamav_ndb.py` |
| **YARA-Forge Core** | YARAHQ (community, weekly release) | YARA rule corpus for `yara` | `scripts/fetch_yara_forge.py` |

**Safety:** all four fetch scripts download **hashes and signatures only** — no live malware binaries. The only malware-shaped artifact in the repo is the canonical EICAR text under `demo/eicar.txt` (the test file we scan against, not a signature source). Nothing in the codebase hardcodes a signature value; signatures only exist in the rebuildable `data/sigdb/` artefacts.

### Runtime invariants

- File bytes are read **once** per file (`open(path, "rb").read()`) and shared by reference across detectors. Detectors must not mutate them.
- The signature DB is loaded **once at process start** (`main.py` lifespan) and shared read-only. No detector loads its own copy.
- The classifier **never reads file bytes or the signature DB** — only the evidence list and the `skipped` flag. This is what makes the policy testable in isolation.

### Technology stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Backend | Python 3.11+, FastAPI | Async streaming, Pydantic validation |
| Frontend | Next.js 14+, React 18+, TypeScript, Tailwind CSS | Modern UI, real-time NDJSON |
| Scanning | `rbloom`, `pyahocorasick`, `yara-python`, `python-tlsh`, `pefile` | Best-in-class per detector |
| Persistence | SQLite (stdlib `sqlite3`) | Lightweight, no external DB |
| Build tooling | `uv` (Python), `npm` (frontend) | Fast, reproducible |

---

## 3. Detectors

Each detector is an independent function. Given a file, it returns zero or more `Evidence` records. No detector decides the file's tier — that's the classifier's job.

| Detector | Backed by | What it asserts | Evidence `kind` |
|----------|-----------|-----------------|-----------------|
| `signature_db` | `sigdb.SignatureDB` | "This file's SHA256 or MD5 is on a known-bad list" (SHA256 first via Bloom-gated lookup; on miss, MD5 fallback via `md5_index` — see §8) | `IDENTITY` |
| `pattern_db` | `sigdb.PatternDB` (Aho-Corasick over ClamAV `.ndb`) | "This file contains a known-malicious byte pattern" | `CONTENT` |
| `yara` | `sigdb.YaraRules` (YARA-Forge Core) | "This file matches a YARA rule" | `CONTENT` |
| `tlsh` | `sigdb.TLSHRef` (MalwareBazaar TLSH digests) | "This file is TLSH-near a known family (distance < 70)" | `SIMILARITY` |
| `entropy` | `analyzers.heuristics2.shannon_entropy` | "This file's entropy is > 7.2 (likely packed/encrypted)" | `ANOMALY` |
| `pe_anomaly` | `analyzers.heuristics2.pe_anomalies` (`pefile`) | "This PE has anomalous sections / timestamp / flags" | `ANOMALY` |

> **Removed from prior design:** the layered `L1` size-anomaly detector and `L2` magic-byte detector. Size is now a **gate** (see §4), not a detector. Magic-byte checking is redundant with `pattern_db` and `yara` and is dropped.

### Detector contract

```python
def detect(file_bytes: bytes, file_meta: FileMeta) -> list[Evidence]:
    """Return zero or more Evidence records. Must not raise on malformed input."""
```

Detectors are **side-effect-free** and **stateless** with respect to other detectors. They may share read-only state (the signature DB, the YARA cache) but never coordinate.

---

## 4. Size gate

Files above the configured size threshold (default: **256 MB**) are short-circuited **before** the detector fan-out. They are reported with:

```json
{
  "tier": "skipped",
  "skipped_reason": "too_large",
  "file_size_bytes": <actual>,
  "size_limit_bytes": <configured>
}
```

`skipped` and `clean` are **distinct tiers**:

- `clean` — file was fully scanned and no detector fired.
- `skipped` — file was **not** scanned (currently only because it exceeded the size gate; `skipped_reason="too_large"`).

Both are stored in the DB and surfaced to the frontend so users can see what was scanned and what was not. The split was introduced on 2026-05-28 — previously, skipped files were folded under `clean` with a `skipped_reason` flag.

The size threshold is a guardrail against memory exhaustion when scanning ISOs, disk images, and similar artifacts — not a security signal. A skipped file is unknown, not confirmed clean; the dedicated tier makes that distinction first-class instead of relying on the `skipped_reason` column to disambiguate.

---

## 5. Evidence model

```python
class EvidenceKind(StrEnum):
    IDENTITY    = "identity"      # exact hash match
    CONTENT     = "content"       # byte pattern / YARA rule match
    SIMILARITY  = "similarity"    # TLSH near-match
    ANOMALY     = "anomaly"       # entropy / PE / structural oddity

@dataclass(frozen=True)
class Evidence:
    kind:     EvidenceKind
    detector: str           # detector name: "signature_db", "yara", ...
    reason:   str           # human-readable summary
    payload:  dict[str, Any]  # detector-specific fields (sha256, offset, rule_tags, distance, ...)
```

`payload` shape is detector-specific and is opaque to the classifier. Examples:

| Detector | Typical `payload` |
|----------|------------------|
| `signature_db` | `{"sha256": "...", "md5": "...", "source": "malwarebazaar"}` |
| `pattern_db` | `{"pattern_name": "Eicar.Test", "offset": 0, "fragment_count": 1}` |
| `yara` | `{"rule": "SUSP_PE_Obfuscation_Section", "tags": ["pe", "obfuscation"], "severity": "high", "meta": { ...full rule meta dict (~17 keys for YARA-Forge rules: `score`, `description`, `malware_family`, `reference`, ...)... }}` |
| `tlsh` | `{"distance": 42, "family": "AgentTesla"}` |
| `entropy` | `{"entropy": 7.42}` |
| `pe_anomaly` | `{"anomalies": ["rwx_section", "implausible_timestamp"]}` |

---

## 6. Tier classifier

The single source of truth for tier assignment.

```python
def classify(evidence: list[Evidence], *, skipped: bool) -> Tier:
    if skipped:
        return Tier.SKIPPED
    if any(e.kind == EvidenceKind.IDENTITY for e in evidence):
        return Tier.HIGH
    if len(evidence) >= 2:
        return Tier.HIGH
    if len(evidence) == 1:
        return Tier.SUSPICIOUS
    return Tier.CLEAN
```

### Rationale

- **`skipped` short-circuit** — files that weren't scanned (size gate) have no evidence to weigh. They go to a dedicated tier rather than being conflated with `clean`.
- **`IDENTITY` short-circuit** — a SHA256 hit means "this is the exact known-bad binary." There is no stronger evidence; never demote it.
- **`≥2 detectors → high`** — two independent signals firing on the same file is a strong corroboration. A YARA hit plus high entropy is much more confident than either alone.
- **`1 detector → suspicious`** — a lone heuristic (e.g., only `entropy > 7.2`) is too false-positive-prone to call malware. Surface it for triage; don't classify as `high`.
- **`0 detectors → clean`** — clean files are reported (one `ThreatResult` row each, empty `evidence: []`) so users can see what was actually scanned. They count toward `clean_count`, but `threats_found` excludes them.

### Tier set

```python
class Tier(StrEnum):
    HIGH       = "high"        # confirmed or corroborated
    SUSPICIOUS = "suspicious"  # single signal — needs triage
    CLEAN      = "clean"       # scanned, no detector fired
    SKIPPED    = "skipped"     # not scanned (size gate); skipped_reason explains why
```

`critical`, `medium`, `low`, and `info` from the legacy 6-tier set are **removed**.

---

## 7. Data sources

All sources provide **hashes and signatures only** — never live malware binaries.

| Source | What we use | Feeds detector |
|--------|------------|----------------|
| MalwareBazaar full CSV | SHA256, MD5, TLSH, family name | `signature_db`, `tlsh` |
| ClamAV `main.hdb` | MD5 hashes | `signature_db` (MD5 lookup — see §16) |
| ClamAV `main.ndb` | Hex byte patterns (incl. `Eicar.Test`) | `pattern_db` |
| YARA-Forge Core weekly release | YARA rules (incl. EICAR detection rules) | `yara` |

### MalwareBazaar CSV column layout

| Index | Field |
|-------|-------|
| 0 | SHA256 |
| 1 | MD5 |
| 6 | Family name |
| 13 | TLSH digest |

---

## 8. Signature database build pipeline

`data/sigdb/` is **never committed** — it is rebuilt reproducibly from raw sources.

```
backend/
  scripts/
    fetch_malwarebazaar.py  → data/raw/malwarebazaar.csv
    fetch_clamav.py         → data/raw/main.hdb
    fetch_clamav_ndb.py     → data/raw/main.ndb
    fetch_yara_forge.py     → data/raw/yara-forge/
    build_sigdb.py          → data/sigdb/  (assembles all four indexes)
```

```bash
cd backend
uv run python -m scripts.build_sigdb \
    --mb-csv         data/raw/malwarebazaar.csv \   # enables signature_db (SHA256) + tlsh
    --clamav-hdb     data/raw/main.hdb \            # enables signature_db (MD5)
    --clamav-ndb     data/raw/main.ndb \            # enables pattern_db
    --yara-rules-dir data/raw/yara-forge \          # enables yara
    --output         data/sigdb
```

Without flags the build produces empty indexes — the project ships no hardcoded signatures. At least one source flag must be supplied (or just run `./reproduce/build_sigdb.sh`, which fetches them all).

### Persisted files

| File | Contents | Written when |
|------|----------|--------------|
| `hashes.json` | HashMap: `{sha256 → {name, md5, source}}` (SHA256-keyed feeds — MalwareBazaar etc.) | always |
| `hashes.bloom` | `rbloom` Bloom filter (deterministic SHA256-derived `hash_func`, `save_bytes()` / `load_bytes()`) | always |
| `md5_only.json` | HashMap: `{md5 → {name, source}}` — feeds that publish *only* MD5 (ClamAV `main.hdb`). Loaded into `SignatureDB.md5_index` alongside the MD5s mirrored from `hashes.json` | only if at least one MD5-only entry was ingested (omitted when empty) |
| `patterns.json` | Serialized pattern list (rebuilt into Aho-Corasick on load; `latin-1`-encoded byte fragments) | always |
| `yara_rules.cache` | `yara-python` compiled binary | only if `--yara-rules-dir` supplied |
| `tlsh_ref.json` | `[[tlsh_digest, family_name], ...]` from MalwareBazaar | only if `--mb-csv` supplied |

---

## 9. API specification

### POST /scan

Streams scan results as NDJSON.

**Request:**
```json
{ "directory_path": "/path/to/scan" }
```

**Stream events:**

```jsonc
// First event
{"type": "start", "scan_id": "<uuid>"}

// Progress heartbeat (emitted every N files; coarse-grained, advisory)
{
  "type": "progress",
  "files_scanned": 40,
  "total_files": 40,
  "current_file": "/path/to/whatever.bin"
}

// Per-file events (one per scanned file — including tier="clean" and tier="skipped")
{
  "type": "threat",
  "file_path": "/path/to/malware.exe",
  "file_size_bytes": 8192,
  "tier": "high",
  "evidence": [
    {
      "kind": "identity",
      "detector": "signature_db",
      "reason": "SHA256 match: <family-name from MalwareBazaar>",
      "payload": {"sha256": "275a021b...", "md5": null, "source": "malwarebazaar"}
    }
  ],
  "skipped_reason": null,
  "detected_timestamp": "2026-05-27T10:00:00.000000"
}

// Skipped-file event (for files over the size gate)
{
  "type": "threat",
  "file_path": "/path/to/huge.iso",
  "file_size_bytes": 524288000,
  "tier": "skipped",
  "evidence": [],
  "skipped_reason": "too_large",
  "size_limit_bytes": 268435456,
  "detected_timestamp": "2026-05-27T10:00:01.000000"
}

// Final event
{
  "type": "complete",
  "scan_metadata": {
    "scan_time": "...",
    "directory_scanned": "...",
    "total_files_scanned": 100,
    "scan_duration_seconds": 1.23
  },
  "summary": {
    "high_count": 1,
    "suspicious_count": 0,
    "clean_count": 99,
    "skipped_count": 0
  },
  "threats": [ ... ]
}
```

**Removed fields** (legacy 6-layer schema): `threat_level`, `detection_layer`, `detection_reason`, `hash_sha256`, `hash_md5`, `detection_offset`, `yara_rule_tags`, `heuristic_signals`, `tlsh_distance`.

All of that information now lives inside `evidence[*].payload`. Clients that need it should read from there.

### POST /scan/upload

Same NDJSON streaming protocol as `POST /scan`, but the source is a user-uploaded `.zip` archive instead of a server-side directory path. The backend safely extracts the zip into a temp directory, runs the same `DirectoryScanner`, rewrites file paths so threats are reported under `<filename>.zip/<entry>`, and cleans up extraction artefacts in a `finally` block. Full design — including the path-traversal guard, zip-bomb cap (uncompressed-size and compression-ratio limits), symlink filtering, and frontend `<Tabs>` integration — lives in `docs/superpowers/specs/2026-05-26-zip-upload-scan-design.md`. The implementation lives in `backend/upload.py` + the `/scan/upload` handler in `backend/main.py`.

**Request:** `multipart/form-data` with a `file` field (the `.zip`). Hard upload limit: **100 MB**.

**Response:** same `application/x-ndjson` stream as `POST /scan` — `start` → `progress*` → `threat*` → `complete` — so existing stream-consumer code on the frontend works unchanged. Errors specific to this endpoint (invalid zip, traversal entries, zip bomb) surface as the standard `{"type": "error", ...}` event.

**Storage convention:** scans created via this endpoint store `scans.directory_path = "zip://<original_filename>"`. The `zip://` prefix is the canonical signal that a scan row originated from an upload; the frontend uses it to render a **ZIP** badge in `ScanHistory`. No schema change.

### GET /scans

Most-recent-first list of past scans, each with the updated `summary` block:

```json
{ "high_count": 1, "suspicious_count": 0, "clean_count": 99, "skipped_count": 0 }
```

### GET /scan/{id}

Full detail for one scan — includes the threat list with full `evidence` lists.

### GET /health

Returns `{"status": "ok"}`.

---

## 10. SQLite schema

Database: `backend/sentinel.db` (gitignored; `init_db()` is idempotent).

### `scans`

Unchanged from prior design.

| Column | Type | Notes |
|--------|------|-------|
| `id` | TEXT PK | UUID |
| `directory_path` | TEXT | Either a filesystem path *or* `zip://<original_filename>` for scans created by `POST /scan/upload` |
| `status` | TEXT | `running` / `completed` / `failed` |
| `scan_start_time` | TEXT | ISO-8601 UTC |
| `scan_end_time` | TEXT | ISO-8601 UTC |
| `total_files_scanned` | INTEGER | |
| `threats_found` | INTEGER | Count of `tier IN ('high','suspicious')` rows |
| `created_at` | TEXT | DEFAULT CURRENT_TIMESTAMP |

### `threats`

| Column | Type | Notes |
|--------|------|-------|
| `id` | INTEGER PK AUTOINCREMENT | |
| `scan_id` | TEXT FK | → `scans.id` |
| `file_path` | TEXT | |
| `file_size_bytes` | INTEGER | |
| `tier` | TEXT | `high` / `suspicious` / `clean` / `skipped` (constrained in `db.VALID_TIERS`) |
| `evidence_json` | TEXT | JSON array of `Evidence` records (empty `[]` when `tier='clean'` or `tier='skipped'`) |
| `skipped_reason` | TEXT | `'too_large'` (only set when `tier='skipped'`) or NULL |
| `detected_timestamp` | TEXT | ISO-8601 UTC |

### `scan_summaries`

| Column | Type | Notes |
|--------|------|-------|
| `scan_id` | TEXT PK | → `scans.id` |
| `high_count` | INTEGER DEFAULT 0 | |
| `suspicious_count` | INTEGER DEFAULT 0 | |
| `clean_count` | INTEGER DEFAULT 0 | files fully scanned with no detector evidence |
| `skipped_count` | INTEGER DEFAULT 0 | files short-circuited by the size gate (not scanned) |

### Migration from the legacy 6-tier schema

The legacy columns (`threat_level`, `detection_layer`, `detection_reason`, `hash_sha256`, `hash_md5`, `detection_offset`, `yara_rule_tags`, `heuristic_signals`, `tlsh_distance`, and the `critical_count` / `medium_count` / `low_count` / `info_count` summary columns) are **dropped**. The recommended migration path is:

```bash
./reproduce/clean_db.sh   # wipe and recreate from the new schema
```

`init_db()` is idempotent and additionally performs two narrow best-effort fix-ups in place, so older DBs touched by intermediate releases don't have to be wiped:

1. Renames a pre-existing `none_count` or `low_count` column to `clean_count` (left over from the tier-name renames in Plan 6's follow-ups).
2. Adds the `skipped_count` column if missing, then reclassifies any `tier='clean'` rows that still carry a `skipped_reason` to `tier='skipped'` and rebuilds the `clean_count` / `skipped_count` columns from the corrected rows.

There is no in-place rewrite path for the original 6-tier schema; for that, use `clean_db.sh`.

---

## 11. Backend module layout

```
backend/
  main.py                # FastAPI app, NDJSON streaming, DB wiring
  upload.py              # Zip-upload helpers: validate_zip, extract_zip_safely, rewrite_path (see §18)
  scanner.py             # DirectoryScanner: size gate → fan-out → classifier
  classifier.py          # Tier enum + classify(); 5-line policy lives here
  evidence.py            # Evidence + EvidenceKind dataclasses
  models.py              # Pydantic models (ThreatResult, ScanSummary, …)
  db.py                  # SQLite helpers
  constants.py           # SIZE_LIMIT_BYTES default; no THREAT_LEVELS list anymore
  sigdb/
    __init__.py
    database.py          # SignatureDB (Bloom + HashMap)
    patterns.py          # PatternDB (Aho-Corasick)
    yara_rules.py        # YaraRules
    tlsh_ref.py          # TLSHRef
    builder.py           # build_signature_db()
  detectors/             # NEW — thin wrappers turning each engine's output into Evidence
    __init__.py
    signature_db.py
    pattern_db.py
    yara.py
    tlsh.py
    entropy.py
    pe_anomaly.py
  analyzers/
    heuristics2.py       # shannon_entropy(), pe_anomalies()  (engines, no Evidence)
  scripts/
    fetch_malwarebazaar.py
    fetch_clamav.py
    fetch_clamav_ndb.py
    fetch_yara_forge.py
    build_sigdb.py
  tests/
    fixtures/...
    test_classifier.py   # table-driven tests of the classifier policy
    test_detectors.py    # one test class per detector wrapper
    test_scanner.py
    test_signature_db.py
    test_pattern_db.py
    test_yara_rules.py
    test_tlsh_ref.py
    test_heuristics2.py
    test_db_migration.py
    test_api.py
    test_upload.py       # validate_zip / extract_zip_safely / rewrite_path + the /scan/upload handler
    test_ndb_parser.py
    test_sigdb_parsers.py
```

**Removed:** `heuristics.py` (L1/L2 — folded into the size gate or dropped).

---

## 12. Error handling

| Scenario | Handling |
|----------|----------|
| Invalid directory path | HTTP 400 with error message |
| Zip upload — not a valid zip (`BadZipFile`) | NDJSON `error` event: `"File is not a valid zip archive"` (see §18) |
| Zip upload — exceeds 100 MB / contains traversal entry / zip-bomb cap | NDJSON `error` event with the matching user-safe message (see §18) |
| Zip upload — symlink entry | Silently skipped during extraction; scan continues on the rest |
| Permission denied on file | Log warning, skip file (no row written), continue scan |
| File disappears mid-scan | Log warning, skip file, continue scan |
| File > size limit | Emit `tier="clean"` row, continue scan |
| `pefile` parse error on MZ file | `pe_anomaly` returns `[]`; no evidence emitted |
| `tlsh.hash()` returns empty | `tlsh` detector returns `[]` |
| YARA rule compilation error | Log warning, `yara` detector disabled for this scan |
| SignatureDB missing | Treat all four indexes as empty; detectors fire no evidence; classifier reports every file as `clean`. Operator is expected to run `./reproduce/build_sigdb.sh` to fetch from public sources |

Detectors **never raise** on malformed input. Errors degrade gracefully into "no evidence."

---

## 13. Testing strategy

- **Classifier tests** (`test_classifier.py`) — table-driven, one row per case in the policy truth-table. The single most important test file in the project.
- **Detector tests** (`test_detectors.py`) — each wrapper tested against a fixture file (clean / matching / malformed). Asserts the `Evidence` shape, not engine internals.
- **Engine tests** (existing `test_signature_db.py`, `test_pattern_db.py`, etc.) — unchanged; verify the underlying engines.
- **Integration / E2E** — scanner run against `tests/fixtures/` and `demo/`.
- **DB migration test** — verifies idempotent schema upgrade against legacy column sets.

Run:
```bash
cd backend
uv run pytest tests/ -v
```

---

## 14. Demo

There are two demo fixtures, both produced from public data alone — no signature, hash, or rule literal is checked into the repo.

### 14.1 The minimal EICAR fixture: `demo/eicar.txt`

The canonical 68-byte EICAR test string. SHA256: `275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f`; MD5: `44d88612fea8a8f36de82e1278abb02f` (both shown here for the reader — neither is stored anywhere in the code). EICAR is detected entirely from external feeds:

- **ClamAV `main.hdb`** ships the line `44d88612fea8a8f36de82e1278abb02f:68:Eicar-Test-Signature`. Because `main.hdb` is MD5-only, the entry lands in `SignatureDB.md5_only_entries` / `md5_index` (persisted as `md5_only.json` — see §8). At scan time, `signature_db` computes both SHA256 and MD5; SHA256 misses (MalwareBazaar doesn't carry EICAR), then the MD5 fallback (`SignatureDB.lookup_md5`) hits and emits **IDENTITY** evidence.
- **YARA-Forge Core** ships at least one EICAR rule (e.g. `TRELLIX_ARC_Malw_Eicar`), so `yara` emits **CONTENT** evidence.

Two evidence records, one of them `IDENTITY`, so EICAR reaches `tier="high"` via the IDENTITY short-circuit (and would also reach it via the `len ≥ 2` branch independently).

The point this minimal demo makes: **a scanner that hardcodes nothing about EICAR can still identify it via IDENTITY (exact-hash) evidence**, by routing ClamAV's MD5-only feed through the dedicated `md5_index` path.

### 14.2 The multi-tier complex fixture: `demo/eicar-complex.zip`

The brief asks for "a mock virus hidden in a complex folder structure". `demo/eicar-complex.zip` is a 42 KB upload fixture that exercises every tier the scanner can assign at practical sizes, every signature detector that has a public hit on EICAR, and the heuristic-only path that catches encrypted/random content no signature ever could. The generator is `demo/build_complex_zip.py` (re-run any time).

Layout after the upload handler validates the outer zip and runs `extract_nested_zips()` on the extracted directory (see §18):

```
zip://eicar-complex.zip
├── 00-readme.txt                                              → tier=clean
├── 10-known-bad/eicar.txt                                     → tier=high
├── 20-nested/outer.zip/deeper.zip/eicar-buried.txt            → tier=high
├── 20-nested/outer.zip/locked.zip                             → tier=suspicious
└── 30-encrypted/payload.aes                                   → tier=suspicious
```

The recursive unpacker replaces each `.zip` file with a directory of the same name, so the scanner's existing `os.walk()` descends into nested archives transparently and the path display reads naturally as `<outer>/<inner>/<entry>`. The `locked.zip` (ZipCrypto, password `infected`) cannot be decrypted, so the unpacker leaves it in place and the scanner sees the encrypted bytes directly.

| Path | Tier | Evidence | What it proves |
|---|---|---|---|
| `00-readme.txt` | `clean` | (none) | No false positives on plain prose. |
| `10-known-bad/eicar.txt` | `high` | `signature_db` IDENTITY + `yara` CONTENT | The minimal EICAR path of §14.1, now at the top of a multi-row scan. |
| `outer.zip/deeper.zip/eicar-buried.txt` | `high` | `signature_db` IDENTITY + `yara` CONTENT | The recursive unpacker descends two levels of nesting and still surfaces signature hits with the natural display path. |
| `outer.zip/locked.zip` | `suspicious` | `entropy` ANOMALY | Graceful degradation: when the unpacker can't decrypt a nested archive, the scanner reads the ciphertext bytes and the entropy heuristic catches it. No signature detector could ever match here. |
| `30-encrypted/payload.aes` | `suspicious` | `entropy` ANOMALY | The heuristic is what flags encrypted/packed payloads — by construction, signature lookup is structurally blind to random bytes. |

The `clean` count is 1, `suspicious` is 2, `high` is 2. The `skipped` tier requires a file larger than the 256 MB size gate and is intentionally not exercised by this fixture (it would balloon the on-disk size).

### 14.3 What each fixture is for

- `demo/eicar.txt` (and the surrounding `demo/` directory) is the **`POST /scan` path** demo — used by `reproduce/scan_demo.sh` and `reproduce/verify_db.sh` to assert end-to-end correctness in CI-style runs.
- `demo/eicar-complex.zip` is the **`POST /scan/upload` path** demo — used to walk through the upload tab in the UI, exercise the nested-zip unpacker, and exhibit heuristic robustness on encrypted content.

---

## 15. Reproducibility

```bash
./reproduce/clean_db.sh        # wipe backend/sentinel.db, recreate schema
./reproduce/build_sigdb.sh     # rebuild data/sigdb/  (--full = MB + ClamAV + YARA-Forge)
./reproduce/run_backend.sh     # start FastAPI on :8000
./reproduce/scan_demo.sh       # POST /scan on demo/ and pretty-print response
./reproduce/verify_db.sh       # assert post-demo state: 1 high-tier EICAR record
```

`verify_db.sh` delegates to `reproduce/verify_db.py`, which strictly requires `tier='high'` for the EICAR demo row and validates the `evidence_json` shape.

---

## 16. Implementation status & open work

**Refactor complete.** Plan 6 (`docs/superpowers/plans/2026-05-27-evidence-classifier-refactor.md`) landed on 2026-05-27. The legacy 6-layer / 6-tier system is gone:

- `evidence.py`, `classifier.py`, and `detectors/` all exist with the shapes described in §5–§6.
- `scanner.py` is the size-gate → fan-out → classifier orchestration described in §2/§4.
- `db.py` exposes only the new schema (`threats(tier, evidence_json, skipped_reason)`, `scan_summaries(high_count, suspicious_count, clean_count)`); `heuristics.py` and all `_count`/`_layer`/`hash_*`/`detection_*` legacy columns are removed.
- `reproduce/verify_db.sh` strictly asserts `tier='high'` for the EICAR demo and checks the `evidence_json` shape.
- Full pytest suite: 102 passing.

**Remaining open work (in scope for a follow-up, not Plan 6):**

| Area | Status |
|------|--------|
| Tier escalation on high-severity YARA hits | YARA rule meta (including `severity`/`score`) now propagates through `evidence[*].payload`, but the classifier still treats every `CONTENT` record uniformly. A future revision could short-circuit `tier="high"` when `payload.severity` exceeds a configured threshold. |
| Multi-file detector parallelism | Detectors still run sequentially per file. Correctness work is done; perf work could parallelise the per-file fan-out across CPU cores. |

**Closed since this design landed:**

- **Recursive nested-zip unpacking + multi-tier demo fixture.** `backend/upload.py` now exposes `extract_nested_zips()`, called immediately after the outer extraction in `/scan/upload` (commit on 2026-05-31). Each nested `.zip` is validated through `validate_zip()` and replaced in place by a directory of the same name, recursively to `MAX_NESTED_DEPTH = 8`, sharing the 1 GB uncompressed budget across the whole tree. Malformed / password-locked / un-extractable nested zips are left as-is so the scanner can fall back to byte-level heuristics. The new demo fixture `demo/eicar-complex.zip` (built by `demo/build_complex_zip.py`) exercises all of this end-to-end: top-level EICAR, 2-deep nested EICAR, password-locked nested zip caught by entropy, raw high-entropy payload, plus a clean prose file — one row per tier per mechanism. See §14.2 and §18.
- **Zip upload scan (`POST /scan/upload`).** Implemented per spec (`docs/superpowers/specs/2026-05-26-zip-upload-scan-design.md`) — `backend/upload.py` carries the three helpers (`validate_zip`, `extract_zip_safely`, `rewrite_path`) with the documented zip-bomb and traversal guards; `backend/main.py` adds the `/scan/upload` handler using the same NDJSON event protocol as `/scan`; `frontend/components/ZipUploadForm.tsx` provides the upload tab; `scans.directory_path` uses the `zip://` prefix convention; full `backend/tests/test_upload.py` coverage. See §18.
- **`skipped` tier split.** Size-gated files now classify as `tier="skipped"` rather than `tier="clean"` with a `skipped_reason` flag (commit `1a1dcb5`, 2026-05-28). `Tier` enum, classifier, SQLite schema (`scan_summaries.skipped_count`), NDJSON `summary` payload, and the frontend palette all carry the dedicated tier. The `clean` tier is now reserved for files that were fully scanned with no detector evidence. `init_db()` migrates older rows in place.
- **ClamAV `main.hdb` MD5 lookup.** `SignatureDB` has a unified `md5_index` populated from two sources: (a) the `md5` field of SHA256-keyed entries in `hashes.json` (MalwareBazaar etc.), and (b) a dedicated MD5-keyed dict `md5_only_entries` for feeds that publish no SHA256 column — chiefly ClamAV `main.hdb` — persisted as `md5_only.json` (see §8). At scan time, `signature_db` computes both SHA256 and MD5 in one pass; the SHA256 lookup runs first (Bloom-gated), and on miss the MD5 fallback (`SignatureDB.lookup_md5`) runs. Evidence payload carries both digests plus `matched_via` so the lookup path is auditable. This is what gives the EICAR demo its IDENTITY hit (§14): EICAR's MD5 sits in `md5_only.json` from ClamAV `main.hdb`.
- **YARA payload enrichment.** Each YARA match's full `meta` dict (typically ~17 keys for YARA-Forge rules: `severity`, `score`, `description`, `malware_family`, `reference`, …) is now carried in `evidence[*].payload.meta`. `severity` is also hoisted to a top-level convenience field. The classifier is unchanged.
- **Frontend UI migration.** `frontend/types/index.ts`, `lib/streamParser.ts`, and the components (`FilterBar`, `ResultsTable`, `StatsSummary`, `ScanHistory`, `ScanResultPage`, `ZipUploadForm`) all render the new `tier` + `evidence[]` shape. Filter dropdowns use the four tiers (`high` / `suspicious` / `clean` / `skipped`); the results table shows evidence reasons joined by `·` plus per-detector badge chips. End-to-end verified in dev server against the EICAR demo scan and against a mixed-EICAR zip upload.

---

## 17. Implementation history

| Plan | Focus | Key additions |
|------|-------|---------------|
| Plan 1 | SignatureDB (L3 — legacy) | `rbloom` Bloom+HashMap, MalwareBazaar CSV, ClamAV `.hdb` parsing, legacy `detection_layer` field |
| Plan 2 | PatternDB (L4 — legacy) | `pyahocorasick` Aho-Corasick over `.ndb`, `detection_offset`, multi-page scan history UI |
| Plan 3 | YARA rules (L5 — legacy) | `yara-python`, YARA-Forge fetch, `yara_rule_tags`, WebSocket progress |
| Plan 4 | L6 heuristics (legacy) | `python-tlsh`, `pefile`, TLSHRef, entropy, PE anomalies, `suspicious` tier, `heuristic_signals`, `tlsh_distance` |
| Plan 5 | Reproducibility | `reproduce/` runbook (clean / build / run / scan / verify) |
| **Plan 6** | **Evidence-classifier refactor (this design)** | Detector fan-out, `Evidence`/`EvidenceKind`, single `classify()` function, 3-tier (`high`/`suspicious`/`clean`) system, schema migration, magic-byte detector removed |

---

## 18. Zip upload scan

Users can upload a `.zip` archive instead of pointing at a server-side directory. The archive is validated, extracted into a private temp dir, scanned with the existing `DirectoryScanner`, and the temp dir + temp zip are removed before the stream closes. File paths in `threat` events are rewritten so the user sees `<filename>.zip/<entry>` rather than the throwaway temp path.

Full design — UI, endpoint contract, safety guards, error table, test plan — lives in:

`docs/superpowers/specs/2026-05-26-zip-upload-scan-design.md`

This section summarises only the design-level facts that touch the rest of the system, so the doc stays the single source of truth without duplicating the spec. Implementation has landed; see §16's "Closed" list.

### 18.1 Decisions that affect this doc

| Topic | Decision |
|---|---|
| Endpoint | New `POST /scan/upload` (multipart). `POST /scan` (JSON path) is **untouched**. |
| Stream protocol | **Identical** to `POST /scan` — same `start` / `progress` / `threat` / `complete` / `error` events. Frontend stream-parsing stays in one place. |
| Persistence | `scans.directory_path` stores `zip://<original_filename>`. No schema change. |
| History rendering | Frontend recognises the `zip://` prefix and renders the bare filename plus a small **ZIP** badge. |
| Safety guards | 100 MB upload cap; reject path-traversal entries; reject zip-bomb (uncompressed > 1 GB or > 10× compressed); skip symlink entries. The 1 GB uncompressed cap is shared as a cumulative budget across nested levels (see "Nested zips" below). |
| Nested zips | After the outer extraction, `extract_nested_zips()` walks the tree and replaces each `.zip` file with a directory of the same name containing its contents — recursively, up to `MAX_NESTED_DEPTH = 8`. Each nested archive is independently validated through `validate_zip()` (same bomb/traversal guards), and a malformed, password-protected, or unreadable nested archive is silently left in place so the scanner can still treat it as opaque bytes (the entropy heuristic catches encrypted payloads — see §14.2). The display path is naturally `<outer>/<inner>/<entry>` with no extra rewriting. |
| Cleanup | Temp dir + temp zip are deleted in a `finally` block, even on error. Nothing kept on disk after a scan completes. |
| Out of scope (v1) | Non-zip archives (`.tar`, `.7z`), native folder upload via `webkitdirectory`, re-scanning a previously uploaded archive. |

### 18.2 New module

`backend/upload.py` — four pure helpers consumed by the new handler in `main.py`:

- `validate_zip(zip_path) -> list[zipfile.ZipInfo]` — opens the zip, applies the safety guards, returns the entries safe to extract (symlinks filtered out). Raises `ZipValidationError` with a user-safe message on rejection.
- `extract_zip_safely(zip_path, dest_dir, entries)` — extracts only the supplied entries, re-resolving each output path with `os.path.realpath` and asserting it stays under `dest_dir` before writing.
- `extract_nested_zips(root_dir, max_depth=8, remaining_budget=MAX_UNCOMPRESSED_BYTES)` — walks `root_dir`, replaces each `.zip` file with a directory of the same name containing its contents (validated through `validate_zip` + extracted through `extract_zip_safely`), and recurses. Cumulative uncompressed-size budget is shared across the whole tree. Malformed / encrypted / un-extractable nested zips are silently left in place — they then reach the scanner as opaque bytes, which is exactly what the entropy heuristic is for (see §14.2).
- `rewrite_path(file_path, extraction_dir, display_name)` — `extraction_dir`-prefix → `display_name`-prefix rewriter used by the threat callback, the `progress.current_file` field, and the final `complete.threats` list. Nested-zip handling needs no special case: because each nested `.zip` is replaced *in place* by a same-named directory, the natural relative path through the rewriter already reads `<outer>/<inner>/<entry>`.

The FastAPI handler, SQLite row creation, `loop.run_in_executor` plumbing, and the NDJSON `event_generator` live in `main.py`, mirroring the existing `/scan` handler.

### 18.3 Frontend touch points

| File | Change |
|---|---|
| `frontend/components/ScanForm.tsx` | Wrap current contents in shadcn `<Tabs>`: **Directory path** (existing UI) and **Upload zip** (new). |
| `frontend/components/ZipUploadForm.tsx` | New — drop-zone + size-validated `<input type="file">` + Start Scan button + upload-progress bar. Uses `XMLHttpRequest` (not `fetch`) so `xhr.upload.onprogress` can drive the bar; reuses the shared NDJSON parser by feeding new `responseText` bytes through `lib/streamParser.ts`. |
| `frontend/components/ScanHistory.tsx` | If `directory_path.startsWith("zip://")` → render the bare filename plus a **ZIP** badge; otherwise unchanged. |
| `frontend/lib/streamParser.ts` | Extract the per-line parse/dispatch core if needed so both `fetch` and XHR paths share it. |

### 18.4 Why this fits the existing architecture

- The scanner doesn't change. Extraction produces an ordinary directory on disk; `DirectoryScanner` is unaware that the directory was synthesised from a zip — or, with the nested-zip pass, that nested archives existed at all. The unpacker replaces each nested `.zip` *file* with a same-named *directory*, so `os.walk()` keeps working unmodified.
- The classifier doesn't change. Evidence shapes are identical.
- The DB schema doesn't change. The `zip://` storage convention rides on the existing `directory_path TEXT` column.
- The stream protocol doesn't change. Identical NDJSON events; identical consumer code.
- All zip-specific logic — outer validation, safe extraction, recursive nested unpacking, and path display — lives in **one file** (`backend/upload.py`) and **one new component** (`frontend/components/ZipUploadForm.tsx`).

---

*This document supersedes the design.md dated 2026-05-28 (post-zip-upload, post-`skipped`-tier snapshot, pre-nested-zip), which in turn superseded the 2026-05-27 post-Plan-6 snapshot, the post-Plan-4 snapshot, and the original dated 2026-04-21.*
