# Sentinel Signature DB Foundation + Layer 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hand-written 5-entry `signatures.json` with a real Bloom-filter→HashMap signature database built reproducibly from MalwareBazaar + ClamAV. Wire it into the scanner's SHA256 layer so the EICAR demo plus millions of real malware hashes detect end-to-end.

**Architecture:** New `backend/sigdb/` package exposing a `SignatureDB` class — a Bloom filter pre-filter (fast "definitely not known") in front of a `dict` authoritative lookup (`sha256 → {name, md5, source}`). Persisted as two files: `hashes.json` (the map) + `hashes.bloom` (binary Bloom). Reproducible CLI scripts under `backend/scripts/` fetch sources, parse them, and build the persisted DB. Scanner's existing SHA256 layer swaps to the new `SignatureDB.lookup()`. SQLite gains `detection_layer` and `hash_md5` columns so we can record which layer fired.

This is Plan 1 of a multi-plan rewrite. Plans 2–4 (Aho-Corasick on `.ndb`, YARA, TLSH+entropy+PE) build on top and are out of scope here.

**Tech Stack:** Python 3.11+, `rbloom` (Rust-backed Bloom filter), `requests` (HTTP), pytest, ClamAV CLI (`freshclam` + `sigtool`, external binary), MalwareBazaar bulk CSV API, FastAPI/Pydantic (existing), `uv` (existing).

**Scope (in):**
- New `sigdb` package + persistence
- Reproducible fetch & build scripts for MalwareBazaar + ClamAV `main.hdb`
- Scanner L3 swapped to use `SignatureDB`
- SQLite schema additions (`detection_layer`, `hash_md5`) via idempotent migration
- Streaming event carries `detection_layer`
- README documents the one-time data setup

**Scope (out, deferred to later plans):**
- Layers 2/3/4 algorithm changes (Aho-Corasick, YARA, TLSH)
- Threat tier renaming (`SUSPICIOUS` etc.)
- Frontend changes to display `detection_layer`
- ClamAV `.ndb` (hex patterns) — separate plan
- YARA-Forge ZIP — separate plan

**Safety invariant (non-negotiable, from spec):** Sentinel only downloads *hashes and signatures*, never live malware. The fetch scripts MUST never download executables. The only malware-shaped artifact in the repo stays the EICAR test file.

---

## File Structure

**Create:**
- `backend/sigdb/__init__.py` — exports `SignatureDB`
- `backend/sigdb/database.py` — `SignatureDB` class (Bloom + dict, save/load/lookup)
- `backend/sigdb/builder.py` — `build_signature_db()` orchestration (combines sources)
- `backend/scripts/__init__.py`
- `backend/scripts/fetch_malwarebazaar.py` — CLI: downloads MB CSV → `data/raw/malwarebazaar.csv`
- `backend/scripts/fetch_clamav.py` — CLI: invokes `sigtool` to extract `main.hdb` → `data/raw/main.hdb`
- `backend/scripts/build_sigdb.py` — CLI: parses raw sources, builds persisted SignatureDB
- `backend/tests/test_signature_db.py` — unit tests for `SignatureDB`
- `backend/tests/test_sigdb_parsers.py` — unit tests for the parsers
- `backend/tests/fixtures/sample_mb.csv` — 5-row MalwareBazaar fixture
- `backend/tests/fixtures/sample.hdb` — 5-row ClamAV `.hdb` fixture
- `backend/data/.gitkeep` — ensures `data/` exists; rest of folder is gitignored

**Modify:**
- `backend/pyproject.toml` — add `rbloom`, `requests`
- `backend/scanner.py` — swap L3 signature lookup to use `SignatureDB`; emit `detection_layer`
- `backend/db.py` — `init_db()` runs idempotent ALTER TABLE; `add_threat()` accepts `detection_layer` + `hash_md5`
- `backend/models.py` — `ThreatResult` and stream events gain `detection_layer: Optional[str]`
- `backend/main.py` — pass `detection_layer` through to DB and stream
- `backend/tests/test_scanner.py` — replace fixture-based `SignatureDatabase` usage with `SignatureDB`
- `backend/tests/test_api.py` — assert `detection_layer` in streamed threat events
- `.gitignore` — add `backend/data/raw/`, `backend/data/sigdb/`
- `README.md` — add "Building the signature database" section with reproducible commands

---

## Design Notes (read before starting)

### Bloom filter sizing
For 1M expected hashes with 1% false-positive rate, an rbloom filter needs roughly **9.6 bits/key = ~1.2 MB** RAM. We pick `expected_items=2_000_000, fp_rate=0.01` to leave headroom; resulting on-disk `.bloom` ≈ 2.4 MB. Document this in the SignatureDB docstring.

### Persistence layout
- `data/sigdb/hashes.json` — `{"sha256_hex": {"name": "Trojan.Generic.X", "md5": "abc...", "source": "malwarebazaar"}}`
- `data/sigdb/hashes.bloom` — `rbloom.Bloom` binary save format

JSON keeps the lookup table human-inspectable and grep-able (spec calls out "persisted as JSON"). The Bloom filter is binary because rbloom doesn't have a text format and JSON-encoding a bit-array is pointless.

### EICAR backward compatibility
The build script ALWAYS seeds:
1. All entries currently in `backend/signatures.json` (so existing tests don't break)
2. The canonical EICAR SHA256 `275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f`

Then MalwareBazaar/ClamAV hashes layer on top.

### Where SignatureDB plugs into scanner.py
Current scanner has layers (in code order): L1 size-anomaly, L2 magic-bytes, L3 SHA256 against `SignatureDatabase`, L4 hex pattern. We're only changing L3's backing store. The hex-pattern fallback (L4) keeps reading from `signatures.json` until Plan 2 replaces it with Aho-Corasick. This keeps the diff small.

The `detection_layer` field maps:
- size-anomaly → `"L1"`
- magic-bytes → `"L2"`
- SignatureDB (sha256 match) → `"L3"`
- hex pattern → `"L4"`

(Note: this layer numbering mirrors the *spec's* logical priority — the spec puts SHA256 at L1 and hex patterns at L2. We keep the numbers stable in code for now; Plan 2's Aho-Corasick rewrite is when the L2/L3 ordering will swap to match the spec.)

### Migration safety
`init_db()` runs `PRAGMA table_info(threats)`; if `detection_layer` is missing, runs `ALTER TABLE threats ADD COLUMN detection_layer TEXT`. Same for `hash_md5`. Old rows simply have NULL. No destructive operations.

### External binary dependency (ClamAV)
`fetch_clamav.py` shells out to `freshclam` and `sigtool`. These come from the `clamav` package (`apt install clamav clamav-freshclam`). The script checks `shutil.which("sigtool")` and exits with a clear install instruction if missing. CI/tests don't need ClamAV — we use a small `.hdb` fixture committed to `tests/fixtures/`.

### MalwareBazaar auth
The MB bulk CSV export requires an Auth-Key from `auth.abuse.ch`. The fetch script reads it from `$MB_AUTH_KEY`. Without it, the script prints registration instructions and exits non-zero. Tests don't hit the network — they use a `sample_mb.csv` fixture.

---

## Tasks

### Task 0: Create feature branch & verify clean state

**Files:**
- Modify: git branch state

- [ ] **Step 1: Verify we're on main with a clean tree (or known-tracked changes)**

Run: `git status`
Expected: clean tree, or only the existing untracked files listed in the conversation's git status.

- [ ] **Step 2: Create and switch to a feature branch**

Run: `git checkout -b feat/signature-db-foundation`
Expected: `Switched to a new branch 'feat/signature-db-foundation'`

- [ ] **Step 3: Confirm branch**

Run: `git branch --show-current`
Expected: `feat/signature-db-foundation`

---

### Task 1: Add Python dependencies

**Files:**
- Modify: `backend/pyproject.toml`

- [ ] **Step 1: Add `rbloom` and `requests` to dependencies**

Edit `backend/pyproject.toml`. Inside the `dependencies = [...]` list, add two entries so it reads:

```toml
[project]
name = "sentinel-scanner"
version = "0.1.0"
description = "Signature-based virus scanner"
requires-python = ">=3.11"
dependencies = [
    "fastapi==0.104.1",
    "uvicorn==0.24.0",
    "pydantic==2.5.0",
    "pytest==7.4.3",
    "httpx==0.25.2",
    "aiosqlite==0.20.0",
    "rbloom>=1.5.2",
    "requests>=2.31.0",
]
```

- [ ] **Step 2: Sync dependencies**

Run: `cd backend && uv sync`
Expected: rbloom + requests resolved and installed; no errors.

- [ ] **Step 3: Verify imports work**

Run: `cd backend && uv run python -c "import rbloom, requests; print(rbloom.__name__, requests.__version__)"`
Expected: `rbloom 2.x.x` (rbloom prints version differently; the import line succeeding is what matters)

- [ ] **Step 4: Commit**

```bash
git add backend/pyproject.toml backend/uv.lock
git commit -m "build(backend): add rbloom and requests for signature DB"
```

---

### Task 2: Update `.gitignore` and create `backend/data/` placeholder

**Files:**
- Modify: `.gitignore`
- Create: `backend/data/.gitkeep`
- Create: `backend/data/raw/.gitkeep` — but won't be committed (raw/ is gitignored). Use README marker file instead in `data/`.

- [ ] **Step 1: Add data directories to `.gitignore`**

Append to the **end** of `/home/stanley/sentinel-scanner/.gitignore`:

```
# Sentinel signature DB build artifacts (large, regeneratable)
backend/data/raw/
backend/data/sigdb/
```

- [ ] **Step 2: Create the `data/` placeholder**

Create file `backend/data/.gitkeep` (empty file). This ensures the directory exists in the repo.

```bash
mkdir -p backend/data
touch backend/data/.gitkeep
```

- [ ] **Step 3: Verify gitignore works**

Run: `mkdir -p backend/data/raw && touch backend/data/raw/dummy.csv && git status backend/data/`
Expected: `backend/data/raw/dummy.csv` does NOT appear; only `.gitkeep` is tracked.

- [ ] **Step 4: Clean up the dummy and commit**

```bash
rm backend/data/raw/dummy.csv
git add .gitignore backend/data/.gitkeep
git commit -m "chore: gitignore signature DB build artifacts"
```

---

### Task 3: Write failing test for `SignatureDB` core behavior

**Files:**
- Create: `backend/tests/test_signature_db.py`

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_signature_db.py` with:

```python
import os
import tempfile
import pytest

from sigdb.database import SignatureDB


SAMPLE_ENTRIES = [
    {
        "sha256": "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f",
        "name": "EICAR Test File",
        "md5": "44d88612fea8a8f36de82e1278abb02f",
        "source": "seed",
    },
    {
        "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "name": "Test.Worm.A",
        "md5": "11111111111111111111111111111111",
        "source": "malwarebazaar",
    },
    {
        "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "name": "Test.Trojan.B",
        "md5": "22222222222222222222222222222222",
        "source": "clamav",
    },
]


def test_build_from_entries_and_lookup_known_hash():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    hit = db.lookup("275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f")
    assert hit is not None
    assert hit["name"] == "EICAR Test File"
    assert hit["source"] == "seed"


def test_lookup_unknown_hash_returns_none():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    assert db.lookup("0" * 64) is None


def test_contains_uses_bloom_filter_fast_path():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    # Bloom must say yes for known hashes (no false negatives)
    for entry in SAMPLE_ENTRIES:
        assert db.contains(entry["sha256"]) is True
    # Bloom may give occasional false positives, but a clearly random hash
    # should almost certainly be rejected by the bloom filter.
    assert db.contains("f" * 64) is False


def test_save_and_load_roundtrip(tmp_path):
    db = SignatureDB.build(SAMPLE_ENTRIES)
    out_dir = tmp_path / "sigdb"
    out_dir.mkdir()
    db.save(out_dir)

    # Files must exist after save
    assert (out_dir / "hashes.json").is_file()
    assert (out_dir / "hashes.bloom").is_file()

    # Reload and re-check
    db2 = SignatureDB.load(out_dir)
    hit = db2.lookup("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    assert hit is not None
    assert hit["name"] == "Test.Worm.A"
    assert db2.contains("0" * 64) is False


def test_size_property_reports_entry_count():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    assert db.size == 3
```

- [ ] **Step 2: Run the test to confirm it fails for the right reason**

Run: `cd backend && uv run pytest tests/test_signature_db.py -v`
Expected: All tests fail with `ModuleNotFoundError: No module named 'sigdb'` (or `ImportError`). That's the correct failure — the module doesn't exist yet.

- [ ] **Step 3: Commit the failing test**

```bash
git add backend/tests/test_signature_db.py
git commit -m "test(sigdb): add failing tests for SignatureDB build/lookup/persist"
```

---

### Task 4: Implement `SignatureDB`

**Files:**
- Create: `backend/sigdb/__init__.py`
- Create: `backend/sigdb/database.py`

- [ ] **Step 1: Create package `__init__.py`**

Create `backend/sigdb/__init__.py`:

```python
from sigdb.database import SignatureDB

__all__ = ["SignatureDB"]
```

- [ ] **Step 2: Implement `SignatureDB` class**

Create `backend/sigdb/database.py`:

```python
"""
Signature database for Sentinel scanner Layer 1 (exact hash matching).

Combines a Bloom filter (fast "definitely not known" pre-filter) with a
hash map (authoritative lookup). On a typical filesystem >99% of files
are clean, so the Bloom filter rejects them in O(k) without touching the
dict, keeping the lookup path CPU-cache-resident.

Persistence layout (under one output directory):
    hashes.json    — {sha256_hex: {"name", "md5", "source"}}
    hashes.bloom   — rbloom binary save format

Safety: this module never handles malware bytes — only their hashes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Dict, Any

from rbloom import Bloom

# Sized to comfortably hold 1M MalwareBazaar + a few hundred K ClamAV hashes
# at 1% false-positive rate (~2.4 MB on disk).
_BLOOM_CAPACITY = 2_000_000
_BLOOM_FP_RATE = 0.01


@dataclass
class SignatureDB:
    """A persisted Bloom + hash map of malware SHA256 signatures."""

    bloom: Bloom
    entries: Dict[str, Dict[str, Any]]

    # --- Construction --------------------------------------------------------

    @classmethod
    def build(cls, entries: Iterable[Dict[str, Any]]) -> "SignatureDB":
        """
        Build an in-memory SignatureDB from an iterable of entries.

        Each entry must have at least a "sha256" key. Optional keys:
        "name", "md5", "source".
        """
        bloom = Bloom(_BLOOM_CAPACITY, _BLOOM_FP_RATE)
        table: Dict[str, Dict[str, Any]] = {}
        for entry in entries:
            sha = entry["sha256"].lower()
            bloom.add(sha)
            table[sha] = {
                "name": entry.get("name", "Unknown"),
                "md5": entry.get("md5"),
                "source": entry.get("source", "unknown"),
            }
        return cls(bloom=bloom, entries=table)

    # --- Query ---------------------------------------------------------------

    def contains(self, sha256: str) -> bool:
        """Bloom-filter probe. False = definitely not present. True = maybe."""
        return sha256.lower() in self.bloom

    def lookup(self, sha256: str) -> Optional[Dict[str, Any]]:
        """
        Two-stage lookup: Bloom first, then authoritative dict.
        Returns the entry dict on match, or None.
        """
        key = sha256.lower()
        if key not in self.bloom:
            return None
        return self.entries.get(key)

    @property
    def size(self) -> int:
        return len(self.entries)

    # --- Persistence ---------------------------------------------------------

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "hashes.json").write_text(json.dumps(self.entries, indent=2))
        self.bloom.save(str(out_dir / "hashes.bloom"))

    @classmethod
    def load(cls, in_dir: Path) -> "SignatureDB":
        in_dir = Path(in_dir)
        entries = json.loads((in_dir / "hashes.json").read_text())
        bloom = Bloom.load(str(in_dir / "hashes.bloom"))
        return cls(bloom=bloom, entries=entries)
```

- [ ] **Step 3: Run the tests**

Run: `cd backend && uv run pytest tests/test_signature_db.py -v`
Expected: all five tests pass.

- [ ] **Step 4: Commit**

```bash
git add backend/sigdb/
git commit -m "feat(sigdb): implement SignatureDB with Bloom+HashMap persistence"
```

---

### Task 5: Write failing tests for source parsers

**Files:**
- Create: `backend/tests/fixtures/sample_mb.csv`
- Create: `backend/tests/fixtures/sample.hdb`
- Create: `backend/tests/test_sigdb_parsers.py`

- [ ] **Step 1: Create the MalwareBazaar CSV fixture**

Create `backend/tests/fixtures/sample_mb.csv` with the following exact content. This mirrors the real bulk export header layout (commented header lines + comma-separated quoted fields). Field order matches MalwareBazaar's documented full-export columns; we only consume `sha256_hash`, `md5_hash`, `signature`.

```csv
# MalwareBazaar Database Export sample (test fixture)
# "first_seen_utc","sha256_hash","md5_hash","sha1_hash","reporter","file_name","file_type_guess","mime_type","signature","clamav_signature","vtpercent","imphash","ssdeep","tlsh"
"2024-01-01 12:00:00","aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","11111111111111111111111111111111","sha1xxx","tester","sample.bin","application/x-dosexec","application/x-dosexec","Test.Worm.A","","","","",""
"2024-01-02 12:00:00","bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","22222222222222222222222222222222","sha1yyy","tester","sample2.bin","application/x-dosexec","application/x-dosexec","Test.Trojan.B","","","","",""
"2024-01-03 12:00:00","cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","33333333333333333333333333333333","sha1zzz","tester","sample3.bin","application/x-dosexec","application/x-dosexec","","","","","",""
```

(Note the third row has an empty `signature` — the parser should still record the hash, naming it `"unknown"`.)

- [ ] **Step 2: Create the ClamAV `.hdb` fixture**

ClamAV `.hdb` format is `md5:filesize:malwarename:functionality-level`. Create `backend/tests/fixtures/sample.hdb`:

```
44d88612fea8a8f36de82e1278abb02f:68:EICAR_Test_File:73
deadbeefdeadbeefdeadbeefdeadbeef:1024:Trojan.ClamAV.Demo:73
cafebabecafebabecafebabecafebabe:2048:Worm.ClamAV.Demo:73
```

ClamAV `.hdb` files use **MD5** (not SHA256). The parser must record `md5` and leave `sha256` blank — those rows go into the SignatureDB only if SHA256 is known. Our seeding strategy: ClamAV-sourced rows are kept as **MD5-only candidates** in a *secondary* table for later cross-reference, but for Plan 1 we ONLY load entries that have a SHA256. So the parser returns rows with `sha256=None`, and the build step filters them out. This is documented behavior — Plan 4 (or a future enhancement) can wire MD5 lookups into the scanner.

- [ ] **Step 3: Write the failing parser tests**

Create `backend/tests/test_sigdb_parsers.py`:

```python
from pathlib import Path

from scripts.fetch_malwarebazaar import parse_malwarebazaar_csv
from scripts.fetch_clamav import parse_clamav_hdb


FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_malwarebazaar_csv_extracts_hashes_and_names():
    entries = list(parse_malwarebazaar_csv(FIXTURES / "sample_mb.csv"))
    assert len(entries) == 3
    first = entries[0]
    assert first["sha256"] == "a" * 64
    assert first["md5"] == "1" * 32
    assert first["name"] == "Test.Worm.A"
    assert first["source"] == "malwarebazaar"


def test_parse_malwarebazaar_handles_missing_signature():
    entries = list(parse_malwarebazaar_csv(FIXTURES / "sample_mb.csv"))
    third = entries[2]
    assert third["sha256"] == "c" * 64
    assert third["name"] == "unknown"


def test_parse_malwarebazaar_skips_comment_lines():
    entries = list(parse_malwarebazaar_csv(FIXTURES / "sample_mb.csv"))
    # Two comment lines in fixture; three data rows expected
    assert len(entries) == 3


def test_parse_clamav_hdb_returns_md5_only_rows():
    entries = list(parse_clamav_hdb(FIXTURES / "sample.hdb"))
    assert len(entries) == 3
    eicar = entries[0]
    assert eicar["md5"] == "44d88612fea8a8f36de82e1278abb02f"
    assert eicar["name"] == "EICAR_Test_File"
    assert eicar["source"] == "clamav"
    # ClamAV .hdb has no SHA256 column — parser leaves it None
    assert eicar["sha256"] is None
```

- [ ] **Step 4: Verify the tests fail for the right reason**

Run: `cd backend && uv run pytest tests/test_sigdb_parsers.py -v`
Expected: `ModuleNotFoundError: No module named 'scripts'`. Correct — we haven't created the scripts package yet.

- [ ] **Step 5: Commit**

```bash
git add backend/tests/fixtures/ backend/tests/test_sigdb_parsers.py
git commit -m "test(sigdb): add fixtures and failing parser tests for MB+ClamAV"
```

---

### Task 6: Implement parser functions

**Files:**
- Create: `backend/scripts/__init__.py`
- Create: `backend/scripts/fetch_malwarebazaar.py`
- Create: `backend/scripts/fetch_clamav.py`

- [ ] **Step 1: Create empty `scripts` package init**

Create `backend/scripts/__init__.py`:

```python
"""CLI utilities for fetching and building the Sentinel signature database."""
```

- [ ] **Step 2: Implement the MalwareBazaar parser + downloader**

Create `backend/scripts/fetch_malwarebazaar.py`:

```python
"""
Fetch MalwareBazaar's full bulk-export CSV and parse it into SignatureDB entries.

Usage:
    MB_AUTH_KEY=xxx uv run python -m scripts.fetch_malwarebazaar \\
        --output backend/data/raw/malwarebazaar.csv

Get a free Auth-Key by registering at https://auth.abuse.ch/.

Safety: this script only downloads a CSV of HASHES. It does NOT download
malware samples.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Iterator, Dict, Any

import requests

MB_FULL_DUMP_URL = "https://bazaar.abuse.ch/export/csv/full/"


def parse_malwarebazaar_csv(path: Path) -> Iterator[Dict[str, Any]]:
    """
    Yield {sha256, md5, name, source} for each data row in a MalwareBazaar CSV.

    The bulk export uses quoted CSV with `#`-prefixed comment lines and
    these columns (in order): first_seen_utc, sha256_hash, md5_hash,
    sha1_hash, reporter, file_name, file_type_guess, mime_type, signature, ...
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        # Skip comment lines
        lines = (line for line in f if not line.lstrip().startswith("#"))
        reader = csv.reader(lines, quotechar='"', skipinitialspace=True)
        for row in reader:
            if len(row) < 9:
                continue
            sha256 = row[1].strip().lower()
            md5 = row[2].strip().lower()
            name = row[8].strip() or "unknown"
            if not sha256:
                continue
            yield {
                "sha256": sha256,
                "md5": md5 or None,
                "name": name,
                "source": "malwarebazaar",
            }


def download_malwarebazaar_csv(out_path: Path, auth_key: str) -> int:
    """Download the full MB CSV to out_path. Returns byte size written."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Auth-Key": auth_key}
    with requests.post(MB_FULL_DUMP_URL, headers=headers, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        size = 0
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
                    size += len(chunk)
        return size


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MalwareBazaar CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    auth = os.environ.get("MB_AUTH_KEY")
    if not auth:
        print(
            "ERROR: MB_AUTH_KEY environment variable not set.\n"
            "Register a free key at https://auth.abuse.ch/ then re-run:\n"
            "    MB_AUTH_KEY=<your-key> uv run python -m scripts.fetch_malwarebazaar --output <path>",
            file=sys.stderr,
        )
        return 1

    bytes_written = download_malwarebazaar_csv(args.output, auth)
    print(f"Wrote {bytes_written:,} bytes to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Implement the ClamAV parser + extractor**

Create `backend/scripts/fetch_clamav.py`:

```python
"""
Fetch ClamAV's main.cvd and extract main.hdb (MD5 hash signatures).

Requires the `clamav` package (provides `freshclam` and `sigtool`):
    sudo apt-get install clamav clamav-freshclam   # Debian/Ubuntu
    brew install clamav                            # macOS

Usage:
    uv run python -m scripts.fetch_clamav --output backend/data/raw/main.hdb

The script:
  1. Runs `freshclam` to download the latest main.cvd (HASHES only — never malware).
  2. Runs `sigtool -u main.cvd` to unpack it.
  3. Copies the extracted main.hdb to the requested location.

Safety: ClamAV CVDs contain signatures only, not malware samples.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator, Dict, Any, Optional


def parse_clamav_hdb(path: Path) -> Iterator[Dict[str, Any]]:
    """
    Yield {sha256, md5, name, source} for each row in a ClamAV .hdb file.

    .hdb format: md5:filesize:malwarename:functionality-level
    Note: .hdb provides MD5 only — sha256 is None. The build step filters
    these out for Plan 1; MD5-only entries will be wired in later.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(":", 3)
            if len(parts) < 3:
                continue
            md5, _size, name = parts[0], parts[1], parts[2]
            yield {
                "sha256": None,
                "md5": md5.strip().lower(),
                "name": name.strip(),
                "source": "clamav",
            }


def _ensure_tools_exist() -> Optional[str]:
    """Return None if both tools exist, else an error message."""
    missing = [tool for tool in ("freshclam", "sigtool") if shutil.which(tool) is None]
    if missing:
        return (
            f"ERROR: missing required tools: {', '.join(missing)}\n"
            "Install ClamAV:\n"
            "    sudo apt-get install clamav clamav-freshclam   # Debian/Ubuntu\n"
            "    brew install clamav                            # macOS"
        )
    return None


def fetch_and_extract_hdb(out_path: Path) -> Path:
    """Run freshclam + sigtool to produce a main.hdb at out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # freshclam writes signatures to its configured DB dir; --datadir overrides.
        subprocess.run(
            ["freshclam", "--datadir", str(tmp_path), "--quiet"],
            check=True,
        )
        main_cvd = tmp_path / "main.cvd"
        if not main_cvd.is_file():
            raise FileNotFoundError(f"freshclam did not produce {main_cvd}")
        # sigtool -u writes a directory of files alongside the .cvd
        subprocess.run(
            ["sigtool", "-u", str(main_cvd)],
            check=True,
            cwd=tmp_path,
        )
        extracted = tmp_path / "main.hdb"
        if not extracted.is_file():
            raise FileNotFoundError(f"sigtool did not produce {extracted}")
        shutil.copy2(extracted, out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch ClamAV main.hdb")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    err = _ensure_tools_exist()
    if err:
        print(err, file=sys.stderr)
        return 1

    result = fetch_and_extract_hdb(args.output)
    size = os.path.getsize(result)
    print(f"Extracted {size:,} bytes to {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run parser tests — they should now pass**

Run: `cd backend && uv run pytest tests/test_sigdb_parsers.py -v`
Expected: all four tests pass.

- [ ] **Step 5: Commit**

```bash
git add backend/scripts/
git commit -m "feat(sigdb): add MalwareBazaar and ClamAV fetch+parse scripts"
```

---

### Task 7: Write failing test for the build orchestrator

**Files:**
- Modify: `backend/tests/test_signature_db.py` (add new tests to bottom)

- [ ] **Step 1: Add the orchestrator test**

Append the following to `backend/tests/test_signature_db.py`:

```python
from pathlib import Path
from sigdb.builder import build_signature_db


FIXTURES = Path(__file__).parent / "fixtures"


def test_build_signature_db_combines_seed_and_sources(tmp_path):
    db = build_signature_db(
        mb_csv=FIXTURES / "sample_mb.csv",
        clamav_hdb=FIXTURES / "sample.hdb",
        out_dir=tmp_path / "sigdb",
    )

    # MalwareBazaar fixture has 3 SHA256 entries; ClamAV fixture has 0
    # SHA256 entries (it's MD5-only and we filter those out for Plan 1).
    # Seed adds: 5 from signatures.json + 1 canonical EICAR (deduped if same).
    # We assert >= 3 from MB + at least the canonical EICAR.
    assert db.size >= 4

    # Canonical EICAR must be present
    eicar_canonical = "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
    assert db.lookup(eicar_canonical) is not None

    # MB hashes must be present
    assert db.lookup("a" * 64) is not None
    assert db.lookup("a" * 64)["source"] == "malwarebazaar"

    # Persistence files were written
    assert (tmp_path / "sigdb" / "hashes.json").is_file()
    assert (tmp_path / "sigdb" / "hashes.bloom").is_file()


def test_build_signature_db_works_without_clamav(tmp_path):
    # ClamAV is optional — should succeed without it
    db = build_signature_db(
        mb_csv=FIXTURES / "sample_mb.csv",
        clamav_hdb=None,
        out_dir=tmp_path / "sigdb",
    )
    assert db.size >= 4
    assert db.lookup("a" * 64) is not None


def test_build_signature_db_works_with_only_seed(tmp_path):
    # Even with no sources at all, EICAR + signatures.json seed should load
    db = build_signature_db(
        mb_csv=None,
        clamav_hdb=None,
        out_dir=tmp_path / "sigdb",
    )
    eicar_canonical = "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
    assert db.lookup(eicar_canonical) is not None
```

- [ ] **Step 2: Verify these new tests fail**

Run: `cd backend && uv run pytest tests/test_signature_db.py -v -k "build_signature_db"`
Expected: 3 failures with `ModuleNotFoundError: No module named 'sigdb.builder'`.

- [ ] **Step 3: Commit**

```bash
git add backend/tests/test_signature_db.py
git commit -m "test(sigdb): add failing tests for build orchestrator"
```

---

### Task 8: Implement the build orchestrator + CLI

**Files:**
- Create: `backend/sigdb/builder.py`
- Create: `backend/scripts/build_sigdb.py`

- [ ] **Step 1: Implement `build_signature_db`**

Create `backend/sigdb/builder.py`:

```python
"""
Orchestrate building a SignatureDB from multiple sources.

Sources (all optional except seed):
    - signatures.json — existing hand-written signatures (backward compat)
    - Canonical EICAR — always seeded
    - MalwareBazaar CSV — bulk export with SHA256+MD5+name
    - ClamAV main.hdb  — MD5-only (filtered out for Plan 1; deferred to later)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Dict, Any

from sigdb.database import SignatureDB
from scripts.fetch_malwarebazaar import parse_malwarebazaar_csv
from scripts.fetch_clamav import parse_clamav_hdb

# Canonical EICAR file SHA256 — see https://en.wikipedia.org/wiki/EICAR_test_file
EICAR_CANONICAL_SHA256 = (
    "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
)


def _iter_seed_entries(signatures_json: Optional[Path]) -> Iterable[Dict[str, Any]]:
    """Always yield canonical EICAR. Also yield rows from signatures.json if given."""
    yield {
        "sha256": EICAR_CANONICAL_SHA256,
        "md5": None,
        "name": "EICAR Test File (canonical)",
        "source": "seed",
    }
    if signatures_json is None or not signatures_json.is_file():
        return
    data = json.loads(signatures_json.read_text())
    for sig in data.get("signatures", []):
        sha = sig.get("hash")
        # Some legacy entries in signatures.json have non-SHA256 hashes
        # (e.g. MD5 stuffed into the hash field). Only seed valid SHA256s.
        if not sha or len(sha) != 64:
            continue
        yield {
            "sha256": sha.lower(),
            "md5": None,
            "name": sig.get("name", "Unknown"),
            "source": "seed",
        }


def build_signature_db(
    mb_csv: Optional[Path] = None,
    clamav_hdb: Optional[Path] = None,
    signatures_json: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> SignatureDB:
    """
    Build (and optionally persist) a SignatureDB from the given sources.

    Default `signatures_json`: `backend/signatures.json` relative to repo
    layout — only used if not supplied AND the default path exists.
    """
    if signatures_json is None:
        default = Path(__file__).resolve().parent.parent / "signatures.json"
        signatures_json = default if default.is_file() else None

    def all_entries():
        yield from _iter_seed_entries(signatures_json)
        if mb_csv is not None and mb_csv.is_file():
            yield from parse_malwarebazaar_csv(mb_csv)
        if clamav_hdb is not None and clamav_hdb.is_file():
            for row in parse_clamav_hdb(clamav_hdb):
                # ClamAV .hdb is MD5-only; skip for Plan 1
                if row["sha256"] is None:
                    continue
                yield row

    db = SignatureDB.build(all_entries())
    if out_dir is not None:
        db.save(out_dir)
    return db
```

- [ ] **Step 2: Implement the CLI wrapper**

Create `backend/scripts/build_sigdb.py`:

```python
"""
Build the persisted SignatureDB from raw sources.

Usage:
    uv run python -m scripts.build_sigdb \\
        --mb-csv backend/data/raw/malwarebazaar.csv \\
        --clamav-hdb backend/data/raw/main.hdb \\
        --output backend/data/sigdb

Any flag may be omitted; if a source is missing the build still runs
using just the seed (canonical EICAR + signatures.json).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sigdb.builder import build_signature_db


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Sentinel signature DB")
    parser.add_argument("--mb-csv", type=Path, default=None)
    parser.add_argument("--clamav-hdb", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "sigdb",
    )
    args = parser.parse_args()

    db = build_signature_db(
        mb_csv=args.mb_csv,
        clamav_hdb=args.clamav_hdb,
        out_dir=args.output,
    )
    print(f"Built SignatureDB with {db.size:,} entries → {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Run all tests**

Run: `cd backend && uv run pytest tests/test_signature_db.py tests/test_sigdb_parsers.py -v`
Expected: all tests pass (5 original + 3 new builder tests + 4 parser tests = 12).

- [ ] **Step 4: Smoke-test the CLI with no sources (seed only)**

Run: `cd backend && uv run python -m scripts.build_sigdb --output /tmp/sigdb_smoke`
Expected: prints `Built SignatureDB with N entries → /tmp/sigdb_smoke` where `N >= 1`. Files `hashes.json` and `hashes.bloom` exist under `/tmp/sigdb_smoke`.

- [ ] **Step 5: Commit**

```bash
git add backend/sigdb/builder.py backend/scripts/build_sigdb.py
git commit -m "feat(sigdb): add build orchestrator and build_sigdb CLI"
```

---

### Task 9: SQLite migration — add `detection_layer` and `hash_md5` columns

**Files:**
- Modify: `backend/db.py`

- [ ] **Step 1: Add a failing test for the migration and the new column**

Create `backend/tests/test_db_migration.py`:

```python
import os
import sqlite3
import tempfile
import importlib

import db as db_module
from constants import THREAT_LEVELS  # noqa: F401  (sanity import)


def _list_columns(conn, table):
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def test_init_db_adds_detection_layer_and_hash_md5_to_legacy_threats():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        # Simulate a legacy DB without the new columns
        conn = sqlite3.connect(db_path)
        conn.executescript("""
            CREATE TABLE scans (id TEXT PRIMARY KEY, directory_path TEXT NOT NULL,
                status TEXT NOT NULL, scan_start_time TEXT NOT NULL,
                scan_end_time TEXT, total_files_scanned INTEGER, threats_found INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE threats (id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id TEXT NOT NULL, file_path TEXT NOT NULL, file_size_bytes INTEGER,
                threat_level TEXT NOT NULL, detection_reason TEXT, hash_sha256 TEXT,
                detected_timestamp TEXT);
            CREATE TABLE scan_summaries (scan_id TEXT PRIMARY KEY,
                critical_count INTEGER DEFAULT 0, high_count INTEGER DEFAULT 0,
                medium_count INTEGER DEFAULT 0, low_count INTEGER DEFAULT 0,
                info_count INTEGER DEFAULT 0);
        """)
        conn.commit()
        conn.close()

        # Point db_module at our temp DB and re-run init_db
        original = db_module.DB_PATH
        db_module.DB_PATH = db_path
        try:
            db_module.init_db()
            conn = sqlite3.connect(db_path)
            cols = _list_columns(conn, "threats")
            assert "detection_layer" in cols
            assert "hash_md5" in cols
            conn.close()
        finally:
            db_module.DB_PATH = original
    finally:
        os.unlink(db_path)


def test_add_threat_persists_detection_layer():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        original = db_module.DB_PATH
        db_module.DB_PATH = db_path
        try:
            db_module.init_db()
            scan_id = db_module.create_scan("/tmp/sample")
            db_module.add_threat(
                scan_id=scan_id,
                file_path="/tmp/sample/eicar.txt",
                file_size_bytes=68,
                threat_level="medium",
                detection_reason="Signature match: EICAR",
                hash_sha256="275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f",
                hash_md5="44d88612fea8a8f36de82e1278abb02f",
                detection_layer="L3",
            )
            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT detection_layer, hash_md5 FROM threats WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            assert row == ("L3", "44d88612fea8a8f36de82e1278abb02f")
            conn.close()
        finally:
            db_module.DB_PATH = original
    finally:
        os.unlink(db_path)
```

Run: `cd backend && uv run pytest tests/test_db_migration.py -v`
Expected: failures (`detection_layer` column missing, or `add_threat()` doesn't accept `detection_layer`).

- [ ] **Step 2: Update `init_db()` to run idempotent ALTER TABLE**

In `backend/db.py`, find the `init_db()` function and append (just before the function ends) the migration logic:

```python
def _ensure_column(cursor: sqlite3.Cursor, table: str, column: str, sql_type: str) -> None:
    """Add `column` to `table` if it doesn't already exist."""
    existing = {row[1] for row in cursor.execute(f"PRAGMA table_info({table})")}
    if column not in existing:
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
```

Then modify `init_db()` to call it. After the three `CREATE TABLE IF NOT EXISTS` blocks, add:

```python
        # Idempotent migrations for legacy DBs created before these columns existed
        _ensure_column(cursor, "threats", "detection_layer", "TEXT")
        _ensure_column(cursor, "threats", "hash_md5", "TEXT")
```

- [ ] **Step 3: Update `add_threat()` to accept and persist the new fields**

Replace the existing `add_threat` signature and body with:

```python
def add_threat(
    scan_id: str,
    file_path: str,
    file_size_bytes: int,
    threat_level: str,
    detection_reason: str,
    hash_sha256: Optional[str] = None,
    hash_md5: Optional[str] = None,
    detection_layer: Optional[str] = None,
) -> None:
    """Add a threat to the database."""
    if threat_level not in THREAT_LEVELS:
        raise ValueError(f"Invalid threat_level: {threat_level}. Must be one of {THREAT_LEVELS}")
    if not scan_id or not isinstance(scan_id, str):
        raise ValueError("scan_id must be a non-empty string")
    if not file_path or not isinstance(file_path, str):
        raise ValueError("file_path must be a non-empty string")

    with _get_connection(write=True) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO threats (scan_id, file_path, file_size_bytes, threat_level,
                               detection_reason, hash_sha256, hash_md5, detection_layer,
                               detected_timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (scan_id, file_path, file_size_bytes, threat_level, detection_reason,
              hash_sha256, hash_md5, detection_layer, datetime.utcnow().isoformat()))

        cursor.execute(f"""
            UPDATE scan_summaries
            SET {threat_level}_count = {threat_level}_count + 1
            WHERE scan_id = ?
        """, (scan_id,))
```

- [ ] **Step 4: Run all tests including the new migration tests**

Run: `cd backend && uv run pytest tests/test_db_migration.py -v`
Expected: both migration tests pass.

- [ ] **Step 5: Also re-run the existing API + scanner tests to confirm we haven't broken anything**

Run: `cd backend && uv run pytest tests/ -v`
Expected: all previously passing tests still pass. (The existing `add_threat` callers — in `main.py` — don't pass the new fields, which is fine because they default to None.)

- [ ] **Step 6: Commit**

```bash
git add backend/db.py backend/tests/test_db_migration.py
git commit -m "feat(db): add detection_layer and hash_md5 columns with idempotent migration"
```

---

### Task 10: Update Pydantic models to expose `detection_layer`

**Files:**
- Modify: `backend/models.py`

- [ ] **Step 1: Add `detection_layer` to `ThreatResult` and `StreamThreatEvent`**

In `backend/models.py`, modify `ThreatResult`:

```python
class ThreatResult(BaseModel):
    """A single threat detection result."""
    file_path: str
    file_size_bytes: int
    threat_level: Literal["critical", "high", "medium", "low", "info"]
    detection_reason: str
    hash_sha256: Optional[str] = None
    hash_md5: Optional[str] = None
    detection_layer: Optional[Literal["L1", "L2", "L3", "L4"]] = None
    detected_timestamp: datetime
```

(Note: `hash_sha256` was previously required — relax to Optional because L1/L2 don't compute it.)

Modify `StreamThreatEvent` similarly:

```python
class StreamThreatEvent(BaseModel):
    """Threat detection event for streaming scans."""
    type: Literal["threat"]
    file_path: str
    file_size_bytes: int
    threat_level: Literal["critical", "high", "medium", "low", "info"]
    detection_reason: str
    hash_sha256: Optional[str] = None
    hash_md5: Optional[str] = None
    detection_layer: Optional[Literal["L1", "L2", "L3", "L4"]] = None
    detected_timestamp: str
```

- [ ] **Step 2: Verify the model import still works**

Run: `cd backend && uv run python -c "from models import ThreatResult, StreamThreatEvent; print('ok')"`
Expected: `ok`.

- [ ] **Step 3: Run the existing tests**

Run: `cd backend && uv run pytest tests/ -v`
Expected: all green. (The relaxed `hash_sha256` to Optional is backward compatible.)

- [ ] **Step 4: Commit**

```bash
git add backend/models.py
git commit -m "feat(models): add detection_layer and hash_md5 to threat models"
```

---

### Task 11: Write failing scanner integration test for SignatureDB

**Files:**
- Modify: `backend/tests/test_scanner.py`

- [ ] **Step 1: Add a new test that requires SignatureDB-backed scanning**

Append to `backend/tests/test_scanner.py`:

```python
import json as _json
from pathlib import Path

from sigdb.database import SignatureDB
from scanner import DirectoryScanner


def _make_sigdb_files(tmp_path, entries):
    """Persist a tiny SignatureDB under tmp_path and return its directory."""
    db = SignatureDB.build(entries)
    out = tmp_path / "sigdb"
    db.save(out)
    return out


def test_scanner_detects_eicar_via_signature_db(tmp_path):
    # Build a SignatureDB containing only the canonical EICAR hash
    sigdb_dir = _make_sigdb_files(
        tmp_path,
        [{
            "sha256": "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f",
            "name": "EICAR Test File",
            "md5": "44d88612fea8a8f36de82e1278abb02f",
            "source": "seed",
        }],
    )
    # Create a directory with the canonical 68-byte EICAR string
    target = tmp_path / "scan_target"
    target.mkdir()
    eicar_bytes = (
        rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    )
    (target / "eicar.com").write_bytes(eicar_bytes)

    scanner = DirectoryScanner(
        signatures_path="signatures.json",
        sigdb_path=str(sigdb_dir),
    )
    threats, total, _ = scanner.scan_directory(str(target))

    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["hash_sha256"] == "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
    assert t["detection_layer"] == "L3"
    assert "EICAR" in t["detection_reason"]


def test_scanner_clean_file_no_threats(tmp_path):
    sigdb_dir = _make_sigdb_files(
        tmp_path,
        [{
            "sha256": "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f",
            "name": "EICAR Test File",
            "md5": None,
            "source": "seed",
        }],
    )
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "hello.txt").write_text("hello, world\n")

    scanner = DirectoryScanner(
        signatures_path="signatures.json",
        sigdb_path=str(sigdb_dir),
    )
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert threats == []
```

- [ ] **Step 2: Run the new tests — they should fail**

Run: `cd backend && uv run pytest tests/test_scanner.py::test_scanner_detects_eicar_via_signature_db -v`
Expected: failure — `DirectoryScanner.__init__()` doesn't accept `sigdb_path`.

- [ ] **Step 3: Commit**

```bash
git add backend/tests/test_scanner.py
git commit -m "test(scanner): add failing tests for SignatureDB-backed L3 detection"
```

---

### Task 12: Wire `SignatureDB` into `DirectoryScanner` Layer 3

**Files:**
- Modify: `backend/scanner.py`

- [ ] **Step 1: Update `DirectoryScanner` to load a `SignatureDB` and use it at L3**

Modify `backend/scanner.py`. Replace the `DirectoryScanner` class with:

```python
class DirectoryScanner:
    def __init__(
        self,
        signatures_path: str = "signatures.json",
        sigdb_path: Optional[str] = None,
    ):
        """
        Args:
            signatures_path: legacy signatures.json (still drives L4 hex patterns).
            sigdb_path: directory holding hashes.json + hashes.bloom. If None,
                uses backend/data/sigdb by default. If that directory doesn't
                exist, SignatureDB is None and Layer 3 is skipped (falling back
                to the legacy by-hash lookup in signatures.json).
        """
        self.db = SignatureDatabase(signatures_path)
        self.sigdb: Optional["SignatureDB"] = None
        sigdb_dir = sigdb_path or os.path.join(os.path.dirname(__file__), "data", "sigdb")
        try:
            from sigdb.database import SignatureDB
            if os.path.isdir(sigdb_dir) and os.path.isfile(os.path.join(sigdb_dir, "hashes.json")):
                self.sigdb = SignatureDB.load(sigdb_dir)
        except Exception:
            # If anything goes wrong loading the new DB, fall back to legacy.
            self.sigdb = None

    def _calculate_sha256(self, file_path: str) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(SHA256_CHUNK_SIZE), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def _file_to_hex(self, file_path: str, max_bytes: int = HEX_SCAN_MAX_BYTES) -> str:
        try:
            with open(file_path, "rb") as f:
                data = f.read(max_bytes)
            return data.hex()
        except OSError:
            return ""

    def _get_file_size(self, file_path: str) -> int:
        try:
            return os.path.getsize(file_path)
        except OSError:
            return 0

    def scan_directory(
        self,
        directory_path: str,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        on_threat: Optional[Callable[[Dict], None]] = None
    ) -> Tuple[List[Dict], int, float]:
        """
        Scan directory using 4-layer lazy evaluation:
        L1 Size anomaly (fast heuristic)
        L2 Magic bytes (quick pattern)
        L3 SHA256 -> SignatureDB (Bloom+HashMap, falls back to signatures.json)
        L4 Hex pattern (fallback)

        Each emitted threat dict carries a `detection_layer` of "L1".."L4".
        """
        threats = []
        total_files = 0
        start_time = datetime.now()

        if not os.path.isdir(directory_path):
            raise ValueError(f"Invalid directory path: {directory_path}")

        try:
            for root, dirs, files in os.walk(directory_path):
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                for filename in files:
                    file_path = os.path.join(root, filename)
                    try:
                        if os.path.islink(file_path):
                            continue
                        total_files += 1
                        if on_progress and total_files % 10 == 0:
                            on_progress(total_files, total_files, file_path)
                        file_size = self._get_file_size(file_path)

                        # L1 — size anomaly
                        heuristic_result = check_size_anomaly(file_path, file_size)
                        if heuristic_result:
                            threat_dict = {
                                "file_path": file_path,
                                "file_size_bytes": file_size,
                                "threat_level": heuristic_result.get("threat_level", "medium"),
                                "detection_reason": heuristic_result.get("detection_reason", "Size anomaly detected"),
                                "hash_sha256": None,
                                "hash_md5": None,
                                "detection_layer": "L1",
                                "signature_id": heuristic_result.get("signature_id"),
                            }
                            threats.append(threat_dict)
                            if on_threat:
                                on_threat(threat_dict)
                            continue

                        # L2 — magic bytes
                        magic_result = check_magic_bytes(file_path, self._build_magic_patterns())
                        if magic_result:
                            threat_dict = {
                                "file_path": file_path,
                                "file_size_bytes": file_size,
                                "threat_level": magic_result.get("threat_level", "medium"),
                                "detection_reason": magic_result.get("detection_reason", "Magic bytes match"),
                                "hash_sha256": None,
                                "hash_md5": None,
                                "detection_layer": "L2",
                                "signature_id": magic_result.get("signature_id"),
                            }
                            threats.append(threat_dict)
                            if on_threat:
                                on_threat(threat_dict)
                            continue

                        # L3 — SHA256 lookup (SignatureDB if loaded, else legacy)
                        file_hash = self._calculate_sha256(file_path)
                        l3_match = None
                        if self.sigdb is not None:
                            l3_match = self.sigdb.lookup(file_hash)
                            if l3_match is not None:
                                threat_dict = {
                                    "file_path": file_path,
                                    "file_size_bytes": file_size,
                                    "threat_level": "medium",  # tier rework deferred to later plan
                                    "detection_reason": f"Signature match: {l3_match['name']}",
                                    "hash_sha256": file_hash,
                                    "hash_md5": l3_match.get("md5"),
                                    "detection_layer": "L3",
                                    "signature_id": None,
                                }
                                threats.append(threat_dict)
                                if on_threat:
                                    on_threat(threat_dict)
                                continue
                        # Legacy fallback if SignatureDB didn't match (or isn't loaded)
                        sig = self.db.find_by_hash(file_hash)
                        if sig:
                            threat_dict = {
                                "file_path": file_path,
                                "file_size_bytes": file_size,
                                "threat_level": sig["threat_level"],
                                "detection_reason": f"Signature match: {sig['name']}",
                                "hash_sha256": file_hash,
                                "hash_md5": None,
                                "detection_layer": "L3",
                                "signature_id": sig["id"],
                            }
                            threats.append(threat_dict)
                            if on_threat:
                                on_threat(threat_dict)
                            continue

                        # L4 — hex pattern fallback
                        hex_data = self._file_to_hex(file_path)
                        sig = self.db.find_by_pattern(hex_data)
                        if sig:
                            threat_dict = {
                                "file_path": file_path,
                                "file_size_bytes": file_size,
                                "threat_level": sig["threat_level"],
                                "detection_reason": f"Pattern match: {sig['name']}",
                                "hash_sha256": file_hash,
                                "hash_md5": None,
                                "detection_layer": "L4",
                                "signature_id": sig["id"],
                            }
                            threats.append(threat_dict)
                            if on_threat:
                                on_threat(threat_dict)

                    except Exception:
                        continue
        except PermissionError as e:
            raise PermissionError(f"Permission denied scanning {directory_path}") from e

        scan_duration = (datetime.now() - start_time).total_seconds()
        return threats, total_files, scan_duration

    def _build_magic_patterns(self) -> Dict[str, Dict]:
        return {
            "4d5a": {"threat_level": "high", "name": "PE_EXECUTABLE"},
            "7f454c46": {"threat_level": "high", "name": "ELF_BINARY"},
        }
```

- [ ] **Step 2: Run the new scanner integration tests**

Run: `cd backend && uv run pytest tests/test_scanner.py -v`
Expected: all tests pass, including `test_scanner_detects_eicar_via_signature_db` and `test_scanner_clean_file_no_threats`.

- [ ] **Step 3: Re-run the full test suite**

Run: `cd backend && uv run pytest tests/ -v`
Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add backend/scanner.py
git commit -m "feat(scanner): wire SignatureDB into Layer 3 (with legacy fallback)"
```

---

### Task 13: Persist `detection_layer` + `hash_md5` through `main.py`

**Files:**
- Modify: `backend/main.py`

- [ ] **Step 1: Update `on_threat` callback and `complete` event payload**

In `backend/main.py`, replace the body of `on_threat(threat: dict)`:

```python
    def on_threat(threat: dict) -> None:
        # Persist to DB first
        try:
            add_threat(
                scan_id=scan_id,
                file_path=threat["file_path"],
                file_size_bytes=threat["file_size_bytes"],
                threat_level=threat["threat_level"],
                detection_reason=threat["detection_reason"],
                hash_sha256=threat.get("hash_sha256"),
                hash_md5=threat.get("hash_md5"),
                detection_layer=threat.get("detection_layer"),
            )
        except Exception:
            logger.exception("Failed to persist threat")
        # Then push to stream
        push_event({
            "type": "threat",
            "file_path": threat["file_path"],
            "file_size_bytes": threat["file_size_bytes"],
            "threat_level": threat["threat_level"],
            "detection_reason": threat["detection_reason"],
            "hash_sha256": threat.get("hash_sha256"),
            "hash_md5": threat.get("hash_md5"),
            "detection_layer": threat.get("detection_layer"),
            "detected_timestamp": datetime.utcnow().isoformat(),
        })
```

Also update the `threats` list inside the `complete` event payload so each entry includes the new fields:

```python
                "threats": [
                    {
                        "file_path": t["file_path"],
                        "file_size_bytes": t["file_size_bytes"],
                        "threat_level": t["threat_level"],
                        "detection_reason": t["detection_reason"],
                        "hash_sha256": t.get("hash_sha256"),
                        "hash_md5": t.get("hash_md5"),
                        "detection_layer": t.get("detection_layer"),
                    }
                    for t in threats_raw
                ],
```

- [ ] **Step 2: Add an API integration test**

Append to `backend/tests/test_api.py`:

```python
def test_scan_threat_event_includes_detection_layer():
    with tempfile.TemporaryDirectory() as tmpdir:
        # A file large enough to trigger L1 size-anomaly is impractical;
        # instead drop an ELF binary header so L2 magic-bytes fires.
        elf_path = os.path.join(tmpdir, "fake.bin")
        with open(elf_path, "wb") as f:
            f.write(b"\x7fELF" + b"\x00" * 32)

        response = client.post("/scan", json={"directory_path": tmpdir})
        assert response.status_code == 200
        events = _parse_ndjson(response)
        threat_events = [e for e in events if e.get("type") == "threat"]
        assert len(threat_events) >= 1
        t = threat_events[0]
        assert t.get("detection_layer") in {"L1", "L2", "L3", "L4"}
```

- [ ] **Step 3: Run API tests**

Run: `cd backend && uv run pytest tests/test_api.py -v`
Expected: all tests pass, including the new `test_scan_threat_event_includes_detection_layer`.

- [ ] **Step 4: Commit**

```bash
git add backend/main.py backend/tests/test_api.py
git commit -m "feat(api): propagate detection_layer and hash_md5 through streaming + DB"
```

---

### Task 14: End-to-end EICAR sanity check against the real demo file

**Files:**
- (no source changes; this verifies the existing demo flow)

- [ ] **Step 1: Build a real SignatureDB (seed only, no external sources)**

Run: `cd backend && uv run python -m scripts.build_sigdb --output backend/data/sigdb`
Expected: prints `Built SignatureDB with N entries → backend/data/sigdb` where N is at least 1 (canonical EICAR) plus the legacy `signatures.json` rows that are valid SHA256.

- [ ] **Step 2: Verify the persisted files exist**

Run: `ls -la backend/data/sigdb/`
Expected: `hashes.json` and `hashes.bloom` exist.

- [ ] **Step 3: Start the backend**

Run (background): `cd backend && uv run python main.py &`
Expected: `Uvicorn running on http://0.0.0.0:8000`.

- [ ] **Step 4: Hit the scan endpoint against the demo directory**

Run: `curl -s -X POST http://localhost:8000/scan -H 'Content-Type: application/json' -d '{"directory_path": "/home/stanley/sentinel-scanner/demo"}'`
Expected: NDJSON stream where one event has `"type":"threat"`. The demo file's SHA256 is `275a021bbfb6489d98e2ccaab45ec29ce746ef1cdfb543541326b6fa3c2242de` — this hash is in `signatures.json` (so legacy fallback catches it via `signatures.json` even if the canonical EICAR hash isn't a match for the demo file's actual hash). Confirm the threat event has a `detection_layer` field set to one of `L1`/`L2`/`L3`/`L4`.

- [ ] **Step 5: Stop the backend**

Run: `kill %1` (or find the uvicorn PID with `ps` and kill it).

- [ ] **Step 6: No commit needed** (no source changes), but verify nothing was left modified

Run: `git status`
Expected: clean. `backend/data/sigdb/` is gitignored so its presence is fine.

---

### Task 15: Update README with the reproducible setup

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add a "Signature Database" section after the "Database" section**

Insert the following section in `README.md` between the existing "## Database" section and the "## Demo" section:

````markdown
## Signature Database

Sentinel's Layer 3 (SHA256 exact match) is backed by a Bloom-filter + HashMap signature database, persisted under `backend/data/sigdb/`. The DB is **regeneratable** — never committed — and built reproducibly from public, hash-only sources.

### One-time setup

```bash
# 1. (Optional) Register a free Auth-Key at https://auth.abuse.ch/
#    Skip if you only want a seed DB with canonical EICAR.
export MB_AUTH_KEY=<your-key>

# 2. (Optional) Install ClamAV to pull main.hdb
sudo apt-get install -y clamav clamav-freshclam   # Debian/Ubuntu
# brew install clamav                              # macOS

cd backend

# 3. Fetch MalwareBazaar CSV (~hundreds of MB; HASHES only, never malware)
uv run python -m scripts.fetch_malwarebazaar --output data/raw/malwarebazaar.csv

# 4. Fetch ClamAV main.hdb (~MB; signatures only, never malware)
uv run python -m scripts.fetch_clamav --output data/raw/main.hdb

# 5. Build the persisted SignatureDB
uv run python -m scripts.build_sigdb \
    --mb-csv data/raw/malwarebazaar.csv \
    --clamav-hdb data/raw/main.hdb \
    --output data/sigdb
```

### Without any external sources

```bash
cd backend
uv run python -m scripts.build_sigdb --output data/sigdb
```

This builds a minimal DB containing only the canonical EICAR hash and any SHA256 entries from `signatures.json`. Sufficient for the bundled demo.

### Safety

These scripts only download **hashes and signatures**, never live malware. The only malware-shaped artifact in the repo is the EICAR test file under `demo/`.
````

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add Signature Database setup instructions to README"
```

---

### Task 16: Final verification & PR-ready state

- [ ] **Step 1: Run the full backend test suite**

Run: `cd backend && uv run pytest tests/ -v`
Expected: all tests pass. Note the count for the PR description.

- [ ] **Step 2: Run frontend build (no changes expected here, but verify nothing broke)**

Run: `cd frontend && npm run build` (skip if no frontend in scope)
Expected: build succeeds. (If it fails for unrelated reasons documented elsewhere, note in the PR description.)

- [ ] **Step 3: Confirm git status is clean and branch is ahead of main**

Run: `git status && git log --oneline main..feat/signature-db-foundation`
Expected: clean tree; ~13 commits on the branch.

- [ ] **Step 4: (Manual) review the diff**

Run: `git diff main...feat/signature-db-foundation --stat`
Expected: changes confined to `backend/sigdb/`, `backend/scripts/`, `backend/tests/`, `backend/scanner.py`, `backend/db.py`, `backend/models.py`, `backend/main.py`, `backend/pyproject.toml`, `backend/uv.lock`, `README.md`, `.gitignore`.

- [ ] **Step 5: Push the branch & open a PR (only if user requests)**

Do not push or open a PR automatically. When the user says "ship it" / "open the PR", run:

```bash
git push -u origin feat/signature-db-foundation
gh pr create --title "feat: signature DB foundation + Layer 1 (Plan 1 of N)" --body "$(cat <<'EOF'
## Summary
- New `sigdb/` package: Bloom filter + HashMap signature database, persisted as JSON + binary.
- Reproducible fetch scripts for MalwareBazaar (CSV) and ClamAV (`main.hdb`).
- Scanner Layer 3 now uses `SignatureDB` (legacy `signatures.json` lookup kept as fallback).
- SQLite gains `detection_layer` and `hash_md5` columns via idempotent migration.
- Streaming events expose `detection_layer` so the frontend can show which layer fired.
- Plan 1 of 4 — Plans 2/3/4 add Aho-Corasick `.ndb`, YARA, and TLSH+entropy+PE.

## Test plan
- [ ] `cd backend && uv run pytest tests/ -v` — all green
- [ ] Build SignatureDB locally: `uv run python -m scripts.build_sigdb --output data/sigdb`
- [ ] Start backend and scan `demo/` — EICAR still detected end-to-end with `detection_layer` populated
EOF
)"
```

---

## Self-Review Notes

- **Spec coverage:**
  - "Bloom filter + Hash Map persisted as JSON" → Tasks 3, 4, 8. ✓
  - "MalwareBazaar source" → Tasks 5, 6. ✓
  - "ClamAV `.hdb` source" → Tasks 5, 6. (`.ndb` deferred to Plan 2.) ✓
  - "EICAR canonical SHA256" → Task 8 (seeded in `_iter_seed_entries`). ✓
  - "Don't hardcode signature counts" → Task 4 (no hardcoding); build script prints actual count. ✓
  - "Safety: never download live malware" → Documented in fetch scripts and README. ✓
  - "Verdict aggregation + which layers fired" → Partial. `detection_layer` is recorded; full multi-layer aggregation deferred until Layers 2–4 exist. ✓ (within scope of Plan 1)

- **Out-of-scope items intentionally deferred:**
  - Aho-Corasick over `.ndb` — Plan 2
  - YARA — Plan 3
  - TLSH + entropy + PE — Plan 4
  - `SUSPICIOUS` tier renaming — Plan 4 (when fuzzy/heuristic actually returns this tier)
  - Frontend display of `detection_layer` — separate plan after data flow is verified

- **Type consistency check:** `SignatureDB.lookup()` returns `Optional[Dict]` everywhere. `detection_layer` is `Optional[Literal["L1","L2","L3","L4"]]` in both `ThreatResult` and `StreamThreatEvent`. ✓

- **Migration safety:** `init_db()` uses `PRAGMA table_info` + `ALTER TABLE ADD COLUMN`. Existing rows get NULL. No destructive operations. Idempotent on every startup. ✓
