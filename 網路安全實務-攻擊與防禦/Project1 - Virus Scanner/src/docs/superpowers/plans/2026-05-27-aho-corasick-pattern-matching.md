# Sentinel Aho-Corasick Pattern Matching — Plan 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the legacy hex-substring scan (Layer 4) with an Aho-Corasick automaton built from ClamAV `.ndb` patterns. After this lands, scanning a directory checks every byte against tens of thousands of malware byte-patterns in `O(n + matches)` per file, regardless of pattern-count.

**Architecture:** New `sigdb/patterns.py` defines a `PatternDB` class that wraps a `pyahocorasick.Automaton` built over fixed-hex fragments. Patterns are categorized at build-time into `fixed` (pure hex → one needle), `split` (contains only `*` → split into N hex fragments; matches require fragments to appear in order), or `unsupported` (contains `??`/`{n}`/alternation/etc. → skipped with a tracked counter). Persistence is JSON-only: we write the parsed pattern list to `patterns.json` and rebuild the automaton on load via `Automaton.add_word` + `make_automaton`. We deliberately avoid using `pyahocorasick`'s binary save format because it isn't reliably version-stable across wheels — JSON-then-rebuild adds ~500 ms of build cost on a laptop but is portable across Python builds and easy to audit. Scanner Layer 4 swaps from `SignatureDatabase.find_by_pattern` (per-pattern substring scan) to `PatternDB.scan_file`. SQLite gains a `detection_offset` column for "where in the file did the match start." Stream events expose it too.

This is Plan 2 of a 4-plan rewrite (Plan 1 = Bloom+HashMap; Plans 3-4 = YARA, TLSH+entropy+PE). The legacy `SignatureDatabase` class stays in place for now to keep this plan focused — its retirement is a separate small cleanup.

**Tech Stack:** Python 3.11+, `pyahocorasick` (Rust-backed AC), ClamAV CLI (`freshclam` + `sigtool`, already required by Plan 1), pytest, FastAPI/Pydantic (existing), `uv` (existing).

**Scope (in):**
- New `sigdb/patterns.py` with `PatternDB` (build/scan/save/load, fragment classification)
- Reproducible `scripts/fetch_clamav_ndb.py` to extract `main.ndb` from ClamAV CVD
- `sigdb/builder.py` and `scripts/build_sigdb.py` extended to consume `.ndb`
- Builder seeds patterns from `signatures.json` (existing hex_pattern entries) so demo backward-compat is preserved
- Scanner Layer 4 swapped to use `PatternDB.scan_file`
- SQLite gains `detection_offset INTEGER` via idempotent `ALTER TABLE`
- Streaming events + GET /scan/{id} expose `detection_offset`
- README updated with `.ndb` fetch instructions
- Tests with a tiny `.ndb` fixture

**Scope (out — deferred):**
- Wildcards `??`, `{n}`, `{n-m}`, alternation `(aa|bb)`, character classes `[aa-bb]`, negation `!aa` — all classified `unsupported` and skipped with a counter. Documented in README.
- ClamAV offset constraints (e.g. `EP+0`, `S$0`) — parsed but ignored; matches anywhere in file.
- Streaming scan for files larger than memory (we read whole file; OK up to ~hundreds of MB).
- Retirement of legacy `SignatureDatabase` class (covered by a follow-up cleanup).
- Frontend display of `detection_offset` (separate plan after data flow is verified).
- YARA / YARA-Forge (Plan 3).
- TLSH / entropy / PE heuristics (Plan 4).

**Safety invariant (carried from Plan 1):** Sentinel only downloads *hashes and signatures*, never live malware. `fetch_clamav_ndb` runs `freshclam` + `sigtool -u` — both produce signature artifacts only, not samples.

---

## File Structure

**Create:**
- `backend/sigdb/patterns.py` — `PatternDB` class + `parse_clamav_ndb` + `classify_pattern` + `PatternSig`/`PatternMatch` dataclasses
- `backend/scripts/fetch_clamav_ndb.py` — CLI: invokes `sigtool` to extract `main.ndb`
- `backend/tests/test_pattern_db.py` — unit tests for `PatternDB.build/scan/save/load` + `classify_pattern`
- `backend/tests/test_ndb_parser.py` — unit tests for `parse_clamav_ndb`
- `backend/tests/fixtures/sample.ndb` — ~10-row ClamAV `.ndb` fixture covering fixed/split/unsupported

**Modify:**
- `backend/pyproject.toml` — add `pyahocorasick>=2.0.0`
- `backend/sigdb/__init__.py` — re-export `PatternDB`
- `backend/sigdb/builder.py` — `build_signature_db()` gains `ndb_path` kwarg; loads patterns via `PatternDB.build()`; saves `patterns.json` alongside `hashes.json`/`hashes.bloom`; seeds patterns from `signatures.json` hex_pattern entries
- `backend/scripts/build_sigdb.py` — adds `--clamav-ndb` flag
- `backend/scanner.py` — load `PatternDB` from sigdb dir; Layer 4 uses `PatternDB.scan_file` (legacy `SignatureDatabase.find_by_pattern` removed from L4 — but legacy class stays for now)
- `backend/db.py` — `_ensure_column(threats, "detection_offset", "INTEGER")`; `add_threat()` accepts `detection_offset`; `get_scan_by_id` SELECTs it
- `backend/models.py` — `ThreatResult` and `StreamThreatEvent` gain `detection_offset: Optional[int] = None`
- `backend/main.py` — `on_threat`, `run_scan` complete event, `get_scan` all flow `detection_offset` through
- `backend/tests/test_scanner.py` — adds tests for L4 detection via PatternDB
- `backend/tests/test_api.py` — asserts `detection_offset` appears for L4 threats
- `backend/tests/test_db_migration.py` — extends to cover the new column
- `README.md` — extends Signature Database section with `.ndb` step

---

## Design Notes (read before starting)

### Pattern classification

`.ndb` rows look like `MalwareName:TargetType:Offset:HexSig[:MinFL[:MaxFL]]`. The HexSig is a hex string with optional wildcards. We classify each HexSig:

| Class | Meaning | What we do |
|---|---|---|
| `fixed` | Pure hex, no wildcards | Add to AC as a single needle |
| `split` | Contains only `*` wildcards | Split on `*` → N fragments; add each as a needle; at scan time, require fragments to appear in increasing offset order |
| `unsupported` | Contains `??`/`{n}`/alternation/char-class/negation | Skip; increment `skipped_count` |

The classifier function lives in `sigdb/patterns.py:classify_pattern(hex_sig) -> (classification, fragments)`.

### Target-type filter

`.ndb` rows have a `target_type` int. We only keep types **0 (any), 1 (PE), 7 (ASCII text)** — this matches the spec's recommendation to keep memory bounded. Other types are silently filtered at parse-time (different from `unsupported`, which counts patterns the classifier rejects).

### Why JSON-then-rebuild instead of `pyahocorasick`'s binary format

`pyahocorasick`'s `Automaton.save()` uses an opaque binary layout that has changed between minor versions, and automata serialized that way often can't be loaded by a wheel built against a different glibc / Python. We persist the parsed pattern list as JSON and call `Automaton.add_word` + `make_automaton` on load. Rebuild is ~500 ms for 100K patterns — small enough to pay every time, and the artifact is portable + auditable.

### Where PatternDB plugs into scanner.py

Current scanner code order (unchanged by this plan):
- L1 — size anomaly (heuristic)
- L2 — magic bytes (heuristic)
- L3 — SHA256 → SignatureDB (Plan 1)
- L4 — hex pattern (this plan replaces it)

For L4: if `self.pattern_db` is loaded, call `self.pattern_db.scan_file(file_path)`. On at least one match, emit a threat dict with `detection_layer="L4"`, `detection_reason=f"Pattern match: {match.name} at offset {match.offset}"`, `detection_offset=match.offset`, `threat_level="high"` (per spec: hex pattern matches are HIGH severity).

If `PatternDB` failed to load (no `patterns.json` next to `hashes.json`), fall through to the legacy `self.db.find_by_pattern` — same fallback architecture as Plan 1's L3.

### Migration safety

`init_db()` re-uses the `_ensure_column` helper from Plan 1. Adds one column: `detection_offset INTEGER`. Old rows get NULL. Idempotent on every startup. No destructive changes.

### Memory ceiling

A `pyahocorasick.Automaton` with ~50K patterns averages ~80 bytes/pattern in memory (varies by needle length) → ~4 MB. The full ClamAV `main.ndb` (~30K patterns) plus YARA-Forge later is well under 100 MB. We won't ship a streaming scan in this plan; whole-file read is fine for the 100-MB-and-under files that pass the L1 size-anomaly heuristic.

### EICAR / demo compatibility

The canonical EICAR is already detected at L3 (Plan 1 seeds canonical EICAR's SHA256 into SignatureDB). L4 just needs to not regress: the build step seeds PatternDB with the hex_pattern entries from `signatures.json`, so the 5 hand-written L4 patterns still match.

---

## Tasks

### Task 0: Create feature branch & verify clean state

**Files:**
- Modify: git branch state

- [ ] **Step 1: Verify on `main` with the Plan 1 work merged**

Run: `git status && git log --oneline -3`
Expected: branch is `main`; recent commits include `ba8a217 docs: add Signature Database setup instructions to README` (last commit of Plan 1).

- [ ] **Step 2: Create and switch to the Plan 2 branch**

Run: `git checkout -b feat/aho-corasick-pattern-matching`
Expected: `Switched to a new branch 'feat/aho-corasick-pattern-matching'`

- [ ] **Step 3: Commit the plan file**

```bash
git add docs/superpowers/plans/2026-05-27-aho-corasick-pattern-matching.md
git commit -m "docs(plan): add Aho-Corasick pattern matching plan (Plan 2)"
```

---

### Task 1: Add `pyahocorasick` dependency

**Files:**
- Modify: `backend/pyproject.toml`

- [ ] **Step 1: Add `pyahocorasick` to dependencies**

Edit `backend/pyproject.toml`. Inside the existing `dependencies = [...]` list, append one line so the full list reads:

```toml
dependencies = [
    "fastapi==0.104.1",
    "uvicorn==0.24.0",
    "pydantic==2.5.0",
    "pytest==7.4.3",
    "httpx==0.25.2",
    "aiosqlite==0.20.0",
    "rbloom>=1.5.2",
    "requests>=2.31.0",
    "pyahocorasick>=2.0.0",
]
```

- [ ] **Step 2: Sync dependencies**

Run: `cd backend && uv sync`
Expected: pyahocorasick resolves and installs; no errors.

- [ ] **Step 3: Verify import**

Run: `cd backend && uv run python -c "import ahocorasick; a = ahocorasick.Automaton(); a.add_word(b'abc', 1); a.make_automaton(); print('AC ready, type:', type(a).__name__)"`
Expected: prints `AC ready, type: Automaton`.

- [ ] **Step 4: Commit**

```bash
git add backend/pyproject.toml backend/uv.lock
git commit -m "build(backend): add pyahocorasick for pattern matching"
```

---

### Task 2: Write failing tests for `parse_clamav_ndb` + `classify_pattern`

**Files:**
- Create: `backend/tests/fixtures/sample.ndb`
- Create: `backend/tests/test_ndb_parser.py`

- [ ] **Step 1: Create the `.ndb` fixture**

Create `backend/tests/fixtures/sample.ndb` with EXACTLY these 7 rows (mix of classifications and target types):

```
# Sample ClamAV .ndb fixture for tests
TestFixed.Pattern.A:0:*:deadbeef
TestFixed.Pattern.B:1:*:cafebabe1234
TestSplit.Pattern.C:0:*:dead*beef
TestSplit.Pattern.D:7:*:ab*cd*ef
TestUnsupported.QQ:0:*:de??beef
TestUnsupported.Range:0:*:de{4}beef
TestSkippedType.GIF:5:*:474946383961
```

Notes:
- `TestSkippedType.GIF` has `target_type=5` (graphics) — parser filters it OUT before classification.
- `TestFixed.*` → classification `fixed`.
- `TestSplit.*` → classification `split` (contains only `*`).
- `TestUnsupported.*` → classification `unsupported` (contains `??` or `{n}`).

- [ ] **Step 2: Write the failing tests**

Create `backend/tests/test_ndb_parser.py`:

```python
from pathlib import Path

from sigdb.patterns import parse_clamav_ndb, classify_pattern


FIXTURES = Path(__file__).parent / "fixtures"


def test_classify_pattern_fixed():
    cls, frags = classify_pattern("deadbeef")
    assert cls == "fixed"
    assert frags == ["deadbeef"]


def test_classify_pattern_split():
    cls, frags = classify_pattern("dead*beef")
    assert cls == "split"
    assert frags == ["dead", "beef"]


def test_classify_pattern_split_three_fragments():
    cls, frags = classify_pattern("ab*cd*ef")
    assert cls == "split"
    assert frags == ["ab", "cd", "ef"]


def test_classify_pattern_unsupported_double_question():
    cls, frags = classify_pattern("de??beef")
    assert cls == "unsupported"
    assert frags == []


def test_classify_pattern_unsupported_braces():
    cls, frags = classify_pattern("de{4}beef")
    assert cls == "unsupported"


def test_classify_pattern_unsupported_alternation():
    cls, frags = classify_pattern("de(aa|bb)beef")
    assert cls == "unsupported"


def test_classify_pattern_odd_length_unsupported():
    # Odd number of hex digits is not a valid byte sequence
    cls, frags = classify_pattern("abc")
    assert cls == "unsupported"


def test_classify_pattern_normalizes_case():
    cls, frags = classify_pattern("DEADBEEF")
    assert cls == "fixed"
    assert frags == ["deadbeef"]


def test_parse_clamav_ndb_filters_target_type():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    # Fixture has 7 rows; GIF row has target_type=5 (filtered out at parse time);
    # remaining 6 rows are returned regardless of classification.
    assert len(sigs) == 6
    names = {s.name for s in sigs}
    assert "TestSkippedType.GIF" not in names


def test_parse_clamav_ndb_emits_correct_classifications():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    by_name = {s.name: s for s in sigs}
    assert by_name["TestFixed.Pattern.A"].classification == "fixed"
    assert by_name["TestFixed.Pattern.B"].classification == "fixed"
    assert by_name["TestSplit.Pattern.C"].classification == "split"
    assert by_name["TestSplit.Pattern.D"].classification == "split"
    assert by_name["TestUnsupported.QQ"].classification == "unsupported"
    assert by_name["TestUnsupported.Range"].classification == "unsupported"


def test_parse_clamav_ndb_decodes_fragments_to_bytes():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    fixed_a = next(s for s in sigs if s.name == "TestFixed.Pattern.A")
    assert fixed_a.fragments == [b"\xde\xad\xbe\xef"]
    split_c = next(s for s in sigs if s.name == "TestSplit.Pattern.C")
    assert split_c.fragments == [b"\xde\xad", b"\xbe\xef"]
```

- [ ] **Step 3: Verify failure**

Run: `cd backend && uv run pytest tests/test_ndb_parser.py -v`
Expected: all 11 tests fail with `ModuleNotFoundError: No module named 'sigdb.patterns'`.

- [ ] **Step 4: Commit**

```bash
git add backend/tests/fixtures/sample.ndb backend/tests/test_ndb_parser.py
git commit -m "test(sigdb): add failing tests for .ndb parser and classifier"
```

---

### Task 3: Implement `parse_clamav_ndb` and `classify_pattern`

**Files:**
- Create: `backend/sigdb/patterns.py` (partial — just classifier + parser; PatternDB comes in Task 5)

- [ ] **Step 1: Write the parser + classifier**

Create `backend/sigdb/patterns.py`:

```python
"""
Aho-Corasick pattern matching over ClamAV .ndb signatures.

Patterns are categorized at build time:
    fixed       — pure hex, becomes a single AC needle
    split       — contains only '*' wildcards; split into N hex fragments,
                  required to appear in increasing offset order at scan time
    unsupported — contains '??', '{n}', alternation, char-class, or negation;
                  skipped with a tracked counter

Target-type filter at parse time: only types {0 any, 1 PE, 7 ASCII text}
are kept, per the project spec's recommendation to bound memory.

Safety: this module handles signatures and bytes-from-disk only; it never
fetches malware samples.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Tuple


_VALID_HEX = re.compile(r"^[0-9a-fA-F]+$")
_UNSUPPORTED = re.compile(r"\?\?|\{|\(|\[|!")
_STAR_SPLITTER = re.compile(r"\*")

_KEPT_TARGET_TYPES = frozenset({0, 1, 7})


@dataclass
class PatternSig:
    """One parsed .ndb row that survived target-type filtering."""

    sig_id: int
    name: str
    target_type: int
    offset_spec: str  # original ClamAV offset string — parsed but unused for now
    raw_pattern: str
    fragments: List[bytes] = field(default_factory=list)
    classification: str = "unsupported"  # "fixed" | "split" | "unsupported"


def classify_pattern(hex_sig: str) -> Tuple[str, List[str]]:
    """
    Classify and split a .ndb hex pattern.

    Returns (classification, hex_fragments) where hex_fragments is a list of
    lowercase hex strings ready to be passed to bytes.fromhex().
    """
    cleaned = hex_sig.replace(" ", "")
    if _UNSUPPORTED.search(cleaned):
        return "unsupported", []
    if "*" not in cleaned:
        if not _VALID_HEX.match(cleaned) or len(cleaned) % 2 != 0:
            return "unsupported", []
        return "fixed", [cleaned.lower()]
    parts = [p for p in _STAR_SPLITTER.split(cleaned) if p]
    if not parts:
        return "unsupported", []
    for p in parts:
        if not _VALID_HEX.match(p) or len(p) % 2 != 0:
            return "unsupported", []
    if len(parts) == 1:
        return "fixed", [parts[0].lower()]
    return "split", [p.lower() for p in parts]


def parse_clamav_ndb(path: Path) -> Iterator[PatternSig]:
    """
    Yield PatternSig for each row of a ClamAV .ndb file that passes the
    target-type filter (0, 1, 7). Rows filtered out by target type are
    silently dropped; rows that pass but contain unsupported wildcards
    are yielded with classification="unsupported".

    .ndb format: MalwareName:TargetType:Offset:HexSig[:MinFL[:MaxFL]]
    """
    sig_id = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(":", 5)
            if len(parts) < 4:
                continue
            name, ttype_str, offset_spec, hex_sig = parts[0], parts[1], parts[2], parts[3]
            try:
                target_type = int(ttype_str)
            except ValueError:
                continue
            if target_type not in _KEPT_TARGET_TYPES:
                continue
            classification, hex_fragments = classify_pattern(hex_sig)
            try:
                fragments = [bytes.fromhex(h) for h in hex_fragments]
            except ValueError:
                # classify_pattern already validated, but be defensive.
                classification = "unsupported"
                fragments = []
            yield PatternSig(
                sig_id=sig_id,
                name=name.strip(),
                target_type=target_type,
                offset_spec=offset_spec.strip(),
                raw_pattern=hex_sig,
                fragments=fragments,
                classification=classification,
            )
            sig_id += 1
```

- [ ] **Step 2: Run the parser tests**

Run: `cd backend && uv run pytest tests/test_ndb_parser.py -v`
Expected: all 11 tests pass.

- [ ] **Step 3: Commit**

```bash
git add backend/sigdb/patterns.py
git commit -m "feat(sigdb): add .ndb parser and pattern classifier"
```

---

### Task 4: Write failing tests for `PatternDB`

**Files:**
- Create: `backend/tests/test_pattern_db.py`

- [ ] **Step 1: Write the tests**

Create `backend/tests/test_pattern_db.py`:

```python
from pathlib import Path

import pytest

from sigdb.patterns import (
    PatternDB,
    PatternSig,
    parse_clamav_ndb,
)


FIXTURES = Path(__file__).parent / "fixtures"


def _sig(sig_id, name, classification, *fragment_hexes):
    return PatternSig(
        sig_id=sig_id,
        name=name,
        target_type=0,
        offset_spec="*",
        raw_pattern="<test>",
        fragments=[bytes.fromhex(h) for h in fragment_hexes],
        classification=classification,
    )


def test_build_from_sigs_indexes_supported_sigs_only():
    db = PatternDB.build([
        _sig(1, "Fixed.A", "fixed", "deadbeef"),
        _sig(2, "Split.B", "split", "dead", "beef"),
        _sig(3, "Unsupported.C", "unsupported"),
    ])
    assert db.size == 2  # unsupported sig is not indexed
    assert db.skipped_count == 1


def test_scan_bytes_finds_fixed_pattern():
    db = PatternDB.build([_sig(1, "Fixed.A", "fixed", "deadbeef")])
    matches = db.scan_bytes(b"\x00\x00\xde\xad\xbe\xef\x99")
    assert len(matches) == 1
    m = matches[0]
    assert m.sig_id == 1
    assert m.name == "Fixed.A"
    assert m.offset == 2  # start of pattern in data


def test_scan_bytes_no_match_when_pattern_absent():
    db = PatternDB.build([_sig(1, "Fixed.A", "fixed", "deadbeef")])
    matches = db.scan_bytes(b"\x00\x11\x22\x33")
    assert matches == []


def test_scan_bytes_split_pattern_requires_ordered_fragments():
    db = PatternDB.build([_sig(1, "Split.B", "split", "dead", "beef")])
    # In-order: 'dead' before 'beef' → matches
    ok = db.scan_bytes(b"\xde\xad\x00\x00\xbe\xef")
    assert len(ok) == 1
    assert ok[0].offset == 0

    # Reverse order: 'beef' before 'dead' → no match
    no = db.scan_bytes(b"\xbe\xef\x00\x00\xde\xad")
    assert no == []


def test_scan_bytes_split_pattern_three_fragments():
    db = PatternDB.build([_sig(1, "Split.C", "split", "aa", "bb", "cc")])
    ok = db.scan_bytes(b"\xaa\x00\xbb\x00\xcc")
    assert len(ok) == 1
    # All three fragments out of order — no match
    no = db.scan_bytes(b"\xcc\xbb\xaa")
    assert no == []
    # Missing one fragment — no match
    missing = db.scan_bytes(b"\xaa\x00\xbb")
    assert missing == []


def test_scan_bytes_returns_multiple_signatures():
    db = PatternDB.build([
        _sig(1, "Fixed.A", "fixed", "deadbeef"),
        _sig(2, "Fixed.B", "fixed", "cafebabe"),
    ])
    matches = db.scan_bytes(b"\xde\xad\xbe\xef____\xca\xfe\xba\xbe")
    names = sorted(m.name for m in matches)
    assert names == ["Fixed.A", "Fixed.B"]


def test_scan_file_reads_disk(tmp_path):
    db = PatternDB.build([_sig(1, "Fixed.A", "fixed", "deadbeef")])
    target = tmp_path / "blob.bin"
    target.write_bytes(b"prefix\xde\xad\xbe\xefsuffix")
    matches = db.scan_file(str(target))
    assert len(matches) == 1
    assert matches[0].offset == len("prefix")


def test_save_and_load_roundtrip(tmp_path):
    db = PatternDB.build([
        _sig(1, "Fixed.A", "fixed", "deadbeef"),
        _sig(2, "Split.B", "split", "dead", "beef"),
        _sig(3, "Unsupported.C", "unsupported"),
    ])
    out = tmp_path / "patterns"
    out.mkdir()
    db.save(out)
    assert (out / "patterns.json").is_file()

    db2 = PatternDB.load(out)
    assert db2.size == 2
    assert db2.skipped_count == 1
    # Functional equivalence after roundtrip
    assert len(db2.scan_bytes(b"\xde\xad\xbe\xef")) == 1


def test_build_from_ndb_fixture_yields_expected_counts():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    db = PatternDB.build(sigs)
    # fixture has 6 sigs that survived target-type filter; of those:
    # 2 fixed + 2 split = 4 indexed; 2 unsupported = skipped
    assert db.size == 4
    assert db.skipped_count == 2


def test_scan_against_fixture_fixed_pattern_hits():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    db = PatternDB.build(sigs)
    matches = db.scan_bytes(b"\xde\xad\xbe\xef")
    assert any(m.name == "TestFixed.Pattern.A" for m in matches)
```

- [ ] **Step 2: Verify failure**

Run: `cd backend && uv run pytest tests/test_pattern_db.py -v`
Expected: 10 failures with `ImportError: cannot import name 'PatternDB' from 'sigdb.patterns'`.

- [ ] **Step 3: Commit**

```bash
git add backend/tests/test_pattern_db.py
git commit -m "test(sigdb): add failing tests for PatternDB build/scan/persist"
```

---

### Task 5: Implement `PatternDB`

**Files:**
- Modify: `backend/sigdb/patterns.py` (append `PatternMatch` dataclass + `PatternDB` class)
- Modify: `backend/sigdb/__init__.py` (re-export)

- [ ] **Step 1: Add `PatternMatch` and `PatternDB` to `backend/sigdb/patterns.py`**

Append to `backend/sigdb/patterns.py` (after the existing parser + classifier code) — leave the existing code intact and add at the bottom:

```python
import json
from typing import Dict, Iterable, List, Optional

import ahocorasick


@dataclass
class PatternMatch:
    sig_id: int
    name: str
    offset: int  # zero-based offset where the (first) fragment starts


class PatternDB:
    """
    Aho-Corasick automaton over .ndb fixed-hex fragments.

    For 'fixed' sigs, any AC hit is a match.
    For 'split' sigs, every fragment must hit AND the hits must be in
    fragment-index order (fragment N's start offset > fragment N-1's start).
    'Unsupported' sigs are NOT indexed and are counted in skipped_count.

    Persistence: patterns.json holds the raw sig list; the automaton is
    rebuilt on load. We deliberately do NOT use Automaton.save() — its
    binary layout isn't reliably portable across pyahocorasick versions.
    """

    def __init__(self) -> None:
        self.automaton = ahocorasick.Automaton()
        self.sigs: Dict[int, PatternSig] = {}
        self.skipped_count: int = 0
        self._finalized: bool = False

    @property
    def size(self) -> int:
        """Number of indexed signatures (excludes unsupported / skipped)."""
        return len(self.sigs)

    @classmethod
    def build(cls, sigs: Iterable[PatternSig]) -> "PatternDB":
        db = cls()
        for sig in sigs:
            if sig.classification == "unsupported":
                db.skipped_count += 1
                continue
            db.sigs[sig.sig_id] = sig
            for idx, frag_bytes in enumerate(sig.fragments):
                if not frag_bytes:
                    continue
                db.automaton.add_word(frag_bytes, (sig.sig_id, idx))
        db.automaton.make_automaton()
        db._finalized = True
        return db

    def scan_bytes(self, data: bytes) -> List[PatternMatch]:
        """Scan a bytes-blob for pattern matches. Returns one match per sig."""
        if not self._finalized:
            raise RuntimeError("PatternDB.scan_bytes called before build()")
        # Collect raw AC hits: sig_id -> [(frag_idx, end_offset)]
        hits: Dict[int, List[tuple]] = {}
        for end_offset, value in self.automaton.iter(data):
            sig_id, frag_idx = value
            hits.setdefault(sig_id, []).append((frag_idx, end_offset))

        matches: List[PatternMatch] = []
        for sig_id, sig_hits in hits.items():
            sig = self.sigs[sig_id]
            if sig.classification == "fixed":
                # First-hit wins. AC's end_offset is the index of the LAST byte
                # of the match (inclusive), so start = end - len + 1.
                _, end = min(sig_hits, key=lambda h: h[1])
                start = end - len(sig.fragments[0]) + 1
                matches.append(PatternMatch(sig_id, sig.name, start))
                continue
            # split — verify fragment ordering
            by_frag: Dict[int, List[int]] = {}
            for frag_idx, end in sig_hits:
                by_frag.setdefault(frag_idx, []).append(end)
            n = len(sig.fragments)
            if any(i not in by_frag for i in range(n)):
                continue
            prev_end = -1
            ordered = True
            first_start: Optional[int] = None
            for i in range(n):
                candidates = [e for e in by_frag[i] if e > prev_end]
                if not candidates:
                    ordered = False
                    break
                end = min(candidates)
                if first_start is None:
                    first_start = end - len(sig.fragments[i]) + 1
                prev_end = end
            if ordered and first_start is not None:
                matches.append(PatternMatch(sig_id, sig.name, first_start))
        return matches

    def scan_file(self, file_path: str, max_bytes: Optional[int] = None) -> List[PatternMatch]:
        """Read file_path (up to max_bytes) and scan with the AC automaton."""
        with open(file_path, "rb") as f:
            data = f.read() if max_bytes is None else f.read(max_bytes)
        return self.scan_bytes(data)

    # ---- Persistence -------------------------------------------------------

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "skipped_count": self.skipped_count,
            "sigs": [
                {
                    "sig_id": s.sig_id,
                    "name": s.name,
                    "target_type": s.target_type,
                    "offset_spec": s.offset_spec,
                    "raw_pattern": s.raw_pattern,
                    "fragments_hex": [b.hex() for b in s.fragments],
                    "classification": s.classification,
                }
                for s in self.sigs.values()
            ],
        }
        (out_dir / "patterns.json").write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, in_dir: Path) -> "PatternDB":
        in_dir = Path(in_dir)
        data = json.loads((in_dir / "patterns.json").read_text())
        sigs: List[PatternSig] = []
        for s in data.get("sigs", []):
            sigs.append(
                PatternSig(
                    sig_id=s["sig_id"],
                    name=s["name"],
                    target_type=s["target_type"],
                    offset_spec=s.get("offset_spec", "*"),
                    raw_pattern=s.get("raw_pattern", ""),
                    fragments=[bytes.fromhex(h) for h in s.get("fragments_hex", [])],
                    classification=s.get("classification", "fixed"),
                )
            )
        db = cls.build(sigs)
        # Preserve skipped count from the saved payload (the sigs we serialize
        # don't include unsupported ones, so .build won't recount them).
        db.skipped_count = int(data.get("skipped_count", 0))
        return db
```

- [ ] **Step 2: Re-export `PatternDB` from `backend/sigdb/__init__.py`**

Replace the existing `backend/sigdb/__init__.py` contents with:

```python
from sigdb.database import SignatureDB
from sigdb.patterns import (
    PatternDB,
    PatternMatch,
    PatternSig,
    classify_pattern,
    parse_clamav_ndb,
)

__all__ = [
    "SignatureDB",
    "PatternDB",
    "PatternMatch",
    "PatternSig",
    "classify_pattern",
    "parse_clamav_ndb",
]
```

- [ ] **Step 3: Run the PatternDB tests**

Run: `cd backend && uv run pytest tests/test_pattern_db.py tests/test_ndb_parser.py -v`
Expected: all 21 tests pass.

- [ ] **Step 4: Commit**

```bash
git add backend/sigdb/patterns.py backend/sigdb/__init__.py
git commit -m "feat(sigdb): implement PatternDB with Aho-Corasick + split-fragment ordering"
```

---

### Task 6: Implement `fetch_clamav_ndb.py`

**Files:**
- Create: `backend/scripts/fetch_clamav_ndb.py`

- [ ] **Step 1: Implement the fetch script**

Create `backend/scripts/fetch_clamav_ndb.py`:

```python
"""
Fetch ClamAV's main.cvd and extract main.ndb (byte-pattern signatures).

Requires the `clamav` package (provides `freshclam` and `sigtool`):
    sudo apt-get install clamav clamav-freshclam   # Debian/Ubuntu
    brew install clamav                            # macOS

Usage:
    uv run python -m scripts.fetch_clamav_ndb --output backend/data/raw/main.ndb

The script:
  1. Runs `freshclam` to download the latest main.cvd (signatures only).
  2. Runs `sigtool -u main.cvd` to unpack it.
  3. Copies the extracted main.ndb to the requested location.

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


def _ensure_tools_exist() -> str | None:
    missing = [t for t in ("freshclam", "sigtool") if shutil.which(t) is None]
    if missing:
        return (
            f"ERROR: missing required tools: {', '.join(missing)}\n"
            "Install ClamAV:\n"
            "    sudo apt-get install clamav clamav-freshclam   # Debian/Ubuntu\n"
            "    brew install clamav                            # macOS"
        )
    return None


def fetch_and_extract_ndb(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        subprocess.run(
            ["freshclam", "--datadir", str(tmp_path), "--quiet"],
            check=True,
        )
        main_cvd = tmp_path / "main.cvd"
        if not main_cvd.is_file():
            raise FileNotFoundError(f"freshclam did not produce {main_cvd}")
        subprocess.run(
            ["sigtool", "-u", str(main_cvd)],
            check=True,
            cwd=tmp_path,
        )
        extracted = tmp_path / "main.ndb"
        if not extracted.is_file():
            raise FileNotFoundError(f"sigtool did not produce {extracted}")
        shutil.copy2(extracted, out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch ClamAV main.ndb")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    err = _ensure_tools_exist()
    if err:
        print(err, file=sys.stderr)
        return 1

    result = fetch_and_extract_ndb(args.output)
    size = os.path.getsize(result)
    print(f"Extracted {size:,} bytes to {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Smoke-test help text**

Run: `cd backend && uv run python -m scripts.fetch_clamav_ndb --help`
Expected: argparse usage prints without error.

- [ ] **Step 3: Smoke-test the missing-tool path** (only if ClamAV is not installed locally; harmless if it is)

Run: `cd backend && uv run python -c "
from scripts.fetch_clamav_ndb import _ensure_tools_exist
import shutil
print('freshclam present:', shutil.which('freshclam') is not None)
print('sigtool present:', shutil.which('sigtool') is not None)
print('ensure_tools_exist returned:', _ensure_tools_exist())
"`
Expected: prints a clear message if tools are missing, or `None` if both are installed.

- [ ] **Step 4: Commit**

```bash
git add backend/scripts/fetch_clamav_ndb.py
git commit -m "feat(sigdb): add fetch_clamav_ndb CLI to extract main.ndb"
```

---

### Task 7: Extend `builder` and `build_sigdb` CLI for `.ndb`

**Files:**
- Modify: `backend/sigdb/builder.py`
- Modify: `backend/scripts/build_sigdb.py`
- Modify: `backend/tests/test_signature_db.py` (add 2 builder tests for ndb integration)

- [ ] **Step 1: Add a failing test for the ndb-integrated builder**

Append to `backend/tests/test_signature_db.py`:

```python
def test_build_signature_db_loads_patterns_from_ndb(tmp_path):
    db, pattern_db = build_signature_db(
        mb_csv=None,
        clamav_hdb=None,
        ndb_path=FIXTURES / "sample.ndb",
        out_dir=tmp_path / "sigdb",
    )
    # SignatureDB returned as before
    assert db.size >= 1
    # PatternDB returned as second tuple element
    assert pattern_db is not None
    assert pattern_db.size == 4  # 2 fixed + 2 split from fixture
    # Persistence wrote patterns.json alongside hashes.json
    assert (tmp_path / "sigdb" / "patterns.json").is_file()


def test_build_signature_db_seeds_patterns_from_signatures_json(tmp_path):
    # Even without an .ndb file, the legacy signatures.json hex_patterns
    # should be loaded into PatternDB so demo backward-compat works.
    db, pattern_db = build_signature_db(
        mb_csv=None, clamav_hdb=None, ndb_path=None,
        out_dir=tmp_path / "sigdb",
    )
    assert pattern_db is not None
    # signatures.json has 5 hex patterns (e.g. "504b0304", "583521402124", etc.)
    assert pattern_db.size >= 1
```

Run: `cd backend && uv run pytest tests/test_signature_db.py -v -k "patterns"`
Expected: failures because the builder doesn't yet return a tuple and doesn't accept `ndb_path`.

- [ ] **Step 2: Update `backend/sigdb/builder.py`**

Replace the current `build_signature_db` function with the following extended version (also add the `_iter_pattern_seed_entries` helper). Keep the existing `_iter_seed_entries` function unchanged.

```python
"""
Orchestrate building a SignatureDB + PatternDB from multiple sources.

Sources (all optional except the EICAR seed):
    - signatures.json — legacy SHA256 hashes AND hex_patterns
    - Canonical EICAR — always seeded into SignatureDB
    - MalwareBazaar CSV — SHA256+MD5+name
    - ClamAV main.hdb  — MD5-only (filtered out for Plan 1)
    - ClamAV main.ndb  — byte patterns for PatternDB (NEW in Plan 2)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Dict, Any, Tuple

from sigdb.database import SignatureDB
from sigdb.patterns import PatternDB, PatternSig, classify_pattern, parse_clamav_ndb
from scripts.fetch_malwarebazaar import parse_malwarebazaar_csv
from scripts.fetch_clamav import parse_clamav_hdb

EICAR_CANONICAL_SHA256 = (
    "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
)


def _iter_seed_entries(signatures_json: Optional[Path]) -> Iterable[Dict[str, Any]]:
    """SHA256 hash seed entries. Same as Plan 1."""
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
        if not sha or len(sha) != 64:
            continue
        yield {
            "sha256": sha.lower(),
            "md5": None,
            "name": sig.get("name", "Unknown"),
            "source": "seed",
        }


def _iter_pattern_seed_entries(signatures_json: Optional[Path]) -> Iterable[PatternSig]:
    """Seed PatternSig entries from signatures.json hex_pattern fields."""
    if signatures_json is None or not signatures_json.is_file():
        return
    data = json.loads(signatures_json.read_text())
    sig_id = 1_000_000  # high IDs to avoid collision with .ndb-derived IDs
    for sig in data.get("signatures", []):
        pattern = sig.get("hex_pattern")
        if not pattern:
            continue
        classification, hex_fragments = classify_pattern(pattern)
        try:
            fragments = [bytes.fromhex(h) for h in hex_fragments]
        except ValueError:
            continue
        yield PatternSig(
            sig_id=sig_id,
            name=sig.get("name", "Unknown"),
            target_type=0,
            offset_spec="*",
            raw_pattern=pattern,
            fragments=fragments,
            classification=classification,
        )
        sig_id += 1


def build_signature_db(
    mb_csv: Optional[Path] = None,
    clamav_hdb: Optional[Path] = None,
    ndb_path: Optional[Path] = None,
    signatures_json: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Tuple[SignatureDB, PatternDB]:
    """
    Build (and optionally persist) both a SignatureDB (hashes) and a
    PatternDB (byte patterns). Returns the tuple (sigdb, pattern_db).
    """
    if signatures_json is None:
        default = Path(__file__).resolve().parent.parent / "signatures.json"
        signatures_json = default if default.is_file() else None

    def hash_entries():
        yield from _iter_seed_entries(signatures_json)
        if mb_csv is not None and mb_csv.is_file():
            yield from parse_malwarebazaar_csv(mb_csv)
        if clamav_hdb is not None and clamav_hdb.is_file():
            for row in parse_clamav_hdb(clamav_hdb):
                if row["sha256"] is None:
                    continue
                yield row

    def pattern_sigs():
        yield from _iter_pattern_seed_entries(signatures_json)
        if ndb_path is not None and ndb_path.is_file():
            yield from parse_clamav_ndb(ndb_path)

    sigdb = SignatureDB.build(hash_entries())
    pattern_db = PatternDB.build(pattern_sigs())

    if out_dir is not None:
        sigdb.save(out_dir)
        pattern_db.save(out_dir)
    return sigdb, pattern_db
```

**IMPORTANT:** This changes the return type of `build_signature_db` from `SignatureDB` to `Tuple[SignatureDB, PatternDB]`. The existing Plan 1 tests in `test_signature_db.py` call this function and assert on the returned object's `.size` etc. Update those tests to unpack the tuple.

- [ ] **Step 3: Update existing Plan 1 builder tests to unpack the tuple**

In `backend/tests/test_signature_db.py`, find the existing tests `test_build_signature_db_combines_seed_and_sources`, `test_build_signature_db_works_without_clamav`, and `test_build_signature_db_works_with_only_seed`. Update the `db = build_signature_db(...)` line in each to `db, _ = build_signature_db(...)` (we ignore the pattern_db return value in those tests).

- [ ] **Step 4: Update `backend/scripts/build_sigdb.py`**

Replace the existing CLI body with:

```python
"""
Build the persisted SignatureDB + PatternDB from raw sources.

Usage:
    uv run python -m scripts.build_sigdb \\
        --mb-csv backend/data/raw/malwarebazaar.csv \\
        --clamav-hdb backend/data/raw/main.hdb \\
        --clamav-ndb backend/data/raw/main.ndb \\
        --output backend/data/sigdb

Any flag may be omitted; the build always seeds canonical EICAR plus the
SHA256 hashes and hex_patterns from signatures.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sigdb.builder import build_signature_db


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Sentinel signature DB")
    parser.add_argument("--mb-csv", type=Path, default=None)
    parser.add_argument("--clamav-hdb", type=Path, default=None)
    parser.add_argument("--clamav-ndb", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "sigdb",
    )
    args = parser.parse_args()

    sigdb, pattern_db = build_signature_db(
        mb_csv=args.mb_csv,
        clamav_hdb=args.clamav_hdb,
        ndb_path=args.clamav_ndb,
        out_dir=args.output,
    )
    print(
        f"Built SignatureDB ({sigdb.size:,} hashes) + "
        f"PatternDB ({pattern_db.size:,} patterns, {pattern_db.skipped_count:,} skipped) "
        f"→ {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run the full signature_db test suite**

Run: `cd backend && uv run pytest tests/test_signature_db.py tests/test_ndb_parser.py tests/test_pattern_db.py -v`
Expected: all tests pass. New: `test_build_signature_db_loads_patterns_from_ndb`, `test_build_signature_db_seeds_patterns_from_signatures_json`. Existing tests unpack the tuple correctly.

- [ ] **Step 6: Smoke-test the CLI**

Run: `cd backend && uv run python -m scripts.build_sigdb --output /tmp/sigdb_smoke2 --clamav-ndb tests/fixtures/sample.ndb`
Expected: prints `Built SignatureDB (N hashes) + PatternDB (M patterns, K skipped) → /tmp/sigdb_smoke2`. Verify `ls /tmp/sigdb_smoke2` shows `hashes.json`, `hashes.bloom`, `patterns.json`. Clean up: `rm -rf /tmp/sigdb_smoke2`.

- [ ] **Step 7: Commit**

```bash
git add backend/sigdb/builder.py backend/scripts/build_sigdb.py backend/tests/test_signature_db.py
git commit -m "feat(sigdb): wire .ndb patterns into builder and CLI"
```

---

### Task 8: SQLite migration — add `detection_offset` column

**Files:**
- Modify: `backend/db.py`
- Modify: `backend/tests/test_db_migration.py`

- [ ] **Step 1: Extend the migration test**

Append to `backend/tests/test_db_migration.py`:

```python
def test_init_db_adds_detection_offset_to_legacy_threats():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        # Simulate a DB that has detection_layer + hash_md5 (post-Plan 1) but
        # NOT detection_offset (pre-Plan 2)
        conn = sqlite3.connect(db_path)
        conn.executescript("""
            CREATE TABLE scans (id TEXT PRIMARY KEY, directory_path TEXT NOT NULL,
                status TEXT NOT NULL, scan_start_time TEXT NOT NULL,
                scan_end_time TEXT, total_files_scanned INTEGER, threats_found INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE threats (id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id TEXT NOT NULL, file_path TEXT NOT NULL, file_size_bytes INTEGER,
                threat_level TEXT NOT NULL, detection_reason TEXT, hash_sha256 TEXT,
                hash_md5 TEXT, detection_layer TEXT, detected_timestamp TEXT);
            CREATE TABLE scan_summaries (scan_id TEXT PRIMARY KEY,
                critical_count INTEGER DEFAULT 0, high_count INTEGER DEFAULT 0,
                medium_count INTEGER DEFAULT 0, low_count INTEGER DEFAULT 0,
                info_count INTEGER DEFAULT 0);
        """)
        conn.commit()
        conn.close()

        original = db_module.DB_PATH
        db_module.DB_PATH = db_path
        try:
            db_module.init_db()
            conn = sqlite3.connect(db_path)
            cols = [r[1] for r in conn.execute("PRAGMA table_info(threats)")]
            assert "detection_offset" in cols
            conn.close()
        finally:
            db_module.DB_PATH = original
    finally:
        os.unlink(db_path)


def test_add_threat_persists_detection_offset():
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
                file_path="/tmp/sample/blob.bin",
                file_size_bytes=100,
                threat_level="high",
                detection_reason="Pattern match: TestFixed.A at offset 12",
                hash_sha256=None,
                hash_md5=None,
                detection_layer="L4",
                detection_offset=12,
            )
            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT detection_layer, detection_offset FROM threats WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            assert row == ("L4", 12)
            conn.close()
        finally:
            db_module.DB_PATH = original
    finally:
        os.unlink(db_path)
```

Run: `cd backend && uv run pytest tests/test_db_migration.py -v -k "offset"`
Expected: 2 failures (missing column / `add_threat` rejects kwarg).

- [ ] **Step 2: Update `backend/db.py`**

Inside `init_db()`, after the existing `_ensure_column` calls for `detection_layer` and `hash_md5`, add:

```python
        _ensure_column(cursor, "threats", "detection_offset", "INTEGER")
```

Then extend `add_threat()` to accept `detection_offset`:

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
    detection_offset: Optional[int] = None,
) -> None:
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
                               detection_offset, detected_timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (scan_id, file_path, file_size_bytes, threat_level, detection_reason,
              hash_sha256, hash_md5, detection_layer, detection_offset,
              datetime.utcnow().isoformat()))

        cursor.execute(f"""
            UPDATE scan_summaries
            SET {threat_level}_count = {threat_level}_count + 1
            WHERE scan_id = ?
        """, (scan_id,))
```

Also update `get_scan_by_id` so its threats SELECT includes the new column:

```python
        cursor.execute("""
            SELECT file_path, file_size_bytes, threat_level, detection_reason,
                   hash_sha256, hash_md5, detection_layer, detection_offset,
                   detected_timestamp
            FROM threats
            WHERE scan_id = ?
            ORDER BY detected_timestamp DESC
        """, (scan_id,))
```

- [ ] **Step 3: Run all tests**

Run: `cd backend && uv run pytest tests/ -q 2>&1 | tail -10`
Expected: only the pre-existing `test_malicious_keyword` fails; everything else green.

- [ ] **Step 4: Commit**

```bash
git add backend/db.py backend/tests/test_db_migration.py
git commit -m "feat(db): add detection_offset column with idempotent migration"
```

---

### Task 9: Update Pydantic models for `detection_offset`

**Files:**
- Modify: `backend/models.py`

- [ ] **Step 1: Add the field to `ThreatResult` and `StreamThreatEvent`**

In `backend/models.py`, update both classes to add:

```python
    detection_offset: Optional[int] = None
```

After the existing `detection_layer` field. So the final shape of `ThreatResult` should be:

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
    detection_offset: Optional[int] = None
    detected_timestamp: datetime
```

Apply the same single-line addition to `StreamThreatEvent`.

- [ ] **Step 2: Verify import**

Run: `cd backend && uv run python -c "from models import ThreatResult, StreamThreatEvent; t = ThreatResult(file_path='x', file_size_bytes=1, threat_level='high', detection_reason='r', detected_timestamp='2026-05-27T00:00:00'); print(t.detection_offset)"`
Expected: prints `None`.

- [ ] **Step 3: Commit**

```bash
git add backend/models.py
git commit -m "feat(models): add detection_offset to threat models"
```

---

### Task 10: Write failing scanner integration tests for `PatternDB`

**Files:**
- Modify: `backend/tests/test_scanner.py` (append to bottom)

- [ ] **Step 1: Append the new tests**

Append to `backend/tests/test_scanner.py`:

```python
from sigdb.patterns import PatternDB, PatternSig
from sigdb.database import SignatureDB


def _make_pattern_sigdb_files(tmp_path, hash_entries, pattern_sigs):
    """Persist both SignatureDB + PatternDB under one directory."""
    sigdb = SignatureDB.build(hash_entries)
    pattern_db = PatternDB.build(pattern_sigs)
    out = tmp_path / "sigdb"
    sigdb.save(out)
    pattern_db.save(out)
    return out


def test_scanner_detects_pattern_match_via_pattern_db(tmp_path):
    # Empty hash entries (no L3 match), one pattern that matches the test file.
    sigdb_dir = _make_pattern_sigdb_files(
        tmp_path,
        hash_entries=[],
        pattern_sigs=[
            PatternSig(
                sig_id=1,
                name="TestPattern.Hello",
                target_type=0,
                offset_spec="*",
                raw_pattern="68656c6c6f",  # "hello"
                fragments=[b"hello"],
                classification="fixed",
            )
        ],
    )
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "greeting.txt").write_bytes(b"a quick hello, world")

    scanner = DirectoryScanner(
        signatures_path="signatures.json",
        sigdb_path=str(sigdb_dir),
    )
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["detection_layer"] == "L4"
    assert t["detection_offset"] == len(b"a quick ")
    assert "TestPattern.Hello" in t["detection_reason"]
    assert t["threat_level"] == "high"


def test_scanner_pattern_db_misses_clean_file(tmp_path):
    sigdb_dir = _make_pattern_sigdb_files(
        tmp_path,
        hash_entries=[],
        pattern_sigs=[
            PatternSig(
                sig_id=1, name="X", target_type=0, offset_spec="*",
                raw_pattern="deadbeef",
                fragments=[b"\xde\xad\xbe\xef"], classification="fixed",
            )
        ],
    )
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "clean.txt").write_bytes(b"nothing suspicious here")

    scanner = DirectoryScanner(
        signatures_path="signatures.json",
        sigdb_path=str(sigdb_dir),
    )
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert threats == []
```

- [ ] **Step 2: Verify failure**

Run: `cd backend && uv run pytest tests/test_scanner.py::test_scanner_detects_pattern_match_via_pattern_db -v`
Expected: failure — likely `KeyError: 'detection_offset'` (scanner doesn't emit the field yet) or assertion fail on `detection_layer == "L4"`.

- [ ] **Step 3: Commit**

```bash
git add backend/tests/test_scanner.py
git commit -m "test(scanner): add failing tests for PatternDB-backed L4 detection"
```

---

### Task 11: Wire `PatternDB` into `DirectoryScanner` Layer 4

**Files:**
- Modify: `backend/scanner.py`

- [ ] **Step 1: Update `DirectoryScanner.__init__` to also load `PatternDB`**

In `backend/scanner.py`, modify the `__init__` so that after the existing SignatureDB load block, you ALSO try to load PatternDB:

```python
    def __init__(
        self,
        signatures_path: str = "signatures.json",
        sigdb_path: Optional[str] = None,
    ):
        self.db = SignatureDatabase(signatures_path)
        self.sigdb: Optional["SignatureDB"] = None
        self.pattern_db: Optional["PatternDB"] = None
        sigdb_dir = sigdb_path or os.path.join(os.path.dirname(__file__), "data", "sigdb")
        try:
            from sigdb.database import SignatureDB
            if os.path.isdir(sigdb_dir) and os.path.isfile(os.path.join(sigdb_dir, "hashes.json")):
                self.sigdb = SignatureDB.load(sigdb_dir)
        except Exception:
            self.sigdb = None
        try:
            from sigdb.patterns import PatternDB
            if os.path.isdir(sigdb_dir) and os.path.isfile(os.path.join(sigdb_dir, "patterns.json")):
                self.pattern_db = PatternDB.load(sigdb_dir)
        except Exception:
            self.pattern_db = None
```

- [ ] **Step 2: Replace the Layer 4 block in `scan_directory`**

Find the existing L4 block (currently uses `self.db.find_by_pattern(hex_data)`). Replace it entirely with:

```python
                        # L4 — Aho-Corasick pattern matches (with legacy fallback)
                        if self.pattern_db is not None:
                            try:
                                matches = self.pattern_db.scan_file(file_path)
                            except Exception:
                                matches = []
                            if matches:
                                # Use the earliest match
                                first = min(matches, key=lambda m: m.offset)
                                threat_dict = {
                                    "file_path": file_path,
                                    "file_size_bytes": file_size,
                                    "threat_level": "high",
                                    "detection_reason": f"Pattern match: {first.name} at offset {first.offset}",
                                    "hash_sha256": file_hash,
                                    "hash_md5": None,
                                    "detection_layer": "L4",
                                    "detection_offset": first.offset,
                                    "signature_id": None,
                                }
                                threats.append(threat_dict)
                                if on_threat:
                                    on_threat(threat_dict)
                                continue
                        # Legacy fallback for hosts without a built pattern_db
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
                                "detection_offset": None,
                                "signature_id": sig["id"],
                            }
                            threats.append(threat_dict)
                            if on_threat:
                                on_threat(threat_dict)
```

Also update the L1/L2/L3 threat dicts to include `"detection_offset": None` so the field is always present in every threat dict. Add the line right after `"detection_layer": "L1"`, `"L2"`, `"L3"` in each of the four existing blocks (L1, L2, L3 SignatureDB-match, L3 legacy-fallback).

- [ ] **Step 3: Run scanner tests**

Run: `cd backend && uv run pytest tests/test_scanner.py -v`
Expected: 9 tests pass (7 from before + 2 new from Task 10).

- [ ] **Step 4: Run full suite**

Run: `cd backend && uv run pytest tests/ -q 2>&1 | tail -5`
Expected: 1 pre-existing failure, everything else green.

- [ ] **Step 5: Commit**

```bash
git add backend/scanner.py
git commit -m "feat(scanner): wire PatternDB into Layer 4 (with legacy fallback)"
```

---

### Task 12: Propagate `detection_offset` through `main.py` and `get_scan_by_id`

**Files:**
- Modify: `backend/main.py`
- Modify: `backend/tests/test_api.py`

- [ ] **Step 1: Update `on_threat` in `main.py`**

Find the `on_threat(threat: dict)` function inside `scan_directory_stream`. Update:

```python
    def on_threat(threat: dict) -> None:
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
                detection_offset=threat.get("detection_offset"),
            )
        except Exception:
            logger.exception("Failed to persist threat")
        push_event({
            "type": "threat",
            "file_path": threat["file_path"],
            "file_size_bytes": threat["file_size_bytes"],
            "threat_level": threat["threat_level"],
            "detection_reason": threat["detection_reason"],
            "hash_sha256": threat.get("hash_sha256"),
            "hash_md5": threat.get("hash_md5"),
            "detection_layer": threat.get("detection_layer"),
            "detection_offset": threat.get("detection_offset"),
            "detected_timestamp": datetime.utcnow().isoformat(),
        })
```

- [ ] **Step 2: Update the `complete` event payload**

In the same handler, find the `"complete"` event's `threats` list comprehension and add `"detection_offset": t.get("detection_offset")` to each entry.

- [ ] **Step 3: Update the `get_scan` handler in `main.py`**

Find where `ThreatResult` is constructed from the dict returned by `get_scan_by_id`. Add `detection_offset=threat.get("detection_offset")` to the constructor call.

- [ ] **Step 4: Add an API integration test**

Append to `backend/tests/test_api.py`:

```python
def test_scan_threat_event_includes_detection_offset_for_l4():
    # Use a pattern that's present in signatures.json so the legacy fallback
    # OR the seeded PatternDB catches it. The "MZ" prefix triggers L2 magic
    # bytes first; use an L4-only pattern by writing PNG header bytes deep
    # in the file.
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "blob.bin")
        # Skip the first few bytes so L2 magic-bytes doesn't fire, then drop
        # a PNG header (89504e47 is in signatures.json as Ransomware.Crypto.C).
        with open(path, "wb") as f:
            f.write(b"\x00\x00\x00\x00" + b"\x89\x50\x4e\x47")

        response = client.post("/scan", json={"directory_path": tmpdir})
        assert response.status_code == 200
        events = _parse_ndjson(response)
        threats = [e for e in events if e.get("type") == "threat"]
        assert len(threats) >= 1
        t = threats[0]
        # detection_offset MAY be None for legacy fallback, but the key must
        # be present so consumers can rely on a stable shape.
        assert "detection_offset" in t
```

- [ ] **Step 5: Run API tests**

Run: `cd backend && uv run pytest tests/test_api.py -v`
Expected: all pass including the new test.

- [ ] **Step 6: Commit**

```bash
git add backend/main.py backend/tests/test_api.py
git commit -m "feat(api): propagate detection_offset through streaming + DB read"
```

---

### Task 13: End-to-end check with real `.ndb` patterns

- [ ] **Step 1: Rebuild the persisted sigdb against the fixture .ndb**

Run: `cd backend && uv run python -m scripts.build_sigdb --output data/sigdb --clamav-ndb tests/fixtures/sample.ndb`
Expected: prints `Built SignatureDB (N hashes) + PatternDB (M patterns, K skipped) → data/sigdb`. `ls data/sigdb` shows `hashes.json`, `hashes.bloom`, `patterns.json`.

- [ ] **Step 2: Start backend**

Run: `cd backend && uv run python main.py > /tmp/sentinel_backend.log 2>&1 &`
Then poll readiness:
```bash
for i in {1..20}; do curl -s http://localhost:8000/health > /dev/null 2>&1 && break; sleep 0.5; done
```

- [ ] **Step 3: Create a test scan target with an `.ndb` pattern**

```bash
mkdir -p /tmp/sentinel_scan_demo
printf 'prefix\xde\xad\xbe\xefsuffix' > /tmp/sentinel_scan_demo/test_blob.bin
```

- [ ] **Step 4: Scan it via the API**

```bash
curl -s -X POST http://localhost:8000/scan \
  -H 'Content-Type: application/json' \
  -d '{"directory_path": "/tmp/sentinel_scan_demo"}' > /tmp/scan_response2.ndjson
python3 -c "
import json
events = [json.loads(l) for l in open('/tmp/scan_response2.ndjson') if l.strip()]
for e in events:
    if e.get('type') == 'threat':
        print(f'file: {e[\"file_path\"]}')
        print(f'  detection_layer: {e[\"detection_layer\"]}')
        print(f'  detection_offset: {e[\"detection_offset\"]}')
        print(f'  reason: {e[\"detection_reason\"]}')
"
```

Expected output: 1 threat with `detection_layer: L4`, `detection_offset: 6` (length of "prefix"), and reason containing `TestFixed.Pattern.A`.

- [ ] **Step 5: Confirm demo EICAR still detected (L3 must still work)**

```bash
curl -s -X POST http://localhost:8000/scan \
  -H 'Content-Type: application/json' \
  -d '{"directory_path": "/home/stanley/sentinel-scanner/demo"}' > /tmp/scan_eicar.ndjson
python3 -c "
import json
events = [json.loads(l) for l in open('/tmp/scan_eicar.ndjson') if l.strip()]
threats = [e for e in events if e.get('type') == 'threat']
assert len(threats) == 1, f'expected 1 threat, got {len(threats)}'
assert threats[0]['detection_layer'] == 'L3', threats[0]
print('EICAR still detected at L3 ✓')
"
```

- [ ] **Step 6: Stop backend & clean up**

```bash
pkill -f "uvicorn|backend/main.py" || true
sleep 1
rm -rf /tmp/sentinel_scan_demo /tmp/scan_response2.ndjson /tmp/scan_eicar.ndjson
```

- [ ] **Step 7: Confirm clean git state** (no commits required — verification only)

Run: `git status backend/data` → should show nothing (gitignored).

---

### Task 14: Update README with `.ndb` setup

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Extend the Signature Database section**

In `README.md`, find the `## Signature Database` section (added in Plan 1). After step 4 (`uv run python -m scripts.fetch_clamav --output data/raw/main.hdb`) and before step 5 (`build_sigdb`), insert a new step:

```markdown
# 4b. (Optional) Fetch ClamAV main.ndb (~5-10 MB; byte patterns, never malware)
uv run python -m scripts.fetch_clamav_ndb --output data/raw/main.ndb
```

Then update step 5 (the build_sigdb invocation) to include `--clamav-ndb`:

```bash
# 5. Build the persisted SignatureDB + PatternDB
uv run python -m scripts.build_sigdb \
    --mb-csv data/raw/malwarebazaar.csv \
    --clamav-hdb data/raw/main.hdb \
    --clamav-ndb data/raw/main.ndb \
    --output data/sigdb
```

Finally, append a new subsection at the END of the Signature Database section (just before `## Demo`):

````markdown
### Pattern wildcards

Layer 4 uses Aho-Corasick over ClamAV `.ndb` byte patterns. The current implementation supports:

- **Fixed hex patterns** — loaded directly into the automaton.
- **`*` wildcard** — pattern split on `*` into fragments; fragments must appear in order in the scanned file.

Patterns containing `??`, `{n}`, `{n-m}`, alternation `(aa|bb)`, character classes `[aa-bb]`, or negation `!aa` are **skipped** at build time and counted in `PatternDB.skipped_count`. ClamAV target-type filter is `{0 any, 1 PE, 7 ASCII text}` to keep memory bounded.
````

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: document .ndb fetch step and wildcard scope"
```

---

### Task 15: Final verification & PR-ready state

- [ ] **Step 1: Run the full backend test suite**

Run: `cd backend && uv run pytest tests/ -v`
Expected: count test passes. Pre-existing `test_malicious_keyword` should still fail; everything else passes.

- [ ] **Step 2: Run frontend build sanity check** (if applicable)

Run: `cd frontend && npm run build`
Expected: build succeeds (frontend doesn't yet display `detection_offset` but Pydantic-emitted JSON with extra keys is harmless).

- [ ] **Step 3: Confirm git status clean and review the branch diff**

Run: `git status && git log --oneline main..HEAD && git diff --stat main...HEAD`
Expected: clean tree; ~14-15 commits on the branch; diff confined to `backend/sigdb/`, `backend/scripts/`, `backend/tests/`, `backend/scanner.py`, `backend/db.py`, `backend/models.py`, `backend/main.py`, `backend/pyproject.toml`, `backend/uv.lock`, `README.md`.

- [ ] **Step 4: (Optional) Open a PR**

Do NOT push automatically. Only when the user says "ship it":

```bash
git push -u origin feat/aho-corasick-pattern-matching
gh pr create --title "feat: Aho-Corasick pattern matching (Plan 2 of 4)" --body "$(cat <<'EOF'
## Summary
- New PatternDB class (Aho-Corasick automaton over ClamAV .ndb fixed-hex fragments).
- `*` wildcard supported via split-and-verify; `??`/`{n}`/alternation/etc. skipped with counter.
- Reproducible fetch_clamav_ndb.py extracts main.ndb.
- Scanner Layer 4 now uses PatternDB.scan_file (legacy hex substring kept as fallback).
- SQLite gains detection_offset via idempotent migration.
- API surfaces detection_offset in streaming and historical reads.

## Test plan
- [ ] cd backend && uv run pytest tests/ -v — all green except pre-existing test_malicious_keyword
- [ ] Build sigdb with fixture .ndb: uv run python -m scripts.build_sigdb --output data/sigdb --clamav-ndb tests/fixtures/sample.ndb
- [ ] Scan a file containing deadbeef bytes — verify detection_layer: L4 and detection_offset populated
- [ ] Scan demo/ — verify EICAR still detected at L3 (no L3 regression)
EOF
)"
```

---

## Self-Review Notes

- **Spec coverage:**
  - "Aho-Corasick over `.ndb`" → Tasks 3, 5, 11. ✓
  - "Support `??`, `{n}`, `*` wildcards" → Partial: only `*` is supported; `??` and `{n}` are classified as `unsupported` and documented in README. **Deviation from spec, with rationale (complexity bound).** Recorded in README's "Pattern wildcards" subsection.
  - "Target types 0/1/7" → Task 3 (`_KEPT_TARGET_TYPES = {0, 1, 7}`). ✓
  - "Document which subset implemented" → Task 14 README update. ✓
  - "AC scans whole file once in O(n + matches)" → Task 5 uses single `Automaton.iter()` per file. ✓
  - "Restrict to target types 0/1/7" → Filtered at parse-time. ✓
  - "Don't hardcode signature counts" → Build script prints actual counts. ✓
  - "Safety: never download live malware" → Documented in `fetch_clamav_ndb.py` and README. ✓

- **Type consistency:** `PatternMatch` has `sig_id`, `name`, `offset`. `PatternDB` has `build`, `scan_bytes`, `scan_file`, `save`, `load`, `size`, `skipped_count`. Build orchestrator returns `Tuple[SignatureDB, PatternDB]` (this is a breaking change to Plan 1's tests, addressed in Task 7 Step 3). ✓

- **Migration safety:** `init_db()` ALTER TABLE ADD COLUMN is idempotent. Existing rows get NULL `detection_offset`. ✓

- **Backward compat:** The legacy `SignatureDatabase.find_by_pattern` fallback in scanner.py covers the case where someone runs the backend without rebuilding `data/sigdb/` after the upgrade. The legacy 5 hex patterns in `signatures.json` still match via that path. ✓

- **Out-of-scope items intentionally deferred:**
  - `??` and `{n}` wildcard support — would require dispatch from AC to per-pattern regex; complex enough to warrant its own plan.
  - `SignatureDatabase` class retirement — separate cleanup plan.
  - Streaming scan for huge files — Plan 5 (performance).
  - Frontend display of `detection_offset` — separate plan.

- **Plan 1 ripples that Plan 2 surfaces:**
  - `build_signature_db()` return type changed from `SignatureDB` to `Tuple[SignatureDB, PatternDB]`. Task 7 Step 3 updates the 3 existing Plan 1 tests that called it.
  - Scanner threat dicts now uniformly include `detection_offset` (None for L1/L2/L3). All downstream code handles `None` via `.get()` — consistent with how `hash_md5` was added in Plan 1.
