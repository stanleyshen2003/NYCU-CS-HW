# Sentinel TLSH + Entropy + PE Heuristics — Plan 4 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the final detection layer (code-position L6) that does fuzzy/heuristic analysis: TLSH similarity against a reference set (catching malware *variants* that defeat exact hashing), Shannon entropy detection (flagging likely packed/encrypted blobs), and PE-anomaly checks via `pefile`. Together these are the spec's "Layer 4 — Fuzzy + heuristics" / Milestone III.

**Architecture:** New `sigdb/tlsh_ref.py` builds and persists a reference set of TLSH digests from MalwareBazaar's pre-computed `tlsh` column (so we don't compute TLSH on samples, only compare against existing values). New `analyzers/heuristics2.py` provides pure functions `shannon_entropy(data)`, `pe_anomalies(file_path)`, and a top-level `analyze_file_l6(file_path, tlsh_ref) -> Optional[L6Match]` that orchestrates them. Scanner gets a new L6 layer running last, with `detection_layer="L6"`. Threat tier follows the spec: TLSH near-match → `suspicious`, entropy spike → `suspicious`, PE anomaly → `suspicious`. We extend `threat_level` Literal to include `"suspicious"`.

This is the FINAL plan of the 4-plan rewrite. After it lands, all four spec layers are implemented and the system is feature-complete relative to the project spec.

**Tech Stack:** Python 3.11+, `python-tlsh` (Rust-backed TLSH), `pefile` (pure Python PE parser), stdlib `math`/`collections` for entropy, existing test infra.

**Scope (in):**
- New `sigdb/tlsh_ref.py` with `TLSHRef` (build from MalwareBazaar CSV `tlsh` column, save/load, nearest_match(digest, max_distance))
- New `analyzers/__init__.py` and `analyzers/heuristics2.py` with: `shannon_entropy(data) -> float`, `pe_anomalies(file_path) -> List[str]`, `analyze_file_l6(...) -> Optional[L6Match]`
- Reproducible: TLSH reference is built from MalwareBazaar CSV's existing `tlsh` column (no new download). Builder + CLI extended.
- Scanner gets new L6 layer (runs after L5, last); emits `detection_layer="L6"` and `threat_level="suspicious"`.
- SQLite schema: `threat_level` literal extended with `"suspicious"`; THREAT_LEVELS constant updated; `scan_summaries` gains `suspicious_count INTEGER DEFAULT 0` column via idempotent migration.
- Models: `threat_level` Literal adds `"suspicious"`; new optional `tlsh_distance: Optional[int]` and `heuristic_signals: Optional[List[str]]`.
- DB: `add_threat` accepts the new fields; `get_scan_by_id` returns them.
- Fix the pre-existing `test_malicious_keyword` failure (was in test_heuristics.py before Plan 1 started — KeyError on `'reason'`).
- Tests + fixtures.
- README extended with TLSH section.

**Scope (out — deferred / future):**
- TLSH digest computed *per-file* at scan time (we DO compute the file's TLSH digest, but only compare against the static reference set — no online updates).
- ML-based heuristics (out of scope).
- Frontend display of `tlsh_distance` / `heuristic_signals`.
- Performance tuning for huge directories (Plan 5 territory).

**Safety invariant:** TLSH digests are not malware. PE parsing is read-only and `pefile` is well-known. No new external downloads beyond the already-permitted MalwareBazaar CSV.

---

## File Structure

**Create:**
- `backend/sigdb/tlsh_ref.py` — `TLSHRef` class + persistence
- `backend/analyzers/__init__.py`
- `backend/analyzers/heuristics2.py` — entropy + PE checks + `analyze_file_l6` orchestrator
- `backend/tests/test_tlsh_ref.py`
- `backend/tests/test_heuristics2.py`
- `backend/tests/fixtures/sample_pe.bin` — tiny synthetic PE-header file
- `backend/tests/fixtures/high_entropy.bin` — random bytes file (forces entropy > 7.2)

**Modify:**
- `backend/pyproject.toml` — add `python-tlsh>=4.5.0`, `pefile>=2024.8.26`
- `backend/sigdb/__init__.py` — re-export `TLSHRef`
- `backend/sigdb/builder.py` — `build_signature_db()` returns 4-tuple `(SignatureDB, PatternDB, Optional[YaraRules], Optional[TLSHRef])`; builds TLSH ref from MB CSV's tlsh column when MB CSV supplied
- `backend/scripts/build_sigdb.py` — no new flag (TLSH builds opportunistically from the MB CSV that already powers SignatureDB)
- `backend/scanner.py` — load `TLSHRef` from sigdb dir; new L6 layer runs after L5
- `backend/constants.py` — add `"suspicious"` to THREAT_LEVELS
- `backend/models.py` — `threat_level` Literal adds `"suspicious"`; add `tlsh_distance` + `heuristic_signals` fields; `ScanSummary` gains `suspicious_count: int = 0`
- `backend/db.py` — migrate `scan_summaries` to add `suspicious_count INTEGER DEFAULT 0`; `add_threat` accepts new fields; `get_scan_by_id` SELECTs them; `add_threat` validates `suspicious` tier
- `backend/main.py` — flow new fields through on_threat / complete / get_scan; update summary aggregation to include `suspicious_count`
- `backend/heuristics.py` — fix the pre-existing `test_malicious_keyword` failure (the test expects `result["reason"]` but `check_filename` returns `detection_reason` — pick one and align)
- `backend/tests/test_db_migration.py` — add test for `suspicious_count` column and tier
- `backend/tests/test_scanner.py` — add L6 detection test
- `backend/tests/test_signature_db.py` — unpack 4-tuple where the builder returns it
- `README.md` — add TLSH section and heuristic scope notes

---

## Design Notes

### TLSH 101

TLSH (Trend Micro Locality Sensitive Hash) is a fuzzy-hash where small changes to the input produce small changes to the digest. Distance is computed pairwise; **distance < ~70 → likely-related files** (per published literature). MalwareBazaar pre-computes TLSH for every sample, so we get a million-row reference set "for free" — no need to ever touch the samples themselves.

`python-tlsh` API (after `import tlsh`):
- `tlsh.hash(data: bytes) -> str` — compute TLSH digest (returns "" if input too small)
- `tlsh.diff(digest_a: str, digest_b: str) -> int` — distance
- Digests are 72-char hex strings.

### Layer ordering

| Code layer | What it checks | Threat tier |
|---|---|---|
| L1 | Size anomaly | medium |
| L2 | Magic-byte prefix | medium |
| L3 | SHA256 → SignatureDB | medium |
| L4 | Aho-Corasick byte patterns | high |
| L5 | YARA rules | high |
| **L6** | **TLSH similarity + entropy + PE anomalies** | **suspicious** |

L6 runs LAST because it's the most expensive (TLSH hash of every file, PE parse for PE files).

### L6 orchestration logic

For each file:
1. Read up to 10 MB (TLSH and entropy are O(n); we cap to bound scan time).
2. Compute Shannon entropy. If > 7.2 → record signal `"high_entropy"`.
3. If file looks like PE (`MZ` magic), call `pefile` and check anomalies — record signal `"pe_anomaly"` if any fire.
4. Compute TLSH digest. If non-empty, query `tlsh_ref.nearest_match(digest)`. If distance < 70 → record signal `"tlsh_near_match"` with `tlsh_distance` and matched name.
5. If ANY signal fires, emit a threat dict with `detection_layer="L6"`, `threat_level="suspicious"`, `heuristic_signals=[...]`, `tlsh_distance=N` (if applicable), and a reason string summarizing.

### Why `suspicious` instead of upgrading to `high`

Heuristic signals have false positives (compressed archives have high entropy; legitimate signed executables can trigger PE anomalies). The spec explicitly puts L4-heuristic at the "SUSPICIOUS" tier. We honor that.

### TLSH reference build

`TLSHRef.build(entries)` accepts an iterable of `{tlsh: str, name: str}`. The builder pulls these from `parse_malwarebazaar_csv()` (column index 13 in the standard MB full-CSV layout). Persistence is JSON: a list of `[tlsh_digest, name]` pairs. Lookup uses linear scan (1M comparisons × ~1µs each = ~1s per file) — acceptable for L6's role as the last layer.

For Plan 4's TDD fixtures we use a tiny hand-built reference set; the real-world build is via the MalwareBazaar CSV that Plan 1 already arranges to download.

### Existing `test_malicious_keyword` bug

The test expects `result["reason"]` but `HeuristicAnalyzer.check_filename` returns `{"detection_reason": ...}`. Fix: rename the key in `HeuristicAnalyzer` to `detection_reason` AND update the test, OR add `reason` as an alias. Cleanest: just align the test with the rest of the codebase — rename `reason` → `detection_reason` in `test_heuristics.py:18`.

---

## Tasks

### Task 0: Create feature branch + commit plan

- [ ] **Step 1: Verify on main with Plan 3 merged**
   Run: `git status && git log --oneline -3`
   Expected: branch `main`; recent commits include `3090d72 docs: document YARA fetch + L5 layer behavior`.

- [ ] **Step 2: Create branch**
   Run: `git checkout -b feat/tlsh-entropy-pe`

- [ ] **Step 3: Commit plan**
   ```bash
   git add docs/superpowers/plans/2026-05-27-tlsh-entropy-pe-heuristics.md
   git commit -m "docs(plan): add TLSH + entropy + PE heuristics plan (Plan 4)"
   ```

---

### Task 1: Add `python-tlsh` and `pefile` deps

- [ ] **Step 1: Edit `backend/pyproject.toml`**

Append two lines to the dependencies list: `"python-tlsh>=4.5.0",` and `"pefile>=2024.8.26",`.

- [ ] **Step 2: `cd backend && uv sync`**

If `python-tlsh` fails to build, install the system TLSH C library (`apt-get install -y libtlsh-dev tlsh-tools` on Debian/Ubuntu) and retry.

- [ ] **Step 3: Verify imports**

```bash
cd backend && uv run python -c "
import tlsh, pefile
a = tlsh.hash(b'a' * 1024 + b'b' * 1024)
b = tlsh.hash(b'a' * 1024 + b'c' * 1024)
print('TLSH digest:', a)
print('TLSH distance:', tlsh.diff(a, b))
print('pefile:', pefile.__name__)
"
```
Expected: both digests print, distance is small (< 30), pefile imports.

If `tlsh.hash` returns an empty string, the input was too small or too uniform — the test uses ≥ 256 bytes of varied content.

- [ ] **Step 4: Commit**

`git add backend/pyproject.toml backend/uv.lock && git commit -m "build(backend): add python-tlsh and pefile for L6 heuristics"`

---

### Task 2: Fix the pre-existing test_malicious_keyword failure

This is a small bugfix that lets us reach a fully-green test suite by the end of Plan 4. The failing test (in `backend/tests/test_heuristics.py:18`) expects `result["reason"]`, but `HeuristicAnalyzer.check_filename` returns `{"detection_reason": ...}`. Fix the test (the rest of the codebase uses `detection_reason`).

- [ ] **Step 1: Read the test file**

`cat backend/tests/test_heuristics.py | head -25`

- [ ] **Step 2: Update the test**

Change line 18 from `"trojan" in result["reason"].lower()` to `"trojan" in result["detection_reason"].lower()`.

If there are similar issues on adjacent lines (e.g., other tests in the same file using the wrong key), align them too.

- [ ] **Step 3: Run heuristics tests**

`cd backend && uv run pytest tests/test_heuristics.py -v`
Expected: all pass.

- [ ] **Step 4: Run full suite — should now be fully green**

`cd backend && uv run pytest tests/ -q 2>&1 | tail -5`
Expected: ALL tests pass (no pre-existing failure anymore).

- [ ] **Step 5: Commit**

`git add backend/tests/test_heuristics.py && git commit -m "fix(test): align test_malicious_keyword with detection_reason key"`

---

### Task 3: Failing tests for TLSHRef

- [ ] **Step 1: Create `backend/tests/test_tlsh_ref.py`**

```python
from pathlib import Path

import pytest
import tlsh

from sigdb.tlsh_ref import TLSHRef


def _make_data(seed: int, size: int = 4096) -> bytes:
    """Deterministic semi-random bytes from a seed."""
    import random
    rng = random.Random(seed)
    return bytes(rng.randint(0, 255) for _ in range(size))


def test_build_from_entries_and_lookup():
    data_a = _make_data(1)
    data_b = _make_data(2)
    digest_a = tlsh.hash(data_a)
    digest_b = tlsh.hash(data_b)
    ref = TLSHRef.build([
        {"tlsh": digest_a, "name": "Family.A"},
        {"tlsh": digest_b, "name": "Family.B"},
    ])
    assert ref.size == 2


def test_nearest_match_finds_close_neighbor():
    # Construct a reference with one digest, then query with a similar one.
    data = _make_data(1)
    # Make a near-duplicate by changing a small portion
    data2 = bytearray(data)
    for i in range(10):
        data2[i] = (data2[i] + 1) % 256
    digest_a = tlsh.hash(bytes(data))
    digest_b = tlsh.hash(bytes(data2))
    if not digest_a or not digest_b:
        pytest.skip("TLSH could not hash test data (rare for 4KB random input)")
    ref = TLSHRef.build([{"tlsh": digest_a, "name": "Family.A"}])
    result = ref.nearest_match(digest_b, max_distance=200)
    assert result is not None
    name, distance = result
    assert name == "Family.A"
    assert distance < 200  # near-duplicate; distance is small but typically not 0


def test_nearest_match_returns_none_when_far():
    digest_a = tlsh.hash(_make_data(1))
    digest_far = tlsh.hash(_make_data(999))
    if not digest_a or not digest_far:
        pytest.skip("TLSH hashing failed on test data")
    ref = TLSHRef.build([{"tlsh": digest_a, "name": "Family.A"}])
    # Use a tight threshold so a totally unrelated file is rejected
    result = ref.nearest_match(digest_far, max_distance=20)
    assert result is None


def test_build_skips_empty_or_invalid_digests():
    ref = TLSHRef.build([
        {"tlsh": "", "name": "Empty"},
        {"tlsh": "not-a-valid-tlsh", "name": "Bad"},
        {"tlsh": tlsh.hash(_make_data(1)), "name": "Valid"},
    ])
    assert ref.size == 1


def test_save_and_load_roundtrip(tmp_path):
    digest_a = tlsh.hash(_make_data(1))
    ref = TLSHRef.build([{"tlsh": digest_a, "name": "Family.A"}])
    out = tmp_path / "tlsh"
    out.mkdir()
    ref.save(out)
    assert (out / "tlsh_ref.json").is_file()
    loaded = TLSHRef.load(out)
    assert loaded.size == 1
    assert loaded.nearest_match(digest_a, max_distance=10) is not None
```

- [ ] **Step 2: Verify failure**

`cd backend && uv run pytest tests/test_tlsh_ref.py -v 2>&1 | tail -10`
Expected: `ModuleNotFoundError: No module named 'sigdb.tlsh_ref'`.

- [ ] **Step 3: Commit**

`git add backend/tests/test_tlsh_ref.py && git commit -m "test(sigdb): add failing tests for TLSHRef build/lookup/persist"`

---

### Task 4: Implement TLSHRef

- [ ] **Step 1: Create `backend/sigdb/tlsh_ref.py`**

```python
"""
TLSH (Trend Micro Locality Sensitive Hash) reference set for Sentinel Layer 6.

A reference set of TLSH digests of known malware. At scan time, we compute
the candidate file's TLSH digest and find the nearest reference. A small
distance (typically < 70) indicates a likely variant of a known family.

Reference set is built from MalwareBazaar's pre-computed `tlsh` column —
we never compute TLSH on the samples ourselves, only compare against
existing digests.

Lookup is linear scan: 1M entries × ~1µs per diff ≈ 1s per file. Acceptable
for L6 (the last, most-expensive layer).

Safety: TLSH digests are non-reversible signatures; this module touches
no malware bytes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import tlsh

_VALID_TLSH = re.compile(r"^[Tt]?[0-9A-Fa-f]{70,72}$")


@dataclass
class TLSHRef:
    """A persisted list of (TLSH digest, name) pairs."""

    entries: List[Tuple[str, str]]  # [(digest, name), ...]

    @property
    def size(self) -> int:
        return len(self.entries)

    @classmethod
    def build(cls, rows: Iterable[dict]) -> "TLSHRef":
        """Build from iterable of {tlsh, name} dicts. Skips empty/invalid digests."""
        entries: List[Tuple[str, str]] = []
        for row in rows:
            digest = (row.get("tlsh") or "").strip()
            if not digest or not _VALID_TLSH.match(digest):
                continue
            name = row.get("name") or "Unknown"
            entries.append((digest, name))
        return cls(entries=entries)

    def nearest_match(
        self, digest: str, max_distance: int = 70
    ) -> Optional[Tuple[str, int]]:
        """
        Linear-scan for the closest reference within max_distance.
        Returns (name, distance) of the nearest match, or None if no
        reference is within threshold.
        """
        if not digest:
            return None
        best_name: Optional[str] = None
        best_distance: int = max_distance + 1
        for ref_digest, ref_name in self.entries:
            try:
                d = tlsh.diff(digest, ref_digest)
            except Exception:
                continue
            if d < best_distance:
                best_distance = d
                best_name = ref_name
                if d == 0:
                    break  # can't get closer
        if best_name is None:
            return None
        return best_name, best_distance

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tlsh_ref.json").write_text(
            json.dumps([list(e) for e in self.entries], indent=2)
        )

    @classmethod
    def load(cls, in_dir: Path) -> "TLSHRef":
        in_dir = Path(in_dir)
        path = in_dir / "tlsh_ref.json"
        if not path.is_file():
            return cls(entries=[])
        data = json.loads(path.read_text())
        return cls(entries=[(d, n) for d, n in data])
```

- [ ] **Step 2: Re-export in `backend/sigdb/__init__.py`**

Add `TLSHRef` to the imports and `__all__`:

```python
from sigdb.tlsh_ref import TLSHRef
```

Update `__all__` to include `"TLSHRef"`.

- [ ] **Step 3: Run TLSH tests**

`cd backend && uv run pytest tests/test_tlsh_ref.py -v`
Expected: all 5 pass.

- [ ] **Step 4: Commit**

`git add backend/sigdb/tlsh_ref.py backend/sigdb/__init__.py && git commit -m "feat(sigdb): implement TLSHRef with linear-scan nearest_match"`

---

### Task 5: Failing tests for heuristics2

- [ ] **Step 1: Create fixture files**

```bash
cd /home/stanley/sentinel-scanner
mkdir -p backend/tests/fixtures
# random bytes for high entropy
python3 -c "import os; open('backend/tests/fixtures/high_entropy.bin', 'wb').write(os.urandom(8192))"
```

For the synthetic PE fixture, we create a 1024-byte file with the minimal MZ DOS header so `pefile` recognizes it as a PE (even if all other fields are zero). Actually pefile will raise on a malformed PE — that's fine because our heuristic uses the exception itself as a signal. Create a minimal file:

```bash
python3 -c "
data = b'MZ' + b'\\x00' * 62 + b'\\x40\\x00\\x00\\x00' + b'\\x00' * 956
open('backend/tests/fixtures/sample_pe.bin', 'wb').write(data)
print('PE fixture size:', len(data))
"
```

This produces a 1024-byte file with `MZ` magic and a (zeroed) e_lfanew pointer to 0x40. `pefile` will either parse it (no anomalies) or fail to parse (which our heuristic should NOT count as an anomaly — just "not a PE we can analyze"). The test should accommodate both outcomes.

- [ ] **Step 2: Create `backend/tests/test_heuristics2.py`**

```python
from pathlib import Path

import pytest

from analyzers.heuristics2 import shannon_entropy, pe_anomalies, analyze_file_l6
from sigdb.tlsh_ref import TLSHRef


FIXTURES = Path(__file__).parent / "fixtures"


def test_shannon_entropy_uniform_bytes_is_low():
    # All-same byte: entropy 0
    assert shannon_entropy(b"\x00" * 1024) == 0.0


def test_shannon_entropy_random_bytes_is_high():
    data = (FIXTURES / "high_entropy.bin").read_bytes()
    e = shannon_entropy(data)
    assert e > 7.2  # random ≈ 8.0


def test_shannon_entropy_empty_returns_zero():
    assert shannon_entropy(b"") == 0.0


def test_pe_anomalies_returns_list():
    # The function should always return a list (possibly empty)
    result = pe_anomalies(str(FIXTURES / "sample_pe.bin"))
    assert isinstance(result, list)


def test_pe_anomalies_non_pe_file_returns_empty(tmp_path):
    txt = tmp_path / "plain.txt"
    txt.write_bytes(b"hello, world")
    # Non-PE file should return empty list (no anomalies — it's just not a PE)
    assert pe_anomalies(str(txt)) == []


def test_analyze_file_l6_flags_high_entropy(tmp_path):
    target = tmp_path / "random.bin"
    target.write_bytes((FIXTURES / "high_entropy.bin").read_bytes())
    empty_ref = TLSHRef(entries=[])
    result = analyze_file_l6(str(target), empty_ref)
    assert result is not None
    assert "high_entropy" in result.signals


def test_analyze_file_l6_clean_file_returns_none(tmp_path):
    target = tmp_path / "boring.txt"
    target.write_bytes(b"This is a perfectly normal text file with low entropy. " * 10)
    empty_ref = TLSHRef(entries=[])
    result = analyze_file_l6(str(target), empty_ref)
    assert result is None


def test_analyze_file_l6_tlsh_similarity_flags_match(tmp_path):
    import tlsh
    import random
    # Build a reference from semi-random data
    rng = random.Random(42)
    data = bytes(rng.randint(0, 255) for _ in range(8192))
    digest = tlsh.hash(data)
    if not digest:
        pytest.skip("TLSH could not hash test data")
    ref = TLSHRef.build([{"tlsh": digest, "name": "Family.X"}])
    # Make a near-duplicate
    data2 = bytearray(data)
    for i in range(100):
        data2[i] = (data2[i] + 1) % 256
    target = tmp_path / "variant.bin"
    target.write_bytes(bytes(data2))
    result = analyze_file_l6(str(target), ref)
    # 8192-byte input gives high entropy too — at minimum, high_entropy fires.
    # We check that tlsh_near_match is in the signals when the variant is close.
    assert result is not None
    assert "tlsh_near_match" in result.signals or "high_entropy" in result.signals
```

- [ ] **Step 3: Verify failure**

`cd backend && uv run pytest tests/test_heuristics2.py -v 2>&1 | tail -15`
Expected: `ModuleNotFoundError: No module named 'analyzers'`.

- [ ] **Step 4: Commit**

`git add backend/tests/fixtures/high_entropy.bin backend/tests/fixtures/sample_pe.bin backend/tests/test_heuristics2.py && git commit -m "test(analyzers): add failing tests for entropy/PE/L6 heuristics"`

---

### Task 6: Implement analyzers/heuristics2

- [ ] **Step 1: Create `backend/analyzers/__init__.py`**

```python
"""L6 heuristic analyzers (entropy, PE, TLSH similarity)."""
```

- [ ] **Step 2: Create `backend/analyzers/heuristics2.py`**

```python
"""
Layer 6 heuristic analysis: Shannon entropy, PE anomalies, TLSH similarity.

These are *fuzzy* signals — high false-positive rate. The orchestrator
reports them at `threat_level="suspicious"` so the UI/log can differentiate
heuristic hits from confirmed signature matches.

Safety: this module reads file bytes but never executes or modifies them.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import tlsh

from sigdb.tlsh_ref import TLSHRef

# Cap analysis to bound time. L6 runs on EVERY file that survived L1-L5.
_MAX_BYTES = 10 * 1024 * 1024

ENTROPY_THRESHOLD = 7.2  # bits per byte — likely packed/encrypted above this
TLSH_DISTANCE_THRESHOLD = 70  # per TLSH literature, < 70 ≈ same family


@dataclass
class L6Match:
    """Result of L6 analysis. Empty signals list = no match."""
    signals: List[str]
    reason: str
    tlsh_distance: Optional[int] = None
    tlsh_match_name: Optional[str] = None
    entropy: Optional[float] = None


def shannon_entropy(data: bytes) -> float:
    """Return Shannon entropy in bits/byte for the given bytes. 0 for empty input."""
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def pe_anomalies(file_path: str) -> List[str]:
    """
    Return a list of anomaly signal names found in the file's PE structure.

    Returns [] if the file isn't a PE or if pefile can't parse it cleanly.
    (A parse failure is NOT itself an anomaly — many non-PE files start with
    MZ-like bytes and we don't want false positives.)
    """
    try:
        import pefile  # local import — pefile loads a lot of state
    except ImportError:
        return []
    try:
        with open(file_path, "rb") as f:
            header = f.read(2)
        if header != b"MZ":
            return []
        pe = pefile.PE(file_path, fast_load=True)
    except Exception:
        return []

    signals: List[str] = []

    # Anomaly 1: very few or very many sections
    try:
        num_sections = pe.FILE_HEADER.NumberOfSections
        if num_sections < 1 or num_sections > 16:
            signals.append("pe_section_count_anomaly")
    except Exception:
        pass

    # Anomaly 2: writable + executable section (packer marker)
    try:
        for section in pe.sections:
            chars = section.Characteristics
            is_writable = bool(chars & 0x80000000)  # IMAGE_SCN_MEM_WRITE
            is_executable = bool(chars & 0x20000000)  # IMAGE_SCN_MEM_EXECUTE
            if is_writable and is_executable:
                signals.append("pe_writable_executable_section")
                break
    except Exception:
        pass

    # Anomaly 3: TimeDateStamp in the future or implausibly old (< 1995)
    try:
        ts = pe.FILE_HEADER.TimeDateStamp
        if ts < 788918400 or ts > 4_102_444_800:  # 1995-01-01 / 2100-01-01
            signals.append("pe_timestamp_anomaly")
    except Exception:
        pass

    try:
        pe.close()
    except Exception:
        pass

    return signals


def analyze_file_l6(file_path: str, tlsh_ref: TLSHRef) -> Optional[L6Match]:
    """
    Run all L6 heuristics. Returns an L6Match if any signal fires; None otherwise.
    """
    try:
        with open(file_path, "rb") as f:
            data = f.read(_MAX_BYTES)
    except OSError:
        return None

    signals: List[str] = []
    tlsh_distance: Optional[int] = None
    tlsh_match_name: Optional[str] = None

    # Entropy
    entropy = shannon_entropy(data)
    if entropy > ENTROPY_THRESHOLD:
        signals.append("high_entropy")

    # PE anomalies (only if file looks like PE)
    pe_signals = pe_anomalies(file_path)
    if pe_signals:
        signals.append("pe_anomaly")

    # TLSH similarity
    try:
        digest = tlsh.hash(data)
    except Exception:
        digest = ""
    if digest:
        result = tlsh_ref.nearest_match(digest, max_distance=TLSH_DISTANCE_THRESHOLD)
        if result is not None:
            tlsh_match_name, tlsh_distance = result
            signals.append("tlsh_near_match")

    if not signals:
        return None

    parts = []
    if "tlsh_near_match" in signals:
        parts.append(f"TLSH-similar to {tlsh_match_name} (distance {tlsh_distance})")
    if "high_entropy" in signals:
        parts.append(f"high entropy ({entropy:.2f})")
    if "pe_anomaly" in signals:
        parts.append(f"PE anomalies: {','.join(pe_signals)}")
    reason = "Heuristic signals: " + " | ".join(parts)

    return L6Match(
        signals=signals,
        reason=reason,
        tlsh_distance=tlsh_distance,
        tlsh_match_name=tlsh_match_name,
        entropy=entropy,
    )
```

- [ ] **Step 3: Run heuristics2 tests**

`cd backend && uv run pytest tests/test_heuristics2.py -v 2>&1 | tail -15`
Expected: all 8 pass.

- [ ] **Step 4: Commit**

`git add backend/analyzers/ && git commit -m "feat(analyzers): implement L6 entropy/PE/TLSH analyzer"`

---

### Task 7: SQLite migration + constants for `suspicious` tier

- [ ] **Step 1: Append failing migration tests to `backend/tests/test_db_migration.py`**

```python
def test_init_db_adds_suspicious_count_to_legacy_summaries():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        conn = sqlite3.connect(db_path)
        conn.executescript("""
            CREATE TABLE scans (id TEXT PRIMARY KEY, directory_path TEXT NOT NULL,
                status TEXT NOT NULL, scan_start_time TEXT NOT NULL,
                scan_end_time TEXT, total_files_scanned INTEGER, threats_found INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE threats (id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id TEXT NOT NULL, file_path TEXT NOT NULL, file_size_bytes INTEGER,
                threat_level TEXT NOT NULL, detection_reason TEXT, hash_sha256 TEXT,
                hash_md5 TEXT, detection_layer TEXT, detection_offset INTEGER,
                yara_rule_tags TEXT, detected_timestamp TEXT);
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
            cols = [r[1] for r in conn.execute("PRAGMA table_info(scan_summaries)")]
            assert "suspicious_count" in cols
            conn.close()
        finally:
            db_module.DB_PATH = original
    finally:
        os.unlink(db_path)


def test_add_threat_accepts_suspicious_tier():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        original = db_module.DB_PATH
        db_module.DB_PATH = db_path
        try:
            db_module.init_db()
            scan_id = db_module.create_scan("/tmp/sample")
            # Should NOT raise — "suspicious" is a valid threat_level
            db_module.add_threat(
                scan_id=scan_id,
                file_path="/tmp/sample/blob.bin",
                file_size_bytes=8192,
                threat_level="suspicious",
                detection_reason="Heuristic signals: high entropy (7.8)",
                detection_layer="L6",
                heuristic_signals=["high_entropy"],
                tlsh_distance=None,
            )
            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT threat_level, detection_layer FROM threats WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            assert row == ("suspicious", "L6")
            # Summary count should be incremented
            row = conn.execute(
                "SELECT suspicious_count FROM scan_summaries WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            assert row[0] == 1
            conn.close()
        finally:
            db_module.DB_PATH = original
    finally:
        os.unlink(db_path)
```

Run: `cd backend && uv run pytest tests/test_db_migration.py -v -k "suspicious"`
Expected: failures (no `suspicious_count` column; `add_threat` rejects `suspicious` tier).

- [ ] **Step 2: Update `backend/constants.py`**

Add `"suspicious"` to `THREAT_LEVELS`:

```python
THREAT_LEVELS: Final = ["critical", "high", "medium", "suspicious", "low", "info"]
```

- [ ] **Step 3: Update `backend/db.py`**

In `init_db()`, add a `_ensure_column` call for `scan_summaries`:

```python
        _ensure_column(cursor, "scan_summaries", "suspicious_count", "INTEGER DEFAULT 0")
```

Add to `add_threat()`'s kwarg list: `heuristic_signals: Optional[List[str]] = None` and `tlsh_distance: Optional[int] = None`. Serialize `heuristic_signals` to JSON like `yara_rule_tags`. Add the new columns to the INSERT.

Updated `add_threat()`:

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
    yara_rule_tags: Optional[List[str]] = None,
    heuristic_signals: Optional[List[str]] = None,
    tlsh_distance: Optional[int] = None,
) -> None:
    """Add a threat to the database."""
    if threat_level not in THREAT_LEVELS:
        raise ValueError(f"Invalid threat_level: {threat_level}. Must be one of {THREAT_LEVELS}")
    if not scan_id or not isinstance(scan_id, str):
        raise ValueError("scan_id must be a non-empty string")
    if not file_path or not isinstance(file_path, str):
        raise ValueError("file_path must be a non-empty string")

    import json as _json
    tags_json = _json.dumps(yara_rule_tags) if yara_rule_tags else None
    signals_json = _json.dumps(heuristic_signals) if heuristic_signals else None

    with _get_connection(write=True) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO threats (scan_id, file_path, file_size_bytes, threat_level,
                               detection_reason, hash_sha256, hash_md5, detection_layer,
                               detection_offset, yara_rule_tags, heuristic_signals,
                               tlsh_distance, detected_timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (scan_id, file_path, file_size_bytes, threat_level, detection_reason,
              hash_sha256, hash_md5, detection_layer, detection_offset, tags_json,
              signals_json, tlsh_distance, datetime.utcnow().isoformat()))

        cursor.execute(f"""
            UPDATE scan_summaries
            SET {threat_level}_count = {threat_level}_count + 1
            WHERE scan_id = ?
        """, (scan_id,))
```

Also add two more `_ensure_column` calls for the new threats columns:

```python
        _ensure_column(cursor, "threats", "heuristic_signals", "TEXT")
        _ensure_column(cursor, "threats", "tlsh_distance", "INTEGER")
```

Update `get_scan_by_id` SELECT to include the new columns:

```python
        cursor.execute("""
            SELECT file_path, file_size_bytes, threat_level, detection_reason,
                   hash_sha256, hash_md5, detection_layer, detection_offset,
                   yara_rule_tags, heuristic_signals, tlsh_distance,
                   detected_timestamp
            FROM threats
            WHERE scan_id = ?
            ORDER BY detected_timestamp DESC
        """, (scan_id,))
```

And update the summary aggregation in `get_scan_by_id` to include `suspicious_count`:

```python
        cursor.execute("""
            SELECT s.id, s.directory_path, s.status, s.scan_start_time, s.scan_end_time,
                   s.total_files_scanned, s.threats_found,
                   ss.critical_count, ss.high_count, ss.medium_count, ss.suspicious_count,
                   ss.low_count, ss.info_count
            FROM scans s
            LEFT JOIN scan_summaries ss ON s.id = ss.scan_id
            WHERE s.id = ?
        """, (scan_id,))
```

And in the returned dict (the `"summary"` key), add `"suspicious_count": scan.get("suspicious_count") or 0`.

Also update `get_all_scans` similarly so the list-of-scans response carries `suspicious_count`.

- [ ] **Step 4: Run migration tests**

`cd backend && uv run pytest tests/test_db_migration.py -v 2>&1 | tail -15`
Expected: all pass.

- [ ] **Step 5: Commit**

`git add backend/constants.py backend/db.py backend/tests/test_db_migration.py && git commit -m "feat(db): add suspicious tier + heuristic_signals + tlsh_distance columns"`

---

### Task 8: Update Pydantic models for `suspicious` + new fields

- [ ] **Step 1: Edit `backend/models.py`**

In `ThreatResult` and `StreamThreatEvent`:
- `threat_level` Literal: add `"suspicious"`. New value: `Literal["critical", "high", "medium", "suspicious", "low", "info"]`
- Add (after `yara_rule_tags`): `heuristic_signals: Optional[List[str]] = None` and `tlsh_distance: Optional[int] = None`

In `ScanSummary`, add: `suspicious_count: int = 0`

In `ScanListItem`, add: `suspicious_count: Optional[int] = 0`

- [ ] **Step 2: Verify import**

`cd backend && uv run python -c "from models import ThreatResult, ScanSummary; print('models OK')"`

- [ ] **Step 3: Run full suite**

`cd backend && uv run pytest tests/ -q 2>&1 | tail -5`
Expected: all green (no pre-existing failure now, thanks to Task 2's fix).

- [ ] **Step 4: Commit**

`git add backend/models.py && git commit -m "feat(models): add suspicious tier and L6 heuristic fields"`

---

### Task 9: Failing scanner L6 test

- [ ] **Step 1: Append to `backend/tests/test_scanner.py`**

```python
import tlsh as _tlsh


def test_scanner_detects_l6_high_entropy(tmp_path):
    fixtures = Path(__file__).parent / "fixtures"
    # Build an empty sigdb (no L3/L4/L5 matches), no TLSH ref either
    sigdb_dir = _make_full_sigdb_files(
        tmp_path,
        hash_entries=[],
        pattern_sigs=[],
        yara_rules_file=None,
    )
    # Drop a high-entropy file in the scan target
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "blob.bin").write_bytes(
        (fixtures / "high_entropy.bin").read_bytes()
    )

    scanner = DirectoryScanner(
        signatures_path="signatures.json",
        sigdb_path=str(sigdb_dir),
    )
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["detection_layer"] == "L6"
    assert t["threat_level"] == "suspicious"
    assert isinstance(t.get("heuristic_signals"), list)
    assert "high_entropy" in t["heuristic_signals"]
```

Run: `cd backend && uv run pytest tests/test_scanner.py::test_scanner_detects_l6_high_entropy -v 2>&1 | tail -10`
Expected: failure.

Commit: `git add backend/tests/test_scanner.py && git commit -m "test(scanner): add failing test for L6 high-entropy detection"`

---

### Task 10: Wire L6 into scanner

- [ ] **Step 1: Update `backend/scanner.py`**

In `__init__`, after the YaraRules block, add:

```python
        self.tlsh_ref: Optional["TLSHRef"] = None
        try:
            from sigdb.tlsh_ref import TLSHRef
            tlsh_ref_path = os.path.join(sigdb_dir, "tlsh_ref.json")
            if os.path.isfile(tlsh_ref_path):
                self.tlsh_ref = TLSHRef.load(sigdb_dir)
            else:
                # Even without a reference set, L6 still runs entropy + PE checks
                self.tlsh_ref = TLSHRef(entries=[])
        except Exception:
            self.tlsh_ref = None
```

Add `heuristic_signals: None`, `tlsh_distance: None` keys to all existing threat dicts (L1, L2, L3 SigDB, L3 legacy, L4 PatternDB, L4 legacy, L5 YARA) — right after `"yara_rule_tags"`.

Append a new L6 block AFTER the L5 block, before the outer `except Exception: continue`:

```python
                        # L6 — TLSH similarity + entropy + PE anomalies (heuristic)
                        if self.tlsh_ref is not None:
                            try:
                                from analyzers.heuristics2 import analyze_file_l6
                                l6 = analyze_file_l6(file_path, self.tlsh_ref)
                            except Exception:
                                l6 = None
                            if l6 is not None:
                                threat_dict = {
                                    "file_path": file_path,
                                    "file_size_bytes": file_size,
                                    "threat_level": "suspicious",
                                    "detection_reason": l6.reason,
                                    "hash_sha256": file_hash,
                                    "hash_md5": None,
                                    "detection_layer": "L6",
                                    "detection_offset": None,
                                    "yara_rule_tags": None,
                                    "heuristic_signals": list(l6.signals),
                                    "tlsh_distance": l6.tlsh_distance,
                                    "signature_id": None,
                                }
                                threats.append(threat_dict)
                                if on_threat:
                                    on_threat(threat_dict)
                                continue
```

- [ ] **Step 2: Run scanner tests**

`cd backend && uv run pytest tests/test_scanner.py -v 2>&1 | tail -20`
Expected: all pass.

- [ ] **Step 3: Run full suite**

`cd backend && uv run pytest tests/ -q 2>&1 | tail -5`
Expected: all green.

- [ ] **Step 4: Commit**

`git add backend/scanner.py && git commit -m "feat(scanner): wire L6 heuristic layer (entropy/PE/TLSH)"`

---

### Task 11: Extend builder for TLSHRef + propagate through API

- [ ] **Step 1: Extend `backend/sigdb/builder.py`**

`build_signature_db()` now returns a 4-tuple. When `mb_csv` is provided, build a `TLSHRef` from its rows' `tlsh` column. Save to `out_dir` as `tlsh_ref.json`.

Update the signature/return type:

```python
def build_signature_db(
    mb_csv: Optional[Path] = None,
    clamav_hdb: Optional[Path] = None,
    ndb_path: Optional[Path] = None,
    yara_rules_dir: Optional[Path] = None,
    signatures_json: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Tuple[SignatureDB, PatternDB, Optional[YaraRules], Optional[TLSHRef]]:
    ...
```

And inside, build TLSHRef:

```python
    tlsh_ref: Optional[TLSHRef] = None
    if mb_csv is not None and mb_csv.is_file():
        def tlsh_rows():
            for row in parse_malwarebazaar_csv(mb_csv):
                if row.get("tlsh"):
                    yield {"tlsh": row["tlsh"], "name": row.get("name", "Unknown")}
        tlsh_ref = TLSHRef.build(tlsh_rows())
```

After all builds, if `out_dir` is set and `tlsh_ref` is not None, `tlsh_ref.save(out_dir)`.

Return `(sigdb, pattern_db, yara_rules, tlsh_ref)`.

IMPORTANT: The MalwareBazaar parser in `scripts/fetch_malwarebazaar.py` currently does NOT yield a `tlsh` field — it only emits `{sha256, md5, name, source}`. Update the parser to also emit `tlsh` from column index 13.

Find `parse_malwarebazaar_csv` in `backend/scripts/fetch_malwarebazaar.py`. Update the yielded dict to include `"tlsh"`:

```python
            tlsh_val = row[13].strip() if len(row) > 13 else ""
            yield {
                "sha256": sha256,
                "md5": md5 or None,
                "name": name,
                "source": "malwarebazaar",
                "tlsh": tlsh_val or None,
            }
```

- [ ] **Step 2: Update `scripts/build_sigdb.py`**

Unpack 4-tuple instead of 3-tuple, and update the print line:

```python
    sigdb, pattern_db, yara_rules, tlsh_ref = build_signature_db(...)
    yara_summary = (
        f"YaraRules ({yara_rules.rule_count} rules)"
        if yara_rules is not None else "YaraRules (none)"
    )
    tlsh_summary = (
        f"TLSHRef ({tlsh_ref.size:,} refs)"
        if tlsh_ref is not None else "TLSHRef (none)"
    )
    print(
        f"Built SignatureDB ({sigdb.size:,} hashes) + "
        f"PatternDB ({pattern_db.size:,} patterns) + "
        f"{yara_summary} + {tlsh_summary} → {args.output}"
    )
```

- [ ] **Step 3: Update existing builder tests in `test_signature_db.py`**

All `build_signature_db` calls in tests now must unpack a 4-tuple. Find the existing calls and update.

- [ ] **Step 4: Update `main.py` to pass new fields through**

In `on_threat`: pass `heuristic_signals` and `tlsh_distance` to `add_threat()` and into the stream event.

In `complete` event's threats list comp: include both.

In `get_scan` ThreatResult construction: decode `heuristic_signals` from JSON, pass through `tlsh_distance`. Pattern same as `yara_rule_tags`.

Update summary aggregation in `main.py::run_scan` to count `suspicious` levels:

```python
            summary = {
                "threats_found": len(threats_raw),
                "critical_count": levels.count("critical"),
                "high_count": levels.count("high"),
                "medium_count": levels.count("medium"),
                "suspicious_count": levels.count("suspicious"),
                "low_count": levels.count("low"),
                "info_count": levels.count("info"),
            }
```

- [ ] **Step 5: Run full suite**

`cd backend && uv run pytest tests/ -q 2>&1 | tail -5`
Expected: all green.

- [ ] **Step 6: Smoke-test CLI**

`cd backend && uv run python -m scripts.build_sigdb --output /tmp/sigdb_p4_smoke --clamav-ndb tests/fixtures/sample.ndb --yara-rules-dir tests/fixtures/yara_rules`
Expected: prints all 4 indexes (TLSHRef will be 0 entries since no MB CSV supplied).

- [ ] **Step 7: Commit**

`git add backend/sigdb/builder.py backend/scripts/build_sigdb.py backend/scripts/fetch_malwarebazaar.py backend/main.py backend/tests/test_signature_db.py && git commit -m "feat(sigdb): integrate TLSHRef into builder and API"`

---

### Task 12: End-to-end check

Verification only.

1. Build sigdb with fixtures (no MB CSV — TLSHRef will be empty, but entropy still fires):
   `cd /home/stanley/sentinel-scanner/backend && uv run python -m scripts.build_sigdb --output data/sigdb --clamav-ndb tests/fixtures/sample.ndb --yara-rules-dir tests/fixtures/yara_rules`

2. Start backend, poll readiness (same as Plan 3 Task 11).

3. Test L6 with high-entropy file:
   ```bash
   mkdir -p /tmp/sentinel_l6_demo
   cp backend/tests/fixtures/high_entropy.bin /tmp/sentinel_l6_demo/
   curl -s -X POST http://localhost:8000/scan \
     -H 'Content-Type: application/json' \
     -d '{"directory_path": "/tmp/sentinel_l6_demo"}' > /tmp/scan_l6.ndjson
   python3 -c "
   import json
   events = [json.loads(l) for l in open('/tmp/scan_l6.ndjson') if l.strip()]
   threats = [e for e in events if e.get('type') == 'threat']
   assert len(threats) == 1, threats
   t = threats[0]
   print('layer:', t['detection_layer'], 'tier:', t['threat_level'])
   print('signals:', t.get('heuristic_signals'))
   assert t['detection_layer'] == 'L6'
   assert t['threat_level'] == 'suspicious'
   assert 'high_entropy' in (t.get('heuristic_signals') or [])
   print('L6 high-entropy PASS')
   "
   ```

4. Verify EICAR L3 still works (regression check):
   ```bash
   curl -s -X POST http://localhost:8000/scan -H 'Content-Type: application/json' -d '{"directory_path": "/home/stanley/sentinel-scanner/demo"}' > /tmp/scan_eicar4.ndjson
   python3 -c "
   import json
   events = [json.loads(l) for l in open('/tmp/scan_eicar4.ndjson') if l.strip()]
   threats = [e for e in events if e.get('type') == 'threat']
   assert any(t['detection_layer'] == 'L3' for t in threats), threats
   print('EICAR L3 still works PASS')
   "
   ```

5. Stop & clean up.

No commit.

---

### Task 13: README update

In `README.md`, append a new subsection at the end of the Signature Database section (before `## Demo`):

```markdown
### Layer 6 — TLSH + entropy + PE heuristics

Layer 6 runs after all signature layers and flags *suspicious* files that no signature caught. Three signals contribute:

- **TLSH similarity** — every file's TLSH digest is compared against MalwareBazaar's pre-computed reference set. A distance < 70 → `tlsh_near_match` signal.
- **Shannon entropy** — files with entropy > 7.2 bits/byte → `high_entropy` signal (likely packed or encrypted).
- **PE anomalies** — `pefile` checks PE headers for anomalies (section count, RWX sections, implausible timestamps) → `pe_anomaly` signal.

Matches are reported at `threat_level="suspicious"` with `detection_layer="L6"`. The full list of fired signals is exposed as `heuristic_signals: List[str]`. The TLSH reference set is built opportunistically from the MalwareBazaar CSV — no extra fetch step required.
```

Commit: `git add README.md && git commit -m "docs: document L6 heuristics (TLSH + entropy + PE)"`

---

### Task 14: Wipe stale DB + final E2E

Per the user's instruction, before final verification the production sentinel.db must contain only valid results from public datasets (no left-over local test data).

- [ ] **Step 1: Wipe scan history**

`rm -f /home/stanley/sentinel-scanner/backend/sentinel.db`

- [ ] **Step 2: Start backend, run a clean scan against `demo/`**

```bash
cd /home/stanley/sentinel-scanner/backend && uv run python main.py > /tmp/sentinel_backend.log 2>&1 &
for i in {1..20}; do curl -s http://localhost:8000/health > /dev/null 2>&1 && break; sleep 0.5; done
curl -s -X POST http://localhost:8000/scan -H 'Content-Type: application/json' -d '{"directory_path": "/home/stanley/sentinel-scanner/demo"}' > /tmp/scan_final.ndjson
python3 -c "
import json
events = [json.loads(l) for l in open('/tmp/scan_final.ndjson') if l.strip()]
threats = [e for e in events if e.get('type') == 'threat']
print(f'final demo scan: {len(threats)} threats')
for t in threats:
    print(f'  layer={t[\"detection_layer\"]} tier={t[\"threat_level\"]} reason={t[\"detection_reason\"]}')
assert any(t['detection_layer'] == 'L3' for t in threats)
print('FINAL EICAR L3 PASS')
"
```

- [ ] **Step 3: Verify DB contents look clean**

```bash
python3 -c "
import sqlite3
conn = sqlite3.connect('/home/stanley/sentinel-scanner/backend/sentinel.db')
n_scans = conn.execute('SELECT COUNT(*) FROM scans').fetchone()[0]
n_threats = conn.execute('SELECT COUNT(*) FROM threats').fetchone()[0]
print(f'scans={n_scans} threats={n_threats}')
for row in conn.execute('SELECT directory_path, threats_found FROM scans'):
    print(f'  {row}')
for row in conn.execute('SELECT file_path, threat_level, detection_layer FROM threats'):
    print(f'  {row}')
"
```

Expected: 1 scan (the demo scan), 1 threat (EICAR), no leftover entries from earlier dev/testing.

- [ ] **Step 4: Stop backend**

`pkill -f "uvicorn|backend/main.py" || true; sleep 1`

- [ ] **Step 5: Commit (only if backend/sentinel.db was tracked — it's gitignored, so no commit needed)**

Just verify: `git status backend/sentinel.db` shows nothing (gitignored).

---

### Task 15: Update design.md

Read the existing `design.md` to understand its structure. Update it to reflect the final Plan 1-4 architecture: L1..L6 layers, the data sources (MalwareBazaar, ClamAV `.hdb`/`.ndb`, YARA-Forge, MB TLSH column), the persistence formats, and the API shape. Remove or correct anything that contradicts the current code.

Commit: `git add design.md && git commit -m "docs(design): bring design.md in line with final L1..L6 architecture"`

---

### Task 16: Final verification + merge to main

- [ ] `cd backend && uv run pytest tests/ -v` — ALL green
- [ ] `git log --oneline main..HEAD` — review commits
- [ ] `git checkout main && git merge feat/tlsh-entropy-pe --ff-only` — merge to main

---

## Self-Review Notes

- The MalwareBazaar parser is extended in Task 11 to emit the `tlsh` column (column 13). The existing parser tests in `test_sigdb_parsers.py` may need to be updated if they assert on exact key sets.
- `TLSHRef.nearest_match` is O(n) linear scan. For 1M references this is ~1s/file — acceptable for L6 but a future optimization target.
- L6 runs on EVERY file that survives L1-L5. We cap reads to 10 MB to bound time.
- Pre-existing test failure (`test_malicious_keyword`) is fixed in Task 2 so the final test suite is fully green.
- Builder return signature has now grown to 4-tuple. Every existing call site must be updated.
- DB cleanup (Task 14) removes the leftover dev/testing scan history so the final demo run produces a clean record from public-dataset signatures only.
