# Sentinel YARA Rules — Plan 3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Layer 3.5 (logical L3 in spec; code-position L5) that runs YARA rules via `yara-python` against each file. YARA matches catch malware family variants that hash/byte-pattern layers miss — the modern, expressive complement to L3 SHA256 and L4 byte-patterns.

**Architecture:** New `sigdb/yara_rules.py` defines a `YaraRules` wrapper that compiles and persists a `yara.Rules` object built from a directory of `.yar`/`.yara` files (YARA-Forge Core ruleset, downloaded once via a reproducible script). Persistence uses YARA's own `save()`/`load()` (well-supported, version-stable for the same minor of yara-python). Scanner gets a new layer that runs AFTER L4 and emits matches with `detection_layer="L5"` (spec's logical L3, but we use L5 in code to keep `L1..L4` semantics stable). SQLite gains nothing new — `detection_layer` already covers the string. Stream events expose the YARA rule name and tags.

This is Plan 3 of a 4-plan rewrite (Plan 1 = Bloom+HashMap; Plan 2 = Aho-Corasick; Plan 4 = TLSH+entropy+PE).

**Tech Stack:** Python 3.11+, `yara-python`, YARA-Forge "Core" release ZIP, existing pytest + FastAPI + Pydantic.

**Scope (in):**
- New `sigdb/yara_rules.py` with `YaraRules` (compile from dir, scan_file, save/load)
- Reproducible `scripts/fetch_yara_forge.py` downloads the latest Core release ZIP
- `sigdb/builder.py` extended to compile the rules and persist them under `data/sigdb/`
- Scanner gets a new L5 layer (runs after L4) with detection_layer="L5"
- Pydantic models extended: `detection_layer` adds `"L5"` literal; new optional `yara_rule_tags: List[str]`
- Streaming events + GET /scan/{id} expose the new fields
- Tests with a tiny .yar fixture (one rule that matches the EICAR string)
- README updated with YARA-Forge download step

**Scope (out — deferred):**
- Inline rule editing UI (not in scope)
- Per-rule severity mapping (we treat all YARA matches as "high" tier)
- Custom rule submission (not in scope)
- YARA performance tuning (timeouts, max strings, etc. — defaults are fine for student scope)
- TLSH+entropy+PE (Plan 4)
- Frontend display of YARA rule names

**Safety invariant:** YARA-Forge Core is a curated, public ruleset — signatures only, no malware samples. Downloads are HTTPS ZIPs from yarahq.github.io.

---

## File Structure

**Create:**
- `backend/sigdb/yara_rules.py` — `YaraRules` class (compile/scan/save/load) + dataclasses
- `backend/scripts/fetch_yara_forge.py` — CLI to download + extract YARA-Forge Core ZIP
- `backend/tests/test_yara_rules.py` — unit tests for `YaraRules`
- `backend/tests/fixtures/sample.yar` — 1-rule YARA fixture matching EICAR
- `backend/tests/fixtures/yara_rules/` — directory variant for compile-from-dir tests

**Modify:**
- `backend/pyproject.toml` — add `yara-python>=4.5.0`
- `backend/sigdb/__init__.py` — re-export `YaraRules`
- `backend/sigdb/builder.py` — `build_signature_db()` returns `Tuple[SignatureDB, PatternDB, Optional[YaraRules]]`; accepts `yara_rules_dir` kwarg
- `backend/scripts/build_sigdb.py` — adds `--yara-rules-dir` flag
- `backend/scanner.py` — load `YaraRules` from sigdb dir; new L5 layer
- `backend/models.py` — `detection_layer` Literal adds `"L5"`; add `yara_rule_tags: Optional[List[str]] = None`
- `backend/main.py` — flow `yara_rule_tags` through on_threat / complete / get_scan
- `backend/db.py` — add `yara_rule_tags TEXT` column (JSON-encoded list); `add_threat()` accepts it
- `backend/tests/test_db_migration.py` — add column-migration test
- `backend/tests/test_scanner.py` — add L5 detection test
- `backend/tests/test_api.py` — assert `detection_layer` accepts `"L5"`
- `backend/tests/test_signature_db.py` — unpack 3-tuple where the builder returns it
- `README.md` — add YARA fetch step and rule scope notes

---

## Design Notes

### Where Plan 3 plugs in (layer ordering)

Spec puts YARA at "L3" (logical priority/severity tier). In code, we already have L1..L4 fixed; making L3 = YARA and shifting things around would touch every L3 test we wrote in Plans 1 & 2. Cleaner: keep code positions stable and add YARA as **L5** in code, running AFTER the byte-pattern layer.

| Code layer | What it checks | Threat tier |
|---|---|---|
| L1 | Size anomaly | medium (heuristic) |
| L2 | Magic-byte prefix | medium |
| L3 | SHA256 → SignatureDB | medium |
| L4 | Aho-Corasick byte patterns | high |
| **L5** | **YARA rules** | **high** |

This makes "the spec's L3 = SHA256 + YARA together" come out right (both flag known malware bodies), while keeping numeric ordering monotonic by cost.

### YARA-Forge Core

YARA-Forge publishes pre-cleaned weekly releases at `https://github.com/YARAHQ/yara-forge/releases/latest`. The "core" package is what we want — curated, no external-variable rules. The fetch script downloads the latest release asset, extracts `yara-rules-core.yar` (single concatenated file), saves to `data/raw/yara-forge/`.

### Persistence

`yara.Rules.save(filepath)` writes a binary cache. `yara.Rules.load(filepath)` reads it. This format is stable across yara-python minor versions but breaks across major versions — we accept that and document the regeneration command.

### YARA scan returns

`compiled_rules.match(filepath)` returns `[yara.Match]`. Each match has `.rule` (name), `.tags` (list of strings), `.namespace`, `.strings` (list of matched string ids). For our threat dict we use:
- `name` = `match.rule`
- `tags` = `match.tags` (stored as JSON in SQLite, returned as list in API)

### Failure modes

- yara-python install needs libyara on the host. On Debian/Ubuntu: `apt-get install libyara-dev`. The Python wheel often bundles it on x86_64, but ARM/musl may fail. The fetch / build scripts check at runtime.
- Some YARA-Forge rules use modules (`pe`, `math`, etc.) that yara-python supports. We won't filter — if a rule fails to compile, `yara.compile(...)` raises; we catch per-file and skip those rules with a counter.

---

## Tasks

### Task 0: Create feature branch

- [ ] **Step 1: Verify clean main and Plan 2 merged**

Run: `git status && git log --oneline -3`
Expected: branch `main`; recent commits include `9f205fc docs: document .ndb fetch step and wildcard scope`.

- [ ] **Step 2: Create branch**

Run: `git checkout -b feat/yara-rules`
Expected: switched.

- [ ] **Step 3: Commit plan**

```bash
git add docs/superpowers/plans/2026-05-27-yara-pattern-rules.md
git commit -m "docs(plan): add YARA rules plan (Plan 3)"
```

---

### Task 1: Add `yara-python` dependency

- [ ] **Step 1: Edit `backend/pyproject.toml`**

Append `"yara-python>=4.5.0",` to the dependencies list.

- [ ] **Step 2: Sync**

Run: `cd backend && uv sync`
Expected: yara-python resolves and installs. If it fails on libyara, install `libyara-dev` system package then retry. Report the install error verbatim if blocked.

- [ ] **Step 3: Verify import**

Run: `cd backend && uv run python -c "import yara; r = yara.compile(source='rule t { strings: \$a = \"abc\" condition: \$a }'); m = r.match(data=b'xabc'); print('YARA ready, match:', [x.rule for x in m])"`
Expected: prints `YARA ready, match: ['t']`.

- [ ] **Step 4: Commit**

```bash
git add backend/pyproject.toml backend/uv.lock
git commit -m "build(backend): add yara-python for rule-based detection"
```

---

### Task 2: Write failing YaraRules tests + fixture

- [ ] **Step 1: Create the .yar fixture**

Create `backend/tests/fixtures/sample.yar`:

```
rule EICAR_Test_File
{
    meta:
        description = "EICAR antivirus test file"
        author = "sentinel-scanner test fixture"
    strings:
        $eicar = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    condition:
        $eicar
}

rule Sample_Hello_String
{
    meta:
        description = "Test fixture rule that matches the ASCII word 'hello'"
    strings:
        $h = "hello"
    condition:
        $h
}
```

Also create `backend/tests/fixtures/yara_rules/sample.yar` (same content) so we can test compile-from-directory.

- [ ] **Step 2: Create the test file**

Create `backend/tests/test_yara_rules.py`:

```python
from pathlib import Path

import pytest

from sigdb.yara_rules import YaraRules


FIXTURES = Path(__file__).parent / "fixtures"


def test_compile_from_file_loads_rules():
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    assert rules.rule_count == 2


def test_compile_from_dir_loads_rules():
    rules = YaraRules.compile_from_dir(FIXTURES / "yara_rules")
    assert rules.rule_count == 2


def test_scan_file_matches_eicar(tmp_path):
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    target = tmp_path / "eicar.txt"
    eicar_bytes = (
        rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    )
    target.write_bytes(eicar_bytes)
    matches = rules.scan_file(str(target))
    assert len(matches) == 1
    m = matches[0]
    assert m.rule == "EICAR_Test_File"
    assert m.tags == []  # fixture rule has no tags
    assert isinstance(m.tags, list)


def test_scan_file_no_match_on_clean_file(tmp_path):
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    target = tmp_path / "clean.txt"
    target.write_bytes(b"completely benign content with no triggers")
    assert rules.scan_file(str(target)) == []


def test_scan_file_matches_multiple_rules(tmp_path):
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    target = tmp_path / "multi.txt"
    # Hits both rules: EICAR string AND "hello"
    eicar = rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    target.write_bytes(eicar + b"\nhello world")
    matches = rules.scan_file(str(target))
    rule_names = {m.rule for m in matches}
    assert rule_names == {"EICAR_Test_File", "Sample_Hello_String"}


def test_save_and_load_roundtrip(tmp_path):
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    out = tmp_path / "rules.cache"
    rules.save(out)
    assert out.is_file()
    loaded = YaraRules.load(out)
    assert loaded.rule_count == 2
    # Functional check: still matches EICAR after roundtrip
    target = tmp_path / "eicar.txt"
    target.write_bytes(rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*")
    matches = loaded.scan_file(str(target))
    assert len(matches) == 1


def test_compile_from_dir_skips_invalid_rules(tmp_path):
    # One valid rule + one invalid rule file. Invalid one should be skipped
    # with the count of skipped rules tracked.
    (tmp_path / "good.yar").write_text(
        "rule G { strings: $a = \"good\" condition: $a }"
    )
    (tmp_path / "bad.yar").write_text(
        "this is not valid yara syntax"
    )
    rules = YaraRules.compile_from_dir(tmp_path)
    assert rules.rule_count == 1
    assert rules.skipped_files == 1
```

- [ ] **Step 3: Verify failure**

Run: `cd backend && uv run pytest tests/test_yara_rules.py -v 2>&1 | tail -15`
Expected: tests fail with `ModuleNotFoundError: No module named 'sigdb.yara_rules'`.

- [ ] **Step 4: Commit**

```bash
git add backend/tests/fixtures/sample.yar backend/tests/fixtures/yara_rules/sample.yar backend/tests/test_yara_rules.py
git commit -m "test(sigdb): add failing tests for YaraRules + .yar fixture"
```

---

### Task 3: Implement `YaraRules`

- [ ] **Step 1: Create `backend/sigdb/yara_rules.py`**

```python
"""
YARA rule wrapper for Sentinel Layer 5.

YARA is the modern, flexible pattern engine — rules combine strings, hex,
and boolean conditions. We compile a directory of .yar/.yara files (e.g.
the YARA-Forge Core ruleset) and scan files against the compiled bundle.

Persistence: yara-python's Rules.save() / Rules.load() use a binary cache
that is stable across yara-python minor versions. We accept that and
document the regeneration command in the README.

Safety: this module handles YARA rule text and file bytes only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import yara


@dataclass
class YaraMatch:
    """One match emitted by YaraRules.scan_file."""
    rule: str
    tags: List[str]
    namespace: str


class YaraRules:
    """Compiled YARA rules bundle with file/dir loaders + binary persistence."""

    def __init__(self, compiled: yara.Rules, rule_count: int = 0, skipped_files: int = 0) -> None:
        self.compiled = compiled
        self.rule_count = rule_count
        self.skipped_files = skipped_files

    # --- Construction --------------------------------------------------------

    @classmethod
    def compile_from_file(cls, yar_path: Path) -> "YaraRules":
        compiled = yara.compile(filepath=str(yar_path))
        count = _count_rules(compiled)
        return cls(compiled=compiled, rule_count=count)

    @classmethod
    def compile_from_dir(cls, rules_dir: Path) -> "YaraRules":
        """
        Compile every .yar/.yara file under `rules_dir`. Files that fail
        to compile are skipped and counted (no per-file error escalates).
        """
        rules_dir = Path(rules_dir)
        files = sorted(
            [p for p in rules_dir.rglob("*") if p.suffix.lower() in (".yar", ".yara")]
        )
        sources = {}
        skipped = 0
        for p in files:
            # Try compiling each file individually first so we know which to skip
            try:
                yara.compile(filepath=str(p))
            except yara.SyntaxError:
                skipped += 1
                continue
            except Exception:
                skipped += 1
                continue
            sources[str(p)] = str(p)
        if not sources:
            # Compile an empty rule set (yara-python rejects empty sources;
            # use a trivial never-match rule)
            compiled = yara.compile(source="rule _empty { condition: false }")
            return cls(compiled=compiled, rule_count=0, skipped_files=skipped)
        # Combine all good files into one compilation
        # yara.compile with `filepaths` dict gives namespaced compilation.
        compiled = yara.compile(filepaths={Path(p).stem: p for p in sources})
        count = _count_rules(compiled)
        return cls(compiled=compiled, rule_count=count, skipped_files=skipped)

    # --- Query ---------------------------------------------------------------

    def scan_file(self, file_path: str, timeout: int = 30) -> List[YaraMatch]:
        try:
            yara_matches = self.compiled.match(file_path, timeout=timeout)
        except yara.TimeoutError:
            return []
        except yara.Error:
            return []
        return [
            YaraMatch(rule=m.rule, tags=list(m.tags), namespace=m.namespace)
            for m in yara_matches
        ]

    def scan_bytes(self, data: bytes, timeout: int = 30) -> List[YaraMatch]:
        try:
            yara_matches = self.compiled.match(data=data, timeout=timeout)
        except yara.TimeoutError:
            return []
        except yara.Error:
            return []
        return [
            YaraMatch(rule=m.rule, tags=list(m.tags), namespace=m.namespace)
            for m in yara_matches
        ]

    # --- Persistence ---------------------------------------------------------

    def save(self, out_path: Path) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.compiled.save(str(out_path))

    @classmethod
    def load(cls, in_path: Path) -> "YaraRules":
        compiled = yara.load(str(in_path))
        return cls(compiled=compiled, rule_count=_count_rules(compiled))


def _count_rules(compiled: yara.Rules) -> int:
    """Best-effort rule count. yara-python doesn't expose len() on Rules."""
    # `compiled` is iterable in newer yara-python (yields Rule objects)
    try:
        return sum(1 for _ in compiled)
    except TypeError:
        return 0
```

- [ ] **Step 2: Update `backend/sigdb/__init__.py`**

Replace contents with:

```python
from sigdb.database import SignatureDB
from sigdb.patterns import (
    PatternDB,
    PatternMatch,
    PatternSig,
    classify_pattern,
    parse_clamav_ndb,
)
from sigdb.yara_rules import YaraRules, YaraMatch

__all__ = [
    "SignatureDB",
    "PatternDB",
    "PatternMatch",
    "PatternSig",
    "classify_pattern",
    "parse_clamav_ndb",
    "YaraRules",
    "YaraMatch",
]
```

- [ ] **Step 3: Run tests**

`cd backend && uv run pytest tests/test_yara_rules.py -v 2>&1 | tail -15`
Expected: all 7 tests pass.

If any test fails because `yara.Rules` isn't iterable in your version (the `_count_rules` helper assumed it is), adjust `_count_rules` to use whatever the installed yara-python exposes (e.g. `len(compiled)` if available, or fall back to a manual rule-count by parsing the source once at compile time and storing it on the object).

- [ ] **Step 4: Commit**

```bash
git add backend/sigdb/yara_rules.py backend/sigdb/__init__.py
git commit -m "feat(sigdb): implement YaraRules wrapper with file/dir compile + persistence"
```

---

### Task 4: Implement fetch_yara_forge.py

- [ ] **Step 1: Create the fetch script**

Create `backend/scripts/fetch_yara_forge.py`:

```python
"""
Download the latest YARA-Forge "core" ruleset and extract it.

YARA-Forge publishes weekly Core releases on GitHub. We fetch the latest
release tarball/zip via the GitHub Releases API, extract the .yar file(s),
and place them under data/raw/yara-forge/.

Usage:
    uv run python -m scripts.fetch_yara_forge --output backend/data/raw/yara-forge

Safety: YARA-Forge Core is a curated PUBLIC ruleset (signatures only,
no malware samples).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import requests

GITHUB_API = "https://api.github.com/repos/YARAHQ/yara-forge/releases/latest"


def find_core_asset_url(release_json: dict) -> str:
    """Return the download URL of the 'core' release asset."""
    for asset in release_json.get("assets", []):
        name = asset.get("name", "").lower()
        if "core" in name and (name.endswith(".zip") or name.endswith(".tar.gz")):
            return asset["browser_download_url"]
    raise RuntimeError(
        "Could not find a Core asset in the latest YARA-Forge release. "
        f"Assets seen: {[a.get('name') for a in release_json.get('assets', [])]}"
    )


def fetch_and_extract(out_dir: Path) -> int:
    """Returns the number of .yar files extracted."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching latest YARA-Forge release info from {GITHUB_API} ...")
    resp = requests.get(GITHUB_API, timeout=30)
    resp.raise_for_status()
    asset_url = find_core_asset_url(resp.json())
    print(f"Downloading {asset_url} ...")
    asset_resp = requests.get(asset_url, timeout=300)
    asset_resp.raise_for_status()

    yar_count = 0
    if asset_url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(asset_resp.content)) as zf:
            for member in zf.namelist():
                if member.lower().endswith((".yar", ".yara")):
                    # Flatten — don't recreate the archive's nested dirs
                    out_path = out_dir / Path(member).name
                    with zf.open(member) as src, open(out_path, "wb") as dst:
                        dst.write(src.read())
                    yar_count += 1
    else:
        # .tar.gz fallback
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(asset_resp.content), mode="r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.lower().endswith((".yar", ".yara")):
                    out_path = out_dir / Path(member.name).name
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        out_path.write_bytes(extracted.read())
                        yar_count += 1
    return yar_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch YARA-Forge Core rules")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        count = fetch_and_extract(args.output)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Extracted {count} .yar files to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Smoke-test help**

Run: `cd backend && uv run python -m scripts.fetch_yara_forge --help`
Expected: argparse usage prints.

- [ ] **Step 3: Commit**

```bash
git add backend/scripts/fetch_yara_forge.py
git commit -m "feat(sigdb): add fetch_yara_forge CLI to download Core ruleset"
```

---

### Task 5: Extend builder + CLI for YARA

- [ ] **Step 1: Add failing builder test**

Append to `backend/tests/test_signature_db.py`:

```python
def test_build_signature_db_compiles_yara_rules(tmp_path):
    db, pattern_db, yara_rules = build_signature_db(
        mb_csv=None,
        clamav_hdb=None,
        ndb_path=None,
        yara_rules_dir=FIXTURES / "yara_rules",
        out_dir=tmp_path / "sigdb",
    )
    assert yara_rules is not None
    assert yara_rules.rule_count == 2  # sample.yar has 2 rules
    # YARA cache file should exist
    assert (tmp_path / "sigdb" / "yara_rules.cache").is_file()


def test_build_signature_db_no_yara_when_dir_omitted(tmp_path):
    db, pattern_db, yara_rules = build_signature_db(
        mb_csv=None, clamav_hdb=None, ndb_path=None, yara_rules_dir=None,
        out_dir=tmp_path / "sigdb",
    )
    # yara_rules should be None when no yara_rules_dir provided
    assert yara_rules is None
    # No cache file written
    assert not (tmp_path / "sigdb" / "yara_rules.cache").is_file()
```

The 5 existing builder tests in `test_signature_db.py` must be updated: they currently call `db, _ = build_signature_db(...)` (Plan 2). They now need `db, _, _ = build_signature_db(...)` (or `db, _pattern_db, _yara = ...`). Update them.

Run: `cd backend && uv run pytest tests/test_signature_db.py -v -k "build_signature_db"`
Expected: failures (signature mismatch / yara_rules unbound).

- [ ] **Step 2: Update `backend/sigdb/builder.py`**

Replace the entire contents with:

```python
"""
Orchestrate building a SignatureDB + PatternDB + YaraRules from multiple sources.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Dict, Any, Tuple

from sigdb.database import SignatureDB
from sigdb.patterns import PatternDB, PatternSig, classify_pattern, parse_clamav_ndb
from sigdb.yara_rules import YaraRules
from scripts.fetch_malwarebazaar import parse_malwarebazaar_csv
from scripts.fetch_clamav import parse_clamav_hdb

EICAR_CANONICAL_SHA256 = (
    "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
)


def _iter_seed_entries(signatures_json: Optional[Path]) -> Iterable[Dict[str, Any]]:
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
    if signatures_json is None or not signatures_json.is_file():
        return
    data = json.loads(signatures_json.read_text())
    sig_id = 1_000_000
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
    yara_rules_dir: Optional[Path] = None,
    signatures_json: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Tuple[SignatureDB, PatternDB, Optional[YaraRules]]:
    """Build and optionally persist all three indexes. Returns (sigdb, pattern_db, yara_rules)."""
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

    yara_rules: Optional[YaraRules] = None
    if yara_rules_dir is not None and Path(yara_rules_dir).is_dir():
        yara_rules = YaraRules.compile_from_dir(yara_rules_dir)

    if out_dir is not None:
        out_dir = Path(out_dir)
        sigdb.save(out_dir)
        pattern_db.save(out_dir)
        if yara_rules is not None:
            yara_rules.save(out_dir / "yara_rules.cache")
    return sigdb, pattern_db, yara_rules
```

- [ ] **Step 3: Update the 5 existing Plan 1/2 builder tests**

In `backend/tests/test_signature_db.py`, find every line `db, _ = build_signature_db(...)` and change to `db, _, _ = build_signature_db(...)`. Existing "patterns" tests need similar adjustment: `db, pattern_db = build_signature_db(...)` → `db, pattern_db, _ = build_signature_db(...)`.

- [ ] **Step 4: Update `backend/scripts/build_sigdb.py`**

Replace contents with:

```python
"""Build the persisted SignatureDB + PatternDB + YaraRules from raw sources."""

from __future__ import annotations

import argparse
from pathlib import Path

from sigdb.builder import build_signature_db


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Sentinel signature DB")
    parser.add_argument("--mb-csv", type=Path, default=None)
    parser.add_argument("--clamav-hdb", type=Path, default=None)
    parser.add_argument("--clamav-ndb", type=Path, default=None)
    parser.add_argument("--yara-rules-dir", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "sigdb",
    )
    args = parser.parse_args()

    sigdb, pattern_db, yara_rules = build_signature_db(
        mb_csv=args.mb_csv,
        clamav_hdb=args.clamav_hdb,
        ndb_path=args.clamav_ndb,
        yara_rules_dir=args.yara_rules_dir,
        out_dir=args.output,
    )
    yara_summary = (
        f"YaraRules ({yara_rules.rule_count} rules, {yara_rules.skipped_files} files skipped)"
        if yara_rules is not None else "YaraRules (none)"
    )
    print(
        f"Built SignatureDB ({sigdb.size:,} hashes) + "
        f"PatternDB ({pattern_db.size:,} patterns, {pattern_db.skipped_count:,} skipped) + "
        f"{yara_summary} → {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run the full sigdb test suite**

`cd backend && uv run pytest tests/test_signature_db.py tests/test_ndb_parser.py tests/test_pattern_db.py tests/test_yara_rules.py -v 2>&1 | tail -25`
Expected: all pass.

- [ ] **Step 6: Smoke-test CLI**

`cd backend && uv run python -m scripts.build_sigdb --output /tmp/sigdb_p3_smoke --clamav-ndb tests/fixtures/sample.ndb --yara-rules-dir tests/fixtures/yara_rules`
Expected: prints the SignatureDB + PatternDB + YaraRules counts. `ls /tmp/sigdb_p3_smoke` shows `yara_rules.cache` in addition to the other files. Clean up.

- [ ] **Step 7: Commit**

```bash
git add backend/sigdb/builder.py backend/scripts/build_sigdb.py backend/tests/test_signature_db.py
git commit -m "feat(sigdb): wire YARA rules into builder and CLI"
```

---

### Task 6: SQLite migration — add `yara_rule_tags` column

- [ ] **Step 1: Append failing migration tests**

Append to `backend/tests/test_db_migration.py`:

```python
def test_init_db_adds_yara_rule_tags_to_legacy_threats():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        # Simulate post-Plan-2 schema (has detection_layer, hash_md5, detection_offset)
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
                detected_timestamp TEXT);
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
            assert "yara_rule_tags" in cols
            conn.close()
        finally:
            db_module.DB_PATH = original
    finally:
        os.unlink(db_path)


def test_add_threat_persists_yara_rule_tags():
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
                file_path="/tmp/sample/x.bin",
                file_size_bytes=68,
                threat_level="high",
                detection_reason="YARA match: EICAR_Test_File",
                detection_layer="L5",
                yara_rule_tags=["malware", "test"],
            )
            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT yara_rule_tags FROM threats WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            # Stored as JSON
            import json as _json
            assert _json.loads(row[0]) == ["malware", "test"]
            conn.close()
        finally:
            db_module.DB_PATH = original
    finally:
        os.unlink(db_path)
```

Run: `cd backend && uv run pytest tests/test_db_migration.py -v -k "yara"`
Expected: failures.

- [ ] **Step 2: Update `backend/db.py`**

In `init_db()`, after the three existing `_ensure_column` calls, add:

```python
        _ensure_column(cursor, "threats", "yara_rule_tags", "TEXT")
```

Update `add_threat()` to accept a `yara_rule_tags: Optional[List[str]] = None` kwarg and JSON-encode it before insertion. Updated signature and body:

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

    with _get_connection(write=True) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO threats (scan_id, file_path, file_size_bytes, threat_level,
                               detection_reason, hash_sha256, hash_md5, detection_layer,
                               detection_offset, yara_rule_tags, detected_timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (scan_id, file_path, file_size_bytes, threat_level, detection_reason,
              hash_sha256, hash_md5, detection_layer, detection_offset, tags_json,
              datetime.utcnow().isoformat()))

        cursor.execute(f"""
            UPDATE scan_summaries
            SET {threat_level}_count = {threat_level}_count + 1
            WHERE scan_id = ?
        """, (scan_id,))
```

Add `from typing import List` to the imports if not already present.

Update `get_scan_by_id` SELECT to include the new column:

```python
        cursor.execute("""
            SELECT file_path, file_size_bytes, threat_level, detection_reason,
                   hash_sha256, hash_md5, detection_layer, detection_offset,
                   yara_rule_tags, detected_timestamp
            FROM threats
            WHERE scan_id = ?
            ORDER BY detected_timestamp DESC
        """, (scan_id,))
```

The returned dict will have `yara_rule_tags` as a JSON string (or NULL). The caller decodes it.

- [ ] **Step 3: Run migration tests**

`cd backend && uv run pytest tests/test_db_migration.py -v`
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add backend/db.py backend/tests/test_db_migration.py
git commit -m "feat(db): add yara_rule_tags column with idempotent migration"
```

---

### Task 7: Update Pydantic models for L5 + yara_rule_tags

- [ ] **Step 1: Edit `backend/models.py`**

Find `ThreatResult` and `StreamThreatEvent`. Update `detection_layer` Literal to include `"L5"`, and add `yara_rule_tags`:

```python
class ThreatResult(BaseModel):
    """A single threat detection result."""
    file_path: str
    file_size_bytes: int
    threat_level: Literal["critical", "high", "medium", "low", "info"]
    detection_reason: str
    hash_sha256: Optional[str] = None
    hash_md5: Optional[str] = None
    detection_layer: Optional[Literal["L1", "L2", "L3", "L4", "L5"]] = None
    detection_offset: Optional[int] = None
    yara_rule_tags: Optional[List[str]] = None
    detected_timestamp: datetime
```

Same additions for `StreamThreatEvent` (`detection_layer` Literal + `yara_rule_tags`). Make sure `List` is imported in models.py.

- [ ] **Step 2: Quick verify**

`cd backend && uv run python -c "from models import ThreatResult, StreamThreatEvent; print('models OK')"`
Expected: `models OK`.

- [ ] **Step 3: Run tests**

`cd backend && uv run pytest tests/ -q 2>&1 | tail -5`
Expected: same pass/fail counts. (Pre-existing `test_malicious_keyword` is the only failure.)

- [ ] **Step 4: Commit**

```bash
git add backend/models.py
git commit -m "feat(models): add L5 detection_layer and yara_rule_tags"
```

---

### Task 8: Failing scanner L5 test

- [ ] **Step 1: Append to `backend/tests/test_scanner.py`**

```python
from sigdb.yara_rules import YaraRules


def _make_full_sigdb_files(tmp_path, hash_entries, pattern_sigs, yara_rules_file=None):
    sigdb = SignatureDB.build(hash_entries)
    pattern_db = PatternDB.build(pattern_sigs)
    out = tmp_path / "sigdb"
    sigdb.save(out)
    pattern_db.save(out)
    if yara_rules_file is not None:
        rules = YaraRules.compile_from_file(yara_rules_file)
        rules.save(out / "yara_rules.cache")
    return out


def test_scanner_detects_yara_rule_match(tmp_path):
    fixtures = Path(__file__).parent / "fixtures"
    sigdb_dir = _make_full_sigdb_files(
        tmp_path,
        hash_entries=[],
        pattern_sigs=[],
        yara_rules_file=fixtures / "sample.yar",
    )
    target = tmp_path / "scan_target"
    target.mkdir()
    # "hello" triggers the Sample_Hello_String rule
    (target / "greeting.txt").write_bytes(b"a quick hello, world")

    scanner = DirectoryScanner(
        signatures_path="signatures.json",
        sigdb_path=str(sigdb_dir),
    )
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["detection_layer"] == "L5"
    assert t["threat_level"] == "high"
    assert "Sample_Hello_String" in t["detection_reason"]
    assert isinstance(t.get("yara_rule_tags"), list)
```

Run: `cd backend && uv run pytest tests/test_scanner.py::test_scanner_detects_yara_rule_match -v 2>&1 | tail -10`
Expected: failure — scanner doesn't yet emit L5 threats.

- [ ] **Step 2: Commit**

```bash
git add backend/tests/test_scanner.py
git commit -m "test(scanner): add failing tests for L5 YARA detection"
```

---

### Task 9: Wire YaraRules into scanner as Layer 5

- [ ] **Step 1: Update `backend/scanner.py`**

In `DirectoryScanner.__init__`, after the existing PatternDB block, add YaraRules loading:

```python
        self.yara_rules: Optional["YaraRules"] = None
        try:
            from sigdb.yara_rules import YaraRules
            yara_cache = os.path.join(sigdb_dir, "yara_rules.cache")
            if os.path.isfile(yara_cache):
                self.yara_rules = YaraRules.load(yara_cache)
        except Exception:
            self.yara_rules = None
```

Add a new L5 block in `scan_directory` AFTER the existing L4 block (before the inner `try/except Exception: continue`). The L5 block:

```python
                        # L5 — YARA rules (if available)
                        if self.yara_rules is not None:
                            try:
                                yara_matches = self.yara_rules.scan_file(file_path)
                            except Exception:
                                yara_matches = []
                            if yara_matches:
                                # First match wins; record all tags from that rule
                                first = yara_matches[0]
                                threat_dict = {
                                    "file_path": file_path,
                                    "file_size_bytes": file_size,
                                    "threat_level": "high",
                                    "detection_reason": f"YARA match: {first.rule}",
                                    "hash_sha256": file_hash,
                                    "hash_md5": None,
                                    "detection_layer": "L5",
                                    "detection_offset": None,
                                    "yara_rule_tags": list(first.tags),
                                    "signature_id": None,
                                }
                                threats.append(threat_dict)
                                if on_threat:
                                    on_threat(threat_dict)
                                continue
```

Also: every existing threat dict (L1, L2, L3 SignatureDB, L3 legacy, L4 PatternDB, L4 legacy) gets a new `"yara_rule_tags": None` key, right after `"detection_offset"`.

Note: L5 runs after L4, so for it to fire, L4 must NOT match. This is fine — YARA picks up matches that the byte-pattern layer misses (which is its whole point).

- [ ] **Step 2: Run scanner tests**

`cd backend && uv run pytest tests/test_scanner.py -v 2>&1 | tail -15`
Expected: all 12 tests pass.

- [ ] **Step 3: Run full suite**

`cd backend && uv run pytest tests/ -q 2>&1 | tail -5`
Expected: same pre-existing failure.

- [ ] **Step 4: Commit**

```bash
git add backend/scanner.py
git commit -m "feat(scanner): wire YaraRules into Layer 5"
```

---

### Task 10: Propagate yara_rule_tags through API

- [ ] **Step 1: Update `backend/main.py`**

In `on_threat`, pass `yara_rule_tags=threat.get("yara_rule_tags")` to `add_threat()` and include in the stream event dict.

In the `complete` event's threats list comp, include `"yara_rule_tags": t.get("yara_rule_tags")`.

In the `get_scan` handler, when constructing `ThreatResult`, decode the JSON tags string from the DB:

```python
        for threat in scan_data["threats"]:
            tags_raw = threat.get("yara_rule_tags")
            if isinstance(tags_raw, str):
                import json as _json
                try:
                    tags = _json.loads(tags_raw)
                except Exception:
                    tags = None
            else:
                tags = tags_raw
            threats_list.append(ThreatResult(
                file_path=threat["file_path"],
                file_size_bytes=threat["file_size_bytes"],
                threat_level=threat["threat_level"],
                detection_reason=threat["detection_reason"],
                hash_sha256=threat.get("hash_sha256"),
                hash_md5=threat.get("hash_md5"),
                detection_layer=threat.get("detection_layer"),
                detection_offset=threat.get("detection_offset"),
                yara_rule_tags=tags,
                detected_timestamp=threat["detected_timestamp"]
            ))
```

- [ ] **Step 2: Append API test**

```python
def test_scan_threat_event_includes_yara_rule_tags_key():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "blob.bin")
        with open(path, "wb") as f:
            f.write(b"\x00\x00\x00\x00" + b"\x89\x50\x4e\x47")
        response = client.post("/scan", json={"directory_path": tmpdir})
        assert response.status_code == 200
        events = _parse_ndjson(response)
        threats = [e for e in events if e.get("type") == "threat"]
        assert len(threats) >= 1
        t = threats[0]
        assert "yara_rule_tags" in t  # may be None, but key must be present
```

- [ ] **Step 3: Run API tests**

`cd backend && uv run pytest tests/test_api.py -v 2>&1 | tail -10`
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add backend/main.py backend/tests/test_api.py
git commit -m "feat(api): propagate yara_rule_tags through streaming + DB read"
```

---

### Task 11: End-to-end YARA check

This is verification only — no code changes.

- [ ] **Step 1: Rebuild sigdb with the YARA fixture rules**

```bash
cd /home/stanley/sentinel-scanner/backend
uv run python -m scripts.build_sigdb \
    --output data/sigdb \
    --clamav-ndb tests/fixtures/sample.ndb \
    --yara-rules-dir tests/fixtures/yara_rules
```
Expected: prints SignatureDB + PatternDB + YaraRules counts.

- [ ] **Step 2: Start backend**

```bash
cd /home/stanley/sentinel-scanner/backend && uv run python main.py > /tmp/sentinel_backend.log 2>&1 &
for i in {1..20}; do curl -s http://localhost:8000/health > /dev/null 2>&1 && break; sleep 0.5; done
```

- [ ] **Step 3: Create test file that ONLY YARA would catch**

```bash
mkdir -p /tmp/sentinel_yara_demo
# Use a string that doesn't match any L1/L2/L3/L4 signature but DOES match
# the Sample_Hello_String YARA rule.
printf 'this file just contains the word hello in plain text' > /tmp/sentinel_yara_demo/yara_target.txt
```

- [ ] **Step 4: Scan and verify L5 detection**

```bash
curl -s -X POST http://localhost:8000/scan \
  -H 'Content-Type: application/json' \
  -d '{"directory_path": "/tmp/sentinel_yara_demo"}' > /tmp/scan_yara.ndjson
python3 -c "
import json
events = [json.loads(l) for l in open('/tmp/scan_yara.ndjson') if l.strip()]
threats = [e for e in events if e.get('type') == 'threat']
assert len(threats) == 1, f'expected 1, got {len(threats)}'
t = threats[0]
print('detection_layer:', t['detection_layer'])
print('reason:', t['detection_reason'])
print('yara_rule_tags:', t.get('yara_rule_tags'))
assert t['detection_layer'] == 'L5'
assert 'Sample_Hello_String' in t['detection_reason']
print('YARA L5 detection ✓')
"
```

- [ ] **Step 5: Verify EICAR still detected at L3**

```bash
curl -s -X POST http://localhost:8000/scan \
  -H 'Content-Type: application/json' \
  -d '{"directory_path": "/home/stanley/sentinel-scanner/demo"}' > /tmp/scan_eicar3.ndjson
python3 -c "
import json
events = [json.loads(l) for l in open('/tmp/scan_eicar3.ndjson') if l.strip()]
threats = [e for e in events if e.get('type') == 'threat']
assert len(threats) == 1, threats
assert threats[0]['detection_layer'] == 'L3', threats[0]
print('EICAR L3 still works ✓')
"
```

- [ ] **Step 6: Stop backend & clean up**

```bash
pkill -f "uvicorn|backend/main.py" || true
sleep 1
rm -rf /tmp/sentinel_yara_demo /tmp/scan_yara.ndjson /tmp/scan_eicar3.ndjson
```

No commit — verification only.

---

### Task 12: README YARA section

Insert a step 4c after the existing step 4b (which fetches main.ndb):

```
# 4c. (Optional) Fetch YARA-Forge Core rules (~MB; signature rules, never malware)
uv run python -m scripts.fetch_yara_forge --output data/raw/yara-forge
```

Update step 5 to include the YARA flag:

```bash
# 5. Build the persisted SignatureDB + PatternDB + YaraRules
uv run python -m scripts.build_sigdb \
    --mb-csv data/raw/malwarebazaar.csv \
    --clamav-hdb data/raw/main.hdb \
    --clamav-ndb data/raw/main.ndb \
    --yara-rules-dir data/raw/yara-forge \
    --output data/sigdb
```

Append a new subsection to the Signature Database section, just before `## Demo`:

```markdown
### YARA rules

Layer 5 runs YARA rules against each file via `yara-python`. Rules come from the YARA-Forge "Core" weekly release (cleaned of external-variable dependencies). Per-rule severity is not yet wired — all YARA matches are reported at `high` tier. Matches include the rule's `tags` field, surfaced in the API as `yara_rule_tags`.

Rules are cached as `data/sigdb/yara_rules.cache` (yara-python's native binary format). Regenerate after upgrading yara-python across major versions:

\`\`\`bash
cd backend
uv run python -m scripts.fetch_yara_forge --output data/raw/yara-forge
uv run python -m scripts.build_sigdb --yara-rules-dir data/raw/yara-forge --output data/sigdb
\`\`\`
```

Commit:
```bash
git add README.md
git commit -m "docs: document YARA fetch + L5 layer behavior"
```

---

### Task 13: Final verification

- [ ] Full test suite: `cd backend && uv run pytest tests/ -v`
- [ ] Branch summary: `git log --oneline main..HEAD`
- [ ] Diff stat: `git diff --stat main...HEAD`

No commit unless something is left dangling.

---

## Self-Review Notes

- Layer numbering: code uses L1..L5, spec used L1..L4. Mapped explicitly in the Design Notes table.
- Build orchestrator return signature changed twice: `SignatureDB` (Plan 1) → `Tuple[SignatureDB, PatternDB]` (Plan 2) → `Tuple[SignatureDB, PatternDB, Optional[YaraRules]]` (Plan 3). Every previous test that called it must be updated.
- yara-python install may need libyara-dev system package. Documented at install time.
- YARA cache file is yara-python's binary format, only stable across MINOR versions. Documented.
- Pre-existing `test_malicious_keyword` failure stays untouched in this plan; we'll fix it in the final cleanup phase.
