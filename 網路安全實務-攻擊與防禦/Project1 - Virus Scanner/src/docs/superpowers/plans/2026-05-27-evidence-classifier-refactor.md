# Sentinel Evidence-Classifier Refactor — Plan 6 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the layered `L1 → L2 → … → L6` scanner architecture with a flat detector fan-out feeding a single 5-line tier classifier. Collapse the 6-tier (`critical/high/medium/suspicious/low/info`) threat system to 3 tiers (`high/suspicious/none`). After this lands, the **only** place tier assignment happens is `classifier.classify()`; detectors emit structured `Evidence` records and the classifier counts them with one privileged rule for `IDENTITY` hits.

**Architecture:** Add `evidence.py` (dataclasses) and `classifier.py` (5-line policy). Add `detectors/` package wrapping each existing engine (`SignatureDB`, `PatternDB`, `YaraRules`, `TLSHRef`, `shannon_entropy`, `pe_anomalies`) into a uniform `detect(bytes, FileMeta) -> list[Evidence]` interface. Rewrite `scanner.py` to: (1) size-gate before fan-out, (2) call all detectors in sequence (cheap-first as a perf optimization, but no first-match-wins semantics), (3) hand the full evidence list to `classify()`, (4) emit a `ThreatResult` carrying `tier` and `evidence: list[Evidence]`. Replace `threats.threat_level` and ~7 per-layer scalar columns with a single `threats.tier` + `threats.evidence_json`. Migrate `scan_summaries` to three counts: `high_count`, `suspicious_count`, `none_count`. Delete `heuristics.py` (legacy L1/L2 module — size is now a gate, magic-byte is dropped).

This is **Plan 6** of an ongoing rewrite. Plans 1–4 built the underlying detection engines (which we keep) and bolted them onto a layered scanner (which we replace). Plan 5 added the `reproduce/` runbook. This plan is the architectural cleanup that those engines were always heading toward.

**Tech Stack:** Python 3.11+ (`StrEnum`, `Literal`, `dataclasses`), Pydantic v2, SQLite (stdlib), pytest, `uv` — all existing. No new dependencies.

**Scope (in):**
- `backend/evidence.py` — `Evidence`, `EvidenceKind`
- `backend/classifier.py` — `Tier`, `classify()`
- `backend/detectors/` — one wrapper per engine: `signature_db.py`, `pattern_db.py`, `yara.py`, `tlsh.py`, `entropy.py`, `pe_anomaly.py`
- `backend/scanner.py` — rewritten: size gate → fan-out → classifier
- `backend/models.py` — `tier: Literal["high","suspicious","none"]`, `evidence: list[Evidence]`, `skipped_reason: Optional[str]`
- `backend/constants.py` — drop `THREAT_LEVELS`; add `SIZE_LIMIT_BYTES` default
- `backend/db.py` — new schema: `threats(tier, evidence_json, skipped_reason)`, `scan_summaries(high_count, suspicious_count, none_count)`; drop legacy columns
- `backend/main.py` — surface the new fields in stream events and `/scans`, `/scan/{id}` payloads
- `reproduce/verify_db.sh` — assert EICAR at `tier="high"` (not `medium`)
- Test fixtures: a clean text file, EICAR, a multi-detector hit, an oversize file
- New tests: `test_classifier.py` (table-driven), `test_detectors.py` (one class per detector wrapper), updated `test_scanner.py`, `test_api.py`, `test_db_migration.py`

**Scope (out — deferred):**
- L3 MD5 lookup (wiring `main.hdb` MD5 entries through `signature_db` detector). Tracked as design.md §16. Worth doing soon but a self-contained follow-up.
- Per-rule YARA severity (rule metadata → richer evidence payload). `CONTENT` evidence shape is uniform for now.
- Frontend updates. UI work happens after this lands and the new NDJSON shape is stable. The frontend will get a separate plan.
- Old DB in-place rewrite. We document `./reproduce/clean_db.sh` as the migration step; no SQL `ALTER` gymnastics to drop columns.
- Multi-file streaming detector parallelism. Detectors still run sequentially per file; this is correctness work, not perf work.

**Safety invariant (unchanged):** Sentinel only loads *hashes and signatures*, never live malware. The only malware-shaped artifact in the repo is `demo/eicar.txt`.

---

## Result Shape

Before (legacy):
```json
{
  "threat_level": "medium",
  "detection_layer": "L3",
  "detection_reason": "Signature match: EICAR Test File (canonical)",
  "hash_sha256": "275a021b...",
  "hash_md5": null,
  "detection_offset": null,
  "yara_rule_tags": null,
  "heuristic_signals": null,
  "tlsh_distance": null
}
```

After (new):
```json
{
  "tier": "high",
  "evidence": [
    {
      "kind": "identity",
      "detector": "signature_db",
      "reason": "SHA256 match: EICAR Test File (canonical)",
      "payload": {
        "sha256": "275a021b...",
        "md5": null,
        "source": "signatures.json"
      }
    }
  ],
  "skipped_reason": null
}
```

Every legacy scalar (`detection_offset`, `yara_rule_tags`, `heuristic_signals`, `tlsh_distance`, `hash_sha256`, `hash_md5`) now lives inside the appropriate detector's `payload`. The classifier never reads `payload` — only `kind` and `len(evidence)`.

---

## File Structure

**Create:**
- `backend/evidence.py` — `EvidenceKind` (StrEnum: `IDENTITY`, `CONTENT`, `SIMILARITY`, `ANOMALY`), `Evidence` dataclass
- `backend/classifier.py` — `Tier` (StrEnum: `HIGH`, `SUSPICIOUS`, `NONE`), `classify(evidence, *, skipped) -> Tier | None`
- `backend/detectors/__init__.py`
- `backend/detectors/signature_db.py` — wraps `SignatureDB.lookup_sha256` → IDENTITY evidence
- `backend/detectors/pattern_db.py` — wraps `PatternDB.scan_file` → one CONTENT evidence per match (or one summarized record if matches are noisy)
- `backend/detectors/yara.py` — wraps `YaraRules.scan` → one CONTENT evidence per rule match
- `backend/detectors/tlsh.py` — wraps `TLSHRef.nearest` → SIMILARITY evidence when distance < 70
- `backend/detectors/entropy.py` — wraps `shannon_entropy` → ANOMALY when > 7.2
- `backend/detectors/pe_anomaly.py` — wraps `pe_anomalies` → ANOMALY when at least one anomaly is found
- `backend/tests/test_classifier.py` — table-driven truth-table tests
- `backend/tests/test_detectors.py` — per-detector wrapper tests
- `backend/tests/fixtures/multi_detector.bin` — synthetic file that trips ≥2 detectors (high-entropy random bytes + an `MZ` header)

**Modify:**
- `backend/scanner.py` — rewrite around size gate + fan-out + classifier
- `backend/models.py` — `ThreatResult` / `StreamThreatEvent` use new shape
- `backend/constants.py` — remove `THREAT_LEVELS`; add `SIZE_LIMIT_BYTES = 256 * 1024 * 1024`
- `backend/db.py` — new schema in `init_db()`; rewrite `add_threat()`, `increment_summary()`, read helpers
- `backend/main.py` — adjust streaming envelope and history endpoints
- `backend/tests/test_scanner.py` — update assertions for new shape
- `backend/tests/test_api.py` — update streaming-envelope assertions
- `backend/tests/test_db_migration.py` — new test that fresh `init_db()` produces only new columns
- `reproduce/verify_db.sh` — change accepted tier for EICAR to exactly `high`
- `reproduce/verify_db.py` — same; tighten the row schema check

**Delete:**
- `backend/heuristics.py` — L1/L2 logic. Size moves to the gate; magic-byte goes away.
- `backend/tests/test_heuristics.py` — covered by `test_detectors.py` (for size gate) and removed for magic-byte.

---

## Tasks

### 1 — Build the core abstractions (no scanner changes yet)

- [ ] **1.1** Write `backend/evidence.py` with `EvidenceKind` (StrEnum) and `Evidence` (frozen dataclass with `kind`, `detector`, `reason`, `payload: dict`).
- [ ] **1.2** Write `backend/classifier.py` with `Tier` (StrEnum) and `classify(evidence, *, skipped)` — the 5-line policy from design.md §6.
- [ ] **1.3** Write `test_classifier.py` as a single table-driven test. One row per branch of the classifier (skipped, identity-short-circuit, ≥2, =1, =0). Include a row with `IDENTITY` + nothing else, and a row with `IDENTITY` + other evidence (still `high`).
- [ ] **1.4** Run `uv run pytest tests/test_classifier.py -v` — all rows pass.

### 2 — Wrap each engine into a detector

Each detector file exposes a single function `detect(file_bytes: bytes, file_meta: FileMeta) -> list[Evidence]` and never raises. Failure modes (parse errors, empty digests, etc.) return `[]`.

- [ ] **2.1** `detectors/signature_db.py` — compute SHA256, look up in `SignatureDB`, return one `IDENTITY` evidence on hit. Include MD5 and source in `payload`.
- [ ] **2.2** `detectors/pattern_db.py` — call `PatternDB.scan_file`, collapse the match list into one `CONTENT` evidence with `payload={"pattern_name": ..., "offset": ..., "fragment_count": ...}`. Pick the lowest-offset match if multiple fire — the rest go in `payload["additional_matches"]: int`.
- [ ] **2.3** `detectors/yara.py` — call `YaraRules.scan`, return **one `CONTENT` evidence per matched rule** (multiple YARA rules on one file each count toward the `≥2` rule).
- [ ] **2.4** `detectors/tlsh.py` — call `TLSHRef.nearest`, return one `SIMILARITY` evidence when `distance < 70`. Include `family` and `distance` in `payload`.
- [ ] **2.5** `detectors/entropy.py` — compute Shannon entropy; if `> 7.2`, return one `ANOMALY` evidence with `payload={"entropy": <value>}`.
- [ ] **2.6** `detectors/pe_anomaly.py` — if file starts with `MZ`, call `pe_anomalies`; if any anomaly, return one `ANOMALY` evidence with `payload={"anomalies": [<list>]}`. Non-PE files → `[]`.
- [ ] **2.7** Write `test_detectors.py` — one test class per detector wrapper. Each class has at least: `test_clean_file_returns_empty`, `test_match_returns_evidence_with_expected_shape`, `test_malformed_input_returns_empty`. Use existing fixtures where possible; add `multi_detector.bin` if needed.
- [ ] **2.8** Run `uv run pytest tests/test_detectors.py -v` — all pass.

### 3 — Rewrite the scanner

- [ ] **3.1** Define `SIZE_LIMIT_BYTES` in `constants.py` (default `256 * 1024 * 1024`). Remove `THREAT_LEVELS`.
- [ ] **3.2** Rewrite `scanner.py`:
  - Read file metadata (path, size). If `size > SIZE_LIMIT_BYTES`, emit a `ThreatResult(tier="none", evidence=[], skipped_reason="too_large", size_limit_bytes=SIZE_LIMIT_BYTES)` and continue.
  - Otherwise load bytes, run all six detectors in sequence (cheap order: `signature_db` → `entropy` → `pe_anomaly` → `tlsh` → `pattern_db` → `yara`).
  - **Perf optimization (optional):** if `signature_db` returned an IDENTITY hit, skip `yara` (the single most expensive detector). Document the skip in `payload["short_circuited"]` so it's auditable. *Implement this only if test runtime regresses by >20%.*
  - Call `classify(evidence, skipped=False)`. If `None`, do not emit anything.
  - Otherwise emit `ThreatResult(tier=..., evidence=evidence, skipped_reason=None)`.
- [ ] **3.3** Delete `heuristics.py`. Update any imports — grep first: `grep -rn "from heuristics" backend/`.
- [ ] **3.4** Update `test_scanner.py` for the new shape: assertions become `result.tier`, `result.evidence`. Drop assertions on `detection_layer` and per-tier columns.
- [ ] **3.5** Run `uv run pytest tests/test_scanner.py -v` — all pass.

### 4 — Update the API & models

- [ ] **4.1** `models.py`:
  - `Tier = Literal["high", "suspicious", "none"]`
  - `EvidenceRecord` Pydantic model mirroring the `Evidence` dataclass (`kind`, `detector`, `reason`, `payload: dict`).
  - `ThreatResult`: replace `threat_level` etc. with `tier: Tier`, `evidence: list[EvidenceRecord]`, `skipped_reason: Optional[str]`, `size_limit_bytes: Optional[int]`. Keep `file_path`, `file_size_bytes`, `detected_timestamp`.
  - `StreamThreatEvent`: same fields.
  - `ScanSummary`: fields are now `high_count`, `suspicious_count`, `none_count`. Drop the four legacy `_count` fields.
- [ ] **4.2** `main.py`:
  - Stream event shape matches `StreamThreatEvent`.
  - `/scans` and `/scan/{id}` use the new `ScanSummary`. Threat objects under `/scan/{id}` include the full `evidence` list (rehydrated from `evidence_json`).
- [ ] **4.3** Update `test_api.py` to assert the new stream envelope and history payloads.
- [ ] **4.4** Run `uv run pytest tests/test_api.py -v` — all pass.

### 5 — Migrate the SQLite schema

- [ ] **5.1** Rewrite `db.init_db()`:
  - `threats` table: `id`, `scan_id`, `file_path`, `file_size_bytes`, `tier`, `evidence_json`, `skipped_reason`, `detected_timestamp`.
  - `scan_summaries` table: `scan_id`, `high_count`, `suspicious_count`, `none_count`.
  - Remove all legacy `_ensure_column` calls for `detection_layer`, `hash_md5`, `detection_offset`, `yara_rule_tags`, `heuristic_signals`, `tlsh_distance`, `suspicious_count`.
- [ ] **5.2** Rewrite `add_threat()` to accept a `ThreatResult` and write `(tier, evidence_json=json.dumps(...), skipped_reason)`.
- [ ] **5.3** Rewrite `increment_summary()` to dispatch on `tier` (only three branches now).
- [ ] **5.4** Rewrite the read helpers (`list_scans`, `get_scan_detail`) to project `tier` and decode `evidence_json` back into evidence dicts.
- [ ] **5.5** Write `test_db_migration.py`:
  - Fresh `init_db()` on an empty file creates exactly the new schema (assert column lists).
  - Inserting a `tier='none'` row with `evidence_json='[]'` succeeds and `none_count` increments.
  - A row with `tier='high'` and a one-IDENTITY-evidence JSON round-trips correctly.
- [ ] **5.6** Run `uv run pytest tests/test_db_migration.py -v` — all pass.

### 6 — Update the reproduce/ runbook

- [ ] **6.1** `reproduce/verify_db.py`: replace the `level in ("medium","high")` accept-list with a strict `level == "high"` check. Change the row projection to `(tier, evidence_json, skipped_reason)`. Add a check that `evidence_json` parses as JSON and contains exactly one record with `kind="identity"` and `detector="signature_db"`.
- [ ] **6.2** Update the success message: `OK: EICAR detected by signature_db at tier=high`.
- [ ] **6.3** Update `reproduce/README.md` `Expected after step 5` block to reflect the new shape.

### 7 — Full integration check

- [ ] **7.1** Run the full test suite: `uv run pytest tests/ -v`. All tests must pass.
- [ ] **7.2** Run the reproduce flow end-to-end:
  ```bash
  ./reproduce/clean_db.sh
  ./reproduce/build_sigdb.sh
  ./reproduce/run_backend.sh &
  sleep 3
  ./reproduce/scan_demo.sh
  ./reproduce/verify_db.sh        # must report tier=high
  ./reproduce/verify_db.sh --dump  # spot-check evidence_json shape
  ```
- [ ] **7.3** Scan a multi-detector fixture (`tests/fixtures/multi_detector.bin` if usable, or a real packed sample if available) end-to-end and confirm the resulting threat shows `tier="high"` with ≥2 evidence records.
- [ ] **7.4** Scan an oversize file (or simulate by lowering `SIZE_LIMIT_BYTES` temporarily) and confirm the row appears with `tier="none"`, `skipped_reason="too_large"`, `evidence_json="[]"`, and increments `none_count`.

### 8 — Documentation & cleanup

- [ ] **8.1** Update `README.md` (project root): change the demo section's expected output to `tier=high` and the new field shape.
- [ ] **8.2** Update `backend/README.md` if it has anything stale on tiers (currently it is empty/minimal).
- [ ] **8.3** Verify `design.md` §16 (gap table) — once this plan lands, mark the refactor as complete and condense §16 into a "history" note.

---

## Done When

- [ ] `classifier.py` exists with the 5-line policy and `test_classifier.py` exhaustively covers every branch.
- [ ] All six detector wrappers exist under `detectors/` and produce uniform `list[Evidence]`.
- [ ] `scanner.py` is rewritten around the size gate + fan-out + classifier pattern. No `L1..L6` strings anywhere in the codebase except inside `Implementation history` table in design.md.
- [ ] `models.py`, `db.py`, `main.py` all use `tier`, `evidence`, `skipped_reason` exclusively. No code path emits or reads `threat_level`, `detection_layer`, `hash_sha256`, or any of the per-layer scalar fields.
- [ ] `heuristics.py` is deleted.
- [ ] `reproduce/verify_db.sh` strictly requires `tier='high'` for EICAR.
- [ ] All tests pass: `uv run pytest tests/ -v` reports 89+ green (some old tests removed, new tests added — final count may differ).
- [ ] End-to-end reproduce flow demonstrates EICAR at `tier='high'`, an oversize file at `tier='none'`, and (if a multi-detector fixture is available) a `tier='high'` row with ≥2 evidence records.
- [ ] `design.md` §16 is updated to reflect that the refactor is complete.

---

## Notes on the classifier's `IDENTITY` short-circuit

A SHA256 match against a curated bad-list is the strongest possible signal — it means "the literal bytes of this file have been previously identified as malware." Demoting it to `suspicious` just because no other detector also fired would be wrong. The short-circuit also keeps EICAR-style canonical test files reaching `high` even though they tend to trip nothing else.

If we ever add a noisier hash source (e.g., user-submitted reports without curation), introduce a `source` field check inside the short-circuit:

```python
if any(e.kind == EvidenceKind.IDENTITY and e.payload.get("source") in TRUSTED_SOURCES for e in evidence):
    return Tier.HIGH
```

But until then, the rule stays simple: any IDENTITY → high.
