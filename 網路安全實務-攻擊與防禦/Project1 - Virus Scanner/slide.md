# Sentinel Scanner — Slide Deck (10 min)

> Proposed structure for the project presentation. Each slide carries a **time
> budget**, **content bullets** (what appears on screen), **speaker notes**
> (what to say), and **source references** (where the content lives in this
> repo). Total budget ≈ 10:00 with ~30 s of slack for transitions.
>
> Coverage map vs. the project brief:
>
> | Brief item | Slide |
> |---|---|
> | Overall system structure (end-to-end pipeline) | 3 |
> | Phase I — Database Design (JSON/CSV, MD5/SHA-256, hex patterns) | 4, 5 |
> | Phase II — Scanning Engine (file traversal, bitwise comparison) | 6, 7 |
> | Phase III — Heuristic Analysis (suspicious behaviors) | 8 |
> | Phase IV — Reporting & UI (infected paths, threat levels, timestamps) | 10 |
> | Deliverable: Data-structure justification (Hash Map / Bloom Filter) | 5 |
> | Deliverable: EICAR-in-complex-folder demo | 12 |
> | Deliverable: Source code | 3, 13 |

---

## Slide 1 — Title  ·  15 s

**On screen**
- **Sentinel Scanner** — A Functional Signature-Based Virus Scanner
- *2026 NS Project*
- Presenter · date · repo URL

**Speaker notes**
- 1 sentence: "We built a multi-detector virus scanner that classifies files
  using independent evidence sources and a single classifier."
- Move on quickly — the substance lives later.

---

## Slide 2 — Problem & Goals  ·  45 s

**On screen**
- Malware hides — packed binaries, polymorphism, novel variants.
- A scanner has to be **accurate**, **fast**, and **explainable**.
- Our five goals:
  1. Exact detection (known-bad hashes & byte patterns)
  2. Fuzzy detection of variants (TLSH locality-sensitive hashing)
  3. Heuristic flagging (entropy + PE anomalies)
  4. One simple, testable classification policy
  5. Streaming, real-time results + persistent history

**Speaker notes**
- Frame the design tension: too lax = false negatives, too eager = false
  positives. The classifier is the place we tune that trade-off — and there is
  exactly one classifier in the code (single source of truth).

**Sources**: `design.md` §1

---

## Slide 3 — Overall Structure  ·  75 s

**On screen** — one end-to-end diagram covering the full request lifecycle:

```
       ┌──────────────────────────┐
       │   Next.js Frontend       │   user picks a directory or uploads a .zip
       │   ScanForm · Results     │   renders the live NDJSON stream + history
       │   ScanHistory · Filters  │
       └────────────┬─────────────┘
                    │ HTTP — multipart upload or JSON
                    ↓ NDJSON stream back ←──┐
       ┌──────────────────────────┐         │
       │   FastAPI Backend        │         │
       │   /scan  /scan/upload    │  events: start · progress* · threat* · complete
       │   /scans /scan/{id}      │         │
       └────────────┬─────────────┘         │
                    │                       │
                    ↓                       │
       ┌──────────────────────────┐         │
       │   DirectoryScanner       │         │
       │                          │         │
       │  ┌────────────────────┐  │         │
       │  │ size gate          │──┼──→ skipped (file too large)
       │  └─────────┬──────────┘  │         │
       │            ↓             │         │
       │  ┌────────────────────┐  │         │
       │  │ 6-detector fan-out │  │         │
       │  │  ─ signature_db    │←─┼── data/sigdb/   (loaded once at startup)
       │  │  ─ pattern_db      │←─┼──   hashes.json + hashes.bloom
       │  │  ─ yara            │←─┼──   patterns.json
       │  │  ─ tlsh            │←─┼──   yara_rules.cache
       │  │  ─ entropy         │  │      tlsh_ref.json
       │  │  ─ pe_anomaly      │  │
       │  └─────────┬──────────┘  │
       │            ↓             │
       │  list[Evidence]          │
       │            ↓             │
       │  ┌────────────────────┐  │
       │  │ classifier         │──┼──→ tier ∈ {high, suspicious, clean, skipped}
       │  │ (5 if-statements)  │  │
       │  └─────────┬──────────┘  │
       │            ↓             │
       │  ThreatResult ───────────┼──→ NDJSON event ─────────┐
       └──────────────────────────┘                          │
                    │                                        │
                    ↓                                        │
       ┌──────────────────────────┐                          │
       │   SQLite (sentinel.db)   │                          │
       │   scans · threats        │←─── persisted in parallel┘
       │   scan_summaries         │      (so /scans + /scan/{id} can re-render later)
       └──────────────────────────┘
```

**Speaker notes**
- Walk top-to-bottom in three sentences:
  1. Frontend hands the backend a directory path or a zip; the backend opens
     an **NDJSON stream** back — the rest of the talk is what happens between
     those two arrows.
  2. Inside the scanner, every file passes the **size gate**, then runs through
     **all six detectors in parallel** (no first-match-wins), producing an
     evidence list that the **classifier** turns into one of four tiers.
  3. Every emitted result is **streamed back to the UI** *and* **persisted to
     SQLite** at the same time — that's how scan history works.
- Call out the two invariants:
  - file bytes are read **once** per file
  - the signature DB is loaded **once at process start**

**Sources**: `design.md` §2, `backend/main.py`, `backend/scanner.py`

---

## Slide 4 — Phase I · Signature Database (sources)  ·  45 s

**On screen**
- **What goes in** (public, hashes/signatures only — never live malware):
  - MalwareBazaar full CSV — SHA256, MD5, TLSH, family
  - ClamAV `main.hdb` — MD5 hashes
  - ClamAV `main.ndb` — hex byte patterns
  - YARA-Forge Core — community rule pack
  - EICAR canonical SHA256 — hardcoded baseline
- **What comes out** (`data/sigdb/`, never committed):
  - `hashes.json` + `hashes.bloom` · `patterns.json` · `yara_rules.cache` · `tlsh_ref.json`
- Built deterministically by `scripts/build_sigdb.py`.

**Speaker notes**
- Why these four sources? They cover different evidence kinds (identity /
  content / similarity). One source ≠ one detector — MalwareBazaar feeds both
  the hash detector and the TLSH detector.
- Safety call-out: only the EICAR text lives in the repo; everything else is
  fetched on demand.

**Sources**: `design.md` §7, §8, `backend/sigdb/builder.py`, `backend/scripts/`

---

## Slide 5 — Data Structures: Bloom Filter + Hash Map  ·  75 s  *(report deliverable)*

**On screen** — side-by-side
- **Why not pure HashMap?**
  - 1M+ SHA256 entries × 32 B = ~30 MB in RAM
  - Every file forces a string-compare hashtable lookup
- **Why not pure Bloom?**
  - Probabilistic — false positives only; can't extract `family` / `md5` / `source`
- **Our choice: Bloom *gates* HashMap**
  - `rbloom` Bloom filter — ~5 MB, ~1 % FP rate, near-instant reject
  - Confirm on hit with `hashes.json` HashMap (deterministic, full payload)
  - `md5_index` rebuilt in memory from `hashes.json` on load — fallback path when SHA256 misses
- **For byte patterns** — Aho-Corasick automaton (`pyahocorasick`) — single pass over file bytes matches **all** patterns simultaneously (no nested loop)
- **For TLSH** — small linear-scan reference list (~thousands of entries) — Hamming-distance comparisons are cheap enough

**Speaker notes**
- This is the slide the report deliverable lives on. Spend the time.
- Mention the trade-off: Bloom is wrong sometimes (false positives), so we
  always confirm with the HashMap before emitting evidence. The Bloom buys
  speed; the HashMap buys correctness.
- Aho-Corasick is O(n + m + z) — file length + pattern total + matches — so we
  don't pay per-pattern cost.

**Sources**: `design.md` §8, `backend/sigdb/database.py`, `backend/sigdb/patterns.py`

---

## Slide 6 — Phase II · Scanning Engine  ·  60 s

**On screen**
- **File traversal** — `os.walk()` ignores dotfiles + symlinks; per-file size check
- **Size gate** — files > 256 MB short-circuit to `tier="skipped"` (memory safety)
- **Read-once contract** — file bytes loaded **once**, passed by reference to every detector
- **Detector fan-out** — all six detectors run on every file:
  - identity: `signature_db`
  - content: `pattern_db`, `yara`
  - similarity: `tlsh`
  - anomaly: `entropy`, `pe_anomaly`
- Each detector returns 0+ `Evidence` records — **never raises** on malformed input

**Speaker notes**
- The brief says "bitwise comparison algorithms" — that's exactly what
  Aho-Corasick over the .ndb byte patterns is (slide 7).
- Resilience point: detectors degrade to "no evidence" rather than failing the
  scan. A corrupt PE just means `pe_anomaly` returns `[]`.

**Sources**: `design.md` §2, §3, `backend/scanner.py`

---

## Slide 7 — Byte-pattern matching: Aho-Corasick & YARA  ·  60 s

**On screen**
- **ClamAV `.ndb`** — hex patterns (target types 0/1/7)
  - Parsed at build time → `pyahocorasick` automaton
  - `latin-1`-encoded byte fragments serialised as `patterns.json`
- **YARA-Forge Core** — text + meta + condition language
  - Compiled at build time → `yara_rules.cache` (yara-python binary)
  - Full rule `meta` dict (~17 keys: `severity`, `score`, `description`, `malware_family`, `reference`, …) propagated into evidence payload
- **What "bitwise comparison" looks like in code**
  - Aho-Corasick: a single trie walk → all matches found in one pass
  - Far better than naive `bytes.find()` per pattern (millions of patterns make that infeasible)

**Speaker notes**
- This is the "Phase II — bitwise comparison" slide. Linger on the
  Aho-Corasick efficiency story; it directly answers the brief.
- Quick mention: YARA rules let us express conditions that pure byte patterns
  can't (e.g., "PE with RWX section AND obfuscated string table").

**Sources**: `design.md` §3, `backend/sigdb/patterns.py`, `backend/sigdb/yara_rules.py`

---

## Slide 8 — Phase III · Heuristic Analysis  ·  75 s

**On screen** — three independent heuristics:
- **Shannon entropy** — `entropy > 7.2 bits/byte` → likely packed/encrypted → ANOMALY
- **PE anomalies** (Portable Executable structural checks via `pefile`):
  - section count outside `[1..16]`
  - RWX section present (read+write+executable — classic packer signature)
  - implausible `TimeDateStamp` (future-dated or epoch-zero)
- **TLSH fuzzy similarity** — locality-sensitive hash, distance < 70 to a known-malware TLSH → SIMILARITY (catches variants without an exact hash hit)

**Speaker notes**
- The brief mentions "unauthorized API calls" — we picked **structural** PE
  anomalies instead, because they:
  - cover the same hiding behavior (packers, droppers, custom loaders)
  - work statically (no need to execute the file — safer)
  - are cheap (`pefile` parse is < 1 ms for typical binaries)
- Why TLSH at all? Polymorphic malware changes bytes but keeps overall
  structure — TLSH catches "close-enough" siblings of known families.

**Sources**: `design.md` §3, `backend/analyzers/heuristics2.py`,
`backend/detectors/{entropy,pe_anomaly,tlsh}.py`

---

## Slide 9 — Evidence model + 4-tier classifier  ·  60 s

**On screen**
- **Every detection becomes an Evidence record**:
  ```
  kind      = identity | content | similarity | anomaly
  detector  = "signature_db" | "yara" | ...
  reason    = human-readable string
  payload   = detector-specific dict
  ```
- **The classifier — one function, no exceptions**:
  ```python
  if skipped:                                 -> SKIPPED
  if any IDENTITY evidence:                   -> HIGH
  if len(evidence) >= 2:                      -> HIGH
  if len(evidence) == 1:                      -> SUSPICIOUS
  else (zero evidence, fully scanned):        -> CLEAN
  ```
- **Why this works**
  - IDENTITY = SHA256 match = "this exact known-bad binary" — never demote
  - 2 independent signals corroborate each other — strong confidence
  - 1 lone heuristic is too false-positive-prone for HIGH — surface for triage

**Speaker notes**
- This is the most-tested file in the project — table-driven tests, one row
  per branch (see `test_classifier.py`).
- The classifier **never** reads file bytes or the signature DB. That makes
  the policy testable in isolation, which is the whole point of the design.

**Sources**: `design.md` §5, §6, `backend/classifier.py`, `backend/tests/test_classifier.py`

---

## Slide 10 — Phase IV · Reporting & UI  ·  60 s

**On screen**
- **Streaming NDJSON** — one JSON object per line, parsed incrementally:
  `start` → `progress*` → `threat*` → `complete`
- **Persistent SQLite history** — three tables: `scans`, `threats`, `scan_summaries`
  - threat row: `tier`, `evidence_json`, `skipped_reason`, `detected_timestamp` — covers every brief field (infected paths, threat levels, timestamps)
- **Next.js frontend**
  - real-time results table with tier badges
  - filter by tier / detector
  - per-detector evidence chips with reason text
  - history list with re-open of any past scan
  - tier color palette: `high` red · `suspicious` yellow · `clean` gray · `skipped` amber

**Speaker notes**
- Why NDJSON streaming and not WebSocket? Same UX, half the moving parts —
  `fetch()` + a line-buffered parser is enough; XHR for uploads to drive the
  progress bar.
- Show the screen briefly (`eicar-mixed-scan-result.png` or live UI).

**Sources**: `design.md` §9, §10, `backend/main.py`, `frontend/components/*`

---

## Slide 11 — Beyond the spec: Zip upload + safety  ·  30 s

**On screen**
- `POST /scan/upload` — user can upload a `.zip` instead of a server path
- **Safety guards** (all in `backend/upload.py`):
  - 100 MB upload cap
  - reject path-traversal (`../`) and absolute paths
  - reject zip-bombs (uncompressed > 1 GB **or** ratio > 10×)
  - skip symlink entries
  - `realpath` check on each extraction target stays under temp dir
- Cleanup in `finally` — temp zip + extraction dir always removed.

**Speaker notes**
- One-sentence stop: "We added this so people could scan ZIPs without
  exposing the server filesystem."
- Don't dwell — keep the demo coming.

**Sources**: `design.md` §18, `backend/upload.py`

---

## Slide 12 — Live Demo  ·  90 s  *(demo deliverable)*

**On screen** — the dev server, side-by-side with a terminal:

1. Show the nested folder under `demo/`:
   ```
   demo/
     subdir-a/
       clean.txt
       deeper/
         eicar.txt        ← the hidden EICAR
     subdir-b/
       benign.pdf
   ```
2. In the UI, paste the path → **Start Scan**.
3. Stream events fly past — `progress` updates, then a single `threat`
   event with `tier="high"`.
4. Open the threat row — show the `Evidence` chip:
   `identity / signature_db / SHA256 match: EICAR Test File (canonical)`.
5. Open scan history → click the same scan → schema-faithful detail page.
6. *(stretch)* Drop `demo/eicar-mixed.zip` into the upload tab — same flow,
   path shown as `eicar-mixed.zip/eicar.txt`.

**Speaker notes**
- Have the dev server pre-warmed; do **not** rebuild the sigdb live.
- If something hangs, fall back to the screenshots in repo root
  (`eicar-mixed-scan-result.png`, `skipped-tier-live.png`).

**Sources**: `demo/eicar.txt`, `demo/eicar-mixed.zip`, `reproduce/scan_demo.sh`

---

## Slide 13 — Recap & Reproducibility  ·  30 s

**On screen**
- **What we delivered**
  - 4 brief phases — DB · Engine · Heuristics · Reporting/UI
  - + zip upload, + 4-tier evidence-classifier model, + 100+ pytest cases
- **Anyone can rebuild it from scratch**
  ```
  ./reproduce/build_sigdb.sh
  ./reproduce/clean_db.sh
  ./reproduce/run_backend.sh
  ./reproduce/scan_demo.sh
  ./reproduce/verify_db.sh
  ```
- Repo URL · "Questions?"

**Speaker notes**
- Reinforce: a grader can clone the repo and reach a passing EICAR demo in
  one terminal session. That's the demo deliverable in script form.

**Sources**: `design.md` §15, `reproduce/`

---

## Time budget summary

| #  | Slide                                | Budget |
|----|--------------------------------------|--------|
| 1  | Title                                | 0:15   |
| 2  | Problem & Goals                      | 0:45   |
| 3  | Overall Structure (pipeline)         | 1:15   |
| 4  | Phase I — Signature DB sources       | 0:45   |
| 5  | Data Structures (Bloom + HashMap)    | 1:15   |
| 6  | Phase II — Scanning Engine           | 1:00   |
| 7  | Byte-pattern matching (AC + YARA)    | 1:00   |
| 8  | Phase III — Heuristic Analysis       | 1:15   |
| 9  | Evidence + 4-tier classifier         | 1:00   |
| 10 | Phase IV — Reporting & UI            | 1:00   |
| 11 | Beyond the spec — zip upload         | 0:30   |
| 12 | Live Demo                            | 1:30   |
| 13 | Recap & Reproducibility              | 0:30   |
|    | **Total**                            | **12:00 nominal · ~10:00 with tight delivery** |

> Tip for delivery: slides 3, 5, 8, and 12 are the **load-bearing** ones
> (overall structure, data-structure deliverable, heuristic depth, demo
> deliverable). If you're running long, trim slides 7 and 11 first — both can
> drop to ~30 s without sacrificing brief coverage.
