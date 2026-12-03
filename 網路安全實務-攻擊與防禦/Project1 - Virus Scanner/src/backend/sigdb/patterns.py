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

    # pyahocorasick's default mode is KEY_STRING (Unicode strings only).
    # We transparently encode bytes <-> str using latin-1, which gives a
    # perfect 1-to-1 mapping for all 256 byte values.
    _ENC = "latin-1"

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
                db.automaton.add_word(frag_bytes.decode(cls._ENC), (sig.sig_id, idx))
        db.automaton.make_automaton()
        db._finalized = True
        return db

    def scan_bytes(self, data: bytes) -> List[PatternMatch]:
        """Scan a bytes-blob for pattern matches. Returns one match per sig."""
        if not self._finalized:
            raise RuntimeError("PatternDB.scan_bytes called before build()")
        # Collect raw AC hits: sig_id -> [(frag_idx, end_offset)]
        hits: Dict[int, List[tuple]] = {}
        for end_offset, value in self.automaton.iter(data.decode(self._ENC)):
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
            # prev_end starts at -2 so that a fragment at offset 0 passes the
            # "start > prev_end + 1" gap check on the very first iteration.
            prev_end = -2
            ordered = True
            first_start: Optional[int] = None
            for i in range(n):
                frag_len = len(sig.fragments[i])
                # Require that each fragment starts strictly after the previous
                # fragment ends (i.e. start > prev_end, which is
                # end - frag_len + 1 > prev_end, meaning at least 1 byte gap).
                # This matches ClamAV '*' semantics: the wildcard separates
                # non-overlapping, non-adjacent byte sequences.
                candidates = [e for e in by_frag[i] if e - frag_len + 1 > prev_end + 1]
                if not candidates:
                    ordered = False
                    break
                end = min(candidates)
                if first_start is None:
                    first_start = end - frag_len + 1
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
