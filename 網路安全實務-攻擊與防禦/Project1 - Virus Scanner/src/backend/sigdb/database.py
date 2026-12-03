"""
Signature database for Sentinel scanner Layer 1 (exact hash matching).

Combines a Bloom filter (fast "definitely not known" pre-filter) with a
hash map (authoritative lookup). On a typical filesystem >99% of files
are clean, so the Bloom filter rejects them in O(k) without touching the
dict, keeping the lookup path CPU-cache-resident.

Persistence layout (under one output directory):
    hashes.json    — {sha256_hex: {"name", "md5", "source"}}    (SHA256-keyed)
    hashes.bloom   — rbloom binary save format (over the SHA256 keys)
    md5_only.json  — {md5_hex: {"name", "source"}}              (MD5-only entries,
                     e.g. ClamAV main.hdb, which ships no SHA256 column;
                     omitted entirely when there are no MD5-only entries)

Safety: this module never handles malware bytes — only their hashes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Dict, Any

from rbloom import Bloom

# Sized to comfortably hold 1M MalwareBazaar + a few hundred K ClamAV hashes
# at 1% false-positive rate (~2.4 MB on disk).
_BLOOM_CAPACITY = 2_000_000
_BLOOM_FP_RATE = 0.01


def _bloom_hash(s: str) -> int:
    """
    Deterministic 64-bit signed integer hash for rbloom persistence.

    rbloom requires a custom hash_func to enable save/load — the built-in
    Python hash() is randomised per process and cannot be used for
    persistence. We derive a stable hash from SHA-256 of the string,
    truncated to 64 bits and converted to a signed integer so it fits
    in a C long.
    """
    raw = int(hashlib.sha256(s.encode()).hexdigest()[:16], 16)
    # Convert unsigned 64-bit to signed 64-bit
    if raw >= 2**63:
        raw -= 2**64
    return raw


@dataclass
class SignatureDB:
    """A persisted Bloom + hash map of malware SHA256 (and derived MD5) signatures.

    Two backing dicts:
      * `entries`          — SHA256-keyed; covers feeds that publish SHA256
                             (MalwareBazaar, plus the SHA256 column of any
                             multi-hash feed).
      * `md5_only_entries` — MD5-keyed; covers feeds that publish only MD5
                             (ClamAV `main.hdb`).

    `md5_index` is a unified MD5 → value lookup built from both: any entry in
    `entries` that has an `md5` field plus every entry in `md5_only_entries`.
    On collision, SHA256-derived entries win (they carry more metadata).
    """

    bloom: Bloom
    entries: Dict[str, Dict[str, Any]]
    md5_index: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    md5_only_entries: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # --- Construction --------------------------------------------------------

    @classmethod
    def build(cls, entries: Iterable[Dict[str, Any]]) -> "SignatureDB":
        """Build an in-memory SignatureDB from an iterable of entries.

        Each entry must have at least one of "sha256" or "md5". Optional keys:
        "name", "source". Rows with a SHA256 go in `entries` and (if md5 also
        present) are mirrored into `md5_index`. Rows with only an MD5 go in
        `md5_only_entries` and `md5_index`.
        """
        bloom = Bloom(_BLOOM_CAPACITY, _BLOOM_FP_RATE, hash_func=_bloom_hash)
        sha_table: Dict[str, Dict[str, Any]] = {}
        md5_only: Dict[str, Dict[str, Any]] = {}
        md5_index: Dict[str, Dict[str, Any]] = {}
        for entry in entries:
            sha = entry.get("sha256")
            raw_md5 = entry.get("md5")
            md5 = raw_md5.lower() if raw_md5 else None
            value = {
                "name": entry.get("name", "Unknown"),
                "md5": md5,
                "source": entry.get("source", "unknown"),
            }
            if sha:
                key = sha.lower()
                bloom.add(key)
                sha_table[key] = value
                if md5:
                    md5_index.setdefault(md5, value)
            elif md5:
                md5_only.setdefault(md5, value)
                md5_index.setdefault(md5, value)
            # else: row has neither hash — drop silently
        return cls(
            bloom=bloom,
            entries=sha_table,
            md5_index=md5_index,
            md5_only_entries=md5_only,
        )

    @classmethod
    def _rebuild_md5_index(
        cls,
        entries: Dict[str, Dict[str, Any]],
        md5_only_entries: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Build the MD5 -> entry side-index from both backing dicts."""
        md5_index: Dict[str, Dict[str, Any]] = {}
        for value in entries.values():
            md5 = value.get("md5")
            if md5:
                md5_index.setdefault(md5.lower(), value)
        for md5_key, value in md5_only_entries.items():
            md5_index.setdefault(md5_key.lower(), value)
        return md5_index

    # --- Query ---------------------------------------------------------------

    def contains(self, sha256: str) -> bool:
        """Bloom-filter probe. False = definitely not present. True = maybe."""
        return sha256.lower() in self.bloom

    def lookup(self, sha256: str) -> Optional[Dict[str, Any]]:
        """SHA256 lookup. Bloom first, then authoritative dict."""
        key = sha256.lower()
        if key not in self.bloom:
            return None
        return self.entries.get(key)

    def lookup_md5(self, md5: str) -> Optional[Dict[str, Any]]:
        """MD5 lookup. No Bloom (MD5 lookups are the fallback path)."""
        if not md5:
            return None
        return self.md5_index.get(md5.lower())

    @property
    def size(self) -> int:
        return len(self.entries)

    @property
    def md5_size(self) -> int:
        return len(self.md5_index)

    # --- Persistence ---------------------------------------------------------

    def save(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "hashes.json").write_text(json.dumps(self.entries, indent=2))
        (out_dir / "hashes.bloom").write_bytes(self.bloom.save_bytes())
        md5_only_path = out_dir / "md5_only.json"
        if self.md5_only_entries:
            md5_only_path.write_text(json.dumps(self.md5_only_entries, indent=2))
        elif md5_only_path.is_file():
            # Stale artifact from a previous build that had MD5-only entries —
            # remove so subsequent loads don't pick up old data.
            md5_only_path.unlink()

    @classmethod
    def load(cls, in_dir: Path) -> "SignatureDB":
        in_dir = Path(in_dir)
        entries = json.loads((in_dir / "hashes.json").read_text())
        bloom = Bloom.load_bytes(
            (in_dir / "hashes.bloom").read_bytes(), _bloom_hash
        )
        md5_only_path = in_dir / "md5_only.json"
        md5_only_entries = (
            json.loads(md5_only_path.read_text())
            if md5_only_path.is_file()
            else {}
        )
        md5_index = cls._rebuild_md5_index(entries, md5_only_entries)
        return cls(
            bloom=bloom,
            entries=entries,
            md5_index=md5_index,
            md5_only_entries=md5_only_entries,
        )
