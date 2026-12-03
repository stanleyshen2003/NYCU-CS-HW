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
