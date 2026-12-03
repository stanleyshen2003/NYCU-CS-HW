"""PatternDB detector — emits one CONTENT evidence per file on Aho-Corasick hit.

A file may match many ClamAV patterns; we collapse them into a single
`CONTENT` evidence with the lowest-offset match in the payload and the
remaining match count under `additional_matches`. This keeps the classifier's
`>=2` rule oblivious to "how noisy was ClamAV on this one file".
"""

from __future__ import annotations

from typing import List, Optional

from evidence import Evidence, EvidenceKind
from sigdb.patterns import PatternDB

from . import FileMeta


def detect(
    file_bytes: bytes,
    file_meta: FileMeta,
    *,
    pattern_db: Optional[PatternDB],
) -> List[Evidence]:
    if pattern_db is None:
        return []
    try:
        matches = pattern_db.scan_bytes(file_bytes)
    except Exception:
        return []
    if not matches:
        return []
    first = min(matches, key=lambda m: m.offset)
    return [
        Evidence(
            kind=EvidenceKind.CONTENT,
            detector="pattern_db",
            reason=f"Pattern match: {first.name} at offset {first.offset}",
            payload={
                "pattern_name": first.name,
                "offset": first.offset,
                "fragment_count": len(matches),
                "additional_matches": max(0, len(matches) - 1),
            },
        )
    ]
