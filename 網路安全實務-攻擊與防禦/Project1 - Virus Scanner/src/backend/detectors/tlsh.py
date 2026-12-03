"""TLSH detector — emits SIMILARITY evidence on near-match (distance < 70)."""

from __future__ import annotations

from typing import List, Optional

import tlsh as _tlsh

from evidence import Evidence, EvidenceKind
from sigdb.tlsh_ref import TLSHRef

from . import FileMeta

TLSH_DISTANCE_THRESHOLD = 70


def detect(
    file_bytes: bytes,
    file_meta: FileMeta,
    *,
    tlsh_ref: Optional[TLSHRef],
) -> List[Evidence]:
    if tlsh_ref is None or not tlsh_ref.entries:
        return []
    try:
        digest = _tlsh.hash(file_bytes)
    except Exception:
        return []
    if not digest:
        return []
    hit = tlsh_ref.nearest_match(digest, max_distance=TLSH_DISTANCE_THRESHOLD)
    if hit is None:
        return []
    family, distance = hit
    return [
        Evidence(
            kind=EvidenceKind.SIMILARITY,
            detector="tlsh",
            reason=f"TLSH near-match: {family} (distance {distance})",
            payload={
                "family": family,
                "distance": distance,
                "digest": digest,
            },
        )
    ]
