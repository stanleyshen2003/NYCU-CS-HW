"""Shannon-entropy detector — ANOMALY when > 7.2 bits/byte."""

from __future__ import annotations

from typing import List

from analyzers.heuristics2 import shannon_entropy
from evidence import Evidence, EvidenceKind

from . import FileMeta

ENTROPY_THRESHOLD = 7.2


def detect(file_bytes: bytes, file_meta: FileMeta) -> List[Evidence]:
    if not file_bytes:
        return []
    try:
        entropy = shannon_entropy(file_bytes)
    except Exception:
        return []
    if entropy <= ENTROPY_THRESHOLD:
        return []
    return [
        Evidence(
            kind=EvidenceKind.ANOMALY,
            detector="entropy",
            reason=f"high entropy ({entropy:.2f} bits/byte)",
            payload={"entropy": entropy, "threshold": ENTROPY_THRESHOLD},
        )
    ]
