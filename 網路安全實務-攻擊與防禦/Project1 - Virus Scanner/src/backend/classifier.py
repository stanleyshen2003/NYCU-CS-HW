"""Tier classifier — the only place tier assignment happens.

Policy:
  - skipped (size gate)            -> SKIPPED (file unknown, not scanned)
  - any IDENTITY evidence present  -> HIGH
  - >= 2 evidence records          -> HIGH
  - exactly 1 evidence record      -> SUSPICIOUS
  - no evidence                    -> CLEAN

The classifier never reads `payload` or file bytes. It is testable in
isolation against a list of `Evidence` records.
"""

from __future__ import annotations

from enum import StrEnum
from typing import List

from evidence import Evidence, EvidenceKind


class Tier(StrEnum):
    HIGH = "high"
    SUSPICIOUS = "suspicious"
    CLEAN = "clean"
    SKIPPED = "skipped"


def classify(evidence: List[Evidence], *, skipped: bool) -> Tier:
    if skipped:
        return Tier.SKIPPED
    if any(e.kind == EvidenceKind.IDENTITY for e in evidence):
        return Tier.HIGH
    if len(evidence) >= 2:
        return Tier.HIGH
    if len(evidence) == 1:
        return Tier.SUSPICIOUS
    return Tier.CLEAN
