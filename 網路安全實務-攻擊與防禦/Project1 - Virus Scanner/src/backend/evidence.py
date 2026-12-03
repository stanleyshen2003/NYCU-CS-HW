"""Structured detector outputs.

A detector emits zero or more `Evidence` records. Each record carries a
`kind` (used by the classifier), a `detector` name (audit/debug), a
human-readable `reason`, and a detector-specific `payload`. The classifier
only ever reads `kind` and `len(evidence)`; the `payload` shape is opaque
to it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Dict


class EvidenceKind(StrEnum):
    IDENTITY = "identity"      # exact hash hit
    CONTENT = "content"        # byte-pattern / YARA-rule match
    SIMILARITY = "similarity"  # TLSH near-match
    ANOMALY = "anomaly"        # entropy / PE / structural oddity


@dataclass(frozen=True)
class Evidence:
    kind: EvidenceKind
    detector: str
    reason: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind.value,
            "detector": self.detector,
            "reason": self.reason,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Evidence":
        return cls(
            kind=EvidenceKind(data["kind"]),
            detector=data["detector"],
            reason=data["reason"],
            payload=dict(data.get("payload", {})),
        )
