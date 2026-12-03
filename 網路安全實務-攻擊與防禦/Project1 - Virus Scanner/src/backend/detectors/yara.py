"""YARA detector — one CONTENT evidence per matched rule.

Multiple matched rules each count toward the classifier's `>=2 → high` rule.

The full rule meta dict (when yara-python provides one) is included in the
evidence payload. Common meta keys produced by YARA-Forge rules include
`severity`, `score`, `author`, `description`, and `reference` — none of
these change the classifier's behaviour today, but they're surfaced to the
API so consumers (frontend, triage tooling) can render them.
"""

from __future__ import annotations

from typing import List, Optional

from evidence import Evidence, EvidenceKind
from sigdb.yara_rules import YaraRules

from . import FileMeta


def detect(
    file_bytes: bytes,
    file_meta: FileMeta,
    *,
    yara_rules: Optional[YaraRules],
) -> List[Evidence]:
    if yara_rules is None:
        return []
    try:
        matches = yara_rules.scan_bytes(file_bytes)
    except Exception:
        return []
    out: List[Evidence] = []
    for m in matches:
        meta = dict(m.meta) if m.meta else {}
        severity = meta.get("severity") or meta.get("score")
        out.append(
            Evidence(
                kind=EvidenceKind.CONTENT,
                detector="yara",
                reason=f"YARA match: {m.rule}",
                payload={
                    "rule": m.rule,
                    "tags": list(m.tags),
                    "namespace": m.namespace,
                    "meta": meta,
                    "severity": severity,
                },
            )
        )
    return out
