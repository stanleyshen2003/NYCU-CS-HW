"""PE anomaly detector — ANOMALY when MZ-prefixed file has structural oddities.

Non-PE files always yield `[]` so this never fires on plain text / scripts.
"""

from __future__ import annotations

from typing import List

from analyzers.heuristics2 import pe_anomalies
from evidence import Evidence, EvidenceKind

from . import FileMeta


def detect(file_bytes: bytes, file_meta: FileMeta) -> List[Evidence]:
    if not file_bytes.startswith(b"MZ"):
        return []
    try:
        anomalies = pe_anomalies(file_meta.path)
    except Exception:
        return []
    if not anomalies:
        return []
    return [
        Evidence(
            kind=EvidenceKind.ANOMALY,
            detector="pe_anomaly",
            reason=f"PE anomalies: {','.join(anomalies)}",
            payload={"anomalies": list(anomalies)},
        )
    ]
