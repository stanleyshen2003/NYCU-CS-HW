"""SignatureDB detector — emits IDENTITY evidence on exact SHA256 or MD5 hit.

We compute both digests in one streaming pass over the bytes. SHA256 is the
primary signal (matches MalwareBazaar + the canonical EICAR seed); MD5 is the
fallback that covers ClamAV `main.hdb` entries which lack SHA256.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional

from evidence import Evidence, EvidenceKind
from sigdb.database import SignatureDB

from . import FileMeta


def detect(
    file_bytes: bytes,
    file_meta: FileMeta,
    *,
    sigdb: Optional[SignatureDB],
) -> List[Evidence]:
    if sigdb is None:
        return []
    try:
        sha256 = hashlib.sha256(file_bytes).hexdigest()
        md5 = hashlib.md5(file_bytes).hexdigest()
    except Exception:
        return []

    entry = sigdb.lookup(sha256)
    matched_via = "sha256"
    if entry is None:
        entry = sigdb.lookup_md5(md5)
        matched_via = "md5"
        if entry is None:
            return []

    name = entry.get("name", "Unknown")
    return [
        Evidence(
            kind=EvidenceKind.IDENTITY,
            detector="signature_db",
            reason=f"{matched_via.upper()} match: {name}",
            payload={
                "sha256": sha256,
                "md5": md5,
                "matched_via": matched_via,
                "source": entry.get("source", "unknown"),
                "name": name,
            },
        )
    ]
