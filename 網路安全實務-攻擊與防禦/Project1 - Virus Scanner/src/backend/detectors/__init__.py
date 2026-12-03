"""Detector wrappers.

Each wrapper exposes a single `detect(file_bytes, file_meta) -> list[Evidence]`
function. Wrappers never raise on malformed input — they return `[]`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FileMeta:
    """Lightweight per-file context passed to every detector."""
    path: str
    size: int
