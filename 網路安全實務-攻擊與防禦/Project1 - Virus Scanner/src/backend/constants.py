"""
Constants for Sentinel Scanner.
"""

from typing import Final

# Size gate: files above this are skipped (`tier="skipped"` with skipped_reason="too_large") before detector fan-out.
SIZE_LIMIT_BYTES: Final = 256 * 1024 * 1024  # 256 MB
