"""
Heuristic engines used by the entropy and pe_anomaly detectors.

These are *fuzzy* signals — high false-positive rate. The detector wrappers
convert their outputs into ANOMALY evidence; tier assignment is the
classifier's job, not theirs.

Safety: this module reads file bytes but never executes or modifies them.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import tlsh

from sigdb.tlsh_ref import TLSHRef

# Cap analysis to bound time. L6 runs on EVERY file that survived L1-L5.
_MAX_BYTES = 10 * 1024 * 1024

ENTROPY_THRESHOLD = 7.2  # bits per byte — likely packed/encrypted above this
TLSH_DISTANCE_THRESHOLD = 70  # per TLSH literature, < 70 ≈ same family


@dataclass
class L6Match:
    """Result of L6 analysis. Empty signals list = no match."""
    signals: List[str]
    reason: str
    tlsh_distance: Optional[int] = None
    tlsh_match_name: Optional[str] = None
    entropy: Optional[float] = None


def shannon_entropy(data: bytes) -> float:
    """Return Shannon entropy in bits/byte for the given bytes. 0 for empty input."""
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def pe_anomalies(file_path: str) -> List[str]:
    """
    Return a list of anomaly signal names found in the file's PE structure.

    Returns [] if the file isn't a PE or if pefile can't parse it cleanly.
    (A parse failure is NOT itself an anomaly — many non-PE files start with
    MZ-like bytes and we don't want false positives.)
    """
    try:
        import pefile  # local import — pefile loads a lot of state
    except ImportError:
        return []
    try:
        with open(file_path, "rb") as f:
            header = f.read(2)
        if header != b"MZ":
            return []
        pe = pefile.PE(file_path, fast_load=True)
    except Exception:
        return []

    signals: List[str] = []

    # Anomaly 1: very few or very many sections
    try:
        num_sections = pe.FILE_HEADER.NumberOfSections
        if num_sections < 1 or num_sections > 16:
            signals.append("pe_section_count_anomaly")
    except Exception:
        pass

    # Anomaly 2: writable + executable section (packer marker)
    try:
        for section in pe.sections:
            chars = section.Characteristics
            is_writable = bool(chars & 0x80000000)  # IMAGE_SCN_MEM_WRITE
            is_executable = bool(chars & 0x20000000)  # IMAGE_SCN_MEM_EXECUTE
            if is_writable and is_executable:
                signals.append("pe_writable_executable_section")
                break
    except Exception:
        pass

    # Anomaly 3: TimeDateStamp in the future or implausibly old (< 1995)
    try:
        ts = pe.FILE_HEADER.TimeDateStamp
        if ts < 788918400 or ts > 4_102_444_800:  # 1995-01-01 / 2100-01-01
            signals.append("pe_timestamp_anomaly")
    except Exception:
        pass

    try:
        pe.close()
    except Exception:
        pass

    return signals


def analyze_file_l6(file_path: str, tlsh_ref: TLSHRef) -> Optional[L6Match]:
    """
    Run all L6 heuristics. Returns an L6Match if any signal fires; None otherwise.
    """
    try:
        with open(file_path, "rb") as f:
            data = f.read(_MAX_BYTES)
    except OSError:
        return None

    signals: List[str] = []
    tlsh_distance: Optional[int] = None
    tlsh_match_name: Optional[str] = None

    # Entropy
    entropy = shannon_entropy(data)
    if entropy > ENTROPY_THRESHOLD:
        signals.append("high_entropy")

    # PE anomalies (only if file looks like PE)
    pe_signals = pe_anomalies(file_path)
    if pe_signals:
        signals.append("pe_anomaly")

    # TLSH similarity
    try:
        digest = tlsh.hash(data)
    except Exception:
        digest = ""
    if digest:
        result = tlsh_ref.nearest_match(digest, max_distance=TLSH_DISTANCE_THRESHOLD)
        if result is not None:
            tlsh_match_name, tlsh_distance = result
            signals.append("tlsh_near_match")

    if not signals:
        return None

    parts = []
    if "tlsh_near_match" in signals:
        parts.append(f"TLSH-similar to {tlsh_match_name} (distance {tlsh_distance})")
    if "high_entropy" in signals:
        parts.append(f"high entropy ({entropy:.2f})")
    if "pe_anomaly" in signals:
        parts.append(f"PE anomalies: {','.join(pe_signals)}")
    reason = "Heuristic signals: " + " | ".join(parts)

    return L6Match(
        signals=signals,
        reason=reason,
        tlsh_distance=tlsh_distance,
        tlsh_match_name=tlsh_match_name,
        entropy=entropy,
    )
