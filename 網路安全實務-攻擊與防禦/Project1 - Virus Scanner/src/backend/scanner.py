"""DirectoryScanner — size gate, detector fan-out, tier classifier.

There are no layers and no first-match-wins precedence. Every file that
survives the size gate is run through every detector; the evidence list is
handed to `classifier.classify()` for tier assignment.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from classifier import Tier, classify
from constants import SIZE_LIMIT_BYTES
from detectors import FileMeta
from detectors import entropy as entropy_det
from detectors import pattern_db as pattern_det
from detectors import pe_anomaly as pe_det
from detectors import signature_db as sig_det
from detectors import tlsh as tlsh_det
from detectors import yara as yara_det
from evidence import Evidence


def _read_file_bytes(path: str, max_bytes: int) -> Optional[bytes]:
    try:
        with open(path, "rb") as f:
            return f.read(max_bytes)
    except OSError:
        return None


class DirectoryScanner:
    def __init__(
        self,
        signatures_path: Optional[str] = None,
        sigdb_path: Optional[str] = None,
        size_limit_bytes: int = SIZE_LIMIT_BYTES,
    ):
        """
        Args:
            signatures_path: legacy parameter, ignored. `signature_db` now reads
                only from the persisted SigDB (built from public datasets — see sigdb.builder).
            sigdb_path: directory holding hashes.json + hashes.bloom + patterns.json +
                yara_rules.cache + tlsh_ref.json. Defaults to backend/data/sigdb.
                Missing artifacts disable their respective detectors silently.
            size_limit_bytes: files larger than this are short-circuited to tier="skipped" with skipped_reason="too_large".
        """
        self.size_limit_bytes = size_limit_bytes
        sigdb_dir = (
            sigdb_path
            or os.environ.get("SENTINEL_SIGDB_PATH")
            or os.path.join(os.path.dirname(__file__), "data", "sigdb")
        )

        self.sigdb = None
        self.pattern_db = None
        self.yara_rules = None
        self.tlsh_ref = None

        if os.path.isdir(sigdb_dir):
            try:
                from sigdb.database import SignatureDB
                if os.path.isfile(os.path.join(sigdb_dir, "hashes.json")):
                    self.sigdb = SignatureDB.load(sigdb_dir)
            except Exception:
                self.sigdb = None
            try:
                from sigdb.patterns import PatternDB
                if os.path.isfile(os.path.join(sigdb_dir, "patterns.json")):
                    self.pattern_db = PatternDB.load(sigdb_dir)
            except Exception:
                self.pattern_db = None
            try:
                from sigdb.yara_rules import YaraRules
                yara_cache = os.path.join(sigdb_dir, "yara_rules.cache")
                if os.path.isfile(yara_cache):
                    self.yara_rules = YaraRules.load(yara_cache)
            except Exception:
                self.yara_rules = None
            try:
                from sigdb.tlsh_ref import TLSHRef
                if os.path.isfile(os.path.join(sigdb_dir, "tlsh_ref.json")):
                    self.tlsh_ref = TLSHRef.load(sigdb_dir)
            except Exception:
                self.tlsh_ref = None

    # --- internal helpers ---------------------------------------------------

    def _classify_file(self, path: str, size: int) -> Optional[Dict[str, Any]]:
        """Return a ThreatResult-shaped dict for one file, or None if unreadable."""
        meta = FileMeta(path=path, size=size)

        if size > self.size_limit_bytes:
            tier = classify([], skipped=True)
            return {
                "file_path": path,
                "file_size_bytes": size,
                "tier": tier.value,
                "evidence": [],
                "skipped_reason": "too_large",
                "size_limit_bytes": self.size_limit_bytes,
            }

        file_bytes = _read_file_bytes(path, self.size_limit_bytes)
        if file_bytes is None:
            return None

        evidence: List[Evidence] = []
        evidence.extend(sig_det.detect(file_bytes, meta, sigdb=self.sigdb))
        evidence.extend(entropy_det.detect(file_bytes, meta))
        evidence.extend(pe_det.detect(file_bytes, meta))
        evidence.extend(tlsh_det.detect(file_bytes, meta, tlsh_ref=self.tlsh_ref))
        evidence.extend(pattern_det.detect(file_bytes, meta, pattern_db=self.pattern_db))
        evidence.extend(yara_det.detect(file_bytes, meta, yara_rules=self.yara_rules))

        tier = classify(evidence, skipped=False)
        return {
            "file_path": path,
            "file_size_bytes": size,
            "tier": tier.value,
            "evidence": [e.to_dict() for e in evidence],
            "skipped_reason": None,
            "size_limit_bytes": None,
        }

    # --- public API ---------------------------------------------------------

    def scan_directory(
        self,
        directory_path: str,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        on_threat: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[List[Dict[str, Any]], int, float]:
        """Walk `directory_path`, classify each file, and return (threats, total_files, duration)."""
        if not os.path.isdir(directory_path):
            raise ValueError(f"Invalid directory path: {directory_path}")

        threats: List[Dict[str, Any]] = []
        total_files = 0
        start_time = datetime.now()

        try:
            for root, dirs, files in os.walk(directory_path):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for filename in files:
                    file_path = os.path.join(root, filename)
                    try:
                        if os.path.islink(file_path):
                            continue
                        total_files += 1
                        if on_progress and total_files % 10 == 0:
                            on_progress(total_files, total_files, file_path)
                        try:
                            size = os.path.getsize(file_path)
                        except OSError:
                            continue
                        result = self._classify_file(file_path, size)
                        if result is None:
                            continue
                        threats.append(result)
                        if on_threat:
                            on_threat(result)
                    except Exception:
                        continue
        except PermissionError as e:
            raise PermissionError(f"Permission denied scanning {directory_path}") from e

        scan_duration = (datetime.now() - start_time).total_seconds()
        return threats, total_files, scan_duration
