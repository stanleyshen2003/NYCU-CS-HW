"""Integration tests for DirectoryScanner under the evidence-classifier design.

The scanner is now a thin orchestrator: size gate → detector fan-out → classifier.
These tests assert the end-to-end shape (tier, evidence list, skipped_reason).
Detector internals are covered by tests/test_detectors.py and the engine-level
tests under tests/test_signature_db.py etc.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scanner import DirectoryScanner
from sigdb.database import SignatureDB
from sigdb.patterns import PatternDB, PatternSig
from sigdb.yara_rules import YaraRules

EICAR_BYTES = (
    rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
)
EICAR_SHA256 = "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"


def _persist_sigdb(tmp_path, *, hashes=None, patterns=None, yara_rules_file=None):
    out = tmp_path / "sigdb"
    SignatureDB.build(hashes or []).save(out)
    PatternDB.build(patterns or []).save(out)
    if yara_rules_file is not None:
        YaraRules.compile_from_file(yara_rules_file).save(out / "yara_rules.cache")
    return out


def test_invalid_directory_raises(tmp_path):
    sigdb_dir = _persist_sigdb(tmp_path)
    scanner = DirectoryScanner(sigdb_path=str(sigdb_dir))
    with pytest.raises(ValueError):
        scanner.scan_directory("/nonexistent/path")


def test_empty_directory(tmp_path):
    sigdb_dir = _persist_sigdb(tmp_path)
    target = tmp_path / "empty"
    target.mkdir()
    scanner = DirectoryScanner(sigdb_path=str(sigdb_dir))
    threats, total, _ = scanner.scan_directory(str(target))
    assert threats == []
    assert total == 0


def test_clean_file_reported_as_clean_tier(tmp_path):
    sigdb_dir = _persist_sigdb(
        tmp_path,
        hashes=[{"sha256": EICAR_SHA256, "name": "EICAR", "md5": None, "source": "seed"}],
    )
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "hello.txt").write_text("hello, world\n")
    scanner = DirectoryScanner(sigdb_path=str(sigdb_dir))
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    assert threats[0]["tier"] == "clean"
    assert threats[0]["evidence"] == []
    assert threats[0]["skipped_reason"] is None


def test_eicar_classified_as_high_via_identity(tmp_path):
    sigdb_dir = _persist_sigdb(
        tmp_path,
        hashes=[{"sha256": EICAR_SHA256, "name": "EICAR Test File", "md5": None, "source": "seed"}],
    )
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "eicar.com").write_bytes(EICAR_BYTES)
    scanner = DirectoryScanner(sigdb_path=str(sigdb_dir))
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["tier"] == "high"
    assert t["skipped_reason"] is None
    assert any(
        e["kind"] == "identity" and e["detector"] == "signature_db"
        for e in t["evidence"]
    )


def test_pattern_only_match_is_suspicious(tmp_path):
    sigdb_dir = _persist_sigdb(
        tmp_path,
        patterns=[
            PatternSig(
                sig_id=1, name="TestPattern.Hello", target_type=0, offset_spec="*",
                raw_pattern="68656c6c6f", fragments=[b"hello"], classification="fixed",
            )
        ],
    )
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "greeting.txt").write_bytes(b"a quick hello, world")
    scanner = DirectoryScanner(sigdb_path=str(sigdb_dir))
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["tier"] == "suspicious"
    kinds = {e["detector"] for e in t["evidence"]}
    assert "pattern_db" in kinds


def test_two_detector_hit_is_high(tmp_path):
    fixtures = Path(__file__).parent / "fixtures"
    # PatternDB matches on "hello"; YARA's sample.yar rule "Sample_Hello_String"
    # also matches on "hello" — two detectors should drive tier="high".
    sigdb_dir = _persist_sigdb(
        tmp_path,
        patterns=[
            PatternSig(
                sig_id=1, name="TestPattern.Hello", target_type=0, offset_spec="*",
                raw_pattern="68656c6c6f", fragments=[b"hello"], classification="fixed",
            )
        ],
        yara_rules_file=fixtures / "sample.yar",
    )
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "greeting.txt").write_bytes(b"a quick hello, world")
    scanner = DirectoryScanner(sigdb_path=str(sigdb_dir))
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["tier"] == "high"
    detectors = {e["detector"] for e in t["evidence"]}
    assert {"pattern_db", "yara"} <= detectors


def test_oversize_file_is_skipped_with_reason(tmp_path):
    sigdb_dir = _persist_sigdb(tmp_path)
    target = tmp_path / "scan_target"
    target.mkdir()
    big = target / "big.bin"
    big.write_bytes(b"a" * 4096)
    # Lower the size limit so 4 KB looks oversized.
    scanner = DirectoryScanner(sigdb_path=str(sigdb_dir), size_limit_bytes=1024)
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["tier"] == "skipped"
    assert t["skipped_reason"] == "too_large"
    assert t["evidence"] == []
    assert t["size_limit_bytes"] == 1024


def test_high_entropy_alone_is_suspicious(tmp_path):
    fixtures = Path(__file__).parent / "fixtures"
    sigdb_dir = _persist_sigdb(tmp_path)
    target = tmp_path / "scan_target"
    target.mkdir()
    (target / "blob.bin").write_bytes((fixtures / "high_entropy.bin").read_bytes())
    scanner = DirectoryScanner(sigdb_path=str(sigdb_dir))
    threats, total, _ = scanner.scan_directory(str(target))
    assert total == 1
    assert len(threats) == 1
    t = threats[0]
    assert t["tier"] == "suspicious"
    assert any(e["detector"] == "entropy" for e in t["evidence"])
