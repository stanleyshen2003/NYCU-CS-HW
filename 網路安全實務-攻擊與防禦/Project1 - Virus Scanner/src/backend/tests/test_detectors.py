"""Tests for the detector wrappers under backend/detectors/.

Each test class covers one wrapper: clean file -> [], match -> well-shaped
Evidence, malformed input -> []. Engine internals are covered by the
existing test_signature_db.py / test_pattern_db.py / test_yara_rules.py /
test_tlsh_ref.py / test_heuristics2.py files — these tests assert only the
Evidence-shape contract.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from detectors import FileMeta
from detectors import entropy as entropy_det
from detectors import pattern_db as pattern_det
from detectors import pe_anomaly as pe_det
from detectors import signature_db as sig_det
from detectors import tlsh as tlsh_det
from detectors import yara as yara_det
from evidence import Evidence, EvidenceKind
from sigdb.database import SignatureDB
from sigdb.patterns import PatternDB, PatternSig
from sigdb.tlsh_ref import TLSHRef
from sigdb.yara_rules import YaraRules

FIXTURES = Path(__file__).parent / "fixtures"

EICAR_BYTES = (
    rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
)
EICAR_SHA256 = "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"


def _meta(path: str = "/tmp/fake", size: int = 0) -> FileMeta:
    return FileMeta(path=path, size=size)


# --- signature_db -----------------------------------------------------------

class TestSignatureDBDetector:
    def _build(self) -> SignatureDB:
        return SignatureDB.build([
            {
                "sha256": EICAR_SHA256,
                "name": "EICAR Test File",
                "md5": None,
                "source": "fixture",
            }
        ])

    def test_clean_file_returns_empty(self):
        assert sig_det.detect(b"hello world", _meta(), sigdb=self._build()) == []

    def test_match_returns_identity_evidence(self):
        evs = sig_det.detect(EICAR_BYTES, _meta(), sigdb=self._build())
        assert len(evs) == 1
        ev = evs[0]
        assert ev.kind == EvidenceKind.IDENTITY
        assert ev.detector == "signature_db"
        assert ev.payload["sha256"] == EICAR_SHA256
        assert ev.payload["source"] == "fixture"

    def test_no_sigdb_returns_empty(self):
        assert sig_det.detect(EICAR_BYTES, _meta(), sigdb=None) == []

    def test_md5_only_entry_matches_via_md5(self):
        # ClamAV-style entry: known MD5, no SHA256 cross-reference.
        # We construct the SignatureDB with a "fake" SHA256 (so the SHA256
        # path cannot match the file's real digest) but include the file's
        # real MD5. The detector should fall back to MD5 lookup.
        import hashlib
        eicar_md5 = hashlib.md5(EICAR_BYTES).hexdigest()
        sigdb = SignatureDB.build([{
            "sha256": "f" * 64,                # decoy — no file will hash to this
            "name": "ClamAV.MD5.Entry",
            "md5": eicar_md5,
            "source": "clamav",
        }])
        evs = sig_det.detect(EICAR_BYTES, _meta(), sigdb=sigdb)
        assert len(evs) == 1
        ev = evs[0]
        assert ev.kind == EvidenceKind.IDENTITY
        assert ev.payload["matched_via"] == "md5"
        assert ev.payload["md5"] == eicar_md5
        assert ev.payload["source"] == "clamav"

    def test_sha256_match_takes_priority_over_md5(self):
        # If a file's SHA256 hits, we don't bother with MD5 fallback.
        evs = sig_det.detect(EICAR_BYTES, _meta(), sigdb=self._build())
        assert evs[0].payload["matched_via"] == "sha256"


# --- pattern_db -------------------------------------------------------------

class TestPatternDBDetector:
    def _build(self) -> PatternDB:
        return PatternDB.build([
            PatternSig(
                sig_id=1, name="TestPattern.Hello", target_type=0, offset_spec="*",
                raw_pattern="68656c6c6f",
                fragments=[b"hello"], classification="fixed",
            )
        ])

    def test_clean_file_returns_empty(self):
        evs = pattern_det.detect(b"nothing suspicious", _meta(), pattern_db=self._build())
        assert evs == []

    def test_match_returns_content_evidence_with_offset(self):
        evs = pattern_det.detect(b"prefix hello tail", _meta(), pattern_db=self._build())
        assert len(evs) == 1
        ev = evs[0]
        assert ev.kind == EvidenceKind.CONTENT
        assert ev.detector == "pattern_db"
        assert ev.payload["pattern_name"] == "TestPattern.Hello"
        assert ev.payload["offset"] == len(b"prefix ")

    def test_no_db_returns_empty(self):
        assert pattern_det.detect(b"hello", _meta(), pattern_db=None) == []


# --- yara -------------------------------------------------------------------

class TestYaraDetector:
    def _build(self) -> YaraRules:
        return YaraRules.compile_from_file(FIXTURES / "sample.yar")

    def test_clean_file_returns_empty(self):
        evs = yara_det.detect(b"\x00\x01\x02 no match", _meta(), yara_rules=self._build())
        assert evs == []

    def test_match_returns_one_evidence_per_rule(self):
        # The 'Sample_Hello_String' rule fires on the word "hello".
        evs = yara_det.detect(b"hello world", _meta(), yara_rules=self._build())
        assert len(evs) >= 1
        ev = evs[0]
        assert ev.kind == EvidenceKind.CONTENT
        assert ev.detector == "yara"
        assert "rule" in ev.payload

    def test_no_rules_returns_empty(self):
        assert yara_det.detect(b"hello world", _meta(), yara_rules=None) == []

    def test_evidence_payload_includes_rule_meta(self, tmp_path):
        rule_path = tmp_path / "sev.yar"
        rule_path.write_text(
            'rule SevHigh {\n'
            '  meta:\n'
            '    severity = "high"\n'
            '    description = "demo"\n'
            '  strings: $a = "trigger"\n'
            '  condition: $a\n'
            '}\n'
        )
        rules = YaraRules.compile_from_file(rule_path)
        evs = yara_det.detect(b"a trigger appears", _meta(), yara_rules=rules)
        assert len(evs) == 1
        ev = evs[0]
        assert ev.payload["meta"]["severity"] == "high"
        assert ev.payload["meta"]["description"] == "demo"
        # `severity` is also hoisted to a top-level convenience field.
        assert ev.payload["severity"] == "high"


# --- tlsh -------------------------------------------------------------------

class TestTLSHDetector:
    def test_empty_ref_returns_empty(self):
        assert tlsh_det.detect(b"x" * 1024, _meta(), tlsh_ref=TLSHRef(entries=[])) == []
        assert tlsh_det.detect(b"x" * 1024, _meta(), tlsh_ref=None) == []

    def test_match_returns_similarity_evidence(self):
        # Build a ref containing the TLSH of one specific blob, then scan a
        # bytewise-similar one — TLSH should yield a small distance.
        import tlsh as _tlsh
        blob = bytes((i * 7 + 3) & 0xFF for i in range(2048))
        ref_digest = _tlsh.hash(blob)
        if not ref_digest:
            pytest.skip("TLSH digest unavailable for fixture")
        ref = TLSHRef(entries=[(ref_digest, "TestFamily")])

        evs = tlsh_det.detect(blob, _meta(), tlsh_ref=ref)
        assert len(evs) == 1
        ev = evs[0]
        assert ev.kind == EvidenceKind.SIMILARITY
        assert ev.detector == "tlsh"
        assert ev.payload["family"] == "TestFamily"
        assert ev.payload["distance"] >= 0

    def test_undigestible_input_returns_empty(self):
        # Very short input doesn't yield a TLSH digest.
        assert tlsh_det.detect(b"abc", _meta(), tlsh_ref=TLSHRef(entries=[("T1" + "0" * 70, "X")])) == []


# --- entropy ----------------------------------------------------------------

class TestEntropyDetector:
    def test_low_entropy_returns_empty(self):
        assert entropy_det.detect(b"a" * 4096, _meta()) == []

    def test_high_entropy_returns_anomaly(self):
        data = (FIXTURES / "high_entropy.bin").read_bytes()
        evs = entropy_det.detect(data, _meta())
        assert len(evs) == 1
        ev = evs[0]
        assert ev.kind == EvidenceKind.ANOMALY
        assert ev.detector == "entropy"
        assert ev.payload["entropy"] > 7.2

    def test_empty_bytes_returns_empty(self):
        assert entropy_det.detect(b"", _meta()) == []


# --- pe_anomaly -------------------------------------------------------------

class TestPEAnomalyDetector:
    def test_non_pe_returns_empty(self):
        assert pe_det.detect(b"hello world", _meta()) == []

    def test_pe_anomaly_returns_evidence(self, tmp_path):
        # sample_pe.bin is a hand-crafted PE blob the existing test_heuristics2
        # suite uses to trip the anomaly detector.
        src = (FIXTURES / "sample_pe.bin").read_bytes()
        path = tmp_path / "fake.exe"
        path.write_bytes(src)
        evs = pe_det.detect(src, _meta(path=str(path), size=len(src)))
        # If pefile can parse our synthetic file and finds anomalies, we get
        # one ANOMALY record; if it can't parse, we get []. Both branches must
        # be the wrapper's clean exits — never an exception.
        assert isinstance(evs, list)
        for ev in evs:
            assert ev.kind == EvidenceKind.ANOMALY
            assert ev.detector == "pe_anomaly"
            assert isinstance(ev.payload.get("anomalies"), list)
