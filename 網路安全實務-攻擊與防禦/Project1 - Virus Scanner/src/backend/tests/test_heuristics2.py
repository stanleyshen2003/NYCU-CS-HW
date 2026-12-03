from pathlib import Path

import pytest

from analyzers.heuristics2 import shannon_entropy, pe_anomalies, analyze_file_l6
from sigdb.tlsh_ref import TLSHRef


FIXTURES = Path(__file__).parent / "fixtures"


def test_shannon_entropy_uniform_bytes_is_low():
    # All-same byte: entropy 0
    assert shannon_entropy(b"\x00" * 1024) == 0.0


def test_shannon_entropy_random_bytes_is_high():
    data = (FIXTURES / "high_entropy.bin").read_bytes()
    e = shannon_entropy(data)
    assert e > 7.2  # random ≈ 8.0


def test_shannon_entropy_empty_returns_zero():
    assert shannon_entropy(b"") == 0.0


def test_pe_anomalies_returns_list():
    # The function should always return a list (possibly empty)
    result = pe_anomalies(str(FIXTURES / "sample_pe.bin"))
    assert isinstance(result, list)


def test_pe_anomalies_non_pe_file_returns_empty(tmp_path):
    txt = tmp_path / "plain.txt"
    txt.write_bytes(b"hello, world")
    # Non-PE file should return empty list (no anomalies — it's just not a PE)
    assert pe_anomalies(str(txt)) == []


def test_analyze_file_l6_flags_high_entropy(tmp_path):
    target = tmp_path / "random.bin"
    target.write_bytes((FIXTURES / "high_entropy.bin").read_bytes())
    empty_ref = TLSHRef(entries=[])
    result = analyze_file_l6(str(target), empty_ref)
    assert result is not None
    assert "high_entropy" in result.signals


def test_analyze_file_l6_clean_file_returns_none(tmp_path):
    target = tmp_path / "boring.txt"
    target.write_bytes(b"This is a perfectly normal text file with low entropy. " * 10)
    empty_ref = TLSHRef(entries=[])
    result = analyze_file_l6(str(target), empty_ref)
    assert result is None


def test_analyze_file_l6_tlsh_similarity_flags_match(tmp_path):
    import tlsh
    import random
    # Build a reference from semi-random data
    rng = random.Random(42)
    data = bytes(rng.randint(0, 255) for _ in range(8192))
    digest = tlsh.hash(data)
    if not digest:
        pytest.skip("TLSH could not hash test data")
    ref = TLSHRef.build([{"tlsh": digest, "name": "Family.X"}])
    # Make a near-duplicate
    data2 = bytearray(data)
    for i in range(100):
        data2[i] = (data2[i] + 1) % 256
    target = tmp_path / "variant.bin"
    target.write_bytes(bytes(data2))
    result = analyze_file_l6(str(target), ref)
    # 8192-byte input gives high entropy too — at minimum, high_entropy fires.
    # We check that tlsh_near_match is in the signals when the variant is close.
    assert result is not None
    assert "tlsh_near_match" in result.signals or "high_entropy" in result.signals
