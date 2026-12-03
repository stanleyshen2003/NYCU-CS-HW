from pathlib import Path

import pytest
import tlsh

from sigdb.tlsh_ref import TLSHRef


def _make_data(seed: int, size: int = 4096) -> bytes:
    """Deterministic semi-random bytes from a seed."""
    import random
    rng = random.Random(seed)
    return bytes(rng.randint(0, 255) for _ in range(size))


def test_build_from_entries_and_lookup():
    data_a = _make_data(1)
    data_b = _make_data(2)
    digest_a = tlsh.hash(data_a)
    digest_b = tlsh.hash(data_b)
    ref = TLSHRef.build([
        {"tlsh": digest_a, "name": "Family.A"},
        {"tlsh": digest_b, "name": "Family.B"},
    ])
    assert ref.size == 2


def test_nearest_match_finds_close_neighbor():
    # Construct a reference with one digest, then query with a similar one.
    data = _make_data(1)
    # Make a near-duplicate by changing a small portion
    data2 = bytearray(data)
    for i in range(10):
        data2[i] = (data2[i] + 1) % 256
    digest_a = tlsh.hash(bytes(data))
    digest_b = tlsh.hash(bytes(data2))
    if not digest_a or not digest_b:
        pytest.skip("TLSH could not hash test data (rare for 4KB random input)")
    ref = TLSHRef.build([{"tlsh": digest_a, "name": "Family.A"}])
    result = ref.nearest_match(digest_b, max_distance=200)
    assert result is not None
    name, distance = result
    assert name == "Family.A"
    assert distance < 200  # near-duplicate; distance is small but typically not 0


def test_nearest_match_returns_none_when_far():
    digest_a = tlsh.hash(_make_data(1))
    digest_far = tlsh.hash(_make_data(999))
    if not digest_a or not digest_far:
        pytest.skip("TLSH hashing failed on test data")
    ref = TLSHRef.build([{"tlsh": digest_a, "name": "Family.A"}])
    # Use a tight threshold so a totally unrelated file is rejected
    result = ref.nearest_match(digest_far, max_distance=20)
    assert result is None


def test_build_skips_empty_or_invalid_digests():
    ref = TLSHRef.build([
        {"tlsh": "", "name": "Empty"},
        {"tlsh": "not-a-valid-tlsh", "name": "Bad"},
        {"tlsh": tlsh.hash(_make_data(1)), "name": "Valid"},
    ])
    assert ref.size == 1


def test_save_and_load_roundtrip(tmp_path):
    digest_a = tlsh.hash(_make_data(1))
    ref = TLSHRef.build([{"tlsh": digest_a, "name": "Family.A"}])
    out = tmp_path / "tlsh"
    out.mkdir()
    ref.save(out)
    assert (out / "tlsh_ref.json").is_file()
    loaded = TLSHRef.load(out)
    assert loaded.size == 1
    assert loaded.nearest_match(digest_a, max_distance=10) is not None
