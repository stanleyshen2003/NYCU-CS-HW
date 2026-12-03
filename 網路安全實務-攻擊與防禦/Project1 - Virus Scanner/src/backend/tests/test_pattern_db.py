from pathlib import Path

import pytest

from sigdb.patterns import (
    PatternDB,
    PatternSig,
    parse_clamav_ndb,
)


FIXTURES = Path(__file__).parent / "fixtures"


def _sig(sig_id, name, classification, *fragment_hexes):
    return PatternSig(
        sig_id=sig_id,
        name=name,
        target_type=0,
        offset_spec="*",
        raw_pattern="<test>",
        fragments=[bytes.fromhex(h) for h in fragment_hexes],
        classification=classification,
    )


def test_build_from_sigs_indexes_supported_sigs_only():
    db = PatternDB.build([
        _sig(1, "Fixed.A", "fixed", "deadbeef"),
        _sig(2, "Split.B", "split", "dead", "beef"),
        _sig(3, "Unsupported.C", "unsupported"),
    ])
    assert db.size == 2  # unsupported sig is not indexed
    assert db.skipped_count == 1


def test_scan_bytes_finds_fixed_pattern():
    db = PatternDB.build([_sig(1, "Fixed.A", "fixed", "deadbeef")])
    matches = db.scan_bytes(b"\x00\x00\xde\xad\xbe\xef\x99")
    assert len(matches) == 1
    m = matches[0]
    assert m.sig_id == 1
    assert m.name == "Fixed.A"
    assert m.offset == 2  # start of pattern in data


def test_scan_bytes_no_match_when_pattern_absent():
    db = PatternDB.build([_sig(1, "Fixed.A", "fixed", "deadbeef")])
    matches = db.scan_bytes(b"\x00\x11\x22\x33")
    assert matches == []


def test_scan_bytes_split_pattern_requires_ordered_fragments():
    db = PatternDB.build([_sig(1, "Split.B", "split", "dead", "beef")])
    # In-order: 'dead' before 'beef' → matches
    ok = db.scan_bytes(b"\xde\xad\x00\x00\xbe\xef")
    assert len(ok) == 1
    assert ok[0].offset == 0

    # Reverse order: 'beef' before 'dead' → no match
    no = db.scan_bytes(b"\xbe\xef\x00\x00\xde\xad")
    assert no == []


def test_scan_bytes_split_pattern_three_fragments():
    db = PatternDB.build([_sig(1, "Split.C", "split", "aa", "bb", "cc")])
    ok = db.scan_bytes(b"\xaa\x00\xbb\x00\xcc")
    assert len(ok) == 1
    # All three fragments out of order — no match
    no = db.scan_bytes(b"\xcc\xbb\xaa")
    assert no == []
    # Missing one fragment — no match
    missing = db.scan_bytes(b"\xaa\x00\xbb")
    assert missing == []


def test_scan_bytes_returns_multiple_signatures():
    db = PatternDB.build([
        _sig(1, "Fixed.A", "fixed", "deadbeef"),
        _sig(2, "Fixed.B", "fixed", "cafebabe"),
    ])
    matches = db.scan_bytes(b"\xde\xad\xbe\xef____\xca\xfe\xba\xbe")
    names = sorted(m.name for m in matches)
    assert names == ["Fixed.A", "Fixed.B"]


def test_scan_file_reads_disk(tmp_path):
    db = PatternDB.build([_sig(1, "Fixed.A", "fixed", "deadbeef")])
    target = tmp_path / "blob.bin"
    target.write_bytes(b"prefix\xde\xad\xbe\xefsuffix")
    matches = db.scan_file(str(target))
    assert len(matches) == 1
    assert matches[0].offset == len("prefix")


def test_save_and_load_roundtrip(tmp_path):
    db = PatternDB.build([
        _sig(1, "Fixed.A", "fixed", "deadbeef"),
        _sig(2, "Split.B", "split", "dead", "beef"),
        _sig(3, "Unsupported.C", "unsupported"),
    ])
    out = tmp_path / "patterns"
    out.mkdir()
    db.save(out)
    assert (out / "patterns.json").is_file()

    db2 = PatternDB.load(out)
    assert db2.size == 2
    assert db2.skipped_count == 1
    # Functional equivalence after roundtrip
    assert len(db2.scan_bytes(b"\xde\xad\xbe\xef")) == 1


def test_build_from_ndb_fixture_yields_expected_counts():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    db = PatternDB.build(sigs)
    # fixture has 6 sigs that survived target-type filter; of those:
    # 2 fixed + 2 split = 4 indexed; 2 unsupported = skipped
    assert db.size == 4
    assert db.skipped_count == 2


def test_scan_against_fixture_fixed_pattern_hits():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    db = PatternDB.build(sigs)
    matches = db.scan_bytes(b"\xde\xad\xbe\xef")
    assert any(m.name == "TestFixed.Pattern.A" for m in matches)
