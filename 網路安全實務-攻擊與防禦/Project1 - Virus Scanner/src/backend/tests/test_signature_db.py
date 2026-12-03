import os
import tempfile
import pytest

from sigdb.database import SignatureDB


SAMPLE_ENTRIES = [
    {
        "sha256": "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f",
        "name": "EICAR Test File",
        "md5": "44d88612fea8a8f36de82e1278abb02f",
        "source": "seed",
    },
    {
        "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "name": "Test.Worm.A",
        "md5": "11111111111111111111111111111111",
        "source": "malwarebazaar",
    },
    {
        "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "name": "Test.Trojan.B",
        "md5": "22222222222222222222222222222222",
        "source": "clamav",
    },
]


def test_build_from_entries_and_lookup_known_hash():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    hit = db.lookup("275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f")
    assert hit is not None
    assert hit["name"] == "EICAR Test File"
    assert hit["source"] == "seed"


def test_lookup_unknown_hash_returns_none():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    assert db.lookup("0" * 64) is None


def test_contains_uses_bloom_filter_fast_path():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    # Bloom must say yes for known hashes (no false negatives)
    for entry in SAMPLE_ENTRIES:
        assert db.contains(entry["sha256"]) is True
    # Bloom may give occasional false positives, but a clearly random hash
    # should almost certainly be rejected by the bloom filter.
    assert db.contains("f" * 64) is False


def test_save_and_load_roundtrip(tmp_path):
    db = SignatureDB.build(SAMPLE_ENTRIES)
    out_dir = tmp_path / "sigdb"
    out_dir.mkdir()
    db.save(out_dir)

    # Files must exist after save
    assert (out_dir / "hashes.json").is_file()
    assert (out_dir / "hashes.bloom").is_file()

    # Reload and re-check
    db2 = SignatureDB.load(out_dir)
    hit = db2.lookup("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    assert hit is not None
    assert hit["name"] == "Test.Worm.A"
    assert db2.contains("0" * 64) is False


def test_size_property_reports_entry_count():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    assert db.size == 3


def test_md5_lookup_finds_known_md5():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    hit = db.lookup_md5("44d88612fea8a8f36de82e1278abb02f")
    assert hit is not None
    assert hit["name"] == "EICAR Test File"


def test_md5_lookup_case_insensitive():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    upper = "44D88612FEA8A8F36DE82E1278ABB02F"
    assert db.lookup_md5(upper) is not None


def test_md5_lookup_unknown_returns_none():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    assert db.lookup_md5("ff" * 16) is None


def test_md5_lookup_empty_returns_none():
    db = SignatureDB.build(SAMPLE_ENTRIES)
    assert db.lookup_md5("") is None
    assert db.lookup_md5(None) is None  # type: ignore[arg-type]


def test_md5_index_persists_through_save_load(tmp_path):
    db = SignatureDB.build(SAMPLE_ENTRIES)
    out = tmp_path / "sigdb"
    db.save(out)
    db2 = SignatureDB.load(out)
    assert db2.md5_size == 3
    hit = db2.lookup_md5("11111111111111111111111111111111")
    assert hit is not None
    assert hit["name"] == "Test.Worm.A"


def test_md5_index_skips_entries_without_md5():
    db = SignatureDB.build([
        {"sha256": "c" * 64, "name": "NoMD5", "source": "x"},
        {"sha256": "d" * 64, "name": "HasMD5", "md5": "aa" * 16, "source": "x"},
    ])
    assert db.md5_size == 1
    assert db.lookup_md5("aa" * 16) is not None


from pathlib import Path
from sigdb.builder import build_signature_db


FIXTURES = Path(__file__).parent / "fixtures"


def test_build_signature_db_combines_sources(tmp_path):
    db, _, _, _ = build_signature_db(
        mb_csv=FIXTURES / "sample_mb.csv",
        clamav_hdb=FIXTURES / "sample.hdb",
        out_dir=tmp_path / "sigdb",
    )

    # sample_mb.csv has 3 SHA256 entries (each with an MD5 column too).
    # sample.hdb has 3 MD5-only entries (no SHA256).
    assert db.size == 3              # SHA256-keyed table
    assert db.md5_size == 6          # MB MD5s + ClamAV MD5s

    # MB SHA256 hashes are reachable via lookup()
    assert db.lookup("a" * 64) is not None
    assert db.lookup("a" * 64)["source"] == "malwarebazaar"

    # ClamAV MD5-only entries are reachable via lookup_md5()
    eicar_md5 = "44d88612fea8a8f36de82e1278abb02f"  # canonical EICAR MD5 — public test value
    hit = db.lookup_md5(eicar_md5)
    assert hit is not None
    assert hit["source"] == "clamav"
    assert hit["name"] == "EICAR_Test_File"

    # Persistence files were written
    assert (tmp_path / "sigdb" / "hashes.json").is_file()
    assert (tmp_path / "sigdb" / "hashes.bloom").is_file()
    assert (tmp_path / "sigdb" / "md5_only.json").is_file()


def test_signature_db_md5_only_round_trip(tmp_path):
    """Build → save → load preserves MD5-only entries."""
    from sigdb.database import SignatureDB

    src = [
        {"sha256": "f" * 64, "md5": "1" * 32, "name": "Has_Both", "source": "mb"},
        {"sha256": None, "md5": "2" * 32, "name": "MD5_Only", "source": "clamav"},
    ]
    db = SignatureDB.build(src)
    assert db.size == 1
    assert db.md5_size == 2
    assert db.lookup_md5("2" * 32)["name"] == "MD5_Only"

    db.save(tmp_path)
    loaded = SignatureDB.load(tmp_path)
    assert loaded.size == 1
    assert loaded.md5_size == 2
    assert loaded.lookup_md5("2" * 32)["name"] == "MD5_Only"
    assert loaded.lookup_md5("1" * 32)["name"] == "Has_Both"
    assert loaded.lookup("f" * 64)["name"] == "Has_Both"


def test_build_signature_db_works_without_clamav(tmp_path):
    # ClamAV is optional — should succeed without it
    db, _, _, _ = build_signature_db(
        mb_csv=FIXTURES / "sample_mb.csv",
        clamav_hdb=None,
        out_dir=tmp_path / "sigdb",
    )
    assert db.size >= 3
    assert db.lookup("a" * 64) is not None
    # No ClamAV → no MD5-only entries → md5_only.json should not be written
    assert not (tmp_path / "sigdb" / "md5_only.json").exists()


def test_build_signature_db_empty_without_sources(tmp_path):
    # No sources at all → empty SignatureDB (nothing hardcoded).
    db, _, _, _ = build_signature_db(
        mb_csv=None,
        clamav_hdb=None,
        out_dir=tmp_path / "sigdb",
    )
    assert db.size == 0


def test_build_signature_db_loads_patterns_from_ndb(tmp_path):
    db, pattern_db, _, _ = build_signature_db(
        mb_csv=None,
        clamav_hdb=None,
        ndb_path=FIXTURES / "sample.ndb",
        out_dir=tmp_path / "sigdb",
    )
    # No hash sources supplied → SignatureDB is empty; PatternDB still loads.
    assert db.size == 0
    assert pattern_db is not None
    # 4 patterns from sample.ndb (2 fixed + 2 split).
    assert pattern_db.size >= 4
    assert (tmp_path / "sigdb" / "patterns.json").is_file()


def test_build_signature_db_compiles_yara_rules(tmp_path):
    db, pattern_db, yara_rules, _ = build_signature_db(
        mb_csv=None,
        clamav_hdb=None,
        ndb_path=None,
        yara_rules_dir=FIXTURES / "yara_rules",
        out_dir=tmp_path / "sigdb",
    )
    assert yara_rules is not None
    assert yara_rules.rule_count == 2
    assert (tmp_path / "sigdb" / "yara_rules.cache").is_file()


def test_build_signature_db_no_yara_when_dir_omitted(tmp_path):
    db, pattern_db, yara_rules, _ = build_signature_db(
        mb_csv=None, clamav_hdb=None, ndb_path=None, yara_rules_dir=None,
        out_dir=tmp_path / "sigdb",
    )
    assert yara_rules is None
    assert not (tmp_path / "sigdb" / "yara_rules.cache").is_file()
