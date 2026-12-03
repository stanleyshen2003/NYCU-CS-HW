from pathlib import Path

from scripts.fetch_malwarebazaar import parse_malwarebazaar_csv
from scripts.fetch_clamav import parse_clamav_hdb


FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_malwarebazaar_csv_extracts_hashes_and_names():
    entries = list(parse_malwarebazaar_csv(FIXTURES / "sample_mb.csv"))
    assert len(entries) == 3
    first = entries[0]
    assert first["sha256"] == "a" * 64
    assert first["md5"] == "1" * 32
    assert first["name"] == "Test.Worm.A"
    assert first["source"] == "malwarebazaar"


def test_parse_malwarebazaar_handles_missing_signature():
    entries = list(parse_malwarebazaar_csv(FIXTURES / "sample_mb.csv"))
    third = entries[2]
    assert third["sha256"] == "c" * 64
    assert third["name"] == "unknown"


def test_parse_malwarebazaar_skips_comment_lines():
    entries = list(parse_malwarebazaar_csv(FIXTURES / "sample_mb.csv"))
    # Two comment lines in fixture; three data rows expected
    assert len(entries) == 3


def test_parse_clamav_hdb_returns_md5_only_rows():
    entries = list(parse_clamav_hdb(FIXTURES / "sample.hdb"))
    assert len(entries) == 3
    eicar = entries[0]
    assert eicar["md5"] == "44d88612fea8a8f36de82e1278abb02f"
    assert eicar["name"] == "EICAR_Test_File"
    assert eicar["source"] == "clamav"
    # ClamAV .hdb has no SHA256 column — parser leaves it None
    assert eicar["sha256"] is None
