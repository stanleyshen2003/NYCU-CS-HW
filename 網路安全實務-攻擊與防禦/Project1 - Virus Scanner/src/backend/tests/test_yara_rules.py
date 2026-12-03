from pathlib import Path

import pytest

from sigdb.yara_rules import YaraRules


FIXTURES = Path(__file__).parent / "fixtures"


def test_compile_from_file_loads_rules():
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    assert rules.rule_count == 2


def test_compile_from_dir_loads_rules():
    rules = YaraRules.compile_from_dir(FIXTURES / "yara_rules")
    assert rules.rule_count == 2


def test_scan_file_matches_eicar(tmp_path):
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    target = tmp_path / "eicar.txt"
    eicar_bytes = (
        rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    )
    target.write_bytes(eicar_bytes)
    matches = rules.scan_file(str(target))
    assert len(matches) == 1
    m = matches[0]
    assert m.rule == "EICAR_Test_File"
    assert m.tags == []
    assert isinstance(m.tags, list)


def test_scan_file_no_match_on_clean_file(tmp_path):
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    target = tmp_path / "clean.txt"
    target.write_bytes(b"completely benign content with no triggers")
    assert rules.scan_file(str(target)) == []


def test_scan_file_matches_multiple_rules(tmp_path):
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    target = tmp_path / "multi.txt"
    eicar = rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    target.write_bytes(eicar + b"\nhello world")
    matches = rules.scan_file(str(target))
    rule_names = {m.rule for m in matches}
    assert rule_names == {"EICAR_Test_File", "Sample_Hello_String"}


def test_save_and_load_roundtrip(tmp_path):
    rules = YaraRules.compile_from_file(FIXTURES / "sample.yar")
    out = tmp_path / "rules.cache"
    rules.save(out)
    assert out.is_file()
    loaded = YaraRules.load(out)
    assert loaded.rule_count == 2
    target = tmp_path / "eicar.txt"
    target.write_bytes(rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*")
    matches = loaded.scan_file(str(target))
    assert len(matches) == 1


def test_scan_returns_meta_when_present(tmp_path):
    """Rule meta dict must be propagated through to YaraMatch.meta."""
    rule_path = tmp_path / "withmeta.yar"
    rule_path.write_text(
        'rule HasMeta {\n'
        '  meta:\n'
        '    severity = "high"\n'
        '    score = 80\n'
        '    description = "test"\n'
        '  strings: $a = "trigger"\n'
        '  condition: $a\n'
        '}\n'
    )
    rules = YaraRules.compile_from_file(rule_path)
    target = tmp_path / "x.bin"
    target.write_bytes(b"contains a trigger here")
    matches = rules.scan_file(str(target))
    assert len(matches) == 1
    m = matches[0]
    assert m.meta.get("severity") == "high"
    assert m.meta.get("score") == 80
    assert m.meta.get("description") == "test"


def test_scan_meta_defaults_to_empty_dict_when_rule_has_none(tmp_path):
    rule_path = tmp_path / "nometa.yar"
    rule_path.write_text(
        'rule NoMeta { strings: $a = "trigger" condition: $a }\n'
    )
    rules = YaraRules.compile_from_file(rule_path)
    target = tmp_path / "x.bin"
    target.write_bytes(b"contains a trigger here")
    matches = rules.scan_file(str(target))
    assert len(matches) == 1
    assert matches[0].meta == {}


def test_compile_from_dir_skips_invalid_rules(tmp_path):
    (tmp_path / "good.yar").write_text(
        "rule G { strings: $a = \"good\" condition: $a }"
    )
    (tmp_path / "bad.yar").write_text(
        "this is not valid yara syntax"
    )
    rules = YaraRules.compile_from_dir(tmp_path)
    assert rules.rule_count == 1
    assert rules.skipped_files == 1
