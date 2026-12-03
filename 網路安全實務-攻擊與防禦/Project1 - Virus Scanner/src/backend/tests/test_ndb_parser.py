from pathlib import Path

from sigdb.patterns import parse_clamav_ndb, classify_pattern


FIXTURES = Path(__file__).parent / "fixtures"


def test_classify_pattern_fixed():
    cls, frags = classify_pattern("deadbeef")
    assert cls == "fixed"
    assert frags == ["deadbeef"]


def test_classify_pattern_split():
    cls, frags = classify_pattern("dead*beef")
    assert cls == "split"
    assert frags == ["dead", "beef"]


def test_classify_pattern_split_three_fragments():
    cls, frags = classify_pattern("ab*cd*ef")
    assert cls == "split"
    assert frags == ["ab", "cd", "ef"]


def test_classify_pattern_unsupported_double_question():
    cls, frags = classify_pattern("de??beef")
    assert cls == "unsupported"
    assert frags == []


def test_classify_pattern_unsupported_braces():
    cls, frags = classify_pattern("de{4}beef")
    assert cls == "unsupported"


def test_classify_pattern_unsupported_alternation():
    cls, frags = classify_pattern("de(aa|bb)beef")
    assert cls == "unsupported"


def test_classify_pattern_odd_length_unsupported():
    # Odd number of hex digits is not a valid byte sequence
    cls, frags = classify_pattern("abc")
    assert cls == "unsupported"


def test_classify_pattern_normalizes_case():
    cls, frags = classify_pattern("DEADBEEF")
    assert cls == "fixed"
    assert frags == ["deadbeef"]


def test_parse_clamav_ndb_filters_target_type():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    # Fixture has 7 rows; GIF row has target_type=5 (filtered out at parse time);
    # remaining 6 rows are returned regardless of classification.
    assert len(sigs) == 6
    names = {s.name for s in sigs}
    assert "TestSkippedType.GIF" not in names


def test_parse_clamav_ndb_emits_correct_classifications():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    by_name = {s.name: s for s in sigs}
    assert by_name["TestFixed.Pattern.A"].classification == "fixed"
    assert by_name["TestFixed.Pattern.B"].classification == "fixed"
    assert by_name["TestSplit.Pattern.C"].classification == "split"
    assert by_name["TestSplit.Pattern.D"].classification == "split"
    assert by_name["TestUnsupported.QQ"].classification == "unsupported"
    assert by_name["TestUnsupported.Range"].classification == "unsupported"


def test_parse_clamav_ndb_decodes_fragments_to_bytes():
    sigs = list(parse_clamav_ndb(FIXTURES / "sample.ndb"))
    fixed_a = next(s for s in sigs if s.name == "TestFixed.Pattern.A")
    assert fixed_a.fragments == [b"\xde\xad\xbe\xef"]
    split_c = next(s for s in sigs if s.name == "TestSplit.Pattern.C")
    assert split_c.fragments == [b"\xde\xad", b"\xbe\xef"]
