"""Table-driven tests for classifier.classify().

One row per branch of the policy. The classifier has no other behaviour to
test — by design.
"""

from __future__ import annotations

import pytest

from classifier import Tier, classify
from evidence import Evidence, EvidenceKind


def _ev(kind: EvidenceKind, detector: str = "x") -> Evidence:
    return Evidence(kind=kind, detector=detector, reason="r", payload={})


CASES = [
    # name, evidence, skipped, expected
    ("skipped_no_evidence",        [],                                        True,  Tier.SKIPPED),
    ("skipped_overrides_evidence", [_ev(EvidenceKind.IDENTITY)],              True,  Tier.SKIPPED),
    ("identity_alone",             [_ev(EvidenceKind.IDENTITY)],              False, Tier.HIGH),
    ("identity_plus_anomaly",      [_ev(EvidenceKind.IDENTITY),
                                    _ev(EvidenceKind.ANOMALY)],               False, Tier.HIGH),
    ("two_non_identity",           [_ev(EvidenceKind.CONTENT),
                                    _ev(EvidenceKind.ANOMALY)],               False, Tier.HIGH),
    ("three_non_identity",         [_ev(EvidenceKind.CONTENT),
                                    _ev(EvidenceKind.SIMILARITY),
                                    _ev(EvidenceKind.ANOMALY)],               False, Tier.HIGH),
    ("single_content",             [_ev(EvidenceKind.CONTENT)],               False, Tier.SUSPICIOUS),
    ("single_similarity",          [_ev(EvidenceKind.SIMILARITY)],            False, Tier.SUSPICIOUS),
    ("single_anomaly",             [_ev(EvidenceKind.ANOMALY)],               False, Tier.SUSPICIOUS),
    ("clean_no_evidence",          [],                                        False, Tier.CLEAN),
]


@pytest.mark.parametrize(
    "name,evidence,skipped,expected",
    CASES,
    ids=[c[0] for c in CASES],
)
def test_classify_table(name, evidence, skipped, expected):
    assert classify(evidence, skipped=skipped) == expected
