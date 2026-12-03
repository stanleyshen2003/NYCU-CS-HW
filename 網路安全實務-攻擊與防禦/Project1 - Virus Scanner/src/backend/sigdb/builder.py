"""
Orchestrate building a SignatureDB + PatternDB + YaraRules from public sources.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from sigdb.database import SignatureDB
from sigdb.patterns import PatternDB, parse_clamav_ndb
from sigdb.yara_rules import YaraRules
from sigdb.tlsh_ref import TLSHRef
from scripts.fetch_malwarebazaar import parse_malwarebazaar_csv
from scripts.fetch_clamav import parse_clamav_hdb


def build_signature_db(
    mb_csv: Optional[Path] = None,
    clamav_hdb: Optional[Path] = None,
    ndb_path: Optional[Path] = None,
    yara_rules_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Tuple[SignatureDB, PatternDB, Optional[YaraRules], Optional[TLSHRef]]:
    """Build and optionally persist all four indexes. Returns (sigdb, pattern_db, yara_rules, tlsh_ref).

    All sources are external — nothing is hardcoded. With no source flags supplied,
    every index ends up empty (and the corresponding detectors will produce no
    evidence at runtime).
    """

    def hash_entries():
        if mb_csv is not None and mb_csv.is_file():
            yield from parse_malwarebazaar_csv(mb_csv)
        if clamav_hdb is not None and clamav_hdb.is_file():
            # main.hdb is MD5-only; SignatureDB.build now routes those rows
            # into md5_only_entries so they're reachable via lookup_md5().
            yield from parse_clamav_hdb(clamav_hdb)

    def pattern_sigs():
        if ndb_path is not None and ndb_path.is_file():
            yield from parse_clamav_ndb(ndb_path)

    sigdb = SignatureDB.build(hash_entries())
    pattern_db = PatternDB.build(pattern_sigs())

    yara_rules: Optional[YaraRules] = None
    if yara_rules_dir is not None and Path(yara_rules_dir).is_dir():
        yara_rules = YaraRules.compile_from_dir(yara_rules_dir)

    tlsh_ref: Optional[TLSHRef] = None
    if mb_csv is not None and Path(mb_csv).is_file():
        def tlsh_rows():
            for row in parse_malwarebazaar_csv(mb_csv):
                if row.get("tlsh"):
                    yield {"tlsh": row["tlsh"], "name": row.get("name", "Unknown")}
        tlsh_ref = TLSHRef.build(tlsh_rows())

    if out_dir is not None:
        out_dir = Path(out_dir)
        sigdb.save(out_dir)
        pattern_db.save(out_dir)
        if yara_rules is not None:
            yara_rules.save(out_dir / "yara_rules.cache")
        if tlsh_ref is not None:
            tlsh_ref.save(out_dir)
    return sigdb, pattern_db, yara_rules, tlsh_ref
