"""Build the persisted SignatureDB + PatternDB + YaraRules from raw sources."""

from __future__ import annotations

import argparse
from pathlib import Path

from sigdb.builder import build_signature_db


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Sentinel signature DB")
    parser.add_argument("--mb-csv", type=Path, default=None)
    parser.add_argument("--clamav-hdb", type=Path, default=None)
    parser.add_argument("--clamav-ndb", type=Path, default=None)
    parser.add_argument("--yara-rules-dir", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "sigdb",
    )
    args = parser.parse_args()

    sigdb, pattern_db, yara_rules, tlsh_ref = build_signature_db(
        mb_csv=args.mb_csv,
        clamav_hdb=args.clamav_hdb,
        ndb_path=args.clamav_ndb,
        yara_rules_dir=args.yara_rules_dir,
        out_dir=args.output,
    )
    yara_summary = (
        f"YaraRules ({yara_rules.rule_count} rules)"
        if yara_rules is not None else "YaraRules (none)"
    )
    tlsh_summary = (
        f"TLSHRef ({tlsh_ref.size:,} refs)"
        if tlsh_ref is not None else "TLSHRef (none)"
    )
    print(
        f"Built SignatureDB ({sigdb.size:,} hashes) + "
        f"PatternDB ({pattern_db.size:,} patterns) + "
        f"{yara_summary} + {tlsh_summary} → {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
