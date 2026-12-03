"""Assert backend/sentinel.db is in the expected state (evidence-classifier shape).

Modes:
  demo      -> exactly 1 scan + 1 threat (EICAR, tier='high', detector evidence
               from one of the public sources — signature_db / pattern_db / yara)
  --empty   -> 0 scans, 0 threats
  --dump    -> dump rows; no assertions
"""

from __future__ import annotations

import json
import sqlite3
import sys

PUBLIC_SOURCE_DETECTORS = {"signature_db", "pattern_db", "yara"}


def main(db_path: str, mode: str) -> int:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    scans = cur.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
    threats = cur.execute("SELECT COUNT(*) FROM threats").fetchone()[0]
    print(f"DB: {db_path}")
    print(f"scans={scans}, threats={threats}")
    print()

    if mode == "--empty":
        if scans != 0 or threats != 0:
            print("FAIL: expected 0 scans and 0 threats", file=sys.stderr)
            return 1
        print("OK: DB is empty")
        return 0

    if mode == "--dump":
        print("--- scans ---")
        for row in cur.execute(
            "SELECT id, directory_path, status, threats_found FROM scans"
        ):
            print(dict(row))
        print()
        print("--- threats ---")
        for row in cur.execute(
            "SELECT file_path, tier, skipped_reason, evidence_json FROM threats"
        ):
            d = dict(row)
            try:
                d["evidence"] = json.loads(d.pop("evidence_json") or "[]")
            except (TypeError, ValueError):
                d["evidence"] = []
            print(d)
        print()
        print("--- scan_summaries ---")
        for row in cur.execute(
            "SELECT scan_id, high_count, suspicious_count, low_count FROM scan_summaries"
        ):
            print(dict(row))
        return 0

    if mode in ("demo", ""):
        if scans != 1:
            print(
                f"FAIL: expected exactly 1 scan (got scans={scans})",
                file=sys.stderr,
            )
            return 1

        # The EICAR row is the one that matters; demo/ may also contain
        # clean-tier rows (e.g. demo/eicar-mixed.zip) that are valid output.
        row = cur.execute(
            "SELECT file_path, tier, skipped_reason, evidence_json FROM threats "
            "WHERE file_path LIKE '%/eicar.txt' LIMIT 1"
        ).fetchone()
        if row is None:
            print("FAIL: no threats row matching '%/eicar.txt' found", file=sys.stderr)
            for r in cur.execute("SELECT file_path, tier FROM threats"):
                print("  ", dict(r), file=sys.stderr)
            return 1
        tier = row["tier"]
        skipped = row["skipped_reason"]
        try:
            evidence = json.loads(row["evidence_json"] or "[]")
        except (TypeError, ValueError):
            evidence = None
        print(f"threat: file_path={row['file_path']}")
        print(f"        tier={tier}  skipped_reason={skipped}")
        print(f"        evidence={evidence}")

        fail = []
        # ClamAV main.hdb carries EICAR's MD5 (Eicar-Test-Signature), which
        # signature_db hits via the MD5 fallback path → IDENTITY evidence,
        # which short-circuits classify() to tier='high'.
        if tier != "high":
            fail.append(f"expected tier='high', got {tier!r}")
        if skipped is not None:
            fail.append(f"expected skipped_reason=NULL, got {skipped!r}")
        if not isinstance(evidence, list) or len(evidence) < 1:
            fail.append(f"expected at least 1 evidence record, got {evidence!r}")
        else:
            public_records = [
                e for e in evidence
                if e.get("detector") in PUBLIC_SOURCE_DETECTORS
            ]
            if not public_records:
                fail.append(
                    "expected at least one evidence record from a public-source detector "
                    f"({sorted(PUBLIC_SOURCE_DETECTORS)})"
                )
        if fail:
            for msg in fail:
                print(f"FAIL: {msg}", file=sys.stderr)
            return 1

        print("OK: EICAR detected at tier=high. Source attribution:")
        for ev in public_records:
            detector = ev.get("detector", "?")
            payload = ev.get("payload", {})
            if detector == "signature_db":
                src = payload.get("source", "?")        # e.g. 'clamav' / 'malwarebazaar'
                via = payload.get("matched_via", "?")   # e.g. 'sha256' / 'md5'
                name = payload.get("name", "?")         # e.g. 'Eicar-Test-Signature'
                print(f"  - signature_db  ← {src}  ({via.upper()}: {name})")
            elif detector == "pattern_db":
                src = payload.get("source", "clamav_ndb")
                name = payload.get("pattern_name") or payload.get("name", "?")
                print(f"  - pattern_db    ← {src}  (pattern: {name})")
            elif detector == "yara":
                # Namespace identifies the rule pack (e.g. 'yara-rules-core' from YARA-Forge)
                ns = payload.get("namespace", "yara-forge")
                rule = payload.get("rule", "?")
                print(f"  - yara          ← {ns}  (rule: {rule})")
        return 0

    print(f"Usage: {sys.argv[0]} <db_path> [--empty|--dump|demo]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: verify_db.py <db_path> [mode]", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "demo"))
