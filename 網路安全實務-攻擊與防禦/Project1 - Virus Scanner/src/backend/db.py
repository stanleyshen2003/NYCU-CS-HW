"""SQLite persistence for Sentinel Scanner.

Schema (evidence-classifier design):
  scans            — scan metadata
  threats          — one row per reported file: tier, evidence_json, skipped_reason
  scan_summaries   — three tier counts per scan

There is no in-place migration from the legacy 6-tier schema; the documented
upgrade path is `./reproduce/clean_db.sh` (drop the file and re-init).
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "sentinel.db")

VALID_TIERS = ("high", "suspicious", "clean", "skipped")


@contextmanager
def _get_connection(write: bool = False) -> Generator:
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH)
        if not write:
            conn.row_factory = sqlite3.Row
        yield conn
        if write:
            conn.commit()
    except sqlite3.Error as e:
        if conn:
            conn.rollback()
        raise RuntimeError(f"Database operation failed: {e}") from e
    finally:
        if conn:
            conn.close()


def init_db() -> None:
    """Create the evidence-classifier schema. Idempotent (CREATE IF NOT EXISTS)."""
    with _get_connection(write=True) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id TEXT PRIMARY KEY,
                directory_path TEXT NOT NULL,
                status TEXT NOT NULL,
                scan_start_time TEXT NOT NULL,
                scan_end_time TEXT,
                total_files_scanned INTEGER,
                threats_found INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS threats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size_bytes INTEGER,
                tier TEXT NOT NULL,
                evidence_json TEXT NOT NULL DEFAULT '[]',
                skipped_reason TEXT,
                detected_timestamp TEXT,
                FOREIGN KEY (scan_id) REFERENCES scans(id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS scan_summaries (
                scan_id TEXT PRIMARY KEY,
                high_count INTEGER DEFAULT 0,
                suspicious_count INTEGER DEFAULT 0,
                clean_count INTEGER DEFAULT 0,
                skipped_count INTEGER DEFAULT 0,
                FOREIGN KEY (scan_id) REFERENCES scans(id)
            )
        """)

        # Best-effort migration: pre-existing DBs may carry the old
        # `none_count` or `low_count` column. Rename in place; ignore if already migrated.
        for old_name in ("none_count", "low_count"):
            try:
                cursor.execute(
                    f"ALTER TABLE scan_summaries RENAME COLUMN {old_name} TO clean_count"
                )
            except sqlite3.OperationalError:
                pass
        # Add skipped_count if missing (older schemas had only three tier columns).
        try:
            cursor.execute(
                "ALTER TABLE scan_summaries ADD COLUMN skipped_count INTEGER DEFAULT 0"
            )
        except sqlite3.OperationalError:
            pass
        # Reclassify legacy rows that lived under tier=clean with a
        # skipped_reason — those are now their own tier.
        cursor.execute(
            "UPDATE threats SET tier = 'skipped' "
            "WHERE tier = 'clean' AND skipped_reason IS NOT NULL"
        )
        cursor.execute("""
            UPDATE scan_summaries
            SET skipped_count = COALESCE((
                    SELECT COUNT(*) FROM threats
                    WHERE threats.scan_id = scan_summaries.scan_id AND tier = 'skipped'
                ), 0),
                clean_count = COALESCE((
                    SELECT COUNT(*) FROM threats
                    WHERE threats.scan_id = scan_summaries.scan_id AND tier = 'clean'
                ), 0)
        """)


def create_scan(directory_path: str) -> str:
    if not directory_path or not isinstance(directory_path, str):
        raise ValueError("directory_path must be a non-empty string")

    scan_id = str(uuid.uuid4())
    with _get_connection(write=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO scans (id, directory_path, status, scan_start_time) "
            "VALUES (?, ?, ?, ?)",
            (scan_id, directory_path, "running", datetime.utcnow().isoformat()),
        )
        cursor.execute(
            "INSERT INTO scan_summaries (scan_id) VALUES (?)",
            (scan_id,),
        )
    return scan_id


def add_threat(
    scan_id: str,
    file_path: str,
    file_size_bytes: int,
    tier: str,
    evidence: List[Dict[str, Any]],
    skipped_reason: Optional[str] = None,
) -> None:
    """Persist one threat row and bump its tier's count in scan_summaries."""
    if tier not in VALID_TIERS:
        raise ValueError(f"Invalid tier: {tier}. Must be one of {VALID_TIERS}")
    if not scan_id or not isinstance(scan_id, str):
        raise ValueError("scan_id must be a non-empty string")
    if not file_path or not isinstance(file_path, str):
        raise ValueError("file_path must be a non-empty string")

    evidence_json = json.dumps(evidence or [])

    with _get_connection(write=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO threats (scan_id, file_path, file_size_bytes, tier, "
            "evidence_json, skipped_reason, detected_timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                scan_id, file_path, file_size_bytes, tier,
                evidence_json, skipped_reason, datetime.utcnow().isoformat(),
            ),
        )
        cursor.execute(
            f"UPDATE scan_summaries SET {tier}_count = {tier}_count + 1 "
            "WHERE scan_id = ?",
            (scan_id,),
        )


def complete_scan(scan_id: str, total_files: int, threats_count: int) -> None:
    if not scan_id or not isinstance(scan_id, str):
        raise ValueError("scan_id must be a non-empty string")
    if total_files < 0 or not isinstance(total_files, int):
        raise ValueError("total_files must be a non-negative integer")
    if threats_count < 0 or not isinstance(threats_count, int):
        raise ValueError("threats_count must be a non-negative integer")

    with _get_connection(write=True) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE scans SET status = ?, scan_end_time = ?, "
            "total_files_scanned = ?, threats_found = ? WHERE id = ?",
            (
                "completed", datetime.utcnow().isoformat(),
                total_files, threats_count, scan_id,
            ),
        )


def get_all_scans(limit: int = 20, offset: int = 0) -> tuple[List[Dict[str, Any]], int]:
    if limit < 1 or limit > 100:
        limit = 20
    if offset < 0:
        offset = 0

    with _get_connection(write=False) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM scans")
        row = cursor.fetchone()
        total = row["count"] if row else 0

        cursor.execute("""
            SELECT s.id, s.directory_path, s.status, s.scan_start_time, s.scan_end_time,
                   s.total_files_scanned, s.threats_found,
                   ss.high_count, ss.suspicious_count, ss.clean_count, ss.skipped_count
            FROM scans s
            INNER JOIN scan_summaries ss ON s.id = ss.scan_id
            ORDER BY s.created_at DESC
            LIMIT ? OFFSET ?
        """, (limit, offset))
        rows = cursor.fetchall()
        return [dict(r) for r in rows], total


def get_scan_by_id(scan_id: str) -> Optional[Dict[str, Any]]:
    if not scan_id or not isinstance(scan_id, str):
        raise ValueError("scan_id must be a non-empty string")

    with _get_connection(write=False) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT s.id, s.directory_path, s.status, s.scan_start_time, s.scan_end_time,
                   s.total_files_scanned, s.threats_found,
                   ss.high_count, ss.suspicious_count, ss.clean_count, ss.skipped_count
            FROM scans s
            LEFT JOIN scan_summaries ss ON s.id = ss.scan_id
            WHERE s.id = ?
        """, (scan_id,))
        scan_row = cursor.fetchone()
        if not scan_row:
            return None
        scan = dict(scan_row)

        cursor.execute("""
            SELECT file_path, file_size_bytes, tier, evidence_json, skipped_reason,
                   detected_timestamp
            FROM threats
            WHERE scan_id = ?
            ORDER BY detected_timestamp DESC
        """, (scan_id,))
        threats: List[Dict[str, Any]] = []
        for row in cursor.fetchall():
            row_dict = dict(row)
            try:
                row_dict["evidence"] = json.loads(row_dict.pop("evidence_json") or "[]")
            except (TypeError, ValueError):
                row_dict["evidence"] = []
            threats.append(row_dict)

        try:
            start = datetime.fromisoformat(scan["scan_start_time"])
            end_str = scan["scan_end_time"]
            end = datetime.fromisoformat(end_str) if end_str else datetime.utcnow()
            duration = (end - start).total_seconds()
        except (ValueError, TypeError):
            duration = 0.0

        return {
            "scan_metadata": {
                "scan_time": scan["scan_start_time"],
                "directory_scanned": scan["directory_path"],
                "total_files_scanned": scan["total_files_scanned"],
                "scan_duration_seconds": duration,
            },
            "summary": {
                "high_count": scan.get("high_count") or 0,
                "suspicious_count": scan.get("suspicious_count") or 0,
                "clean_count": scan.get("clean_count") or 0,
                "skipped_count": scan.get("skipped_count") or 0,
            },
            "threats": threats,
        }
