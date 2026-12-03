"""Tests for db.py — fresh init_db produces only the evidence-classifier schema.

Legacy in-place migration is deliberately out of scope. The documented upgrade
path is `./reproduce/clean_db.sh`.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile

import db as db_module


def _list_columns(conn, table):
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def _with_temp_db():
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    f.close()
    return f.name


def test_init_db_creates_evidence_schema():
    db_path = _with_temp_db()
    original = db_module.DB_PATH
    db_module.DB_PATH = db_path
    try:
        db_module.init_db()
        conn = sqlite3.connect(db_path)
        try:
            threats_cols = set(_list_columns(conn, "threats"))
            assert threats_cols == {
                "id", "scan_id", "file_path", "file_size_bytes",
                "tier", "evidence_json", "skipped_reason", "detected_timestamp",
            }
            summary_cols = set(_list_columns(conn, "scan_summaries"))
            assert summary_cols == {
                "scan_id", "high_count", "suspicious_count", "clean_count", "skipped_count",
            }
            scans_cols = set(_list_columns(conn, "scans"))
            assert {"id", "directory_path", "status", "scan_start_time",
                    "scan_end_time", "total_files_scanned", "threats_found",
                    "created_at"} <= scans_cols
        finally:
            conn.close()
    finally:
        db_module.DB_PATH = original
        os.unlink(db_path)


def test_add_threat_high_with_identity_evidence_roundtrips():
    db_path = _with_temp_db()
    original = db_module.DB_PATH
    db_module.DB_PATH = db_path
    try:
        db_module.init_db()
        scan_id = db_module.create_scan("/tmp/sample")
        evidence = [{
            "kind": "identity",
            "detector": "signature_db",
            "reason": "SHA256 match: EICAR Test File (canonical)",
            "payload": {"sha256": "275a021b", "md5": None, "source": "seed"},
        }]
        db_module.add_threat(
            scan_id=scan_id,
            file_path="/tmp/sample/eicar.txt",
            file_size_bytes=68,
            tier="high",
            evidence=evidence,
            skipped_reason=None,
        )
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT tier, evidence_json, skipped_reason FROM threats "
                "WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            assert row[0] == "high"
            assert row[2] is None
            assert json.loads(row[1]) == evidence
            cnt = conn.execute(
                "SELECT high_count, suspicious_count, clean_count, skipped_count "
                "FROM scan_summaries WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            assert cnt == (1, 0, 0, 0)
        finally:
            conn.close()
    finally:
        db_module.DB_PATH = original
        os.unlink(db_path)


def test_add_threat_skipped_increments_skipped_count():
    db_path = _with_temp_db()
    original = db_module.DB_PATH
    db_module.DB_PATH = db_path
    try:
        db_module.init_db()
        scan_id = db_module.create_scan("/tmp/sample")
        db_module.add_threat(
            scan_id=scan_id,
            file_path="/tmp/sample/huge.iso",
            file_size_bytes=600_000_000,
            tier="skipped",
            evidence=[],
            skipped_reason="too_large",
        )
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT tier, evidence_json, skipped_reason FROM threats "
                "WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            assert row == ("skipped", "[]", "too_large")
            cnt = conn.execute(
                "SELECT high_count, suspicious_count, clean_count, skipped_count "
                "FROM scan_summaries WHERE scan_id = ?",
                (scan_id,),
            ).fetchone()
            assert cnt == (0, 0, 0, 1)
        finally:
            conn.close()
    finally:
        db_module.DB_PATH = original
        os.unlink(db_path)


def test_add_threat_rejects_unknown_tier():
    db_path = _with_temp_db()
    original = db_module.DB_PATH
    db_module.DB_PATH = db_path
    try:
        db_module.init_db()
        scan_id = db_module.create_scan("/tmp/sample")
        import pytest
        with pytest.raises(ValueError):
            db_module.add_threat(
                scan_id=scan_id,
                file_path="/tmp/sample/x",
                file_size_bytes=10,
                tier="critical",  # legacy tier — no longer accepted
                evidence=[],
            )
    finally:
        db_module.DB_PATH = original
        os.unlink(db_path)


def test_get_scan_by_id_decodes_evidence_json():
    db_path = _with_temp_db()
    original = db_module.DB_PATH
    db_module.DB_PATH = db_path
    try:
        db_module.init_db()
        scan_id = db_module.create_scan("/tmp/sample")
        evidence = [{"kind": "content", "detector": "yara", "reason": "x", "payload": {"rule": "r"}}]
        db_module.add_threat(
            scan_id=scan_id, file_path="/tmp/sample/y",
            file_size_bytes=1, tier="suspicious", evidence=evidence,
        )
        db_module.complete_scan(scan_id, total_files=1, threats_count=1)

        detail = db_module.get_scan_by_id(scan_id)
        assert detail is not None
        assert detail["summary"] == {"high_count": 0, "suspicious_count": 1, "clean_count": 0, "skipped_count": 0}
        assert detail["threats"][0]["evidence"] == evidence
        assert detail["threats"][0]["tier"] == "suspicious"
    finally:
        db_module.DB_PATH = original
        os.unlink(db_path)
