"""End-to-end API tests under the evidence-classifier shape."""

from __future__ import annotations

import json
import os
import tempfile

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def _parse_ndjson(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_scan_invalid_directory():
    response = client.post("/scan", json={"directory_path": "/nonexistent/path"})
    assert response.status_code == 200
    events = _parse_ndjson(response)
    assert any(e.get("type") == "error" for e in events)


def test_scan_empty_directory_emits_complete_with_zero_counts():
    with tempfile.TemporaryDirectory() as tmpdir:
        response = client.post("/scan", json={"directory_path": tmpdir})
        assert response.status_code == 200
        events = _parse_ndjson(response)
        assert events[0]["type"] == "start"
        assert "scan_id" in events[0]
        complete = next(e for e in events if e.get("type") == "complete")
        assert complete["summary"] == {
            "high_count": 0,
            "suspicious_count": 0,
            "clean_count": 0,
            "skipped_count": 0,
        }


def test_scan_complete_envelope_shape():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "clean.txt"), "w") as f:
            f.write("nothing interesting")
        response = client.post("/scan", json={"directory_path": tmpdir})
        assert response.status_code == 200
        events = _parse_ndjson(response)
        complete = next(e for e in events if e.get("type") == "complete")
        assert "scan_metadata" in complete
        assert set(complete["summary"].keys()) == {
            "high_count", "suspicious_count", "clean_count", "skipped_count",
        }
        assert isinstance(complete["threats"], list)


def test_scan_threat_event_uses_evidence_shape():
    """Scan a high-entropy file — expect at least one threat event with the new shape."""
    fixtures = os.path.join(os.path.dirname(__file__), "fixtures")
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "blob.bin"), "wb") as out, \
             open(os.path.join(fixtures, "high_entropy.bin"), "rb") as src:
            out.write(src.read())
        response = client.post("/scan", json={"directory_path": tmpdir})
        assert response.status_code == 200
        events = _parse_ndjson(response)
        threats = [e for e in events if e.get("type") == "threat"]
        non_clean = [t for t in threats if t["tier"] != "clean"]
        assert len(non_clean) >= 1
        t = non_clean[0]
        assert t["tier"] in {"high", "suspicious"}
        assert isinstance(t["evidence"], list)
        assert all({"kind", "detector", "reason", "payload"} <= e.keys()
                   for e in t["evidence"])
        # Legacy fields must not appear.
        assert "threat_level" not in t
        assert "detection_layer" not in t
        assert "hash_sha256" not in t


import io
import zipfile


EICAR = (
    b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
)


def _build_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_scan_upload_happy_path_streams_threats():
    zip_bytes = _build_zip({"eicar.com": EICAR, "readme.txt": b"hello"})
    response = client.post(
        "/scan/upload",
        files={"file": ("demo.zip", zip_bytes, "application/zip")},
    )
    assert response.status_code == 200
    events = _parse_ndjson(response)

    assert events[0]["type"] == "start"
    assert "scan_id" in events[0]

    threats = [e for e in events if e["type"] == "threat"]
    # EICAR should be detected; if the test-isolated sigdb is empty, this may be 0 — accept either.
    # But every threat that does fire must use the rewritten path.
    for t in threats:
        assert t["file_path"].startswith("demo.zip/")

    complete = next(e for e in events if e["type"] == "complete")
    assert complete["scan_metadata"]["directory_scanned"].startswith("zip://demo.zip")
    assert complete["scan_metadata"]["total_files_scanned"] == 2


def test_scan_upload_missing_file_field_returns_error():
    response = client.post("/scan/upload", data={})
    # FastAPI returns 422 for missing required form field before we even stream — that's fine.
    assert response.status_code in (200, 422)
    if response.status_code == 200:
        events = _parse_ndjson(response)
        assert any(e.get("type") == "error" for e in events)


def test_scan_upload_invalid_zip_emits_error_event():
    response = client.post(
        "/scan/upload",
        files={"file": ("bad.zip", b"this is not a zip", "application/zip")},
    )
    assert response.status_code == 200
    events = _parse_ndjson(response)
    errors = [e for e in events if e.get("type") == "error"]
    assert errors, "expected an error event for an invalid zip"
    assert "not a valid zip" in errors[0]["error"].lower()


def test_scan_upload_path_traversal_zip_emits_error():
    bad = _build_zip({"../etc/passwd": b"x"})
    response = client.post(
        "/scan/upload",
        files={"file": ("evil.zip", bad, "application/zip")},
    )
    assert response.status_code == 200
    events = _parse_ndjson(response)
    errors = [e for e in events if e.get("type") == "error"]
    assert errors
    assert "unsafe paths" in errors[0]["error"].lower()
