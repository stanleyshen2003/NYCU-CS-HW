# Zip Upload Scan Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `POST /scan/upload` and a "Upload zip" frontend tab so users can scan a `.zip` archive instead of pointing at a server-side directory. The archive is validated, extracted into a private temp dir, scanned with the existing `DirectoryScanner`, and the temp dir + temp zip are removed before the stream closes. NDJSON stream protocol is reused unchanged.

**Architecture:** All zip-specific logic lives in **one new backend module** (`backend/upload.py` — three pure helpers) and **one new frontend component** (`frontend/components/ZipUploadForm.tsx`). The scanner, classifier, DB schema, and stream protocol are untouched. Storage convention: `scans.directory_path = "zip://<original_filename>"`.

**Tech Stack:** Python 3.11+ stdlib `zipfile` / `tempfile`, FastAPI `UploadFile` (multipart), `python-multipart` (new dep). Frontend: React + TypeScript, shadcn `Tabs` (to be installed), `XMLHttpRequest` for upload-progress visibility.

**Reference spec:** `docs/superpowers/specs/2026-05-26-zip-upload-scan-design.md` (approved 2026-05-26). Section §18 of `design.md` covers the architectural surface.

---

## File Structure

### Created

- `backend/upload.py` — `MAX_UPLOAD_BYTES`, `MAX_UNCOMPRESSED_BYTES`, `MAX_COMPRESSION_RATIO`, `ZipValidationError`, `validate_zip()`, `extract_zip_safely()`, `rewrite_path()`. Pure functions — no FastAPI imports.
- `backend/tests/test_upload.py` — unit tests for the four public surfaces of `upload.py`.
- `frontend/components/ZipUploadForm.tsx` — drop-zone + file input + upload-progress bar + Start Scan button. Uses `XMLHttpRequest`. Reuses progress UI from `ScanForm`.
- `frontend/components/ui/tabs.tsx` — shadcn `Tabs` primitive (created by `npx shadcn add tabs`).
- `frontend/__tests__/components/ZipUploadForm.test.tsx` — Jest component tests.
- `frontend/__tests__/lib/streamParser.test.ts` — Jest tests for the new exported `parseNdjsonLine` helper.

### Modified

- `backend/pyproject.toml` — add `python-multipart>=0.0.7` dependency.
- `backend/main.py` — add `POST /scan/upload` handler (mirrors `POST /scan` structure).
- `backend/tests/test_api.py` — add integration tests for `/scan/upload`.
- `frontend/lib/streamParser.ts` — extract & export `parseNdjsonLine(line, onEvent)`; add `parseStreamEventsFromXhr(xhr, onEvent, signal?)`.
- `frontend/components/ScanForm.tsx` — wrap existing path-scan UI in shadcn `<Tabs>` with two triggers: **Directory path** (existing) and **Upload zip** (renders `<ZipUploadForm>`).
- `frontend/components/ScanHistory.tsx` — when `directory_path.startsWith("zip://")`, render the bare filename plus a small **ZIP** `<Badge>`.
- `frontend/e2e/scan-flow.spec.ts` — extend with one zip-upload happy-path test (uses route stubbing — no real backend needed).

---

## Task 1: Backend — add `python-multipart` dependency

FastAPI requires `python-multipart` to parse `multipart/form-data`. Without it, `request.form()` raises a 500 with a misleading import error.

**Files:**
- Modify: `backend/pyproject.toml`

- [ ] **Step 1: Add the dependency**

Edit `backend/pyproject.toml`, append to the `dependencies` list (keep alphabetical-ish ordering with existing entries):

```toml
    "python-multipart>=0.0.7",
```

- [ ] **Step 2: Install it locally**

Run from repo root:
```bash
cd backend && uv sync --extra dev 2>/dev/null || pip install -e .
```
Expected: `python-multipart` resolves and installs without conflicts. If `uv` is the project's preferred tool, prefer `uv add python-multipart`.

- [ ] **Step 3: Commit**

```bash
git add backend/pyproject.toml backend/uv.lock
git commit -m "build(backend): add python-multipart for /scan/upload multipart support"
```

---

## Task 2: Backend — `upload.py` skeleton with constants and exception

**Files:**
- Create: `backend/upload.py`
- Create: `backend/tests/test_upload.py`

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_upload.py`:

```python
"""Tests for backend/upload.py — zip validation, safe extraction, path rewriting."""

from __future__ import annotations

import io
import os
import tempfile
import zipfile

import pytest

from upload import (
    MAX_COMPRESSION_RATIO,
    MAX_UNCOMPRESSED_BYTES,
    MAX_UPLOAD_BYTES,
    ZipValidationError,
)


def test_constants_have_expected_values():
    assert MAX_UPLOAD_BYTES == 100 * 1024 * 1024
    assert MAX_UNCOMPRESSED_BYTES == 1 * 1024 * 1024 * 1024
    assert MAX_COMPRESSION_RATIO == 10


def test_zip_validation_error_is_exception():
    assert issubclass(ZipValidationError, Exception)
    err = ZipValidationError("nope")
    assert str(err) == "nope"
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: `ModuleNotFoundError: No module named 'upload'`.

- [ ] **Step 3: Create the minimal module**

Create `backend/upload.py`:

```python
"""Safe zip-upload helpers used by POST /scan/upload."""

from __future__ import annotations

MAX_UPLOAD_BYTES = 100 * 1024 * 1024            # 100 MB hard cap on the uploaded zip itself.
MAX_UNCOMPRESSED_BYTES = 1 * 1024 * 1024 * 1024  # 1 GB cap on summed uncompressed entry sizes.
MAX_COMPRESSION_RATIO = 10                       # uncompressed/compressed ratio cap (zip-bomb guard).


class ZipValidationError(Exception):
    """Raised by validate_zip with a user-safe message; surfaced in the NDJSON error event."""
```

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/upload.py backend/tests/test_upload.py
git commit -m "feat(upload): add upload.py skeleton with caps and ZipValidationError"
```

---

## Task 3: Backend — `validate_zip` happy path

**Files:**
- Modify: `backend/upload.py`
- Modify: `backend/tests/test_upload.py`

- [ ] **Step 1: Write the failing test**

Append to `backend/tests/test_upload.py`:

```python
from upload import validate_zip


def _make_zip(entries: dict[str, bytes]) -> str:
    """Write a zip to a temp path and return the path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return tmp.name


def test_validate_zip_returns_safe_entries():
    zip_path = _make_zip({"a.txt": b"hello", "sub/b.txt": b"world"})
    try:
        entries = validate_zip(zip_path)
        names = sorted(e.filename for e in entries)
        assert names == ["a.txt", "sub/b.txt"]
    finally:
        os.unlink(zip_path)


def test_validate_zip_rejects_invalid_zip():
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.write(b"not a zip at all")
    tmp.close()
    try:
        with pytest.raises(ZipValidationError, match="not a valid zip"):
            validate_zip(tmp.name)
    finally:
        os.unlink(tmp.name)
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: `ImportError: cannot import name 'validate_zip' from 'upload'`.

- [ ] **Step 3: Implement happy path + invalid-zip rejection**

Append to `backend/upload.py`:

```python
import zipfile


def validate_zip(zip_path: str) -> list[zipfile.ZipInfo]:
    """Open the zip, apply safety guards, return entries safe to extract.

    Raises ZipValidationError with a user-safe message on rejection.
    """
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        raise ZipValidationError("File is not a valid zip archive") from exc

    with zf:
        entries: list[zipfile.ZipInfo] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            entries.append(info)
        return entries
```

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/upload.py backend/tests/test_upload.py
git commit -m "feat(upload): validate_zip — happy path + invalid-zip rejection"
```

---

## Task 4: Backend — `validate_zip` path-traversal rejection

**Files:**
- Modify: `backend/upload.py`
- Modify: `backend/tests/test_upload.py`

- [ ] **Step 1: Write the failing test**

Append to `backend/tests/test_upload.py`:

```python
def test_validate_zip_rejects_parent_traversal():
    zip_path = _make_zip({"../etc/passwd": b"x", "ok.txt": b"y"})
    try:
        with pytest.raises(ZipValidationError, match="unsafe paths"):
            validate_zip(zip_path)
    finally:
        os.unlink(zip_path)


def test_validate_zip_rejects_absolute_entry():
    # Build the zip manually so the leading "/" survives (ZipFile.write strips drive letters but keeps abs paths in writestr names).
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w") as zf:
        zf.writestr("/abs/payload.bin", b"x")
    try:
        with pytest.raises(ZipValidationError, match="unsafe paths"):
            validate_zip(tmp.name)
    finally:
        os.unlink(tmp.name)
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 2 new failures with `DID NOT RAISE`.

- [ ] **Step 3: Add the traversal guard**

In `backend/upload.py`, replace the `entries` loop inside `validate_zip` with:

```python
        entries: list[zipfile.ZipInfo] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if name.startswith("/") or name.startswith("\\"):
                raise ZipValidationError("Zip contains unsafe paths")
            # Reject any ".." segment after normalisation.
            normalised = name.replace("\\", "/")
            if any(part == ".." for part in normalised.split("/")):
                raise ZipValidationError("Zip contains unsafe paths")
            entries.append(info)
        return entries
```

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/upload.py backend/tests/test_upload.py
git commit -m "feat(upload): reject path-traversal entries in validate_zip"
```

---

## Task 5: Backend — `validate_zip` zip-bomb caps

**Files:**
- Modify: `backend/upload.py`
- Modify: `backend/tests/test_upload.py`

- [ ] **Step 1: Write the failing test**

Append to `backend/tests/test_upload.py`:

```python
def test_validate_zip_rejects_total_uncompressed_too_large(monkeypatch):
    # Patch the cap down so we don't need to create a real 1 GB zip.
    monkeypatch.setattr("upload.MAX_UNCOMPRESSED_BYTES", 100)
    zip_path = _make_zip({"big.txt": b"X" * 200})
    try:
        with pytest.raises(ZipValidationError, match="extraction size limit"):
            validate_zip(zip_path)
    finally:
        os.unlink(zip_path)


def test_validate_zip_rejects_high_compression_ratio(monkeypatch):
    # The default cap is 10×. A long run of identical bytes compresses far harder than that.
    zip_path = _make_zip({"bomb.txt": b"A" * 100_000})
    try:
        with pytest.raises(ZipValidationError, match="extraction size limit|compression ratio"):
            validate_zip(zip_path)
    finally:
        os.unlink(zip_path)
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 2 new failures with `DID NOT RAISE`.

- [ ] **Step 3: Add the zip-bomb guard**

In `backend/upload.py`, extend `validate_zip` to compute totals after the entries loop, just before `return entries`:

```python
        total_uncompressed = sum(e.file_size for e in entries)
        total_compressed = sum(e.compress_size for e in entries)

        if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
            raise ZipValidationError(
                "Zip exceeds extraction size limit (possible zip bomb)"
            )
        if total_compressed > 0 and (total_uncompressed / total_compressed) > MAX_COMPRESSION_RATIO:
            raise ZipValidationError(
                f"Zip compression ratio exceeds {MAX_COMPRESSION_RATIO}× cap (possible zip bomb)"
            )
        return entries
```

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/upload.py backend/tests/test_upload.py
git commit -m "feat(upload): reject zip-bomb archives (uncompressed and ratio caps)"
```

---

## Task 6: Backend — `validate_zip` symlink filtering

**Files:**
- Modify: `backend/upload.py`
- Modify: `backend/tests/test_upload.py`

- [ ] **Step 1: Write the failing test**

Append to `backend/tests/test_upload.py`:

```python
def test_validate_zip_filters_symlinks():
    # External-attr layout: high two bytes = unix mode; 0xA000 marks a symlink.
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w") as zf:
        zf.writestr("regular.txt", b"hello")
        info = zipfile.ZipInfo("evil_link")
        info.external_attr = (0xA1FF << 16)  # symlink mode bits
        zf.writestr(info, b"/etc/passwd")
    try:
        entries = validate_zip(tmp.name)
        names = [e.filename for e in entries]
        assert names == ["regular.txt"]
    finally:
        os.unlink(tmp.name)
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd backend && python -m pytest tests/test_upload.py::test_validate_zip_filters_symlinks -v
```
Expected: assertion error — `evil_link` is in the list.

- [ ] **Step 3: Filter symlinks**

In `backend/upload.py`, inside `validate_zip`'s entry loop (after the `is_dir` check), add:

```python
            if (info.external_attr >> 16) & 0xF000 == 0xA000:
                # Symbolic-link entry — silently skip during validation; never extracted.
                continue
```

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/upload.py backend/tests/test_upload.py
git commit -m "feat(upload): silently skip symlink entries during validation"
```

---

## Task 7: Backend — `extract_zip_safely`

**Files:**
- Modify: `backend/upload.py`
- Modify: `backend/tests/test_upload.py`

- [ ] **Step 1: Write the failing test**

Append to `backend/tests/test_upload.py`:

```python
from upload import extract_zip_safely


def test_extract_zip_safely_writes_only_under_dest():
    zip_path = _make_zip({"a.txt": b"hi", "sub/b.txt": b"yo"})
    dest = tempfile.mkdtemp(prefix="sentinel-extract-")
    try:
        entries = validate_zip(zip_path)
        extract_zip_safely(zip_path, dest, entries)
        assert os.path.isfile(os.path.join(dest, "a.txt"))
        assert os.path.isfile(os.path.join(dest, "sub", "b.txt"))
        with open(os.path.join(dest, "a.txt"), "rb") as f:
            assert f.read() == b"hi"
    finally:
        import shutil
        shutil.rmtree(dest, ignore_errors=True)
        os.unlink(zip_path)


def test_extract_zip_safely_blocks_realpath_escape(tmp_path):
    # Construct a zip where the entry name itself is fine but the resolved realpath escapes
    # via a pre-existing symlink in dest. This is the belt-and-suspenders check.
    zip_path = _make_zip({"escape/oops.txt": b"x"})
    dest = tmp_path / "dest"
    dest.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    # Make dest/escape a symlink pointing outside.
    os.symlink(str(outside), str(dest / "escape"))
    try:
        entries = validate_zip(zip_path)
        with pytest.raises(ZipValidationError, match="unsafe paths"):
            extract_zip_safely(zip_path, str(dest), entries)
    finally:
        os.unlink(zip_path)
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: `ImportError: cannot import name 'extract_zip_safely'`.

- [ ] **Step 3: Implement `extract_zip_safely`**

Append to `backend/upload.py`:

```python
import os


def extract_zip_safely(
    zip_path: str,
    dest_dir: str,
    entries: list[zipfile.ZipInfo],
) -> None:
    """Extract the given entries into dest_dir, asserting each resolved path stays under it."""
    dest_real = os.path.realpath(dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in entries:
            target = os.path.join(dest_dir, info.filename)
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            target_real = os.path.realpath(target)
            # Both target_real and dest_real are absolute; check the realpath stays inside.
            if not (target_real == dest_real or target_real.startswith(dest_real + os.sep)):
                raise ZipValidationError("Zip contains unsafe paths")
            with zf.open(info, "r") as src, open(target_real, "wb") as dst:
                dst.write(src.read())
```

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 11 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/upload.py backend/tests/test_upload.py
git commit -m "feat(upload): extract_zip_safely with realpath escape check"
```

---

## Task 8: Backend — `rewrite_path`

**Files:**
- Modify: `backend/upload.py`
- Modify: `backend/tests/test_upload.py`

- [ ] **Step 1: Write the failing test**

Append to `backend/tests/test_upload.py`:

```python
from upload import rewrite_path


def test_rewrite_path_replaces_extraction_dir_with_display_name():
    out = rewrite_path("/tmp/sentinel-zip-abc/src/bad.exe", "/tmp/sentinel-zip-abc", "myproj.zip")
    assert out == "myproj.zip/src/bad.exe"


def test_rewrite_path_handles_top_level_file():
    out = rewrite_path("/tmp/sentinel-zip-abc/loose.bin", "/tmp/sentinel-zip-abc", "demo.zip")
    assert out == "demo.zip/loose.bin"


def test_rewrite_path_noop_when_prefix_does_not_match():
    out = rewrite_path("/some/other/path.txt", "/tmp/sentinel-zip-abc", "demo.zip")
    assert out == "/some/other/path.txt"
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: `ImportError: cannot import name 'rewrite_path'`.

- [ ] **Step 3: Implement `rewrite_path`**

Append to `backend/upload.py`:

```python
def rewrite_path(file_path: str, extraction_dir: str, display_name: str) -> str:
    """Rewrite extraction_dir-prefixed paths so they appear as <display_name>/<entry>."""
    prefix = extraction_dir.rstrip(os.sep) + os.sep
    if file_path.startswith(prefix):
        return f"{display_name}/{file_path[len(prefix):]}"
    if file_path == extraction_dir.rstrip(os.sep):
        return display_name
    return file_path
```

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: 14 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/upload.py backend/tests/test_upload.py
git commit -m "feat(upload): rewrite_path translates extraction_dir → display name"
```

---

## Task 9: Backend — `POST /scan/upload` handler (happy path)

**Files:**
- Modify: `backend/main.py`
- Modify: `backend/tests/test_api.py`

- [ ] **Step 1: Write the failing integration test**

Append to `backend/tests/test_api.py`:

```python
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
    # EICAR should be detected; if signatures.json/sigdb is empty in tests, this may be 0 — accept either.
    # But every threat that does fire must use the rewritten path.
    for t in threats:
        assert t["file_path"].startswith("demo.zip/")

    complete = next(e for e in events if e["type"] == "complete")
    assert complete["scan_metadata"]["directory_scanned"].startswith("zip://demo.zip")
```

> Note for the engineer: the test suite runs against an empty signature DB by design (see `backend/tests/conftest.py`). EICAR matches only when `signatures.json` is loaded into the runtime DB, which depends on the bundled signatures path. This test asserts the **shape** of the stream — paths are rewritten, the `complete` event arrives — without requiring the EICAR detection itself to fire. If signature loading is wired in tests, threat-count assertions can be tightened later.

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd backend && python -m pytest tests/test_api.py::test_scan_upload_happy_path_streams_threats -v
```
Expected: 404 — `/scan/upload` route does not exist yet.

- [ ] **Step 3: Add the handler in `backend/main.py`**

Add to the imports at the top:

```python
import shutil
import tempfile
import uuid

from fastapi import File, UploadFile

from upload import (
    MAX_UPLOAD_BYTES,
    ZipValidationError,
    extract_zip_safely,
    rewrite_path,
    validate_zip,
)
```

Add the handler below the existing `scan_directory_stream` function:

```python
@app.post("/scan/upload")
async def scan_upload_stream(file: UploadFile = File(...)):
    """Stream scan progress for an uploaded zip archive as NDJSON."""
    if scanner is None:
        async def err_init():
            yield json.dumps({"type": "error", "error": "Scanner not initialized"}) + "\n"
        return StreamingResponse(err_init(), media_type="application/x-ndjson")

    original_filename = file.filename or f"upload-{uuid.uuid4().hex}.zip"

    # Stream upload to a temp file with a size cap.
    tmp_zip = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp_zip_path = tmp_zip.name
    bytes_written = 0
    try:
        while chunk := await file.read(1024 * 1024):
            bytes_written += len(chunk)
            if bytes_written > MAX_UPLOAD_BYTES:
                tmp_zip.close()
                os.unlink(tmp_zip_path)
                async def err_too_big():
                    yield json.dumps({
                        "type": "error",
                        "error": f"Zip exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
                    }) + "\n"
                return StreamingResponse(err_too_big(), media_type="application/x-ndjson")
            tmp_zip.write(chunk)
        tmp_zip.close()
    except Exception as e:
        tmp_zip.close()
        try:
            os.unlink(tmp_zip_path)
        except OSError:
            pass
        async def err_upload():
            yield json.dumps({"type": "error", "error": f"Upload failed: {e}"}) + "\n"
        return StreamingResponse(err_upload(), media_type="application/x-ndjson")

    # Validate & extract.
    try:
        entries = validate_zip(tmp_zip_path)
    except ZipValidationError as e:
        os.unlink(tmp_zip_path)
        async def err_validate():
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"
        return StreamingResponse(err_validate(), media_type="application/x-ndjson")

    extraction_dir = tempfile.mkdtemp(prefix="sentinel-zip-")
    try:
        extract_zip_safely(tmp_zip_path, extraction_dir, entries)
    except ZipValidationError as e:
        shutil.rmtree(extraction_dir, ignore_errors=True)
        os.unlink(tmp_zip_path)
        async def err_extract():
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"
        return StreamingResponse(err_extract(), media_type="application/x-ndjson")

    # Now mirror the existing /scan handler: create a scan row, fan out, stream events.
    directory_label = f"zip://{original_filename}"
    scan_id = create_scan(directory_label)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    SENTINEL = object()

    def push_event(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def on_threat(threat: dict) -> None:
        rewritten = rewrite_path(threat["file_path"], extraction_dir, original_filename)
        try:
            add_threat(
                scan_id=scan_id,
                file_path=rewritten,
                file_size_bytes=threat["file_size_bytes"],
                tier=threat["tier"],
                evidence=threat.get("evidence", []),
                skipped_reason=threat.get("skipped_reason"),
            )
        except Exception:
            logger.exception("Failed to persist threat")
        push_event({
            "type": "threat",
            "file_path": rewritten,
            "file_size_bytes": threat["file_size_bytes"],
            "tier": threat["tier"],
            "evidence": threat.get("evidence", []),
            "skipped_reason": threat.get("skipped_reason"),
            "size_limit_bytes": threat.get("size_limit_bytes"),
            "detected_timestamp": datetime.utcnow().isoformat(),
        })

    def on_progress(files_scanned: int, total_files: int, current_file: str) -> None:
        push_event({
            "type": "progress",
            "files_scanned": files_scanned,
            "total_files": total_files,
            "current_file": rewrite_path(current_file, extraction_dir, original_filename),
        })

    def run_scan() -> None:
        try:
            threats_raw, total_files, scan_duration = scanner.scan_directory(
                extraction_dir,
                on_progress=on_progress,
                on_threat=on_threat,
            )
            tiers = [t["tier"] for t in threats_raw]
            summary = {
                "high_count": tiers.count("high"),
                "suspicious_count": tiers.count("suspicious"),
                "none_count": tiers.count("none"),
            }
            scan_metadata = {
                "scan_time": datetime.utcnow().isoformat(),
                "directory_scanned": directory_label,
                "total_files_scanned": total_files,
                "scan_duration_seconds": scan_duration,
            }
            threats_found = summary["high_count"] + summary["suspicious_count"]
            complete_scan(scan_id, total_files, threats_found)
            push_event({
                "type": "complete",
                "scan_metadata": scan_metadata,
                "summary": summary,
                "threats": [
                    {
                        "file_path": rewrite_path(t["file_path"], extraction_dir, original_filename),
                        "file_size_bytes": t["file_size_bytes"],
                        "tier": t["tier"],
                        "evidence": t.get("evidence", []),
                        "skipped_reason": t.get("skipped_reason"),
                        "size_limit_bytes": t.get("size_limit_bytes"),
                    }
                    for t in threats_raw
                ],
            })
        except Exception as e:
            logger.exception("Upload scan failed")
            push_event({"type": "error", "error": f"Scan failed: {e}"})
        finally:
            # Always clean up extraction artefacts.
            shutil.rmtree(extraction_dir, ignore_errors=True)
            try:
                os.unlink(tmp_zip_path)
            except OSError:
                pass
            loop.call_soon_threadsafe(queue.put_nowait, SENTINEL)

    async def event_generator():
        yield json.dumps({"type": "start", "scan_id": scan_id}) + "\n"
        loop.run_in_executor(None, run_scan)
        while True:
            event = await queue.get()
            if event is SENTINEL:
                break
            yield json.dumps(event) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")
```

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd backend && python -m pytest tests/test_api.py::test_scan_upload_happy_path_streams_threats -v
```
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add backend/main.py backend/tests/test_api.py
git commit -m "feat(api): add POST /scan/upload — multipart zip upload with NDJSON stream"
```

---

## Task 10: Backend — `POST /scan/upload` error cases

**Files:**
- Modify: `backend/tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

Append to `backend/tests/test_api.py`:

```python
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
```

- [ ] **Step 2: Run the tests and verify they pass (no new code needed)**

```bash
cd backend && python -m pytest tests/test_api.py -v -k upload
```
Expected: all 4 upload tests pass. The handler from Task 9 already emits these errors; this task just locks them in via assertions.

- [ ] **Step 3: Commit**

```bash
git add backend/tests/test_api.py
git commit -m "test(api): cover /scan/upload error cases (missing field, invalid zip, traversal)"
```

---

## Task 11: Backend — Cleanup verification

**Files:**
- Modify: `backend/tests/test_upload.py`

- [ ] **Step 1: Write the failing test**

Append to `backend/tests/test_upload.py`:

```python
def test_cleanup_temp_artifacts_after_validation_failure(tmp_path):
    """Caller must clean up. This test documents the contract: validate_zip
    does not delete the input file — that's the caller's job in /scan/upload's
    finally clause.
    """
    zip_path = _make_zip({"../bad": b"x"})
    try:
        with pytest.raises(ZipValidationError):
            validate_zip(zip_path)
        # File still exists — caller is responsible for cleanup.
        assert os.path.exists(zip_path)
    finally:
        os.unlink(zip_path)
```

- [ ] **Step 2: Run the test**

```bash
cd backend && python -m pytest tests/test_upload.py -v
```
Expected: pass (this codifies existing behaviour — there's no fix to apply, but the test guards against accidental change).

- [ ] **Step 3: Commit**

```bash
git add backend/tests/test_upload.py
git commit -m "test(upload): document validate_zip cleanup contract (caller owns the temp file)"
```

---

## Task 12: Frontend — extract `parseNdjsonLine` from `streamParser.ts`

**Files:**
- Modify: `frontend/lib/streamParser.ts`
- Create: `frontend/__tests__/lib/streamParser.test.ts`

- [ ] **Step 1: Write the failing test**

Create `frontend/__tests__/lib/streamParser.test.ts`:

```ts
import { parseNdjsonLine, StreamEvent } from '@/lib/streamParser';

describe('parseNdjsonLine', () => {
  it('parses a valid JSON line and calls onEvent once', () => {
    const events: StreamEvent[] = [];
    parseNdjsonLine('{"type":"start","scan_id":"abc"}', (e) => events.push(e));
    expect(events).toHaveLength(1);
    expect(events[0]).toEqual({ type: 'start', scan_id: 'abc' });
  });

  it('ignores empty / whitespace-only lines', () => {
    const events: StreamEvent[] = [];
    parseNdjsonLine('', (e) => events.push(e));
    parseNdjsonLine('   ', (e) => events.push(e));
    expect(events).toHaveLength(0);
  });

  it('swallows JSON.parse errors without throwing', () => {
    const events: StreamEvent[] = [];
    expect(() => parseNdjsonLine('{not json', (e) => events.push(e))).not.toThrow();
    expect(events).toHaveLength(0);
  });
});
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd frontend && npx jest __tests__/lib/streamParser.test.ts
```
Expected: `parseNdjsonLine is not a function` / import error.

- [ ] **Step 3: Extract & export `parseNdjsonLine`**

Edit `frontend/lib/streamParser.ts`. Above `parseStreamEvents`, add:

```ts
/**
 * Parses a single NDJSON line and invokes the callback if it's a valid JSON event.
 * Empty/whitespace-only lines are ignored. JSON.parse errors are logged and swallowed
 * so a single malformed line doesn't tear down the whole stream.
 */
export function parseNdjsonLine(
  line: string,
  onEvent: (event: StreamEvent) => void
): void {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const event = JSON.parse(trimmed) as StreamEvent;
    onEvent(event);
  } catch (e) {
    if (e instanceof SyntaxError) {
      console.error('Failed to parse JSON event:', trimmed, e.message);
    } else {
      throw e;
    }
  }
}
```

In the existing `parseStreamEvents`, replace the per-line `try { JSON.parse(line)... }` blocks with calls to `parseNdjsonLine(lines[i], onEvent)` and `parseNdjsonLine(buffer, onEvent)` respectively. Concretely:

Replace:
```ts
        try {
          const event = JSON.parse(line) as StreamEvent;
          onEvent(event);
        } catch (e) {
          if (e instanceof SyntaxError) {
            console.error("Failed to parse JSON event:", line, e.message);
          } else {
            throw e;
          }
        }
```
with:
```ts
        parseNdjsonLine(line, onEvent);
```

And replace the final-buffer parse block similarly with `parseNdjsonLine(buffer, onEvent);`.

- [ ] **Step 4: Run the tests and verify they pass**

```bash
cd frontend && npx jest __tests__/lib/streamParser.test.ts
```
Expected: 3 passed.

Also run the full Jest suite to confirm the refactor didn't regress anything:

```bash
cd frontend && npm test
```
Expected: all existing tests still pass.

- [ ] **Step 5: Commit**

```bash
git add frontend/lib/streamParser.ts frontend/__tests__/lib/streamParser.test.ts
git commit -m "refactor(streamParser): extract parseNdjsonLine so XHR path can reuse it"
```

---

## Task 13: Frontend — add `parseStreamEventsFromXhr`

**Files:**
- Modify: `frontend/lib/streamParser.ts`
- Modify: `frontend/__tests__/lib/streamParser.test.ts`

- [ ] **Step 1: Write the failing test**

Append to `frontend/__tests__/lib/streamParser.test.ts`:

```ts
import { parseStreamEventsFromXhr } from '@/lib/streamParser';

describe('parseStreamEventsFromXhr', () => {
  it('dispatches events as responseText grows across progress ticks', () => {
    const events: any[] = [];
    // Minimal XHR-like stub: an EventTarget that exposes a mutable responseText.
    const xhrStub: any = {
      responseText: '',
      _handlers: {} as Record<string, ((evt: unknown) => void)[]>,
      addEventListener(name: string, fn: (evt: unknown) => void) {
        (this._handlers[name] ||= []).push(fn);
      },
      removeEventListener() {},
      _emit(name: string) {
        (this._handlers[name] || []).forEach((fn) => fn({}));
      },
    };

    parseStreamEventsFromXhr(xhrStub, (e) => events.push(e));

    xhrStub.responseText = '{"type":"start","scan_id":"x"}\n';
    xhrStub._emit('progress');

    xhrStub.responseText += '{"type":"progress","files_scanned":1,"total_files":1,"current_file":"a"}\n';
    xhrStub._emit('progress');

    xhrStub.responseText += '{"type":"complete","scan_metadata":{},"summary":{},"threats":[]}\n';
    xhrStub._emit('loadend');

    expect(events.map((e) => e.type)).toEqual(['start', 'progress', 'complete']);
  });

  it('does not re-dispatch already-seen events on subsequent progress ticks', () => {
    const events: any[] = [];
    const xhrStub: any = {
      responseText: '{"type":"start","scan_id":"y"}\n',
      _handlers: {} as Record<string, ((evt: unknown) => void)[]>,
      addEventListener(name: string, fn: (evt: unknown) => void) {
        (this._handlers[name] ||= []).push(fn);
      },
      removeEventListener() {},
      _emit(name: string) {
        (this._handlers[name] || []).forEach((fn) => fn({}));
      },
    };
    parseStreamEventsFromXhr(xhrStub, (e) => events.push(e));
    xhrStub._emit('progress');
    xhrStub._emit('progress'); // No new data
    expect(events).toHaveLength(1);
  });
});
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd frontend && npx jest __tests__/lib/streamParser.test.ts
```
Expected: `parseStreamEventsFromXhr is not a function`.

- [ ] **Step 3: Implement `parseStreamEventsFromXhr`**

Append to `frontend/lib/streamParser.ts`:

```ts
/**
 * Minimal subset of XMLHttpRequest needed by the NDJSON-from-XHR parser.
 * Concrete XHRs satisfy this interface; tests can pass an EventTarget-like stub.
 */
export interface XhrLike {
  responseText: string;
  addEventListener(name: 'progress' | 'loadend' | 'error', fn: (evt: unknown) => void): void;
  removeEventListener(name: 'progress' | 'loadend' | 'error', fn: (evt: unknown) => void): void;
}

/**
 * Subscribe to an XHR's response stream. On each "progress" event, slice the
 * newly-arrived suffix off responseText, split on newlines, and feed each
 * complete line through parseNdjsonLine. The trailing partial line (if any) is
 * held until the next progress tick or the final "loadend" event.
 *
 * Returns a cleanup function that detaches all listeners.
 */
export function parseStreamEventsFromXhr(
  xhr: XhrLike,
  onEvent: (event: StreamEvent) => void
): () => void {
  let consumed = 0;
  let buffer = '';

  const drain = (final: boolean) => {
    const text = xhr.responseText;
    if (text.length > consumed) {
      buffer += text.slice(consumed);
      consumed = text.length;
    }
    const lines = buffer.split('\n');
    const lastIdx = final ? lines.length : lines.length - 1;
    for (let i = 0; i < lastIdx; i++) {
      parseNdjsonLine(lines[i], onEvent);
    }
    buffer = final ? '' : lines[lines.length - 1];
  };

  const onProgress = () => drain(false);
  const onLoadEnd = () => drain(true);

  xhr.addEventListener('progress', onProgress);
  xhr.addEventListener('loadend', onLoadEnd);

  return () => {
    xhr.removeEventListener('progress', onProgress);
    xhr.removeEventListener('loadend', onLoadEnd);
  };
}
```

- [ ] **Step 4: Run the tests and verify they pass**

```bash
cd frontend && npx jest __tests__/lib/streamParser.test.ts
```
Expected: 5 passed (3 from Task 12 + 2 new).

- [ ] **Step 5: Commit**

```bash
git add frontend/lib/streamParser.ts frontend/__tests__/lib/streamParser.test.ts
git commit -m "feat(streamParser): add parseStreamEventsFromXhr for upload-progress flow"
```

---

## Task 14: Frontend — install shadcn `Tabs`

**Files:**
- Create: `frontend/components/ui/tabs.tsx` (generated by shadcn CLI)

- [ ] **Step 1: Add the component**

From `frontend/`:
```bash
cd frontend && npx shadcn@latest add tabs
```
Expected: prompts may ask about overwriting / dependencies. Accept defaults. A `frontend/components/ui/tabs.tsx` file appears.

If the CLI fails (network, registry mismatch with `base-nova`), fall back to copying from another `base-nova` project or pull from `https://ui.shadcn.com/r/styles/base-nova/tabs.json`. The component must export `Tabs`, `TabsList`, `TabsTrigger`, `TabsContent`.

- [ ] **Step 2: Verify it builds**

```bash
cd frontend && npm run build
```
Expected: build succeeds with no `Cannot resolve @/components/ui/tabs` error.

- [ ] **Step 3: Commit**

```bash
git add frontend/components/ui/tabs.tsx frontend/package.json frontend/package-lock.json
git commit -m "feat(ui): add shadcn Tabs component"
```

---

## Task 15: Frontend — `ZipUploadForm` component

**Files:**
- Create: `frontend/components/ZipUploadForm.tsx`
- Create: `frontend/__tests__/components/ZipUploadForm.test.tsx`

- [ ] **Step 1: Write the failing test**

Create `frontend/__tests__/components/ZipUploadForm.test.tsx`:

```tsx
import { render, screen, fireEvent } from '@testing-library/react';
import ZipUploadForm from '@/components/ZipUploadForm';

describe('ZipUploadForm', () => {
  it('renders the drop zone and disabled Start Scan button initially', () => {
    render(<ZipUploadForm />);
    expect(screen.getByText(/drop a \.zip/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /start scan/i })).toBeDisabled();
  });

  it('enables Start Scan once a file is selected', () => {
    render(<ZipUploadForm />);
    const input = screen.getByLabelText(/zip file/i) as HTMLInputElement;
    const file = new File(['dummy'], 'demo.zip', { type: 'application/zip' });
    fireEvent.change(input, { target: { files: [file] } });
    expect(screen.getByText('demo.zip')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /start scan/i })).toBeEnabled();
  });

  it('rejects oversized files client-side before any request fires', () => {
    render(<ZipUploadForm />);
    const input = screen.getByLabelText(/zip file/i) as HTMLInputElement;
    const oversize = new File(
      [new ArrayBuffer(101 * 1024 * 1024)],
      'huge.zip',
      { type: 'application/zip' }
    );
    fireEvent.change(input, { target: { files: [oversize] } });
    expect(screen.getByText(/exceeds 100 MB/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /start scan/i })).toBeDisabled();
  });
});
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd frontend && npx jest __tests__/components/ZipUploadForm.test.tsx
```
Expected: `Cannot find module '@/components/ZipUploadForm'`.

- [ ] **Step 3: Implement the component**

Create `frontend/components/ZipUploadForm.tsx`:

```tsx
'use client';

import { useRef, useState } from 'react';
import { useRouter } from 'next/navigation';
import { parseStreamEventsFromXhr, StreamEvent } from '@/lib/streamParser';
import { getApiBaseUrl } from '@/lib/api';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import { Alert, AlertDescription } from '@/components/ui/alert';
import ProgressIndicator from './ProgressIndicator';

const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

type Phase = 'idle' | 'uploading' | 'scanning' | 'completing';

export default function ZipUploadForm() {
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState('');
  const [phase, setPhase] = useState<Phase>('idle');
  const [uploadPercent, setUploadPercent] = useState(0);
  const [filesScanned, setFilesScanned] = useState(0);
  const [currentFile, setCurrentFile] = useState('');
  const [threatCount, setThreatCount] = useState(0);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const startTimeRef = useRef(0);
  const intervalRef = useRef<NodeJS.Timeout | null>(null);
  const router = useRouter();

  const handleFile = (f: File | null) => {
    setError('');
    if (!f) {
      setFile(null);
      return;
    }
    if (f.size > MAX_UPLOAD_BYTES) {
      setError(`File exceeds 100 MB limit (got ${formatSize(f.size)}).`);
      setFile(null);
      return;
    }
    setFile(f);
  };

  const handleStart = () => {
    if (!file) return;
    setError('');
    setPhase('uploading');
    setUploadPercent(0);
    setFilesScanned(0);
    setCurrentFile('');
    setThreatCount(0);
    setElapsedSeconds(0);
    startTimeRef.current = Date.now();
    intervalRef.current = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startTimeRef.current) / 1000));
    }, 500);

    const xhr = new XMLHttpRequest();
    let scanId = '';
    let hadError = false;

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable) {
        setUploadPercent(Math.round((evt.loaded / evt.total) * 100));
      }
    };
    xhr.upload.onload = () => setPhase('scanning');

    parseStreamEventsFromXhr(xhr, (event: StreamEvent) => {
      switch (event.type) {
        case 'start':
          scanId = event.scan_id;
          break;
        case 'progress':
          setFilesScanned(event.files_scanned);
          setCurrentFile(event.current_file);
          break;
        case 'threat':
          setThreatCount((c) => c + 1);
          break;
        case 'complete':
          setPhase('completing');
          break;
        case 'error':
          hadError = true;
          setError(event.error);
          setPhase('idle');
          break;
      }
    });

    xhr.addEventListener('loadend', () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      if (scanId && !hadError) {
        router.push(`/scan/${scanId}`);
      }
    });

    xhr.addEventListener('error', () => {
      setError('Upload failed. Please try again.');
      setPhase('idle');
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    });

    const form = new FormData();
    form.append('file', file);
    xhr.open('POST', `${getApiBaseUrl()}/scan/upload`);
    xhr.send(form);
  };

  const isRunning = phase !== 'idle';

  return (
    <div className="space-y-4">
      <div className="space-y-2">
        <Label htmlFor="zip-input">Zip file</Label>
        <div
          className="rounded-lg border-2 border-dashed border-muted-foreground/30 bg-muted/20 p-6 text-center text-sm text-muted-foreground"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleFile(e.dataTransfer.files?.[0] ?? null);
          }}
        >
          Drop a .zip file here, or
          <label className="ml-1 cursor-pointer underline">
            choose a file
            <input
              id="zip-input"
              type="file"
              accept=".zip,application/zip"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0] ?? null)}
              disabled={isRunning}
            />
          </label>
        </div>
        {file && (
          <p className="text-xs text-muted-foreground">
            <span className="font-medium text-foreground">{file.name}</span> · {formatSize(file.size)}
          </p>
        )}
      </div>

      {error && (
        <Alert variant="destructive">
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      <Button
        type="button"
        onClick={handleStart}
        disabled={!file || isRunning}
        className="w-full"
      >
        {phase === 'uploading' && `Uploading… ${uploadPercent}%`}
        {phase === 'scanning' && 'Scanning…'}
        {phase === 'completing' && 'Loading results…'}
        {phase === 'idle' && 'Start Scan'}
      </Button>

      {(phase === 'scanning' || phase === 'completing') && (
        <div className="rounded-lg border bg-muted/40 p-4 space-y-3">
          <div className="flex justify-between text-sm">
            <span className="text-muted-foreground">
              <strong className="text-foreground">{filesScanned.toLocaleString()}</strong> files scanned
            </span>
            <span className="text-muted-foreground">
              <strong className="text-foreground">{threatCount}</strong> threats found
            </span>
          </div>
          <ProgressIndicator
            filesScanned={filesScanned}
            totalFiles={filesScanned}
            elapsedSeconds={elapsedSeconds}
            currentFile={currentFile || '—'}
          />
        </div>
      )}
    </div>
  );
}
```

- [ ] **Step 4: Run the tests and verify they pass**

```bash
cd frontend && npx jest __tests__/components/ZipUploadForm.test.tsx
```
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add frontend/components/ZipUploadForm.tsx frontend/__tests__/components/ZipUploadForm.test.tsx
git commit -m "feat(ui): add ZipUploadForm with drop-zone and upload-progress bar"
```

---

## Task 16: Frontend — wrap `ScanForm` in `<Tabs>`

**Files:**
- Modify: `frontend/components/ScanForm.tsx`

- [ ] **Step 1: Refactor `ScanForm.tsx`**

The current `ScanForm` already owns the path-based flow. We rename its internal function to `DirectoryScanForm` (a default-exported component named `ScanForm` keeps its public name), then render the new tabbed shell.

Replace the entire file with:

```tsx
'use client';

import { useState, useRef } from 'react';
import { useRouter } from 'next/navigation';
import { parseStreamEvents, StreamEvent } from '@/lib/streamParser';
import ProgressIndicator from './ProgressIndicator';
import ZipUploadForm from './ZipUploadForm';
import { getApiBaseUrl } from '@/lib/api';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';

interface ScanFormProps {
  onScanStart?: (scanId: string) => void;
}

type ScanPhase = 'idle' | 'scanning' | 'completing';

function DirectoryScanForm({ onScanStart }: ScanFormProps) {
  const [directoryPath, setDirectoryPath] = useState('');
  const [error, setError] = useState('');
  const [phase, setPhase] = useState<ScanPhase>('idle');
  const [filesScanned, setFilesScanned] = useState(0);
  const [currentFile, setCurrentFile] = useState('');
  const [threatCount, setThreatCount] = useState(0);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const startTimeRef = useRef<number>(0);
  const elapsedIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const router = useRouter();

  const resetState = () => {
    setFilesScanned(0);
    setCurrentFile('');
    setThreatCount(0);
    setElapsedSeconds(0);
    if (elapsedIntervalRef.current) {
      clearInterval(elapsedIntervalRef.current);
      elapsedIntervalRef.current = null;
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    if (!directoryPath.trim()) {
      setError('Please enter a directory path');
      return;
    }
    setPhase('scanning');
    resetState();
    startTimeRef.current = Date.now();
    elapsedIntervalRef.current = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startTimeRef.current) / 1000));
    }, 500);

    let scanId = '';
    let hadError = false;
    try {
      const response = await fetch(`${getApiBaseUrl()}/scan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ directory_path: directoryPath }),
      });
      if (!response.ok) {
        throw new Error(`Request failed: ${response.status} ${response.statusText}`);
      }
      await parseStreamEvents(response, (event: StreamEvent) => {
        switch (event.type) {
          case 'start':
            scanId = event.scan_id;
            onScanStart?.(scanId);
            break;
          case 'progress':
            setFilesScanned(event.files_scanned);
            setCurrentFile(event.current_file);
            break;
          case 'threat':
            setThreatCount((c) => c + 1);
            break;
          case 'complete':
            setPhase('completing');
            break;
          case 'error':
            hadError = true;
            setError(event.error);
            setPhase('idle');
            break;
        }
      });
      if (scanId && !hadError) {
        router.push(`/scan/${scanId}`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to run scan');
      setPhase('idle');
    } finally {
      if (elapsedIntervalRef.current) {
        clearInterval(elapsedIntervalRef.current);
        elapsedIntervalRef.current = null;
      }
    }
  };

  const isRunning = phase !== 'idle';

  return (
    <div className="space-y-4">
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="space-y-2">
          <Label htmlFor="directory">Directory Path</Label>
          <Input
            id="directory"
            type="text"
            value={directoryPath}
            onChange={(e) => setDirectoryPath(e.target.value)}
            placeholder="/path/to/scan"
            disabled={isRunning}
          />
        </div>
        {error && (
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        <Button type="submit" disabled={isRunning} className="w-full">
          {phase === 'scanning' && 'Scanning...'}
          {phase === 'completing' && 'Loading results...'}
          {phase === 'idle' && 'Start Scan'}
        </Button>
      </form>
      {isRunning && (
        <div className="rounded-lg border bg-muted/40 p-4 space-y-3">
          <div className="flex justify-between text-sm">
            <span className="text-muted-foreground">
              <strong className="text-foreground">{filesScanned.toLocaleString()}</strong> files scanned
            </span>
            <span className="text-muted-foreground">
              <strong className="text-foreground">{threatCount}</strong> threats found
            </span>
          </div>
          <ProgressIndicator
            filesScanned={filesScanned}
            totalFiles={filesScanned}
            elapsedSeconds={elapsedSeconds}
            currentFile={currentFile || '—'}
          />
        </div>
      )}
    </div>
  );
}

export default function ScanForm(props: ScanFormProps) {
  return (
    <Tabs defaultValue="directory" className="w-full">
      <TabsList className="grid w-full grid-cols-2">
        <TabsTrigger value="directory">Directory path</TabsTrigger>
        <TabsTrigger value="upload">Upload zip</TabsTrigger>
      </TabsList>
      <TabsContent value="directory" className="pt-4">
        <DirectoryScanForm {...props} />
      </TabsContent>
      <TabsContent value="upload" className="pt-4">
        <ZipUploadForm />
      </TabsContent>
    </Tabs>
  );
}
```

- [ ] **Step 2: Verify build & existing tests still pass**

```bash
cd frontend && npm run build && npm test
```
Expected: build succeeds. All previously-passing Jest tests still pass.

- [ ] **Step 3: Commit**

```bash
git add frontend/components/ScanForm.tsx
git commit -m "feat(ui): tabbed Directory path / Upload zip in ScanForm"
```

---

## Task 17: Frontend — ZIP badge in `ScanHistory`

**Files:**
- Modify: `frontend/components/ScanHistory.tsx`
- Create: `frontend/__tests__/components/ScanHistory-zip-badge.test.tsx`

- [ ] **Step 1: Write the failing test**

Create `frontend/__tests__/components/ScanHistory-zip-badge.test.tsx`:

```tsx
import { render, screen } from '@testing-library/react';
import { Table, TableBody } from '@/components/ui/table';
import { ScanRow } from '@/components/ScanHistory';

const baseScan = {
  id: 'scan-1',
  status: 'completed',
  scan_start_time: '2026-05-27T12:00:00Z',
  total_files_scanned: 5,
  threats_found: 0,
};

describe('ScanRow ZIP badge', () => {
  it('renders bare filename and ZIP badge when directory_path starts with zip://', () => {
    render(
      <Table>
        <TableBody>
          <ScanRow scan={{ ...baseScan, directory_path: 'zip://demo.zip' }} />
        </TableBody>
      </Table>
    );
    expect(screen.getByText('demo.zip')).toBeInTheDocument();
    expect(screen.getByText('ZIP')).toBeInTheDocument();
  });

  it('renders the literal path (no ZIP badge) for non-upload scans', () => {
    render(
      <Table>
        <TableBody>
          <ScanRow scan={{ ...baseScan, directory_path: '/var/scan' }} />
        </TableBody>
      </Table>
    );
    expect(screen.getByText('/var/scan')).toBeInTheDocument();
    expect(screen.queryByText('ZIP')).not.toBeInTheDocument();
  });
});
```

- [ ] **Step 2: Run the test and verify it fails**

```bash
cd frontend && npx jest __tests__/components/ScanHistory-zip-badge.test.tsx
```
Expected: `Unable to find an element with the text: demo.zip` (currently the row shows the literal `zip://demo.zip` string).

- [ ] **Step 3: Update `ScanRow`**

In `frontend/components/ScanHistory.tsx`, replace the `<TableCell>` that renders `scan.directory_path` (the first `<TableCell>` in `ScanRow`) with:

```tsx
      <TableCell
        className="font-mono text-sm max-w-[280px] truncate"
        title={scan.directory_path}
      >
        {scan.directory_path.startsWith('zip://') ? (
          <span className="inline-flex items-center gap-1.5">
            <span>{scan.directory_path.slice('zip://'.length)}</span>
            <Badge variant="secondary">ZIP</Badge>
          </span>
        ) : (
          scan.directory_path
        )}
      </TableCell>
```

`Badge` is already imported at the top of the file.

- [ ] **Step 4: Run the test and verify it passes**

```bash
cd frontend && npx jest __tests__/components/ScanHistory-zip-badge.test.tsx
```
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add frontend/components/ScanHistory.tsx frontend/__tests__/components/ScanHistory-zip-badge.test.tsx
git commit -m "feat(ui): show bare filename + ZIP badge for zip:// scans"
```

---

## Task 18: E2E — Playwright happy-path upload test

**Files:**
- Modify: `frontend/e2e/scan-flow.spec.ts`

- [ ] **Step 1: Add a stubbed upload test**

Append to `frontend/e2e/scan-flow.spec.ts` (inside the existing `test.describe` block):

```ts
  test('zip upload tab uploads file and routes to scan detail', async ({ page }) => {
    // Stub the upload endpoint with an NDJSON stream that mimics a real scan.
    await page.route('**/scan/upload', async (route) => {
      const body = [
        '{"type":"start","scan_id":"upload-1"}',
        '{"type":"progress","files_scanned":1,"total_files":1,"current_file":"demo.zip/eicar.com"}',
        '{"type":"threat","file_path":"demo.zip/eicar.com","file_size_bytes":68,"tier":"high","evidence":[],"skipped_reason":null,"detected_timestamp":"2026-05-27T00:00:00Z"}',
        '{"type":"complete","scan_metadata":{"scan_id":"upload-1","directory_path":"zip://demo.zip","scan_start_time":"2026-05-27T00:00:00Z","scan_end_time":"2026-05-27T00:00:01Z","total_files_scanned":1,"scan_duration_seconds":1},"summary":{"high_count":1,"suspicious_count":0,"none_count":0},"threats":[]}',
        '',
      ].join('\n');
      await route.fulfill({
        status: 200,
        contentType: 'application/x-ndjson',
        body,
      });
    });

    // Stub the scan-detail page the router will navigate to.
    await stubScanDetail(page, 'upload-1');
    await stubScansList(page, []);

    await page.goto(HOME_URL, { waitUntil: 'domcontentloaded' });

    // Switch to the Upload zip tab.
    await page.getByRole('tab', { name: /upload zip/i }).click();

    // Drop a tiny in-memory file into the hidden <input type="file">.
    const fileChooserInput = page.locator('input[type="file"]');
    await fileChooserInput.setInputFiles({
      name: 'demo.zip',
      mimeType: 'application/zip',
      buffer: Buffer.from([0x50, 0x4b, 0x05, 0x06, ...Array(18).fill(0)]), // empty-zip EOCD
    });

    // Filename + size hint should appear.
    await expect(page.getByText('demo.zip')).toBeVisible({ timeout: LONG_TIMEOUT });

    // Start Scan.
    await page.getByRole('button', { name: /start scan/i }).click();

    // After the stubbed complete event, the router pushes /scan/upload-1.
    await expect(page).toHaveURL(/\/scan\/upload-1/, { timeout: LONG_TIMEOUT });
  });
```

- [ ] **Step 2: Run the test**

```bash
cd frontend && npx playwright test --project=chromium e2e/scan-flow.spec.ts
```
Expected: all 5 tests pass (4 existing + 1 new).

- [ ] **Step 3: Commit**

```bash
git add frontend/e2e/scan-flow.spec.ts
git commit -m "test(e2e): cover zip-upload tab happy path with stubbed NDJSON"
```

---

## Task 19: Manual verification & end-to-end smoke

**Files:** none — sanity-check the wired-up feature end-to-end.

- [ ] **Step 1: Start the backend with signatures loaded**

```bash
cd backend && uv run python main.py
```
Expected: server logs `Uvicorn running on http://0.0.0.0:8000`. The signature DB should load if `data/sigdb/` is present.

- [ ] **Step 2: Start the frontend dev server**

```bash
cd frontend && npm run dev
```
Expected: Next.js dev server up at `http://localhost:3000`.

- [ ] **Step 3: Build a tiny EICAR zip**

```bash
cd /tmp && rm -rf eicar-demo && mkdir eicar-demo && cd eicar-demo
printf 'X5O!P%%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*' > eicar.com
zip eicar-demo.zip eicar.com
```

- [ ] **Step 4: Upload via the UI**

In a browser at `http://localhost:3000`:
1. Click the **Upload zip** tab.
2. Drag `eicar-demo.zip` (or click "choose a file" and pick it).
3. Verify the filename + `0.X KB` size text appears.
4. Click **Start Scan**.
5. Watch the upload-progress percentage rise to 100% (very fast on localhost).
6. Watch the file-scanned counter tick from 0 → 1 and the threat counter become 1.
7. Confirm the browser navigates to `/scan/<scan_id>`.
8. On the detail page, the threat `file_path` should read `eicar-demo.zip/eicar.com`.

- [ ] **Step 5: Verify scan history**

Navigate back to `/`. The new row in **Scan History** should display `eicar-demo.zip` (bare filename) plus a small **ZIP** badge in the directory column, with `H: 1` in the threats column.

- [ ] **Step 6: Negative path — oversized file (client-side)**

Create a fake 101 MB file (`head -c 105906176 /dev/urandom > /tmp/big.zip`) and try to attach it. The client should reject before any request fires: an alert "File exceeds 100 MB limit (got 101.0 MB)." appears, and **Start Scan** stays disabled.

- [ ] **Step 7: Negative path — invalid zip (server-side)**

```bash
echo "not a zip" > /tmp/bogus.zip
```
Upload `bogus.zip`. The UI should surface a destructive `Alert` reading **File is not a valid zip archive**. No scan-detail navigation happens. Scan History gains no new row.

- [ ] **Step 8: Confirm cleanup**

After the EICAR run completes, no `sentinel-zip-*` directories should remain in `/tmp`:

```bash
ls /tmp/ | grep sentinel-zip
```
Expected: no matches.

---

## Self-Review Notes

**Spec coverage:**
- §2 decisions — Tabs, 100 MB cap, extract→scan→delete, history badge, safety guards, separate endpoint ⇒ Tasks 14, 15, 16, 17 (UI) + 1, 2–11 (backend).
- §3 backend flow — multipart, size cap, validate, extract, run, rewrite, cleanup ⇒ Task 9 covers the whole flow; Tasks 2–8 cover the helpers it depends on; Task 11 codifies the cleanup contract.
- §3.3 `backend/upload.py` public surface — Tasks 2 (skeleton), 3–6 (`validate_zip`), 7 (`extract_zip_safely`), 8 (`rewrite_path`).
- §3.4 reused event pipeline — Task 9 inlines the same producer/consumer pattern; spec explicitly permits this without forcing a helper extract.
- §4 frontend — Tasks 15 (`ZipUploadForm`), 16 (Tabs in `ScanForm`), 17 (history badge), 14 (Tabs install). XHR with upload-progress is covered in Task 15; shared parser core in Tasks 12–13.
- §5 error handling — Task 10 covers missing field / invalid zip / traversal; oversize is covered client-side (Task 15) and server-side (Task 9's chunk loop).
- §6 testing — backend unit tests in `test_upload.py` (Tasks 2–8, 11), integration in `test_api.py` (Tasks 9, 10), frontend Jest (Tasks 12, 13, 15, 17), E2E (Task 18), manual smoke (Task 19).
- §7 out-of-scope items — `.tar`/`.7z`, encrypted zips, `webkitdirectory`, re-scan retention. Plan does **not** implement these. ✓

**Placeholder scan:** None.

**Type consistency:** `validate_zip`/`extract_zip_safely`/`rewrite_path` signatures match between definition (Tasks 3, 7, 8) and use (Task 9). `parseNdjsonLine` / `parseStreamEventsFromXhr` exports (Tasks 12, 13) match consumers (Task 15). `ScanRow`'s `Scan` shape is the existing one — adding the badge requires no field changes.

**Ambiguity check:** "Reject if `Content-Length > 100 MB`" — implemented as a streaming byte counter (Task 9) rather than trusting the header, because the header can be missing or wrong. This is a deliberate strengthening of the spec.
