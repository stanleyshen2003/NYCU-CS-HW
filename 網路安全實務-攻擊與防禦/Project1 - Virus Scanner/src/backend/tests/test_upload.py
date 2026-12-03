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


def _make_zip(entries: dict[str, bytes]) -> str:
    """Write a zip to a temp path and return the path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return tmp.name


def test_validate_zip_returns_safe_entries():
    from upload import validate_zip
    zip_path = _make_zip({"a.txt": b"hello", "sub/b.txt": b"world"})
    try:
        entries = validate_zip(zip_path)
        names = sorted(e.filename for e in entries)
        assert names == ["a.txt", "sub/b.txt"]
    finally:
        os.unlink(zip_path)


def test_validate_zip_rejects_invalid_zip():
    from upload import validate_zip
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    tmp.write(b"not a zip at all")
    tmp.close()
    try:
        with pytest.raises(ZipValidationError, match="not a valid zip"):
            validate_zip(tmp.name)
    finally:
        os.unlink(tmp.name)


def test_validate_zip_rejects_parent_traversal():
    from upload import validate_zip
    zip_path = _make_zip({"../etc/passwd": b"x", "ok.txt": b"y"})
    try:
        with pytest.raises(ZipValidationError, match="unsafe paths"):
            validate_zip(zip_path)
    finally:
        os.unlink(zip_path)


def test_validate_zip_rejects_absolute_entry():
    from upload import validate_zip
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


def test_validate_zip_rejects_total_uncompressed_too_large(monkeypatch):
    from upload import validate_zip
    # Patch the cap down so we don't need to create a real 1 GB zip.
    monkeypatch.setattr("upload.MAX_UNCOMPRESSED_BYTES", 100)
    zip_path = _make_zip({"big.txt": b"X" * 200})
    try:
        with pytest.raises(ZipValidationError, match="extraction size limit"):
            validate_zip(zip_path)
    finally:
        os.unlink(zip_path)


def test_validate_zip_rejects_high_compression_ratio(monkeypatch):
    from upload import validate_zip
    # The default cap is 10×. A long run of identical bytes compresses far harder than that.
    zip_path = _make_zip({"bomb.txt": b"A" * 100_000})
    try:
        with pytest.raises(ZipValidationError, match="extraction size limit|compression ratio"):
            validate_zip(zip_path)
    finally:
        os.unlink(zip_path)


def test_validate_zip_filters_symlinks():
    from upload import validate_zip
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


def test_extract_zip_safely_writes_only_under_dest():
    from upload import validate_zip, extract_zip_safely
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
    from upload import validate_zip, extract_zip_safely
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


def test_rewrite_path_replaces_extraction_dir_with_display_name():
    from upload import rewrite_path
    out = rewrite_path("/tmp/sentinel-zip-abc/src/bad.exe", "/tmp/sentinel-zip-abc", "myproj.zip")
    assert out == "myproj.zip/src/bad.exe"


def test_rewrite_path_handles_top_level_file():
    from upload import rewrite_path
    out = rewrite_path("/tmp/sentinel-zip-abc/loose.bin", "/tmp/sentinel-zip-abc", "demo.zip")
    assert out == "demo.zip/loose.bin"


def test_rewrite_path_noop_when_prefix_does_not_match():
    from upload import rewrite_path
    out = rewrite_path("/some/other/path.txt", "/tmp/sentinel-zip-abc", "demo.zip")
    assert out == "/some/other/path.txt"


def _write_zip_at(path: str, entries: dict[str, bytes]) -> None:
    """Write a zip to an exact path (used to build nested-zip fixtures)."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


def test_extract_nested_zips_replaces_zip_with_directory(tmp_path):
    from upload import extract_nested_zips
    # Build outer/ containing inner.zip with eicar.txt inside.
    inner = tmp_path / "inner.zip"
    _write_zip_at(str(inner), {"eicar.txt": b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR"})

    extract_nested_zips(str(tmp_path))

    # inner.zip is now a directory whose contents are the inner entries.
    assert (tmp_path / "inner.zip").is_dir()
    assert (tmp_path / "inner.zip" / "eicar.txt").is_file()
    with open(tmp_path / "inner.zip" / "eicar.txt", "rb") as f:
        assert f.read().startswith(b"X5O!P")


def test_extract_nested_zips_recurses_multiple_levels(tmp_path):
    from upload import extract_nested_zips
    # Build B.zip containing payload.txt, then A.zip containing B.zip.
    b_path = tmp_path / "B.zip"
    _write_zip_at(str(b_path), {"payload.txt": b"hello"})
    with open(b_path, "rb") as f:
        b_bytes = f.read()
    os.unlink(b_path)
    a_path = tmp_path / "A.zip"
    _write_zip_at(str(a_path), {"B.zip": b_bytes})

    extract_nested_zips(str(tmp_path))

    assert (tmp_path / "A.zip").is_dir()
    assert (tmp_path / "A.zip" / "B.zip").is_dir()
    assert (tmp_path / "A.zip" / "B.zip" / "payload.txt").is_file()


def test_extract_nested_zips_skips_malformed_nested_zip(tmp_path):
    from upload import extract_nested_zips
    # A zip-extension file with garbage bytes — validate_zip rejects it; nested
    # extraction must leave it in place so the scanner can still see the bytes.
    bad = tmp_path / "broken.zip"
    bad.write_bytes(b"not a real zip")

    extract_nested_zips(str(tmp_path))

    assert bad.is_file()
    assert bad.read_bytes() == b"not a real zip"


def test_extract_nested_zips_honors_depth_cap(tmp_path):
    from upload import extract_nested_zips
    inner = tmp_path / "inner.zip"
    _write_zip_at(str(inner), {"payload.txt": b"hello"})

    # max_depth=0 → no work happens; the file stays a file.
    extract_nested_zips(str(tmp_path), max_depth=0)
    assert (tmp_path / "inner.zip").is_file()


def test_extract_nested_zips_honors_budget(tmp_path):
    from upload import extract_nested_zips
    inner = tmp_path / "inner.zip"
    _write_zip_at(str(inner), {"payload.txt": b"X" * 100})

    # A miserly budget that can't fit even the small payload → left as file.
    extract_nested_zips(str(tmp_path), remaining_budget=10)
    assert (tmp_path / "inner.zip").is_file()


def test_cleanup_temp_artifacts_after_validation_failure(tmp_path):
    """Caller must clean up. This test documents the contract: validate_zip
    does not delete the input file — that's the caller's job in /scan/upload's
    finally clause.
    """
    from upload import validate_zip
    zip_path = _make_zip({"../bad": b"x"})
    try:
        with pytest.raises(ZipValidationError):
            validate_zip(zip_path)
        # File still exists — caller is responsible for cleanup.
        assert os.path.exists(zip_path)
    finally:
        os.unlink(zip_path)
