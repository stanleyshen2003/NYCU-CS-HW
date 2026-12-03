"""Safe zip-upload helpers used by POST /scan/upload."""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile

MAX_UPLOAD_BYTES = 100 * 1024 * 1024            # 100 MB hard cap on the uploaded zip itself.
MAX_UNCOMPRESSED_BYTES = 1 * 1024 * 1024 * 1024  # 1 GB cap on summed uncompressed entry sizes.
MAX_COMPRESSION_RATIO = 10                       # uncompressed/compressed ratio cap (zip-bomb guard).
MAX_NESTED_DEPTH = 8                             # depth cap for recursively unpacked nested zips.


class ZipValidationError(Exception):
    """Raised by validate_zip with a user-safe message; surfaced in the NDJSON error event."""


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
            if (info.external_attr >> 16) & 0xF000 == 0xA000:
                # Symbolic-link entry — silently skip during validation; never extracted.
                continue
            name = info.filename
            if name.startswith("/") or name.startswith("\\"):
                raise ZipValidationError("Zip contains unsafe paths")
            # Reject any ".." segment after normalisation.
            normalised = name.replace("\\", "/")
            if any(part == ".." for part in normalised.split("/")):
                raise ZipValidationError("Zip contains unsafe paths")
            entries.append(info)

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


def extract_nested_zips(
    root_dir: str,
    max_depth: int = MAX_NESTED_DEPTH,
    remaining_budget: int | None = None,
) -> int:
    """Recursively unpack any `.zip` files found under root_dir, in place.

    Each nested zip file is replaced by a directory of the same name
    containing its contents — so a scan of root_dir naturally descends into
    every level of nesting without the scanner itself needing to know about
    archives. Path display in the UI ends up as `<outer>/inner.zip/eicar.txt`.

    Safety:
      - Each nested zip is independently validated via validate_zip(), so the
        per-archive size and compression-ratio guards still apply.
      - `remaining_budget` (default: MAX_UNCOMPRESSED_BYTES) is a cumulative
        cap across the whole tree — a zip whose contents would exceed it is
        left in place.
      - `max_depth` bounds the chain length to prevent unbounded recursion.
      - Nested zips that are malformed, password-protected, or otherwise
        un-extractable are silently left in place. They are then scanned as
        opaque binaries — no detection regression vs. today.

    Returns the remaining budget after this subtree.
    """
    if remaining_budget is None:
        remaining_budget = MAX_UNCOMPRESSED_BYTES
    if max_depth <= 0 or remaining_budget <= 0:
        return remaining_budget

    # Snapshot zip paths before mutation; os.walk + in-tree rewrites don't mix.
    zip_paths: list[str] = []
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if name.lower().endswith(".zip"):
                zip_paths.append(os.path.join(dirpath, name))

    for zip_path in zip_paths:
        try:
            entries = validate_zip(zip_path)
        except ZipValidationError:
            continue  # malformed or unsafe — scanner sees the raw bytes.

        total = sum(e.file_size for e in entries)
        if total > remaining_budget:
            continue
        remaining_budget -= total

        parent = os.path.dirname(zip_path)
        tmp_dir = tempfile.mkdtemp(prefix=".sentinel-nested-", dir=parent)
        try:
            extract_zip_safely(zip_path, tmp_dir, entries)
        except (ZipValidationError, OSError, RuntimeError, zipfile.BadZipFile):
            shutil.rmtree(tmp_dir, ignore_errors=True)
            continue

        # Replace the zip file with a directory of the same name. After this,
        # os.walk() naturally descends into the extracted contents.
        os.unlink(zip_path)
        os.rename(tmp_dir, zip_path)

        remaining_budget = extract_nested_zips(
            zip_path, max_depth - 1, remaining_budget
        )
        if remaining_budget <= 0:
            break

    return remaining_budget


def rewrite_path(file_path: str, extraction_dir: str, display_name: str) -> str:
    """Rewrite extraction_dir-prefixed paths so they appear as <display_name>/<entry>."""
    prefix = extraction_dir.rstrip(os.sep) + os.sep
    if file_path.startswith(prefix):
        return f"{display_name}/{file_path[len(prefix):]}"
    if file_path == extraction_dir.rstrip(os.sep):
        return display_name
    return file_path
