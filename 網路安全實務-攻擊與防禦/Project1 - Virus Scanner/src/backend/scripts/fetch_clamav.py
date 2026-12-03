"""
Fetch ClamAV's main.cvd and extract main.hdb (MD5 hash signatures).

Requires the `clamav` package (provides `freshclam` and `sigtool`):
    sudo apt-get install clamav clamav-freshclam   # Debian/Ubuntu
    brew install clamav                            # macOS

Usage:
    uv run python -m scripts.fetch_clamav --output backend/data/raw/main.hdb

The script:
  1. Runs `freshclam` to download the latest main.cvd (HASHES only — never malware).
  2. Runs `sigtool -u main.cvd` to unpack it.
  3. Copies the extracted main.hdb to the requested location.

Safety: ClamAV CVDs contain signatures only, not malware samples.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator, Dict, Any, Optional


def parse_clamav_hdb(path: Path) -> Iterator[Dict[str, Any]]:
    """
    Yield {sha256, md5, name, source} for each row in a ClamAV .hdb file.

    .hdb format: md5:filesize:malwarename:functionality-level
    .hdb provides MD5 only — sha256 is always None. SignatureDB.build()
    routes these rows into md5_only_entries so they're reachable via
    lookup_md5() (see sigdb/database.py).
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(":", 3)
            if len(parts) < 3:
                continue
            md5, _size, name = parts[0], parts[1], parts[2]
            yield {
                "sha256": None,
                "md5": md5.strip().lower(),
                "name": name.strip(),
                "source": "clamav",
            }


def _ensure_tools_exist() -> Optional[str]:
    """Return None if all required tools exist, else an error message."""
    missing = [
        tool for tool in ("sudo", "freshclam", "sigtool")
        if shutil.which(tool) is None
    ]
    if missing:
        return (
            f"ERROR: missing required tools: {', '.join(missing)}\n"
            "Install ClamAV (and ensure `sudo` is on PATH):\n"
            "    sudo apt-get install clamav clamav-freshclam   # Debian/Ubuntu\n"
            "    brew install clamav                            # macOS"
        )
    return None


def fetch_and_extract_hdb(out_path: Path) -> Path:
    """Run freshclam + sigtool to produce a main.hdb at out_path.

    freshclam needs to write to /var/log/clamav/freshclam.log and stage temp
    files under /var/lib/clamav/, both of which require root on a typical
    package install. We invoke it under sudo, then chown the result back to
    the invoking user so the rest of the pipeline (sigtool unpack, shutil
    copy) runs unprivileged.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        subprocess.run(
            ["sudo", "freshclam", "--datadir", str(tmp_path), "--quiet"],
            check=True,
        )
        # freshclam ran as root → outputs are root-owned. Hand them back to us
        # so sigtool can write its unpacked files into the same temp dir.
        subprocess.run(
            ["sudo", "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(tmp_path)],
            check=True,
        )
        main_cvd = tmp_path / "main.cvd"
        if not main_cvd.is_file():
            raise FileNotFoundError(f"freshclam did not produce {main_cvd}")
        # sigtool -u writes a directory of files alongside the .cvd
        subprocess.run(
            ["sigtool", "-u", str(main_cvd)],
            check=True,
            cwd=tmp_path,
        )
        extracted = tmp_path / "main.hdb"
        if not extracted.is_file():
            raise FileNotFoundError(f"sigtool did not produce {extracted}")
        shutil.copy2(extracted, out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch ClamAV main.hdb")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    err = _ensure_tools_exist()
    if err:
        print(err, file=sys.stderr)
        return 1

    result = fetch_and_extract_hdb(args.output)
    size = os.path.getsize(result)
    print(f"Extracted {size:,} bytes to {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
