"""
Fetch ClamAV's main.cvd and extract main.ndb (byte-pattern signatures).

Requires the `clamav` package (provides `freshclam` and `sigtool`):
    sudo apt-get install clamav clamav-freshclam   # Debian/Ubuntu
    brew install clamav                            # macOS

Usage:
    uv run python -m scripts.fetch_clamav_ndb --output backend/data/raw/main.ndb

The script:
  1. Runs `freshclam` to download the latest main.cvd (signatures only).
  2. Runs `sigtool -u main.cvd` to unpack it.
  3. Copies the extracted main.ndb to the requested location.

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


def _ensure_tools_exist() -> str | None:
    missing = [t for t in ("freshclam", "sigtool") if shutil.which(t) is None]
    if missing:
        return (
            f"ERROR: missing required tools: {', '.join(missing)}\n"
            "Install ClamAV:\n"
            "    sudo apt-get install clamav clamav-freshclam   # Debian/Ubuntu\n"
            "    brew install clamav                            # macOS"
        )
    return None


def fetch_and_extract_ndb(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        subprocess.run(
            ["freshclam", "--datadir", str(tmp_path), "--quiet"],
            check=True,
        )
        main_cvd = tmp_path / "main.cvd"
        if not main_cvd.is_file():
            raise FileNotFoundError(f"freshclam did not produce {main_cvd}")
        subprocess.run(
            ["sigtool", "-u", str(main_cvd)],
            check=True,
            cwd=tmp_path,
        )
        extracted = tmp_path / "main.ndb"
        if not extracted.is_file():
            raise FileNotFoundError(f"sigtool did not produce {extracted}")
        shutil.copy2(extracted, out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch ClamAV main.ndb")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    err = _ensure_tools_exist()
    if err:
        print(err, file=sys.stderr)
        return 1

    result = fetch_and_extract_ndb(args.output)
    size = os.path.getsize(result)
    print(f"Extracted {size:,} bytes to {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
