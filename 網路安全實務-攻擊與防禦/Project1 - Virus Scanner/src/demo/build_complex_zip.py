#!/usr/bin/env python3
"""Generate demo/eicar-complex.zip — the multi-tier demo fixture.

Layout produced (paths as the scanner / UI will display them):

    eicar-complex.zip
    ├── 00-readme.txt                            CLEAN
    ├── 10-known-bad/eicar.txt                   HIGH      (sig + YARA)
    ├── 20-nested/outer.zip
    │   ├── deeper.zip
    │   │   └── eicar-buried.txt                 HIGH      (sig + YARA, 2 layers deep)
    │   └── locked.zip                           SUSPICIOUS (password-locked → entropy)
    └── 30-encrypted/payload.aes                 SUSPICIOUS (high-entropy bytes → entropy)

Run:
    python3 demo/build_complex_zip.py

Notes:
  - The locked nested zip uses ZipCrypto via the `zip` CLI (-P infected).
    That is enough to make our nested unpacker fail to decrypt; the file
    then reaches the scanner as opaque bytes and the entropy detector fires.
  - payload.aes is a deterministic SHA-256-derived byte stream — to the
    entropy detector this is indistinguishable from real AES ciphertext.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "eicar-complex.zip"

# The canonical EICAR antivirus test string (68 bytes).
EICAR = (
    b"X5O!P%@AP[4\\PZX54(P^)7CC)7}"
    b"$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
)

README = b"""\
Sentinel Scanner demo fixture (eicar-complex.zip)
==================================================
This archive exercises every tier the scanner can assign at practical demo
sizes. The SKIPPED tier needs a >256 MB file and is intentionally omitted.

  00-readme.txt                    CLEAN       this file, no detector fires
  10-known-bad/eicar.txt           HIGH        SignatureDB MD5 IDENTITY (ClamAV
                                                Eicar-Test-Signature) + YARA hit
  20-nested/outer.zip                          nested archive (auto-unpacked)
    deeper.zip                                 nested 2 layers deep (auto-unpacked)
      eicar-buried.txt             HIGH        same EICAR signal, fully buried
    locked.zip                     SUSPICIOUS  password 'infected'; the nested
                                                unpacker cannot decrypt -> scanner
                                                reads ciphertext -> entropy fires
  30-encrypted/payload.aes         SUSPICIOUS  32 KB of high-entropy bytes; no
                                                signature can ever match,
                                                entropy detector catches it
"""

LOCKED_PASSWORD = "infected"
# 8 KB of incompressible random-looking bytes. Deflate can't shrink this, so the
# ZipCrypto-encrypted body in the resulting locked.zip dominates the file size
# and pushes Shannon entropy well above the 7.2 bits/byte detector threshold.
# A short, repetitive payload would compress to ~30 bytes and the structural
# ZIP header would drag the whole-file entropy below threshold.


def deterministic_random(n: int, seed: bytes) -> bytes:
    """SHA-256 stream cipher — indistinguishable from random for entropy."""
    out = bytearray()
    ctr = 0
    while len(out) < n:
        out.extend(hashlib.sha256(seed + ctr.to_bytes(8, "big")).digest())
        ctr += 1
    return bytes(out[:n])


def write_plain_zip(path: Path, members: dict[str, bytes]) -> None:
    """Write a deflate-compressed zip with a fixed timestamp on each entry."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zi = zipfile.ZipInfo(name)
            zi.date_time = (1980, 1, 1, 0, 0, 0)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)


def write_locked_zip(out_path: Path, payload_name: str, payload: bytes) -> None:
    if not shutil.which("zip"):
        sys.exit("error: the `zip` CLI is required for the password-locked fixture")
    with tempfile.TemporaryDirectory() as tmp:
        payload_file = Path(tmp) / payload_name
        payload_file.write_bytes(payload)
        # -q quiet, -P password, -j junk-paths (don't store /tmp/... in the zip)
        if out_path.exists():
            out_path.unlink()
        subprocess.run(
            ["zip", "-q", "-P", LOCKED_PASSWORD, "-j",
             str(out_path), str(payload_file)],
            check=True,
        )


def main() -> int:
    with tempfile.TemporaryDirectory() as stage_str:
        stage = Path(stage_str)

        # 00-readme.txt
        (stage / "00-readme.txt").write_bytes(README)

        # 10-known-bad/eicar.txt
        (stage / "10-known-bad").mkdir()
        (stage / "10-known-bad" / "eicar.txt").write_bytes(EICAR)

        # 20-nested/outer.zip = { deeper.zip = {eicar-buried.txt}, locked.zip }
        nested_dir = stage / "20-nested"
        nested_dir.mkdir()

        with tempfile.TemporaryDirectory() as tmp_inner:
            tmp_inner_p = Path(tmp_inner)

            deeper_path = tmp_inner_p / "deeper.zip"
            write_plain_zip(deeper_path, {"eicar-buried.txt": EICAR})

            locked_path = tmp_inner_p / "locked.zip"
            locked_payload = deterministic_random(
                8 * 1024, seed=b"sentinel-demo-locked-payload-v1"
            )
            write_locked_zip(locked_path, "secret.bin", locked_payload)

            write_plain_zip(nested_dir / "outer.zip", {
                "deeper.zip": deeper_path.read_bytes(),
                "locked.zip": locked_path.read_bytes(),
            })

        # 30-encrypted/payload.aes
        enc_dir = stage / "30-encrypted"
        enc_dir.mkdir()
        (enc_dir / "payload.aes").write_bytes(
            deterministic_random(32 * 1024, seed=b"sentinel-demo-aes-payload-v1")
        )

        # Assemble the outer fixture zip from the staging dir, deterministic
        # entry order and timestamps.
        if OUT.exists():
            OUT.unlink()
        members: list[tuple[str, bytes]] = []
        for root, _, files in os.walk(stage):
            root_p = Path(root)
            for fname in files:
                src = root_p / fname
                arc = src.relative_to(stage).as_posix()
                members.append((arc, src.read_bytes()))
        members.sort(key=lambda kv: kv[0])

        with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
            for arc, data in members:
                zi = zipfile.ZipInfo(arc)
                zi.date_time = (1980, 1, 1, 0, 0, 0)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, data)

    size = OUT.stat().st_size
    print(f"wrote {OUT}  ({size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
