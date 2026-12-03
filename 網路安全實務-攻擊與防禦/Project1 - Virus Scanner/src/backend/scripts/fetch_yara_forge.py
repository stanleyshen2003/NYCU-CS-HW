"""
Download the latest YARA-Forge "core" ruleset and extract it.

YARA-Forge publishes weekly Core releases on GitHub. We fetch the latest
release asset via the GitHub Releases API, extract the .yar file(s),
and place them under data/raw/yara-forge/.

Usage:
    uv run python -m scripts.fetch_yara_forge --output backend/data/raw/yara-forge

Safety: YARA-Forge Core is a curated PUBLIC ruleset (signatures only,
no malware samples).
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import requests

GITHUB_API = "https://api.github.com/repos/YARAHQ/yara-forge/releases/latest"


def find_core_asset_url(release_json: dict) -> str:
    for asset in release_json.get("assets", []):
        name = asset.get("name", "").lower()
        if "core" in name and (name.endswith(".zip") or name.endswith(".tar.gz")):
            return asset["browser_download_url"]
    raise RuntimeError(
        "Could not find a Core asset in the latest YARA-Forge release. "
        f"Assets seen: {[a.get('name') for a in release_json.get('assets', [])]}"
    )


def fetch_and_extract(out_dir: Path) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching latest YARA-Forge release info from {GITHUB_API} ...")
    resp = requests.get(GITHUB_API, timeout=30)
    resp.raise_for_status()
    asset_url = find_core_asset_url(resp.json())
    print(f"Downloading {asset_url} ...")
    asset_resp = requests.get(asset_url, timeout=300)
    asset_resp.raise_for_status()

    yar_count = 0
    if asset_url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(asset_resp.content)) as zf:
            for member in zf.namelist():
                if member.lower().endswith((".yar", ".yara")):
                    out_path = out_dir / Path(member).name
                    with zf.open(member) as src, open(out_path, "wb") as dst:
                        dst.write(src.read())
                    yar_count += 1
    else:
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(asset_resp.content), mode="r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.lower().endswith((".yar", ".yara")):
                    out_path = out_dir / Path(member.name).name
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        out_path.write_bytes(extracted.read())
                        yar_count += 1
    return yar_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch YARA-Forge Core rules")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        count = fetch_and_extract(args.output)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Extracted {count} .yar files to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
