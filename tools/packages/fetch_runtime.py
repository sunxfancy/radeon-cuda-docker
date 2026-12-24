# SPDX-License-Identifier: MPL-2.0
"""Download the pinned ZLUDA and ROCm archives for the WSL2 runtime volume.

tests/integration/setup/setup-runtime.ps1 runs this and then unpacks the
archives into a Docker volume. Run it directly to download in advance or to
check an existing cache. Nothing is installed on the host.

With Python 3.11+ and curl, from any directory on Windows or Linux:
    python tools/packages/fetch_runtime.py
    python tools/packages/fetch_runtime.py --offline
    python tools/packages/fetch_runtime.py --cache D:/rcd-cache

The setup script always reads the default cache, .local/runtime-721. URLs,
sizes and SHA-256 values are in runtime.lock.json. Valid files are kept and
damaged ones are downloaded again. An interrupted file starts over.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import tempfile

# Files are downloaded in ranges of this size, four at a time.
CHUNK = 4 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[2]


def verified(path, item):
    """Return whether the file exists with the pinned size and SHA-256."""
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == item["sha256"]


def fetch(item, cache, offline):
    """Make sure one archive from the lock file is in the cache."""
    name = item["file"]
    # A lock file entry must not write outside the cache directory.
    if Path(name).name != name or name in ("", "..", "."):
        raise ValueError("Invalid package name")
    target = cache/name
    if verified(target, item):
        return
    if offline:
        raise FileNotFoundError(f"Missing or invalid archive {target}")
    print(f"Fetching {name}", flush=True)
    size = item["size"]
    cmd = ["curl.exe" if os.name == "nt" else "curl", "-q", "-fsSL",
           "--proto", "=https", "--proto-redir", "=https", "--retry", "2",
           "--connect-timeout", "15", "--max-time", "120"]

    def read_range(start):
        end = min(size, start + CHUNK) - 1
        block = subprocess.check_output(cmd + ["--range", f"{start}-{end}", item["url"]])
        if len(block) != end-start+1:
            raise ValueError(f"Unexpected response length for {name} at {start}")
        return block

    with tempfile.TemporaryDirectory(dir=cache) as directory:
        partial = Path(directory)/name
        with ThreadPoolExecutor(max_workers=4) as pool, partial.open("wb") as f:
            for block in pool.map(read_range, range(0, size, CHUNK)):
                f.write(block)
        if not verified(partial, item):
            raise ValueError(f"Checksum failed for {name}")
        partial.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true",
                        help="only verify the cache and fail if a file is missing or damaged")
    parser.add_argument("--cache", type=Path, default=ROOT/".local/runtime-721",
                        help="download directory (default: .local/runtime-721)")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    for package in json.loads(Path(__file__).with_name("runtime.lock.json").read_text()):
        fetch(package, args.cache, args.offline)
