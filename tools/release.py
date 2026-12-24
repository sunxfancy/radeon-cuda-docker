# SPDX-License-Identifier: MPL-2.0
"""Bind both release installers to the exact archives built in this run."""
import hashlib
from pathlib import Path
import re
import sys
import tomllib

dist = Path("dist")
version = tomllib.loads(Path("runtime/Cargo.toml").read_text())["package"]["version"]
if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
    sys.exit("Expected a stable X.Y.Z version")
if len(sys.argv) > 1 and sys.argv[1] != "v" + version:
    sys.exit("Release tag must match runtime/Cargo.toml")
lines = (dist/"SHA256SUMS").read_text().splitlines()
if len(lines) != 2:
    sys.exit("Build both standard ZIPs first")
digests = {}
part_counts = {}
# GitHub release assets must each fit below 2 GiB.
part_size = 1536 * 1024**2
publish = dist/'publish'
publish.mkdir(exist_ok=False)
for cpu in ("x86_64", "arm64"):
    name = f"radeon-cuda-docker-{version}-{cpu}.zip"
    path = dist/name
    with path.open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    count = (path.stat().st_size + part_size - 1) // part_size
    part_counts[cpu] = count
    if count == 1:
        (publish/name).hardlink_to(path)
    else:
        with path.open('rb') as src:
            for i in range(count):
                with (publish/f'{name}.part{i+1:03}').open('wb') as out:
                    remaining = part_size
                    while remaining and (chunk := src.read(min(remaining, 1024**2))):
                        out.write(chunk)
                        remaining -= len(chunk)
    if f"{sha}  {name}" not in lines:
        sys.exit(f"Missing or invalid checksum for {name}")
    digests[cpu] = sha
for script in ("sh", "ps1"):
    entry = f"install-radeon-cuda.{script}"
    template = (Path("installer")/(entry+".in")).read_text().replace("@VERSION@",version)
    for cpu, sha in digests.items():
        template = template.replace(f"@SHA256_{cpu}@",sha)
        template = template.replace(f"@PARTS_{cpu}@", str(part_counts[cpu]))
    data = template.encode()
    (dist/entry).write_bytes(data)
    (publish/entry).write_bytes(data)
    lines.append(f"{hashlib.sha256(data).hexdigest()}  {entry}")
(dist/"SHA256SUMS").write_text("\n".join(lines)+"\n", newline="\n")

with (publish/'SHA256SUMS').open('w', newline='\n') as sums:
    for asset in sorted(publish.iterdir()):
        if asset.name != 'SHA256SUMS':
            with asset.open('rb') as f:
                sums.write(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {asset.name}\n")
