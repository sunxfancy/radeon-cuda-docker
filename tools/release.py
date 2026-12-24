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
for cpu in ("x86_64", "arm64"):
    name = f"radeon-cuda-docker-{version}-{cpu}.zip"
    sha = hashlib.sha256((dist/name).read_bytes()).hexdigest()
    if f"{sha}  {name}" not in lines:
        sys.exit(f"Missing or invalid checksum for {name}")
    digests[cpu] = sha
for script in ("sh", "ps1"):
    entry = f"install-radeon-cuda.{script}"
    template = (Path("installer")/(entry+".in")).read_text().replace("@VERSION@",version)
    for cpu, sha in digests.items():
        template = template.replace(f"@SHA256_{cpu}@",sha)
    data = template.encode()
    (dist/entry).write_bytes(data)
    lines.append(f"{hashlib.sha256(data).hexdigest()}  {entry}")
(dist/"SHA256SUMS").write_text("\n".join(lines)+"\n", newline="\n")
