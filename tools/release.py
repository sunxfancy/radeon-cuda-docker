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
if len(lines) != 4:
    sys.exit("Run the four-package build before preparing a release")
for system, ext, script in [("linux", "tar.gz", "sh"), ("wsl2", "zip", "ps1")]:
    name = f"radeon-cuda-docker-{version}-{system}-x86_64-online.{ext}"
    sha = hashlib.sha256((dist/name).read_bytes()).hexdigest()
    if f"{sha}  {name}" not in lines:
        sys.exit(f"Missing or invalid checksum for {name}")
    entry = f"install-radeon-cuda.{script}"
    template = (Path("installer")/(entry+".in")).read_text()
    data = template.replace("@VERSION@", version).replace("@SHA256@", sha).encode()
    (dist/entry).write_bytes(data)
    lines.append(f"{hashlib.sha256(data).hexdigest()}  {entry}")
(dist/"SHA256SUMS").write_text("\n".join(lines)+"\n", newline="\n")
