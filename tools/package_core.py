# SPDX-License-Identifier: MPL-2.0
"""Build a platform-specific core ZIP alongside the complete runtime."""

import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def pack_core(dist, version, system, core=None, manifest=None):
    name = f"radeon-cuda-docker-{version}-x86_64-{system}-core"
    out = dist / (name + ".zip")
    with tempfile.TemporaryDirectory() as tmp:
        if core is None and manifest is None:
            core = Path(tmp) / "core"
            subprocess.run(
                [
                    sys.executable,
                    "installer/prepare.py",
                    system,
                    "--core-from-build",
                    "build/rcd/x86_64/release/payload",
                    "--output",
                    core,
                ],
                check=True,
            )
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            for entry in (
                "LICENSE",
                "THIRD_PARTY.md",
                "lift/LICENSE-APACHE",
                "lift/LICENSE-MIT",
                "installer/install-radeon-cuda.sh",
                "installer/install-radeon-cuda.ps1",
                "installer/install_components.py",
                "installer/dispatch.py",
                "tools/rcd_components.py",
                "tools/packages/archives.py",
                "tools/packages/components.lock.json",
                "tools/packages/runtime.lock.json",
                "docs/components.md",
                "docs/components.cn.md",
            ):
                z.write(entry, name + "/" + entry)
            z.writestr(name + "/core/platform", system)
            if manifest is not None:
                z.write(manifest, name + "/core/manifest.json")
            else:
                for group in ("rcd", "hook"):
                    z.write(core / (group + ".tar"), f"{name}/core/{group}.tar")
    with out.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
