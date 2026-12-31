# SPDX-License-Identifier: MPL-2.0
"""Install a per-user launcher, keeping the immutable core for Docker cache recovery."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rcd_components as rcd


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(root, home, system):
    core = root / "core"
    if not core.exists():
        core = root / ".local/components"
    if not core.exists():
        payload = (
            "payload"
            if (root / "package.json").is_file()
            else "build/rcd/x86_64/release/payload"
        )
        if not (root / payload / "hook").is_dir():
            raise FileNotFoundError("Build the release payload first")
        prefix = (
            ["wsl.exe", "-d", "Ubuntu", "-e", "python3"]
            if system == "wsl2"
            else [sys.executable]
        )
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            output = Path(tmp) / "core"
            subprocess.run(
                [
                    *prefix,
                    "installer/prepare.py",
                    system,
                    "--core-from-build",
                    payload,
                    "--output",
                    output.relative_to(root).as_posix(),
                ],
                cwd=root,
                check=True,
            )
            return install_core(root, home, system, output)
    return install_core(root, home, system, core)


def install_core(root, home, system, core):
    if (core / "platform").read_text().strip() != system:
        raise ValueError(f"Expected a {system} core package")
    home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        stage = Path(tmp)
        for name in ("archives.py", "components.lock.json", "runtime.lock.json"):
            (stage / "packages").mkdir(exist_ok=True)
            shutil.copyfile(root / "tools/packages" / name, stage / "packages" / name)
        (stage / "packages/__init__.py").touch()
        shutil.copyfile(root / "tools/rcd_components.py", stage / "run.py")
        lock = digest(stage / "packages/components.lock.json")
        images = {}
        sources = {}
        for group in ("blas", "dnn"):
            images[group] = f"rcd-local/{group}:{lock}"
            sources[group] = "locked"
        for group in sorted(rcd.CORE):
            archive = core / (group + ".tar")
            tag = digest(archive)
            images[group] = f"rcd-local/{group}:{tag}"
            target = home / (tag + ".tar")
            if not target.exists() or digest(target) != tag:
                shutil.copyfile(archive, stage / target.name)
                (stage / target.name).replace(target)
            sources[group] = str(target.resolve())
        config = {
            "images": images,
            "sources": sources,
            "helper": "ubuntu:24.04",
            "pull_helper": True,
        }
        for group in sorted(rcd.CORE):
            rcd.ensure(config, group)
        (stage / "components.json").write_text(json.dumps(config, indent=2))
        # Publish the manifest last, after both imports have succeeded.
        (home / "packages").mkdir(exist_ok=True)
        for file in (stage / "packages").iterdir():
            file.replace(home / "packages" / file.name)
        for name in ("run.py", "components.json"):
            (stage / name).replace(home / name)
    print(f'Installed. Run python "{home / "run.py"}" IMAGE /absolute/ELF [args...]')


if __name__ == "__main__":
    if sys.version_info < (3, 11):  # noqa: UP036
        sys.exit("Python 3.11+ required")
    try:
        install(ROOT, rcd.install_dir(), "wsl2" if os.name == "nt" else "linux")
    except FileNotFoundError as exc:
        sys.exit(
            f"{exc}. Use the core ZIP or prepare .local/components first (docs/components.md)."
        )
