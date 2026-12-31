# SPDX-License-Identifier: MPL-2.0
"""Select an installed release without mixing launcher and lock versions."""

import json
import os
import re
import runpy
import sys
import tempfile
from pathlib import Path


def select(home, args):
    current = home / "components.json"
    active = json.loads(current.read_text())["version"]
    releases = home / "releases"
    if args == ["--list-versions"]:
        for path in sorted(releases.glob("*/components.json")):
            print("*" if path.parent.name == active else " ", path.parent.name)
        return None
    switch = args[:1] == ["--use-version"]
    if switch and len(args) != 2:
        sys.exit("Usage: --use-version X.Y.Z")
    version = args[1] if switch else os.environ.get("RCD_VERSION") or active
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        sys.exit("Expected version X.Y.Z")
    release = releases / version
    if not (release / "run.py").is_file():
        sys.exit(f"Release {version} is not installed")
    if switch:
        with tempfile.NamedTemporaryFile(dir=home, delete=False) as f:
            f.write((release / "components.json").read_bytes())
        os.replace(f.name, current)
        print("Selected", version)
        return None
    return release


if __name__ == "__main__":
    target = select(Path(__file__).resolve().parent, sys.argv[1:])
    if target:
        os.environ["RCD_HOME"] = str(target)
        sys.path.insert(0, str(target))
        runpy.run_path(str(target / "run.py"), run_name="__main__")
