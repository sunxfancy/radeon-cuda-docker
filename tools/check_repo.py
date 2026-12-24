# SPDX-License-Identifier: MPL-2.0
"""Catch common repository mistakes before a commit. CI runs the same check.

With Git and Python 3.11+, from any directory on Windows, Linux or macOS:
    python tools/check_repo.py

Checks tracked files and new files that Git does not ignore:
    - names that differ only in case, which collide on Windows
    - missing files, build output and files of 2 MB or more
    - Markdown links to local files that do not exist (anchors are not checked)
    - a missing SPDX license line in source files, and Python syntax errors
    - scripts named in tests/integration launchers that do not exist
    - missing license files and invalid entries in runtime.lock.json

vendor/ and most of lift/src/ skip the link, license and syntax checks.
All problems are printed together and the exit status is nonzero. Nothing
is modified. No GPU, Docker or network access is needed.
"""
import argparse
import json
from pathlib import Path
import re
import posixpath
import subprocess
from urllib.parse import urlsplit

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
ROOT = Path(__file__).resolve().parents[1]
files = subprocess.check_output(
    ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
    cwd=ROOT,
).decode().strip("\0").split("\0")
paths = set(files)
problems = []


def check(ok, message):
    """Record a problem and continue, so one run reports everything."""
    if not ok:
        problems.append(message)


def check_links(path, text):
    """Check that relative Markdown links point to files known to Git."""
    for href in re.findall(r"\]\(([^)\s]+)\)", text):
        url = urlsplit(href)
        if url.scheme or not url.path:
            continue
        target = (path.parent / url.path).resolve()
        check(target.is_relative_to(ROOT) and target.relative_to(ROOT).as_posix() in paths,
              f"{path.name}: missing local target {href}")


check(len(paths) == len({p.casefold() for p in paths}), "Case collision on Windows")
for name in paths:
    path = ROOT / name
    if name == "vendor/ZLUDA":
        revision = subprocess.check_output(["git", "rev-parse", ":vendor/ZLUDA"], cwd=ROOT, text=True).strip()
        routes = json.loads((ROOT/"hook/tools/zluda_routes.json").read_text())
        check(revision == routes["revision"], "ZLUDA submodule and route snapshot differ")
        continue
    check(path.is_file(), f"Missing {name}")
    if not path.is_file():
        continue
    check(not name.startswith((".local/", "lift/target/")), f"Build output: {name}")
    check(path.stat().st_size < 2_000_000, f"Large file: {name}")
    if name.startswith(("vendor/", "lift/src/")) and name != "lift/src/main.rs":
        continue
    if path.suffix == ".md":
        check_links(path, path.read_text(encoding="utf-8"))
    if path.suffix in {".py", ".cpp", ".cu", ".c", ".h", ".inc", ".ps1", ".rs", ".sh", ".ptx"}:
        text = path.read_text(encoding="utf-8")
        check("SPDX-License-Identifier: MPL-2.0" in text[:256], f"Missing SPDX: {name}")
        if path.suffix == ".py":
            compile(text, name, "exec")

# Check literal paths used by the launchers before a missing bind source
# can be silently created as a directory by Docker.
for name in sorted(paths):
    if not name.startswith("tests/integration/") or not name.endswith((".ps1", ".sh")):
        continue
    text = (ROOT / name).read_text(encoding="utf-8")
    text = text.replace("${workloads}/", "tests/integration/").replace("${cudaTests}/", "tests/integration/cuda/")
    folder = Path(name).parent.as_posix() + "/"
    text = text.replace("$PSScriptRoot/", folder).replace("${PSScriptRoot}/", folder)
    text = text.replace("${PWD}/", "").replace("$root/", "")
    for ref in re.findall(r"(?<![\w./-])(?:wsl|tools|tests|lift/tools|hook/tools)/[\w./-]+\.(?:ps1|py|sh|cpp|cu|c)\b", text):
        check(posixpath.normpath(ref) in paths, f"{name}: missing launcher input {ref}")

for name in ("LICENSE", "lift/LICENSE-MIT", "lift/LICENSE-APACHE", "vendor/nbassembler/LICENSE"):
    check(name in paths, f"Missing license: {name}")
check((ROOT/"LICENSE").read_text().startswith("Mozilla Public License Version 2.0"), "Root license")
packages = json.loads((ROOT/"tools/packages/runtime.lock.json").read_text())
check(len({p["file"] for p in packages}) == len(packages), "Duplicate archive")
for item in packages:
    check(urlsplit(item["url"]).scheme == "https" and item["size"] > 0
          and re.fullmatch("[0-9a-f]{64}", item["sha256"]), f"Invalid pin: {item['file']}")
if problems:
    raise SystemExit("\n".join(sorted(problems)))
print(f"Repository checks passed for {len(paths)} files")
