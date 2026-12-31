# SPDX-License-Identifier: MPL-2.0
"""Publish content-keyed scratch images and return a digest-pinned release manifest."""

import ast
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .packages.archives import acquire, sha
else:
    from packages.archives import acquire, sha

CACHE = Path("build/pack-cache")
PAYLOAD = Path("build/rcd/x86_64/release/payload")
ROCM = "7.2.1"
RECIPE = "scratch-amd64-v1"


def fingerprint(group, inputs):
    data = json.dumps([RECIPE, group, inputs], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def remote_digest(ref):
    result = subprocess.run(
        ["docker", "buildx", "imagetools", "inspect", ref],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        if (
            "not found" in result.stderr.lower()
            or "manifest unknown" in result.stderr.lower()
        ):
            return None
        raise RuntimeError(result.stderr)
    match = re.search(
        r"^Digest:\s+(sha256:[a-f0-9]{64})\s*$", result.stdout, re.MULTILINE
    )
    if not match:
        raise ValueError(f"Missing registry digest for {ref}")
    return match[1]


def publish(repository, tag, make_layers):
    ref = f"{repository}:{tag}"
    digest = remote_digest(ref)
    if digest:
        print("Reuse", ref, flush=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            context = Path(tmp)
            layers = make_layers(context)
            recipe = ["FROM scratch"]
            if os.getenv("GITHUB_REPOSITORY"):
                recipe.append(
                    "LABEL org.opencontainers.image.source=https://github.com/"
                    + os.environ["GITHUB_REPOSITORY"]
                )
            recipe.extend(f"ADD {layer.name} /" for layer in layers)
            (context / "Dockerfile").write_text("\n".join(recipe) + "\n")
            subprocess.run(
                [
                    "docker",
                    "build",
                    "--network=none",
                    "--platform=linux/amd64",
                    "--provenance=false",
                    "-t",
                    ref,
                    ".",
                ],
                cwd=context,
                check=True,
            )
            output = subprocess.check_output(["docker", "push", ref], text=True)
            digest = remote_digest(ref)
            if not digest or f"digest: {digest}" not in output:
                raise RuntimeError(f"Push digest mismatch for {ref}")
    pinned = f"{repository}@{digest}"
    if repository.startswith("ghcr.io/"):
        # GHCR packages may be private on the first push. Never cut a public
        # release pointing at images that require the maintainer's credentials.
        with tempfile.TemporaryDirectory() as empty:
            subprocess.run(
                ["docker", "--config", empty, "manifest", "inspect", pinned],
                stdout=subprocess.DEVNULL,
                check=True,
            )
    return pinned


def layer(root, dest):
    subprocess.run(
        [
            "tar",
            "--sort=name",
            "--mtime=@0",
            "--owner=0",
            "--group=0",
            "--numeric-owner",
            "-cf",
            dest,
            "-C",
            root,
            ".",
        ],
        check=True,
    )
    return dest


def optional_layers(group, context):
    files = acquire(CACHE, {group})
    layers = []
    for name, archive in sorted(files.items()):
        if not name.endswith(".deb"):
            raise ValueError(name)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["dpkg-deb", "-x", archive, root], check=True)
            lib = root / f"opt/rocm-{ROCM}/lib"
            for soname in ("librocblas.so.5", "libhipblaslt.so.1"):
                link = lib / soname.rsplit(".", 1)[0]
                if (
                    (lib / soname).is_file()
                    and not link.exists()
                    and not link.is_symlink()
                ):
                    link.symlink_to(soname)
            layers.append(layer(root, context / (name + ".tar")))
    if not layers:
        raise ValueError(f"Empty group {group}")
    return layers


def optional_id(group, inputs):
    # Changes to the publisher, CLI, comments or formatting do not change the
    # contents of an optional image. RECIPE versions the Docker build settings.
    recipe = [
        ast.dump(ast.parse(inspect.getsource(fn))) for fn in (layer, optional_layers)
    ]
    return fingerprint(group, [ROCM, inputs, recipe])


def copy_layers(context, files):
    return [Path(shutil.copyfile(f, context / f.name)) for f in files]


def build_manifest(version, repository):
    records = json.loads(Path("tools/packages/components.lock.json").read_text())
    images = {}
    manifest = {
        "schema": 1,
        "version": version,
        "architecture": "linux/amd64",
        "components": images,
        "lock_sha256": sha(Path("tools/packages/components.lock.json")),
        "runtime_lock_sha256": sha(Path("tools/packages/runtime.lock.json")),
    }
    for system in ("linux", "wsl2"):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            core = base / "core"
            subprocess.run(
                [
                    sys.executable,
                    "installer/prepare.py",
                    system,
                    "--core-from-build",
                    PAYLOAD,
                    "--output",
                    core,
                ],
                check=True,
            )
            for group in ("hook", "rcd"):
                if group == "hook" and system == "wsl2":
                    continue
                # Preserve separate layers for stable vendor binaries and changing project files.
                root = base / group
                root.mkdir()
                subprocess.run(
                    ["tar", "-xf", core / (group + ".tar"), "-C", root], check=True
                )
                vendor = base / "vendor" / group
                vendor.mkdir(parents=True)
                names = (
                    ["zluda"]
                    if group == "rcd"
                    else ["bin/ptxas", "bin/cuobjdump", "bin/nvdisasm"]
                )
                for name in names:
                    (vendor / name).parent.mkdir(exist_ok=True)
                    (root / name).rename(vendor / name)
                layers = [
                    layer(vendor, base / "vendor.tar"),
                    layer(root, base / "runtime.tar"),
                ]
                key = group if group == "hook" else f"rcd-{system}"
                ident = fingerprint(key, [sha(f) for f in layers])
                image = publish(
                    repository,
                    f"{key}-{ident}",
                    lambda ctx, layers=layers: copy_layers(ctx, layers),
                )
                images[key] = {
                    "image": image,
                    "id": ident,
                    "version": version if group == "hook" else ROCM,
                    "depends": [],
                }
    for group in ("blas", "dnn"):
        inputs = [r for r in records if r["group"] == group]
        ident = optional_id(group, inputs)
        image = publish(
            repository, f"{group}-{ident}", lambda ctx, g=group: optional_layers(g, ctx)
        )
        images[group] = {
            "image": image,
            "id": ident,
            "version": ROCM,
            "depends": ["blas"] if group == "dnn" else [],
            "archives": inputs,
        }
    return manifest
