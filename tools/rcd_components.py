# SPDX-License-Identifier: MPL-2.0
"""Run an x86-64 CUDA executable with on-demand Docker component images."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

CORE = {"rcd", "hook"}
LIBS = {
    "blas": {"libcublas", "libcublasLt", "librocblas", "libhipblaslt"},
    "dnn": {"libcudnn", "libMIOpen"},
    "math": {"libcufft", "libhipfft", "librocfft"},
    "aot": {"libaotriton_v2", "flash"},
}
LOADER = "/rcd/noble/ld-linux-x86-64.so.2"
ROCM = "opt/rocm-7.2.1/lib"


def install_dir():
    return Path(
        os.environ.get("RCD_HOME") or Path.home() / ".local/share/radeon-cuda"
    ).resolve()


def needs(names):
    found = set()
    for name in names:
        match = re.fullmatch(r"([\w+-]+)\.so(?:\.\d+)*", name.rsplit("/", 1)[-1])
        if match:
            found.update(g for g, libs in LIBS.items() if match[1] in libs)
    return found


def closure(groups):
    if groups - CORE - LIBS.keys():
        raise ValueError("Unknown component")
    # MIOpen links rocBLAS and hipBLASLt on ROCm 7.2.1.
    return CORE | groups | ({"blas"} if "dnn" in groups else set())


def log(*items):
    print("[rcd]", *items, file=sys.stderr, flush=True)


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def inspect(ref):
    if not ref or ref.startswith("-") or "," in ref:
        raise ValueError("Invalid reference")
    p = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", ref],
        check=False,
        capture_output=True,
        text=True,
    )
    if not p.returncode:
        return p.stdout.strip()
    if "No such image" in p.stderr or "No such object" in p.stderr:
        return None
    raise RuntimeError(p.stderr.strip())


def import_layer(helper, source, tag):
    if source.startswith("volume:"):
        name = source.removeprefix("volume:")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
            raise ValueError("Invalid volume")
        docker("volume", "inspect", name)
        mount = f"type=volume,src={name},dst=/component,readonly,volume-nocopy"
    else:
        path = Path(source).resolve(strict=True)
        if not path.is_dir() or "," in str(path):
            raise ValueError("Expected prepared directory")
        mount = f"type=bind,src={path},dst=/component,readonly"
    import_stream(
        [
            "docker",
            "run",
            "--rm",
            "--platform=linux/amd64",
            "--network=none",
            "--pull=never",
            "--read-only",
            "--mount",
            mount,
            "--entrypoint",
            "tar",
            helper,
            "-C",
            "/component",
            "-cf",
            "-",
            ".",
        ],
        tag,
    )


def import_stream(cmd, tag):
    # Tag only after both the trusted exporter and docker import finish.
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as producer:
        try:
            image = subprocess.check_output(
                ["docker", "import", "--platform", "linux/amd64", "-"],
                stdin=producer.stdout,
                text=True,
            ).strip()
        finally:
            producer.stdout.close()
        if producer.wait():
            raise RuntimeError("Export failed")
    docker("image", "tag", image, tag)


def locked_layer(helper, group, tag, *, pull_helper=False):
    """Build only the requested optional group from existing SHA-256 locks."""
    if group not in ("blas", "dnn"):
        raise ValueError("locked sources support only blas and dnn")
    # A cached multi-arch tag can contain only the ARM64 variant. Verify the
    # actual AMD64 tools before downloading gigabytes of temporary archives.
    with provision_lock(helper):
        docker(
            "run",
            "--rm",
            "--platform=linux/amd64",
            "--pull=missing" if pull_helper else "--pull=never",
            "--network=none",
            "--read-only",
            "--entrypoint",
            "sh",
            helper,
            "-c",
            "command -v dpkg-deb && command -v tar",
        )
    if __package__:
        from .packages.archives import acquire
    else:
        from packages.archives import acquire
    # No archive cache is retained after import. The Docker image is the cache.
    with tempfile.TemporaryDirectory() as tmp:
        files = acquire(Path(tmp), {group})
        if not files or not all(n.endswith(".deb") for n in files):
            raise ValueError("Expected a nonempty set of locked .deb files")
        script = """
set -eu
mkdir /out
for archive in /archives/*.deb; do dpkg-deb -x "$archive" /out; done
cd /out/opt/rocm-7.2.1/lib
if [ "$1" = blas ]; then
    test -f librocblas.so.5
    test -f libhipblaslt.so.1
    test -e librocblas.so || ln -s librocblas.so.5 librocblas.so
    test -e libhipblaslt.so || ln -s libhipblaslt.so.1 libhipblaslt.so
else
    test -f libMIOpen.so.1
fi
exec tar -C /out -cf - .
"""
        import_stream(
            [
                "docker",
                "run",
                "--rm",
                "--platform=linux/amd64",
                "--pull=never",
                "--network=none",
                "--mount",
                f"type=bind,src={tmp},dst=/archives,readonly",
                "--entrypoint",
                "sh",
                helper,
                "-c",
                script,
                "rcd",
                group,
            ],
            tag,
        )


@contextmanager
def provision_lock(ref):
    """Serialize cold imports of the same image across this user's launchers."""
    root = Path.home() / ".cache" / "radeon-cuda" / "imports"
    root.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(ref.encode()).hexdigest()
    # Closing the file also releases the OS lock after an interrupted download.
    with (root / name).open("a+b") as lock:
        if os.name == "nt":
            import errno
            import msvcrt

            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.25)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def registry_config(manifest, system, packages):
    if (
        manifest["schema"] != 1
        or manifest["architecture"] != "linux/amd64"
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", manifest["version"])
    ):
        raise ValueError("Unsupported component manifest")
    for key, name in (
        ("lock_sha256", "components"),
        ("runtime_lock_sha256", "runtime"),
    ):
        if (
            hashlib.sha256((packages / (name + ".lock.json")).read_bytes()).hexdigest()
            != manifest[key]
        ):
            raise ValueError(f"{name} lock does not match release")
    components = manifest["components"]
    images = {}
    local = {}
    for group in ("hook", "rcd", "blas", "dnn"):
        record = components[f"rcd-{system}" if group == "rcd" else group]
        ref = record["image"]
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9.:/_-]*@sha256:[a-f0-9]{64}", ref)
            or not re.fullmatch(r"[a-f0-9]{64}", record["id"])
            or record["depends"] != (["blas"] if group == "dnn" else [])
        ):
            raise ValueError(f"Invalid digest or dependency list for {group}")
        images[group] = ref
        if group not in CORE:
            local[group] = f"rcd-local/{group}:" + record["id"]
    return {
        "version": manifest["version"],
        "images": images,
        "fallback": local,
        "helper": "ubuntu:24.04",
        "pull_helper": True,
        "sources": {"blas": "locked", "dnn": "locked"},
    }


def ensure(config, group):
    if "fallback" not in config:
        return ensure_one(config, group)
    mode = os.environ.get("RCD_DOWNLOAD_SOURCE", "auto")
    if mode not in ("auto", "amd", "registry"):
        raise ValueError("Expected RCD_DOWNLOAD_SOURCE=auto, amd or registry")
    ref = config["images"][group]
    mirror = os.environ.get("RCD_REGISTRY", "").rstrip("/")
    refs = [ref]
    if mirror:
        if not re.fullmatch(r"[a-z0-9][a-z0-9.:/_-]*", mirror):
            raise ValueError(
                "RCD_REGISTRY must be a Docker repository without a scheme"
            )
        refs.insert(0, mirror + "@" + ref.split("@", 1)[1])
    fallback = config["fallback"].get(group)
    if mode == "amd" and fallback:
        refs.clear()
    if mode == "registry":
        fallback = None
    # Check all local candidates before making any network request.
    for candidate in refs + ([fallback] if fallback else []):
        cached = inspect(candidate)
        if cached:
            log(group, "cached", cached[:19])
            return cached
    for candidate in refs:
        try:
            return ensure_one({**config, "images": {group: candidate}}, group)
        except subprocess.CalledProcessError:
            if candidate == refs[-1] and not fallback:
                raise
            log("Pull failed, trying next source for", group)
    return ensure_one({**config, "images": {group: fallback}}, group)


def ensure_one(config, group):
    ref = config["images"].get(group)
    if not ref:
        raise ValueError(f"No {group} image configured")
    image = inspect(ref)
    if image:
        log(group, "cached", image[:19])
        return image
    with provision_lock(ref):
        # Another process may have completed the import while we waited.
        return inspect(ref) or provision(config, group, ref)


def provision(config, group, ref):
    source = config.get("sources", {}).get(group)
    if re.fullmatch(r"[^,\s]+@sha256:[0-9a-f]{64}", ref):
        log(group, "pull", ref)
        docker("pull", "--platform", "linux/amd64", ref)
    elif source:
        log(group, "import", ref)
        if source.endswith(".tar") and not source.startswith("volume:"):
            archive = Path(source).resolve(strict=True)
            if not archive.is_file():
                raise ValueError("Expected a trusted component tar file")
            docker("import", "--platform", "linux/amd64", str(archive), ref)
        elif source == "locked":
            locked_layer(
                config["helper"],
                group,
                ref,
                pull_helper=config.get("pull_helper", False),
            )
        else:
            import_layer(config["helper"], source, ref)
    else:
        raise ValueError(
            f"Missing {ref}. Configure a local source or pin a registry digest."
        )
    image = inspect(ref)
    if not image:
        raise RuntimeError(f"Missing {ref} after provisioning")
    return image


def command(image, layers, argv, wsl, probe):
    cmd = ["docker", "run", "--rm", "--pull=never", "--network=none"]
    for group, ident in sorted(layers.items()):
        cmd.extend(["--mount", f"type=image,source={ident},target=/{group},readonly"])
    paths = [
        "/rcd/noble",
        "/hook",
        "/rcd/zluda",
        f"/rcd/{ROCM}",
        "/rcd/opt/rocm/lib",
        "/rcd/deps",
    ]
    for g in ("blas", "dnn", "math"):
        if g in layers:
            paths.append(f"/{g}/{ROCM}")
    if "aot" in layers:
        paths.append("/aot/lib")
    if "blas" in layers:
        cmd.extend(
            [
                "-e",
                f"ROCBLAS_TENSILE_LIBPATH=/blas/{ROCM}/rocblas/library",
                "-e",
                f"HIPBLASLT_TENSILE_LIBPATH=/blas/{ROCM}/hipblaslt/library",
            ]
        )
    if wsl:
        paths.append("/usr/lib/wsl/lib")
        cmd.extend(
            [
                "-v",
                "/usr/lib/wsl/lib:/usr/lib/wsl/lib:ro",
                "-e",
                "HSA_ENABLE_DXG_DETECTION=1",
            ]
        )
    if probe:
        cmd.extend(
            ["--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges"]
        )
    else:
        if wsl:
            cmd.extend(["--device", "/dev/dxg"])
        else:
            cmd.extend(["--device", "/dev/kfd", "--device", "/dev/dri"])
        cmd.extend(
            [
                "--tmpfs",
                "/rcdcache",
                "-e",
                "LD_DEBUG=libs",
                "-e",
                "LD_DEBUG_OUTPUT",
                "-e",
                "RCD_STRICT_ERRORS=1",
                "-e",
                "RCD_NOBLE_WORKER=1",
                "-e",
                "RCD_PER_KERNEL=1",
                "-e",
                "RCD_LIFTER=nbas",
                "-e",
                "RCD_CONTEXT_OWNS_MODULES=1",
            ]
        )
    cmd.extend(["--entrypoint", LOADER, image, "--library-path", ":".join(paths)])
    if probe:
        return cmd + ["--list", argv[0]]
    preload = ["/hook/register.so"]
    if os.environ.get("RCD_SOFT_TEXTURE") != "0":
        preload.insert(0, "/hook/texture.so")
    # Torch wheels can resolve bundled NVIDIA libraries through RPATH before
    # the compatibility libraries. Only override them when BLAS is selected.
    if "blas" in layers and Path(argv[0]).name.startswith("python"):
        preload.extend(["/rcd/zluda/libcublasLt.so.12", "/rcd/zluda/libcublas.so.12"])
    return cmd + ["--preload", ":".join(preload), *argv]


def candidates(image, argv):
    """Resolve a direct command using the image's PATH without running its shell."""
    if argv and argv[0].startswith("/"):
        return [argv]
    config = json.loads(
        docker("image", "inspect", "--format", "{{json .Config}}", image)
    )
    if not argv:
        argv = (config.get("Entrypoint") or []) + (config.get("Cmd") or [])
    if not argv or not argv[0]:
        raise ValueError("Supply an ELF command for this image")
    if argv[0].startswith("/"):
        return [argv]
    if "/" in argv[0]:
        raise ValueError("Use an absolute path or an executable name on PATH")
    path = next(
        (v[5:] for v in config.get("Env") or [] if v.startswith("PATH=")),
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    )
    return [
        [folder.rstrip("/") + "/" + argv[0], *argv[1:]]
        for folder in dict.fromkeys(path.split(":"))
        if folder.startswith("/")
    ]


class MissingExecutable(RuntimeError):
    pass


def scan(cmd, selected):
    # glibc --list follows DT_NEEDED without calling the program's main.
    p = subprocess.run(
        cmd, check=False, capture_output=True, text=True, errors="replace"
    )
    if p.returncode and cmd:
        exe = cmd[-1]
        if (
            f"{exe}: error while loading shared libraries: {exe}: cannot open shared object file: No such file or directory"
            in p.stderr
        ):
            raise MissingExecutable(exe)
    names = re.findall(r"^\s*(\S+\.so(?:\.\d+)*)\s+=>", p.stdout, re.MULTILINE)
    names += re.findall(r"shared libraries: (\S+\.so(?:\.\d+)*):", p.stderr)
    found = needs(names)
    if p.returncode and not (found - selected):
        raise RuntimeError(p.stderr.strip() or "Cannot inspect executable")
    return found


TRACE = re.compile(rb"^\s*\d+:\s+find library=(\S+) ")
DEBUG = re.compile(
    rb"^\s*\d+:\s*(?:\(no such file\)|find library=|search (?:path|cache)=|trying file=|calling (?:init|fini):|initialize program:|transferring control:|\r?$)"
)
# LD_DEBUG reports these optional ROCm dlsym probes as fatal even on success.
OPTIONAL = re.compile(
    rb"^\s*\d+:\s+.*: error: symbol lookup error: undefined symbol: (?:pthread_setaffinity_np|rocprofiler_configure) \(fatal\)"
)


def failure_groups(line):
    # A framework can load every CUDA frontend while importing. A specific
    # backend failure is stronger evidence than all of those library searches.
    if b"CUBLAS_STATUS_" in line and b"CUBLAS_STATUS_SUCCESS" not in line:
        return {"blas"}
    if b"CUDNN_STATUS_" in line and b"CUDNN_STATUS_SUCCESS" not in line:
        return {"dnn"}
    missing = re.search(
        rb"([^/\s:]+\.so(?:\.\d+)*): cannot open shared object file", line
    )
    return needs([missing[1].decode(errors="replace")]) if missing else set()


def execute(cmd):
    searches = set()
    initialized = set()
    failures = set()
    env = os.environ.copy()
    env.pop("LD_DEBUG_OUTPUT", None)
    with subprocess.Popen(cmd, stderr=subprocess.PIPE, env=env) as proc:
        for line in proc.stderr:
            match = TRACE.match(line)
            if match:
                searches.add(match[1])
            elif b"calling init: " in line:
                initialized.add(line.strip().rsplit(b"/", 1)[-1])
            if not DEBUG.match(line) and not OPTIONAL.match(line):
                failures.update(failure_groups(line))
                sys.stderr.buffer.write(line)
                sys.stderr.buffer.flush()
        unresolved = needs(
            name.decode(errors="replace") for name in searches - initialized
        )
        return proc.wait(), failures or unresolved


def key(image, argv, manifest, wsl):
    data = json.dumps([3, image, argv, manifest, wsl], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def remember(path, groups, verified, executable):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(
            {
                "groups": sorted(groups - CORE),
                "verified": verified,
                "executable": executable,
            },
            f,
        )
    os.replace(f.name, path)


def launch(opts):
    config = json.loads(opts.manifest.read_text(encoding="utf-8-sig"))
    mounts = opts.volume
    if mounts:
        config["volumes"] = mounts
    image = inspect(opts.image)
    if not image:
        raise ValueError("Pull the application image first")
    choices = candidates(image, opts.command)
    if not choices:
        raise ValueError("Image has no absolute PATH entries")
    argv = choices[0]
    wsl = opts.platform == "wsl2"
    layers = {g: ensure(config, g) for g in sorted(CORE)}
    cache = opts.cache / (key(image, opts.command, [config, layers], wsl) + ".json")
    plan = {}
    if cache.exists() and not opts.refresh and not opts.include:
        plan = json.loads(cache.read_text())
        if not mounts:
            argv = next((a for a in choices if a[0] == plan.get("executable")), None)
            if argv is None:
                raise ValueError("Invalid cached executable, use --refresh")
            choices = [argv]
        log("plan cache hit", cache.stem[:12])
    selected = closure(set(opts.include) | set(plan.get("groups", [])))

    def build(probe):
        cmd = command(image, layers, argv, wsl, probe)
        for mount in mounts:
            if not mount.endswith(":ro"):
                raise ValueError(
                    "Only read-only -v HOST:TARGET:ro mounts are supported"
                )
            cmd[2:2] = ["-v", mount]
        return cmd

    while True:
        for group in sorted(selected - layers.keys()):
            layers[group] = ensure(config, group)
        if mounts or not plan.get("verified"):
            try:
                missing = scan(build(True), selected) - selected
            except MissingExecutable as exc:
                choices.pop(0)
                if not choices:
                    raise ValueError(f"Executable not found in image: {exc}") from exc
                argv = choices[0]
                continue
            if missing:
                log("ELF dependencies", sorted(missing))
                selected = closure(selected | missing)
                continue
        log("mount", ",".join(sorted(selected)))
        if opts.plan:
            return 0
        status, seen = execute(build(False))
        # Ignore failed optional probes if the application itself succeeded.
        if not status:
            if not opts.include:
                remember(cache, selected, True, argv[0])
            return 0
        if (
            not (seen - selected)
            or status in (125, 126, 127)
            or status >= 128
            or status < 0
        ):
            return status
        log("late library request", sorted(seen - selected))
        selected = closure(selected | seen)
        if not opts.include:
            remember(cache, selected, False, argv[0])
        if not opts.retry:
            log(
                "not replaying failed command; rerun explicitly to apply the learned plan"
            )
            return status
        log("retrying with additional components")
        plan = {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=install_dir() / "components.json"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache" / "radeon-cuda" / "plans"
    )
    parser.add_argument(
        "--platform",
        choices=["linux", "wsl2"],
        default="wsl2" if os.name == "nt" else "linux",
    )
    parser.add_argument("--include", choices=sorted(LIBS), action="append", default=[])
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--retry",
        action="store_true",
        help="Allow replay of a failed, idempotent workload",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Provision dependencies without running main",
    )
    parser.add_argument(
        "-v", "--volume", action="append", default=[], metavar="HOST:TARGET:ro"
    )
    parser.add_argument("image")
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="ELF command or image default"
    )
    try:
        return launch(parser.parse_args())
    except (
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        log(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
