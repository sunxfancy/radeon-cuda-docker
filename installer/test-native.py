# SPDX-License-Identifier: MPL-2.0
"""Test native-linux.sh without Docker, root access or an AMD GPU.

Run this after changing native-linux.sh. CI runs it too. On Linux or in WSL
with Python 3, Bash and jq, from any directory:
    python3 installer/test-native.py

The test copies the script to a temporary directory and replaces system
paths such as /etc/docker with paths there. Shell functions stand in for
docker, dockerd and systemctl. Nothing outside that directory changes.

It checks that:
    - check mode does not modify the configuration
    - install registers the runtime and keeps other settings
    - a failed Docker reload restores the previous files and configuration
    - remove deletes only the radeon-cuda entry

Prints "Installer fixture passed" on success. Otherwise it stops with an
AssertionError. The message from the installer is printed above it. This
does not show that the runtime works with a real Docker engine or GPU.
"""
import argparse
import os
import json
import platform
import subprocess
import tempfile
from pathlib import Path

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()


def fake_elf(label):
    """Return a file with just enough of an ELF header for the CPU check."""
    machine = {"x86_64": 62, "aarch64": 183}[platform.machine()]
    return b"\x7fELF\x02\x01".ljust(18, b"\0") + machine.to_bytes(2, "little") + label


src = Path(__file__).with_name("native-linux.sh").read_text()
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    cfg = root / "etc/docker/daemon.json"
    cfg.parent.mkdir(parents=True)
    initial = {"log-level": "warn", "runtimes": {"other": {"path": "/other"}}}
    cfg.write_text(json.dumps(initial))
    # A minimal bundle with every file the installer looks for.
    bundle = root / "bundle"
    for item in ("runtime", "hook/libcuda.so.1", "hook/register.so", "hook/version",
                 "hook/bin/rcd-het", "hook/bin/cuobjdump", "hook/bin/nvdisasm",
                 "hook/bin/ptxas", "rcd/zluda/libnvcuda.so", "rcd/opt/rocm-7.2.1/lib/libamdhip64.so.7"):
        (bundle / item).parent.mkdir(exist_ok=True, parents=True)
        (bundle / item).write_bytes(fake_elf(b"old"))
    sysdev = root / "sys/class/drm/renderD128/device"
    sysdev.mkdir(parents=True)
    (sysdev / "vendor").write_text("0x1002")
    # Redirect system paths. /dev/null stands in for the GPU device files.
    script = root / "test.sh"
    body = (src.replace("/etc/docker", temp + "/etc/docker")
            .replace("/var/lib/docker", temp + "/var/lib/docker")
            .replace("/sys/class/drm", temp + "/sys/class/drm")
            .replace("/dev/kfd", "/dev/null").replace("/dev/dri/${node##*/}", "/dev/null")
            .replace("/usr/bin/runc", "/bin/sh").replace("$EUID", "0"))
    # FAIL_RELOAD makes the simulated Docker reload fail.
    script.write_text("""
systemctl() { [[ $1 != reload || -z ${FAIL_RELOAD:-} ]]; }
dockerd() { jq empty "$3"; }
docker() {
    if [[ $* == *OSType* ]]; then echo linux; else jq '.runtimes' "$cfg"; fi
}
""" + body)
    def run(mode, fail=False):
        """Run the installer and check whether it succeeds or fails as expected."""
        result = subprocess.run(["bash", str(script), mode, str(bundle)],
                                env=dict(os.environ, FAIL_RELOAD="1" if fail else ""))
        assert result.returncode == int(fail)
    run("check")
    assert json.loads(cfg.read_text()) == initial
    run("install")
    exe = root / "var/lib/docker/radeon-cuda/native/runtime"
    assert json.loads(cfg.read_text())["runtimes"]["radeon-cuda"]["path"] == str(exe)
    # A failed upgrade must leave the old runtime installed and registered.
    registered = cfg.read_text()
    (bundle / "runtime").write_bytes(fake_elf(b"new"))
    run("install", fail=True)
    assert exe.read_bytes() == fake_elf(b"old")
    assert cfg.read_text() == registered
    run("remove")
    assert json.loads(cfg.read_text()) == initial
    print("Installer fixture passed")
