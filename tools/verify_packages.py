# SPDX-License-Identifier: MPL-2.0
"""Check the four standard packages in dist/ before they are published.

From the repository root on x86-64 Linux or WSL, with Python 3.12+:
    bash tools/build.sh --arch all --package --test
    python3 tools/verify_packages.py

dist/SHA256SUMS must list exactly four archives: Linux and WSL2, each for
x86-64 and ARM64. Packages that contain dependencies are not accepted.

For each archive this checks:
    - the archive checksum and the platform and CPU in package.json
    - that no download cache or .local directory was included
    - the checksum and ELF architecture of every payload file
    - that installer/prepare.py --check accepts a usable package
    - that it rejects a wrong CPU, missing ARM64 deps/ and a damaged file

Archives are unpacked into a temporary directory. Docker is not used and
nothing is installed. The first failed check stops with a nonzero status.
Do not run with python -O, which disables these checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
import zipfile

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

# (platform, CPU) pairs already checked.
seen = set()
for line in Path('dist/SHA256SUMS').read_text().splitlines():
    digest, name = line.split()
    archive = Path('dist')/name
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    with tempfile.TemporaryDirectory() as tmp:
        if name.endswith('.zip'):
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
            system = 'wsl2'
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(tmp,filter='data')
            system = 'linux'
        root, = Path(tmp).iterdir()
        meta = json.loads((root/'package.json').read_text())
        cpu = meta['cpu']
        assert system == meta['platform']
        assert (system,cpu) not in seen
        seen.add((system,cpu))
        assert not (root/'cache').exists()
        assert not (root/'.local').exists()
        assert {'runtime','hook/bin/rcd-het','hook/libcuda.so.1','aot/lib/flash.so'} <= meta['sha256'].keys()
        for path,checksum in meta['sha256'].items():
            data = (root/'payload'/path).read_bytes()
            assert hashlib.sha256(data).hexdigest() == checksum
            if path != 'hook/version':
                assert data[:6] == b'\x7fELF\x02\x01'
                assert int.from_bytes(data[18:20],'little') == {'aarch64':183,'x86_64':62}[cpu]
        # The expected installer result depends on the CPU running this check.
        cmd = [sys.executable,'-B','installer/prepare.py',system,'--check']
        result = subprocess.run(cmd,cwd=root,capture_output=True,text=True)
        if cpu != platform.machine():
            assert result.returncode and 'Package requires' in result.stderr, result.stderr
        elif cpu == 'aarch64':
            assert result.returncode and 'deps/' in result.stderr, result.stderr
        else:
            assert result.returncode == 0, result.stderr
            # Damage one file and make sure the installer notices.
            (root/'payload/runtime').write_bytes(b'bad')
            result = subprocess.run(cmd,cwd=root,capture_output=True,text=True)
            assert result.returncode and 'Corrupt payload' in result.stderr
        print('Verified',name)
assert len(seen)==4
