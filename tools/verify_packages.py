# SPDX-License-Identifier: MPL-2.0
"""Check the standard x86-64 package in dist/ before they are published.

From the repository root on x86-64 Linux or WSL, with Python 3.12+:
    bash tools/build.sh --arch x86_64 --package --test
    python3 tools/verify_packages.py

dist/SHA256SUMS must list one shared x86-64 ZIP. The x86-64 ZIP includes pinned runtime dependencies.

For each archive this checks:
    - the archive checksum and the platform and CPU in package.json
    - that the x86-64 ZIP includes its dependency cache
    - the checksum and ELF architecture of every payload file
    - that installer/prepare.py --check accepts a usable package
    - that it rejects a wrong CPU, missing local dependencies and a damaged file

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
import tempfile
import zipfile

from rcd_components import registry_config

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

# Check both platform entry points in each shared archive.
def archive_digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

seen = set()
registry_platforms = set()
has_manifest = False
for line in Path('dist/SHA256SUMS').read_text().splitlines():
    digest, name = line.split()
    archive = Path('dist')/name
    assert archive_digest(archive) == digest
    if name == 'manifest.json':
        has_manifest = True
        continue
    if name in ('install-radeon-cuda.sh','install-radeon-cuda.ps1'):
        continue
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        root, = Path(tmp).iterdir()
        if name.endswith('-core.zip'):
            system = (root/'core/platform').read_text().strip()
            assert system in ('linux','wsl2') and name.endswith(f'-x86_64-{system}-core.zip')
            assert root.name == archive.stem and not (root/'cache').exists()
            if (root/'core/manifest.json').exists():
                assert (root/'core/manifest.json').read_bytes() == Path('dist/manifest.json').read_bytes()
                manifest = json.loads((root/'core/manifest.json').read_text())
                registry_config(manifest, system, root/'tools/packages')
                assert root.name == f"radeon-cuda-docker-{manifest['version']}-x86_64-{system}-core"
                assert (root/'installer/dispatch.py').is_file()
                registry_platforms.add(system)
            else:
                assert (root/'core/rcd.tar').stat().st_size and (root/'core/hook.tar').stat().st_size
            for entry in ('installer/install_components.py',
                          'tools/rcd_components.py','tools/packages/components.lock.json'):
                assert (root/entry).stat().st_size > 0
            print('Verified',system,name)
            continue
        meta = json.loads((root/'package.json').read_text())
        cpu = meta['cpu']
        assert cpu == 'x86_64'
        feature = meta.get('zluda_feature')
        assert feature in (None, 'cdna', 'cdna-mfma')
        if feature:
            assert feature+'/libnvcuda.so' in meta['sha256']
            assert meta['zluda_revision'] == json.loads((root/'hook/tools/zluda_routes.json').read_text())['revision']
        suffix = '-'+feature if feature else ''
        if name.endswith('-offline.zip'):
            suffix += '-offline'
        assert name == f"radeon-cuda-docker-{meta['version']}-{cpu}{suffix}.zip"
        assert root.name == archive.stem
        expected_platforms = ['linux','wsl2']
        assert meta['platforms'] == expected_platforms and meta['bundled_dependencies']
        for suffix in ('sh','ps1'):
            assert (root/'installer'/('install-radeon-cuda.'+suffix)).is_file()
        assert (root/'cache').is_dir()
        assert not (root/'.local').exists()
        assert {'runtime','hook/bin/rcd-het','hook/texture.so','hook/libcuda.so.1','aot/lib/flash.so'} <= meta['sha256'].keys()
        for path,checksum in meta['sha256'].items():
            data = (root/'payload'/path).read_bytes()
            assert hashlib.sha256(data).hexdigest() == checksum
            if path != 'hook/version':
                assert data[:6] == b'\x7fELF\x02\x01'
                assert int.from_bytes(data[18:20],'little') == 62
        for system in meta['platforms']:
            assert (system,cpu) not in seen
            seen.add((system,cpu))
            cmd = [sys.executable,'-B','installer/prepare.py',system,'--check']
            result = subprocess.run(cmd,cwd=root,capture_output=True,text=True)
            if cpu != platform.machine():
                assert result.returncode and 'Package requires' in result.stderr, result.stderr
            else:
                assert result.returncode == 0, result.stderr
                result = subprocess.run(cmd+['--deps-dir','missing'],cwd=root,capture_output=True,text=True)
                assert result.returncode and 'Missing dependency directory' in result.stderr
                binary = root/'payload/runtime'
                original = binary.read_bytes()
                binary.write_bytes(b'bad')
                result = subprocess.run(cmd,cwd=root,capture_output=True,text=True)
                assert result.returncode and 'Corrupt payload' in result.stderr
                binary.write_bytes(original)
            print('Verified',system,name)
if has_manifest or registry_platforms:
    assert has_manifest
    assert registry_platforms == {"linux","wsl2"}
if seen or not registry_platforms:
    assert seen == {('linux','x86_64'), ('wsl2','x86_64')}
