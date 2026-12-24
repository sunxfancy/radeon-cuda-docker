# SPDX-License-Identifier: MPL-2.0
"""Create the release archives in dist/ from an existing release build.

Normally started by tools/build.sh --package. Run it directly to package
again without rebuilding. The payload must already exist in
build/rcd/CPU/release/payload.

From the repository root, on Linux or in WSL, with Python 3.12+:
    bash tools/package.sh online x86_64
    bash tools/package.sh online x86_64 aarch64
    bash tools/package.sh offline x86_64

Modes:
    online    The installer downloads the pinned dependencies. ARM64 packages
              are always named external instead, because the user must supply
              the ARM64 libraries.
    offline   The archive contains the dependencies. x86-64 only. Review the
              vendor terms before sharing such a package.

Each CPU produces a .tar.gz for native Linux and a .zip for WSL2, both with
Linux binaries. package.json inside records the version, platform, CPU and
payload checksums. dist/SHA256SUMS is rewritten and lists only the archives
from this run. Check the four standard packages with
tools/verify_packages.py.

RCD_OFFLINE=yes prevents downloads and requires a filled build/pack-cache.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import tomllib
import zipfile

from packages.archives import acquire, sha

DIST = Path('dist')
VERSION = tomllib.loads(Path('runtime/Cargo.toml').read_text())['package']['version']


def pack(cpu, mode):
    """Write the Linux and WSL2 archives for one CPU and yield checksum lines."""
    arch = {'aarch64': 'arm64', 'x86_64': 'x86_64'}[cpu]
    payload = Path('build/rcd')/cpu/'release/payload'
    if not (payload/'runtime').is_file():
        raise SystemExit(f'Build {cpu} with --release first')
    if cpu == 'aarch64':
        if mode == 'offline':
            raise SystemExit('ARM64 requires a matching external dependency tree')
        mode = 'external'
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(payload, root/'payload')
        # Only files selected here are shipped. Add new installer inputs to this list.
        files = ['LICENSE','THIRD_PARTY.md','lift/LICENSE-APACHE','lift/LICENSE-MIT',
                 'tools/packages/archives.py','tools/packages/components.lock.json',
                 'tools/packages/runtime.lock.json','tools/build.sh','tools/assemble.py',
                 'tools/package.sh','tools/package.py','tools/build.ps1','docs/architecture.md','docs/architecture.cn.md',
                 'docs/packages.md','docs/packages.cn.md',
                 'hook/CMakeLists.txt','hook/tools/zluda_routes.json']
        files += ['installer/'+n for n in ('prepare.py','install-radeon-cuda.sh',
                  'native-linux.sh','install-radeon-cuda.ps1','deploy-runtime.sh','reload-docker.sh')]
        for crate in ['runtime','lift']:
            files += [crate+'/Cargo.toml',crate+'/Cargo.lock']
        for folder in ['runtime/src','lift/src','hook/src','hook/include','hook/tools']:
            files.extend(p for p in Path(folder).rglob('*') if p.is_file() and
                         p.suffix in ('.rs','.h','.hpp','.cpp','.c','.py','.inc','.map','.def'))
        for f in files:
            dest = root/f
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f,dest)
            if dest.suffix == '.sh':
                dest.chmod(0o755)
        if mode == 'offline':
            groups = {'rcd','blas','dnn','aot','images','bin'}
            deps = acquire(Path('build/pack-cache'),groups,os.getenv('RCD_OFFLINE')=='yes')
            (root/'cache').mkdir()
            for name,path in deps.items():
                shutil.copyfile(path,root/'cache'/name)
        hashes = {str(p.relative_to(root/'payload')):sha(p) for p in sorted((root/'payload').rglob('*')) if p.is_file()}
        for system,ext in [('linux','.tar.gz'),('wsl2','.zip')]:
            info = dict(version=VERSION, platform=system, cpu=cpu, dependencies=mode, sha256=hashes)
            (root/'package.json').write_text(json.dumps(info,indent=2)+'\n')
            name = f'radeon-cuda-docker-{VERSION}-{system}-{arch}-{mode}'
            out = DIST/(name+ext)
            # Rename at the end so an interrupted run leaves no partial archive.
            part = out.with_suffix(out.suffix+'.part')
            if system == 'linux':
                with tarfile.open(part,'w:gz',compresslevel=2) as archive:
                    archive.add(root,arcname=name)
            else:
                with zipfile.ZipFile(part,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
                    for p in sorted(root.rglob('*')):
                        if p.is_file():
                            archive.write(p,Path(name)/p.relative_to(root))
            part.replace(out)
            print(out,flush=True)
            yield sha(out)+'  '+out.name+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('online','offline'), help='whether dependencies are downloaded or included')
    parser.add_argument('targets', nargs='+', choices=('x86_64','aarch64'), metavar='CPU', help='x86_64 or aarch64')
    args = parser.parse_args()
    mode, targets = args.mode, args.targets
    if mode=='offline' and 'aarch64' in targets:
        parser.error('offline packages support x86_64 only')
    DIST.mkdir(exist_ok=True)
    sums = [line for cpu in targets for line in pack(cpu,mode)]
    (DIST/'SHA256SUMS').write_text(''.join(sums))
