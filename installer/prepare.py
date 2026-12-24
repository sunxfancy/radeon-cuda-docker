# SPDX-License-Identifier: MPL-2.0
"""Verify an extracted package and collect the files to install.

The installers run this for you. Run it directly to check a package or to
see what would be installed. It does not change Docker.

From the package directory (the one with package.json), on Linux or in WSL:
    python3 -B installer/prepare.py linux --check
    python3 -B installer/prepare.py wsl2 --check
    python3 -B installer/prepare.py linux --output /tmp/radeon-cuda
    python3 -B installer/prepare.py wsl2 --archive bundle.tar

Requires Ubuntu 24.04 with Python 3.12+, dpkg, curl, libdrm-amdgpu1,
libelf1t64, libnuma1 and libzstd1. The package must match the CPU of this
machine. A source checkout has no package.json and cannot be used.

Where the dependencies come from, as recorded in package.json:
    online     downloaded to ~/.cache/radeon-cuda and checked by SHA-256.
               With sudo this is the cache of root
    offline    the cache/ directory in the package
    external   the deps/ directory you provide (ARM64, see docs/packages.md)

--check never downloads anything. For online packages it therefore does not
check the dependencies. It does not test the GPU.

Prepared directory:
    runtime, hook/    files from payload/, plus the CUDA command line tools
    rcd/              ZLUDA, ROCm and the system libraries they need
    blas/, dnn/, aot/ acceleration libraries
"""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# Packages include the same download module as the repository.
sys.path.insert(0, str(ROOT/'tools/packages'))
from archives import acquire, sha

# Everything except 'headers', which is needed only to build.
GROUPS = {'rcd', 'bin', 'blas', 'dnn', 'aot', 'images'}
ROCM = Path('opt/rocm-7.2.1/lib')


def verify(path, cpu):
    """Raise ValueError unless path is a 64-bit ELF file for the given CPU."""
    with path.open('rb') as f:
        header = f.read(20)
    if header[:6] != b'\x7fELF\x02\x01' or int.from_bytes(header[18:20], 'little') != {'aarch64':183,'x86_64':62}[cpu]:
        raise ValueError(f'Expected {cpu} ELF: {path}')


def dependencies(dst, files, system):
    """Unpack the x86-64 archives and add system libraries from this host."""
    groups = {i['file']:i['group'] for i in json.loads((ROOT/'tools/packages/components.lock.json').read_text())}
    for name, path in files.items():
        # The DirectX library is used only under WSL2.
        if name == 'dx.deb' and system == 'linux':
            continue
        group = groups.get(name, 'rcd')
        target = dst/group
        if name.endswith('.deb'):
            subprocess.run(['dpkg-deb','-x',path,target],check=True)
        elif name.endswith('.whl'):
            with zipfile.ZipFile(path) as whl:
                for item in whl.namelist():
                    tool = Path(item).name
                    if tool in ('cuobjdump','nvdisasm','ptxas'):
                        exe = dst/'hook/bin'/tool
                        with whl.open(item) as src, exe.open('wb') as out:
                            shutil.copyfileobj(src,out)
                        exe.chmod(0o755)
        elif group == 'rcd':
            with tarfile.open(path) as z:
                z.extractall(target,filter='data')
        else:
            with tarfile.open(path) as aot:
                for entry in aot:
                    if entry.name.startswith('aotriton/lib/'):
                        entry.name = entry.name.removeprefix('aotriton/')
                        aot.extract(entry,dst/'aot',filter='data')
    # Some programs load these libraries by their unversioned names.
    for name,version in [('librocblas.so','5'),('libhipblaslt.so','1')]:
        link = dst/'blas'/ROCM/name
        if not link.is_symlink() and not link.exists():
            link.symlink_to(name+'.'+version)
    # Containers may have an older glibc, so ship this host's loader and libraries.
    for folder,names in {
        'deps':'libdrm.so.2 libdrm_amdgpu.so.1 libelf.so.1 libnuma.so.1',
        'noble':'ld-linux-x86-64.so.2 libc.so.6 libdl.so.2 libgcc_s.so.1 libm.so.6 libpthread.so.0 librt.so.1 libstdc++.so.6 libz.so.1 libzstd.so.1'
    }.items():
        out = dst/'rcd'/folder
        out.mkdir(exist_ok=True)
        for lib in names.split():
            shutil.copy2(Path('/usr/lib/x86_64-linux-gnu')/lib,out/lib)


def check_deps(root,cpu):
    """Check that the main libraries and tools exist for the given CPU."""
    for name in ['rcd/zluda/libnvcuda.so','rcd/zluda/libcublas.so.12','rcd/zluda/libcudnn.so.9',
                 'aot/lib/libaotriton_v2.so.0.15.0','hook/bin/ptxas','hook/bin/cuobjdump','hook/bin/nvdisasm',
                 Path('rcd')/ROCM/'libamdhip64.so.7',Path('blas')/ROCM/'librocblas.so.5',
                 Path('blas')/ROCM/'libhipblaslt.so.1',Path('dnn')/ROCM/'librocrand.so.1']:
        verify(root/name,cpu)


def prepare(dst, info, files):
    """Create dst from the payload and dependencies. dst must not exist."""
    if info['dependencies']=='external':
        shutil.copytree(ROOT/'deps',dst,symlinks=True)
    else:
        dst.mkdir()
    shutil.copytree(ROOT/'payload',dst,dirs_exist_ok=True)
    for path in info['sha256']:
        if path != 'hook/version':
            (dst/path).chmod(0o755)
    if files:
        dependencies(dst,files,info['platform'])
    check_deps(dst,info['cpu'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('system',choices=['linux','wsl2'],help='platform of the package')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='verify the package without creating files')
    mode.add_argument('--output',type=Path,metavar='DIR',help='prepare the files in this new directory')
    mode.add_argument('--archive',type=Path,metavar='FILE',help='prepare the files in this new tar archive')
    args = parser.parse_args()
    info = json.loads((ROOT/'package.json').read_text())
    cpu = info['cpu']
    if cpu != platform.machine() or args.system != info['platform']:
        sys.exit(f"Package requires {info['platform']} {cpu}")
    for name,expected in info['sha256'].items():
        path = ROOT/'payload'/name
        if sha(path) != expected:
            sys.exit(f'Corrupt payload: {name}')
        if name != 'hook/version':
            verify(path,cpu)
    files = {}
    if cpu == 'aarch64':
        if info['dependencies'] != 'external' or not (ROOT/'deps').is_dir():
            sys.exit('Experimental ARM64 kit requires a trusted ARM64 deps/ tree. See docs/packages.md')
        verify(ROOT/"deps/rcd/noble/ld-linux-aarch64.so.1",cpu)
        check_deps(ROOT/'deps',cpu)
    else:
        offline = info['dependencies']=='offline'
        for tool in (['dpkg-deb'] if offline else ['curl','dpkg-deb']):
            if not shutil.which(tool):
                sys.exit('Missing '+tool)
        if offline or not args.check:
            files = acquire(ROOT/'cache' if offline else Path.home()/'.cache/radeon-cuda',GROUPS,offline)
    if args.check:
        print('Package verified. Online dependencies and GPU execution have not been tested.')
    elif args.archive:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/'bundle'
            prepare(dst,info,files)
            # Keep the Windows transfer smaller than the installed ROCm tree.
            opts = {'mode':'x:gz', 'compresslevel':1} if args.archive.name.endswith('.tar.gz') else {'mode':'x'}
            with tarfile.open(args.archive, **opts) as tar:
                tar.add(dst,arcname='.')
    else:
        prepare(args.output,info,files)


if __name__ == '__main__':
    main()
