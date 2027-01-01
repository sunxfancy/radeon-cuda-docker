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
machine. A source checkout has no package.json. For the experimental
component launcher only, use --core-from-build PAYLOAD --output DIR
to create rcd.tar and hook.tar from a trusted x86-64 source build.

Pass --deps-dir DIR for a trusted prepared Linux dependency tree. Otherwise
use an adjacent deps/ tree or the bundled dependency archives. See docs/packages.md.

--check never downloads anything. It verifies the bundled archives or local dependency tree. It does not test the GPU.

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
    if header[:6] != b'\x7fELF\x02\x01' or int.from_bytes(header[18:20], 'little') != 62:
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
        if 'rocblas.deb' not in files:
            continue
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


def install_provider(payload, stage, info=None):
    """Install the source-built driver last so dependency extraction cannot revert it."""
    variants = [f for f in ('cdna', 'cdna-mfma') if (payload/f).exists()]
    if info is not None:
        feature = info.get('zluda_feature')
        if variants != ([feature] if feature else []):
            raise ValueError('ZLUDA feature differs from payload')
    if not variants:
        return
    if len(variants) != 1:
        raise ValueError('Ambiguous ZLUDA providers')
    name = variants[0]+'/libnvcuda.so'
    src = payload/name
    verify(src, 'x86_64')
    if info is not None and sha(src) != info['sha256'].get(name):
        raise ValueError('Invalid ZLUDA driver digest')
    target = stage/'rcd/zluda/libnvcuda.so'
    if target.parent.resolve() != stage.resolve()/'rcd/zluda':
        raise ValueError('Unexpected ZLUDA directory link')
    # Replace the directory entry, never write through a link from a dependency.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        with src.open('rb') as f:
            shutil.copyfileobj(f, tmp)
    Path(tmp.name).chmod(0o755)
    Path(tmp.name).replace(target)


def prepare(dst, info, files, system, local):
    """Merge only the dependency directories into a fresh staged payload."""
    shutil.copytree(ROOT/'payload',dst,ignore=shutil.ignore_patterns('cdna','cdna-mfma'))
    if local:
        for folder in ('rcd','blas','dnn','aot/lib'):
            shutil.copytree(local/folder,dst/folder,symlinks=True,dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('flash.so') if folder=='aot/lib' else None)
        for tool in ('ptxas','cuobjdump','nvdisasm'):
            shutil.copy2(local/'hook/bin'/tool,dst/'hook/bin'/tool)
            (dst/'hook/bin'/tool).chmod(0o755)
    for path in info['sha256']:
        if path != 'hook/version' and not path.startswith(('cdna/', 'cdna-mfma/')):
            (dst/path).chmod(0o755)
    if files:
        dependencies(dst,files,system)
    install_provider(ROOT/'payload', dst, info)
    verify(dst/'hook/texture.so',info['cpu'])
    check_deps(dst,info['cpu'])


def prepare_core(payload, dst, system):
    """Stage a standalone core for tools/rcd_components.py, never a full installation."""
    if platform.machine() != 'x86_64' or sys.platform != 'linux':
        sys.exit('Prepare component images on x86-64 Linux or WSL2')
    hook = payload/'hook'
    for name in ('register.so', 'texture.so', 'libcuda.so.1', 'bin/rcd-het'):
        verify(hook/name, 'x86_64')
    if dst.exists():
        sys.exit(f'Choose a new output directory: {dst}')
    packaged = (ROOT/'package.json').is_file()
    files = acquire(ROOT/'cache' if packaged else ROOT/'build/pack-cache', {'rcd', 'bin'}, offline=packaged)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Keep case-sensitive SONAMEs (libcublasLt vs libcublaslt) on Linux.
    # Only tar files cross the WSL/Windows filesystem boundary.
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp, tempfile.TemporaryDirectory(dir=dst.parent) as output:
        stage = Path(tmp)/'core'
        shutil.copytree(hook, stage/'hook')
        for binary in (stage/'hook').rglob('*'):
            if binary.is_file() and binary.name != 'version':
                binary.chmod(0o755)
        dependencies(stage, files, system)
        info = json.loads((ROOT/'package.json').read_text()) if packaged else None
        install_provider(payload, stage, info)
        for name in ['hook/texture.so','rcd/zluda/libnvcuda.so', 'rcd/noble/ld-linux-x86-64.so.2',
                     'hook/bin/ptxas', 'hook/bin/cuobjdump', 'hook/bin/nvdisasm',
                     Path('rcd')/ROCM/'libamdhip64.so.7']:
            verify(stage/name, 'x86_64')
        for group in ('rcd', 'hook'):
            with tarfile.open(Path(output)/(group+'.tar'), 'x') as layer:
                layer.add(stage/group, arcname='.')
        (Path(output)/'platform').write_text(system)
        Path(output).rename(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('system',choices=['linux','wsl2'],help='target Docker environment')
    parser.add_argument('--deps-dir',type=Path,help='trusted prepared dependency tree')
    parser.add_argument('--core-from-build', type=Path, metavar='PAYLOAD',
                        help='write hook.tar and rcd.tar from a trusted build for Docker image mounts')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='verify the package without creating files')
    mode.add_argument('--output',type=Path,metavar='DIR',help='prepare the files in this new directory')
    mode.add_argument('--archive',type=Path,metavar='FILE',help='prepare the files in this new tar archive')
    args = parser.parse_args()
    if args.core_from_build:
        if not args.output or args.deps_dir:
            parser.error('--core-from-build requires --output and excludes --deps-dir')
        prepare_core(args.core_from_build, args.output, args.system)
        return
    info = json.loads((ROOT/'package.json').read_text())
    lock_digest = info.get('runtime_lock_sha256')
    if lock_digest is not None and sha(ROOT/'tools/packages/runtime.lock.json') != lock_digest:
        sys.exit('Runtime dependency lock differs from the packaged build')
    cpu = info['cpu']
    if cpu != 'x86_64' or cpu != platform.machine() or args.system not in info['platforms']:
        sys.exit(f"Package requires Linux or WSL2 on {cpu}")
    for name,expected in info['sha256'].items():
        path = ROOT/'payload'/name
        if sha(path) != expected:
            sys.exit(f'Corrupt payload: {name}')
        if name != 'hook/version':
            verify(path,cpu)
    files = {}
    local = args.deps_dir
    if local is None and (ROOT/'deps').is_dir():
        local = ROOT/'deps'
    if local is not None:
        if not local.is_dir():
            sys.exit(f'Missing dependency directory: {local}')
        loader = 'ld-linux-x86-64.so.2'
        verify(local/'rcd/noble'/loader,cpu)
        check_deps(local,cpu)
    else:
        if not info['bundled_dependencies']:
            sys.exit('Missing bundled x86_64 dependencies. Use a complete package or --deps-dir.')
        if not shutil.which('dpkg-deb'):
            sys.exit('Missing dpkg-deb')
        groups = GROUPS | {'images-cdna'} if info.get('zluda_feature') else GROUPS
        files = acquire(ROOT/'cache', groups, offline=True)
    if args.check:
        print('Package and dependencies verified.')
    elif args.archive:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/'bundle'
            prepare(dst,info,files,args.system,local)
            # Keep the Windows transfer smaller than the installed ROCm tree.
            opts = {'mode':'x:gz', 'compresslevel':1} if args.archive.name.endswith('.tar.gz') else {'mode':'x'}
            with tarfile.open(args.archive, **opts) as tar:
                tar.add(dst,arcname='.')
    else:
        prepare(args.output,info,files,args.system,local)


if __name__ == '__main__':
    main()
