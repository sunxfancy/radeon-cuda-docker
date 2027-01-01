# SPDX-License-Identifier: MPL-2.0
"""Build the C/C++ hook and collect the files that go into a package.

tools/build.sh runs this once per CPU after building the Rust programs.
Prefer that script. Run this one directly only to repeat the hook build
when the Rust outputs already exist under build/rcd/rust.

From the repository root, on Linux or in WSL:
    python3 tools/assemble.py CPU PROFILE TEST OFFLINE
    python3 tools/assemble.py x86_64 release yes no

Needs Python 3.12+, CMake, Clang, a C/C++ compiler, curl and dpkg-deb.

Steps:
    1. Unpack the pinned CUDA, cuDNN, HIP and AOTriton headers into a
       temporary directory. Archives are cached in build/pack-cache.
    2. Build the hook with CMake. Run CTest if requested. CTest is skipped
       for a different CPU because its programs cannot run here.
    3. Check the ELF architecture of each output and copy it to
       build/rcd/CPU/PROFILE/payload. An existing payload is replaced.

Environment variables:
    RCD_JOBS          parallel compile jobs (default 4)
    RCD_CC, RCD_CXX   cross compilers (default CPU-linux-gnu-gcc and g++)
    RCD_SYSROOT       sysroot for the cross compiler
"""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

from packages.archives import acquire, sha

def run(*args):
    subprocess.run(args, check=True)


def headers(dst, offline):
    """Unpack build-time headers into dst and return the CMake options for them."""
    files = acquire(Path('build/pack-cache'), {'headers','aot','bin'}, offline)
    with zipfile.ZipFile(files['nvidia-cuda-runtime-cu12.whl']) as whl:
        for name in whl.namelist():
            if '/include/' in name:
                whl.extract(name, dst)
    with zipfile.ZipFile(files['nvidia-cuda-nvcc-cu12.whl']) as whl:
        for name in whl.namelist():
            if '/include/crt/' in name:
                whl.extract(name, dst)
    run('dpkg-deb','-x',files['cudnn.deb'],dst)
    inc = dst/'usr/include/x86_64-linux-gnu'
    # The cuDNN headers include these two files but need only a few typedefs.
    for lib, text in [('cuda_runtime_api','typedef struct CUstream_st *cudaStream_t; typedef struct CUgraph_st *cudaGraph_t;'),
                      ('library_types','typedef int libraryPropertyType;')]:
        (inc/(lib+'.h')).write_text(text+'\n')
    run('dpkg-deb','-x',files['hip-dev.deb'],dst)
    with tarfile.open(next(p for p in files.values() if p.name.startswith('aotriton-'))) as aot:
        for item in aot:
            if item.name.startswith('aotriton/include/') or item.name.endswith('libaotriton_v2.so.0.15.0'):
                aot.extract(item, dst, filter='data')
    shutil.copytree(dst/'opt/rocm-7.2.1/include/hip',dst/'aotriton/include/hip')
    return [f'-DRCD_CUDA_INCLUDE={dst}/nvidia/cuda_runtime/include',
            f'-DRCD_DNN_INCLUDE={inc}', f'-DRCD_AOT_ROOT={dst}/aotriton']


def build(cpu, profile, test, offline, provider=None):
    """Build the hook for one CPU and stage the payload directory."""
    base = Path('build/rcd')/cpu/profile
    base.mkdir(parents=True,exist_ok=True)
    cross = platform.machine() != cpu
    cm = base/'cmake'
    args = ['-DCMAKE_BUILD_TYPE='+profile.capitalize(), '-DRCD_TESTS='+('ON' if test and not cross else 'OFF')]
    if cross:
        prefix = cpu+'-linux-gnu-'
        args += ['-DCMAKE_SYSTEM_NAME=Linux', '-DCMAKE_SYSTEM_PROCESSOR='+cpu,
                 '-DCMAKE_C_COMPILER='+os.getenv('RCD_CC',prefix+'gcc'),
                 '-DCMAKE_CXX_COMPILER='+os.getenv('RCD_CXX',prefix+'g++')]
        if os.getenv('RCD_SYSROOT'):
            args.append('-DCMAKE_SYSROOT='+os.environ['RCD_SYSROOT'])
    with tempfile.TemporaryDirectory() as tmp:
        args += headers(Path(tmp), offline)
        run('cmake','-S','hook','-B',cm,*args)
        run('cmake','--build',cm,'--parallel',os.getenv('RCD_JOBS','4'),
            '--target','all','software_texture','deferred','sm90','graph','flash')
        if test and not cross:
            run('ctest','--test-dir',cm,'--output-on-failure')
        elif test:
            print('Cross target: host tests only, target CTest skipped', flush=True)
    rust = Path('build/rcd/rust')/(cpu+'-unknown-linux-musl')/profile
    # Payload path -> build output. Only files listed here are packaged.
    outputs = {'runtime':rust/'radeon-cuda-runtime','hook/bin/rcd-het':rust/'rcd-het',
               'aot/lib/flash.so':cm/'lib/flash.so','blas-hook/libcublas.so.12':cm/'lib/libcublas.so.12'}
    for lib in ('register.so','texture.so','dnn.so','dnn9.so','graph.so'):
        outputs['hook/'+lib] = cm/'lib'/lib
    for folder, sub in [('', ''), ('sm90/', 'sm90/'), ('deferred/', 'trt-experimental/')]:
        for name in ('libcuda.so','libcuda.so.1'):
            outputs['hook/'+sub+name] = cm/'lib'/folder/'libcuda.so.1'
    if provider:
        outputs[provider+'/libnvcuda.so'] = Path('vendor/ZLUDA/target/release/libnvcuda.so')
    dest = base/'payload'
    if dest.exists():
        shutil.rmtree(dest)
    for name, src in outputs.items():
        with src.open('rb') as f:
            ident = f.read(20)
        # Bytes 18-19 of an ELF header hold the machine type: 62 for x86-64.
        if ident[:6] != b'\x7fELF\x02\x01' or int.from_bytes(ident[18:20],'little') != 62:
            raise ValueError(f'Wrong ELF architecture: {src}')
        target=dest/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,target)
        target.chmod(0o755)
    # The digests change with any staged binary.
    (dest/'hook/version').write_text(''.join(sha(src)+'\n' for src in outputs.values()))
    print('Staged',dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cpu', choices=('x86_64',), help='target CPU')
    parser.add_argument('profile', choices=('debug','release'), help='must match the Rust build')
    parser.add_argument('test', choices=('yes','no'), help='run CTest after building')
    parser.add_argument('offline', choices=('yes','no'), help='use only archives already in build/pack-cache')
    parser.add_argument('provider', nargs='?', choices=('cdna', 'cdna-mfma'))
    args = parser.parse_args()
    build(args.cpu,args.profile,args.test=='yes',args.offline=='yes',args.provider)
