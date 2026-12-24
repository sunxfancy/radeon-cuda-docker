# SPDX-License-Identifier: MPL-2.0
"""Build a small CUDA program that contains SM80 machine code but no PTX.

The program tests whether the hook can recover SASS from an ordinary Clang
CUDA application. The source is tests/integration/cuda/runtime_app.cu.

On Windows with an Ubuntu WSL2 distribution that has clang++:
    python tools/build_demo.py
    python tools/build_demo.py --static

The easiest way to prepare the inputs, build and run the test is:
    ./tests/integration/verify-runtime.ps1
    ./tests/integration/verify-runtime.ps1 -StaticRuntime

Inputs under .local/:
    bin/ptxas.exe            CUDA assembler for Windows
    fat/                     nvidia-nvfatbin-cu12 wheel (nvfatbin_120_0.dll)
    sdk/                     minimal CUDA SDK, staged by verify-runtime.ps1
    app/libcudart.so.12      runtime copied from the CUDA base image
    static/                  unpacked cuda-cudart-dev package, for --static

Outputs in .local/app/:
    demo                     program linked to the shared CUDA runtime
    static                   program linked to the static runtime (--static)
    clang.ptx, clang.cubin, app.fatbin   intermediate files
"""
import argparse
from pathlib import Path
import ctypes as c
import subprocess as sp

parser=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--static',action='store_true',help='also build .local/app/static with the static CUDA runtime')
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
app=root/'.local/app'
nv=c.CDLL(str(next((root/'.local/fat').rglob('nvfatbin_120_0.dll'))))
def call(name,*args):
    """Call an nvFatbin function and raise if it reports an error."""
    status=getattr(nv,'nvFatbin'+name)(*args)
    if status: raise RuntimeError((name,status))
def clang(*args):
    """Run clang++ in WSL. Paths are relative to the repository root."""
    sp.run(['wsl','-d','Ubuntu','--','clang++','--cuda-path=.local/sdk','--cuda-gpu-arch=sm_80',
            '-O2',*args],cwd=root,check=True)
# 1. Compile the device code to PTX, then assemble it to SM80 machine code.
clang('--cuda-device-only','-S','tests/integration/cuda/runtime_app.cu','-o','.local/app/clang.ptx')
sp.run([root/'.local/bin/ptxas.exe','-arch=sm_80',app/'clang.ptx','-o',app/'clang.cubin'],check=True)
# 2. Wrap only the CUBIN in a Fatbin. Leaving out the PTX forces SASS recovery.
handle=c.c_void_p()
call('Create',c.byref(handle),None,c.c_size_t(0))
data=(app/'clang.cubin').read_bytes()
call('AddCubin',handle,data,c.c_size_t(len(data)),b'80',b'app')
size=c.c_size_t()
call('Size',handle,c.byref(size))
buf=c.create_string_buffer(size.value)
call('Get',handle,buf)
call('Destroy',c.byref(handle))
(app/'app.fatbin').write_bytes(buf.raw)
# 3. Compile the host code, embed the Fatbin and link the shared runtime.
clang('--cuda-host-only','-Xclang','-fcuda-include-gpubinary','-Xclang','.local/app/app.fatbin',
      'tests/integration/cuda/runtime_app.cu','.local/app/libcudart.so.12','-o','.local/app/demo')

# 4. Optionally link the same program to the static runtime.
if args.static:
    clang('--cuda-host-only','-Xclang','-fcuda-include-gpubinary','-Xclang','.local/app/app.fatbin',
          'tests/integration/cuda/runtime_app.cu','.local/static/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcudart_static.a',
          '-ldl','-lrt','-pthread','-o','.local/app/static')
