# SPDX-License-Identifier: MPL-2.0
"""Generate SASS-only SM80 fixtures and compare recovered programs to CPU results."""
import os
from pathlib import Path
import shutil
import subprocess as sp
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / '.local' / 'matrix'
CASES = {
    'tid': ('mov.u32 %v, %i;', lambda i: i),
    'vector': ('add.u32 %v, %a, %b;', lambda i: i + 3*i+1),
    'float': ('''cvt.rn.f32.u32 %f, %a;
fma.rn.f32 %g, %f, 0f40000000, 0f3f800000;
mov.b32 %v, %g;''', lambda i: struct.unpack('<I', struct.pack('<f', 2*i+1))[0]),
    'branch': ('''setp.lt.u32 %p, %a, 128;
@%p bra SMALL;
mul.lo.u32 %v, %a, %b;
bra DONE;
SMALL: sub.u32 %v, %b, %a;
DONE:''', lambda i: 2*i+1 if i < 128 else i*(3*i+1)),
    'loop': ('''mov.u32 %v, 0;
and.b32 %j, %a, 7;
LOOP: add.u32 %v, %v, %b;
sub.s32 %j, %j, 1;
setp.ge.s32 %p, %j, 0;
@%p bra LOOP;''', lambda i: (i%8+1)*(3*i+1)),
    'shared': ('''.shared .align 4 .b8 buf[1024];
shl.b32 %j, %i, 2;
mov.u32 %col, buf;
add.u32 %j, %j, %col;
st.shared.u32 [%j], %a;
bar.sync 0;
xor.b32 %j, %j, 4;
ld.shared.u32 %v, [%j];''', lambda i: i ^ 1),
    'matmul': ('''and.b32 %col, %i, 15;
and.b32 %row, %i, 240;
mov.u32 %v, 0;
mov.u32 %j, 0;
DOT: add.u32 %a, %row, %j;
mad.lo.u32 %b, %j, 16, %col;
mad.wide.u32 %u, %a, 4, %ptr;
mad.wide.u32 %w, %b, 4, %ptr;
ld.global.u32 %a, [%u+1024];
ld.global.u32 %b, [%w+2048];
mad.lo.u32 %v, %a, %b, %v;
add.u32 %j, %j, 1;
setp.lt.u32 %p, %j, 16;
@%p bra DOT;''', lambda i: sum((i//16*16+k)*(3*(k*16+i%16)+1) for k in range(16)))
}


def use_tools(*names):
    """Prefer the staged NVIDIA tools, then PATH. Fail early if one is missing."""
    staged = [ROOT/'.local/bin']
    if sys.platform == 'linux':
        # setup-hook.ps1 stages Linux binaries here, next to the Windows ones.
        staged.append(ROOT/'.local/hook/bin')
    path = os.environ.get('PATH', os.defpath).split(os.pathsep)
    os.environ['PATH'] = os.pathsep.join([str(p) for p in staged if str(p) not in path] + path)
    missing = [name for name in names if not shutil.which(name)]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not found on PATH or in "
                           + ', '.join(p.relative_to(ROOT).as_posix() for p in staged))


def prepare(backends=('nbas','hetgpu')):
    use_tools('ptxas','cuobjdump')
    OUT.mkdir(parents=True, exist_ok=True)
    src = (ROOT/'examples/store_tid.ptx').read_text()
    for name, (body, expected) in CASES.items():
        ptx = src.replace('.reg .b32 %r;', '''.reg .b32 %r,%i,%a,%b,%v,%j,%row,%col;
.reg .f32 %f,%g;
.reg .pred %p;
.reg .b64 %u,%w;''').replace('st.global.u32 [%addr], %r;', '''
mov.u32 %i, %r;
ld.global.u32 %a, [%addr+1024];
ld.global.u32 %b, [%addr+2048];
''' + body + '\nst.global.u32 [%addr], %v;')
        (OUT/f'{name}.ptx').write_text(ptx)
        (OUT/f'{name}.bin').write_bytes(struct.pack('<256I', *map(expected, range(256))))
        sp.run(['ptxas','-arch=sm_80',f'{name}.ptx','-o',f'{name}.cubin'],cwd=OUT,check=True)
        listing = sp.check_output(['cuobjdump','-lptx',f'{name}.cubin'],cwd=OUT,
                                  stderr=sp.STDOUT,text=True)
        if 'No PTX file found' not in listing:
            raise ValueError(f'Cannot establish absence of embedded PTX in {name}')
        for backend in backends:
            result = OUT/f'{name}.{backend}.ptx'
            result.unlink(missing_ok=True)
            res=sp.run([sys.executable,ROOT/'lift/tools/rcd.py','recover',OUT/f'{name}.cubin',result,'--lifter',backend],
                       capture_output=True,text=True)
            print(name,backend,'assembled' if not res.returncode else (res.stderr or res.stdout)[-240:],flush=True)


if __name__ == '__main__':
    prepare()
