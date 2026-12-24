# SPDX-License-Identifier: MPL-2.0
"""Check whether the Rust decoder reads the same instructions as NBAssembler.

Use this when adding an opcode or changing register, immediate or branch
decoding. A disagreement at a PC narrows the bug to decoding before PTX
lowering or GPU execution can obscure it. The comparison resolves labels
and constant aliases and ignores reuse hints. It does not check arithmetic
results. This is an offline developer check, independent of Docker.

On Windows or Linux, with the vendored NBAssembler and the CUDA tools
(ptxas, cuobjdump and nvdisasm) on PATH or under .local/bin:
    cargo build --locked --manifest-path lift/Cargo.toml
    python -B lift/tools/compare_sass.py
    python -B lift/tools/compare_sass.py my.cubin other.cubin

Without arguments the built-in fixtures are compiled and compared. SM80
CUBINs given as arguments are compared as they are, every entry in each, and
do not need ptxas. --tool selects another rcd-het. Prints the first differing
offsets per kernel and a summary. A mismatch returns a nonzero exit status.
Generated inputs live in a temporary directory.
"""
import argparse
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile

from differential import ROOT, extended, matrix, prepare_multi
from vendor.nbassembler.nbas.kernel import Kernel

VENDOR = ROOT/'vendor/nbassembler'


def parse(text):
    """Map each kernel name to its instructions by PC, without aliases."""
    kernels = {}
    for line in text.splitlines():
        # NBAssembler and rcd-het introduce kernels differently.
        if m := re.match(r'\s*(?:\.kernel:|Function :)\s*(\S+)',line):
            rows, labels, pending = {}, {}, []
            constants = dict(Kernel.CONST0_VAL_75)
            kernels[m[1]] = rows, labels, constants
            continue
        if not kernels:
            continue
        if m := re.match(r'\s*\.param \d+, (ARG_\d+), c\[0x0\]\[(0x[0-9a-f]+)\]',line):
            constants[m[1]] = int(m[2],16)
        if re.fullmatch(r'L_\d+:', line.strip()):
            pending.append(line.strip()[:-1])
        m = re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s+(?:\S+:\S+\s+)?([^;]+);',line)
        if not m:
            continue
        pc = int(m[1],16)
        for label in pending:
            labels[label] = hex(pc)
        pending.clear()
        rows[pc] = ' '.join(m[2].split()).replace('.reuse','')

    def resolve(s, labels, constants):
        def constant(m):
            if m[1] not in constants:
                return m[0]
            return f'c[0x0][{constants[m[1]]+int(m[2] or 0):#x}]'
        s = re.sub(r'c\[([A-Z]\w*)(?:\+(\d+))?\]',constant,s)
        return re.sub(r'\x60\((L_\d+)\)',lambda m: labels.get(m[1],m[0]),s)
    return {name: {pc: resolve(s,labels,constants) for pc,s in rows.items()}
            for name,(rows,labels,constants) in kernels.items()}


def output(cmd, **kwargs):
    r = subprocess.run(cmd,capture_output=True,encoding='utf-8',errors='replace',**kwargs)
    if r.returncode:
        raise RuntimeError(f'{subprocess.list2cmdline(map(str,cmd))}\n{(r.stderr or r.stdout).strip()}')
    return r.stdout


def compare(path, tool, title):
    """Return (kernels, instructions, differences) for a CUBIN under the repository."""
    assembly = path.with_suffix('.s')
    # NBAssembler passes its input to a shell unquoted. A path relative to the
    # vendor directory keeps spaces in the checkout location out of it.
    source, dest = (os.path.relpath(p,VENDOR) for p in (path,assembly))
    output([sys.executable,'-B','-m','nbas','das','-o',dest,source],
           cwd=VENDOR,env={**os.environ,'PYTHONUTF8':'1'})
    ref = parse(assembly.read_text(encoding='utf-8'))
    native = parse(output([tool,'--sass',path]))
    if not native or not all(native.values()):
        raise RuntimeError(f'{title}: empty disassembly')
    total = errors = 0
    for name in sorted(ref.keys() | native.keys()):
        a, b = ref.get(name,{}), native.get(name,{})
        bad = [pc for pc in sorted(a.keys() | b.keys()) if a.get(pc)!=b.get(pc)]
        for pc in bad[:3]:
            print(title,name,hex(pc),a.get(pc),'vs',b.get(pc))
        total += len(b)
        errors += len(bad)
    return len(native),total,errors


def default_tool():
    target = Path(os.getenv('CARGO_TARGET_DIR') or ROOT/'lift/target')
    return target/'debug'/('rcd-het.exe' if sys.platform == 'win32' else 'rcd-het')


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cubins',nargs='*',type=Path,metavar='CUBIN',help='SM80 CUBINs (default: built-in fixtures)')
    p.add_argument('--tool',type=Path,default=default_tool(),help='rcd-het to check (default: %(default)s)')
    a = p.parse_args()
    tool = a.tool.resolve()
    if not tool.is_file():
        p.error(f'{tool} not found. Run cargo build --locked --manifest-path lift/Cargo.toml or pass --tool')
    for path in a.cubins:
        if not path.is_file():
            p.error(f'{path} not found')
    sys.stdout.reconfigure(errors='backslashreplace')
    (ROOT/'.local').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'.local') as tmp:
        tmp = Path(tmp)
        if a.cubins:
            matrix.use_tools()
            inputs = []
            for i,path in enumerate(a.cubins):
                inputs.append((shutil.copyfile(path,tmp/f'input{i}.cubin'),str(path)))
        else:
            matrix.OUT = tmp
            matrix.CASES.update(extended())
            matrix.prepare(backends=())
            prepare_multi(tmp)
            inputs = [(tmp/(case+'.cubin'),case) for case in [*matrix.CASES,'multi']]
        counts = [compare(path,tool,title) for path,title in inputs]
    kernels,total,errors = map(sum,zip(*counts))
    print(f'{kernels} kernels, {total} instructions, {errors} differences')
    return bool(errors)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'error: {exc}')
