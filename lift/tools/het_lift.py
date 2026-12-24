# SPDX-License-Identifier: MPL-2.0
"""Fail-closed SM80 lowering for single-pointer, straight-line kernels."""
import json
import re
import subprocess
from pathlib import Path


def lower(sass, elf, rows):
    names = re.findall(r'Function\s*:\s*(\S+)', sass)
    banks = re.findall(r'EIATTR_PARAM_CBANK\s+Format:\s+\S+\s+Value:\s+0x\w+\s+(0x\w+)', elf)
    if (len(names) != 1 or not re.fullmatch(r'[A-Za-z_]\w*', names[0])
            or not re.search(r'code for sm_80\b', sass)
            or len(banks) != 1 or int(banks[0], 16) != 0x80160
            or elf.count('EIATTR_KPARAM_INFO') != 1
            or not re.search(r'Ordinal\s*:\s*0x0\s+Offset\s*:\s*0x0\s+Size\s*:\s*0x8\b', elf)):
        raise ValueError('Expected one SM80 kernel with one 8-byte parameter at 0x160')
    source = re.findall(r'(?m)^\s*(/\*[0-9a-fA-F]+\*/[^\n]*;[^\n]*)', sass)
    if [r[2].strip() for r in rows] != [s.strip() for s in source]:
        raise ValueError('Incomplete hetGPU disassembly')
    lines = ['.version 7.0', '.target sm_80', '.address_size 64',
             f'.visible .entry {names[0]}(.param .u64 arg0)', '{',
             '.reg .b32 %r<256>;', '.reg .b64 %a<256>;', '.reg .b64 %base;',
             'ld.param.u64 %base, [arg0];']
    values, addresses = set(), set()
    pending = None
    for n, (pc, op, raw, hint) in enumerate(rows):
        s = ' '.join(raw.split('*/', 1)[1].split(';')[0].split())
        if pc != n * 16:
            raise ValueError('Noncontiguous instructions')
        if pending:
            lo, pred, src, shift = pending
            if s != f'LEA.HI.X R{lo+1}, R{src}, c[0x0][0x164], RZ, {shift}, {pred}':
                raise ValueError('Unmatched LEA pair')
            lines.append(f'mad.wide.u32 %a{lo}, %r{src}, {1 << int(shift, 0)}, %base;')
            addresses.difference_update([lo-1, lo+1])
            addresses.add(lo)
            values.difference_update([lo, lo+1])
            pending = None
            continue
        if s in ('IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]', 'ULDC.64 UR4, c[0x0][0x118]', 'NOP'):
            # Stack and descriptor registers are never read by the allowed operations.
            if s.startswith('IMAD'):
                values.discard(1)
                addresses.difference_update([0, 1])
            continue
        m = re.fullmatch(r'S2R R(\d+), SR_(TID|CTAID)\.([XYZ])', s)
        if op == 'S2R' and m:
            dst, reg, axis = m.groups()
            values.add(int(dst))
            addresses.difference_update([int(dst), int(dst)-1])
            lines.append(f'mov.u32 %r{dst}, %{reg.lower()}.{axis.lower()};')
            continue
        m = re.fullmatch(r'LEA R(\d+), (P\d+), R(\d+), c\[0x0\]\[0x160\], (0x[0-9a-f]+)', s)
        if op == 'LEA' and m and int(m[3]) in values and int(m[4], 0) < 32:
            pending = int(m[1]), m[2], int(m[3]), m[4]
            continue
        m = re.fullmatch(r'STG\.E \[R(\d+)\.64\], R(\d+)', s)
        if op == 'STG' and m and int(m[1]) in addresses and int(m[2]) in values:
            lines.append(f'st.global.u32 [%a{m[1]}], %r{m[2]};')
            continue
        if s == 'EXIT' and hint == 'ret;':
            return '\n'.join(lines + [hint, '}', ''])
        raise ValueError(f'Unsupported SASS or undefined operand at {pc:#x}: {s}')
    raise ValueError('Missing EXIT')


def translate(cubin):
    def dump(flag):
        return subprocess.check_output(['cuobjdump', flag, cubin], text=True)
    sass = dump('-sass')
    manifest = Path(__file__).resolve().parents[2] / 'lift' / 'Cargo.toml'
    proc = subprocess.run(['cargo', 'run', '--quiet', '--locked', '--manifest-path', manifest],
                          input=sass, text=True, stdout=subprocess.PIPE, check=True)
    return lower(sass, dump('-elf'), [json.loads(s) for s in proc.stdout.splitlines()])
