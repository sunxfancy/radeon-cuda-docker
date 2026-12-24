# SPDX-License-Identifier: MPL-2.0
"""Specialize branch-only PTX paths using launch argument bytes."""
import os
import re


class NeedBytes(Exception):
    pass


def specialize(raw, values=None):
    if 'CALL.ABS.NOINC R' not in raw or 'ld.param.u8' not in raw:
        return raw
    sizes = dict((int(i),int(n)) for i,n in re.findall(r'ARG_(\d+)\[(\d+)\]',raw))
    keys = sorted(set((int(i),int(j)) for i,j in
                      re.findall(r'ld.param.u8 %r\d+, \[ARG_(\d+)\+(\d+)\]',raw)))
    if not keys or len(keys)>16 or any(j>=sizes[i] or i>=64 or j>=4096 for i,j in keys):
        return raw
    if values is None:
        values=os.environ.get('RCD_SPECIALIZE','')
    if not values:
        raise NeedBytes(bytes(v for i,j in keys for v in (i,j%256,j//256)))
    constants=dict(zip(keys,bytes.fromhex(values),strict=True))
    raw=re.sub(r'/\*\s*FFMA R(\d+), R(\d+), c\[(ARG_\d+\+\d+)\], R(\d+);\*/',
               r'ld.param.f32 %scale, [\3];'+ '\n'+r'fma.rn.f32 %r\1, %r\2, %scale, %r\4;',raw)
    if '%scale' in raw:
        raw=raw.replace('.reg .pred', '.reg .f32 %scale;\n.reg .pred',1)
    raw=re.sub(r'/\*\s*FMUL R(\d+), R(\d+), R(\d+);\*/',r'mul.rn.f32 %r\1, %r\2, %r\3;',raw)
    raw=re.sub(r'\.align 12\s+\.b8', '.align 4 .b8', raw)
    # All paths in this fast path must be forward only. At joins, retain
    # constants known to be identical on every incoming edge.
    lines=raw.splitlines()
    labels={s.strip()[:-1]:i for i,s in enumerate(lines) if re.fullmatch(r'L_\d+:',s.strip())}
    states={0:{}}
    out=[]
    def push(pc, state):
        if pc in states:
            state={k:v for k,v in state.items() if states[pc].get(k)==v}
        states[pc]=state.copy()
    for i,line in enumerate(lines):
        if i not in states:
            if line.strip()=='}':
                out.append(line)
            continue
        state=states[i]
        s=line.strip()
        if s.startswith('//'):
            if re.search(r'\b(SHFL|VOTE|LDS|STS|BAR|WARPSYNC|MEMBAR|RED|ATOM|DEPBAR)\b',s):
                raise ValueError('Cannot specialize cross-lane synchronization')
            push(i+1,state)
            continue
        guard=re.match(r'@(!?)(%p\d+)\s+',s)
        unknown=False
        if guard:
            pred=state.get(guard[2])
            unknown=pred is None
            if not unknown and bool(pred)==bool(guard[1]):
                push(i+1,state)
                continue
            s=s[guard.end():]
            if not unknown:
                line=s
        out.append(line)
        if s.startswith('bra '):
            dst=labels[s[4:-1]]
            if dst<=i:
                raise ValueError('Unsupported specialization loop')
            push(dst,state)
            if not unknown:
                continue
        if s=='ret;' and not unknown:
            continue
        if s.startswith('/*'):
            if not re.match(r'/\*\s*(?:HFMA2\.MMA|HADD2\.F32|F2FP(?:\.BF16)?\.PACK_AB) ',s):
                raise ValueError('Unsupported reachable instruction '+s)
            state.pop(re.search(r'R(\d+),',s).expand(r'%r\1'),None)
        elif ';' in s and not s.startswith(('.', 'st.', 'bra ')):
            result=None
            if m:=re.fullmatch(r'ld.param.u8 %r\d+, \[ARG_(\d+)\+(\d+)\];',s):
                result=constants[int(m[1]),int(m[2])]
            elif m:=re.fullmatch(r'mov.b32 %r\d+, (%r\d+);',s):
                result=state.get(m[1])
            elif m:=re.fullmatch(r'prmt.b32 %r\d+, (%r\d+), 0, 0x9910;',s):
                a=state.get(m[1])
                if a is not None and 0<=a<=255:
                    result=a
            elif m:=re.fullmatch(r'setp\.(eq|ne|ge|gt|le|lt)\.[su]32 %p\d+, (%r\d+), (0x[\da-f]+|\d+);',s):
                a,b=state.get(m[2]),int(m[3],0)
                if a is not None and b<2**31:
                    result=dict(eq=a==b,ne=a!=b,ge=a>=b,gt=a>b,le=a<=b,lt=a<b)[m[1]]
            dest=s.split(' ',1)[-1].split('}',1)[0] if '{' in s.split(',',1)[0] else s.split(',',1)[0]
            for name in re.findall(r'%\w+',dest):
                state.pop(name,None)
                if result is not None and not unknown:
                    state[name]=result
        push(i+1,state)
    return '\n'.join(out)+'\n'
