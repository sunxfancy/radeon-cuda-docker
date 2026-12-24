# SPDX-License-Identifier: MPL-2.0
"""Create official NVIDIA Fatbin v1 fixtures on Windows or Linux."""
import ctypes as c
from pathlib import Path
import subprocess as sp
import sys
from matrix import ROOT, OUT, use_tools


def load_nvfatbin():
    # A checkout shared with WSL can hold both wheels: .local/fat and .local/fat-linux.
    name = 'nvfatbin_120_0.dll' if sys.platform == 'win32' else 'libnvfatbin.so.12'
    staged = next((ROOT/'.local').glob('fat*/**/'+name), None)
    try:
        return c.CDLL(str(staged or name))
    except OSError as exc:
        raise RuntimeError(f'Cannot load {name}. Install nvidia-nvfatbin-cu12 '
                           f'under .local/fat (see lift/README.md): {exc}') from exc


def generate():
    use_tools('ptxas')
    nv = load_nvfatbin()
    def call(name, *args):
        rc = getattr(nv, 'nvFatbin'+name)(*args)
        if rc:
            raise RuntimeError(f'{name}: nvFatbin status {rc}')

    def pack(name, items, compressed=True):
        handle = c.c_void_p()
        opts = (c.c_char_p*1)(b'-compress-all' if compressed else b'-compress=false')
        call('Create',c.byref(handle),opts,c.c_size_t(1))
        try:
            for arch, data in items:
                args = (handle, data, c.c_size_t(len(data)), arch, b'test')
                if data.startswith(b'\x7fELF'):
                    call('AddCubin',*args)
                else:
                    call('AddPTX',*args,b'')
            size = c.c_size_t()
            call('Size',handle,c.byref(size))
            buf = c.create_string_buffer(size.value)
            call('Get',handle,buf)
            (OUT/(name+'.fatbin')).write_bytes(buf.raw)
        finally:
            call('Destroy',c.byref(handle))

    vec = (OUT/'vector.ptx').read_text()
    source = (OUT/'tid.ptx').read_text() + '\n.visible .entry ' + vec.split('.visible .entry ')[1].replace('store_tid','vector_add')
    (OUT/'dual.ptx').write_text(source)
    variants = []
    for arch in ('86','80'):
        out = OUT/f'dual{arch}.cubin'
        sp.run(['ptxas','-arch=sm_'+arch,OUT/'dual.ptx','-o',out],check=True)
        variants.append((arch.encode(),out.read_bytes()))
    pack('multi',variants)
    pack('plain',variants,False)
    pack('mixed',variants+[(b'80',source.encode()+b'\0')])
    pack('only86',variants[:1])
    pack('partial',variants+[(b'80',(OUT/'tid.ptx').read_bytes()+b'\0')])
    pack('ptxonly',[(b'80',source.encode()+b'\0')])


if __name__=='__main__':
    generate()
