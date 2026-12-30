# SPDX-License-Identifier: MPL-2.0
"""CPU checks for error names and lookup routing. No GPU required."""
from pathlib import Path
import ctypes
import os
import sys


def check(hook, provider_dir):
    os.environ["LD_LIBRARY_PATH"] = f"{provider_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    lib = ctypes.CDLL(str(hook), mode=os.RTLD_NOW)
    ptr = ctypes.c_void_p
    class Config(ctypes.Structure):
        _fields_ = [("dims", ctypes.c_uint * 7), ("stream", ptr),
                    ("attrs", ptr), ("count", ctypes.c_uint)]

    seen = ptr.in_dll(lib, "last_stream")
    state = ptr()
    create = lib.cuLinkCreate_v2
    create.argtypes = [ctypes.c_uint, ptr, ptr, ctypes.POINTER(ptr)]
    os.environ.pop("RCD_SINGLE_PTX", None)
    assert create(0, None, None, ctypes.byref(state)) == 801
    os.environ["RCD_SINGLE_PTX"] = "1"
    assert create(0, None, None, ctypes.byref(state)) == 0
    add = lib.cuLinkAddData_v2
    add.argtypes = [ptr, ctypes.c_int, ptr, ctypes.c_size_t, ptr, ctypes.c_uint, ptr, ptr]
    image = ptr()
    length = ctypes.c_size_t()
    ptx = b".version 8.0\n.common .global .align 8 .u64 _ZN08NumbaEnvX;\n.visible .entry test(){ret;}"
    assert add(state, 0, ptx, len(ptx), None, 0, None, None) == 801
    assert add(state, 1, ptx, len(ptx), None, 0, None, None) == 0
    assert add(state, 1, ptx, len(ptx), None, 0, None, None) == 801
    assert lib.cuLinkComplete(state, ctypes.byref(image), ctypes.byref(length)) == 0
    assert ctypes.string_at(image, length.value) == ptx.replace(b".common", b".visible") + b"\0"
    assert lib.cuLinkDestroy(state) == 0
    del os.environ["RCD_SINGLE_PTX"]
    lib.cuStreamSynchronize_ptsz.argtypes = [ptr]
    lib.cuLaunchKernelEx_ptsz.argtypes = [ctypes.POINTER(Config), ptr, ptr, ptr]
    for stream in (None, 1, 2, 0x123456789):
        seen.value = None
        assert lib.cuStreamSynchronize_ptsz(stream) == 600
        assert seen.value == (stream or 2)
        seen.value = None
        config = Config(stream=stream)
        assert lib.cuLaunchKernelEx_ptsz(ctypes.byref(config), None, None, None) == 701
        assert config.stream == stream
        assert seen.value == (stream or 2)
    lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.cuGetErrorName.restype = ctypes.c_int
    name = ctypes.c_char_p()
    rc = lib.cuGetErrorName(0, ctypes.byref(name))
    assert rc == 0, rc
    assert name.value == b"CUDA_SUCCESS"
    assert lib.cuGetErrorName(801, ctypes.byref(name)) == 0
    assert name.value == b"CUDA_ERROR_NOT_SUPPORTED"
    assert lib.cuGetErrorName(12345, ctypes.byref(name)) == 1
    assert name.value is None
    assert lib.cuGetErrorName(1, None) == 1
    print("PASS error names")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: check_common.py HOOK PROVIDER_DIR")
    check(Path(sys.argv[1]), Path(sys.argv[2]))
