# SPDX-License-Identifier: MPL-2.0
"""CPU checks for error names and lookup routing. No GPU required."""
from pathlib import Path
import ctypes
import os
import sys


def check(hook, provider_dir):
    os.environ["LD_LIBRARY_PATH"] = f"{provider_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    lib = ctypes.CDLL(str(hook), mode=os.RTLD_NOW)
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
