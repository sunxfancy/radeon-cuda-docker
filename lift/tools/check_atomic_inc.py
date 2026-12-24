# SPDX-License-Identifier: MPL-2.0
"""Run atomic_inc.ptx and its SM80 recovery on a CUDA-compatible GPU.

Assemble tests/atomic_inc.ptx with ptxas -arch=sm_80, then use
rcd-het --ptx <cubin> increment to write the recovered PTX.
Pass the recovered PTX path as the only argument to this script.
"""
import ctypes as ct
import struct
import sys
from collections import Counter
from pathlib import Path


def check(cu, name, *args):
    status = getattr(cu, name)(*args)
    if status:
        raise RuntimeError(f"{name} returned {status}")


def handle(cu, name, *args):
    value = ct.c_void_p()
    check(cu, name, ct.byref(value), *args)
    return value


def run(cu, program):
    module = handle(cu, "cuModuleLoadData", program.read_bytes() + b"\0")
    kernel = handle(cu, "cuModuleGetFunction", module, b"increment")
    cases = [
        (7, 15, 1, 1), (15, 15, 1, 1), (19, 15, 1, 1),
        (0, 0, 1, 1), (0xffffffff, 0xffffffff, 1, 1),
        (0, 0xffffffff, 8, 128), (6, 7, 5, 63), (99, 5, 7, 32),
        (1, 0, 4, 32), (0xfffffffe, 0xffffffff, 2, 31),
    ]
    counter = handle(cu, "cuMemAlloc_v2", 4)
    output = handle(cu, "cuMemAlloc_v2", 4 * 1025)
    for start, limit, blocks, threads in cases:
        count = blocks * threads
        expected = []
        current = start
        for _ in range(count):
            expected.append(current)
            current = 0 if current >= limit else current + 1

        for _ in range(3 if count > 1 else 1):
            check(cu, "cuMemcpyHtoD_v2", counter, struct.pack("<I", start), 4)
            check(cu, "cuMemcpyHtoD_v2", output, b"\x99" * (4 * (count + 1)), 4 * (count + 1))
            bound = ct.c_uint32(limit)
            params = (ct.c_void_p * 3)(*(ct.addressof(v) for v in (counter, output, bound)))
            check(cu, "cuLaunchKernel", kernel, blocks, 1, 1, threads, 1, 1, 0, None, params, None)
            check(cu, "cuCtxSynchronize")
            returned = (ct.c_uint32 * (count + 1))()
            final = ct.c_uint32()
            check(cu, "cuMemcpyDtoH_v2", returned, output, ct.sizeof(returned))
            check(cu, "cuMemcpyDtoH_v2", ct.byref(final), counter, 4)
            if (Counter(returned[:-1]) != Counter(expected) or final.value != current
                    or returned[-1] != 0x99999999):
                raise AssertionError((program, start, limit, blocks, threads, final.value, returned[:8]))
    check(cu, "cuMemFree_v2", output)
    check(cu, "cuMemFree_v2", counter)
    check(cu, "cuModuleUnload", module)
    print(f"{program}: {len(cases)} cases passed")


if __name__ == "__main__":
    cu = ct.CDLL("libcuda.so.1")
    check(cu, "cuInit", 0)
    context = handle(cu, "cuDevicePrimaryCtxRetain", 0)
    check(cu, "cuCtxSetCurrent", context)
    for source in (Path(__file__).resolve().parents[1] / "tests/atomic_inc.ptx", Path(sys.argv[1])):
        run(cu, source)
