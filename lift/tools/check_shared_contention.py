# SPDX-License-Identifier: MPL-2.0
"""Check shared_contention.ptx and its SM80 lift. Pass the lifted PTX path."""
import ctypes as ct
import struct
import sys
from pathlib import Path

from check_atomic_inc import check, handle


def run(cu, source):
    module = handle(cu, "cuModuleLoadData", source.read_bytes() + b"\0")
    entry = handle(cu, "cuModuleGetFunction", module, b"shared_contention")
    total_size = 272 + 32
    output = handle(cu, "cuMemAlloc_v2", total_size)
    params = (ct.c_void_p * 1)(ct.addressof(output))
    sentinel = b"\xa5" * total_size
    for threads in (1, 17, 32, 47, 64):
        for _ in range(3):
            check(cu, "cuMemcpyHtoD_v2", output, sentinel, total_size)
            check(cu, "cuLaunchKernel", entry, 1, 1, 1, threads, 1, 1, 0, None, params, None)
            check(cu, "cuCtxSynchronize")
            data = ct.create_string_buffer(total_size)
            check(cu, "cuMemcpyDtoH_v2", data, output, total_size)
            old = struct.unpack_from(f"<{threads}f", data.raw)
            totals = struct.unpack_from("<2f2I", data.raw, 256)
            for group in range(2):
                expected = list(range(len(old[group::2])))
                assert sorted(old[group::2]) == expected
                assert totals[group] == totals[group + 2] == len(expected)
            assert data.raw[threads * 4:256] == sentinel[threads * 4:256]
            assert data.raw[272:] == sentinel[272:]
    check(cu, "cuMemFree_v2", output)
    check(cu, "cuModuleUnload", module)
    print(f"{source}: 15 launches passed")


if __name__ == "__main__":
    cu = ct.CDLL("libcuda.so.1")
    check(cu, "cuInit", 0)
    check(cu, "cuCtxSetCurrent", handle(cu, "cuDevicePrimaryCtxRetain", 0))
    for path in (Path(__file__).resolve().parents[1] / "tests/shared_contention.ptx", Path(sys.argv[1])):
        run(cu, path)
