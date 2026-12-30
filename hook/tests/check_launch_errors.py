# SPDX-License-Identifier: MPL-2.0
"""CPU-only tests with register.so preloaded before the fake runtime."""
import ctypes as c
import os
import threading


class Dim3(c.Structure):
    _fields_ = [(axis, c.c_uint) for axis in "xyz"]


api = c.CDLL(None)
assert api.cudaFuncSetAttribute(None, 8, 49152) == 0
assert api.cudaFuncSetAttribute(None, 8, -1) == 1
sync_result = c.c_int.in_dll(api, "sync_result")
seen_stream = c.c_void_p.in_dll(api, "seen_stream")
seen_event = c.c_void_p.in_dll(api, "seen_event")
api.cudaStreamQuery_ptsz.argtypes = [c.c_void_p]
api.cudaEventRecord_ptsz.argtypes = [c.c_void_p, c.c_void_p]
for stream in (None, 1, 2, 0x123456789):
    sync_result.value = 600
    assert api.cudaStreamQuery_ptsz(stream) == 600
    assert seen_stream.value == (stream or 2)
    sync_result.value = 400
    assert api.cudaEventRecord_ptsz(123, stream) == 400
    assert seen_stream.value == (stream or 2) and seen_event.value == 123
sync_result.value = 0
api.cudaLaunchKernel.argtypes = [
    c.c_void_p, Dim3, Dim3, c.c_void_p, c.c_size_t, c.c_void_p
]


def fail():
    # The driver cannot represent a shared memory size above UINT32_MAX.
    assert api.cudaLaunchKernel(None, Dim3(), Dim3(), None, 1 << 32, None) == 1
    assert api.cudaPeekAtLastError() == 1


os.environ.pop("RCD_STRICT_ERRORS", None)
fail()
assert api.cudaDeviceSynchronize() == 0
assert api.cudaGetLastError() == 1
os.environ["RCD_STRICT_ERRORS"] = "1"
fail()
other = []
t = threading.Thread(target=lambda: other.append(api.cudaDeviceSynchronize()))
t.start()
t.join()
assert other == [0]
sync_result.value = 700
assert api.cudaDeviceSynchronize() == 700
sync_result.value = 0
assert api.cudaDeviceSynchronize() == 1
assert api.cudaDeviceSynchronize() == 0
assert api.cudaGetLastError() == 1
assert api.cudaGetLastError() == 0
fail()
assert api.cudaGetLastError() == 1
assert api.cudaDeviceSynchronize() == 0
