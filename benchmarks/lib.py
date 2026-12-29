# SPDX-License-Identifier: MPL-2.0
import ctypes as C
import statistics
import sys
import time

import numpy as np

P = C.c_void_p
R = C.byref


def check(code):
    if code:
        raise RuntimeError(code)


hip = C.CDLL("libamdhip64.so")
cu = C.CDLL("libcuda.so.1")
check(cu.cuInit(0))
ctx = P()
check(cu.cuDevicePrimaryCtxRetain(R(ctx), 0))
check(cu.cuCtxSetCurrent(ctx))


def alloc(arr):
    p = P()
    check(hip.hipMalloc(R(p), arr.nbytes))
    check(hip.hipMemcpy(p, P(arr.ctypes.data), arr.nbytes, 1))
    return p


def run(name, fns, out, ref, count, scale):
    times = [[], []]
    for r in range(-2, 9):
        for j in range(2):
            i = j ^ (r & 1)
            check(hip.hipMemset(out, 0, ref.nbytes))
            check(hip.hipDeviceSynchronize())
            start = time.perf_counter()
            for _ in range(count):
                check(fns[i]())
            check(hip.hipDeviceSynchronize())
            sec = (time.perf_counter() - start) / count
            if r >= 0:
                times[i].append(
                    round(sec * 1e6 if name.startswith("fft") else scale / sec, 4)
                )
            if r not in (-2, 8):
                continue
            y = np.empty_like(ref)
            check(hip.hipMemcpy(P(y.ctypes.data), out, y.nbytes, 2))
            np.testing.assert_allclose(y, ref, rtol=1e-4, atol=1e-4)
    print(name, *map(statistics.median, times), times)


if sys.argv[1] == "fft":
    h = C.CDLL("libhipfft.so")
    c = C.CDLL("libcufft.so.11")

    def fft(n):
        batch = 2048
        x = np.zeros((batch, n), np.complex64)
        x[:, 1] = 1 + 1j
        a, b = alloc(x), alloc(x)
        hp, cp = P(), C.c_int()
        check(h.hipfftPlan1d(R(hp), n, 0x29, batch))
        check(c.cufftPlan1d(R(cp), n, 0x29, batch))
        run(
            "fft" + str(n),
            [
                lambda: h.hipfftExecC2C(hp, a, b, -1),
                lambda: c.cufftExecC2C(cp, a, b, -1),
            ],
            b,
            np.fft.fft(x).astype(np.complex64),
            100,
            1e-6,
        )

    for size in (512, 4096):
        fft(size)
    sys.exit(0)
h = C.CDLL("librocblas.so")
c = C.CDLL("libcublas.so.12")
hp, cp = P(), P()
check(h.rocblas_create_handle(R(hp)))
check(c.cublasCreate_v2(R(cp)))
one, zero = R(C.c_float(1)), R(C.c_float(0))


# rocBLAS datatype and cudaDataType_t enum values, respectively.
def gemm(dt, rt, ct, n):
    print("begin", dt, n)

    def cast(x):
        if dt == "bf16":
            return (x.view(np.uint32) >> 16).astype(np.uint16)
        return x.astype(np.float16 if ct == 2 else np.float32)

    rng = np.random.default_rng(57)
    x = rng.integers(-1, 2, (n, n)).astype(np.float32)
    y = rng.integers(-1, 2, (n, n)).astype(np.float32)
    ref = cast(y @ x)
    a, b, d = alloc(cast(x)), alloc(cast(y)), alloc(ref)
    run(
        dt + str(n),
        [
            lambda: h.rocblas_gemm_ex(
                hp,
                111,
                111,
                n,
                n,
                n,
                one,
                a,
                rt,
                n,
                b,
                rt,
                n,
                zero,
                d,
                rt,
                n,
                d,
                rt,
                n,
                151,
                0,
                0,
                0,
            ),
            lambda: c.cublasGemmEx(
                cp, 0, 0, n, n, n, one, a, ct, n, b, ct, n, zero, d, ct, n, 68, -1
            ),
        ],
        d,
        ref,
        500 if n == 1024 else 24,
        2 * n**3 * 1e-12,
    )
    for p in (a, b, d):
        check(hip.hipFree(p))


for dt, rt, ct in [("fp16", 150, 2), ("bf16", 168, 14), ("fp32", 151, 0)]:
    for n in [1024, 4096]:
        gemm(dt, rt, ct, n)
