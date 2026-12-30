# SPDX-License-Identifier: MPL-2.0
"""Validate the preloaded cuBLAS hook against real strided GPU arrays."""
import ctypes as c

import cupy as cp
import numpy as np


def check(status):
    if status:
        raise RuntimeError(f"cuBLAS returned {status}")


blas = c.CDLL(None)
ptr = c.c_void_p
cp.cuda.runtime.free(0)
handle = ptr()
check(blas.cublasCreate_v2(c.byref(handle)))
try:
    for stream in (cp.cuda.Stream.null, cp.cuda.Stream.ptds, cp.cuda.Stream(non_blocking=True)):
        with stream:
            check(blas.cublasSetStream_v2(handle, ptr(stream.ptr)))
            actual = ptr()
            check(blas.cublasGetStream_v2(handle, c.byref(actual)))
            assert (actual.value or 0) == stream.ptr
            for mode in (0, 1):
                check(blas.cublasSetPointerMode_v2(handle, mode))
                x = cp.asarray([3, 99, 4], dtype=cp.float32)
                alpha = cp.asarray([-2], dtype=cp.float32) if mode else c.c_float(-2)
                norm = cp.zeros(1, dtype=cp.float32) if mode else c.c_float()
                dot = cp.zeros(1, dtype=cp.float32) if mode else c.c_float()
                extended = cp.zeros(1, dtype=cp.float32) if mode else c.c_float()
                y = cp.asarray([1, 2], dtype=cp.float32)
                check(blas.cublasSdot_v2(handle, 2, ptr(x.data.ptr), 2, ptr(y.data.ptr), 1,
                                         ptr(dot.data.ptr) if mode else c.byref(dot)))
                check(blas.cublasDotEx(handle, 2, ptr(x.data.ptr), 0, 2, ptr(y.data.ptr), 0, 1,
                                       ptr(extended.data.ptr) if mode else c.byref(extended), 0, 0))
                check(blas.cublasSaxpy_v2(handle, 2, ptr(alpha.data.ptr) if mode else c.byref(alpha),
                                          ptr(x.data.ptr), 2, ptr(y.data.ptr), 1))
                check(blas.cublasSnrm2_v2(handle, 2, ptr(x.data.ptr), 2,
                                          ptr(norm.data.ptr) if mode else c.byref(norm)))
                check(blas.cublasSscal_v2(handle, 2, ptr(alpha.data.ptr) if mode else c.byref(alpha),
                                         ptr(x.data.ptr), 2))
                stream.synchronize()
                assert (norm.get()[0] if mode else norm.value) == 5
                assert (dot.get()[0] if mode else dot.value) == 11
                assert (extended.get()[0] if mode else extended.value) == 11
                np.testing.assert_array_equal(y.get(), [-5, -6])
                matrix = cp.arange(1, 7, dtype=cp.float32).reshape(2, 3).T
                scalar = ptr(alpha.data.ptr) if mode else c.byref(alpha)
                zero = cp.zeros(1, dtype=cp.float32) if mode else c.c_float()
                transposed = cp.empty((3, 2), dtype=cp.float32)
                check(blas.cublasSgeam(handle, 1, 0, 2, 3, scalar, ptr(matrix.data.ptr), 3,
                                       ptr(zero.data.ptr) if mode else c.byref(zero), None, 2,
                                       ptr(transposed.data.ptr), 2))
                stream.synchronize()
                np.testing.assert_array_equal(transposed.get(), -2 * matrix.get())
                for trans in (0, 1):
                    a = matrix.T if trans else matrix
                    source = cp.arange(1, a.shape[1] + 1, dtype=cp.float32)
                    result = cp.ones(a.shape[0], dtype=cp.float32)
                    check(blas.cublasSgemv_v2(handle, trans, 3, 2, scalar, ptr(matrix.data.ptr),
                                              3, ptr(source.data.ptr), 1, scalar, ptr(result.data.ptr), 1))
                    stream.synchronize()
                    np.testing.assert_array_equal(result.get(), -2 * (a.get() @ source.get() + 1))
                np.testing.assert_array_equal(x.get(), [-6, 99, -8])
                print("PASS", stream.ptr, mode)
finally:
    check(blas.cublasDestroy_v2(handle))
