# SPDX-License-Identifier: MPL-2.0
"""Verify CuPy 13 SVD on GPU with NumPy references computed on the host."""
import cupy as cp
import cupyx
import numpy as np

print(cp.__version__, cp.cuda.runtime.getDeviceProperties(0)["name"])
rng = np.random.default_rng(23)
for dtype, tol in [(np.float32, 2e-5), (np.float64, 1e-12)]:
    for shape in [(8, 8), (11, 5), (4, 9)]:
        a = rng.normal(size=shape).astype(dtype)
        if shape == (8, 8):
            a = np.arange(64, dtype=dtype).reshape(shape) / 64
        expected = np.linalg.svd(a, compute_uv=False)
        x = cp.asarray(a)
        with cupyx.errstate(linalg="raise"):
            s = cp.linalg.svd(x, compute_uv=False).get()
            np.testing.assert_allclose(s, expected, rtol=tol, atol=tol)
            print("values", dtype, shape, np.max(abs(s - expected)))
            u, s, vt = (t.get() for t in cp.linalg.svd(x, full_matrices=False))
        np.testing.assert_allclose(s, expected, rtol=tol, atol=tol)
        np.testing.assert_allclose((u * s) @ vt, a, rtol=tol, atol=tol)
        eye = np.eye(len(s))
        np.testing.assert_allclose(u.T @ u, eye, rtol=tol, atol=tol)
        np.testing.assert_allclose(vt @ vt.T, eye, rtol=tol, atol=tol)
        print("reconstructed", dtype, shape, np.max(abs((u * s) @ vt - a)))

# The adapter must reject unsupported methods rather than hand a HIP
# handle to an NVIDIA routine.
from cupy_backends.cuda.libs import cusolver

try:
    cusolver.spotrf_bufferSize(cp.cuda.device.get_cusolver_handle(), 0, 4, x.data.ptr, 4)
except cusolver.CUSOLVERError as error:
    if error.status != 9:
        raise
    print("PASS unsupported method rejected")
else:
    raise AssertionError("unexpected Cholesky support in SVD-only adapter")
