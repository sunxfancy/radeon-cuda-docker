# SPDX-License-Identifier: MPL-2.0
"""Offline CuPy CUDA 12 regression checks."""
import runpy
from pathlib import Path

import cupy as cp
import numpy as np

print("NVRTC target", cp.cuda.compiler._get_arch())
a = np.arange(64, dtype=np.float32).reshape(8, 8) / 64
x = cp.asarray(a)
out = cp.empty_like(x)
kernel = cp.RawKernel(
    'extern "C" __global__ void square(float*x, float*y) {'
    'int i=threadIdx.x; y[i]=x[i]*x[i]+2; }', 'square')
kernel((1,), (64,), (x, out))
np.testing.assert_array_equal(out.get(), a * a + 2)
print("PASS NVRTC")
np.testing.assert_allclose((x @ x.T).get(), a @ a.T, atol=1e-5, rtol=1e-4)
print("PASS BLAS")
np.testing.assert_allclose(cp.fft.fft(x).get(), np.fft.fft(a), atol=1e-5, rtol=1e-4)
print("PASS FFT")
cp.random.seed(42)
z = cp.random.random_sample(4096, dtype=cp.float32).get()
assert ((z >= 0) & (z <= 1)).all() and abs(z.mean() - .5) < .03 and abs(z.std() - .289) < .03
print("PASS RNG statistics", z.mean(), z.std())
for script in ("svd.py", "sort.py"):
    runpy.run_path(str(Path(__file__).with_name(script)))
print("PASS CuPy")
