# SPDX-License-Identifier: MPL-2.0
"""Exercise the statically linked Thrust extension, including duplicate keys."""
import cupy as cp
import numpy as np

print(cp.__version__, cp.cuda.runtime.getDeviceProperties(0)["name"])
rng = np.random.default_rng(23)
cases = [
    -np.arange(64, dtype=np.float32).reshape(8, 8) / 64,
    rng.integers(-10, 11, size=(3, 73), dtype=np.int32),
    rng.standard_normal(513).astype(np.float64),
]
for a in cases:
    result = cp.sort(cp.asarray(a))
    cp.cuda.runtime.deviceSynchronize()
    np.testing.assert_array_equal(result.get(), np.sort(a))
    print("PASS sort", a.dtype, a.shape)
