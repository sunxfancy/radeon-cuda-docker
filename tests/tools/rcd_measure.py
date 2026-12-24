# SPDX-License-Identifier: MPL-2.0
"""Synchronous batch benchmark. Each call returns a host array."""
import json
from time import perf_counter_ns
import numpy as np


def measure(name, version, run, ref, atol=1e-3, rtol=1e-4):
    if not np.isfinite(ref).all():
        raise ValueError("invalid reference")
    times = []
    error = 0.
    for i in range(25):
        start = perf_counter_ns()
        y = run()
        ms = (perf_counter_ns()-start)/1e6
        if i >= 5:
            times.append(ms)
        np.testing.assert_allclose(y, ref, atol=atol, rtol=rtol, equal_nan=False)
        np.testing.assert_array_equal(y.argmax(1), ref.argmax(1))
        error = max(error, float(abs(y-ref).max()))
    print("BENCH", json.dumps(dict(model=name, version=version, batch=len(ref),
          warmup=5, iterations=len(times), max_error=error, top1=ref.argmax(1).tolist(),
          p50_ms=float(np.percentile(times,50)), p95_ms=float(np.percentile(times,95)),
          images_s=len(ref)*1000/np.mean(times), samples_ms=times)), flush=True)
