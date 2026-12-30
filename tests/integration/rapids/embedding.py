# SPDX-License-Identifier: MPL-2.0
"""Small offline UMAP smoke test. Check cluster separation, not exact coordinates."""
import os

import cupy as cp
import numpy as np
from cuml.manifold import UMAP

init = os.environ["UMAP_INIT"]
x = np.random.default_rng(42).normal(size=(48, 6)).astype("f") * .01
x[24:] += 3
data = cp.asarray(x)
embedding = UMAP(init=init, n_neighbors=5, n_epochs=30, random_state=42,
                 output_type="cupy").fit_transform(data)
cp.cuda.runtime.deviceSynchronize()
assert isinstance(embedding, cp.ndarray)
z = embedding.get()
assert z.shape == (48, 2) and np.isfinite(z).all()
left, right = np.split(z, 2)
distance = np.linalg.norm(left.mean(0) - right.mean(0))
spread = max(left.std(0).mean(), right.std(0).mean())
print(init, z.shape, "centroid distance", distance, "spread", spread)
assert distance > spread > 0
print("PASS UMAP", init)
