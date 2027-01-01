# SPDX-License-Identifier: MPL-2.0
"""Parallel-beam 3D CT on an asymmetric phantom, with analytic axis checks."""
import sys

import astra
import numpy as np

n = int(sys.argv[1])
scale = n // 32
width = 48 * scale
z, y, x = np.ogrid[:n, :n, :n]
phantom = (((x-13*scale)**2 + (y-16*scale)**2 + (z-17*scale)**2) < (9*scale)**2).astype(np.float32)
phantom[5*scale:11*scale, 7*scale:13*scale, 21*scale:26*scale] = 0.75
angles = np.linspace(0, np.pi, width, endpoint=False)
vg = astra.create_vol_geom(n, n, n)
pg = astra.create_proj_geom("parallel3d", 1., 1., n, width, angles)
vol = astra.data3d.create("-vol", vg, phantom)
sino = astra.data3d.create("-sino", pg)
rec = astra.data3d.create("-vol", vg)
print(astra.get_gpu_info(), "parallel", n, len(angles), width)


def run(name, key, obj, steps):
    config = astra.astra_dict(name)
    config.update({"ProjectionDataId": sino, key: obj})
    algo = astra.algorithm.create(config)
    try:
        astra.algorithm.run(algo, steps)
    finally:
        astra.algorithm.delete(algo)


try:
    run("FP3D_CUDA", "VolumeDataId", vol, 1)
    data = astra.data3d.get(sino)
    assert data.shape == (n, len(angles), width)
    error = np.max(abs(data.sum(axis=(0, 2)) / phantom.sum() - 1))
    print("3D projection max relative mass error", error)
    np.testing.assert_allclose(data[:, 0], np.pad(phantom.sum(axis=1), ((0, 0), (8*scale, 8*scale))), atol=1e-3)
    assert error < 0.02
    run("SIRT3D_CUDA", "ReconstructionDataId", rec, 20)
    result = astra.data3d.get(rec)
    assert result.shape == phantom.shape
    relative = np.linalg.norm(result - phantom) / np.linalg.norm(phantom)
    print("SIRT3D relative L2", relative)
    assert relative < 0.35
finally:
    astra.data3d.delete([vol, sino, rec])
