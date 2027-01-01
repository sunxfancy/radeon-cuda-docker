# SPDX-License-Identifier: MPL-2.0
"""Full circular cone-beam scan of an asymmetric sphere and block."""
import sys
import astra
import numpy as np

n = int(sys.argv[1])
z, y, x = np.ogrid[:n, :n, :n]
phantom = ((x-n*0.41)**2 + (y-n*0.5)**2 + (z-n*0.54)**2 < (0.28*n)**2).astype(np.float32)
phantom[n//6:n//3, n//4:3*n//8, 2*n//3:4*n//5] = 0.75
angles = np.linspace(0, 2*np.pi, 2*n, endpoint=False)
vg = astra.create_vol_geom(n, n, n)
width = 3*n//2
pg = astra.create_proj_geom("cone", 1.5, 1.5, width, width, angles, 4*n, 2*n)
vol = astra.data3d.create("-vol", vg, phantom)
sino = astra.data3d.create("-sino", pg)
rec = astra.data3d.create("-vol", vg)
print(astra.get_gpu_info(), "cone", n, len(angles), width)
try:
    for name, key, obj in [("FP3D_CUDA", "VolumeDataId", vol), ("FDK_CUDA", "ReconstructionDataId", rec)]:
        config = astra.astra_dict(name)
        config.update({"ProjectionDataId": sino, key: obj})
        algo = astra.algorithm.create(config)
        try:
            astra.algorithm.run(algo)
        finally:
            astra.algorithm.delete(algo)
        if obj == vol:
            data = astra.data3d.get(sino)
            assert data.shape == (width, len(angles), width)
            print("projection range", data.min(), data.max())
            assert 0 <= data.min() and 0.5*n < data.max() < 0.65*n
            del data
    result = astra.data3d.get(rec)
    relative = np.linalg.norm(result - phantom)/np.linalg.norm(phantom)
    print("FDK relative L2", relative, "range", result.min(), result.max())
    assert relative < 0.3
finally:
    astra.data3d.delete([vol, sino, rec])
