# SPDX-License-Identifier: MPL-2.0
"""Offline application checks for the optional software texture interposer."""
import sys

import numpy as np


def sift():
    import pycolmap

    assert pycolmap.has_cuda
    image = np.random.default_rng(42).random((256, 256), dtype=np.float32)
    extractor = pycolmap.Sift(device=pycolmap.Device.cuda)

    def features(pixels):
        keys, desc = extractor.extract(pixels)
        assert len(keys) >= 25 and desc.shape == (len(keys), 128)
        assert np.isfinite(keys).all() and np.isfinite(desc).all()
        assert (keys[:, 2] > 0).all()
        assert (np.linalg.norm(desc, axis=1) > 0).all()
        return keys[:, :2].copy(), desc.astype(np.float32)

    points, vectors = features(image)
    shifted, other = features(np.roll(image, 8, axis=1))
    match = ((vectors[:, None] - other[None]) ** 2).sum(axis=2).argmin(axis=1)
    interior = ((points > 32) & (points < 224)).all(axis=1)
    residual = shifted[match] - points - [8, 0]
    good = np.linalg.norm(residual[interior], axis=1) < 1
    print("SIFT", len(points), len(shifted), "translation inliers", good.sum(), len(good))
    assert len(good) >= 20 and good.mean() > .75


def tomography():
    import astra

    assert astra.use_cuda()
    volume = astra.create_vol_geom(32, 32)
    angles = np.linspace(0, np.pi, 32, endpoint=False)
    geometry = astra.create_proj_geom("parallel", 1., 48, angles)
    image = np.zeros((32, 32), dtype=np.float32)
    image[8:24, 8:24] = 1
    projector = astra.create_projector("cuda", geometry, volume)
    sid, sino = astra.create_sino(image, projector)
    assert sino.shape == (32, 48) and np.isfinite(sino).all()
    expected = np.pad(image.sum(axis=0), 8)
    for i in (0, 16):
        np.testing.assert_allclose(sino[i], expected, atol=1e-3)
    mass_error = np.max(np.abs(sino.sum(axis=1) - image.sum())) / image.sum()
    oid = astra.data2d.create("-vol", volume)
    cfg = astra.astra_dict("SIRT_CUDA")
    cfg.update(ProjectionDataId=sid, ReconstructionDataId=oid)
    algorithm = astra.algorithm.create(cfg)
    astra.algorithm.run(algorithm, 5)
    rec = astra.data2d.get(oid)
    error = np.mean((rec - image) ** 2)
    print("SIRT", sino.shape, "relative mass error", mass_error, "MSE", error)
    assert mass_error < .02 and error < .05
    astra.algorithm.delete(algorithm)
    astra.data2d.delete([oid, sid])
    astra.projector.delete(projector)


if __name__ == "__main__":
    {"sift": sift, "astra": tomography}[sys.argv[1]]()
