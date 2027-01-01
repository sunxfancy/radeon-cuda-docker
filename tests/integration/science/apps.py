# SPDX-License-Identifier: MPL-2.0
import sys
import numpy as np


def dynamics(platform):
    import openmm as mm
    from openmm import unit
    system = mm.System()
    bonds = mm.HarmonicBondForce()
    for i in range(64):
        system.addParticle(39.9)
        if i:
            bonds.addBond(i-1, i, 0.2, 5000)
    system.addForce(bonds)
    integrator = mm.VerletIntegrator(0.002)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform))
    print(ctx.getPlatform().getName())
    ctx.setPositions([mm.Vec3(i*0.21, 0, 0) for i in range(64)])
    ctx.setVelocities([mm.Vec3(0, 0, 0)]*64)
    integrator.step(100)
    state = ctx.getState(positions=True, energy=True)
    x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    e = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    print("potential kJ/mol", e, "first x", x[0, 0])
    return x, e


def tomography(cuda):
    import astra
    if cuda:
        print(astra.get_gpu_info())
    vg = astra.create_vol_geom(64, 64)
    pg = astra.create_proj_geom("parallel", 1., 96, np.linspace(0, np.pi, 180, endpoint=False))
    y, x = np.mgrid[-32:32, -32:32]+0.5
    disk = (x*x+y*y < 16**2).astype(np.float32)
    sino = astra.data2d.create("-sino", pg)
    vol = astra.data2d.create("-vol", vg, disk)
    rec = astra.data2d.create("-vol", vg)
    projector = None if cuda else astra.create_projector("linear", pg, vg)
    for name, key, obj in [("FP_CUDA", "VolumeDataId", vol),
                           ("FBP_CUDA", "ReconstructionDataId", rec)]:
        cfg = astra.astra_dict(name if cuda else name.removesuffix("_CUDA"))
        if not cuda:
            cfg["ProjectorId"] = projector
        cfg.update({"ProjectionDataId": sino, key: obj})
        algo = astra.algorithm.create(cfg)
        astra.algorithm.run(algo)
        astra.algorithm.delete(algo)
        if name == "FP_CUDA":
            err = np.max(abs(astra.data2d.get(sino).sum(axis=1)/disk.sum()-1))
            print("max mass error", err)
            assert err < 0.02
    err = np.linalg.norm(astra.data2d.get(rec)-disk)/np.linalg.norm(disk)
    print("relative reconstruction L2", err)
    assert err < 0.2
    path = "/tmp/astra-reference.npz"
    outputs = dict(projection=astra.data2d.get(sino), reconstruction=astra.data2d.get(rec))
    if not cuda:
        np.savez(path, **outputs)
    else:
        with np.load(path) as reference:
            for key, value in outputs.items():
                delta = np.linalg.norm(value-reference[key]) / np.linalg.norm(reference[key])
                print(key, "relative L2 vs CPU", delta)
                assert delta < (0.01 if key == "projection" else 0.1)


if sys.argv[1] == "openmm":
    a, b = dynamics("Reference")
    c, d = dynamics("CUDA")
    print("max position error nm", np.max(abs(a-c)))
    np.testing.assert_allclose(a, c, atol=2e-4, rtol=0, equal_nan=False)
    np.testing.assert_allclose(b, d, atol=0.002, equal_nan=False)
elif sys.argv[1] in ("astra", "astra-cpu"):
    tomography(sys.argv[1] == "astra")
else:
    raise ValueError(sys.argv[1])
