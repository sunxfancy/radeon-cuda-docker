# SPDX-License-Identifier: MPL-2.0
"""Run with the official Isaac Sim container's /isaac-sim/python.sh."""

import ctypes

from isaacsim import SimulationApp


def check_cuda_device():
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    device = ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    for call, args in (
        (driver.cuInit, (0,)),
        (driver.cuDeviceGetCount, (ctypes.byref(count),)),
    ):
        status = call(*args)
        if status:
            raise RuntimeError(f"{call.__name__} returned CUDA status {status}")
    if count.value < 1:
        raise RuntimeError("CUDA reported no devices")
    if driver.cuDeviceGet(ctypes.byref(device), 0) or driver.cuDeviceGetName(
        name, len(name), device
    ):
        raise RuntimeError("Unable to identify CUDA device 0")
    print(f"CUDA device 0: {name.value.decode(errors='replace')}", flush=True)


check_cuda_device()

app = SimulationApp({"headless": True})
try:
    import omni.usd
    from pxr import Gf, UsdGeom, UsdPhysics
    import omni.timeline
    import warp as wp

    @wp.kernel
    def square_indices(values: wp.array(dtype=wp.int32)):
        i = wp.tid()
        values[i] = i * i

    values = wp.zeros(64, dtype=wp.int32, device="cuda:0")
    wp.launch(square_indices, dim=64, inputs=[values], device="cuda:0")
    if values.numpy().tolist() != [i * i for i in range(64)]:
        raise RuntimeError("Warp CUDA kernel returned incorrect values")
    print("Warp CUDA kernel passed on cuda:0", flush=True)

    stage = omni.usd.get_context().get_stage()
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    cube = UsdGeom.Cube.Define(stage, "/World/Probe")
    cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 10))
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(120):
        app.update()
    height = cube.ComputeLocalToWorldTransform(0).ExtractTranslation()[2]
    if not height < 9.9:
        raise RuntimeError(f"Rigid body failed to fall: z={height}")
    print(f"Isaac Sim physics smoke passed: z={height}", flush=True)
except BaseException:
    import traceback

    traceback.print_exc()
    app.close(exit_code=1)
    raise
app.close()
