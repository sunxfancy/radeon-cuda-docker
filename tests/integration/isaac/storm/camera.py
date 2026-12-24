# SPDX-License-Identifier: MPL-2.0
"""Manual offscreen Hydra Storm camera test for the stock Isaac Sim 6.0.1 image."""

import ctypes
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdImagingGL

SIZE = 256


def main():
    stage = Usd.Stage.CreateInMemory()
    for path, x, y, radius, rgb in [
        ("/Large", -0.65, 0, 0.9, (0.12, 0.55, 0.84)),
        ("/Small", 0.9, -0.3, 0.53, (0.94, 0.35, 0.16)),
    ]:
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.CreateRadiusAttr(radius)
        sphere.AddTranslateOp().Set((x, y, 0))
        sphere.CreateDisplayColorAttr([rgb])

    camera = UsdGeom.Camera.Define(stage, "/Camera")
    translation = camera.AddTranslateOp()
    camera.CreateFocalLengthAttr(32)
    engine = UsdImagingGL.Engine()
    backend = engine.GetRendererHgiDisplayName()
    plugin = engine.GetCurrentRendererId()
    if (backend, plugin) != ("Vulkan", "HdStormRendererPlugin"):
        raise RuntimeError(f"Unexpected renderer: {plugin} / {backend}")

    bridge = ctypes.PyDLL("/tmp/hgib/aov.so")
    bridge.configure_offscreen.argtypes = [ctypes.py_object, ctypes.c_int]
    bridge.configure_offscreen.restype = None
    bridge.read_color.argtypes = [ctypes.py_object, ctypes.c_int]
    bridge.read_color.restype = ctypes.py_object
    bridge.configure_offscreen(engine, SIZE)
    engine.SetRenderViewport(Gf.Vec4d(0, 0, SIZE, SIZE))
    if not engine.SetRendererAov("color"):
        raise RuntimeError("Storm did not accept the color AOV")
    params = UsdImagingGL.RenderParams()
    params.enableLighting = False
    params.clearColor = Gf.Vec4f(0.03, 0.05, 0.08, 1)

    def render(x):
        translation.Set((x, 0, 7))
        frustum = camera.GetCamera(Usd.TimeCode.Default()).frustum
        engine.SetCameraState(frustum.ComputeViewMatrix(), frustum.ComputeProjectionMatrix())
        for _ in range(3):
            engine.Render(stage.GetPseudoRoot(), params)
        data = bridge.read_color(engine, SIZE)
        pixels = np.frombuffer(data, np.float16).reshape(SIZE, SIZE, 4)
        if not np.isfinite(pixels).all():
            raise RuntimeError("Non-finite pixels in the color AOV")
        return np.rint(np.clip(pixels[::-1], 0, 1) * 255).astype(np.uint8)

    def blue_center(frame):
        red, green, blue = frame[:, :, :3].transpose(2, 0, 1)
        y, x = np.where((blue > 100) & (red < 80) & (green > 70))
        if len(y) < 100 or np.count_nonzero((red > 150) & (blue < 100)) < 100:
            raise RuntimeError("Expected both colored objects in the camera frame")
        return x.mean()

    frame = render(0)
    shift = blue_center(frame) - blue_center(render(0.5))
    if shift < 5:
        raise RuntimeError(f"Camera translation shifted the sphere by only {shift:.2f} pixels")
    output = Path("/out/storm-vulkan.png")
    Image.fromarray(frame).save(output)
    print(f"{plugin} / {backend}: {SIZE}x{SIZE}, shift {shift:.2f} px, saved {output}", flush=True)


if __name__ == "__main__":
    main()
