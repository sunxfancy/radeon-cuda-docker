# SPDX-License-Identifier: MPL-2.0
"""Load a full Blender 4.3 Cycles PTX module and check its filter on CUDA."""
import ctypes as c
import sys

import numpy as np

P = c.c_void_p
cu = c.CDLL("libcuda.so.1")


def check(result):
    if result:
        raise RuntimeError(f"CUDA driver error {result}")


def filter_color(kernel):
    data = np.random.default_rng(7).random((4, 8, 8), dtype="f")
    expected = data.copy()
    expected[:, :, 4:7] *= 3
    expected[:, :, 7] = expected[:, :, 3]
    buffer = P()
    check(cu.cuMemAlloc_v2(c.byref(buffer), c.c_size_t(data.nbytes)))
    try:
        check(cu.cuMemcpyHtoD_v2(buffer, P(data.ctypes.data), c.c_size_t(data.nbytes)))
        args = [buffer] + [c.c_int(i) for i in (0, 0, 8, 4, 0, 8, 8, 3, 0, 4, -1, 4, 0)]
        params = (P * len(args))(*(c.addressof(x) for x in args))
        check(cu.cuLaunchKernel(kernel, 1, 1, 1, 32, 1, 1, 0, None, params, None))
        check(cu.cuCtxSynchronize())
        check(cu.cuMemcpyDtoH_v2(P(data.ctypes.data), buffer, c.c_size_t(data.nbytes)))
        np.testing.assert_allclose(data, expected, rtol=1e-6, equal_nan=False)
        print("Cycles filter", data.size, "max abs", np.abs(data - expected).max())
    finally:
        check(cu.cuMemFree_v2(buffer))


def film_convert(kernel):
    # Blender 4.3 KernelFilmConvert, 24 consecutive 32-bit fields.
    config = np.zeros(24, dtype=np.int32)
    config[1] = 4
    config[7] = -1  # PASS_UNUSED, use the fixed scale
    config.view(np.float32)[14:17] = [.5, 3., 1.5]
    config[20:22] = 4
    src = np.random.default_rng(11).random((4, 8, 4), dtype=np.float32)
    out = np.zeros_like(src)
    dst, buf = P(), P()
    size = c.c_size_t(src.nbytes)
    check(cu.cuMemAlloc_v2(c.byref(buf), size))
    try:
        check(cu.cuMemAlloc_v2(c.byref(dst), size))
        check(cu.cuMemcpyHtoD_v2(buf, P(src.ctypes.data), size))
        check(cu.cuMemcpyHtoD_v2(dst, P(out.ctypes.data), size))
        args = [dst, buf] + [c.c_int(i) for i in (32, 8, 0, 8, 0, 0, 8)]
        params = (P * 10)(config.ctypes.data, *(c.addressof(x) for x in args))
        check(cu.cuLaunchKernel(kernel, 1, 1, 1, 32, 1, 1, 0, None, params, None))
        check(cu.cuCtxSynchronize())
        check(cu.cuMemcpyDtoH_v2(P(out.ctypes.data), dst, size))
        expected = src * np.array([1.5, 1.5, 1.5, .5], dtype=np.float32)
        np.testing.assert_allclose(out, expected, rtol=1e-6, equal_nan=False)
        print("Cycles float4", out.size, "max abs", np.abs(out - expected).max())
    finally:
        if dst.value:
            check(cu.cuMemFree_v2(dst))
        check(cu.cuMemFree_v2(buf))


def main(path, image_only=False):
    check(cu.cuInit(0))
    ctx, module = P(), P()
    check(cu.cuDevicePrimaryCtxRetain(c.byref(ctx), 0))
    check(cu.cuCtxSetCurrent(ctx))
    check(cu.cuModuleLoad(c.byref(module), path.encode()))
    try:
        names = ["filter_color_postprocess", "film_convert_float4"]
        if not image_only:
            names.append("shader_eval_background")
        for name in names:
            kernel = P()
            check(cu.cuModuleGetFunction(c.byref(kernel), module, ("kernel_gpu_" + name).encode()))
            assert kernel.value
            print("lookup", name)
            if name == "filter_color_postprocess":
                filter_color(kernel)
            elif name == "film_convert_float4":
                film_convert(kernel)
    finally:
        check(cu.cuModuleUnload(module))
    print("PASS Cycles module")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] == ["--image-only"])
