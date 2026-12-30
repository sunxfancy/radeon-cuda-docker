# SPDX-License-Identifier: MPL-2.0
"""Small application checks. Each invocation uses its own CUDA container."""
import ctypes as c
import sys

import numpy as np


def spatial():
    import cudf
    import cuspatial as cs

    def coords(values):
        return cudf.Series(values, dtype="float64")

    points = cs.GeoSeries.from_points_xy(coords([1, 1, 3, 3, .5, 1.5]))
    square = coords([0, 0, 2, 0, 2, 2, 0, 2, 0, 0])
    polygons = cs.GeoSeries.from_polygons_xy(square, [0, 5], [0, 1], [0, 1])
    actual = cs.point_in_polygon(points, polygons).to_numpy().ravel()
    np.testing.assert_array_equal(actual, [True, False, True])
    print("PASS cuSpatial", actual)


def mesh():
    import torch
    from pytorch3d import _C

    verts = torch.tensor([[[-.7, -.7, 1], [.7, -.7, 1], [0, .7, 1]]], device="cuda")
    index = torch.tensor([0], device="cuda")
    face, depth, bary, _ = _C.rasterize_meshes(
        verts, index, index + 1, torch.full_like(index, -1),
        (32, 32), 0., 1, 0, 0, False, False, False)
    torch.cuda.synchronize()
    mask = face.cpu().numpy()[0, :, :, 0] == 0
    y, x = np.mgrid[0:32, 0:32]
    x, y = (15.5 - x) / 16, (15.5 - y) / 16
    expected = (y > -.7) & (2 * np.abs(x) < .7 - y)
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_allclose(depth.cpu().numpy()[0, :, :, 0][mask], 1., atol=1e-5)
    weights = bary.cpu().numpy()[0, :, :, 0][mask]
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-5)
    print("PASS PyTorch3D", torch.__version__, mask.sum())


def arrayfire():
    lib = c.CDLL("libafcuda.so.3")

    def check(status):
        if status:
            error, length = c.c_char_p(), c.c_longlong()
            lib.af_get_last_error(c.byref(error), c.byref(length))
            raise RuntimeError(status, error.value)

    handle = c.c_void_p()
    check(lib.af_init())
    check(lib.af_range(c.byref(handle), 1, (c.c_longlong * 1)(32), 0, 0))
    try:
        check(lib.af_eval(handle))
        data = np.zeros(32, dtype=np.float32)
        check(lib.af_get_data_ptr(c.c_void_p(data.ctypes.data), handle))
        np.testing.assert_array_equal(data, np.arange(32))
        real, imag = c.c_double(), c.c_double()
        check(lib.af_sum_all(c.byref(real), c.byref(imag), handle))
        assert real.value == 496 and imag.value == 0
        print("PASS ArrayFire", real.value)
    finally:
        check(lib.af_release_array(handle))


def voxel():
    from open3d.cuda import pybind as o3d

    assert o3d.core.cuda.is_available()
    _check_voxel(o3d)
    # The cached allocator must free its blocks while driver TLS still exists.
    o3d.core.cuda.release_cache()
    print("PASS Open3D")


def _check_voxel(o3d):
    xyz = o3d.core.Tensor([[0., 0., 0.], [.1, .1, .1], [2., 2., 2.]],
                          dtype=o3d.core.float32, device=o3d.core.Device("CUDA:0"))
    out = o3d.t.geometry.PointCloud(xyz).voxel_down_sample(1.).point.positions
    assert str(out.device) == "CUDA:0"
    values = out.cpu().numpy()
    np.testing.assert_allclose(values[np.argsort(values[:, 0])], [[.05]*3, [2.]*3], atol=1e-6)
    print("Open3D voxel positions", values)


def dali():
    from nvidia.dali import fn, pipeline_def, types

    image = np.fromfile(sys.argv[2], dtype=np.uint8)
    @pipeline_def(batch_size=1, num_threads=1)
    def pipeline(gpu):
        src = fn.external_source(source=lambda: [image], batch=True)
        rgb = fn.decoders.image(src, device="mixed" if gpu else "cpu", output_type=types.RGB)
        return fn.resize(rgb, device="gpu" if gpu else "cpu", resize_x=64, resize_y=64)

    def run(gpu):
        p = pipeline(gpu, device_id=0 if gpu else None)
        p.build()
        out = p.run()[0]
        if gpu:
            assert type(out).__name__ == "TensorListGPU"
            out = out.as_cpu()
        return out.as_array().copy()

    reference = run(False)
    actual = run(True)
    assert actual.shape == reference.shape == (1, 64, 64, 3)
    assert actual.dtype == reference.dtype == np.uint8 and actual.std() > 5
    delta = np.abs(actual.astype(np.int16) - reference)
    print("DALI mixed vs CPU", delta.max(), delta.mean(), np.percentile(delta, 99))
    assert delta.mean() < 1 and delta.max() <= 8
    print("PASS DALI")


if __name__ == "__main__":
    {"dali": dali, "arrayfire": arrayfire, "mesh": mesh, "spatial": spatial, "voxel": voxel}[sys.argv[1]]()
