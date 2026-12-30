# SPDX-License-Identifier: MPL-2.0
"""Synchronized numerical checks for CUDA 12.4 on the Radeon runtime."""
import torch as t


def check(name, ref, result, tol=0):
    assert result.is_cuda and not ref.is_cuda
    t.cuda.synchronize()
    actual = result.cpu()
    print(name, tuple(actual.shape), "max_abs", (actual - ref).abs().max().item())
    t.testing.assert_close(actual, ref, atol=tol, rtol=0)
    print("PASS", name)


def quantized():
    for m, n, k in [(8, 32, 128), (16, 64, 256)]:
        q = t.randint(0, 16, (n, k), dtype=t.uint8)
        packed = (q[:, ::2] << 4) | q[:, 1::2]
        weight = t._convert_weight_to_int4pack(packed.cuda(), 8)
        x = t.randn(m, k, dtype=t.bfloat16)
        sz = t.zeros(k // 128, n, 2, dtype=t.bfloat16)
        sz[:, :, 0] = 0.125
        if k > 128:
            sz[1, :, 0] = 0.25
            sz[0, ::2, 1] = -0.5
        scale, zero = sz.transpose(0, 1).float().repeat_interleave(128, 1).unbind(-1)
        ref = x.float() @ ((q.float() - 8) * scale + zero).T
        out = t._weight_int4pack_mm(x.cuda(), weight, 128, sz.cuda())
        check("int4", ref.bfloat16(), out, 0.05)

    for m, n, k in [(32, 48, 64), (64, 32, 128)]:
        x = t.randint(-128, 128, (m, k), dtype=t.int8)
        w = t.randint(-128, 128, (n, k), dtype=t.int8)
        check("int8", x.int() @ w.int().T, t._int_mm(x.cuda(), w.cuda().T))


def sparse():
    for rows, cols in [(4, 5), (67, 47)]:
        a = t.zeros(rows, cols)
        if rows == 4:
            a[0, 0], a[0, 3], a[2, 2], a[3, 1], a[3, 4] = 2, -1, 3, 4, -2
        else:
            a[::2] = t.randn_like(a[::2])
        csr = a.to_sparse_csr()
        gpu = t.sparse_csr_tensor(csr.crow_indices().int().cuda(),
                                  csr.col_indices().int().cuda(),
                                  csr.values().cuda(), size=a.shape)
        for n in (1, 7):
            x = t.randn(cols, n)
            check("csr", a @ x, t.sparse.mm(gpu, x.cuda()), 2e-5)


def spectral():
    for dtype, tol in [(t.float32, 1e-4), (t.float64, 1e-10)]:
        x = t.sin(2 * t.pi * 1000 * t.arange(1024, dtype=dtype) / 16000)
        y = t.fft.rfft(x.cuda())
        check("rfft", t.fft.rfft(x), y, tol)
        assert y.cpu().abs().argmax().item() == 64
        check("irfft", x, t.fft.irfft(y), tol)
        z = t.complex(x, x.flip(0)).reshape(4, 256)
        check("fft", t.fft.fft(z), t.fft.fft(z.cuda()), tol)
        window = t.hann_window(256, dtype=dtype)
        check("stft", t.stft(x, 256, 64, window=window, center=False, return_complex=True),
              t.stft(x.cuda(), 256, 64, window=window.cuda(), center=False, return_complex=True), tol)


if __name__ == "__main__":
    print(t.cuda.get_device_name(), t.__version__)
    for suite in (quantized, sparse, spectral):
        t.manual_seed(42)
        suite()
