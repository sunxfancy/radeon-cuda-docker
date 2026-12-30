# SPDX-License-Identifier: MPL-2.0
"""Run with python grid_histogram.py inside the CUDA-enabled PyTorch container."""
import torch
import torch.nn.functional as F


def check(name, fn, *inputs, tol=0):
    expected = fn(*inputs)
    result = fn(*(value.cuda() for value in inputs))
    torch.cuda.synchronize()
    assert result.is_cuda
    actual = result.cpu()
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    print("PASS", name, "max_abs", (actual - expected).abs().max().item())


def main():
    print(torch.cuda.get_device_name(), torch.__version__)
    torch.manual_seed(42)
    samples = torch.randint(-15, 16, (3, 61)).flatten() + 15
    for name, values in [
        ("random", samples),
        ("single", torch.zeros(513, dtype=torch.long)),
        ("edges", torch.tensor([0, 39] * 129)),
        ("range", torch.arange(127).repeat(4)),
    ]:
        check("bincount/" + name, lambda x: torch.bincount(x, minlength=40), values)

    torch.manual_seed(42)
    image = torch.randn(2, 4, 9, 13)
    grid = torch.rand(2, 7, 11, 2) * 3 - 1.5
    for mode in ("bilinear", "nearest", "bicubic"):
        for padding in ("zeros", "border", "reflection"):
            for align in (False, True):
                def sample(x, g):
                    return F.grid_sample(x, g, mode=mode, padding_mode=padding,
                                         align_corners=align)

                check(f"{mode}/{padding}/align={align}", sample, image, grid,
                      tol=0 if mode == "nearest" else 1e-5)


if __name__ == "__main__":
    main()
