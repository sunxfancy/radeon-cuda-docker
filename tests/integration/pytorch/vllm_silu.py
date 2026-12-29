# SPDX-License-Identifier: MPL-2.0
"""Offline vLLM 0.6.6 SiLU, embedding, fused RMSNorm and CUB sort checks."""
import ctypes

import torch
import vllm
from vllm import _custom_ops as ops

peek = ctypes.CDLL(None).cudaPeekAtLastError
print(vllm.__version__, torch.__version__, torch.cuda.get_device_name())
for rows, width in [(4, 16), (3, 128), (1, 512)]:
    x = torch.linspace(-2, 2, rows * width * 2).half().view(rows, -1)
    if width == 16:
        x = torch.arange(-64, 64).half().view(4, 32) / 32
    left, right = x.float().chunk(2, dim=1)
    ref = torch.nn.functional.silu(left) * right
    out = torch.full((rows, width), -17.0, dtype=torch.float16).cuda()
    data = x.cuda()
    torch.cuda.synchronize()
    assert peek() == 0
    ops.silu_and_mul(out, data)
    rc = peek()
    torch.cuda.synchronize()
    assert rc == 0, f"launch error {rc}"
    actual = out.cpu().float()
    assert not (actual == -17).any(), "output was not fully written"
    torch.testing.assert_close(actual, ref, atol=0.001, rtol=0.002)
    print(rows, width, "PASS max_abs", (actual - ref).abs().max().item())

# Exercise indexSelectLargeIndex with the Qwen hidden width, including
# duplicate IDs and both boundary rows, without downloading weights.
weight = torch.randn(257, 896, generator=torch.Generator().manual_seed(42)).half()
ids = torch.tensor([0, 256, 1, 128, 256, 34, 15, 9] * 4)
actual = torch.nn.functional.embedding(ids.cuda(), weight.cuda())
rc = peek()
torch.cuda.synchronize()
assert rc == 0, f"embedding launch error {rc}"
torch.testing.assert_close(actual.cpu(), weight[ids], atol=0, rtol=0)
print("embedding", tuple(actual.shape), "PASS exact")

# vLLM updates both buffers in place. Match the FP16 residual rounding
# before evaluating the reduction in FP32.
generator = torch.Generator().manual_seed(42)
for width in (128, 256, 896, 1024):
    x = torch.randn(4, width, generator=generator).half()
    residual = torch.randn(4, width, generator=generator).half()
    weight = torch.linspace(-1, 1, width).half()
    x[0].fill_(1)
    residual[0].zero_()
    residual[1] = -x[1]
    summed = x + residual
    ref = summed.float()
    ref = ref * torch.rsqrt(ref.square().mean(1, keepdim=True) + 1e-6)
    ref = ref.half() * weight
    a, b = x.cuda(), residual.cuda()
    ops.fused_add_rms_norm(a, b, weight.cuda(), 1e-6)
    rc = peek()
    torch.cuda.synchronize()
    assert rc == 0, f"fused RMSNorm launch error {rc}"
    torch.testing.assert_close(b.cpu(), summed, atol=0, rtol=0)
    actual = a.cpu()
    torch.testing.assert_close(actual, ref, atol=0.001, rtol=0.002)
    print("fused RMSNorm", width, "PASS max_abs", (actual - ref).abs().max().item())

# In this wheel, small FP32 inputs use an in-place PyTorch kernel instead
# of CUB. Include a partial tile, a power of two and the Qwen vocabulary.
generator = torch.Generator().manual_seed(42)
for n in (4097, 8192, 151936):
    x = torch.randint(-100, 101, (n,), generator=generator).float()
    expected = torch.sort(x, stable=True)
    result = torch.sort(x.cuda(), stable=True)
    rc = peek()
    torch.cuda.synchronize()
    assert rc == 0, f"CUB sort launch error {rc}"
    for actual, reference in zip(result, expected):
        torch.testing.assert_close(actual.cpu(), reference, atol=0, rtol=0)
    print("stable FP32 sort", n, "PASS exact values and indices")
