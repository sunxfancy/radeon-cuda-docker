# SPDX-License-Identifier: MPL-2.0
'''Check the native cuDNN implementation against CPU math, including dQ/dK/dV.'''
import ctypes
import sys
import os
from contextlib import nullcontext

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa

default = os.getenv('RCD_DEFAULT_SDPA') == '1'
assert '/aot-start' not in sys.path and 'sitecustomize' not in sys.modules
count = ctypes.CDLL(None).rcd_sdpa_launches
count.argtypes = [ctypes.c_int]
count.restype = ctypes.c_ulonglong


def run(data, device, causal, training):
    gpu = device == 'cuda'
    dtype = data[0].dtype if gpu else torch.float32
    args = [t.to(device, dtype=dtype).requires_grad_(training) for t in data[:3]]
    with nullcontext() if gpu and default else sdpa_kernel(SDPBackend.CUDNN_ATTENTION if gpu else SDPBackend.MATH):
        y = sdpa(*args, is_causal=causal)
        grads = torch.autograd.grad(y, args, data[3].to(args[0])) if training else ()
    return [t.detach().cpu().float() for t in (y, *grads)]


torch.manual_seed(23)
for dtype in (torch.float16, torch.bfloat16):
    cases = [(40, 40, True, False), (128, 128, True, True), (32, 64, False, True)]
    if os.getenv("RCD_QWEN_SHAPES") == "1":
        cases = [(30, 30, True, False), (128, 128, True, True)]
    if default:
        cases += [(1, m, False, False) for m in (31, 37, 77)]
    for n, m, causal, training in cases:
        data = [torch.randn(1, length, 14, 64).transpose(1, 2).to(dtype)
                for length in (n, m, m, n)]
        before = count(0), count(1)
        ref = run(data, 'cpu', causal, training)
        out = run(data, 'cuda', causal, training)
        assert (count(0) - before[0], count(1) - before[1]) == (1, int(training))
        for name, a, b in zip(('O', 'dQ', 'dK', 'dV'), ref, out):
            print(dtype, n, m, name, (a - b).abs().max().item())
            tol = .04 if dtype == torch.bfloat16 else .005
            torch.testing.assert_close(a, b, rtol=tol, atol=tol)
print('SDPA PASS')
