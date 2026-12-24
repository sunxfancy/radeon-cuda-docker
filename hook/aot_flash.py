# SPDX-License-Identifier: MPL-2.0
"""Opt-in ATen CUDA dispatch adapter for the pinned CUDA PyTorch 2.6 image."""
import ctypes as ct
import math
import os
calls=[0,0]
quiet=os.getenv("RCD_AOT_QUIET")=="1"
import torch

_lib = ct.CDLL('/aot/lib/flash.so')
_launch = _lib.rcd_flash
_launch.argtypes = [ct.c_int]*3 + [ct.c_float] + [ct.c_int]*6 + [ct.POINTER(ct.c_void_p)]
_launch.restype = ct.c_int


def check(q, k, v, dropout):
    if (dropout or q.ndim != 4 or q.dtype not in (torch.float16, torch.bfloat16)
            or not q.is_cuda or q.device != torch.device('cuda:0')
            or torch.cuda.current_device() != 0 or torch.cuda.current_stream().cuda_stream != 0
            or k.ndim != 4 or k.shape != v.shape or not k.numel()
            or k.size(0) != q.size(0) or k.size(-1) != q.size(-1) or q.size(1) % k.size(1)
            or any(x.dtype != q.dtype or x.device != q.device
                   for x in (k, v)) or not q.numel() or q.size(-1) not in (32,64,128)):
        raise NotImplementedError("AOTriton requires dense FP16/BF16 self attention, D=32/64/128, device 0, default stream, dropout=0")


def launch(backward, causal, scale, *buffers):
    q = buffers[0]
    pointers = (ct.c_void_p * len(buffers))(*(x.data_ptr() for x in buffers))
    rc = _launch(backward, q.dtype == torch.bfloat16, causal,
                 scale if scale is not None else 1/math.sqrt(q.size(-1)), *q.shape, *buffers[1].shape[1:3], pointers)
    calls[int(backward)] += 1
    if not quiet: print('[aotriton]', 'backward' if backward else 'forward', q.dtype, q.shape, buffers[1].shape, causal, rc)
    if rc:
        raise RuntimeError(f'AOTriton returned HIP status {rc}')


def forward(query, key, value, dropout_p=0., is_causal=False, return_debug_mask=False, *, scale=None):
    check(query, key, value, dropout_p)
    if return_debug_mask:
        raise NotImplementedError("AOTriton debug mask unavailable")
    q, k, v = (x.contiguous() for x in (query, key, value))
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:3], dtype=torch.float32, device=q.device)
    counter = torch.zeros(1, dtype=torch.int32, device=q.device)
    launch(False, is_causal, scale, q, k, v, out, lse, counter)
    empty = torch.empty(0, device=q.device, dtype=torch.int32)
    rng = torch.empty(0, device=q.device, dtype=torch.int64)
    return out, lse, empty, empty, q.size(2), k.size(2), rng, rng, q.new_empty(0)


def backward(grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k,
             max_q, max_k, dropout_p, is_causal, philox_seed, philox_offset, *, scale=None):
    check(query, key, value, dropout_p)
    check(query, out, grad_out, dropout_p)
    if (out.shape != query.shape or logsumexp.shape != query.shape[:3] or logsumexp.dtype != torch.float32
            or logsumexp.device != query.device or torch.are_deterministic_algorithms_enabled()):
        raise NotImplementedError("Invalid LSE or deterministic backward requested")
    q, k, v = (x.contiguous() for x in (query, key, value))
    grads = [torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)]
    launch(True, is_causal, scale, q, k, v, out.contiguous(), logsumexp.contiguous(),
           grad_out.contiguous(), *grads, torch.empty_like(logsumexp.contiguous()),
           torch.zeros_like(q, dtype=torch.float32))
    return tuple(grads)


_dispatch = torch.library.Library("aten", "IMPL", "CUDA")
_dispatch.impl("_scaled_dot_product_flash_attention", forward)
_dispatch.impl("_scaled_dot_product_flash_attention_backward", backward)
