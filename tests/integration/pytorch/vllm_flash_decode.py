# SPDX-License-Identifier: MPL-2.0
"""Single-sequence FP16 GQA decode for the offline Qwen regression only."""
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func


def decode(q, k_cache, v_cache, *, cache_seqlens, block_table, causal, out,
           softmax_scale=None, window_size=(-1, -1), softcap=0.0, alibi_slopes=None):
    if (q.shape != (1, 1, 14, 64) or not causal or softcap or alibi_slopes is not None
            or tuple(window_size) != (-1, -1) or q.dtype != torch.float16):
        raise ValueError("Expected single-sequence Qwen FP16 causal decode")
    n = cache_seqlens.item()
    size = k_cache.shape[1]
    if not 2 <= n <= block_table.shape[1] * size:
        raise ValueError("Invalid decode length")
    pages = block_table[0, :(n + size - 1) // size]

    def gather(cache):
        return cache.index_select(0, pages).flatten(0, 1)[:n]

    # Two rows keep the varlen kernel on its causal prefill path. The last
    # row attends to the complete prefix with bottom-right causal alignment.
    query = torch.cat((q[0], q[0]))
    cu_q = torch.tensor([0, 2], dtype=torch.int32, device=q.device)
    cu_k = torch.tensor([0, n], dtype=torch.int32, device=q.device)
    result = flash_attn_varlen_func(
        query, gather(k_cache), gather(v_cache), cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k, max_seqlen_q=2, max_seqlen_k=n,
        softmax_scale=softmax_scale, causal=True,
    )
    out[0].copy_(result[-1:])
    return out
