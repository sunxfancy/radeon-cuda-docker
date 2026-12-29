# SPDX-License-Identifier: MPL-2.0
"""Offline vLLM FlashAttention forward regression with Qwen GQA dimensions."""
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from vllm_flash_decode import decode

torch.manual_seed(42)
print(torch.__version__, torch.cuda.get_device_name())
for n in (32, 9, 129):
    q, k, v = [torch.randn(n, heads, 64).half() for heads in (14, 2, 2)]
    cu = torch.tensor([0, n], dtype=torch.int32).cuda()
    y = flash_attn_varlen_func(
        q.cuda(), k.cuda(), v.cuda(), cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=n, max_seqlen_k=n, causal=True,
    )
    torch.cuda.synchronize()
    actual = y.cpu().float()
    # Manual CPU reference, with each KV head shared by seven query heads.
    q, k, v = [x.float().repeat_interleave(14 // x.shape[1], 1).transpose(0, 1)
               for x in (q, k, v)]
    scores = (q @ k.transpose(1, 2)) / 8
    scores.masked_fill_(torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf)
    ref = (scores.softmax(-1) @ v).transpose(0, 1)
    print(n, "max_abs", (actual - ref).abs().max().item())
    torch.testing.assert_close(actual, ref, rtol=0.005, atol=0.003)
    print("FlashAttention PASS", n)

# Non-contiguous physical pages, with only three valid rows in the last page.
query = torch.randn(1, 1, 14, 64).half()
keys, values = [torch.randn(4, 16, 2, 64).half() for _ in range(2)]
pages = torch.tensor([[2, 1]], dtype=torch.int32)
out = torch.full_like(query, float("nan"), device="cuda")
decode(query.cuda(), keys.cuda(), values.cuda(), out=out, causal=True,
       block_table=pages.cuda(), cache_seqlens=torch.tensor([19], dtype=torch.int32).cuda())
torch.cuda.synchronize()
k, v = [x[[2, 1]].flatten(0, 1)[:19].float().repeat_interleave(7, 1).transpose(0, 1)
        for x in (keys, values)]
scores = query.float().transpose(1, 2) @ k.transpose(1, 2) / 8
ref = (scores.softmax(-1) @ v).transpose(1, 2)
torch.testing.assert_close(out.cpu().float(), ref, rtol=0.005, atol=0.003)
print("Paged decode PASS max_abs", (out.cpu().float() - ref).abs().max().item())

# Exercise both compiled split-KV schedules, including the 256-row boundary.
# Keep the gather adapter above as a separate control, never as a fallback.
keys, values = [torch.randn(20, 16, 2, 64).half() for _ in range(2)]
gpu_k, gpu_v = keys.cuda(), values.cuda()
order = torch.randperm(20, dtype=torch.int32)
for n in (10, 16, 19, 32, 129, 255, 256, 257, 303):
    pages = order[:(n + 15) // 16]
    query = torch.randn(1, 1, 14, 64).half()
    out = torch.full_like(query, float("nan"), device="cuda")
    flash_attn_with_kvcache(
        query.cuda(), gpu_k, gpu_v, out=out, causal=True,
        block_table=pages[None].cuda(),
        cache_seqlens=torch.tensor([n], dtype=torch.int32).cuda(),
    )
    torch.cuda.synchronize()
    k, v = [x[pages.long()].flatten(0, 1)[:n].float().repeat_interleave(7, 1).transpose(0, 1)
            for x in (keys, values)]
    scores = query.float().transpose(1, 2) @ k.transpose(1, 2) / 8
    ref = (scores.softmax(-1) @ v).transpose(1, 2)
    actual = out.cpu().float()
    torch.testing.assert_close(actual, ref, rtol=0.005, atol=0.003)
    print("Split-KV PASS", n, "max_abs", (actual - ref).abs().max().item())
