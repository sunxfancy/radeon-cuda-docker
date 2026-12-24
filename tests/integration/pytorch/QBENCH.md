# Qwen 2.5 0.5B on the CUDA 12.4 image

For the native path without Python injection, see [cuDNN SDPA](../../../docs/native-sdpa.md).

## Optional ATen adapter baseline

After the WSL ZLUDA, hook, BLAS, graph, Qwen and AOTriton setup scripts, run from the repository root in PowerShell 7.

```powershell
./tests/integration/torch.ps1 -Hook -Graph -Blas -AOTriton -Op gqa
./tests/integration/test.ps1 -Suite qbench
```

Each precision/backend pair runs in a fresh container with the same checkpoint. The benchmark uses the Transformers Qwen2 model, DynamicCache, greedy generate and all-parameter SGD. The local Transformers version expands KV heads in its SDPA adapter. The probe registers a process-local SDPA adapter using PyTorch enable_gqa=True for both backends. This adapter assumes one unpadded sequence, causal full prefill or training, and single-token noncausal decode over a populated cache. It rejects explicit masks. Do not reuse it for chunked prefill or padded batches.

The AOTriton adapter receives dense Q, K and V with possibly different query and KV head counts and lengths. Transformers manages cache growth. This path does not implement a paged cache. GPU 0 and the default stream are required.

Logs are in .local/bench-*.log. Each row records the iteration, synchronized seconds, and peak CUDA allocator MiB, followed by tokens or loss where applicable. Skip iteration zero and take the median of iterations 1–3. The first SGD update counts toward the four-step loss trajectory. GEN measures the whole 30-token prompt plus eight new tokens and reports throughput as 8 / seconds. PREFILL measures 1024 tokens in the backbone with cache and no vocabulary projection. TRAIN uses a repeated prompt of 128 tokens with loss, backward and SGD. These are short hardware probes. The allocator peak excludes driver allocations and memory outside PyTorch. For a local Docker volume containing a copy of the same Transformers packages, set RCD_QBENCH_PACKAGES to its volume name to shorten imports.
