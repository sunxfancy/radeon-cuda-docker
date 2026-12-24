# Native cuDNN SDPA on AMD

[Failed experiments and design decisions](lessons.md) · [Architecture and execution flow](architecture.md) · [中文](native-sdpa.cn.md)

This path keeps the CUDA build of PyTorch and the Transformers attention function intact.
The Rust runtime can load the graph engine without mounting sitecustomize,
registering ATen kernels or modifying the application image.

## PyTorch 2.9.1 with CUDA 13.0 on WSL2

Tested on an AMD Radeon AI PRO R9700 with Docker Desktop and the original
`pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime` image. Use the existing WSL
setup for ZLUDA, ROCm, AOTriton, cuDNN and the Qwen model. Rebuild the hook,
graph and experimental driver before staging the runtime assets. Skip the
2.6 router setup. The experiment requires a writable translation cache and
512 MiB shared memory for large CUDA modules.

```powershell
./tests/integration/setup/setup-hook.ps1
./tests/integration/setup/setup-graph.ps1
./tests/integration/setup/build-hook.ps1 -Target sm90 -Stage
# Restage the runtime and assets as described in the Docker runtime guide.
./tests/integration/pytorch/torch291.ps1 -Mode probe
./tests/integration/pytorch/torch291.ps1 -Mode check
foreach ($precision in 'fp16','bf16') {
    pwsh -File tests/integration/pytorch/torch291.ps1 -Mode $precision *> ".local/291-$precision.log"
    if ($LASTEXITCODE) { throw $precision }
}
./tests/integration/pytorch/test-torch-sdpa.ps1 -CheckExisting -Torch291
```

The harness mounts Qwen2.5-0.5B-Instruct from `.local/llm` read-only.
Transformers and its dependencies go in `.local/llm/packages` or an existing
Python 3.11 Docker volume selected with `-PackagesVolume`. The application
uses its own SDPA settings. The probe uses private Python diagnostics only
for observation. The runtime does not import PyTorch or preload a torch router.

Use `--runtime=radeon-cuda --shm-size=512m -e RCD_PROFILE=cudnn -e RCD_EXPERIMENTAL_SM90=1`
for the experimental profile. This advertises SM90 process-wide. It affects
other kernels and does not implement arbitrary Hopper instructions. PyTorch
2.9.1 built with cuDNN 9.13 selects cuDNN first on this profile. The CUDA
12.8 build with cuDNN 9.8 still preferred its built-in Flash backend.

The CUDA 13 stub hook resolves kernels on demand. For empty vector-width
eight PTX entries the worker identifies the PyTorch vectorized elementwise
kernel by its device symbol and selects the corresponding width-four body
after matching its parameter declarations. This depends on the device naming
and block geometry in this build. It has no host libtorch C++ linkage.
See [CUDALoops.cuh](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/CUDALoops.cuh#L150-L188)
and [the SDPA selector](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp#L78-L106).

Each precision passed two cached generations, one uncached generation,
two 1024-token prefills and two 128-token full-model SGD steps. Each run
recorded 672 AOTriton forward and 48 backward calls. The cached and uncached
eight tokens agreed and began with Beijing in Chinese. The numerical check
covers causal attention, single-query decoding and causal gradients against
CPU FP32. Rectangular noncausal backward with variable lengths remains unverified
on this profile. No dropout or arbitrary masks were tested.

## PyTorch 2.6 default dispatch and cached decoding

After the prerequisites below, build the optional native router from the
headers in the exact CUDA image. Both setup and launch check its image ID.
Run these commands from the repository root in PowerShell 7.

```powershell
./tests/integration/setup/setup-torch-sdpa.ps1
./tests/integration/torch.ps1 -UserScript examples/qwen_generate.py -QuietDnn
./tests/integration/torch.ps1 -Hook -Graph -Blas -TorchSDPA -Op qbench -Bench sdpa-check
./tests/integration/pytorch/test-torch-sdpa.ps1
```

`-UserScript` runs one local Python file directly at `/app.py` with the
checkpoint mounted read-only at `/llm` and the staged Transformers dependencies
at `/llm/packages`. Pass an array of strings with `-ScriptArgs` if needed.
The container has no network. The [example](../examples/qwen_generate.py)
uses standard Hugging Face APIs and the default backend order.

PyTorch 2.6 picks its built-in Flash implementation on the tested device,
and its normal cuDNN eligibility check excludes single-token queries.
[torch_sdpa.cpp](../hook/src/attention/torch_sdpa.cpp) intercepts the two dense native
Flash entry points at dynamic link time and calls the matching native cuDNN
forward/backward entry points with the correct arguments. This bypasses
the selector's length-one restriction and preserves autograd's Flash return
contract. The cuDNN frontend builds a noncausal graph over the full cached
prefix for each single query. The AMD execution engine below runs both
that graph and the causal prefill graph. No backend priority context,
ATen registration or Python startup module is used in this mode.

This is a PyTorch-specific Linux C++ ABI adapter. Do not preload it into a
different build. Only dense, zero-dropout calls with supported layouts and
no debug mask are covered. Explicit third-party flash-attn, arbitrary masks,
non-default streams and other frameworks are outside this adapter's scope.
Unsupported requests can fail. The cuDNN-only path remains separately usable.

The default-mode tests compare cached and uncached token IDs and check
each of 24 layers for a 30-token prompt and seven one-token steps with KV
lengths 31 through 37. Each precision runs two cached generations, one
uncached generation, two prefills and two training steps. Expected launch
totals are 672 forward and 48 backward. The standalone SDPA check also
compares single-token queries at KV lengths 31, 37 and 77 to CPU FP32.

## cuDNN-only route on WSL2

Follow [setup](setup.md) and [Qwen prerequisites](../tests/integration/pytorch/QBENCH.md).
Rebuild both native libraries after upgrading this checkout. Use the pinned
PyTorch 2.6.0 CUDA 12.4 image and Qwen2.5-0.5B-Instruct weights.

```powershell
./tests/integration/setup/setup-graph.ps1
./tests/integration/setup/setup-aotriton.ps1
./tests/integration/torch.ps1 -Hook -Graph -Blas -NativeSDPA -Op qbench -Bench sdpa-check
./tests/integration/torch.ps1 -Hook -Graph -Blas -NativeSDPA -Op qbench -Bench fp16-cudnn
./tests/integration/torch.ps1 -Hook -Graph -Blas -NativeSDPA -Op qbench -Bench bf16-cudnn
```

The standalone check compares output and all three input gradients with CPU
FP32 math. The model probe reads launch counters from graph.so to detect
silent fallback. A successful process must also print QBENCH PASS.

## How a cuDNN-only request reaches the GPU

1. [PyTorch backend selection](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)
   checks device, dtype and input eligibility. The default on the tested device
   selected PyTorch Flash, which bypasses cuDNN. The model probe requests
   `sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH], set_priority=True)`.
2. [PyTorch MHA.cpp](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cudnn/MHA.cpp)
   builds Q, K, V, scale, output and optional stats descriptors, calls
   `sdpa` or `sdpa_backward`, validates and builds an operation graph.
   [NVIDIA's frontend](https://docs.nvidia.com/cudnn/operations/Attention/)
   lowers these operations before they reach our backend.
3. The frontend creates, sets and finalizes descriptors via
   `cudnnBackendCreateDescriptor`, `cudnnBackendSetAttribute` and
   `cudnnBackendFinalize`. It queries heuristic A through
   `cudnnBackendGetAttribute`, checks support and builds a plan.
   The shim offers a single engine configuration. At plan finalization
   [attention.cpp](../hook/src/dnn/attention.cpp) checks ordered operations, tensor
   identities, shapes, layouts, mask axes and types. No fixed UID is assumed.
4. The observed causal forward graph has 14 operations including QK transpose
   matmul, scale, row/column comparison, select, stable softmax and PV.
   The 23-operation backward graph reconstructs probabilities using saved
   log-sum-exp and computes dV, dK and dQ. The plan sizes scratch for the
   counter and optional stats or backward row and accumulation buffers.
5. PyTorch caches graphs and supplies pointers by UID, host scalar values and
   workspace in a variant pack. At `cudnnBackendExecute`, the shim validates
   bindings, checks the stream and scalar values and calls the strided
   [AOTriton bridge](../hook/src/attention/flash.cpp). PyTorch owns the output tensors.
   See [NVIDIA Graph API](https://docs.nvidia.com/cudnn/developer/graph-api/).

## Scope

The trace is from the CUDA PyTorch frontend on ZLUDA, not an NVIDIA hardware
profile. Only the observed dense, zero-dropout, default-stream path is
validated. Transformers expands the two KV heads to 14 for SDPA. Its cache
retains two heads. The matcher accepts equal head counts and does not implement
paged KV, arbitrary masks or a general graph optimizer. Different frontend
lowerings can fail plan construction. Runtime rejection does not guarantee
automatic retry on another backend.

In cuDNN-only mode each cached generation uses 24 fused prompt calls. PyTorch 2.6 rejects
one-token cuDNN queries, so the following seven steps use math. A separate
cuDNN-only run disables caching and recomputes each prefix for eight steps.
It checks 192 fused launches and compares all generated IDs with cached
generation. Two 1024-token prefills and two 128-token training steps exercise
all 24 layers. Each training step checks gradients, a changed Q projection
and finite loss. These are short correctness checks, not throughput estimates.
