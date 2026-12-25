# Implementation notes and experiment log

[Failed experiments and design decisions](lessons.md) · [Architecture and execution flow](architecture.md) · [Overview](../README.md) · [Setup](setup.md) · [Current measurements](benchmarks.md) · [中文](reference.cn.md)

These notes preserve experiments at different revisions. Run commands from the repository root.
Some probes require local weights, SDK tools or historical fixtures. Start with the setup guide for a fresh machine.

## Cross-framework validation on WSL2

The pinned test machine uses a Radeon AI PRO R9700, ZLUDA caa2cea,
ROCm 7.2.1 and Linux x86-64 Docker images. Use PowerShell 7. The HIP
routes depend on this provider's native handles. Re-audit the ABI before
changing the provider. On a prepared checkout with the runtime, CUDA SDK,
BLAS, DNN, graph and AOTriton prerequisites described below, run

    ./tests/integration/setup/setup-hook.ps1
    ./tests/integration/setup/setup-math.ps1
    ./tests/integration/setup/build-hook.ps1 -Target blas -Stage
    ./tests/integration/setup/setup-tensorflow.ps1
    ./tests/integration/verify-runtime.ps1 -StaticRuntime
    ./tests/integration/verify-stack.ps1

The last command runs unit tests, the CUDA audit, standalone math tests,
cuDNN graph tests, PyTorch learning tests, TensorFlow and optional framework
acceleration tests in sequence. It expects the prebuilt demo and static
binaries from verify-runtime. See .local/verify-*.log for evidence.

* P0 covers explicit streams, events, pitched transfers, managed access,
  prefetch, managed advice and ordered pool allocations. Managed range queries remain unsupported.
* P1 exercises graph capture, topology, legacy instantiation, event changes,
  replay, host callback updates, explicit memcpy/memset/kernel nodes and
  per-kernel cache reuse. The SM80 lifting limitations below still apply.
  Array copies and the remaining graph node types stay outside this probe.
* P2 uses the original CUDA base image for SGEMM, pointer mode changes, C2C
  FFT and COO SpMM. Add -Math to tests/integration/run.ps1 to mount BLAS and math dependencies.
  The pointer mode mirror applies to calls through the versioned cuBLAS 12
  proxy only. Calls bypassing it can change state without updating the mirror.
  cuDNN graph tests use the separate -Graph launcher and MIOpen.
* P3 tests PyTorch 2.6 training and TensorFlow 2.18.1 matmul and gradients.
  TensorFlow runs from a read-only volume in the same CUDA 12.4 Python image
  without importing torch. Soft placement is disabled and results are checked
  against expected values. This does not test an official TensorFlow image.
  PyTorch AOTriton acceleration is opt-in.

The audit emits .local/inventory/queries.csv and unresolved.csv. Each row
identifies an observed driver name, version and stream flag combination.
A resolved address alone gives no guarantee about correct execution. Unqueried
APIs are outside this inventory. Check numerical results separately.

## Automatic CUDA module interception on WSL2

On this prepared machine the hook is already built. Rebuild it after changing
the shim, adapter or vendor files. Requires Windows Python, WSL Ubuntu with
gcc, Docker Desktop and the existing ZLUDA runtime volume described below.

    ./tests/integration/setup/setup-hook.ps1
    ./tests/integration/run.ps1 -AutoLift nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/probe /rcd/store_tid.cubin
    python -m pip install --target .local/fat --no-deps nvidia-nvfatbin-cu12==12.9.82
    python lift/tools/differential.py --suite hook

The application still opens the original CUBIN. The launcher prepends a
read-only libcuda shim to LD_LIBRARY_PATH and preserves the image entrypoint.
The shim forwards unrelated symbols through its libnvcuda.so dependency.
cuModuleLoad, cuModuleLoadData and cuModuleLoadDataEx accept raw SM80 ELF64
CUBINs. cuGetProcAddress and its v2 entry redirect successful lookups of those
functions. In-memory inspection uses /proc/self/mem. PTX text passes through.
Raw Fatbin v1 and in-memory CUDA wrapper v1 are recognized at module load,
including cuModuleLoadFatBinary. cuobjdump decompresses selected images.
The selector prefers SM80 PTX, otherwise the highest available PTX target.
When an SM80 CUBIN is present the selector checks its ENTRY symbols. If PTX
only covers a subset it recovers the entire SM80 image through Rust lift.
Disjoint kernel sets, duplicate selected architecture records and SASS-only
packages without SM80 fail explicitly. The adapter checks recovered names,
not full ABI compatibility. Multiple kernel entries within one image work.
No arbitrary host ELF scanning, version 2 linked wrappers, statically bound
drivers or interception of static registration symbols. This path is separate
from -LiftCubin and -NobleLoader.

For option-free cuLibraryLoadData and cuLibraryLoadFromFile, library.inc
provides a single-current-context module view for the tested ZLUDA version.
It exposes cuLibraryGetModule and cuLibraryGetKernel -> cuKernelGetFunction.
Other CUkernel operations and cross-context use are not supported.

The shim spawns /hook/bin/rcd-het --worker directly. Only run
trusted code and images. The worker uses Rust lift and ptxas, then returns
PTX to ZLUDA. A Docker volume named rcd-cache-<image ID hex> stores results
under a SHA-256 key covering the staged binaries, kernel name, specialization bytes and module bytes.
The Hook exchanges module bytes and PTX via memfd. CUDA tools use /dev/shm (tmpfs). Cache hits are lock-free. Cold builds share a directory lock and publish only the checksummed PTX atomically. The cache is persistent and has no automatic eviction. A hit skips
translation and ptxas but still launches the Rust worker. The cache stores
PTX, not AMD machine code. A failed recovery returns CUDA error 200.

Tested with small single- and dual-entry SM80 fixtures (16 MiB input cap)
on the CUDA 12.8.1 Ubuntu 24.04 base image running as root. The container needs
a compatible glibc, readable /proc/self/mem and writable /tmp and /rcdcache.
The hook suite runs 7 numerical cases over four API paths, then checks cold
concurrency, corruption recovery and PTX pass-through in a disposable tmpfs.
The Windows fixture generator uses NVIDIA nvFatbin to test compressed and
uncompressed SM86+SM80 images, complete, partial and PTX-only payloads,
plus an SM86-only negative control. The extra pip dependency is test-only.

## CUDA Runtime automatic registration

On the prepared host run the compiled CUDA C++ demo or rebuild it first.

    ./tests/integration/verify-runtime.ps1
    ./tests/integration/run.ps1 -AutoLift -AppBinary .local/app/demo nvidia/cuda:12.8.1-base-ubuntu24.04

For an image with its own dynamically linked executable, omit -AppBinary.
This switch only mounts a local Linux executable read-only as the entrypoint.
-AutoLift adds /hook/register.so to LD_PRELOAD and preserves existing entries.
The runtime hook forwards registration to libcudart, records host stubs from
__cudaRegisterFunction and dispatches matching cudaLaunchKernel calls through
the driver shim. Loading is lazy and reused per live context until unregister.
Unmatched launches pass through. No application source changes are required.

The demo uses WSL Clang 21 for both halves of runtime_app.cu, ptxas for the
SM80 device ELF, official nvFatbin for packing, and the image's dynamic CUDA
12.8 runtime. Clang reports partial CUDA 12.8 support. cuobjdump verifies no
embedded PTX. The program alternates two kernels and checks 256 outputs each.
The build needs the tools above, WSL clang++, and the nvFatbin wheel used by
the hook suite. This sample does not use cuRAND.

Supported registration scope is v1 SASS-only Fatbins containing one SM80
image and ordinary dynamic cudaLaunchKernel calls. No support for
linked device code, device globals, launch-ex APIs, graphs, context reset,
or full runtime error translation. Applications must not unload a DSO while
its kernels are being submitted. PTX-bearing registrations are left to
libcudart. Library and Driver API interception remain separate.

## Static CUDA Runtime via the Driver API

    ./tests/integration/verify-runtime.ps1 -StaticRuntime

This runs both linkage variants. It downloads NVIDIA cuda-cudart-dev-12-8
12.8.90 for Ubuntu 24.04 into .local and checks the pinned SHA-256. WSL
Clang links the static demo against libcudart_static.a. readelf verifies the
dynamic dependencies and cuobjdump verifies that neither demo embeds PTX.
Both alternate the same two kernels on the default and nonblocking streams.

Static libcudart bypasses the registration preload. The tested 12.8 runtime
still uses the dynamically loaded Driver API. For translated cuLibraryLoadData
requests the shim removes CU_LIBRARY_BINARY_IS_PRESERVED because only the
original Fatbin has that lifetime. It keeps other options and uses the module
view when no options remain. The standalone static executable passed with an
empty cache and no registration preload on the R9700. This does not establish
support for every driver lookup path or CUDA runtime version.

## Launch

Use Python 3.10+, native Linux Docker with a local daemon, /dev/kfd and /dev/dri,
and an already pulled Linux image. Supply a trusted directory containing
libcuda.so.1 and its dependencies. Example with [ZLUDA](https://github.com/vosen/ZLUDA):

    python lift/tools/rcd.py run --dry-run --libs /opt/zluda --rocm /opt/rocm IMAGE
    python lift/tools/rcd.py run --libs /opt/zluda --rocm /opt/rocm IMAGE python train.py

The launcher resolves the local image ID, preserves its entrypoint and prepends
library paths. All render devices are exposed. Use trusted images on a dedicated
machine. Mounts are read-only. Host and container libraries must be ABI compatible.
[AMDA](https://github.com/cleett/amda) is another untested library provider.
Use tests/integration/run.ps1 for WSL /dev/dxg.

## Offline SASS-only recovery

    python lift/tools/rcd.py inspect examples/store_tid.cubin
    python lift/tools/rcd.py recover examples/store_tid.cubin recovered.ptx --arch sm_80
    python -m unittest -v

Requires Rust/Cargo, cuobjdump, nvdisasm and ptxas on PATH. The WSL launcher
also searches .local/bin for the NVIDIA tools. From the prepared Windows host:

    ./tests/integration/run.ps1 -LiftCubin examples/store_tid.cubin nvidia/cuda:12.8.1-base-ubuntu24.04

This specific probe expects store_tid with a 256-element output buffer. Only
use trusted kernels matching that contract. The launcher injects recovered PTX
as a read-only file for this probe. Use -AutoLift below for runtime interception.

lift/src contains five adapted Rust modules from
[hetGPU](https://github.com/Multi-V-VM/hetGPU/tree/67bef2966eed98a4e4cb9634f6310ed0b46d03ed/ptx/src/sass)
with upstream licenses in lift/. Our main.rs runs TextDisassemblyParser and
PtxReconstructor. Raw recovery leaves LEA as comments. het_lift.py checks
the single SM80 u64 ABI and lowers the supported thread index, address and
global store instructions using parsed opcodes and operands. Unknown live
instructions fail. The output passes ptxas and the R9700 probe (256/256).
Use --lifter sass_inliner to compare the upstream CLI independently.

The fixture has one u64 output pointer. For one block of N threads, element i
must equal i (u32). Regenerate from this directory with:

    ptxas -arch=sm_80 examples/store_tid.ptx -o examples/store_tid.cubin
    cuobjdump -sass examples/store_tid.cubin > examples/store_tid.sass

## Integration roadmap

1. Prioritize framework-independent CUDA Driver and Runtime correctness.
   Track each symbol, ABI and stream mode separately. Start with memory
   management, transfers, contexts, streams, events, modules and launches,
   then graph execution, library calls and remaining API families.
2. Reproduce gaps in standalone CUDA applications. Run tests/integration/audit.ps1 on the
   GPU and require numerical checks, error cases and ordering tests for
   every new adapter. Keep unsupported cases explicit. Report lookup
   coverage separately from calls confirmed by execution.
3. Expand PTX and SASS recovery and cache tests across compiler versions.
   Check parameter layouts and compare outputs against references.
4. Keep framework-specific adapters optional. A framework benchmark cannot
   substitute for the independent API suite. Prioritize missing generic
   functionality over further model-specific optimizations.

### Linear pitched memory

The driver shim adapts cuMemcpy2DAsync, cuMemcpy3DAsync and cuMemsetD2D8Async
for the audited CUDA 12.8 provider. It enqueues one operation per row on
the supplied stream after checking both footprints for arithmetic overflow.
Copies support host to device, device to host and device to device.
Arrays, unified addresses and host-only copies are outside this adapter.
Per-thread default and special stream handles retain provider behavior on
the _ptsz path. Tall copies can incur substantial submission overhead.

The standalone probes tests/integration/cuda/pitched.cpp and tests/integration/cuda/pitched_runtime.cpp exercise
direct exports, versioned driver lookups and libcudart. They check offsets,
slice pitch, padding, invalid pitch and overflow without loading PyTorch.
A successful probe covers the tested paths only.

### Common driver stubs

The default driver also covers these frequently used 801 stubs:

- `cuGetErrorName` returns the CUDA 12.8 enumerator spelling. Unknown codes
  set the output pointer to null and return `CUDA_ERROR_INVALID_VALUE`.
- `cuOccupancyMaxActiveBlocksPerMultiprocessor` forwards to the provider's
  `WithFlags` entry with flags 0.
- `cuMemAdvise` and `cuMemAdvise_v2` accept the six CUDA advice values and
  device or host locations, then call `hipMemAdvise`.
- Explicit graph memcpy, memset and kernel nodes convert CUDA parameter
  layouts to the ROCm 7.2.1 HIP layouts. Kernel nodes unwrap the pinned
  ZLUDA function object. Array copies, host-to-host copies and unknown
  function handles stay unsupported.

`tests/integration/cuda/core.cpp nodes` checks error names, occupancy, node
parameter round trips, launch results and executable memset updates.
Lookup coverage is still separate from GPU execution.

## WSL2 smoke test on Radeon AI PRO R9700

The PowerShell launcher uses Docker Desktop and /dev/dxg. Run from the repo root
on the prepared machine. The Python CLI above still targets native Linux.

    ./tests/integration/run.ps1 -NobleLoader nvcr.io/nvidia/k8s/cuda-sample:vectoradd-cuda12.5.0
    ./tests/integration/run.ps1 nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/probe /rcd/store_tid.ptx
    ./tests/integration/run.ps1 nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/runtime

The local Docker volume rcd-wsl-721-zluda-caa2cea is required and mounted
read-only. It contains ZLUDA v7-preview.24-rcd.1, ROCm 7.2.1 runtime libraries, ROCDXG
1.2.2, auxiliary Linux libraries, probes and an Ubuntu 24.04 dynamic loader.
The launcher disables networking. Create this volume with ./tests/integration/setup/setup-runtime.ps1.

NGC vectorAdd digest sha256:7c7540bdf1f942d4fb6db97069fd6c289471b54ac29e3c7fcdf914cf77af7d41
failed without injection and with the default Ubuntu 22.04 loader. NobleLoader
overrides the entrypoint to invoke the existing ELF via the newer loader.
The unmodified vectorAdd executable passed its 50,000-element check twice.
cuobjdump -lptx found sm_90 PTX. The CUDA 12.8.1 probes passed 256 thread IDs
and a libcudart memory round trip. Loading the SASS-only store_tid.cubin
failed at cuModuleGetFunction (500). That control bypassed recovery. The -LiftCubin path passed.


## NBAssembler and reproducible comparison

Only use trusted, self-built kernels. NBAssembler supports embedded Python.
The vendored MIT code and ELF compatibility changes are documented in
vendor/nbassembler/README.md. The PowerShell test defaults to nbas. The
Python CLI keeps hetgpu as its default. Select either explicitly with:

    python lift/tools/rcd.py recover examples/store_tid.cubin candidate.ptx --lifter nbas
    ./tests/integration/run.ps1 -LiftCubin examples/store_tid.cubin -Lifter nbas nvidia/cuda:12.8.1-base-ubuntu24.04
    python lift/tools/differential.py --suite compare
    python lift/tools/differential.py --suite compare --latimer /tmp/rcd1223/lat

Run in PowerShell at the repo root. Requires the prepared Docker volume,
Ubuntu WSL gcc, Cargo and the tools under .local/bin or PATH. Latimer is
optional. Tested commit bb77264b61b99787140ac75ee71d90eb29b0cb7a,
built under WSL with gcc and nasm using make latimer ltrun scan.
The comparison uses cuModuleLoadData, which Latimer implements, and passes
the unmodified CUBIN to Latimer on CPU. Its SM70+ frontend in
src/fe/sass/lt_slow.c lowers to Lingua IR. A PTX emitter would need to map
the parameter block, predicates, labels, calls and memory spaces back to
PTX. The current build has no R9700 backend verified here.

matrix.py compiles single-argument SM80 kernels with ptxas. The converters
receive only CUBIN files. The comparison suite checks 256 outputs per kernel against
independent CPU formulas, including the original PTX as a control.
Output is .local/matrix/results.json. A failed source or nbas check fails
the command. Other backends are informational.

| Fixture | ZLUDA source | ZLUDA nbas + adapter | ZLUDA hetgpu adapter | Latimer CPU |
|---|---|---|---|---|
| Thread IDs | pass | pass | pass | pass |
| Integer vector add | pass | pass | no PTX | pass |
| FP32 FMA | pass | pass | no PTX | error 200 |
| Predicated conditional | pass | pass | no PTX | pass |
| Data-dependent loop | pass | pass | no PTX | pass |
| Shared neighbor swap | pass | pass | no PTX | pass |
| 16x16 integer matmul | pass | pass | no PTX | pass |

nb_lift.py applies narrow rules for literal packing, FMA, LOP3, static shared
addresses, barriers and register-only reconvergence. They are experimental
patterns. No general equivalence guarantee, no Tensor Core or warp coverage,
no automatic loading of kernels from a wheel. The comparison does not use
the store_tid-only Docker probe for other workloads.

## Original PyTorch image smoke test

    ./tests/integration/torch.ps1

This uses a pinned local PyTorch 2.6 CUDA 12.4 image and the prepared volume.
It tests ZLUDA device discovery, addition and matrix multiplication and does
not replace PyTorch or intercept module loads. The volume lacks a full ROCm
math library installation. A CUDA driver test alone does not imply cuBLAS works.





## CUDA API inventory

After setup-hook.ps1 and verify-runtime.ps1 -StaticRuntime, run
./tests/integration/audit.ps1 from the repository root. It reads x86-64 ELF exports and
CUDA-like strings, traces cuGetProcAddress queries with RCD_API_AUDIT=1,
then exercises 21 explicit-stream entry points. Results land in
.local/inventory/symbols.csv and queries.csv. Query counts include runtime
initialization and are not invocation counts. Only direct constant 801
returns are detected. Other ZLUDA functions can still be incomplete.
The streams.c adapters forward real stream handles to matching ordinary
APIs for the tested 12.8 ABI. Null and special handles retain native behavior.

CMake generates `build/hook/generated/generated_streams.inc` from the reviewed snapshot and CUDA headers. Rebuild with `./tests/integration/setup/setup-hook.ps1` and rerun `./tests/integration/audit.ps1`.
The audit checks the generated file and writes `.local/inventory/streams.csv`.
Clang extracts CUDA 12.8 declarations and the policy limits redirects to
reviewed version ranges. The generator fails if a reviewed pair disappears
or signatures diverge. Add a numerical probe for each new policy entry.
The 2D 32-bit fill adapter submits one D32 operation per row because the
tested backend repeated the low byte. This can cost more on tall buffers.
Only the explicit-stream _ptsz path has this workaround.

### Upstream ZLUDA dispatch

For source verification run these commands from the project root after runtime setup.

    git submodule update --init vendor/ZLUDA
    ./tests/integration/audit.ps1

With the checkout present, audit checks the pinned Git objects against
`hook/tools/zluda_routes.json` and joins each observed lookup to the Linux implementation
list in `.local/inventory/upstream.csv`. Without a checkout, generation uses
the checked-in snapshot. To refresh after reviewing an upstream change,
update REV and run `python hook/tools/zluda_routes.py vendor/ZLUDA` before regenerating.
The extractor intersects flags 2 and 0 from zluda_bindgen/src/process_table.rs
with the Linux groups in zluda/src/lib.rs and our CUDA 7.0 through 12.8 window.
Listed functions still need numerical validation.

### PyTorch CUDA 12.4 on the WSL R9700

Use the original pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime image and
the existing RCD ROCm volume. From PowerShell in the repository root run

    ./tests/integration/setup/setup-hook.ps1
    ./tests/integration/torch.ps1 -Hook -Op vector
    ./tests/integration/setup/setup-blas.ps1
    ./tests/integration/torch.ps1 -Hook -Blas -Op both

The BLAS setup verifies three AMD Debian packages and stages them in
rcd-blas-721. The test mounts that volume read-only and preloads the ZLUDA
BLAS libraries through the Noble loader. The image layers stay untouched.
Use -Op ptx for an independent driver test on PyTorch-owned storage.

-Hook opts into RCD_PER_KERNEL for dynamically registered SASS-only images.
Each binding has a module per context and a translation key including the
kernel name. Avoid this mode for modules that share mutable device globals
or require cross-kernel linking. RCD_CONTEXT_OWNS_MODULES defers release
to context destruction because the driver TLS can disappear before CUDA
unregistration in Python. This may retain memory in long-lived contexts.
The audited PyTorch FP32 vectorized add translation is gated by SM80
CUBIN hash and symbol. Other dtypes, layouts and builds need separate tests.


### MNIST classifier

After hook and BLAS setup, run

    ./tests/integration/torch.ps1 -Hook -Blas -Op model

The launcher downloads the four MNIST gzip files from the OSSCI mirror
on first use, checks SHA-256, and mounts them read-only. The fixed seed CPU
reference trains a bias-free 784-128-10 ReLU MLP for four epochs using
60,000 images. The CUDA model runs all 10,000 held-out images in FP32.
Hooks verify CUDA placement. CPU checks compare activations and logits
after each forward pass, then compute argmax and accuracy. The clamp
translation is restricted to the audited TensorCompare SM80 image and
kernel name. This probe does not exercise CUDA backward or GPU training.

### Pretrained torchvision probes

After the hook and BLAS setup, run from PowerShell

    ./tests/integration/setup/setup-assets.ps1 -Set vision
    foreach ($model in 'resnet18','mobilenet_v2','squeezenet1_1') {
        ./tests/integration/torch.ps1 -Hook -Blas -VisionOps -Op $model
        if ($LASTEXITCODE) { throw "Failed $model" }
    }

Use -Dnn in place of -VisionOps for native torchvision with MIOpen. The three torchvision
0.21 models use DEFAULT weights, each model's own preprocessing of the
PyTorch Hub dog photo, and one seeded noise input. Compare both top-1
indices and all logits to CPU with atol 0.001 and rtol 0.0001.

VisionOps is an opt-in TorchFunctionMode for these exact FP32 NCHW inference
graphs. It dispatches selected operations including grouped convolutions,
pooling and normalization to custom CUDA kernels compiled with NVRTC to PTX
and launched via ZLUDA. It synchronizes after every custom launch. It is
not a cuDNN implementation and does not support general layouts or training.

### Qwen2.5-0.5B-Instruct

Use host Python 3.11+ and the PyTorch image from the vision probes. After
the hook and BLAS setup run the following in PowerShell.

    ./tests/integration/setup/setup-qwen.ps1
    ./tests/integration/torch.ps1 -Hook -Blas -Op qwen-native
    ./tests/integration/torch.ps1 -Hook -Blas -Op qwen
    ./tests/integration/torch.ps1 -Hook -Blas -Op qwen-generate -Question "What is the capital of France?" -NewTokens 16

The setup downloads the pinned Hugging Face Qwen/Qwen2.5-0.5B-Instruct
checkpoint and CPython 3.11 Linux wheels into .local/llm. The offline
container mounts them read-only. Checkpoint revision and hashes are
in tools/setup_qwen.py. Allow about 2 GB of temporary space for assembly.

The qwen probe compares every greedy step with the CPU Transformers
reference. qwen-generate skips reference inference. qwen-native calls Transformers model.generate() on CPU for reference,
then on CUDA with FP32 weights, eager attention and greedy decoding. It
checks all output token IDs, including EOS, for exact equality. The native
test does not mount vision_ops.py or qwen.cu. To isolate regressions use
-Op embedding, index, pos, cast, cat, trig, rope, rms, softmax, warp,
silu, argmax, stop or kv. The CUB prefix scan currently supports only
single-block launches. Multi-block lookback needs additional memory
ordering and synchronization support.
The native path is experimental. The translator handles a subset of SM80
instructions and may trap on unresolved device calls or constant tables
(including large-angle trigonometric range reduction).
qwen-smoke uses random weights
and a reduced vocabulary for a structural check only.

The adapted path uses the official checkpoint in FP32, PyTorch matrix
multiplications via ZLUDA BLAS and test-specific NVRTC kernels for the
other forward operations. CPU code prepares constants, tokenizes, selects
the highest logit and decodes. Single sequence, 128 input positions,
no KV cache, no training. This is a correctness probe, not a benchmark.

### Local SSUI and Hugging Face probes

After the Qwen dependencies and hooks are installed, these offline checks
mount existing weights read-only. They compare the first FP32 output tensor
with CPU at atol=rtol=0.001. Each command exits nonzero on mismatch.
Run ./tests/integration/test.ps1 -Suite ssui for all four with additional log checks.

    ./tests/integration/torch.ps1 -Hook -Blas -Op bge
    ./tests/integration/torch.ps1 -Hook -Blas -Op cosy
    ./tests/integration/torch.ps1 -Hook -Blas -Op clip
    ./tests/integration/torch.ps1 -Hook -Blas -Op whisper -NoCudnn

BGE-small-zh-v1.5 reads the local HF snapshot and checks the BERT hidden
states. CosyVoice-BlankEN checks Qwen2 logits only. CLIP uses 77 fixed IDs
and the text encoder weights from DreamShaper 8. Whisper Base remaps
OpenAI checkpoint names for strict Transformers loading and uses seeded
synthetic mel features plus four decoder IDs. Use -NoCudnn for Whisper. PyTorch
then runs its own convolution path. Use -Dnn instead to run both convolutions via MIOpen (see below).
These checks cover the text components of DreamShaper and CosyVoice only.

For an optional greedy transcription check, place a mono 16 kHz PCM16
sample in .local/speech.wav and the OpenAI Whisper multilingual.tiktoken
file in .local/. On Windows with an English SAPI voice and SSUI installed,
the following creates missing assets and runs the test.

    if (!(Test-Path .local/speech.wav)) {
        $voice=New-Object -ComObject SAPI.SpVoice
        $voice.Voice=$voice.GetVoices("Language=409").Item(0)
        $stream=New-Object -ComObject SAPI.SpFileStream
        $stream.Format.Type=18
        $stream.Open("$PWD\.local\speech.wav",3,$false)
        try {
            $voice.AudioOutputStream=$stream
            [void]$voice.Speak("Hello world. One, two, three.")
        } finally { $stream.Close() }
    }
    if (!(Test-Path .local/multilingual.tiktoken)) {
        Copy-Item ~/Workspace/SSUI/.venv/Lib/site-packages/whisper/assets/multilingual.tiktoken .local/
    }
    ./tests/integration/torch.ps1 -Hook -Blas -Op whisper -NoCudnn -SpeechTest

This extra check compares generated token IDs exactly. Inspect stderr too.
The sample matched CPU, but CUB DeviceSelectSweepKernel translation failed
in timestamp processing. Timestamp selection remains unverified.

### cuDNN 9 convolution on WSL2

After setup-hook and setup-blas, stage MIOpen and rocRAND in a separate volume.
The original PyTorch image stays unchanged.

    ./tests/integration/setup/setup-dnn.ps1
    ./tests/integration/torch.ps1 -Hook -Blas -Dnn -Op dnn
    ./tests/integration/torch.ps1 -Hook -Blas -Dnn -Op whisper
    ./tests/integration/test.ps1 -Suite ssui -Dnn

-Dnn preloads ZLUDA libcudnn.so.9 and sets TORCH_CUDNN_V8_API_DISABLED=1
to select the legacy convolution API. PyTorch cuDNN remains enabled.
The image may also map NVIDIA libcudnn. Check for miopenRunSolution in
the log to verify actual dispatch. The suite requires two calls for Whisper.
The direct probe uses aten.cudnn_convolution with FP32 inputs and the
default allow_tf32 setting, comparing three shapes against CPU.

Run the complete DNN regression suite after installing the vision and
Whisper assets. Re-run setup-dnn after updating hook/src/dnn/dnn.c.

    ./tests/integration/setup/setup-assets.ps1 -Set vision
    ./tests/integration/test.ps1 -Suite dnn

This runs the direct probe twice (default and -Op dnn-strict), ResNet18,
SqueezeNet 1.1, MobileNetV2 and Whisper Base. The vision checks use native
torchvision operators. Spatial inference BatchNorm maps to MIOpen on
the calling HIP stream. MaxPool2d uses PyTorch's translated CUDA kernel.
The shim depends on the pinned ZLUDA tensor descriptor ABI.

For explicit FMA mode, the forward v7 query restricts FP32 candidates to
MIOpen GEMM on the tested R9700. It returns unsupported if no matching
candidate is available. The strict probe also checks a single-tap convolution
for exact preservation of 1 + 2^-13. This does not establish bitwise parity
for arbitrary convolutions. Graph API, training, mixed precision and
non-spatial BatchNorm remain outside this test suite.

### cuDNN backend graph probes and Stable Diffusion

After setup-hook, setup-blas, setup-dnn and the Qwen Transformers packages:

    ./tests/integration/setup/setup-graph.ps1
    ./tests/integration/test.ps1 -Suite graph
    ./tests/integration/torch.ps1 -Hook -Blas -Graph -Op gn
    ./tests/integration/torch.ps1 -Hook -Blas -Graph -Op sdops

-Graph opts in to PyTorch's cuDNN frontend. The pinned 9.1 ABI has seven
backend functions and 34 descriptor kinds. hook/src/dnn/graph.cpp implements the
entry points, owns immutable descriptor snapshots, orders nodes by UID,
allocates virtual tensors in the caller's workspace and reuses per-node
scratch. Nodes execute sequentially on the caller's HIP stream. This is
distinct from CUDA Graph capture or compiling a fused GPU kernel.

Run setup-graph after updating the shim. It needs Ubuntu WSL g++ and its
matching C++ headers, plus the pinned ROCm hip-dev header package. Headers
for HIPRTC are staged in rcd-graph-std and mounted read-only.

The graph suite runs three forward probes, grad and dag. The suite
checks the following paths on the R9700.

| Path | Scope |
| --- | --- |
| cuDNN convolution | 2D cross-correlation with symmetric padding, forward, data and filter gradients, groups 1 and 2, NCHW and channels-last, FP32, FP16 and BF16 with FP32 computation |
| Graph execution | Reordered dependencies, virtual tensors, plan reuse, multiple outputs, reversed UID bindings, invalid descriptor, missing input and cycle rejection |
| Pointwise | Conv + bias + ReLU, ReLU, sigmoid, tanh and ELU forward and backward |
| Matrix and tensor operations | Batched dense matmul with FP32 accumulation, sum reduction, concat and reshape |
| Pooling | Max and average forward and backward with integer windows, no index output |
| Normalization | Spatial FP32 BatchNorm training and backward, stats, training finalize, running statistics and equivalent affine gradients |
| RNG and signals | Seeded FP32 unit uniform and normal using rocRAND Philox, local HIP signal set and wait |
| Metadata | Lifecycle for all 34 kinds and readback for intermediate, layout and knob descriptors |

The matrix covers selected combinations. General strided tensors, 3D
convolution, arbitrary pointwise modes, layer/instance normalization,
attention graphs, engine tuning and JSON plan serialization are outside
the validated scope. Random streams are not guaranteed bit-identical to
NVIDIA. Signals were tested on one device only. The graph tests compare
numerical outputs against CPU and require actual GPU dispatch.

The offline SD probe uses the local SSUI video-smoke/sd1/dreamshaper_8.safetensors
checkpoint and the cached stable-diffusion-v1-5/stable-diffusion-v1-5
configuration and tokenizer. No safety-checker weights are loaded. This is
a local test with a fixed landscape prompt. It runs CLIP, UNet and the VAE
decoder on CUDA in FP32 using eager attention and a CPU-seeded generator.

    ./tests/integration/setup/setup-sd.ps1
    ./tests/integration/torch.ps1 -Hook -Blas -Graph -Op sd

The image is written to .local/sdout/lighthouse.png.

Add -SdSize 512 to use 512 x 512 and 20 DDIM steps, writing
.local/sdout/lighthouse512.png. The default is 256 x 256 and 12 steps.
Neither image is an end-to-end FP16/BF16 benchmark. The graph regression
covers both reduced storage formats at 16 and 320 input channels.

### Full TensorFlow models

After the cross-framework setup, run the following from PowerShell 7.

    ./tests/integration/test.ps1 -Suite tensorflow
    ./tests/integration/setup/setup-assets.ps1 -Set imagenet
    ./tests/integration/test.ps1 -Suite tensorflow -ImageNet

The first command checks max and average pooling with VALID and SAME padding,
softmax, reductions and the scalar and packed PTX half comparisons. It runs
five steps of Keras SGD on the same 128 MNIST examples on both devices,
checking gradients are on the requested device and comparing losses and final
weights against CPU. It then trains three Keras models on CPU using 8,192
examples for three epochs and compares inference on all 10,000 test images.
Both classifiers use Softmax. The CNN includes MaxPooling2D and BatchNormalization.
The third model reconstructs images through a 32-unit bottleneck.

The second command stages Keras ImageNet weights and the PyTorch Hub dog photo.
The third repeats the suite and runs MobileNetV2, EfficientNetB0 and ResNet50.
For one model, use the following command after setup.

    ./tests/integration/torch.ps1 -Op tensorflow -Hook -Blas -Graph -ImageNet MobileNetV2

Inference runs offline. The same CPU-initialized Keras model is called under
explicit CPU and GPU device scopes with soft placement disabled. The ImageNet
probe checks all 1,000 probabilities and top-1 agreement on one center crop.
It does not measure dataset accuracy. Look in .local for ops.log, tf-train.log,
tensorflow-models.log and the logs named after each ImageNet model.

Implementation notes

* The TensorFlow launcher preloads dnn9.so, a versioned cuDNN proxy with a
  dependency on the pinned ZLUDA library. Rebuild it with build-hook.ps1 -Target dnn9 -Stage
  after editing dnn.c or pooling.inc. setup-tensorflow.ps1 also builds it.
* The HIPRTC pooling kernel supports FP32 2D forward on one device and context.
  Pooling backward and mixed precision pooling are outside this test.
* The launcher exposes the CUDA compiler libdevice directory read-only for
  TensorFlow JIT. Fatbin PTX extraction lowers register-only set.eq.f16 and
  set.eq.f16x2 to per-lane comparisons and floating-point selections, allowing
  a module with these instructions to load even for an unrelated FP32 kernel.
  Rebuild with setup-hook.ps1 to refresh the translation cache version.

### WSL2 cross-framework checks on Radeon AI PRO R9700

Run from the project root after the normal WSL, hook, BLAS, cuDNN and
ImageNet fixture setup. Use trusted binaries only.

```powershell
./tests/integration/setup/setup-providers.ps1
./tests/integration/test.ps1 -Suite providers
./tests/integration/tensorrt/test-trt-build.ps1
```

The provider suite exports pretrained ResNet18 once and runs ONNX Runtime
1.21 separately. With graph optimizations off and CPU fallback disabled,
all 49 profiled node events used CUDAExecutionProvider. The suite also
creates a TensorRT Lean runtime. The separate builder test downloads
multi-GB TensorRT 10.8.0.43 packages to tmpfs and requires substantial RAM.
It selects an experimental SM80 driver shim with deferred module loading
and tests engine creation, deserialization and four FP32 ReLU inputs.
Unsupported tactics can fail during selection. The default check covers a single layer. Keep the experimental driver out of normal workloads.

```powershell
./tests/integration/setup/stage-tf180.ps1
./tests/integration/torch.ps1 -TFRoot -Hook -Graph -Blas -Op tensorflow
foreach ($model in 'MobileNetV2','ResNet50','EfficientNetB0') {
    ./tests/integration/torch.ps1 -TFRoot -Hook -Graph -Blas -Op tensorflow -ImageNet $model
}
```

Staging requires Python 3.11+ with requests and space for compressed
layers and an expanded Docker volume. It verifies the pinned config and
18 layer hashes for tensorflow/tensorflow:2.18.0-gpu. It overlays the
extracted /usr read-only on a CUDA Ubuntu carrier. OCI whiteouts and
original image startup settings are not reproduced. This validates
the packaged TensorFlow runtime only. All three pretrained classifiers
matched the CPU top class 258 on one dog photo.

#### Experimental TensorRT ResNet18 check

After setup-providers.ps1, run the following in PowerShell.

```powershell
./tests/integration/tensorrt/test-trt-build.ps1 -Prefix
# Full network with two TensorRT engines
./tests/integration/tensorrt/test-trt-build.ps1 -ResNet18
```

The prefix extracts the first five ONNX nodes through the first ReLU
of the first residual block. The GPU engine runs two convolutions,
two ReLUs and a max pool. ONNX Runtime CPU supplies reference values
in a separate process. Compare all 200704 FP32 activations.
Both modes use an experimental 4 MiB timing estimate when CUDA reports
zero L2 and restrict SM80 FP32 implicit GEMM to two-stage tactics after
observed stalls. These settings apply only to the test process.
The full test splits the original ONNX graph at global average pooling.
Convolution outputs feeding residual additions are marked as extra
outputs to avoid unavailable fused tactics. The feature engine uses
optimization level 3 and the classification engine uses level 0.
Both run on the same stream with one shared device buffer. Compare all
1000 logits with ONNX Runtime CPU before and during measurement.
The diagnostic -ResNet18 -SingleEngine path still fails Myelin timing
for the classifier. Some unsupported candidate kernels are skipped.
Rebuild with ./tests/integration/setup/setup-hook.ps1 after changing the translator.
The cache remembers deterministic unsupported-instruction errors for
whole modules until the translator version or module changes.

### Historical R9700 FP32 inference benchmark before handle reuse

With the WSL hook, BLAS, DNN, Graph, vision, Keras weights and TFRoot
fixtures above staged, run `./tests/integration/benchmarks/bench-inference.ps1` from PowerShell.
Select individual cases with `-Cases pt,tf` or `-Cases trt`. The latter
downloads a pinned 3.1 GB TensorRT wheel into temporary RAM and trains
a 784-64-10 ReLU classifier on CPU for three epochs. Keep enough RAM
free for extraction. Logs under .local/bench-{pt,tf,trt}.log contain a
BENCH JSON record with raw per-batch samples.

| Framework and model | Batch | Median ms | P95 ms | Images/s |
|---|---:|---:|---:|---:|
| PyTorch 2.6 ResNet18 | 1 | 165.58 | 173.46 | 6.01 |
| TensorFlow 2.18 MobileNetV2 | 1 | 169.66 | 177.27 | 5.91 |
| TensorRT 10.8 MNIST MLP | 16 | 0.604 | 0.694 | 26295 |

These historical measurements use the second successful run per case, five warmups and
20 synchronous batches. Inputs are device resident. Host timing includes
framework dispatch, enabled diagnostic logging and output readback.
CPU comparisons run outside the timer. Throughput uses total elapsed
sample time. Each ImageNet test repeats one photo. TensorFlow runs eager
with CPU-created weights and strict GPU execution. TensorRT validates
all 10000 MNIST test cases first (96.23% accuracy, zero top-1 differences)
then times a fixed batch of 16. It uses the experimental SM80 profile,
4 MiB L2 estimate and builder optimization level zero because default
Myelin autotuning fails. Different workloads preclude framework rankings.


### Extended regression on R9700

Use PowerShell 7 with the prerequisites above and the Qwen setup in
[QBENCH.md](../tests/integration/pytorch/QBENCH.md). Run the extra cases separately or use
the combined stack check. Each TensorRT case downloads its own 3.1 GB
wheel into a temporary container.

```powershell
./tests/integration/benchmarks/bench-inference.ps1 -Cases resnet50,trt18
./tests/integration/test.ps1 -Suite qbench
# Full stack including the original three cases and the extra cases
./tests/integration/verify-stack.ps1 -IncludeBenchmarks
```

ResNet50 runs the same image in eager mode and then with tf.function,
with XLA disabled. Both paths validate the full probability vector.
Qwen writes .local/qbench-summary.json and checks matching greedy tokens
between math and Flash Attention for each precision. Timing is reported
separately from correctness gates because host load and first-use
compilation affect latency. The Qwen probe uses an SDPA adapter and
the three timed repeats described in QBENCH.md.

### ResNet handle reuse profiling

After staging the DNN and graph hooks, use PowerShell 7 from the repo root.

```powershell
./tests/integration/benchmarks/profile-resnet.ps1 -Matrix -TensorFlow -NativePython "C:\path\to\ROCm\python.exe"
wsl -d Ubuntu -- python3 hook/tests/check_mi_reuse.py
```

The optional native interpreter needs ROCm PyTorch, torchvision, Pillow
and NumPy. Omit -NativePython to run the container cases alone.
With -Matrix, baseline, quiet, async and both disable handle reuse.
Quiet disables the explicit verbose MIOpen flags. Async removes forced
CUDA launch blocking. Compare both with reuse to isolate the handle
change. Both still copy every measured output back to the host.
The default pair omits the first three controls. TensorFlow runs
ResNet50 in eager and graph modes with the same two handle settings.

Each measurement uses 5 warmups and 20 timed batch-one forwards after
a correctness pass. The additional two-stream check compares eight
alternating original and flipped inputs with CPU references.
HOST_MS records mean host time inside leaf modules over another ten
passes. GPU work may overlap and move synchronization costs between
modules. These values are not device kernel timings.

The DNN hook retains one idle MIOpen handle per live cuDNN context.
It checks out handles exclusively and rebinds the current stream for
each call. Context teardown drops the idle handle. Failed operations
discard their handles. Graph execution shares the same pool if the
DNN hook exports it. Use -NoMiReuse for the control path. The Linux
lifecycle test uses a stub library and checks overlapping checkouts,
context isolation, failed stream rebinding and destruction.
