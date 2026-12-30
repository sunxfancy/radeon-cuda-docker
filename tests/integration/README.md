# GPU integration tests

[中文](README.cn.md)

### Five application checks

Use the same staged worker, driver build and volumes as the math checks below,
plus cuDNN headers for the graph target and the `rcd-dnn-721` volume.
Put the [bus photo](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg),
[ShuffleNet](https://download.pytorch.org/models/shufflenetv2_x0.5-f707e7126e.pth),
[LR-ASPP](https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth)
and [RAFT](https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth)
in the assets directory with their original filenames.

```powershell
wsl -- cmake --build build/hook --target driver sm90 registration blas graph dnn fft
./tests/integration/pytorch/five_apps.ps1 -HookDir .local/hook -DriverDir build/hook/lib -Assets .local/suite/five
```

Each case starts a separate offline container with an empty translation cache.
The checks compare CPU and GPU color clustering, Whisper log-Mel features on
a generated chirp, classification, segmentation and flow on two shifted crops.
Only Whisper uses the experimental driver target with `RCD_NVRTC_SM80=1` to
expose 8.0 for the provider's 8.5 device. This affects the entire test process.
RAFT selects native PyTorch CUDA grid sampling because the cuDNN sampler is
unsupported. Use `-Cases flow` to run just that case.

### PyTorch INT4, INT8, CSR and FFT on WSL2

Use a rebuilt worker and matching version in the staged hook directory. The
example uses an existing WSL CMake build of `hook` with the driver enabled.
It needs the local `vllm/vllm-openai:v0.6.6` image and the WSL, math and BLAS
volumes checked by the runner. The hook and driver paths are examples.

```powershell
wsl -- cmake --build build/hook --target driver registration blas int8 fft
./tests/integration/pytorch/torch_math.ps1 -HookDir .local/hook -DriverDir build/hook/lib
```

The runner uses an empty translation cache and checks synchronized GPU results
against CPU references. INT4 uses the packed PyTorch operator with BF16 inputs.
CSR uses the image's cuSPARSE. Two optional libraries are preloaded only for
this test. `int8.so` reads the image's cuBLASLt descriptors and routes the
single-batch T/N INT8 product with INT32 accumulation to rocBLAS. `fft.so`
maps single-device FP32/FP64 Xt plans to ZLUDA's typed cuFFT operations.
Neither adapter changes the default container configuration.

### CuPy 13.6 on WSL2

Use the staged hook tools and WSL/math volumes described below, including
a rebuilt worker. From the repository root, install the Linux wheels into
a private directory using PowerShell and the local test image.

```powershell
New-Item -ItemType Directory -Force .local/suite | Out-Null
docker run --rm -v "${PWD}/.local/suite:/out" --entrypoint python pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime -m pip install --target /out/lib --no-deps cupy-cuda12x==13.6.0 fastrlock==0.8.4
```

In WSL, use the CUDA 12.8 headers and Clang required by the hook build.
Staging downloads about 768 MB of verified AMD packages if absent.

```bash
bash tests/integration/cupy/stage-solver.sh
cmake -S hook -B .local/drv -DRCD_CUDA_INCLUDE="$PWD/.local/cuda128" \
  -DRCD_CUPY_SOLVER_EXTENSION="$(realpath .local/suite/lib/cupy_backends/cuda/libs/cusolver*.so)"
cmake --build .local/drv --target sm90 registration cupy_solver
```

Back in PowerShell, adjust staging paths as needed.

```powershell
./tests/integration/cupy/run.ps1 -HookDir .local/suite/testhook -BuildLib .local/drv/lib -Packages .local/suite/lib -SolverLib .local/suite/solver/opt/rocm-7.2.1/lib
```

The offline probe uses experimental SM90 reporting, in-process rocFFT
compilation and a wheel-specific cuSOLVER adapter. The adapter supports
real FP32/FP64 dense gesvd on the default stream only. Other imported
solver methods return NOT_SUPPORTED. Keep this library isolated from
other applications. Rebuild it when the wheel changes.

### Experimental GPU texture sampling on WSL2

Build the optional `software_texture` target with full CUDA 12.8 runtime
headers, including `crt/`. Rebuild the SM90 shim and Linux worker together.
Stage the worker and CUDA tools under `$hook/bin` and unpack the Linux
Python 3.12 wheels for pycolmap-cuda12 4.2.1 and astra-toolbox 2.6.0
with their libraries in `$pkg`. The runner uses the local
`vllm/vllm-openai:v0.6.6` image and WSL runtime and math volumes.

```powershell
./tests/integration/cuda/texture_apps.ps1 -HookDir $hook -DriverDir $lib -Sm90Dir $sm90 -Packages $pkg -Texture "$lib/texture.so"
```

Only use this preload in isolated single-device tests with the matching
worker. It replaces runtime texture handles with GPU descriptors for linear
32-bit fetches and unnormalized 2D float sampling. It cannot mix with native
arrays or unmodified texture instructions. SIFT alone sets
`RCD_SIFT_DEFER_TEXTURE=1` to retain two recently released descriptors
until eviction or process exit. The tests check an eight-pixel translation,
projection mass and five SIRT iterations. They do not certify all texture modes.

### RAPIDS cuDF 24.12 on WSL2

Stage the rebuilt Linux worker in `HookDir/bin` alongside the CUDA tools,
the new registration hook and the experimental SM90 driver pair
(`libcuda.so` and `libcuda.so.1`). With the WSL runtime and math volumes
installed and `rapidsai/base:24.12-cuda12.5-py3.12` available locally, run

```powershell
./tests/integration/rapids/run.ps1 -HookDir .local/suite/testhook -Registration .local/hbuild/lib/register.so -Sm90Dir .local/suite/sm90
```

Adjust these local staging paths. The isolated test uses per-kernel PTX,
checks inner joins as multisets, and verifies arithmetic, sum, sort, boolean
selection and grouped sums against CPU values. The NVIDIA binding avoids
Numba's one-argument ctypes call to the two-argument context API. This image
may warn that the optional Numba codegen version probe failed. The test
does not exercise Numba JIT. Do not infer support for other joins or types.

For additional application checks, append one row of options to the command
above. Replace `$blas` with the path to the rebuilt hook's `libcublas.so.12`.
The runner explicitly loads the ZLUDA provider before Conda can select its
own cuBLAS. UMAP, PageRank and XGBoost use 192 MiB of container shared memory.

| Options | Check |
| --- | --- |
| `-BlasHook $blas` | FP32 vector and matrix operations across three streams and two pointer modes |
| `-BlasHook $blas -UmapInit spectral` | Finite 48 × 2 embedding and separation of two clusters. Use `random` for the other initialization |
| `-BlasHook $blas -Workload pagerank` | Three-node directed graph against 200 CPU iterations |
| `-BlasHook $blas -Workload xgboost` | Three histogram boosting rounds, class labels and CPU prediction probabilities |

Use CUDA 12.8 `cuobjdump` in the staged hook for XGBoost. Version 13.5
rejected an embedded SM80 image in this build. Cold PTX compilation may take several minutes.

### vLLM FP16 SiLU on WSL2

With the local `vllm/vllm-openai:v0.6.6` image, installed WSL and math
volumes, and a staged Linux hook directory containing the rebuilt
`bin/rcd-het`, CUDA tools, version file and driver shim, run

```powershell
./tests/integration/pytorch/vllm_silu.ps1 -HookDir .local/suite/testhook -Registration .local/hbuild/lib/register.so
```

Use your own staging paths. Registration defaults to `register.so` in the
hook directory. The offline probe uses per-kernel loading and checks three
output shapes against CPU FP32 with atol 0.001 and rtol 0.002.
`RCD_STRICT_ERRORS=1` asks the registration hook to log failed launches
and report the latest pending failure once at the next successful
intercepted device synchronization on the same thread. An intercepted
`cudaGetLastError` clears it. Direct library calls can bypass the hook.
The probe also compares a 32 × 896 FP16 embedding lookup exactly against
CPU indexing, including repeated IDs and both boundary rows. It exercises
the SM80 assertion call translation with valid indices. It does not test
out-of-range execution or full model generation.

Run these commands from the repository root in PowerShell 7. Listing cases
does not require Docker or a GPU.

```powershell
./tests/integration/test.ps1 -List
```

For GPU runs, follow the [setup guide](../../docs/setup.md) first.
The Windows launchers use WSL2 and Docker Desktop. Prepare the libraries,
images and model data required by the selected suite.

```powershell
# Compare TensorFlow GPU operators with CPU results and check FP16 equality.
./tests/integration/test.ps1 -Suite tensorflow -Case ops

# Recheck the existing log without launching a container.
./tests/integration/test.ps1 -Suite tensorflow -Case ops -CheckExisting
```

The runner writes logs under `.local/` and fails if a selected case fails
or lacks the expected evidence. Existing logs describe an earlier run.
Omit `-Case` to run a whole suite. See [contributing](../../CONTRIBUTING.md)
for suite options and [benchmarks](../../docs/benchmarks.md) for measurements.

| Location | Purpose |
| --- | --- |
| [test.ps1](test.ps1) | Select suites, run cases and check their logs |
| [setup/](setup/setup-runtime.ps1) | Build probes and prepare dependencies, assets and Docker volumes |
| [cuda/](cuda/probe.c) | CUDA driver and runtime probes |
| [pytorch/](pytorch/verify-torch.ps1) | PyTorch models, Qwen and native worker verification |
| [tensorflow/](tensorflow/tensorflow_ops.py) | TensorFlow operators, models and training |
| [onnxruntime/](onnxruntime/ort_probe.py) | ONNX export and provider checks |
| [tensorrt/](tensorrt/test-trt-build.ps1) | TensorRT engine builds, reference outputs and inference |
| [benchmarks/](benchmarks/bench-inference.ps1) | Benchmark launchers, profiling and result checks |
| [../tools/](../tools/rcd_measure.py) | Shared test utilities |

Keep offline Python tests in [../unit/](../unit/test_lift.py). Run them with
`python -m unittest discover -v`. Rust and golden tests live in
[lift](../../lift/README.md).

### vLLM 0.6.6 single-sequence Qwen compatibility probe

```powershell
./tests/integration/pytorch/vllm_qwen.ps1 -ModelDir .local/llm -HookDir .local/suite/testhook -DriverDir .local/drv/lib
```

Use the local image and runtime volumes above. The driver directory must contain
register.so, libcuda.so.1 and libcublas.so.12. The probe uses vLLM's FP16
FlashAttention prefill, paged cache writes, fused RMSNorm and CUB sorting.
The decoder calls vLLM's split-KV kernel directly. For two SM80 instruction
images in this wheel, the translator holds the query fragments in registers
before reusing the query tile for values. This reduces dynamic shared memory
from 72 to 64 KiB per block. Rebuild the translator, driver and registration
hook together. Other kernel images retain their original memory requests.
The probe checks the split-KV launch log and compares five greedy tokens
with a Transformers CPU FP32 reference for one Qwen2.5-0.5B-Instruct request.
It does not validate concurrent serving.

Use matching staged binaries for the offline attention checks.

```powershell
./tests/integration/pytorch/vllm_silu.ps1 -Flash -HookDir .local/suite/testhook -DriverDir .local/drv/lib -Registration .local/drv/lib/register.so
```

This checks causal FP16 GQA at lengths 9, 32 and 129 and paged split-KV
decoding at nine lengths from 10 to 303, including 255, 256 and 257.
The gather adapter runs separately as a control. There is no fallback.
CPU FP32 reference tolerances are atol 0.003 and rtol 0.005.

The vllm_silu.ps1 probe also checks FP16 fused residual addition and RMSNorm
at widths 128, 256, 896 and 1024. Residuals must match exactly. Normalized
outputs use atol 0.001 and rtol 0.002.
Stable FP32 sorting uses duplicate keys at lengths 4097, 8192 and 151936.
Both sorted values and original indices must match the CPU exactly.
