# Native hooks

The Linux x86-64 interposers translate CUDA driver and runtime calls at
the shared-library boundary. The default build is CPU-only. It needs a
C/C++ compiler, CMake 3.20+, Python 3, Clang for declaration parsing and
the CUDA 12.8 driver and runtime headers. No NVIDIA GPU, driver, nvcc, Docker daemon,
ROCm installation or complete CUDA Toolkit is needed to build or run the
CPU tests.

## Build and test

Run from the repository root in Linux or WSL Ubuntu. The pinned runtime and NVCC
wheels supply the API and CRT headers. Skip pip if both are staged. To use another copy of CUDA 12.8, pass
`-DRCD_CUDA_INCLUDE=/path/to/directory/containing/cuda.h` to CMake.

```sh
sudo apt-get install build-essential cmake clang python3 python3-pip binutils
python3 -m pip install --target .local/headers --only-binary=:all: --no-deps nvidia-cuda-runtime-cu12==12.8.90 nvidia-cuda-nvcc-cu12==12.9.86
cmake -S hook -B build/hook -DRCD_TESTS=ON
cmake --build build/hook --parallel 4
ctest --test-dir build/hook --output-on-failure
```

The ABI test checks required exports, provider dependencies, SONAMEs and
search paths. The lifecycle test uses a fake MIOpen provider to exercise
handle reuse and cleanup. Neither test calls a GPU. For the same build
and tests used by Linux CI, run `bash tools/check-linux.sh` after staging
the header.

## Targets and artifacts

Paths are relative to `build/hook/lib/`. Build a specific optional target
with `cmake --build build/hook --target NAME`. For a DNN or BLAS build
without CUDA headers, configure a separate build with
`-DRCD_BUILD_DRIVER=OFF`.

| Target | Output | Purpose |
| --- | --- | --- |
| driver | libcuda.so.1 | Module loading, library handles, stream, pitched memory, common stubs and HIP routing |
| software_texture | texture.so | GPU sampling for linear, 2D, layered 2D and trilinear FP32 volume textures |
| registration | register.so | CUDA runtime registration and launch interception |
| blas | libcublas.so.12 | cuBLAS pointer mode adapter |
| dnn | dnn.so | cuDNN descriptor and MIOpen handle support |
| dnn9 | dnn9.so | cuDNN 9 proxy including pooling |
| deferred | deferred/libcuda.so.1 | Opt-in delayed module loading |
| sm90 | sm90/libcuda.so.1 | Isolated device reporting experiment |
| graph | graph.so | Backend Graph execution and attention matching, needs staged cuDNN headers |
| flash | flash.so | AOTriton integration, needs HIP headers and AOTriton |
| torch_router | torch-router.so | Framework-specific dispatch, needs the pinned ATen headers |

The first six targets are built by default. The optional adapters take
`RCD_DNN_INCLUDE`, `RCD_AOT_ROOT` and `RCD_TORCH_INCLUDE` respectively.
The WSL setup scripts stage these dependencies. The driver variants
share the dispatch objects and compile their own module entry points.

**Never deploy the contents of `link-only/`.** Those empty shared
libraries only record the provider names for the ELF loader. At runtime
the real provider libraries come from ZLUDA. The setup scripts copy
selected outputs, stage the Rust worker and standalone CUDA utilities
for translation, and update the cache version. See the
[WSL setup guide](../docs/setup.md) for runtime requirements.

## Changing dispatch

- [hip_routes.inc](src/driver/hip_routes.inc) is a hand-maintained X-macro
  list. [hip_api.c](src/driver/hip_api.c) uses it twice to keep function
  definitions and lookup routing consistent.
- [generate_api.py](tools/generate_api.py) reads the pinned
  [route snapshot](tools/zluda_routes.json) and uses Clang to check the
  paired declarations in cuda.h. CMake writes
  `generated/generated_streams.inc` inside the build tree. Change the
  policy or its inputs and rebuild. Never edit the generated file.
- Generating wrappers requires no audit logs. The optional
  [live audit](../tests/integration/audit.ps1) also checks the observed provider exports
  and writes the stream report after staging the runtime.

