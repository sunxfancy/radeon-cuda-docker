# CUDA versus native ROCm on the Radeon AI PRO R9700

[中文](rocm-performance.cn.md) · [Hardware validation](benchmarks.md) · [Scripts](../benchmarks/run.ps1) · [Attention samples](../benchmarks/results/r9700/adapter.txt) · [CSV](../benchmarks/results/r9700/summary.csv)

On 2026-12-29, the CUDA library path delivered **99.4–100.3% of native GEMM throughput**. Qwen decoded **84.24 versus 92.02 tokens/s** with the AOTriton adapter. Attention was the most sensitive to backend selection. At 512 × 512 the direct CUDA run took 691 µs, the adapter took 25 µs and Windows ROCm took 39 µs.

These are synchronized wall-clock medians after warmup. Relative throughput is CUDA divided by ROCm for rates and ROCm divided by CUDA for elapsed times. A value above 100% can reflect different backends, clocks or noise. There is no aggregate score.

## Same-container comparisons

Both paths ran on the same GPU in a WSL2 Docker process with ROCm 7.2.1. The harness alternated execution order across nine measured batches. It mounted local driver builds and runtime volumes directly. This bypassed installer and runtime registration.

### Matrix multiplication, FFT and dispatch

| Test | Unit | Native ROCm | CUDA path | Relative throughput |
| --- | --- | ---: | ---: | ---: |
| FP16 GEMM 1024 | TFLOP/s | 81.4962 | 81.2202 | 99.66% |
| FP16 GEMM 4096 | TFLOP/s | 142.2829 | 141.8362 | 99.69% |
| BF16 GEMM 1024 | TFLOP/s | 78.1671 | 77.7257 | 99.44% |
| BF16 GEMM 4096 | TFLOP/s | 134.527 | 134.9241 | 100.3% |
| FP32 GEMM 1024 | TFLOP/s | 12.5054 | 12.5153 | 100.08% |
| FP32 GEMM 4096 | TFLOP/s | 16.226 | 16.245 | 100.12% |
| FFT 512 | µs | 14.002 | 13.8764 | 100.91% |
| FFT 4096 | µs | 240.6486 | 249.0392 | 96.63% |
| Batched launch | µs | 1.4817 | 1.4816 | 100.01% |
| Sync per launch | µs | 65.7675 | 69.7139 | 94.34% |
| SHOC Reduction | µs | 594.25 | 552.018 | 107.65% |

- [Library calls](../benchmarks/lib.py) use the PyTorch 2.6 CUDA 12.4 image. Square NN GEMM compares rocBLAS with cuBLAS using FP32 accumulation, 500 calls at 1024 and 24 at 4096 per batch. A seeded CPU matrix product checks the output. Both APIs can reach the same ROCm library. These numbers do not measure custom Tensor Core kernels.
- hipFFT and cuFFT run 100 forward complex FP32 transforms per measurement, each with 2,048 independent signals. NumPy checks a shifted impulse.
- [Dispatch](../benchmarks/micro.cpp) uses one 32-thread block. The batched test divides total time including the final sync by 5,000. Synchronizing every launch over 100 calls added 3.95 µs versus HIP. [SHOC Reduction](https://github.com/vetter/shoc/blob/00b25e2751dde4f1d7c595cadbb7fdb0873257b0/src/cuda/level1/reduction/reduction_kernel.h) uses a float specialization with static shared memory, 64 blocks of 256 threads and 2²⁶ elements. The harness checks all partial sums outside the timer.

### Memory and arithmetic

| Test | Unit | Native ROCm | CUDA path | Relative throughput |
| --- | --- | ---: | ---: | ---: |
| copy | GB/s | 572.809 | 605.812 | 105.76% |
| mul | GB/s | 572.447 | 572.688 | 100.04% |
| add | GB/s | 582.427 | 583.249 | 100.14% |
| triad | GB/s | 582.98 | 582.201 | 99.87% |
| nstream | GB/s | 576.004 | 576.281 | 100.05% |
| FP32 FMA | TFLOP/s | 23.8854 | 23.5253 | 98.49% |

[Five BabelStream kernels](https://github.com/UoB-HPC/BabelStream/tree/e01b4a41c98c09c5dfba486efe09cf2e8cd138b8) use three 256 MiB FP32 arrays. The separate FMA probe uses 2²³ elements and 512 dependent FMAs per thread. Each batch runs 40 launches. Copy varied substantially across runs. These and the SHOC measurements use custom harnesses, not official suite scores. The [stream harness](../benchmarks/stream.cpp) and dispatch tests compile matching source with NVCC 12.8.1 to compute_80 PTX and HIPRTC to gfx1201. Both verify output.

## Framework comparisons across operating systems

[PyTorch 2.9.1](../benchmarks/ops.py) ran on Windows ROCm 7.2.1 and Docker CUDA 13.0. OS, WSL and backend differences are included. These ratios cannot isolate translation overhead.

### FP16 attention and operators

| Test | Unit | Native ROCm | CUDA path | Relative throughput |
| --- | --- | ---: | ---: | ---: |
| Eager 128x128 | µs | 54.14 | 42.99 | 125.94% |
| AOTriton SDPA 128x128 | µs | 16.98 | 32.2 | 52.73% |
| Eager 512x512 | µs | 56.1 | 54.18 | 103.54% |
| AOTriton SDPA 512x512 | µs | 38.66 | 25.07 | 154.21% |
| Eager 1x2048 | µs | 55.82 | 57.56 | 96.98% |
| AOTriton SDPA 1x2048 | µs | 103.27 | 54.73 | 188.69% |
| Eager 2048x2048 | µs | 842.69 | 949.01 | 88.8% |
| AOTriton SDPA 2048x2048 | µs | 228.93 | 120.47 | 190.03% |
| SiLU 1024 | µs | 2.56 | 3.5 | 73.14% |
| LayerNorm 1024 | µs | 5.71 | 5.96 | 95.81% |
| SiLU 1048576 | µs | 6.03 | 6.61 | 91.23% |
| LayerNorm 1048576 | µs | 9.48 | 9.59 | 98.85% |
| Direct SDPA 128x128 | µs | 16.98 | 261 | 6.51% |
| Direct SDPA 512x512 | µs | 38.66 | 690.81 | 5.6% |

Attention uses batch 1, eight heads, dimension 64, no causal mask and Q × KV lengths as shown. Eager computes the two matrix products and softmax explicitly. SDPA uses PyTorch dispatch. The [AOTriton adapter](../hook/aot_flash.py) handled 4,332 forward calls. Maximum absolute error versus CPU FP32 stayed below 0.002. SiLU and LayerNorm were checked separately against CPU results.

The direct run omitted the adapter and experimental SM90 setting. It used seven shorter batches versus nine for the adapter. Conversion timed out at 1 × 2048, so 2048 × 2048 was never reached. The direct script only repeats the two completed SDPA shapes. The difference between configurations cannot be attributed solely to the adapter.

### Qwen2.5-0.5B-Instruct

| Test | Unit | Native ROCm | CUDA path | Relative throughput |
| --- | --- | ---: | ---: | ---: |
| prefill | ms | 11.7795 | 12.9305 | 91.1% |
| decode | token/s | 92.024 | 84.235 | 91.54% |

Transformers 4.48.3, FP16, batch 1, 16 fixed prompt tokens, greedy selection and a KV cache. Prefill includes selection of the first token. Decode runs 64 further steps even past EOS. All 65 IDs matched. Four measured runs followed one warmup. CUDA used the SM90 shim and AOTriton with cuDNN SDPA disabled after plan selection failed. The adapter recorded 7,800 calls. The first forward took 4.27 s versus 1.07 s on Windows, excluding model loading. This includes initialization with existing caches and is not a clean-cache JIT measurement.

## Reproduce

From the repository root with Python 3.10+, check the saved data without a GPU using `python benchmarks/report.py benchmarks/results/r9700`. The text files contain measurement lines extracted from logs. The report checks sample counts, attention errors, adapter calls and token equality.

Live runs need PowerShell 7, Docker Desktop with WSL2 and /dev/dxg, and the local development artifacts below. [run.ps1](../benchmarks/run.ps1) accepts overrides. The published package alone does not supply this developer layout.

- Core uses `-Driver .local/drv/lib` with libcuda.so.1, register.so and libcublas.so.12. Docker volumes default to `rcd-wsl-721-zluda-caa2cea`, `rcd-blas-721` and `rcd-math-721`. Override with `-RuntimeVolume`, `-BlasVolume` and `-MathVolume`. Stream only needs the driver, runtime volume and pinned BabelStream checkout.
- Framework and direct need `-Hook .local/suite/testhook` with the worker and CUDA tools. Framework also needs `-Aot .local/aotriton` with lib/flash.so and AOTriton 0.15.0, the SM90 driver under the driver directory, [Qwen with packages](../examples/README.md) at `-Model .local/llm`, and a Windows ROCm Python with matching PyTorch and Transformers. Omit `-SeedVolume` to start without the optional cache seed.

~~~powershell
git clone https://github.com/UoB-HPC/BabelStream.git .local/babel
git -C .local/babel checkout e01b4a41c98c09c5dfba486efe09cf2e8cd138b8
./benchmarks/run.ps1 -Suite core
./benchmarks/run.ps1 -Suite stream
./benchmarks/run.ps1 -Suite framework -NativePython python -SeedVolume rcd-examples-qwen
./benchmarks/run.ps1 -Suite direct
python benchmarks/report.py .local/bench-results
~~~

Use `-Suite all` to run all groups in sequence. For partial reports append `--suite core`, `--suite stream` or `--suite framework` to the Python command. Direct SDPA appears in the full report. Use a fresh `-OutputDir` for each configuration to avoid mixing runs.
