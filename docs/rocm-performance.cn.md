# Radeon AI PRO R9700 上的 CUDA 与原生 ROCm 性能对照

[English](rocm-performance.md) · [硬件验证](benchmarks.cn.md) · [测试脚本](../benchmarks/run.ps1) · [Attention 样本](../benchmarks/results/r9700/adapter.txt) · [CSV](../benchmarks/results/r9700/summary.csv)

2026 年 12 月 29 日的实测中，CUDA 数学库路径的 **GEMM 吞吐量达到原生的 99.4%～100.3%**。启用 AOTriton 后，Qwen 解码为 **84.24 token/s**，原生为 **92.02 token/s**。Attention 对后端选择最敏感。512 × 512 用例直接转换耗时 691 µs，启用适配后为 25 µs，Windows 原生 ROCm 为 39 µs。

表中采用预热后同步计时的中位数。速率指标用 CUDA 除以原生 ROCm，耗时指标用原生 ROCm 除以 CUDA。结果超过 100% 可能与计算后端、频率或测量波动有关。各项测试不合并为总分。

## 同容器对照

两条路径在同一张显卡、同一个 WSL2 Docker 容器进程内运行，使用 ROCm 7.2.1。正式测量九批，交替执行两条路径。测试直接挂载本地驱动构建产物和运行时卷，未经过安装器和 Docker 运行时注册流程。

### 矩阵乘法、FFT 和调度

| 测试 | 单位 | 原生 ROCm | CUDA 路径 | 相对吞吐量 |
| --- | --- | ---: | ---: | ---: |
| FP16 GEMM 1024 | TFLOP/s | 81.4962 | 81.2202 | 99.66% |
| FP16 GEMM 4096 | TFLOP/s | 142.2829 | 141.8362 | 99.69% |
| BF16 GEMM 1024 | TFLOP/s | 78.1671 | 77.7257 | 99.44% |
| BF16 GEMM 4096 | TFLOP/s | 134.527 | 134.9241 | 100.3% |
| FP32 GEMM 1024 | TFLOP/s | 12.5054 | 12.5153 | 100.08% |
| FP32 GEMM 4096 | TFLOP/s | 16.226 | 16.245 | 100.12% |
| FFT 512 | µs | 14.002 | 13.8764 | 100.91% |
| FFT 4096 | µs | 240.6486 | 249.0392 | 96.63% |
| 批量提交 | µs | 1.4817 | 1.4816 | 100.01% |
| 逐次同步 | µs | 65.7675 | 69.7139 | 94.34% |
| SHOC Reduction | µs | 594.25 | 552.018 | 107.65% |

- [数学库测试](../benchmarks/lib.py)使用 PyTorch 2.6 CUDA 12.4 镜像。方阵 GEMM 对比 rocBLAS 和 cuBLAS，两个输入都不转置，采用 FP32 累加。1024 阶每批调用 500 次，4096 阶每批 24 次。固定随机种子并用 CPU 矩阵乘法校验。两条路径可以调用同一个 ROCm 数学库，结果不能代表自定义 Tensor Core 内核。
- hipFFT 和 cuFFT 每批执行 100 次复数 FP32 正向变换，每次包含 2,048 条独立信号。用 NumPy 校验移位冲激的变换结果。
- [小内核调度](../benchmarks/micro.cpp)只启动一个含 32 个线程的线程块。批量提交耗时包含末尾同步，再除以 5,000。逐次同步共调用 100 次，每次比 HIP 多 3.95 µs。[SHOC 归约](https://github.com/vetter/shoc/blob/00b25e2751dde4f1d7c595cadbb7fdb0873257b0/src/cuda/level1/reduction/reduction_kernel.h)采用静态共享内存的 float 特化，64 个线程块，每块 256 个线程，处理 2²⁶ 个元素。所有分块结果均在计时外校验。

### 显存与算术运算

| 测试 | 单位 | 原生 ROCm | CUDA 路径 | 相对吞吐量 |
| --- | --- | ---: | ---: | ---: |
| copy | GB/s | 572.809 | 605.812 | 105.76% |
| mul | GB/s | 572.447 | 572.688 | 100.04% |
| add | GB/s | 582.427 | 583.249 | 100.14% |
| triad | GB/s | 582.98 | 582.201 | 99.87% |
| nstream | GB/s | 576.004 | 576.281 | 100.05% |
| FP32 FMA | TFLOP/s | 23.8854 | 23.5253 | 98.49% |

[五个 BabelStream 内核](https://github.com/UoB-HPC/BabelStream/tree/e01b4a41c98c09c5dfba486efe09cf2e8cd138b8)使用三个各 256 MiB 的 FP32 数组。单独的 FMA 测试处理 2²³ 个元素，每个线程连续执行 512 次相互依赖的融合乘加。每批启动 40 次，Copy 波动较大。这些测试和 SHOC 都使用自定义计时程序，未计算官方套件得分。[显存测试](../benchmarks/stream.cpp)和调度测试使用相同内核源码，分别用 NVCC 12.8.1 生成 compute_80 PTX、用 HIPRTC 生成 gfx1201 代码，并校验输出。

## 跨系统框架对照

[PyTorch 2.9.1 测试](../benchmarks/ops.py)对比 Windows 原生 ROCm 7.2.1 和 Docker CUDA 13.0。结果包含操作系统、WSL 和计算后端的差异，无法单独量化转换开销。

### FP16 Attention 和算子

| 测试 | 单位 | 原生 ROCm | CUDA 路径 | 相对吞吐量 |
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
| 直接转换 SDPA 128x128 | µs | 16.98 | 261 | 6.51% |
| 直接转换 SDPA 512x512 | µs | 38.66 | 690.81 | 5.6% |

Attention 使用批大小 1、8 个头、每头 64 维，不加因果掩码，表中尺寸为 Q 长度 × KV 长度。Eager 显式执行两次矩阵乘法和 softmax，SDPA 使用 PyTorch 分派。[AOTriton 适配器](../hook/aot_flash.py)记录了 4,332 次前向调用。相对 CPU FP32 参考值，最大绝对误差小于 0.002。SiLU 和 LayerNorm 另行核对 CPU 输出。

直接转换组未启用适配器和实验性 SM90 设置，采用七批较短的计时，适配组为九批。直接转换在 1 × 2048 时超时，未执行到 2048 × 2048。脚本只复跑两个已完成的直接转换 SDPA 尺寸。两组之间的差距不能完全归因于适配器。

### Qwen2.5-0.5B-Instruct

| 测试 | 单位 | 原生 ROCm | CUDA 路径 | 相对吞吐量 |
| --- | --- | ---: | ---: | ---: |
| prefill | ms | 11.7795 | 12.9305 | 91.1% |
| decode | token/s | 92.024 | 84.235 | 91.54% |

使用 Transformers 4.48.3、FP16、批大小 1、固定 16 个输入 token、贪心解码和 KV 缓存。Prefill 包含首个 token 的选择。之后固定解码 64 步，即使遇到 EOS 也继续执行。两端全部 65 个 token ID 一致。预热一轮后计时四轮。CUDA 侧因 cuDNN 执行计划选择失败，关闭 cuDNN SDPA，使用 SM90 兼容库和 AOTriton。适配器记录了 7,800 次调用。首次前向耗时 4.27 秒，Windows 原生为 1.07 秒。该时间不含模型加载，包含已有缓存条件下的初始化，不能作为清空缓存后的 JIT 耗时。

## 复现方法

在仓库根目录用 Python 3.10 或更高版本执行 `python benchmarks/report.py benchmarks/results/r9700`，无需 GPU 即可复算存档数据。文本文件保留了从日志提取的测量行。报告脚本检查样本数、Attention 误差、适配器调用次数和 token 一致性。

实机复跑需要 PowerShell 7、支持 WSL2 和 /dev/dxg 的 Docker Desktop，以及以下本地开发产物。可通过 [run.ps1](../benchmarks/run.ps1) 参数覆盖路径。仅安装发布包无法提供这套开发目录。

- 底层测试默认使用 `-Driver .local/drv/lib` 下的 libcuda.so.1、register.so 和 libcublas.so.12。默认 Docker 卷为 `rcd-wsl-721-zluda-caa2cea`、`rcd-blas-721`、`rcd-math-721`，可分别通过 `-RuntimeVolume`、`-BlasVolume`、`-MathVolume` 指定。显存测试只需驱动、运行时卷和指定版本的 BabelStream 源码。
- 框架和直接转换测试需要 `-Hook .local/suite/testhook` 下的工作进程程序和 CUDA 工具。框架测试还需 `-Aot .local/aotriton` 下的 lib/flash.so 和 AOTriton 0.15.0、驱动目录中的 SM90 兼容库、`-Model .local/llm` 下[含 packages 的 Qwen](../examples/README.cn.md)，以及安装了相同版本 PyTorch 和 Transformers 的 Windows ROCm Python 环境。如无预置缓存卷，可省略 `-SeedVolume`。

~~~powershell
git clone https://github.com/UoB-HPC/BabelStream.git .local/babel
git -C .local/babel checkout e01b4a41c98c09c5dfba486efe09cf2e8cd138b8
./benchmarks/run.ps1 -Suite core
./benchmarks/run.ps1 -Suite stream
./benchmarks/run.ps1 -Suite framework -NativePython python -SeedVolume rcd-examples-qwen
./benchmarks/run.ps1 -Suite direct
python benchmarks/report.py .local/bench-results
~~~

可用 `-Suite all` 顺序执行所有组。只查看一组时，在 Python 命令末尾追加 `--suite core`、`--suite stream` 或 `--suite framework`。完整报告包含直接转换 SDPA。不同配置请使用独立的 `-OutputDir`，避免混用样本。
