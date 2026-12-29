# GPU 集成测试

[English](README.md)

### WSL2 上的 CuPy 13.6

使用下文的 Hook 工具、重新构建的翻译器及 WSL 运行时卷和数学库卷。
请在仓库根目录用 PowerShell 和本地镜像将 Linux 包装入独立目录。

```powershell
New-Item -ItemType Directory -Force .local/suite | Out-Null
docker run --rm -v "${PWD}/.local/suite:/out" --entrypoint python pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime -m pip install --target /out/lib --no-deps cupy-cuda12x==13.6.0 fastrlock==0.8.4
```

在 WSL 中准备 Hook 构建所需的 CUDA 12.8 头文件和 Clang。
若本地缺少 AMD 依赖包，脚本会下载约 768 MB 并校验。

```bash
bash tests/integration/cupy/stage-solver.sh
cmake -S hook -B .local/drv -DRCD_CUDA_INCLUDE="$PWD/.local/cuda128" \
  -DRCD_CUPY_SOLVER_EXTENSION="$(realpath .local/suite/lib/cupy_backends/cuda/libs/cusolver*.so)"
cmake --build .local/drv --target sm90 registration cupy_solver
```

回到 PowerShell，按实际构建目录调整路径。

```powershell
./tests/integration/cupy/run.ps1 -HookDir .local/suite/testhook -BuildLib .local/drv/lib -Packages .local/suite/lib -SolverLib .local/suite/solver/opt/rocm-7.2.1/lib
```

离线测试启用实验性 SM90 上报、进程内 rocFFT 编译和专为该 wheel 生成的 cuSOLVER 适配库。
适配库只支持默认流上的 FP32、FP64 实数稠密矩阵 gesvd。其他导入的求解方法返回
NOT_SUPPORTED。请将该库与其他应用隔离，更换 wheel 后重新构建。

### WSL2 上的 RAPIDS cuDF 24.12

将重新构建的 Linux 翻译器与 CUDA 工具放入 `HookDir/bin`，准备新版注册 Hook 和
实验性 SM90 驱动库（`libcuda.so` 与 `libcuda.so.1`）。安装 WSL 运行时卷、数学库卷，
并确认本地已有 `rapidsai/base:24.12-cuda12.5-py3.12` 后运行

```powershell
./tests/integration/rapids/run.ps1 -HookDir .local/suite/testhook -Registration .local/hbuild/lib/register.so -Sm90Dir .local/suite/sm90
```

请按实际构建目录调整路径。隔离测试使用按核 PTX 翻译，对照 CPU 验证内连接的行及重复次数、
列算术、求和、排序、布尔过滤和分组求和。使用 NVIDIA 绑定可以避免 Numba 默认 ctypes
路径以单个参数调用需要两个参数的上下文接口。该镜像可能提示 Numba 代码生成版本探测失败。
本测试未覆盖 Numba JIT、其他连接方式或其他类型。

### WSL2 上的 vLLM FP16 SiLU

需要本地镜像 `vllm/vllm-openai:v0.6.6`、已安装的 WSL 运行时卷和数学库卷。
准备好包含新版 `bin/rcd-het`、CUDA 工具、version 文件和驱动代理库的 Linux Hook 目录后运行

```powershell
./tests/integration/pytorch/vllm_silu.ps1 -HookDir .local/suite/testhook -Registration .local/hbuild/lib/register.so
```

请按实际构建目录调整路径。Registration 默认使用 Hook 目录中的 `register.so`。
离线测试按核加载，用 CPU FP32 对照三种输出形状，绝对容差 0.001，相对容差 0.002。
`RCD_STRICT_ERRORS=1` 让注册 Hook 记录内核启动失败，并在同一线程下一次被拦截且底层成功的设备同步时，
报告一次最近尚未处理的启动错误。被拦截的 `cudaGetLastError` 会清除该错误。
直接调用底层库可能绕过 Hook。测试还会对照 CPU 索引结果，逐元素精确检查
32 × 896 的 FP16 词嵌入，覆盖重复 ID 及首尾两行。有效索引会触发包含断言调用的
SM80 内核翻译。测试不覆盖越界执行或完整模型生成。

请在 PowerShell 7 中从仓库根目录运行以下命令。列出测试用例不需要 Docker 或 GPU。

```powershell
./tests/integration/test.ps1 -List
```

运行 GPU 测试前，请先完成[安装指南](../../docs/setup.cn.md)中的步骤。Windows 启动脚本使用 WSL2 和 Docker Desktop。请准备好所选套件需要的库、镜像和模型数据。

```powershell
# 将 TensorFlow GPU 算子与 CPU 结果对比，并检查 FP16 是否相等。
./tests/integration/test.ps1 -Suite tensorflow -Case ops

# 重新检查现有日志，不启动容器。
./tests/integration/test.ps1 -Suite tensorflow -Case ops -CheckExisting
```

运行器将日志写入 `.local/`。如果选定的用例失败或缺少预期的证据，运行器会报告失败。现有日志反映的是之前某次运行的结果。省略 `-Case` 可运行整个套件。套件选项见[贡献指南](../../CONTRIBUTING.cn.md)，测量结果见[硬件验证](../../docs/benchmarks.cn.md)。

| 位置 | 用途 |
| --- | --- |
| [test.ps1](test.ps1) | 选择套件、运行用例并检查日志 |
| [setup/](setup/setup-runtime.ps1) | 构建测试程序，准备依赖、资源和 Docker 卷 |
| [cuda/](cuda/probe.c) | CUDA Driver 和 Runtime 测试程序 |
| [pytorch/](pytorch/verify-torch.ps1) | PyTorch 模型、Qwen 和原生 Worker 验证 |
| [tensorflow/](tensorflow/tensorflow_ops.py) | TensorFlow 算子、模型和训练 |
| [onnxruntime/](onnxruntime/ort_probe.py) | ONNX 导出和 Provider 检查 |
| [tensorrt/](tensorrt/test-trt-build.ps1) | TensorRT 引擎构建、参考输出和推理 |
| [benchmarks/](benchmarks/bench-inference.ps1) | 基准测试启动脚本、性能分析和结果检查 |
| [../tools/](../tools/rcd_measure.py) | 共享测试工具 |

离线 Python 测试请放在 [../unit/](../unit/test_lift.py) 中，使用 `python -m unittest discover -v` 运行。Rust 测试和 golden 测试位于 [lift](../../lift/README.cn.md)。

### vLLM 0.6.6 单序列 Qwen 兼容测试

```powershell
./tests/integration/pytorch/vllm_qwen.ps1 -ModelDir .local/llm -HookDir .local/suite/testhook -DriverDir .local/drv/lib
```

沿用上面的本地镜像和运行时卷。驱动目录需含 register.so、libcuda.so.1 和 libcublas.so.12。
测试使用 vLLM 的 FP16 FlashAttention 预填充、分页缓存写入、融合 RMSNorm 和 CUB 排序。
解码直接调用 vLLM 的 Split-KV 内核。针对该版本的两种 SM80 指令映像，翻译器先将
查询矩阵片段保存在寄存器中，再让值矩阵复用查询矩阵的空间，使每个线程块的动态
共享内存从 72 KiB 降至 64 KiB。请配套构建翻译器、驱动和注册 Hook。
其他内核映像仍使用原始内存申请。测试检查 Split-KV 启动日志，固定输入的五个
贪心 token 必须与 Transformers CPU FP32 参考一致。
仅用于 Qwen2.5-0.5B-Instruct 单请求验证，不覆盖并发服务。

使用配套构建的文件运行免权重注意力测试。

```powershell
./tests/integration/pytorch/vllm_silu.ps1 -Flash -HookDir .local/suite/testhook -DriverDir .local/drv/lib -Registration .local/drv/lib/register.so
```

测试覆盖长度 9、32、129 的 FP16 因果分组查询注意力，以及 10 至 303 之间的九种
分页 Split-KV 解码长度，包括 255、256、257。收集缓存页的适配器仅单独运行作对照，
不会自动回退。CPU FP32 参考绝对容差
为 0.003，相对容差为 0.005。

上面的 vllm_silu.ps1 还会独立验证 FP16 融合残差加法与 RMSNorm，覆盖宽度
128、256、896、1024。残差必须精确一致，归一化输出使用绝对容差 0.001 和相对容差 0.002。
稳定排序测试使用带重复值的 FP32 输入，长度分别为 4097、8192 和 151936，
要求排序值及原始索引与 CPU 完全一致。
