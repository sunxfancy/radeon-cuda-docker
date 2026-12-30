# GPU 集成测试

[English](README.md)

### 五项应用验证

使用下文数学测试的翻译器、驱动构建目录和运行时卷，另需 Graph 目标所用的 cuDNN
头文件和 `rcd-dnn-721` 卷。将[公交车照片](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg)、
[ShuffleNet](https://download.pytorch.org/models/shufflenetv2_x0.5-f707e7126e.pth)、
[LR-ASPP](https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth)
和 [RAFT](https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth)
权重按原文件名放入素材目录。

```powershell
wsl -- cmake --build build/hook --target driver sm90 registration blas graph dnn fft
./tests/integration/pytorch/five_apps.ps1 -HookDir .local/hook -DriverDir build/hook/lib -Assets .local/suite/five
```

每项使用独立的离线容器和空翻译缓存，对照 CPU 和 GPU 的颜色聚类、合成扫频信号的
Whisper 对数梅尔特征、图像分类、语义分割和两张平移裁剪图的光流。
仅 Whisper 使用实验驱动并设置 `RCD_NVRTC_SM80=1`，在该进程中把驱动报告的
8.5 映射为 8.0。由于 cuDNN 采样器暂不支持该场景，RAFT 的网格采样使用 PyTorch
原生 CUDA 实现。可加 `-Cases flow` 单独运行光流测试。

### WSL2 上的 PyTorch INT4、INT8、CSR 和 FFT

请重新构建翻译器，并同步更新 Hook 目录中的版本。以下示例使用已在 WSL 中配置并启用
驱动的 `hook` 构建目录。运行前需要本地镜像 `vllm/vllm-openai:v0.6.6`，以及脚本检查的
WSL、数学库和 BLAS 卷。请按实际位置填写 Hook 和驱动目录。

```powershell
wsl -- cmake --build build/hook --target driver registration blas int8 fft
./tests/integration/pytorch/torch_math.ps1 -HookDir .local/hook -DriverDir build/hook/lib
```

脚本从空翻译缓存开始，同步 GPU 后逐项对照 CPU 结果。INT4 测试使用 PyTorch 的打包
权重算子和 BF16 输入，CSR 使用镜像自带的 cuSPARSE。脚本仅在测试容器中预加载两个
可选库。`int8.so` 读取镜像自带的 cuBLASLt 描述符，将单批次 T/N 布局、INT32 累加的
INT8 矩阵乘法交给 rocBLAS。`fft.so` 将单设备 FP32 和 FP64 的 Xt 计划映射到 ZLUDA
提供的对应类型的 cuFFT 接口。两个适配库都不会更改默认容器配置。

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

### WSL2 上的实验性 GPU 纹理采样

使用包含 `crt/` 的完整 CUDA 12.8 运行时头文件构建可选目标 `software_texture`，
同步重建 SM90 驱动代理和 Linux 翻译器。将翻译器和 CUDA 工具放在 `$hook/bin`，
把 pycolmap-cuda12 4.2.1 和 astra-toolbox 2.6.0 的 Linux Python 3.12
安装包和依赖库解压到 `$pkg`。测试使用本地 `vllm/vllm-openai:v0.6.6`
镜像及 WSL 运行时卷和数学库卷。

```powershell
./tests/integration/cuda/texture_apps.ps1 -HookDir $hook -DriverDir $lib -Sm90Dir $sm90 -Packages $pkg -Texture "$lib/texture.so"
```

仅在单设备隔离测试中配合对应翻译器预加载此模块。它使用 GPU 描述符实现
32 位线性读取和非归一化二维浮点采样，不能混用原生数组或未转换的纹理指令。
仅 SIFT 用例设置 `RCD_SIFT_DEFER_TEXTURE=1`，保留最近释放的两个描述符，
直到被替换或进程退出。测试检查 8 像素平移、投影总量和五轮 SIRT，未覆盖全部纹理模式。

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

要验证其他应用，在上述命令后追加下表任意一行参数。`$blas` 指向重新构建的
Hook 中的 `libcublas.so.12`。脚本显式预加载 ZLUDA，避免 Conda 优先选用自带的
cuBLAS。UMAP、PageRank 和 XGBoost 的测试容器使用 192 MiB 共享内存。

| 参数 | 验证内容 |
| --- | --- |
| `-BlasHook $blas` | 三种流与两种指针模式下的 FP32 向量和矩阵运算 |
| `-BlasHook $blas -UmapInit spectral` | 48 × 2 降维结果的有限性与两簇分离情况。改用 `random` 可测随机初始化 |
| `-BlasHook $blas -Workload pagerank` | 三节点有向图，对照 CPU 迭代 200 次的结果 |
| `-BlasHook $blas -Workload xgboost` | 直方图算法训练三轮，核对分类标签和 CPU 预测概率 |

XGBoost 用例请在测试 Hook 目录中使用 CUDA 12.8 的 `cuobjdump`。13.5 版无法读取
这个构建中的一份 SM80 镜像。首次编译 PTX 可能需要几分钟。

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
