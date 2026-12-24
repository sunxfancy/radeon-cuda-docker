# AMD 上的原生 cuDNN SDPA

[失败实验与设计取舍](lessons.cn.md) · [架构与运行流程](architecture.cn.md) · [English](native-sdpa.md)

这条路径完整保留了 PyTorch 的 CUDA 构建版本和 Transformers 的注意力函数。Rust 运行时可以加载图引擎，无需挂载 sitecustomize、注册 ATen 内核或修改应用镜像。

## WSL2 上的 PyTorch 2.9.1 与 CUDA 13.0

测试环境为 AMD Radeon AI PRO R9700、Docker Desktop 和原版 `pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime` 镜像。ZLUDA、ROCm、AOTriton、cuDNN 和 Qwen 模型沿用现有的 WSL 安装。部署运行时资源之前，请重新构建 Hook、图引擎和实验性驱动。不需要执行 2.6 版的路由安装。该实验需要可写的翻译缓存，并为大型 CUDA 模块提供 512 MiB 共享内存。

```powershell
./tests/integration/setup/setup-hook.ps1
./tests/integration/setup/setup-graph.ps1
./tests/integration/setup/build-hook.ps1 -Target sm90 -Stage
# 按照 Docker 运行时指南重新部署运行时和资源。
./tests/integration/pytorch/torch291.ps1 -Mode probe
./tests/integration/pytorch/torch291.ps1 -Mode check
foreach ($precision in 'fp16','bf16') {
    pwsh -File tests/integration/pytorch/torch291.ps1 -Mode $precision *> ".local/291-$precision.log"
    if ($LASTEXITCODE) { throw $precision }
}
./tests/integration/pytorch/test-torch-sdpa.ps1 -CheckExisting -Torch291
```

测试框架以只读方式从 `.local/llm` 挂载 Qwen2.5-0.5B-Instruct。Transformers 及其依赖放在 `.local/llm/packages` 中，也可以用 `-PackagesVolume` 指定一个现有的 Python 3.11 Docker 卷。应用使用自身的 SDPA 设置。测试程序使用 PyTorch 的私有 Python 诊断接口，仅用于观测。运行时不会导入 PyTorch，也不会预加载 torch 路由库。

使用实验配置时，请加上 `--runtime=radeon-cuda --shm-size=512m -e RCD_PROFILE=cudnn -e RCD_EXPERIMENTAL_SM90=1`。该配置会在整个进程范围内声明支持 SM90，因此也会影响其他内核，但并不意味着实现了任意 Hopper 指令。在此配置下，基于 cuDNN 9.13 构建的 PyTorch 2.9.1 会优先选择 cuDNN。基于 cuDNN 9.8 的 CUDA 12.8 构建版本仍优先使用内置的 Flash 后端。

CUDA 13 的桩函数 Hook 会按需解析内核。对于向量宽度为 8 的空 PTX 入口，Worker 会根据设备符号识别 PyTorch 的 vectorized elementwise 内核，核对参数声明一致后，选用对应的宽度为 4 的函数体。这依赖于该构建版本中的设备符号命名和线程块布局，与主机端 libtorch 没有 C++ 链接关系。参见 [CUDALoops.cuh](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/CUDALoops.cuh#L150-L188) 和 [SDPA 选择器](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp#L78-L106)。

每种精度都通过了两次带缓存的生成、一次不带缓存的生成、两次 1024 token 的预填充，以及两步 128 token 的完整模型 SGD。每次运行记录到 672 次 AOTriton 前向调用和 48 次反向调用。带缓存与不带缓存生成的 8 个 token 一致，且都以中文的“北京”开头。数值检查以 CPU FP32 为参照，覆盖因果注意力、单查询解码和因果梯度。变长的矩形非因果反向计算在此配置下仍未验证。没有测试 dropout 和任意掩码。

## PyTorch 2.6 默认调度与带缓存解码

完成下文的前置条件后，使用与所用 CUDA 镜像完全一致的头文件构建可选的原生路由库。安装和启动时都会检查镜像 ID。请在 PowerShell 7 中从仓库根目录运行以下命令。

```powershell
./tests/integration/setup/setup-torch-sdpa.ps1
./tests/integration/torch.ps1 -UserScript examples/qwen_generate.py -QuietDnn
./tests/integration/torch.ps1 -Hook -Graph -Blas -TorchSDPA -Op qbench -Bench sdpa-check
./tests/integration/pytorch/test-torch-sdpa.ps1
```

`-UserScript` 直接在 `/app.py` 运行一个本地 Python 文件，检查点以只读方式挂载到 `/llm`，已部署的 Transformers 依赖位于 `/llm/packages`。如有需要，可用 `-ScriptArgs` 传入字符串数组。容器没有网络。[示例](../examples/qwen_generate.py)使用标准的 Hugging Face API 和默认的后端顺序。

在测试设备上，PyTorch 2.6 会选择内置的 Flash 实现，而它对 cuDNN 的常规适用性检查会排除单 token 查询。[torch_sdpa.cpp](../hook/src/attention/torch_sdpa.cpp) 在动态链接时拦截两个稠密的原生 Flash 入口，并以正确的参数调用对应的原生 cuDNN 前向和反向入口。这样既绕过了选择器对长度为 1 的限制，又保持了 autograd 所需的 Flash 返回约定。对于每个单独的查询，cuDNN 前端会在完整的已缓存前缀上构建非因果图。该图和因果预填充图都由下文介绍的 AMD 执行引擎运行。此模式不使用后端优先级上下文、ATen 注册或 Python 启动模块。

这是一个针对 PyTorch 的 Linux C++ ABI 适配器，请勿将其预加载到其他构建版本中。它只覆盖布局受支持、dropout 为零且没有调试掩码的稠密调用。显式使用第三方 flash-attn、任意掩码、非默认流和其他框架，都不在该适配器的范围内。不支持的请求可能会失败。仅使用 cuDNN 的路径仍可单独使用。

默认模式的测试会对比带缓存与不带缓存的 token ID，并在一个 30 token 的提示词和随后 7 个单 token 步骤（KV 长度为 31 到 37）中检查全部 24 层。每种精度运行两次带缓存的生成、一次不带缓存的生成、两次预填充和两步训练。预期的启动总数为前向 672 次、反向 48 次。独立的 SDPA 检查还会在 KV 长度为 31、37 和 77 时，将单 token 查询与 CPU FP32 对比。

## WSL2 上仅使用 cuDNN 的路径

请先完成[安装](setup.cn.md)和 [Qwen 前置条件](../tests/integration/pytorch/QBENCH.md)。更新仓库后，请重新构建这两个原生库。请使用锁定版本的 PyTorch 2.6.0 CUDA 12.4 镜像和 Qwen2.5-0.5B-Instruct 权重。

```powershell
./tests/integration/setup/setup-graph.ps1
./tests/integration/setup/setup-aotriton.ps1
./tests/integration/torch.ps1 -Hook -Graph -Blas -NativeSDPA -Op qbench -Bench sdpa-check
./tests/integration/torch.ps1 -Hook -Graph -Blas -NativeSDPA -Op qbench -Bench fp16-cudnn
./tests/integration/torch.ps1 -Hook -Graph -Blas -NativeSDPA -Op qbench -Bench bf16-cudnn
```

独立检查会将输出和三个输入的梯度与 CPU FP32 计算结果对比。模型测试程序会读取 graph.so 中的启动计数器，以发现静默回退。进程成功时还必须打印 QBENCH PASS。

## 仅使用 cuDNN 的请求如何到达 GPU

1. [PyTorch 后端选择](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)会检查设备、dtype 和输入是否适用。在测试设备上，默认选择的是绕过 cuDNN 的 PyTorch Flash。模型测试程序会请求 `sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH], set_priority=True)`。
2. [PyTorch MHA.cpp](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cudnn/MHA.cpp) 为 Q、K、V、缩放系数、输出和可选的统计信息构建描述符，调用 `sdpa` 或 `sdpa_backward`，然后验证并构建操作图。[NVIDIA 前端](https://docs.nvidia.com/cudnn/operations/Attention/)会先对这些操作进行下降转换，再交给我们的后端。
3. 前端通过 `cudnnBackendCreateDescriptor`、`cudnnBackendSetAttribute` 和 `cudnnBackendFinalize` 创建、设置并最终确定描述符。它通过 `cudnnBackendGetAttribute` 查询启发式模式 A，检查支持情况并构建执行计划。兼容层只提供一种引擎配置。在最终确定计划时，[attention.cpp](../hook/src/dnn/attention.cpp) 会检查操作顺序、张量标识、形状、布局、掩码轴和类型，不假定任何固定的 UID。
4. 观测到的因果前向图有 14 个操作，包括 Q 与 K 转置的矩阵乘法、缩放、行列比较、选择、稳定的 softmax 和 PV 乘法。反向图有 23 个操作，利用保存的 log-sum-exp 重建概率，并计算 dV、dK 和 dQ。执行计划会为计数器、可选的统计信息，或反向计算的行缓冲区与累加缓冲区确定暂存空间大小。
5. PyTorch 会缓存图，并通过 variant pack 按 UID 提供指针、主机标量值和工作空间。在 `cudnnBackendExecute` 中，兼容层会验证绑定，检查流和标量值，并调用支持步长的 [AOTriton 桥接层](../hook/src/attention/flash.cpp)。输出张量归 PyTorch 所有。参见 [NVIDIA Graph API](https://docs.nvidia.com/cudnn/developer/graph-api/)。

## 适用范围

上述跟踪结果来自 ZLUDA 上的 CUDA PyTorch 前端，并非 NVIDIA 硬件上的性能分析。只验证了观测到的稠密、零 dropout、默认流路径。Transformers 会将两个 KV 头扩展为 14 个再用于 SDPA，其缓存仍保留两个头。匹配器接受头数相等的情况，但没有实现分页 KV、任意掩码或通用的图优化器。前端采用不同的下降转换方式时，计划构建可能会失败。运行时拒绝请求后，不保证会自动改用其他后端重试。

在仅使用 cuDNN 的模式下，每次带缓存的生成会在处理提示词时使用 24 次融合调用。PyTorch 2.6 会拒绝单 token 的 cuDNN 查询，因此后续 7 步使用 math 后端。另有一次仅使用 cuDNN 的运行会关闭缓存，并在 8 个步骤中逐步重新计算每个前缀。它会检查 192 次融合启动，并将生成的所有 ID 与带缓存的生成结果对比。两次 1024 token 的预填充和两步 128 token 的训练会用到全部 24 层。每个训练步骤都会检查梯度、已更新的 Q 投影，以及损失是否为有限值。这些只是简短的正确性检查，不是吞吐量估计。
