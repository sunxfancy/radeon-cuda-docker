<h1 align="center"><img src="docs/banner.svg" alt="radeon-cuda-docker" width="100%"></h1>

**在 AMD 显卡上运行 CUDA Docker 镜像，无需重新构建镜像。**

我们在 Radeon AI PRO R9700 上跑通了大语言模型生成与训练、Stable Diffusion 文生图，以及多个框架的图像分类模型。

[English](README.md) · [下载安装](docs/packages.cn.md) · [快速开始](#快速开始) · [CUDA 与原生 ROCm 性能对照](docs/rocm-performance.cn.md) · [参与开发](#参与开发)

AMD Instinct 的 [CDNA 3 和 4 实验构建](docs/packages.cn.md#cdna)支持 gfx942 和 gfx950 的离线编译，真机验证尚未完成。

```bash
docker run --rm --runtime=radeon-cuda -e RCD_PROFILE=cudnn pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime python -c "import torch; print(torch.cuda.get_device_name(0))"
```

安装后运行上面的命令，可以在原版 PyTorch 镜像中看到 `AMD Radeon AI PRO R9700 [ZLUDA]`。设备名称随显卡而变。

## 应用兼容性实测

以下是 **Windows + WSL2 + Docker Desktop** 上的端到端实测。项目仍处于实验阶段，结果只适用于测试过的模型和配置。部分测试需要额外的依赖挂载或特定的启动参数。

| 应用 | 模型与框架 | 实测结果 |
| --- | --- | --- |
| 机器人仿真 | [NVIDIA Isaac Sim 6.0.1 官方容器](tests/integration/isaac/README.md) | 在 R9700 上验证了 Warp GPU 计算和 90 步 GPU PhysX 弹跳，位置与 CPU 对照最大相差 2 微米。Hydra Storm 通过 HgiVulkan 读回了 256×256 的 USD 相机图像。 |
| 语音识别 | [Whisper Base](tests/integration/pytorch/torch_ssui.py) · PyTorch 2.9.1 / Transformers | 在 R9700 上启用 `RCD_PROFILE=cudnn` 和 `RCD_EXPERIMENTAL_SM90=1`，解码器通过 GPU gather 读取词嵌入。英文样本的 9 个输出 token 与 CPU 逐个一致。 |
| 大语言模型 | [Qwen2.5-0.5B-Instruct](docs/native-sdpa.cn.md) · PyTorch + Transformers | 原生 `model.generate()`、KV Cache 单 Token 解码、FP16/BF16 注意力前向与反向、短程 SGD 训练 |
| 文生图 | [Stable Diffusion 1.5 / DreamShaper 8](docs/reference.cn.md#cudnn-后端图测试程序与-stable-diffusion)、[SDXL Base 1.0](tests/integration/pytorch/torch_sdxl.py) · Diffusers | 从提示词到成图，执行文本编码、UNet 去噪和 VAE 解码 |
| 图像分类 | ResNet18、MobileNetV2、SqueezeNet 1.1 · PyTorch 2.6 / torchvision | 预训练模型推理，与 CPU 对比分类分数和首选类别 |
| 图像分类 | MobileNetV2、EfficientNetB0、ResNet50 · TensorFlow 2.18 / Keras | 比对 1,000 个类别概率。使用挂载的 TensorFlow 运行环境 |
| 跨框架推理 | ResNet18 · ONNX Runtime 1.21 | 关闭图优化和 CPU 回退，全部 49 个节点事件均使用 CUDA Execution Provider |
| 推理引擎 | MNIST、ResNet18 · TensorRT 10.8 | MNIST 验证 10,000 张图像。ResNet18 拆成两个引擎，在 GPU 上传递中间结果 |
| 手写数字识别与重建 | PyTorch MLP、Keras MLP / CNN / 自编码器 | 在 MNIST 测试集上运行分类或图像重建，与 CPU 结果对照 |
| 分子动力学 | [OpenMM 8.6.1](tests/integration/science/README.cn.md) | **通过**。设置 `ZLUDA_CC=8.0` 后，64 粒子谐振链运行 100 步，CUDA 与 Reference 最大坐标差为 7.03e-6 nm |
| 分子动力学 | [LAMMPS 22 Jul 2025](tests/integration/science/README.cn.md) | **通过**。864 原子运行 20 步，`lj/cut/gpu` 使用 CPU 邻居表，5 个采样点与 CPU 的每原子总能量最大差为 4e-7（LJ 单位） |
| 二维 CT 重建 | [ASTRA Toolbox 2.6.0](tests/integration/science/README.cn.md) | 默认运行时配置通过。FP_CUDA 和 FBP_CUDA 与 CPU 的相对 L2 差分别为 1.22e-6 和 0.0215，SIRT_CUDA 迭代 5 步通过 |
| 三维平行束 CT | [ASTRA Toolbox 2.6.0](tests/integration/science/ct3d.py) | FP3D_CUDA 和 SIRT3D_CUDA 通过 32³、128³、256³ 测试。256³ 体模经 384 个角度投影、20 步重建后，相对 L2 误差为 0.1878 |
| 三维锥束 CT | [ASTRA Toolbox 2.6.0](tests/integration/science/cone.py) | FP3D_CUDA 和 FDK_CUDA 通过 64³、128³、256³、512³ 测试。512³ 体模使用 1,024 个角度和 768×768 探测器，相对 L2 误差为 0.0498 |
| 三维纹理 | [CUDA tex3D](tests/integration/science/tex3d.cu) | FP32 单、双、四通道的点采样与三线性插值共 18,432 个样本，与 CPU 对照最大绝对误差为 3.82e-6 |
| 线性代数 | PolyBench/GPU · ATAX、BICG、MVT、GEMM、2MM、3MM、SYRK、SYR2K、GESUMMV | 9 项均通过 CPU 对照 |
| 卷积 | PolyBench/GPU · 2DCONV、3DCONV | 二维和三维卷积均通过 CPU 对照 |
| 迭代求解 | PolyBench/GPU · JACOBI1D、JACOBI2D | 一维和二维 Jacobi 迭代均通过 CPU 对照 |
| 计算电磁学 | PolyBench/GPU · FDTD-2D | 通过 CPU 对照，上游容差较宽，为 10.05% |
| 计算金融 | CUDA Samples 12.8 · BlackScholes、binomialOptions | BlackScholes 最大绝对误差为 1.14e-5，二叉树定价的 CPU/GPU L1 误差为 7.93e-7 |
| 信号处理 | CUDA Samples 12.8 · fastWalshTransform | 快速 Walsh 变换卷积与 CPU 直接卷积的 L2 误差为 1.02e-7 |
| 准随机数生成 | CUDA Samples 12.8 · quasirandomGenerator | 准随机序列和逆正态分布变换的 L1 误差均低于 1e-6 |

上表中 PolyBench/GPU 和 CUDA Samples 的 18 个[科研 CUDA 算例](tests/integration/science/README.cn.md)全部通过。测试在 R9700 上通过 ZLUDA 执行由 CUDA 12.8.1 从源码编译的 `compute_80` PTX。PolyBench 使用缩小规模的输入。本轮未覆盖仅含 SASS 的二进制程序。

源码构建的运行时默认在 GPU 上模拟纹理采样。设置 `RCD_SOFT_TEXTURE=0` 可关闭。ASTRA 测试使用默认 OCI 配置生成的进程环境，并额外挂载 ROCm 数学库。[复跑方法与限制](tests/integration/science/README.cn.md)

**Windows 原生 ROCm 对照测试。** SSUI 使用 PyTorch 2.9.1 和 ROCm 7.2.1 在 R9700 上运行 CosyVoice2-0.5B。LLM、Flow 和 HiFT 声码器均在 GPU 上执行，ONNX 语音分词器使用 CPU。中文文本在 26.57 秒内合成为 9.32 秒的 24 kHz WAV。Docker 内的完整语音合成仍待验证。

[实测数据与测试条件](docs/benchmarks.cn.md) · [完整实验记录](docs/reference.cn.md) · [失败实验与设计取舍](docs/lessons.cn.md)

## 工作原理

```mermaid
flowchart TD
    A[Linux 容器中的 CUDA 应用] --> B[CUDA Driver 和 Runtime 调用]
    B --> C[ZLUDA]
    B --> D[可选的模块与库 Hook]
    D --> E[内嵌 PTX 或受支持的 SM80 或 SM90 恢复]
    E --> C
    D --> F[MIOpen 和 rocBLAS]
    C --> G[ROCm]
    F --> G
    G --> H[AMD GPU]
```

1. **启动容器。** Docker 调用 [Rust OCI Runtime](runtime/src/main.rs)。它向容器开放 AMD GPU 设备，只读挂载兼容库，设置动态库查找路径，然后交给 `runc` 启动应用。
2. **处理 CUDA 调用。** 容器内的[原生 Hook](hook/README.md) 在动态库边界拦截调用，按功能转发给 ZLUDA、HIP 或对应的 AMD 数学库。比如匹配的 cuDNN 注意力图会交给 AOTriton 执行。
3. **运行 GPU 内核。** 优先使用镜像自带的 PTX。若只有受支持的 SM80 或 SM90 机器码，[Rust 翻译器](lift/README.cn.md) 尝试从 SASS 恢复 PTX 并缓存结果，再由 ZLUDA 编译到 AMD GPU。

CUDA API 和机器指令的覆盖仍有限。不同框架版本也可能选择不同的计算路径。详见[架构图与调用流程](docs/architecture.cn.md)。

## 快速开始

先按[安装指南](docs/packages.cn.md)注册 Runtime。推荐从 x86-64 Windows、WSL2 和 Docker Desktop 开始。原生 Linux 的验证范围见安装指南。请只运行[可信镜像和内核](SECURITY.cn.md)。

**第一个实验建议跑 PTX。** 在源码仓库根目录执行以下命令。宿主机需要 Python 3.11+，Linux 或 WSL Ubuntu 需要 `cc`。无需下载模型或安装 CUDA Toolkit。

```bash
python examples/run.py ptx
python examples/run.py cubin
```

两次都应看到 `PASS 256/256 [0,1,...,255]`。第一次直接加载 PTX，第二次运行同一个内核的纯 SASS 版本。如果只有第二次失败，可以从内核翻译路径开始排查。

**再跑一个完整模型。** 在 PowerShell 7 中准备 Qwen 权重和依赖，然后运行生成示例。

```powershell
./tests/integration/setup/setup-qwen.ps1
python examples/run.py qwen
```

```text
The capital of France is Paris.
```

[示例说明、下载大小和常见问题](examples/README.cn.md)

## 参与开发

| 想做什么 | 从哪里开始 |
| --- | --- |
| 修复运行错误 | 按[故障定位流程](docs/architecture.cn.md#5-按阶段定位问题)找到第一个失败的调用，在 [GPU 集成测试](tests/integration/README.cn.md) 中添加最小复现 |
| 支持新的 CUDA 函数 | 先查 [CUDA API 清单](docs/reference.cn.md#cuda-api-清单)，再读 [Hook 分派规则](hook/README.md#changing-dispatch)，核对直接调用和 `cuGetProcAddress` 两条路径 |
| 支持新的 SASS 指令 | 从[翻译器测试](lift/README.cn.md)入手，为目标指令添加输入和预期结果 |
| 改进 cuDNN 或 Flash Attention | 对照 [SDPA 调用记录](docs/native-sdpa.cn.md) 和[图匹配代码](hook/src/dnn/attention.cpp)，验证数值与实际后端 |

没有 GPU 也可以运行 `python -m unittest discover -v`。提交前请阅读[贡献指南](CONTRIBUTING.cn.md)。

[MPL-2.0](LICENSE) · [第三方声明](THIRD_PARTY.cn.md) · [项目治理](GOVERNANCE.cn.md) · 本项目独立开发，与 AMD、NVIDIA 和 Docker 均无隶属关系。
