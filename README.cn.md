# radeon-cuda-docker

**在 AMD GPU 上运行部分 CUDA 工作负载，无需重新构建 Linux 容器镜像。**

[失败实验与设计取舍](docs/lessons.cn.md) · [架构与运行流程](docs/architecture.cn.md) · [安装指南](docs/setup.cn.md) · [实测结果](docs/benchmarks.cn.md) · [技术参考](docs/reference.cn.md) · [贡献指南](CONTRIBUTING.cn.md) · [English](README.md)

[Linux / WSL2 构建与打包（x86-64 和实验性 ARM64）](docs/packages.cn.md)

启动器在容器启动时挂载 ZLUDA 和 ROCm 库。可选的 Hook 会拦截 CUDA 调用，并能从一部分 SM80 机器码中恢复 PTX。建议先跑通两个小型 GPU 测试程序，再下载框架镜像或模型权重。

**目前是实验项目。** 测试最充分的环境是 Radeon AI PRO R9700，搭配 Windows、WSL2 和 Docker Desktop。可选的 [Rust OCI Runtime](runtime/README.cn.md) 支持在配置好的 Docker Desktop 上使用 `docker run --runtime=radeon-cuda`。CUDA 只实现了部分覆盖。请只运行可信的镜像和内核。启用二进制翻译前，请先阅读[安全说明](SECURITY.cn.md)。

[Linux 与 Docker Desktop 安装说明](runtime/README.cn.md) · [PowerShell 安装脚本](installer/install-radeon-cuda.ps1) · [Linux / WSL2 安装脚本](installer/install-radeon-cuda.sh)

## 从 GitHub Release 安装（x86-64）

下载对应脚本并检查后运行。脚本内置匹配版本的压缩包摘要。首次安装需要联网下载依赖。ARM64 请使用外部依赖包。

**Windows / Docker Desktop (PowerShell 7)**

```powershell
Invoke-WebRequest https://github.com/sunxfancy/radeon-cuda-docker/releases/latest/download/install-radeon-cuda.ps1 -OutFile ./install-radeon-cuda.ps1
./install-radeon-cuda.ps1 -Check
./install-radeon-cuda.ps1
```

**Linux (systemd)**

```bash
curl -fL https://github.com/sunxfancy/radeon-cuda-docker/releases/latest/download/install-radeon-cuda.sh -o install-radeon-cuda.sh
bash install-radeon-cuda.sh --check
sudo bash install-radeon-cuda.sh
```

## 首次运行

已注册 Runtime？直接[运行 PTX、CUBIN 和 Qwen 示例](examples/README.cn.md)。

要使用 `docker run --runtime=radeon-cuda`，请先看[安装包指南](docs/packages.cn.md)。下文从源码仓库构建并运行探针，这些步骤不会注册 Docker Runtime。

在 PowerShell 7 中进入仓库根目录，运行下面的命令。需要准备 Linux 容器环境、名为 `Ubuntu` 的 WSL2 发行版（装有 GCC、CMake、Clang 和[所列系统库](docs/setup.cn.md)）、Windows 版 Python 3.11+ 以及 `curl.exe`。

```powershell
./tests/integration/setup/setup-runtime.ps1
```

首次使用时，脚本会校验已锁定版本的运行时下载包，编译测试程序，并把文件部署到一个 Docker 卷中。之后再运行会复用这个卷。两种情况都会执行一项 CUDA 内存测试，以及一个写入 256 个线程 ID 的内核。

```text
cudart memory PASS
devices=1 GPU=AMD Radeon AI PRO R9700 [ZLUDA]
PASS 256/256 [0,1,...,255]
```

如需用同一镜像再次运行 PTX 测试程序，执行

```powershell
./tests/integration/run.ps1 nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/probe /rcd/store_tid.ptx
```

想运行模型，请看 [ResNet18 示例](docs/setup.cn.md#pytorch-resnet18)。在原生 Linux 上，请使用[独立的 Python 启动器](docs/setup.cn.md#原生-linux)，并自行提供本地兼容库。

## 哪些已在真实硬件上运行过？

| 工作负载 | 验证依据 | 适用范围 |
| --- | --- | --- |
| CUDA Driver 和 Runtime | 内存往返测试，256 个输出全部正确 | 使用 `/dev/dxg` 的 WSL2 |
| PyTorch 2.6 | ResNet18 的 logits 和双流测试 | 锁定版本的 CUDA 12.4 镜像和 Hook |
| TensorFlow 2.18 | MobileNetV2 和 ResNet50 的概率输出 | 提取出的运行环境，挂载到载体镜像中 |
| ONNX Runtime 1.21 | ResNet18，记录到 49 个 CUDA Provider 事件 | 关闭图优化 |
| TensorRT 10.8 | MNIST 和完整的 ResNet18 | ResNet18 使用两个引擎，共享一块 GPU 缓冲区 |
| Qwen2.5 0.5B | FP16 和 BF16 下的贪心生成、预填充和 SGD | [原生 cuDNN SDPA](docs/native-sdpa.cn.md)：实验性的 PyTorch 2.9.1 CUDA 13 默认调度与带缓存解码，或 2.6 的可选 C++ 路由 |

以上结果只针对特定的输入和构建版本。与 CPU 的对比和已知的失败情况见[测量数据与限制](docs/benchmarks.cn.md)。

## 工作原理

```mermaid
flowchart TD
    A[Linux 容器中的 CUDA 应用] --> B[CUDA Driver 和 Runtime 调用]
    B --> C[ZLUDA]
    B --> D[可选的模块与库 Hook]
    D --> E[内嵌 PTX 或受支持的 SM80 恢复]
    E --> C
    D --> F[MIOpen 和 rocBLAS]
    C --> G[ROCm]
    F --> G
    G --> H[AMD GPU]
```

对于只含 SASS 的输入，翻译器会检查恢复出的入口函数，并运行 `ptxas`。仅仅汇编通过，并不能证明数值正确。遇到不支持的指令时，加载可能会中止。详见[恢复与 ABI 说明](docs/reference.cn.md#离线恢复仅含-sass-的程序)。

## 无 GPU 开发

```shell
python -m unittest discover -v
python lift/tools/rcd.py --help
cargo test --locked --manifest-path lift/Cargo.toml
```

[CI 工作流](.github/workflows/ci.yml)运行主机端测试和 Linux 构建检查。[GPU 集成测试](tests/integration/README.cn.md)在配置好的机器上单独运行。两者的分工见[贡献指南](CONTRIBUTING.cn.md)。

## 许可与治理

项目原创文件采用 [MPL-2.0](LICENSE) 许可。[第三方声明](THIRD_PARTY.cn.md)须与对应组件一同保留。官方发布由[维护者](GOVERNANCE.cn.md)管理。本项目为独立项目，与 AMD、NVIDIA 和 Docker 均无隶属关系。
