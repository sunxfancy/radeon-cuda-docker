# 安装指南

[架构与运行流程](architecture.cn.md) · [项目概览](../README.cn.md) · [故障排查](#故障排查) · [实验记录](reference.cn.md) · [English](setup.md)

要使用 `docker run --runtime=radeon-cuda`，请先看[安装包指南](packages.cn.md)。下文从源码仓库构建并运行探针，这些步骤不会注册 Docker Runtime。

## WSL2 前置条件

需要 Windows 系统，AMD 驱动须向 WSL2 提供 `/dev/dxg`，Docker Desktop 须处于 Linux 容器模式，并装有名为 `Ubuntu` 的 x86-64 WSL2 发行版。脚本假定 Docker 守护进程在本机运行，且仓库位于 WSL 也能访问的磁盘上。Windows 命令请在 PowerShell 7 中从仓库根目录运行。

```powershell
wsl -l -v
wsl -d Ubuntu -- test -c /dev/dxg
docker info --format '{{.OSType}}'
python --version
curl.exe --version
```

预期结果是：WSL 版本为 2，设备检查成功，Docker 输出 `linux`，Python 为 3.11 或更高版本。如果缺少构建依赖，请在 Ubuntu 发行版中安装。

```bash
sudo apt-get update
sudo apt-get install build-essential cmake clang python3 binutils libdrm2 libdrm-amdgpu1 libelf1 libnuma1
```

在采用 time64 软件包名的 Ubuntu 版本上，请用 `libelf1t64` 代替 `libelf1`。测试程序的构建脚本会从 `/usr/lib/x86_64-linux-gnu` 复制这四个共享库。首次运行测试使用的是 WSL 上的 Ubuntu 26.04 和基于 Ubuntu 24.04 的 CUDA 基础容器。

## 部署与测试

```powershell
./tests/integration/setup/setup-runtime.ps1
```

如果本地没有 `nvidia/cuda:12.8.1-base-ubuntu24.04`，脚本会自动拉取。随后下载 [runtime.lock.json](../tools/packages/runtime.lock.json) 中列出的七个归档文件，核对其确切大小和 SHA-256 哈希，再直接解包，不运行软件包自带的安装脚本。基础镜像按标签选择，WSL 库来自你本机的安装。该清单只锁定这七个归档文件。

默认卷名为 `rcd-wsl-721-zluda-ddfd719e-1223`。如果卷已存在，脚本只做测试，不会覆盖。安装过程需要联网，测试容器则在禁用网络的状态下运行。使用另一个卷可以隔离实验环境。

```powershell
python tools/packages/fetch_runtime.py
./tests/integration/setup/setup-runtime.ps1 -Offline -Volume rcd-sandbox
./tests/integration/run.ps1 -Volume rcd-sandbox nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/runtime
```

离线部署需要 `.local/runtime-721` 下已缓存的软件包，以及基础镜像。框架脚本只使用默认卷，自定义卷名仅适用于基础启动器。

如需在没有 GPU 的环境中构建原生库，请参阅 [Hook 构建指南](../hook/README.md)。WSL 安装脚本使用相同的 CMake 目标。

## PyTorch ResNet18

请先确保默认运行时已通过测试。镜像、软件包、命名卷和首次使用时的编译需要占用数 GB 空间。请在 WSL Ubuntu 中安装 Rust 1.89+ 和 Cargo，或者通过 `setup-hook.ps1 -RustLift PATH` 传入预编译的 Linux x86-64 Worker。安装过程使用 Windows 的 pip 获取 CUDA 头文件和工具。Hook 运行时不挂载 Python，PyTorch 仍使用其镜像自带的解释器。

```powershell
docker pull pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
./tests/integration/setup/setup-hook.ps1
./tests/integration/setup/setup-blas.ps1
./tests/integration/setup/setup-dnn.ps1
./tests/integration/setup/setup-assets.ps1 -Set vision
./tests/integration/benchmarks/bench-inference.ps1 -Cases pt
```

请在 `.local/bench-pt.log` 中确认 GPU 名称、CPU 与 GPU 的分类结果均为 258，以及一条包含 20 个计时样本的 `BENCH` 记录。首次运行可能要花几分钟逐个编译内核。基准测试会检查完整的 logits。如需更深入的对比，请参阅[性能分析](benchmarks.cn.md)。

## 原生 Linux

使用 systemd 管理的 Docker Engine 时，可直接安装 [Linux 压缩包](packages.cn.md)。下面的 CLI 可独立运行，无需注册 Runtime。

独立的 Python 命令行工具需要本地 Docker 守护进程、`/dev/kfd`、`/dev/dri`，以及 ABI 兼容的主机库。请自行准备包含 `libcuda.so.1` 的目录。这条路径的测试不如 WSL2 充分。请将 `IMAGE` 替换为已拉取到本地的镜像。

```bash
python lift/tools/rcd.py run --dry-run --libs /opt/zluda --rocm /opt/rocm IMAGE
python lift/tools/rcd.py run --libs /opt/zluda --rocm /opt/rocm IMAGE python train.py
```

试运行（`--dry-run`）会检查本地镜像，并打印 Docker 参数列表。Linux 路径会开放所有渲染设备，请只运行可信的工作负载。

## 故障排查

| 现象 | 检查方法 |
| --- | --- |
| 找不到设备 | 先检查 WSL2、Windows 驱动和 Docker Linux 引擎，再考虑安装更多软件包。 |
| HTTP 或校验和错误 | 检查锁定文件中对应的 URL。代理必须支持 HTTP Range 请求。不要关闭校验和检查。 |
| 卷内容不完整 | 用 `docker volume inspect` 查看。先用新的 `-Volume` 名称部署，再改动原来的卷。 |
| 缺少库或符号 | 将镜像 ID 和 Provider 修订版本与锁定的配置对比，并记录第一个失败的符号。 |
| SASS 翻译失败 | 确保 `cuobjdump` 在 PATH 中，运行 `python lift/tools/rcd.py inspect BINARY`，并报告架构和第一条不支持的指令。 |

下载内容、权重和日志保存在 `.local/` 或 Docker 卷中。删除仓库目录不会移除这些卷。切勿为了重置某一项测试而清理所有 Docker 卷。
