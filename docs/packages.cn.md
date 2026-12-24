# 构建与安装 Docker Runtime

[架构与运行流程](architecture.cn.md) · [Docker 挂载与验证](docker-mounts.cn.md) · [English](packages.md)

按 Docker 所在平台和 Linux CPU 架构选包。Linux 执行 `uname -m`，Windows 在 PowerShell 执行 `wsl -d docker-desktop -e uname -m`。Windows 包中的程序运行在 WSL2 的 Linux 环境内。

| ZIP | 平台 | 依赖来源 |
| --- | --- | --- |
| `radeon-cuda-docker-<版本>-x86_64.zip` | Linux 和 Windows WSL2 | 随包归档，也可提供本地依赖 |
| `radeon-cuda-docker-<版本>-arm64.zip` | Linux 和 Windows WSL2 | 实验性，内置 ARM64 依赖 |

同一 CPU 架构在两个平台上使用同一份 ZIP。已发布的 v0.1.0 仍保留原来的四个分平台包和旧版安装脚本。以下新参数仅适用于新版脚本与对应的 ZIP。

- 本地 ZIP 可用 `./install-radeon-cuda.ps1 -PackagePath ./包名.zip -Check` 或 `bash install-radeon-cuda.sh --package-path ./包名.zip --check` 验证。发布脚本检查版本与摘要。手动解压时直接使用包内 installer 目录下的脚本。
- 本地依赖目录使用 `-DepsDir /opt/rcd-deps` 或 `--deps-dir /opt/rcd-deps`，需提供下文目录结构。Windows 下填写 WSL Ubuntu 内的绝对路径。未指定时先查找解压目录中的 deps/，再使用随包提供的 x86-64 归档。

## 从 GitHub Release 安装（x86-64）

下载对应脚本并检查后运行。脚本内置匹配版本的压缩包摘要。发布入口会下载并合并分片，也可使用完整的本地 ZIP 离线安装。两种架构均内置依赖。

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

## 安装已有的压缩包

解压前先用可信的 SHA256SUMS 校验。Linux 在下载目录执行 `sha256sum -c SHA256SUMS --ignore-missing`，Windows 用 `Get-FileHash -Algorithm SHA256 <压缩包路径>` 比对。确认所选文件通过后再解压，进入包含 `package.json` 的目录。在源码仓库执行同名脚本会进入开发环境安装流程。

x86-64 建议使用 Ubuntu 24.04（原生或 WSL2），准备 Python 3.12+、dpkg、curl、libdrm-amdgpu1、libelf1t64、libnuma1 和 libzstd1。请为下载和临时解包预留数 GB 空间。安装器在本地校验包内的 ZLUDA、AMD 库和 NVIDIA 工具。包中不含可选的旧版 torch-router。

### Windows 与 Docker Desktop

请解压到 Windows 本地磁盘，使用 PowerShell 7。需要名为 `Ubuntu` 的 WSL2 发行版、可用的 `/dev/dxg`、Linux 容器模式以及本机 `desktop-linux` 上下文。请勿设置 `DOCKER_HOST`。安装器会更新运行中的引擎配置和用户的 Docker 守护进程配置。

```powershell
./installer/install-radeon-cuda.ps1 -Check
./installer/install-radeon-cuda.ps1
```

### 原生 Linux

需要本机由 systemd 管理的 rootful Docker Engine、jq、/usr/bin/runc、/dev/kfd 和 AMD 渲染节点。安装器会修改 /etc/docker/daemon.json 并重新加载 Docker。请只运行可信工作负载。

```bash
bash installer/install-radeon-cuda.sh --check
sudo bash installer/install-radeon-cuda.sh
```

## Windows 上恢复重启后的注册

Docker Desktop 重建引擎配置时可能丢失自定义 runtime。Windows 安装器会创建并启动名为 `Radeon CUDA Desktop - <用户 SID>` 的计划任务，用户登录时再次启动。任务以当前用户的普通权限运行 Windows PowerShell 和 Docker CLI。脚本保存在 `%LOCALAPPDATA%\radeon-cuda`，移动安装包目录也不会影响它。

任务通过 `docker events` 监测本地引擎断开，连接期间至少每分钟复查一次。Desktop 启动后请等几秒再运行 GPU 作业。恢复注册需要 `~/.docker/daemon.json` 中保留正确的注册项，且 runtime 可执行文件仍在部署目录。任务只维护 `radeon-cuda` 注册项。恢复失败时，请检查任务计划程序以及 `%LOCALAPPDATA%\radeon-cuda\last-error.txt`。

如果二进制文件已安装，可在源码仓库或解压后的安装包中使用 PowerShell 7 运行 `./installer/install-radeon-cuda.ps1 -RepairRegistration`，以创建或修复计划任务。缺少可执行文件时需要完整安装。`-Unregister` 会一并删除计划任务和辅助脚本；已有的 Docker 事件订阅会在 60 秒内结束。

## 验证与注销

x86-64 依赖归档位于解压目录的 `cache/`。解包后的库部署在 Docker 引擎所见的 `/var/lib/docker/radeon-cuda/native/`，由 runtime 在容器启动时只读挂载。要核对容器实际看到的路径并执行 GPU 内核测试，请参阅[挂载表和真机验证步骤](docker-mounts.cn.md)。

先确认输出中包含 `radeon-cuda`。再将 IMAGE 替换成本地可信、CPU 架构匹配且带 CUDA 的 PyTorch 镜像标签。张量求和结果应为 6。

```sh
docker info --format '{{json .Runtimes}}'
docker run --rm --runtime=radeon-cuda IMAGE python -c "import torch; print(torch.arange(4, device='cuda').sum().item())"
```

注销 Runtime 时，Windows 执行 `./installer/install-radeon-cuda.ps1 -Unregister` ，Linux 执行 `sudo bash installer/install-radeon-cuda.sh --uninstall`。已部署的文件和缓存可能仍会保留。

## 从源码仓库构建

在 Ubuntu 24.04 x86-64 上通过 rustup 安装稳定版 Rust。在实际运行 Cargo 的系统上安装两个目标。WSL 中找不到 Linux Cargo 时，脚本会尝试使用 cargo.exe。

```bash
sudo apt-get update
sudo apt-get install build-essential cmake clang python3 curl dpkg g++-aarch64-linux-gnu
rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl
bash tools/build.sh --arch all --package --test
python3 tools/verify_packages.py
```

完成工具链配置后，也可在 PowerShell 7 中启动构建

```powershell
./tools/build.ps1 -Arch all -Package -Test
```

安装包保存在 `dist/`，SHA256SUMS 只覆盖最近一次打包。验证脚本要求同时存在两个标准 ZIP。GitHub 工作流可手动触发，也会在推送 `v*` 标签时运行。手动运行仅上传审核产物。推送与 runtime/Cargo.toml 版本匹配的 vX.Y.Z 标签会在测试与校验通过后发布 GitHub Release。

| Bash 参数 | PowerShell 参数 | 用途 |
| --- | --- | --- |
| `--arch arm64` | `-Arch arm64` | 为单一 CPU 架构构建 Linux 和 WSL2 两个包，也可指定 x86_64。 |
| `--offline` | `-Offline` | 构建时使用已准备好的 Cargo 和 build/pack-cache 缓存。安装时仍可能联网。 |
| `--bundle-deps --arch x86_64` | `-BundleDeps -Arch x86_64` | 将锁定的第三方归档打进私用离线包。目标机仍需具备系统依赖。 |
| `--clean` | `-Clean` | 删除 build/rcd，保留下载缓存。 |

完整离线安装尚未验证。重新分发第三方依赖前，请查阅相应许可条款。

## 本地依赖与实验性 ARM64

构建 ARM64 包时，将下列目录置于 tar 归档根目录，保存为 `build/pack-cache/arm64-deps.tar.gz` 或通过 `RCD_ARM64_DEPS_ARCHIVE` 指定路径。发布构建从仓库变量 `RCD_ARM64_DEPS_URL` 和 `RCD_ARM64_DEPS_SHA256` 读取 HTTPS 地址和摘要。安装器读取包内副本。归档须保留符号链接与执行权限。当前锁定的 x86-64 归档无法提供这些文件。安装器会通过 `installer/prepare.py` 检查关键 ELF 文件。

```text
deps/
├── rcd/
│   ├── zluda/
│   ├── opt/rocm-7.2.1/
│   ├── deps/
│   └── noble/                 # ld-linux-aarch64.so.1 or ld-linux-x86-64.so.2 + glibc
├── blas/opt/rocm-7.2.1/
├── dnn/opt/rocm-7.2.1/
├── aot/lib/                   # AOTriton 0.15 + GPU images
└── hook/bin/                  # ptxas, nvdisasm, cuobjdump
```

两个平台均未完成 ARM64 GPU 实测，WSL2 还需要 ARM64 DXG 支持。如果预检提示架构不匹配，请先核对 Docker 引擎的 CPU 架构与包名。
