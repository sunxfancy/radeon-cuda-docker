# 构建与安装 Docker Runtime

[架构与运行流程](architecture.cn.md) · [Docker 挂载与验证](docker-mounts.cn.md) · [English](packages.md)

想减少下载量，可选择[按需安装](components.cn.md)。Windows 使用 `-OnDemand`，Linux 使用 `--on-demand`。需要包含新安装脚本和核心 ZIP 的构建。只提供镜像版的发布默认启用按需安装。

按 Docker 所在平台和 Linux CPU 架构选包。Linux 执行 `uname -m`，Windows 在 PowerShell 执行 `wsl -d docker-desktop -e uname -m`。Windows 包中的程序运行在 WSL2 的 Linux 环境内。

| ZIP | 平台 | 依赖来源 |
| --- | --- | --- |
| `radeon-cuda-docker-<版本>-x86_64.zip` | Linux 和 Windows WSL2 | 随包归档，也可提供本地依赖 |

x86-64 在两个平台上使用同一份 ZIP。已发布的 v0.1.0 仍保留原来的四个分平台包和旧版安装脚本。以下新参数仅适用于新版脚本与对应的 ZIP。

- 本地 ZIP 可用 `./install-radeon-cuda.ps1 -PackagePath ./包名.zip -Check` 或 `bash install-radeon-cuda.sh --package-path ./包名.zip --check` 验证。发布脚本检查版本与摘要。手动解压时直接使用包内 installer 目录下的脚本。
- 本地依赖目录使用 `-DepsDir /opt/rcd-deps` 或 `--deps-dir /opt/rcd-deps`，需提供下文目录结构。Windows 下填写 WSL Ubuntu 内的绝对路径。未指定时先查找解压目录中的 deps/，再使用随包提供的 x86-64 归档。

<a id="cdna"></a>
## AMD Instinct 实验构建

在 x86-64 Linux 上为 CDNA 3（MI300X、MI325X，gfx942）和 CDNA 4（MI350X、MI355X，gfx950）构建同一个驱动。使用 Linux 文件系统中的 Git 检出目录和 LF 换行。除常规依赖外，需要 Git LFS、Linux Rust 和 musl 目标、CMake、Ninja、libclang、ROCm 7 HIP 开发文件、设备库和支持两种目标的 LLVM 工具。请安装 ROCm 数学库、MIOpen 和 SMI 的开发链接库。首次构建会编译 ZLUDA 固定的 LLVM 和 HiGHS，建议预留充足的磁盘空间。非标准安装可设置 ROCM_PATH、LLVM_BIN、OCML_BC 和 LIBRARY_PATH。

```bash
git -c core.autocrlf=false submodule update --init --recursive vendor/ZLUDA
git -C vendor/ZLUDA lfs pull
bash tools/build.sh --release --test --package --cdna-mfma
python3 tools/verify_packages.py
```

使用 --cdna 仅启用 Wave64 兼容路径。--cdna-mfma 额外启用实验性 FP16、BF16、有符号 INT8 和 FP8 矩阵指令。PowerShell 对应 -Cdna 或 -CdnaMfma，构建在 Linux 或 WSL 中运行。两者都需要 Linux Cargo。离线构建前需准备好子模块、LFS 文件、Cargo 缓存和依赖包。

完整 ZIP 文件名以 -cdna.zip 或 -cdna-mfma.zip 结尾。解压后从该目录运行 bash installer/install-radeon-cuda.sh --check。安装器在解包依赖后安装经过校验的 libnvcuda.so。完整包额外携带两代 Instinct 的 AOTriton 内核。使用 --deps-dir 时需自行提供匹配的内核。由同一 payload 生成的本地核心组件也会使用新驱动。默认构建仍使用已锁定的预编译驱动。不要用默认发布包替代实验包。

--test 会额外运行离线编译检查。已知 extern_func 与 func_ptr 两个用例仍会报告诊断。真机验证见 [ZLUDA 测试说明](https://github.com/sunxfancy/ZLUDA/blob/83dc7b3850101b39eb9f6d5e751d73eb0ba33169/tests/cdna/README.cn.md)。目前未验证 Instinct 上的应用正确性、性能或 WSL 硬件支持。

## 从 GitHub Release 安装（x86-64）

下载对应脚本并检查后运行。脚本内置匹配版本的压缩包摘要。发布入口会下载并合并分片，也可使用完整的本地 ZIP 离线安装。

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

先确认输出中包含 `radeon-cuda`。以下断网测试使用本地 PyTorch 2.9.1 CUDA 13 镜像。cudnn 配置使用随包加载器启动 Python。张量求和应为 6。

```sh
docker info --format '{{json .Runtimes}}'
docker run --rm --pull=never --network none --runtime=radeon-cuda -e RCD_PROFILE=cudnn pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime python -c "import torch; x=torch.arange(4,device='cuda'); total=x.sum().item(); print(torch.cuda.get_device_name(0), total); assert total == 6"
```

注销 Runtime 时，Windows 执行 `./installer/install-radeon-cuda.ps1 -Unregister` ，Linux 执行 `sudo bash installer/install-radeon-cuda.sh --uninstall`。已部署的文件和缓存可能仍会保留。

## 从源码仓库构建

在 Ubuntu 24.04 x86-64 上通过 rustup 安装稳定版 Rust。在实际运行 Cargo 的系统上安装 x86_64 musl 目标。WSL 中找不到 Linux Cargo 时，脚本会尝试使用 cargo.exe。

```bash
sudo apt-get update
sudo apt-get install build-essential cmake clang python3 curl dpkg
rustup target add x86_64-unknown-linux-musl
bash tools/build.sh --arch x86_64 --package --test
python3 tools/verify_packages.py
```

完成工具链配置后，也可在 PowerShell 7 中启动构建

```powershell
./tools/build.ps1 -Arch x86_64 -Package -Test
```

安装包保存在 `dist/`，SHA256SUMS 只覆盖最近一次打包。验证脚本校验标准 x86_64 ZIP。

手动运行 Release 工作流时，默认只构建和验证安装包。需要下载审核时，勾选 `keep_packages`。推送 `v*` 标签时，工作流会自动上传验证通过的安装包。只有推送与 `runtime/Cargo.toml` 版本匹配的 `vX.Y.Z` 标签才会发布 GitHub Release。手动审核和发布中转使用的 Actions 产物均保留 2 天，正式 Release 附件不受影响。

| Bash 参数 | PowerShell 参数 | 用途 |
| --- | --- | --- |
| `--offline` | `-Offline` | 构建时使用已准备好的 Cargo 和 build/pack-cache 缓存。安装时仍可能联网。 |
| `--bundle-deps --arch x86_64` | `-BundleDeps -Arch x86_64` | 将锁定的第三方归档打进私用离线包。目标机仍需具备系统依赖。 |
| `--clean` | `-Clean` | 删除 build/rcd，保留下载缓存。 |

完整离线安装尚未验证。重新分发第三方依赖前，请查阅相应许可条款。

## 本地依赖目录


```text
deps/
├── rcd/
│   ├── zluda/
│   ├── opt/rocm-7.2.1/
│   ├── deps/
│   └── noble/                 # ld-linux-x86-64.so.2 + glibc
├── blas/opt/rocm-7.2.1/
├── dnn/opt/rocm-7.2.1/
├── aot/lib/                   # AOTriton 0.15 + GPU images
└── hook/bin/                  # ptxas, nvdisasm, cuobjdump
```

## 发布组件镜像

1. 发布前审核实际分发文件的许可和声明，尤其是 NVIDIA 工具、ZLUDA、ROCm 及系统库。确认可分发后，将仓库 Actions 变量 RCD_PUBLISH_COMPONENTS 设为 true。默认沿用原打包模式。手动运行 Release 仍只构建本地安装包，不推送镜像。
2. 更新 runtime/Cargo.toml 及对应锁文件。推送匹配的 vX.Y.Z 标签会使用 GITHUB_TOKEN 的 packages:write 权限将组件发布到 ghcr.io/OWNER/REPO/components。若首次创建的包是私有的，匿名检查会阻止发布。确认公开范围后，在 GHCR 中设为 Public，再重跑失败任务。不要删除仍被历史清单引用的镜像版本。
3. 构建根据规范化的 Core 与 Hook 文件内容生成标签。ZLUDA 和 CUDA 工具分别放在所属镜像的独立层。可选组使用 ROCm 版本、锁定记录与组装逻辑的哈希作为复用依据。命中已有标签时跳过相应可选包下载。每个 AMD deb 各自生成一层。manifest.json 固定镜像摘要、组件依赖及回退归档。校验发布资产并试装 Linux 启动器后才创建 GitHub Release。
4. 镜像版默认跳过完整 ZIP。若需同时发布完整包，将 RCD_FULL_PACKAGE 设为 true。完整包模式仍支持原有 OCI runtime。镜像模式使用[按需启动器](components.cn.md)。
