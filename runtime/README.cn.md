# 适用于 Linux 和 WSL2 的 Docker 运行时

[English](README.md)

如果你使用的是包含 `package.json` 的解压包，请按照[安装包指南](../docs/packages.cn.md)操作。在线 x86-64 安装包会在安装过程中下载依赖。以下说明针对源码检出。

## 原生 Linux（实验性）

请在可信的源码检出中运行 Bash 入口脚本。主机须为 x86-64，并具备 systemd、使用标准 socket 和 daemon.json 的 rootful Docker Engine、`/usr/bin/runc`、jq 以及 AMD 内核驱动。包装器会授予对 /dev/kfd 和所有 AMD 渲染节点的读写权限，因此只能用于可信的工作负载。原生 Linux 目前只有测试夹具覆盖，GPU 测试是在 Docker Desktop 上进行的。

请提供已解压且可信的 Linux bundle。手动 bundle 方式需要在本地准备好文件。按下文构建 musl 运行时，并将其复制为 `runtime`。用构建好的 hook 目录准备 `hook/`。再准备 `rcd/`，其中 ZLUDA 放在 `zluda/`，原生 ROCm 放在 `opt/rocm-7.2.1/`，依赖放在 `deps/`。KFD 需要使用 Linux 版 HSA 运行时。加速 profile 还需要 `blas/`、`dnn/`、`aot/lib/` 和 `rcd/noble/`。检查只覆盖基础文件，不能证明 GPU 可以执行。

```bash
bash installer/install-radeon-cuda.sh --check --bundle /path/to/linux-bundle
sudo bash installer/install-radeon-cuda.sh --bundle /path/to/linux-bundle
docker info --format '{{json .Runtimes}}'
sudo bash installer/install-radeon-cuda.sh --uninstall
```

默认 bundle 为 `.local/linux-bundle`。注册时会将文件部署到 `/var/lib/docker/radeon-cuda/native`，备份现有的守护进程配置，验证新配置，然后重新加载 Docker。卸载只会移除注册信息，之前的 bundle 和配置备份仍保留在磁盘上。

## WSL2 上的 Docker Desktop

`radeon-cuda` 是一个实验性的 Rust OCI 包装器，已在 x86-64、Docker Desktop Engine 29.5.3、Linux 容器和 R9700 上测试。它将生命周期命令委托给 `/usr/bin/runc`，仅在 create/run 时修改生成的 OCI spec。它没有 Docker socket 客户端，也不会检查镜像。它需要显式启用，不会改变默认运行时。

## 在准备好的开发机上安装

使用 `./installer/install-radeon-cuda.ps1 -Check` 检查 GPU、Docker Desktop、本地产物和卷，不会更改配置。在 WSL2 中请使用 `bash installer/install-radeon-cuda.sh -Check`。去掉 `-Check` 即可部署。两个入口都使用 Windows 的 Docker Desktop 引擎。脚本需要下文列出的预先准备好的资源，不会下载缺失的依赖。

请先完成 [WSL2 安装](../docs/setup.cn.md)和[原生 SDPA 安装](../docs/native-sdpa.cn.md)，包括 PyTorch 路由器。请使用可信的本地源码检出。此集成需要 Docker Desktop 的 WSL 发行版、desktop-linux context、本地 Docker 卷和锁定版本的 7.2.1 运行时。安装脚本要求存在 `rcd-wsl-721-zluda-ddfd719e-1223`、`rcd-python312-v1`、`rcd-blas-721` 和 `rcd-dnn-721`。请保留这些卷，直接的 OCI 挂载无法防止 Docker 清理（prune）它们。各个 hook 和 AOTriton 库必须已经构建好。只有运行时可执行文件需要 Rust 交叉编译目标。

在 PowerShell 7 中，从仓库根目录运行：

```powershell
rustup target add x86_64-unknown-linux-musl
$env:CARGO_TARGET_DIR="$PWD/.local/oci-target"
$env:CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER='rust-lld'
cargo build --locked --release --target x86_64-unknown-linux-musl --manifest-path runtime/Cargo.toml
./installer/install-radeon-cuda.ps1
docker info --format '{{json .DefaultRuntime}}'
docker run --rm --runtime=radeon-cuda nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/runtime
```

安装过程会将二进制文件复制到 Desktop 的 Linux 环境中的 `/var/lib/docker/radeon-cuda`。随后验证当前生效的守护进程配置，用 SIGHUP 让 dockerd 重新加载，确认注册成功，并在备份 `~/.docker/daemon.json` 后将运行时路径合并进去。这依赖 Docker Desktop 的内部实现，因此升级或重启后请检查注册状态，必要时重新运行安装脚本。使用 `./installer/install-radeon-cuda.ps1 -Unregister` 可以只移除注册信息，二进制文件和卷会保留。

## 运行现有的 PyTorch 程序

```powershell
docker run --rm --runtime=radeon-cuda --network none `
  -e RCD_PROFILE=torch26 -e PYTHONPATH=/llm/packages -e OMP_NUM_THREADS=4 `
  -v "${PWD}/.local/llm:/llm:ro" -v rcd-torch-cu124-cache:/rcdcache `
  -v "${PWD}/examples/qwen_generate.py:/app.py:ro" `
  pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime python /app.py
```

此示例挂载了用户的程序、模型、依赖和可信的翻译缓存。GPU 和兼容库由运行时提供。如果不挂载缓存，则使用私有的 tmpfs。切勿在互不信任的任务之间共享可写缓存。主机 GPU 访问和动态翻译只适用于可信的工作负载。运行时不会安装 Python 启动适配器。

默认的 base profile 会保留 argv 并提供 CUDA 库。`RCD_PROFILE=torch26` 会启用锁定版本的 CUDA 12.4 PyTorch 2.6 ABI，并要求直接使用 Python 命令。包装器通过已部署的 glibc 加载器运行选定的 Conda 解释器，预加载原生库，并保留脚本参数。此 profile 不支持 shell 入口点、任意 Python 环境、多级进程树和其他 torch 版本。运行时不会推断镜像身份，请只在镜像匹配时选择该 profile。

## 验证生成与训练

```powershell
wsl -d Ubuntu -- bash tests/integration/pytorch/test-qwen-runtime.sh fp16
wsl -d Ubuntu -- bash tests/integration/pytorch/test-qwen-runtime.sh bf16
./tests/integration/pytorch/test-torch-sdpa.ps1 -CheckExisting -RuntimeLogs
```

WSL 脚本通过互操作调用 docker.exe，使用同一个 Desktop 守护进程。请针对每种精度检查两次带缓存的生成、带缓存与不带缓存结果的一致性、1024 token 的 prefill，以及两次完整模型的 SGD 更新。预期有 672 次融合前向启动和 48 次反向启动。冷启动时间可能主要消耗在 CUDA 内核翻译上。
