# Docker 如何挂载 Radeon 运行库

[English](docker-mounts.md)

本文以发布 ZIP 安装的 runtime 为例。其他机器可以使用同一份容器镜像和启动命令，前提是该机已经完成安装，并且当前 Docker 引擎已注册 `radeon-cuda`。

## 安装时放在哪里

1. x86-64 在线安装时，安装器在 Linux 或 WSL Ubuntu 的 `~/.cache/radeon-cuda/` 缓存下载的归档，校验后组装依赖目录。ARM64 的本地依赖要求见[安装说明](packages.cn.md)。
2. 安装器将组装好的文件部署到 **dockerd 所见的** `/var/lib/docker/radeon-cuda/native/`。Windows 上 Ubuntu 和 Docker Desktop 的文件系统视图不同。[Desktop 部署脚本](../installer/deploy-runtime.sh)通过 `/proc/<dockerd PID>/root` 访问引擎的根目录。
3. 安装器向 Docker 注册名为 `radeon-cuda` 的 OCI runtime。Desktop 使用 `/var/lib/docker/radeon-cuda/runtime`，[原生 Linux 安装器](../installer/native-linux.sh)使用 `/var/lib/docker/radeon-cuda/native/runtime`。

## 启动容器时发生什么

`docker run --runtime=radeon-cuda …` 让引擎调用包装器。包装器修改本次容器的 OCI 配置，添加下表中的挂载、库搜索路径和 GPU 设备规则，然后交给 runc 启动进程。依赖通过只读 bind mount 出现在容器中，同一台机器上的多个容器可以共享部署目录。[运行时实现](../runtime/src/main.rs)

| 引擎中的源路径（相对 `/var/lib/docker/radeon-cuda/native/`） | 容器路径 | 生效条件 |
| --- | --- | --- |
| `rcd/` | `/rcd` | 所有配置，提供 ZLUDA 和 ROCm 基础库 |
| `hook/` | `/hook` | 所有配置，提供兼容层和工具 |
| `blas/`、`dnn/`、`aot/` | `/blas`、`/dnn`、`/aot` | `RCD_PROFILE=torch26` 或 `cudnn`，入口为受支持的 Conda Python |

WSL2 还会将宿主的绝对路径 `/usr/lib/wsl/lib` 挂到容器同一路径，并提供 `/dev/dxg`。原生 Linux 提供 `/dev/kfd` 和 AMD render 设备。设备节点通过 OCI 设备配置传入。默认的 `base` 配置适用于小型内核测试。

`/rcdcache` 默认使用 512 MiB 的临时可写 tmpfs，也可以显式挂载 Docker 卷以跨容器复用。模型权重和用户脚本按应用需要用 `-v` 挂载。源码开发模式下的旧 WSL 卷路径与上表的发布包布局不同。

## 怎样验证

**无 GPU 的 GitHub CI** 可以给 runtime 输入一份示例 OCI 配置，检查输出的源路径、目标路径、设备声明和缓存配置。仓库已有 [Rust 单元测试](../runtime/src/main.rs)和[安装器测试](../installer/test-native.py)，由 [CI 工作流](../.github/workflows/ci.yml)执行。这里的设备号是测试输入；测试通过只说明相应配置逻辑符合断言。

**在有兼容 AMD GPU 的机器上**，依次执行：

```sh
docker info --format '{{json .Runtimes}}'
docker run --rm --runtime=radeon-cuda nvidia/cuda:12.8.1-base-ubuntu24.04 cat /proc/self/mountinfo
python examples/run.py ptx
python examples/run.py cubin
```

第一步应看到 `radeon-cuda`。若提示 `unknown or invalid runtime name`，应检查当前 Docker context 和引擎注册状态，此时包装器还没有运行。第二步检查容器自身看到的 `/rcd`、`/hook` 和 `/rcdcache`。在仓库根目录按[示例要求](../examples/README.cn.md)运行最后两步，分别验证 PTX 和仅含 SM80 机器码的 CUBIN，两个样例都应返回 `PASS 256/256`。

要验证另一台机器能复现，使用发布包在该机安装，记录 GPU、驱动、Docker 版本和上述结果；要验证 Docker Desktop 重启后的持久性，重启后重复这四步。涉及 cuDNN 或模型推理的兼容性还需在相应加速配置下单独运行实际工作负载。
