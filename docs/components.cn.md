# 实验性按需组件挂载

[English](components.md) · [原有安装方式](docker-mounts.cn.md) · [启动脚本](../tools/rcd_components.py) · [配置示例](../tools/packages/components.example.json)

同一个 CUDA 镜像可以运行不同程序。实验启动器根据可执行文件和命令选择组件，通过 Docker 的只读镜像挂载共享文件。普通程序只挂载 /rcd 和 /hook。它不修改 Docker 配置、应用镜像或 v0.3.0 安装包，也不需要注册 OCI runtime。直接执行原有的 docker run 命令不会启用此功能。

## 安装和启动

使用包含核心 ZIP 的新版发布脚本。已发布的 v0.3.0 不支持这些开关。需要 Python 3.11+、curl、支持镜像挂载的 Docker 和已拉取的可信应用镜像。Windows 使用 PowerShell 7，原生 Linux 以能访问 Docker 的普通用户执行。

~~~powershell
./install-radeon-cuda.ps1 -OnDemand
python "$HOME/.local/share/radeon-cuda/run.py" IMAGE /usr/bin/python3 app.py
~~~

~~~bash
bash install-radeon-cuda.sh --on-demand
python3 ~/.local/share/radeon-cuda/run.py IMAGE /usr/bin/python3 app.py
~~~

发布安装器校验平台 ZIP。采用镜像分发时，ZIP 只含启动器、清单、锁定文件和文档，安装时还需拉取两个核心镜像。源码构建后可改用仓库 installer 目录下的同名脚本和相同开关，脚本会使用 .local/components 或从 release payload 准备核心。安装目录默认是 ~/.local/share/radeon-cuda，可在安装和运行时设置相同的 RCD_HOME。使用本地 tar 的安装会保留核心归档。镜像版清理缓存后会按原摘要重新拉取。升级不会自动删除旧归档和镜像。

从 AMD 源安装 BLAS 或 DNN 时会自动获取缺失的 ubuntu:24.04 解包镜像，下载并校验对应的锁定归档。DNN 依赖 BLAS。支持绝对路径或镜像 PATH 内的 ELF 程序名，容器禁网。动态加载失败默认只记录依赖，手动重跑生效。仅对可安全重放的命令使用 `--retry`，也可提前指定 `--include dnn`。可使用 `-v HOST:TARGET:ro` 挂载只读文件。

安装后仓库中的 `python examples/run.py ptx` 和 `cubin` 自动使用启动器。传 `--full` 可切回已注册的完整运行时。Qwen、AOTriton、FFT 及依赖完整 Docker 参数的工作负载请继续使用完整安装或自定义配置。

## 镜像版的下载与回滚

带有 manifest.json 的发布版本将 Linux Core、WSL2 Core、Hook、BLAS、DNN 存为同一个 GHCR 仓库中的独立镜像。只拉取当前平台的 Core 和共享 Hook。BLAS 与 DNN 按需选择。每个镜像用不可变摘要定位。安装器内置的 SHA-256 校验覆盖包含清单的 ZIP。

- `RCD_DOWNLOAD_SOURCE=auto` 为默认值。先查所有本地候选，再依次尝试镜像站和发布仓库。BLAS 或 DNN 拉取失败时，使用锁定的 AMD 归档在本地构建。
- `registry` 禁止回退到 AMD。`amd` 直接从 AMD 获取可选组。Core 和 Hook 在这两种模式下仍需本地缓存或镜像仓库。
- `RCD_REGISTRY=registry.example.org/team/components` 指定完整的镜像仓库路径，省略协议、标签和摘要。镜像站必须保留原始 manifest 摘要。
- 安装另一版本时使用该版本的发布脚本。安装会激活新版，旧版保留在 releases/X.Y.Z。以下命令列出版本并切换默认版本，示例版本必须已安装。设置 RCD_VERSION 可以临时覆盖默认值。回滚不删除镜像，清理 Docker 缓存后可能需要网络。

~~~bash
python "$HOME/.local/share/radeon-cuda/run.py" --list-versions
python "$HOME/.local/share/radeon-cuda/run.py" --use-version 0.4.0
~~~

### 用 PyTorch 验证按需加载

先拉取下方可信镜像。启动器按镜像 PATH 的绝对目录顺序查找 python，无需启动镜像内的 shell。入口必须是动态链接的 ELF，脚本需显式传给解释器。下方矩阵测试可以安全重试，首次执行可能先看到 cuBLAS 错误，随后启动器只补齐 BLAS 并预加载兼容库。重复同一命令会复用计划。已知需要矩阵运算时可用 `--include blas` 代替 `--retry`。

~~~bash
python "$HOME/.local/share/radeon-cuda/run.py" --retry pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime python -c "import torch; x=torch.ones((16,16),device='cuda'); print((x@x)[0,0].item())"
~~~

R9700 实测输出为 16.0，无需 DNN 或 FFT。在集成测试中同时传入 `--dnn --torch` 可运行全部 12 个用例。

## 复跑

需要支持实验性 `--mount type=image` 的 Linux 容器引擎。本次验证用 Docker Desktop 29.5.3、WSL2、R9700 和 ROCm 7.2.1。宿主脚本使用 Python 3.11+ 和 curl。以下命令均从仓库根目录执行。

在 Ubuntu WSL 按[构建指南](packages.cn.md)准备工具链和 Python 3.12+，执行以下命令。已有可信的 release payload 时可以跳过编译。准备步骤只下载 rcd 和 bin 组，构建另需头文件等依赖。使用新的输出目录，保留 Linux 文件名大小写和符号链接。

~~~bash
bash tools/build.sh --release --arch x86_64
python3 installer/prepare.py wsl2 --core-from-build build/rcd/x86_64/release/payload --output .local/components
~~~

回到 Windows PowerShell。第一条命令预取解包辅助镜像，基础用例不需要它。测试镜像使用较大的 NVIDIA CUDA 开发镜像，仅用于验证。首次执行 /linked 或完整测试会按需获取约 1.78 GB 的 BLAS 归档，解包和导入需要额外磁盘空间。

~~~powershell
docker pull --platform linux/amd64 ubuntu:24.04
docker build --network=none -t rcd-lab/probes:dev tests/integration/components
python tools/rcd_components.py --manifest tools/packages/components.example.json rcd-lab/probes:dev /base
python tools/rcd_components.py --manifest tools/packages/components.example.json rcd-lab/probes:dev /linked
python tools/rcd_components.py --manifest tools/packages/components.example.json --retry rcd-lab/probes:dev /dynamic
python tests/integration/components/run.py tools/packages/components.example.json
~~~

追加 `--dnn` 可运行全部 10 个用例。DNN 组另需下载约 347 MB 的 MIOpen 和 rocRAND 归档，并复用 BLAS 组。同一用户的并发启动进程按目标镜像引用加锁，后到的进程在取得锁后复查本机镜像。首次解包、导入大镜像可能要数分钟，后续直接挂载缓存。

替换镜像和绝对路径即可测试其他已拉取的可信应用，例如 `IMAGE /opt/conda/bin/python /app/test.py`。显式命令会覆盖镜像入口，省略命令时使用镜像的 ENTRYPOINT 和 CMD，不给应用联网或挂载 Docker socket。原生 Linux 需将准备命令中的 wsl2 改为 linux，启动时指定 `--platform linux`，本次未验证。

## 选择规则

- 静态阶段用配套 glibc 加载器的 --list 递归解析 ELF 依赖，不执行 main。没有按镜像内的文件清单推断需求。cuBLAS 和 cuBLASLt 选择 blas，cuDNN 选择 dnn 及其间接依赖 blas。rocBLAS 自身需要 hipBLASLt。
- 动态阶段通过 LD_DEBUG=libs 观察库查找请求，存在额外开销。只有任务失败且发现新组件时才记录补装计划。默认原样返回失败码，下一次显式启动再补装。仅对允许重复执行的任务使用 `--retry`，它会重启整个容器。进程成功时忽略未满足的可选探测，静默 CPU 回退可能需要手动指定 `--include blas`。
- 计划缓存默认在 ~/.cache/radeon-cuda/plans，按应用镜像 ID、命令参数、清单、核心镜像 ID 和平台区分。缓存保存组件名及验证状态。用 `--refresh` 复查，用 `--plan` 准备静态依赖但不执行 main。后者也可能下载组件。
- 只使用可信的宿主机清单和应用。容器日志可影响预设组件的选择。远程组件必须固定为 `仓库@sha256:摘要`。本地镜像已存在时优先复用，更新组件需更换标签。缺少本地镜像时，sources 支持组件根目录、可信 tar、`volume:卷名` 或 blas/dnn 的 `locked` 下载模式。后者沿用仓库的 SHA-256 锁。目录或卷导入会额外保留一份 Docker 镜像。不要对已有大卷重复导入。
- 库查找和直接链接不能证明应用实际调用过矩阵乘法。绝对路径加载、子进程、框架自动回退或提前绑定都可能影响判断。math 和 aot 需另配镜像；不会自动启用旧版 PyTorch 配置或替换算子。

## 已验证范围

[实机测试](../tests/integration/components/run.py)在同一镜像中验证基础驱动写入和两种 1×1 SGEMM 调用。/base 无 BLAS 也返回 42，/linked 启动前补挂 BLAS，/dynamic 首次失败后能按计划重试并得到 6×7=42。缓存命中时无需重试，重新运行 /base 仍然没有 BLAS。脚本也检查没有挂载 /dnn 或 /aot。

核心组装实际下载了 10 个锁定归档，共 162,208,998 字节，不含应用镜像、构建依赖和本地编译产物。另一次用新标签从锁定的 AMD 源下载、校验并导入 BLAS 和 DNN 组。解包辅助镜像使用本机已有的 CUDA 12.8.1 开发镜像。以上大小均为归档大小，实际解包及 Docker 存储占用更大。

在 R9700 上，[cuDNN 9 卷积测试](../tests/integration/components/dnn.cpp)通过 dlopen 加载 cuDNN，首次缺库后按授权重试，自动挂载 DNN 和间接依赖 BLAS。1×1 卷积使用权重 11，四个输出均与 CPU 计算相符。第二次运行命中缓存。随后运行矩阵测试不挂载 DNN，基础测试也不挂载 BLAS。单独尝试 cudnnAddTensor 时返回错误码 3000，卷积通过不代表其他算子均可用。

本机临时 Registry 验证了按摘要拉取。两个进程同时请求新的 hook 镜像，仓库日志只记录了一次 20,140,608 字节的层下载。关闭仓库后，缓存仍可启动基础测试。未向公网推送镜像，也未验证公网仓库鉴权。
