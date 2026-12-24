# 运行示例

[English](README.md) · [安装 Runtime](../docs/packages.cn.md) · [架构说明](../docs/architecture.cn.md)

建议先跑两个小内核。它们不需要模型权重，也不需要在宿主机安装 PyTorch 或 CUDA Toolkit。请单独安装 Runtime，再使用**源码仓库**运行示例。所有命令均在仓库根目录执行，也就是本文件的上一级目录。

实测环境为 x86-64、R9700、Windows PowerShell 7、Docker Desktop Linux 容器和 WSL2 Ubuntu。宿主机需要 Python 3.11+ 和 Docker CLI。探针使用 Linux 的 `cc`，可在 Ubuntu 中安装 `build-essential`。Windows 启动器会调用 `wsl.exe -d Ubuntu`，请把仓库放在共享的 Windows 磁盘上。原生 Linux 使用本机 `cc`，必要时将命令中的 `python` 换成 `python3`。本文不覆盖 ARM64。

## 1. 检查注册并运行 PTX

```sh
docker info --format '{{json .Runtimes}}'
docker pull nvidia/cuda:12.8.1-base-ubuntu24.04
python examples/run.py ptx
```

第一条命令应列出 `radeon-cuda`。若没有，先按上面的安装指南完成注册。启动器将 [probe.c](../tests/integration/cuda/probe.c) 编译为临时 Linux 程序，把程序和示例目录只读挂载到容器，再通过 `--runtime=radeon-cuda` 运行原始 CUDA 镜像。探针加载 [store_tid.ptx](store_tid.ptx)，启动一个包含 256 个线程的线程块，逐项检查读回的整数是否等于线程编号。

```text
devices=1 GPU=AMD Radeon AI PRO R9700 [ZLUDA]
PASS 256/256 [0,1,...,255]
```

设备名可能不同。判断计算是否正确要看 PASS 行。

## 2. 改用只含 SASS 的 CUBIN

```sh
python examples/run.py cubin
```

这次同一个探针打开 [store_tid.cubin](store_tid.cubin)。这是没有内嵌 PTX 的 SM80 二进制文件。Hook 请求恢复 PTX，ZLUDA 加载转换结果。应再次看到 256 项检查全部通过。冷启动时可能先打印 `[rcd] miss` 和 `Assembly passed`。两个小示例都使用临时缓存。[store_tid.sass](store_tid.sass) 是供阅读的反汇编清单，不能直接运行。

## 3. 使用 Qwen2.5-0.5B-Instruct 生成文本

下面的准备脚本会下载约 1 GB 模型文件及 Python 依赖包。拼接权重需要约 2 GB 可用空间，PyTorch 镜像还需额外空间。请使用 PowerShell 7，并准备 pip 和 curl。Linux 装有 pwsh 时可通过 `pwsh -File` 调用准备脚本。

```powershell
./tests/integration/setup/setup-qwen.ps1
docker pull pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime
python examples/run.py qwen
```

[qwen_generate.py](qwen_generate.py) 在容器内运行。它从只读的 `/llm` 加载模型，使用 FP16，调用 Transformers 的 `model.generate()`，开启 KV Cache，最多生成 128 个新 token。已有模型目录可以使用 `python examples/run.py qwen --model PATH`，目录中需包含 config.json、tokenizer.json、model.safetensors 和装有匹配 Linux Python 3.11 依赖的 packages/。一次实测输出如下。

```text
The capital of France is Paris.
```

生成持续到模型输出结束标记或达到 128 个新 token 的上限。[run.py](run.py) 针对该构建启用 `cudnn` 配置和实验性 SM90 能力报告。带缓存解码时，可检查是否出现含 S=1 的 `[sdpa] AOTriton forward`。首次运行需要翻译内核，后续通过 Docker 卷 `rcd-examples-qwen` 复用 PTX。只在可信任务之间共享此卷。三个示例运行时均关闭容器网络。

## 遇到问题时

- **找不到 cc**。在 Ubuntu 中安装 build-essential。编译发生在容器外。
- **PTX 通过，CUBIN 失败**。检查首条 Worker 错误和安装的 `/hook/bin` 工具。汇编通过不代表计算正确。
- **缺少 /llm 或 transformers**。执行上面的准备脚本。单独下载权重不会安装 Python 依赖。
- **有文本但没有 AOTriton 日志**。先核对完整镜像标签和 [SDPA 调度说明](../docs/native-sdpa.cn.md)，仅凭文本无法确认已使用 Flash Attention。
