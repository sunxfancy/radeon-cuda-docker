# 贡献指南

[English](CONTRIBUTING.md)

请从一个可复现的小用例开始。框架运行失败时，独立的 CUDA 程序尤其有用。新增 API 时，请说明其 ABI、错误行为、流的执行顺序和资源所有权。

## 本地检查

使用 Python 3.11+ 和稳定版 Rust，在仓库根目录运行。

```shell
python -m unittest discover -v
python tools/check_repo.py
cargo test --locked --manifest-path lift/Cargo.toml
```

在装有 GCC、Bash 和 Python 的 x86-64 Linux 上，请使用虚拟环境并运行

```bash
python -m pip install --target .local/headers --only-binary=:all: --no-deps nvidia-cuda-runtime-cu12==12.8.90
bash tools/check-linux.sh
```

Linux 检查包括使用桩实现的 MIOpen 生命周期测试和翻译器缓存测试，以及 C 语法检查。CI 矩阵还会解析 PowerShell 脚本。这些检查不需要 GPU、私有凭据或自托管 Runner。

涉及硬件的更改，请提供 GPU、驱动、Provider 修订版本、镜像摘要、运行命令、CPU 参考结果和误差容限。跳过的测试要明确说明。涉及性能的更改，应附上预热后的原始样本和对照配置。可选的 `./tests/integration/verify-stack.ps1 -IncludeBenchmarks` 需要完整的[测试夹具配置](docs/reference.cn.md)，并会下载大量数据。

## 审查清单

- 为能触发失败的最小输入添加回归测试。如果不支持的输入可能悄无声息地产生错误结果，也要覆盖到。
- 使用[清单流程](docs/reference.cn.md#cuda-api-清单)重新生成 API 映射。不要手动编辑生成的流表。
- 源文件保持 LF 换行格式。下载内容、权重、工具链和日志不要提交到 Git。
- 只提交你有权贡献的代码。不要附带专有二进制文件或私有模型权重。

## 许可

对项目原创文件的贡献按 [MPL-2.0](LICENSE) 接受。新的源文件请保留 SPDX 标识。对于引入的第三方代码，请保留上游条款并记录本地修改。无需另行签署 CLA。

发布分支版本不要求提交拉取请求。欢迎向上游提交补丁。引入下游修复时，请核实其许可证，保留声明，注明作者，并链接到原始修订版本。详见[项目治理](GOVERNANCE.cn.md)。

## 选择回归检查

临时抓取的数据和探索性脚本请放在已被 Git 忽略的 `.local/` 目录下。如果修复需要永久保留的复现用例，请扩展现有的测试套件。检查项应当能在原始缺陷上失败，并记录所依赖的外部输入。

在仓库根目录运行 `python -m unittest discover -v`，即可执行 `tests/unit/` 中的可移植测试。`lift/tools/` 中的离线 Python 转换器用于提供参考结果。实际部署的 CUDA Worker 用 Rust 编写。

进行 GPU 检查时，请先[准备工具](lift/README.cn.md)，再运行 `python lift/tools/differential.py --suite NAME`。`lift` 用于检查翻译准确性，`hook` 用于检查模块加载和缓存行为，`compare` 用于生成离线转换器的对比报告。可以用 `--image`、`--volume`、`--distro` 选择本地资源，前两个套件还支持 `--hook`。

## WSL 回归测试套件

请先准备 [WSL 运行时](docs/setup.cn.md)和所选框架的依赖，再使用 PowerShell 7 运行。运行测试前可以先列出用例。

```powershell
./tests/integration/test.ps1 -List
./tests/integration/test.ps1 -Suite math
./tests/integration/test.ps1 -Suite graph -Case half,bf16
./tests/integration/test.ps1 -Suite ssui -Case whisper -Dnn
./tests/integration/test.ps1 -Suite tensorflow -ImageNet -Case MobileNetV2
./tests/integration/test.ps1 -Suite qbench -CheckExisting
```

使用 `-Case` 可以只运行部分用例，不指定时会检查所选套件中的全部用例。完整的 Qwen 套件会在两种精度下对比 Flash 与 math 的输出，单独运行某个 Qwen 用例时只检查是否运行完成。`-CheckExisting` 只验证 `.local/` 中已有的日志，不运行容器，因此不能证明新的构建能够通过。请根据警告中给出的路径查看失败日志。只要有一个所选用例失败，运行脚本就会返回失败。

设置 `RCD_MODEL_ROOT` 可以覆盖 SSUI 模型目录，设置 `RCD_BGE_SNAPSHOT` 可以指定本地的 BGE 快照。对于默认期望 R9700 的测试程序，`RCD_EXPECT_GPU` 可以更改期望匹配的设备名子串。选择其他 GPU 并不代表该 GPU 受支持。

实际的模型代码请保留在对应的框架测试夹具中。普通用例请添加到 `tests/integration/test.ps1`，并加入能够确认确实执行过的检查。TensorRT 引擎构建、OCI 调度和 Rust 冷缓存验证应保留各自独立的流程。

## 测试代码放在哪里

GPU 启动脚本请放在 [tests/integration](tests/integration/README.cn.md) 中。CUDA 测试源码请放在 `tests/integration/cuda/`，特定框架的测试程序请放在 `tests/integration/`。共享的计时代码位于 `tests/tools/rcd_measure.py`。主机端工具请放在 `tools/`，软件包获取脚本请放在 `tools/packages/`。请优先扩展现有的运行器，而不是新增启动脚本。

使用 `./tests/integration/setup/setup-assets.ps1 -Set vision`、`-Set mnist` 或 `-Set imagenet` 准备测试输入。加上 `-Offline` 可以只检查已缓存的输入，不进行下载。ImageNet 检查使用准备好的 TensorFlow Docker 卷。
