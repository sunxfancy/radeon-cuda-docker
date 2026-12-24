# GPU 集成测试

[English](README.md)

请在 PowerShell 7 中从仓库根目录运行以下命令。列出测试用例不需要 Docker 或 GPU。

```powershell
./tests/integration/test.ps1 -List
```

运行 GPU 测试前，请先完成[安装指南](../../docs/setup.cn.md)中的步骤。Windows 启动脚本使用 WSL2 和 Docker Desktop。请准备好所选套件需要的库、镜像和模型数据。

```powershell
# 将 TensorFlow GPU 算子与 CPU 结果对比，并检查 FP16 是否相等。
./tests/integration/test.ps1 -Suite tensorflow -Case ops

# 重新检查现有日志，不启动容器。
./tests/integration/test.ps1 -Suite tensorflow -Case ops -CheckExisting
```

运行器将日志写入 `.local/`。如果选定的用例失败或缺少预期的证据，运行器会报告失败。现有日志反映的是之前某次运行的结果。省略 `-Case` 可运行整个套件。套件选项见[贡献指南](../../CONTRIBUTING.cn.md)，测量结果见[硬件验证](../../docs/benchmarks.cn.md)。

| 位置 | 用途 |
| --- | --- |
| [test.ps1](test.ps1) | 选择套件、运行用例并检查日志 |
| [setup/](setup/setup-runtime.ps1) | 构建测试程序，准备依赖、资源和 Docker 卷 |
| [cuda/](cuda/probe.c) | CUDA Driver 和 Runtime 测试程序 |
| [pytorch/](pytorch/verify-torch.ps1) | PyTorch 模型、Qwen 和原生 Worker 验证 |
| [tensorflow/](tensorflow/tensorflow_ops.py) | TensorFlow 算子、模型和训练 |
| [onnxruntime/](onnxruntime/ort_probe.py) | ONNX 导出和 Provider 检查 |
| [tensorrt/](tensorrt/test-trt-build.ps1) | TensorRT 引擎构建、参考输出和推理 |
| [benchmarks/](benchmarks/bench-inference.ps1) | 基准测试启动脚本、性能分析和结果检查 |
| [../tools/](../tools/rcd_measure.py) | 共享测试工具 |

离线 Python 测试请放在 [../unit/](../unit/test_lift.py) 中，使用 `python -m unittest discover -v` 运行。Rust 测试和 golden 测试位于 [lift](../../lift/README.cn.md)。
