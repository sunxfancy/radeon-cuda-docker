# 硬件验证

[CUDA 与原生 ROCm 性能对照](rocm-performance.cn.md) · [失败实验与设计取舍](lessons.cn.md) · [安装指南](setup.cn.md) · [测试程序详情](reference.cn.md) · [Qwen 测试方法](../tests/integration/pytorch/QBENCH.md) · [English](benchmarks.md)

以下是在 Radeon AI PRO R9700 上的本地观测结果，环境为 ZLUDA ddfd719e、ROCm 7.2.1，以及运行在 WSL2 下的 Linux 容器。各工作负载使用的执行路径不同。请将这些结果视为本机的复现目标，它们不能预测模型的一般准确率，也不能预测其他 GPU 上的性能。

## FP32 图像推理

每一行都使用同一张照片，先预热 5 次，再进行 20 次同步前向计算。主机时间包含输出回读，不包含输入上传、引擎构建、模型加载和 CPU 验证。每次输出都与 CPU 参考结果对比。所有分类器对该照片给出的结果都是 ImageNet 类别 258。

| 模型与路径 | P50（ms） | P95（ms） | 图像/秒 | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| PyTorch 2.6 ResNet18，复用句柄 | 2.78 | 3.13 | 371.42 | 1.05e-5 |
| TensorFlow 2.18 ResNet50 eager 模式，复用句柄 | 208.94 | 217.04 | 4.78 | 4.17e-7 |
| TensorFlow 2.18 ResNet50 图模式，复用句柄 | 45.66 | 48.15 | 21.77 | 4.77e-7 |
| TensorRT 10.8 ResNet18，两个引擎 | 3.14 | 3.98 | 297.88 | 1.14e-5 |

前三行使用异步启动，并关闭了 MIOpen 详细日志。不复用 MIOpen 句柄时，延迟中位数分别为 127.84、456.29 和 251.00 ms。Windows 原生 ROCm 搭配 PyTorch 2.9.1 时，ResNet18 的实测值为 3.29 ms。由于操作系统和框架不同，无法从这一对比中单独得出额外开销。

## 复现

完成 [PyTorch 安装](setup.cn.md#pytorch-resnet18)后，运行以下命令对比两种句柄模式，并单独执行一次双流正确性检查。

```powershell
./tests/integration/benchmarks/profile-resnet.ps1
```

加上 `-Matrix` 可以进一步区分启动阻塞和 MIOpen 诊断日志的影响。加上 `-NativePython` 并指定 Windows ROCm 版 Python 可执行文件，可以运行原生对比。只有在准备好 [TensorFlow 测试夹具](reference.cn.md#完整的-tensorflow-模型)并部署 TFRoot 卷之后，才能加上 `-TensorFlow`。

测试 TensorRT 时，请先准备 [Provider 测试夹具](reference.cn.md#在-radeon-ai-pro-r9700-上进行-wsl2-跨框架检查)，再运行

```powershell
./tests/integration/benchmarks/bench-inference.ps1 -Cases trt18
```

ResNet18 测试程序在全局平均池化之后拆分 ONNX 图。两个 TensorRT 引擎使用同一块 GPU 缓冲区和同一个流。额外的卷积输出用于避免不受支持的残差融合。单引擎构建仍会在分类器自动调优时失败。测试采用了实验性的 SM80 设置，在驱动报告 L2 为零时使用 4 MiB 的估计值，并排除了部分 tactic。另一项 MNIST 测试与 CPU 对比验证了全部 10,000 个样本，准确率为 96.23%。

## 如何解读运行结果

启动器将日志保存到 `.local/`。请查找 R9700 设备名，以及包含原始样本的 `BENCH` JSON 记录。运行脚本会检查模型、样本数量和预测结果是否符合预期。在根据时间差异得出结论之前，请先在自己的机器上采集基线。GitHub 托管的 CI 不会运行这些 GPU 检查。
