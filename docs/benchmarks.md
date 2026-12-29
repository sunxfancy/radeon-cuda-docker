# Hardware validation

[CUDA vs. native ROCm](rocm-performance.md) · [Failed experiments and design decisions](lessons.md) · [Setup](setup.md) · [Probe details](reference.md) · [Qwen methodology](../tests/integration/pytorch/QBENCH.md) · [中文](benchmarks.cn.md)

These are local observations on a Radeon AI PRO R9700 with ZLUDA ddfd719e, ROCm 7.2.1 and Linux containers under WSL2. The workloads use different execution paths. Treat the results as reproduction targets on this machine. They do not predict general model accuracy or performance on another GPU.

## FP32 image inference

Each row uses one photo, 5 warmups and 20 synchronized forwards. Host time includes output readback. Input upload, engine construction, model loading and CPU verification are outside the timer. Each output is compared to a CPU reference. All classifiers returned ImageNet class 258 for the photo.

| Model and path | P50 ms | P95 ms | Images/s | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| PyTorch 2.6 ResNet18 with handle reuse | 2.78 | 3.13 | 371.42 | 1.05e-5 |
| TensorFlow 2.18 ResNet50 eager with reuse | 208.94 | 217.04 | 4.78 | 4.17e-7 |
| TensorFlow 2.18 ResNet50 graph with reuse | 45.66 | 48.15 | 21.77 | 4.77e-7 |
| TensorRT 10.8 ResNet18, two engines | 3.14 | 3.98 | 297.88 | 1.14e-5 |

The first three rows use asynchronous launch with verbose MIOpen logging disabled. Median latency without MIOpen handle reuse was 127.84, 456.29 and 251.00 ms respectively. Windows native ROCm with PyTorch 2.9.1 measured 3.29 ms for ResNet18. OS and framework differences prevent isolating overhead from that comparison.

## Reproduce

After the [PyTorch setup](setup.md#pytorch-resnet18), compare both handle modes and run a separate two-stream correctness check.

```powershell
./tests/integration/benchmarks/profile-resnet.ps1
```

Use `-Matrix` to also isolate launch blocking and MIOpen diagnostics. Add `-NativePython` with a Windows ROCm Python executable to run the native comparison. Add `-TensorFlow` only after preparing the [TensorFlow fixtures](reference.md#full-tensorflow-models) and the staged TFRoot volume.

For TensorRT, prepare the [provider fixtures](reference.md#wsl2-cross-framework-checks-on-radeon-ai-pro-r9700) and run

```powershell
./tests/integration/benchmarks/bench-inference.ps1 -Cases trt18
```

The ResNet18 probe splits the ONNX graph after global average pooling. Both TensorRT engines use the same GPU buffer and stream. Additional convolution outputs prevent unsupported residual fusions. A single-engine build still fails classifier autotuning. Experimental SM80 settings, a 4 MiB L2 estimate when the driver reports zero, and tactic exclusions apply. The separate MNIST test verified all 10,000 samples against CPU with 96.23% accuracy.

## How to read a run

The launcher saves logs to `.local/`. Look for the R9700 device name and a `BENCH` JSON record containing raw samples. The runner checks the expected model, sample count and prediction. Collect a baseline on your machine before drawing conclusions from a timing difference. GitHub-hosted CI does not run these GPU checks.
