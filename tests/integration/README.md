# GPU integration tests

[中文](README.cn.md)

Run these commands from the repository root in PowerShell 7. Listing cases
does not require Docker or a GPU.

```powershell
./tests/integration/test.ps1 -List
```

For GPU runs, follow the [setup guide](../../docs/setup.md) first.
The Windows launchers use WSL2 and Docker Desktop. Prepare the libraries,
images and model data required by the selected suite.

```powershell
# Compare TensorFlow GPU operators with CPU results and check FP16 equality.
./tests/integration/test.ps1 -Suite tensorflow -Case ops

# Recheck the existing log without launching a container.
./tests/integration/test.ps1 -Suite tensorflow -Case ops -CheckExisting
```

The runner writes logs under `.local/` and fails if a selected case fails
or lacks the expected evidence. Existing logs describe an earlier run.
Omit `-Case` to run a whole suite. See [contributing](../../CONTRIBUTING.md)
for suite options and [benchmarks](../../docs/benchmarks.md) for measurements.

| Location | Purpose |
| --- | --- |
| [test.ps1](test.ps1) | Select suites, run cases and check their logs |
| [setup/](setup/setup-runtime.ps1) | Build probes and prepare dependencies, assets and Docker volumes |
| [cuda/](cuda/probe.c) | CUDA driver and runtime probes |
| [pytorch/](pytorch/verify-torch.ps1) | PyTorch models, Qwen and native worker verification |
| [tensorflow/](tensorflow/tensorflow_ops.py) | TensorFlow operators, models and training |
| [onnxruntime/](onnxruntime/ort_probe.py) | ONNX export and provider checks |
| [tensorrt/](tensorrt/test-trt-build.ps1) | TensorRT engine builds, reference outputs and inference |
| [benchmarks/](benchmarks/bench-inference.ps1) | Benchmark launchers, profiling and result checks |
| [../tools/](../tools/rcd_measure.py) | Shared test utilities |

Keep offline Python tests in [../unit/](../unit/test_lift.py). Run them with
`python -m unittest discover -v`. Rust and golden tests live in
[lift](../../lift/README.md).
