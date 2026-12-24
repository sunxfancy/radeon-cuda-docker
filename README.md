# radeon-cuda-docker

**Run selected CUDA workloads on an AMD GPU without rebuilding the Linux container image.**

[Failed experiments and design decisions](docs/lessons.md) · [Architecture and execution flow](docs/architecture.md) · [Setup](docs/setup.md) · [Benchmarks](docs/benchmarks.md) · [Technical reference](docs/reference.md) · [Contributing](CONTRIBUTING.md) · [中文](README.cn.md)

[Build packages for Linux and WSL2 (x86-64 and experimental ARM64)](docs/packages.md)

The launcher mounts ZLUDA and ROCm libraries at container startup. Optional hooks intercept CUDA calls and can recover PTX from a subset of SM80 machine code. Start with the two small GPU probes before downloading framework images or weights.

**Experimental.** The best-tested configuration is a Radeon AI PRO R9700 under Windows, WSL2 and Docker Desktop. The optional [Rust OCI runtime](runtime/README.md) supports `docker run --runtime=radeon-cuda` on a prepared Desktop installation. CUDA coverage is partial. Use trusted images and kernels only. Read the [security notes](SECURITY.md) before enabling binary translation.

[Linux and Docker Desktop installation](runtime/README.md) · [PowerShell installer](installer/install-radeon-cuda.ps1) · [Linux / WSL2 installer](installer/install-radeon-cuda.sh)

## Install from GitHub Releases (x86-64)

Review the downloaded script before running it. Each script pins its package checksum. Installation needs internet access for dependencies. ARM64 requires an external kit.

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

## First run

Already registered the runtime? [Run PTX, CUBIN and Qwen examples](examples/README.md).

For Docker runtime installation, follow the [package guide](docs/packages.md). The steps below build and run probes from a source checkout. They do not register the runtime.

Run these commands from the repository root in PowerShell 7. You need Linux containers, a WSL2 distribution named `Ubuntu` with GCC, CMake, Clang and the [listed libraries](docs/setup.md), Windows Python 3.11+ and `curl.exe`.

```powershell
./tests/integration/setup/setup-runtime.ps1
```

On first use the script verifies the pinned runtime downloads, builds the probes and stages a Docker volume. On subsequent runs it reuses the volume. Both paths run a CUDA memory test and a kernel that writes 256 thread IDs.

```text
cudart memory PASS
devices=1 GPU=AMD Radeon AI PRO R9700 [ZLUDA]
PASS 256/256 [0,1,...,255]
```

To run the PTX probe again with the same image, use

```powershell
./tests/integration/run.ps1 nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/probe /rcd/store_tid.ptx
```

Ready for a model? Follow the [ResNet18 walkthrough](docs/setup.md#pytorch-resnet18). On native Linux, use the [separate Python launcher](docs/setup.md#native-linux) with a local provider.

## What has run on hardware?

| Workload | Evidence | Boundary |
| --- | --- | --- |
| CUDA Driver and Runtime | Memory round trip and 256 correct outputs | WSL2 with `/dev/dxg` |
| PyTorch 2.6 | ResNet18 logits and two-stream test | Pinned CUDA 12.4 image and hooks |
| TensorFlow 2.18 | MobileNetV2 and ResNet50 probabilities | Extracted runtime mounted into a carrier image |
| ONNX Runtime 1.21 | ResNet18 with 49 CUDA provider events | Graph optimizations off |
| TensorRT 10.8 | MNIST and complete ResNet18 | ResNet18 uses two engines sharing a GPU buffer |
| Qwen2.5 0.5B | Greedy generation, prefill and SGD in FP16 and BF16 | [Native cuDNN SDPA](docs/native-sdpa.md) with experimental PyTorch 2.9.1 CUDA 13 default dispatch and cached decode, or optional 2.6 C++ routing |

These results cover specific inputs and builds. [Measurements and limitations](docs/benchmarks.md) include the CPU comparisons and known failures.

## How it works

```mermaid
flowchart TD
    A[CUDA application in a Linux container] --> B[CUDA Driver and Runtime calls]
    B --> C[ZLUDA]
    B --> D[Optional module and library hooks]
    D --> E[Embedded PTX or supported SM80 recovery]
    E --> C
    D --> F[MIOpen and rocBLAS]
    C --> G[ROCm]
    F --> G
    G --> H[AMD GPU]
```

For a SASS-only input, the translator checks the recovered entry points and runs `ptxas`. Assembly success alone does not establish numerical correctness. Unsupported instructions can stop a load. See [recovery and ABI notes](docs/reference.md#offline-sass-only-recovery).

## Develop without a GPU

```shell
python -m unittest discover -v
python lift/tools/rcd.py --help
cargo test --locked --manifest-path lift/Cargo.toml
```

The [CI workflow](.github/workflows/ci.yml) runs host tests and Linux build checks. [GPU integration tests](tests/integration/README.md) run separately on a prepared machine. [Contributing](CONTRIBUTING.md) explains the split.

## License and governance

Original project files are licensed under [MPL-2.0](LICENSE). Keep the [third-party notices](THIRD_PARTY.md) with their respective components. The [maintainer](GOVERNANCE.md) controls official releases. This independent project is unaffiliated with AMD, NVIDIA or Docker.
