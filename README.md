<h1 align="center"><img src="docs/banner.svg" alt="radeon-cuda-docker" width="100%"></h1>

**Run CUDA Docker images on AMD GPUs without rebuilding the images.**

On a Radeon AI PRO R9700, we've run language model generation and training, generated images with Stable Diffusion, and classified images across several AI frameworks.

[中文](README.cn.md) · [Install](docs/packages.md) · [Quick start](#quick-start) · [CUDA vs. native ROCm](docs/rocm-performance.md) · [Contribute](#contribute)

The experimental [AMD Instinct build](docs/packages.md#cdna) supports offline compilation for CDNA 3 (gfx942) and CDNA 4 (gfx950). GPU execution remains unverified.

```bash
docker run --rm --runtime=radeon-cuda -e RCD_PROFILE=cudnn pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime python -c "import torch; print(torch.cuda.get_device_name(0))"
```

After installation, this command prints the GPU name from inside the stock PyTorch image. On our machine it returned `AMD Radeon AI PRO R9700 [ZLUDA]`.

## Application compatibility tests

These runs used **Windows, WSL2 and Docker Desktop**. The project is experimental. Results apply to the tested models and configurations. Some tests require extra mounts or specific launch options.

| Application | Models and frameworks | What ran |
| --- | --- | --- |
| Robotics simulation | [NVIDIA Isaac Sim 6.0.1 (official container)](tests/integration/isaac/README.md) | Verified Warp GPU compute and a 90-step GPU PhysX bounce on the R9700 (maximum position difference from CPU: 2 µm). Hydra Storm with HgiVulkan read back a 256×256 USD camera frame. |
| Speech recognition | [Whisper Base](tests/integration/pytorch/torch_ssui.py) · PyTorch 2.9.1 / Transformers | On the R9700 with `RCD_PROFILE=cudnn` and `RCD_EXPERIMENTAL_SM90=1`, the decoder used GPU gather for token embeddings. All nine output tokens matched CPU on the English speech sample. |
| Language generation and training | [Qwen2.5-0.5B-Instruct](docs/native-sdpa.md) · PyTorch and Transformers | Native `model.generate()`, single-token decoding with a KV cache, FP16/BF16 attention forward and backward, and short SGD runs |
| Text to image | [Stable Diffusion 1.5 / DreamShaper 8](docs/reference.md#cudnn-backend-graph-probes-and-stable-diffusion), [SDXL Base 1.0](tests/integration/pytorch/torch_sdxl.py) · Diffusers | Prompt encoding, UNet denoising and VAE decoding to an image |
| Image classification | ResNet18, MobileNetV2, SqueezeNet 1.1 · PyTorch 2.6 / torchvision | Pretrained inference with logits and top-1 predictions compared to CPU |
| Image classification | MobileNetV2, EfficientNetB0, ResNet50 · TensorFlow 2.18 / Keras | Compared all 1,000 class probabilities using a mounted TensorFlow environment |
| ONNX inference | ResNet18 · ONNX Runtime 1.21 | All 49 profiled node events used the CUDA Execution Provider with graph optimization and CPU fallback disabled |
| Inference engines | MNIST, ResNet18 · TensorRT 10.8 | Tested 10,000 MNIST images. Two engines ran ResNet18 with an intermediate buffer on the GPU |
| Digit recognition and reconstruction | PyTorch MLP, Keras MLP / CNN / autoencoder | Classification and reconstruction on the MNIST test set with CPU comparisons |
| Molecular dynamics | [OpenMM 8.6.1](tests/integration/science/README.md) | **Passed** with `ZLUDA_CC=8.0`. After 100 steps of a 64-particle harmonic chain, CUDA and Reference coordinates differed by at most 7.03e-6 nm |
| Molecular dynamics | [LAMMPS 22 Jul 2025](tests/integration/science/README.md) | **Passed** 20 steps with 864 atoms and `lj/cut/gpu` using CPU neighbor lists. Maximum difference from CPU in total energy per atom was 4e-7 LJ units across five samples |
| 2D CT reconstruction | [ASTRA Toolbox 2.6.0](tests/integration/science/README.md) | Passed with the default runtime configuration. Relative L2 differences from CPU were 1.22e-6 for FP_CUDA and 0.0215 for FBP_CUDA. Five SIRT_CUDA iterations also passed |
| 3D parallel-beam CT | [ASTRA Toolbox 2.6.0](tests/integration/science/ct3d.py) | FP3D_CUDA and SIRT3D_CUDA passed at 32³, 128³ and 256³. The 256³ phantom gave relative L2 error 0.1878 after 384 views and 20 iterations |
| 3D cone-beam CT | [ASTRA Toolbox 2.6.0](tests/integration/science/cone.py) | FP3D_CUDA and FDK_CUDA passed at 64³, 128³, 256³ and 512³. The 512³ phantom gave relative L2 error 0.0498 with 1,024 views and a 768×768 detector |
| Volume textures | [CUDA tex3D](tests/integration/science/tex3d.cu) | 18,432 point and trilinear samples across 1, 2 and 4 FP32 channels gave maximum absolute error 3.82e-6 against CPU |
| Linear algebra | PolyBench/GPU · ATAX, BICG, MVT, GEMM, 2MM, 3MM, SYRK, SYR2K, GESUMMV | All nine passed CPU comparisons |
| Convolution | PolyBench/GPU · 2DCONV, 3DCONV | 2D and 3D convolution passed CPU comparisons |
| Iterative solvers | PolyBench/GPU · JACOBI1D, JACOBI2D | Both Jacobi tests passed CPU comparisons |
| Computational electromagnetics | PolyBench/GPU · FDTD-2D | Passed the CPU comparison at the upstream 10.05% tolerance |
| Computational finance | CUDA Samples 12.8 · BlackScholes, binomialOptions | BlackScholes maximum absolute error was 1.14e-5. Binomial pricing had a CPU/GPU L1 error of 7.93e-7 |
| Signal processing | CUDA Samples 12.8 · fastWalshTransform | Fast Walsh convolution had an L2 error of 1.02e-7 against direct CPU convolution |
| Quasirandom generation | CUDA Samples 12.8 · quasirandomGenerator | The sequence and inverse normal transform both had L1 errors below 1e-6 |

All 18 [PolyBench/GPU and CUDA Samples tests](tests/integration/science/README.md) passed on the R9700 using ZLUDA and `compute_80` PTX compiled from source with CUDA 12.8.1. PolyBench used reduced inputs. These runs did not cover SASS-only binaries.

Source builds enable software texture sampling on the GPU by default. Set `RCD_SOFT_TEXTURE=0` to disable it. ASTRA used the process environment generated by the default OCI configuration with extra ROCm math mounts. See [reproduction steps and limits](tests/integration/science/README.md).

**Native Windows ROCm reference.** SSUI ran CosyVoice2-0.5B on the R9700 with PyTorch 2.9.1 and ROCm 7.2.1. The LLM, flow model and HiFT vocoder ran on GPU, with the ONNX speech tokenizer on CPU. Chinese text produced a 9.32-second, 24 kHz WAV in 26.57 seconds. Full synthesis in Docker remains unverified.

[Benchmarks and conditions](docs/benchmarks.md) · [Experiment log](docs/reference.md) · [Failed experiments and design decisions](docs/lessons.md)

## How it works

```mermaid
flowchart TD
    A[CUDA application in a Linux container] --> B[CUDA Driver and Runtime calls]
    B --> C[ZLUDA]
    B --> D[Optional module and library hooks]
    D --> E[Embedded PTX or supported SM80 or SM90 recovery]
    E --> C
    D --> F[MIOpen and rocBLAS]
    C --> G[ROCm]
    F --> G
    G --> H[AMD GPU]
```

1. **Start the container.** Docker calls the [Rust OCI runtime](runtime/src/main.rs). It exposes AMD GPU devices, mounts compatibility libraries read-only, sets the library search path and hands control to `runc`.
2. **Route CUDA calls.** [Native hooks](hook/README.md) intercept calls at the shared-library boundary and route them to ZLUDA, HIP or AMD math libraries. For example, supported cuDNN attention graphs run through AOTriton.
3. **Run GPU kernels.** The runtime prefers embedded PTX. When only supported SM80 or SM90 machine code is available, the [Rust translator](lift/README.md) attempts to recover PTX from SASS and caches the result. ZLUDA compiles the PTX for the AMD GPU.

CUDA API and instruction coverage is partial. Framework versions can also select different execution paths. See the [architecture diagrams and execution flow](docs/architecture.md).

## Quick start

[Install and register the runtime](docs/packages.md) first. We recommend x86-64 Windows with WSL2 and Docker Desktop. The installation guide covers native Linux requirements. Use only [trusted images and kernels](SECURITY.md).

**Start with the PTX example.** Run these commands from the repository root with Python 3.11+ on the host and `cc` in Linux or WSL Ubuntu. No model weights or CUDA Toolkit are required.

```bash
python examples/run.py ptx
python examples/run.py cubin
```

Both should print `PASS 256/256 [0,1,...,255]`. The first loads PTX directly. The second runs a SASS-only version of the same kernel. If only the second fails, start debugging the translation path.

**Then try a complete model.** In PowerShell 7, fetch the Qwen weights and dependencies and run the generation example.

```powershell
./tests/integration/setup/setup-qwen.ps1
python examples/run.py qwen
```

```text
The capital of France is Paris.
```

[Example walkthrough, download sizes and troubleshooting](examples/README.md)

## Contribute

| Goal | Start here |
| --- | --- |
| Fix a runtime error | [Locate the failing stage](docs/architecture.md#5-diagnose-by-stage) and add a minimal reproducer to the [GPU integration tests](tests/integration/README.md) |
| Add a CUDA function | Check the [CUDA API inventory](docs/reference.md#cuda-api-inventory) and [hook dispatch rules](hook/README.md#changing-dispatch). Test direct calls and `cuGetProcAddress` lookups |
| Support a SASS instruction | Start with the [translator tests](lift/README.md) and add an input with expected results |
| Improve cuDNN or Flash Attention | Compare the [SDPA traces](docs/native-sdpa.md) with the [graph matcher](hook/src/dnn/attention.cpp). Check numerical results and actual backend selection |

Without a GPU, start with `python -m unittest discover -v`. Read the [contribution guide](CONTRIBUTING.md) before submitting a change.

[MPL-2.0](LICENSE) · [Third-party notices](THIRD_PARTY.md) · [Governance](GOVERNANCE.md) · Independent project, unaffiliated with AMD, NVIDIA or Docker.
