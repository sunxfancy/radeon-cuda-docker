<h1 align="center"><img src="docs/banner.svg" alt="radeon-cuda-docker" width="100%"></h1>

**Run CUDA Docker images on AMD GPUs without rebuilding the images.**

On a Radeon AI PRO R9700, we've run language model generation and training, generated images with Stable Diffusion, and classified images across several AI frameworks.

[中文](README.cn.md) · [Install](docs/packages.md) · [Quick start](#quick-start) · [CUDA vs. native ROCm](docs/rocm-performance.md) · [Contribute](#contribute)

The experimental [AMD Instinct build](docs/packages.md#cdna) supports offline compilation for CDNA 3 (gfx942) and CDNA 4 (gfx950). GPU execution remains unverified.

```bash
docker run --rm --runtime=radeon-cuda -e RCD_PROFILE=cudnn pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime python -c "import torch; print(torch.cuda.get_device_name(0))"
```

After installation, this command prints the GPU name from inside the stock PyTorch image. On our machine it returned `AMD Radeon AI PRO R9700 [ZLUDA]`.

## Applications tested end to end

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
