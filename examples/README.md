# Run the examples

[中文](README.cn.md) · [Install the runtime](../docs/packages.md) · [Architecture](../docs/architecture.md)

Start with the two tiny kernels. They need no weights, host PyTorch or CUDA Toolkit. Use a **source checkout** for these examples and install the runtime separately. Run all commands from the repository root, one directory above this README.

Tested on an x86-64 R9700 host with Windows PowerShell 7, Docker Desktop Linux containers and WSL2 Ubuntu. Use Python 3.11+ and the Docker CLI. The probes use Linux `cc` (install `build-essential` in Ubuntu). On Windows the runner calls `wsl.exe -d Ubuntu`; keep the checkout on a shared Windows drive. Native Linux uses local `cc` and may require `python3` in place of `python`. ARM64 is outside this walkthrough.

## 1. Check registration and run PTX

```sh
docker info --format '{{json .Runtimes}}'
docker pull nvidia/cuda:12.8.1-base-ubuntu24.04
python examples/run.py ptx
```

Look for `radeon-cuda` in the first command. If missing, stop and follow the installation guide above. The runner compiles [probe.c](../tests/integration/cuda/probe.c) into a temporary Linux executable. It mounts that file and this directory read-only, then starts the unmodified CUDA image with `--runtime=radeon-cuda`. The probe loads [store_tid.ptx](store_tid.ptx), launches one block of 256 threads and checks every returned integer against the thread index.

```text
devices=1 GPU=AMD Radeon AI PRO R9700 [ZLUDA]
PASS 256/256 [0,1,...,255]
```

The device name may differ. The PASS line is the correctness check.

## 2. Repeat with a SASS-only CUBIN

```sh
python examples/run.py cubin
```

The same probe now opens [store_tid.cubin](store_tid.cubin), an SM80 binary with no embedded PTX. The hook requests PTX recovery and ZLUDA loads the result. Expect the same 256 checks to pass. A cold run can print `[rcd] miss` and `Assembly passed` before PASS. The two small examples use temporary caches. [store_tid.sass](store_tid.sass) is a readable disassembly for inspection, not an executable input.

## 3. Generate text with Qwen2.5-0.5B-Instruct

The following setup downloads about 1 GB of model files plus Python wheels. Reserve about 2 GB for model assembly and additional space for the PyTorch image. Use PowerShell 7 with pip and curl. On Linux with pwsh, invoke the setup script via `pwsh -File`.

```powershell
./tests/integration/setup/setup-qwen.ps1
docker pull pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime
python examples/run.py qwen
```

[qwen_generate.py](qwen_generate.py) runs inside the container. It loads the read-only model from `/llm`, uses FP16 and calls Transformers `model.generate()` with a KV cache and a limit of 128 new tokens. To reuse an existing model directory, run `python examples/run.py qwen --model PATH`. It must include config.json, tokenizer.json, model.safetensors and packages/ with the matching Linux Python 3.11 dependencies. Example output:

```text
The capital of France is Paris.
```

Generation stops at the model’s end token or the 128-token limit. [run.py](run.py) selects the experimental `cudnn` profile with SM90 reporting for this specific build. Look for `[sdpa] AOTriton forward` with S=1 during cached decode. The first run can spend time translating kernels. The private Docker volume `rcd-examples-qwen` persists PTX across runs. Only reuse it with trusted workloads. Container networking is disabled during all three examples.

## If a command fails

- **cc missing** — install build-essential inside Ubuntu. The compiler runs outside the image.
- **PTX passes, CUBIN fails** — inspect the first worker error and the installed `/hook/bin` tools. An assembly message alone does not verify execution.
- **Missing /llm or transformers** — use the setup script above. The weight downloader alone does not install Python dependencies.
- **Text appears without AOTriton logs** — check the exact image tag and [SDPA dispatch notes](../docs/native-sdpa.md) before claiming Flash Attention ran.
