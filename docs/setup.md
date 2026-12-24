# Setup

[Architecture and execution flow](architecture.md) · [Overview](../README.md) · [Troubleshooting](#troubleshooting) · [Experiments](reference.md) · [中文](setup.cn.md)

For Docker runtime installation, follow the [package guide](packages.md). The steps below build and run probes from a source checkout. They do not register the runtime.

## WSL2 prerequisites

Use Windows with an AMD driver that exposes `/dev/dxg` to WSL2, Docker Desktop in Linux container mode and an x86-64 WSL2 distribution named `Ubuntu`. The scripts assume a local Docker daemon and a checkout on a drive shared with WSL. Run Windows commands in PowerShell 7 at the repository root.

```powershell
wsl -l -v
wsl -d Ubuntu -- test -c /dev/dxg
docker info --format '{{.OSType}}'
python --version
curl.exe --version
```

Expect WSL version 2, a successful device check, `linux` and Python 3.11 or later. Install the build dependencies inside the Ubuntu distribution if missing.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake clang python3 binutils libdrm2 libdrm-amdgpu1 libelf1 libnuma1
```

On Ubuntu releases with time64 package names, use `libelf1t64` for `libelf1`. The probe builder copies the four shared libraries from `/usr/lib/x86_64-linux-gnu`. The first-run test used Ubuntu 26.04 on WSL and a CUDA Ubuntu 24.04 base container.

## Stage and test

```powershell
./tests/integration/setup/setup-runtime.ps1
```

The script pulls `nvidia/cuda:12.8.1-base-ubuntu24.04` if absent. It downloads seven archives listed in [runtime.lock.json](../tools/packages/runtime.lock.json), verifies their exact sizes and SHA-256 hashes, then unpacks them without running package installation scripts. The base image is selected by tag. WSL libraries come from your installation. Only the seven archives are locked by this manifest.

The default volume is `rcd-wsl-721-zluda-ddfd719e-1223`. Existing volumes are tested without being overwritten. Setup uses the network. The test containers run with networking disabled. An alternate volume isolates experiments.

```powershell
python tools/packages/fetch_runtime.py
./tests/integration/setup/setup-runtime.ps1 -Offline -Volume rcd-sandbox
./tests/integration/run.ps1 -Volume rcd-sandbox nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/runtime
```

Offline staging requires the cached packages under `.local/runtime-721` and the base image. Framework scripts expect the default volume. Custom volume names apply to the basic launcher.

For a GPU-free build of the native libraries, follow the [Hook build guide](../hook/README.md). The WSL setup scripts use the same CMake targets.

## PyTorch ResNet18

Start with a passing default runtime. Allow several GB for images, packages, named volumes and first-use compilation. Install Rust 1.89+ with Cargo in WSL Ubuntu or pass a prebuilt Linux x86-64 worker to `setup-hook.ps1 -RustLift PATH`. Setup uses Windows pip for CUDA headers and tools. The running Hook does not mount Python. PyTorch still uses its image's interpreter.

```powershell
docker pull pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
./tests/integration/setup/setup-hook.ps1
./tests/integration/setup/setup-blas.ps1
./tests/integration/setup/setup-dnn.ps1
./tests/integration/setup/setup-assets.ps1 -Set vision
./tests/integration/benchmarks/bench-inference.ps1 -Cases pt
```

Inspect `.local/bench-pt.log` for the GPU name, CPU and GPU class 258 and a `BENCH` record with 20 timing samples. The first run may spend minutes compiling individual kernels. The benchmark checks the complete logits. For a deeper comparison use [profiling](benchmarks.md).

## Native Linux

For systemd Docker Engine, use the [Linux tarball](packages.md). The following CLI works independently of runtime registration.

The separate Python CLI requires a local Docker daemon, `/dev/kfd`, `/dev/dri` and ABI-compatible host libraries. Supply your own directory with `libcuda.so.1`. This path is less tested than WSL2. Replace `IMAGE` with a locally pulled image.

```bash
python lift/tools/rcd.py run --dry-run --libs /opt/zluda --rocm /opt/rocm IMAGE
python lift/tools/rcd.py run --libs /opt/zluda --rocm /opt/rocm IMAGE python train.py
```

The dry run inspects the local image and prints the Docker argument list. The Linux path exposes all render devices. Use trusted workloads.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing device | Check WSL2, the Windows driver and the Docker Linux engine before installing more packages. |
| HTTP or checksum error | Check the named URL in the lock file. Proxies must support HTTP ranges. Keep the checksum check enabled. |
| Incomplete volume | Inspect it with `docker volume inspect`. Stage with a fresh `-Volume` name before changing the original. |
| Missing library or symbol | Compare the image ID and provider revision with the pinned setup. Record the first failing symbol. |
| SASS translation fails | Run `python lift/tools/rcd.py inspect BINARY` with `cuobjdump` on PATH. Report the architecture and first unsupported instruction. |

Downloads, weights and logs stay under `.local/` or in Docker volumes. Uninstalling a checkout does not remove those volumes. Never prune all Docker volumes to reset one test.
