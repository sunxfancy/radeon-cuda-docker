# Docker runtime for Linux and WSL2

[中文](README.cn.md)

For an extracted archive with `package.json`, follow the [package guide](../docs/packages.md)
or [中文指南](../docs/packages.cn.md). Online x86-64 packages fetch dependencies
during installation. The instructions below describe source checkouts.

## Native Linux (experimental)

Run the Bash entry point from a trusted checkout on an x86-64 host with
systemd, rootful Docker Engine using the standard socket and daemon.json,
`/usr/bin/runc`, jq and an AMD kernel driver. The wrapper grants read/write
access to /dev/kfd and all AMD render nodes. Use only with trusted workloads.
Native Linux has fixture coverage only. GPU testing was on Docker Desktop.

Supply an unpacked, trusted Linux bundle. The manual bundle path requires locally prepared files. Build the musl runtime as below and copy it as `runtime`. Prepare
`hook/` from the built hook directory and `rcd/` with ZLUDA under `zluda/`,
native ROCm under `opt/rocm-7.2.1/` and dependencies under `deps/`. Use
the Linux HSA runtime for KFD. Accelerated profiles additionally need
`blas/`, `dnn/`, `aot/lib/` and `rcd/noble/`. The check covers base files
only and does not prove GPU execution.

```bash
bash installer/install-radeon-cuda.sh --check --bundle /path/to/linux-bundle
sudo bash installer/install-radeon-cuda.sh --bundle /path/to/linux-bundle
docker info --format '{{json .Runtimes}}'
sudo bash installer/install-radeon-cuda.sh --uninstall
```

The default bundle is `.local/linux-bundle`. Registration stages files in
`/var/lib/docker/radeon-cuda/native`, backs up existing daemon configuration,
validates the new configuration and reloads Docker. Uninstall removes only
the registration. Previous bundles and configuration backups remain on disk.

## Docker Desktop on WSL2

`radeon-cuda` is an experimental Rust OCI wrapper tested on x86-64 with
Docker Desktop Engine 29.5.3, Linux containers and an R9700. It delegates
lifecycle commands to `/usr/bin/runc` and modifies the generated OCI spec
for create/run only. It has no Docker socket client or image inspection step.
It is opt-in and leaves the default runtime unchanged.

## Install on a prepared development machine

Use `./installer/install-radeon-cuda.ps1 -Check` to check the GPU, Docker Desktop,
local artifacts and volumes without changing configuration. From WSL2 use
`bash installer/install-radeon-cuda.sh -Check`. Omit `-Check` to deploy.
Both entry points use the Windows Docker Desktop engine. The script requires
the prepared assets below and does not download missing dependencies.

Use the [WSL2 setup](../docs/setup.md) and [native SDPA setup](../docs/native-sdpa.md)
including the PyTorch router. Use a trusted local checkout. This integration
requires the Docker Desktop WSL distro, the desktop-linux context, local
Docker volumes and the pinned 7.2.1 runtime. The installer expects
`rcd-wsl-721-zluda-ddfd719e-1223`, `rcd-python312-v1`, `rcd-blas-721` and
`rcd-dnn-721`. Preserve these volumes. Direct OCI mounts do not prevent
Docker volume pruning. The hooks and AOTriton library must already be built.
Only the runtime executable requires the Rust cross target.

From the repository root in PowerShell 7:

```powershell
rustup target add x86_64-unknown-linux-musl
$env:CARGO_TARGET_DIR="$PWD/.local/oci-target"
$env:CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER='rust-lld'
cargo build --locked --release --target x86_64-unknown-linux-musl --manifest-path runtime/Cargo.toml
./installer/install-radeon-cuda.ps1
docker info --format '{{json .DefaultRuntime}}'
docker run --rm --runtime=radeon-cuda nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/runtime
```

The install copies binaries into `/var/lib/docker/radeon-cuda` in Desktop's
Linux environment. It validates the active daemon config, reloads dockerd
with SIGHUP, verifies registration and merges the runtime path into
`~/.docker/daemon.json` after backing up the file. This relies on Docker
Desktop internals. Desktop can replace the runtime map at startup. The
[per-user logon task](../docs/packages.md#windows-restart-recovery) restores
the entry when the engine reconnects. Use `./installer/install-radeon-cuda.ps1 -Unregister`
to remove only the registration, leaving binaries and volumes in place.

## Run an existing PyTorch program

```powershell
docker run --rm --runtime=radeon-cuda --network none `
  -e RCD_PROFILE=torch26 -e PYTHONPATH=/llm/packages -e OMP_NUM_THREADS=4 `
  -v "${PWD}/.local/llm:/llm:ro" -v rcd-torch-cu124-cache:/rcdcache `
  -v "${PWD}/examples/qwen_generate.py:/app.py:ro" `
  pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime python /app.py
```

The example mounts the user's program, model, dependencies and trusted
translation cache. The runtime supplies the GPU and compatibility libraries.
An omitted cache uses a private tmpfs. Never share writable caches between
untrusted jobs. Host GPU access and dynamic translation are for trusted
workloads only. No Python startup adapter is installed.

The default base profile preserves argv and supplies CUDA libraries.
`RCD_PROFILE=torch26` opts into the pinned CUDA 12.4 PyTorch 2.6 ABI and
requires a direct Python command. The wrapper runs the selected Conda
interpreter through the staged glibc loader with native preloads, preserving
the script arguments. Shell entrypoints, arbitrary Python environments,
multi-stage process trees and other torch versions are outside this profile.
No image identity is inferred. Select the profile only for a matching image.

## Verify generation and training

```powershell
wsl -d Ubuntu -- bash tests/integration/pytorch/test-qwen-runtime.sh fp16
wsl -d Ubuntu -- bash tests/integration/pytorch/test-qwen-runtime.sh bf16
./tests/integration/pytorch/test-torch-sdpa.ps1 -CheckExisting -RuntimeLogs
```

The WSL script uses docker.exe through interop on the same Desktop daemon.
For each precision check two cached generations, cached/uncached agreement,
1024-token prefill and two full-model SGD updates. Expect 672 fused forward
and 48 backward launches. CUDA kernel translation can dominate cold starts.
