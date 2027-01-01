# Build and install Docker runtime packages

[Architecture and execution flow](architecture.md) · [Docker mounts and verification](docker-mounts.md) · [中文](packages.cn.md)

For a smaller install, use [on-demand components](components.md) with `-OnDemand` on Windows or `--on-demand` on Linux. This requires a build with the new installers and core ZIPs. Releases without a full ZIP default to the component installer.

Choose by Docker host and Linux CPU architecture. Check `uname -m` on Linux or `wsl -d docker-desktop -e uname -m` in PowerShell. Windows packages contain Linux binaries for WSL2.

| ZIP | Platforms | Dependencies |
| --- | --- | --- |
| `radeon-cuda-docker-<version>-x86_64.zip` | Linux and Windows WSL2 | Bundled archives or local directory |

The x86-64 ZIP serves both platforms. Published v0.1.0 retains its four platform archives and older scripts. The following options apply to the new scripts and their matching ZIPs.

- Check a local ZIP with `./install-radeon-cuda.ps1 -PackagePath ./package.zip -Check` or `bash install-radeon-cuda.sh --package-path ./package.zip --check`. The release scripts pin the version and digest. For manual extraction, run the scripts in the extracted installer directory.
- Use `-DepsDir /opt/rcd-deps` or `--deps-dir /opt/rcd-deps` for a prepared tree as shown below. Windows expects an absolute path inside WSL Ubuntu. Without this option the installer checks for an adjacent deps/ tree before using bundled x86-64 archives.

<a id="cdna"></a>
## Experimental AMD Instinct build

Build one x86-64 Linux driver for CDNA 3 (MI300X and MI325X, gfx942) and CDNA 4 (MI350X and MI355X, gfx950). Use a Linux filesystem checkout with LF line endings. In addition to the regular prerequisites, install Git LFS, Linux Rust with the musl target, CMake, Ninja, libclang, ROCm 7 HIP development files, device libraries and LLVM tools supporting both targets. Install development link libraries for ROCm math, MIOpen and SMI. Allow space for the initial build of the pinned LLVM and HiGHS sources. Nonstandard installations can set ROCM_PATH, LLVM_BIN, OCML_BC and LIBRARY_PATH.

```bash
git -c core.autocrlf=false submodule update --init --recursive vendor/ZLUDA
git -C vendor/ZLUDA lfs pull
bash tools/build.sh --release --test --package --cdna-mfma
python3 tools/verify_packages.py
```

Use --cdna for Wave64 compatibility alone. --cdna-mfma adds experimental FP16, BF16, signed INT8 and FP8 matrix instructions. The PowerShell equivalents are -Cdna and -CdnaMfma on Linux or WSL. Both require Linux Cargo. Offline builds require populated submodules, LFS files, Cargo caches and dependency archives.

Full ZIP names end in -cdna.zip or -cdna-mfma.zip. Extract the ZIP and run bash installer/install-radeon-cuda.sh --check in its root. The installer applies the verified libnvcuda.so after unpacking dependencies. Full packages include AOTriton images for both Instinct targets. With --deps-dir supply matching images separately. Local core components prepared from the same payload also use the new driver. Standard builds still use the locked prebuilt driver. Use the experimental ZIP for Instinct.

--test also runs offline compilation checks. Two known diagnostics remain for extern_func and func_ptr. See the [ZLUDA hardware tests](https://github.com/sunxfancy/ZLUDA/blob/83dc7b3850101b39eb9f6d5e751d73eb0ba33169/tests/cdna/README.md). Application correctness, performance on Instinct and WSL hardware support remain unverified.

## Install from GitHub Releases (x86-64)

Review the downloaded script before running it. Each script pins its package checksum. The release script downloads and joins package parts when necessary. A local complete ZIP supports offline installation.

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

## Install an existing archive

Verify the file against a trusted SHA256SUMS before extraction. Run `sha256sum -c SHA256SUMS --ignore-missing` in the download directory or compare `Get-FileHash -Algorithm SHA256 <archive>` in PowerShell. Confirm the selected archive passed. Extract it and enter the directory containing `package.json`. Running the same installer in a source checkout selects the development workflow.

For x86-64 use Ubuntu 24.04 (native or WSL2) with Python 3.12+, dpkg, curl, libdrm-amdgpu1, libelf1t64, libnuma1 and libzstd1. Allow several GB for downloads and staging. The package includes pinned ZLUDA, AMD libraries and NVIDIA tools. Installation verifies their checksums locally. The optional legacy torch-router is excluded.

### Windows and Docker Desktop

Use a local Windows drive, PowerShell 7, an Ubuntu WSL2 distribution named `Ubuntu`, working `/dev/dxg`, Linux containers and the local `desktop-linux` context. Leave `DOCKER_HOST` unset. The installer updates the live engine and the user's Docker daemon configuration.

```powershell
./installer/install-radeon-cuda.ps1 -Check
./installer/install-radeon-cuda.ps1
```

### Native Linux

Requires local rootful Docker Engine under systemd, jq, /usr/bin/runc, /dev/kfd and an AMD render node. Installation updates /etc/docker/daemon.json and reloads Docker. Only use trusted workloads.

```bash
bash installer/install-radeon-cuda.sh --check
sudo bash installer/install-radeon-cuda.sh
```

## Windows restart recovery

Docker Desktop can drop custom runtimes when it rebuilds its engine config.
The Windows installer starts a limited, interactive Task Scheduler task named
`Radeon CUDA Desktop - <user SID>` and starts it again at user logon. It runs
Windows PowerShell and Docker CLI from your account. Its scripts live in
`%LOCALAPPDATA%\radeon-cuda`, independent of the package directory.

The task waits for local Desktop engine disconnects via `docker events` and
rechecks at least once per minute while connected. Allow a few seconds after
startup before launching GPU jobs. Recovery requires the expected entry in
`~/.docker/daemon.json` and the installed executable. It leaves other runtime
names and the default runtime alone. Check Task Scheduler and
`%LOCALAPPDATA%\radeon-cuda\last-error.txt` if recovery fails.

To add or repair this task with binaries already installed, run
`./installer/install-radeon-cuda.ps1 -RepairRegistration` from a checkout or
extracted package in PowerShell 7. Use a full install if the executable is
missing. `-Unregister` removes the task and helper files too. An outstanding
Docker event subscription expires within 60 seconds.

## Verify and unregister

Bundled archives are under `cache/` in the extracted package. The installer deploys the unpacked libraries under `/var/lib/docker/radeon-cuda/native/` as seen by the Docker engine. The runtime mounts them read-only at container startup. To inspect the mounts from inside a container and run the GPU kernel tests, follow the [mount table and hardware verification steps](docker-mounts.md).

Check that the output includes `radeon-cuda`. The following offline smoke test uses a local PyTorch 2.9.1 CUDA 13 image. Its cudnn profile starts Python with the bundled runtime loader. The expected tensor sum is 6.

```sh
docker info --format '{{json .Runtimes}}'
docker run --rm --pull=never --network none --runtime=radeon-cuda -e RCD_PROFILE=cudnn pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime python -c "import torch; x=torch.arange(4,device='cuda'); total=x.sum().item(); print(torch.cuda.get_device_name(0), total); assert total == 6"
```

To remove registration, run `./installer/install-radeon-cuda.ps1 -Unregister` on Windows or `sudo bash installer/install-radeon-cuda.sh --uninstall` on Linux. Staged files and caches may remain.

## Build from a source checkout

On Ubuntu 24.04 x86-64, install stable Rust via rustup. Install the x86_64 musl target where Cargo runs. WSL falls back to cargo.exe when Linux Cargo is absent.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake clang python3 curl dpkg
rustup target add x86_64-unknown-linux-musl
bash tools/build.sh --arch x86_64 --package --test
python3 tools/verify_packages.py
```

PowerShell 7 build command after setup

```powershell
./tools/build.ps1 -Arch x86_64 -Package -Test
```

Packages are written to `dist/`. SHA256SUMS covers the last invocation only. The verifier expects the standard x86_64 ZIP.

Manual runs of the Release workflow build and verify packages by default. Select `keep_packages` to download them for review. Pushing a `v*` tag automatically uploads verified packages. Only a pushed `vX.Y.Z` tag matching `runtime/Cargo.toml` publishes a GitHub Release. Actions retains both review and staging artifacts for 2 days. This limit does not apply to Release assets.

| Bash option | PowerShell | Effect |
| --- | --- | --- |
| `--offline` | `-Offline` | Use populated Cargo and build/pack-cache caches during the build. |
| `--bundle-deps --arch x86_64` | `-BundleDeps -Arch x86_64` | Include pinned vendor archives for private offline installation. System packages are still required. |
| `--clean` | `-Clean` | Delete build/rcd while retaining the download cache. |

The full offline installation has not been validated. Review vendor terms before redistributing dependencies.

## Local dependency tree


```text
deps/
├── rcd/
│   ├── zluda/
│   ├── opt/rocm-7.2.1/
│   ├── deps/
│   └── noble/                 # ld-linux-x86-64.so.2 + glibc
├── blas/opt/rocm-7.2.1/
├── dnn/opt/rocm-7.2.1/
├── aot/lib/                   # AOTriton 0.15 + GPU images
└── hook/bin/                  # ptxas, nvdisasm, cuobjdump
```

## Publishing component images

1. Review redistribution terms and notices for the exact artifacts, including NVIDIA tools, ZLUDA, ROCm and system libraries. After clearance, set the repository Actions variable RCD_PUBLISH_COMPONENTS to true. The default preserves legacy packaging. Manual Release runs still build local packages without pushing images.
2. Update runtime/Cargo.toml and the relevant locks. A matching vX.Y.Z tag publishes to ghcr.io/OWNER/REPO/components using GITHUB_TOKEN with packages:write. If the first package is private, anonymous verification blocks release. Confirm the intended audience, make the package Public in GHCR and rerun the failed job. Retain image versions referenced by historical manifests.
3. Tags identify normalized Core and Hook contents. ZLUDA and CUDA tools use separate layers within their respective images. Optional groups use the ROCm version, locked records and a hash of the layer assembly logic. A tag hit skips the corresponding optional downloads. Each AMD deb contributes a layer. The published manifest.json pins digests, dependencies and fallback archives. Asset verification and a Linux launcher installation precede GitHub Release creation.
4. Registry mode skips the full ZIP by default. Set RCD_FULL_PACKAGE to true to publish both. Full packages support the registered OCI runtime. Registry packages use the [on-demand launcher](components.md).
