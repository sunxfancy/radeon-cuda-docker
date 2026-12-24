# Build and install Docker runtime packages

[Architecture and execution flow](architecture.md) · [Docker mounts and verification](docker-mounts.md) · [中文](packages.cn.md)

Choose by Docker host and Linux CPU architecture. Check `uname -m` on Linux or `wsl -d docker-desktop -e uname -m` in PowerShell. Windows packages contain Linux binaries for WSL2.

| ZIP | Platforms | Dependencies |
| --- | --- | --- |
| `radeon-cuda-docker-<version>-x86_64.zip` | Linux and Windows WSL2 | Bundled archives or local directory |
| `radeon-cuda-docker-<version>-arm64.zip` | Linux and Windows WSL2 | Experimental, includes ARM64 dependencies |

Both platforms use the same ZIP for a given CPU. Published v0.1.0 retains its four platform archives and older scripts. The following options apply to the new scripts and their matching ZIPs.

- Check a local ZIP with `./install-radeon-cuda.ps1 -PackagePath ./package.zip -Check` or `bash install-radeon-cuda.sh --package-path ./package.zip --check`. The release scripts pin the version and digest. For manual extraction, run the scripts in the extracted installer directory.
- Use `-DepsDir /opt/rcd-deps` or `--deps-dir /opt/rcd-deps` for a prepared tree as shown below. Windows expects an absolute path inside WSL Ubuntu. Without this option the installer checks for an adjacent deps/ tree before using bundled x86-64 archives.

## Install from GitHub Releases (x86-64)

Review the downloaded script before running it. Each script pins its package checksum. The release script downloads and joins package parts when necessary. A local complete ZIP supports offline installation. Both packages include their dependencies.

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

Check that the output includes `radeon-cuda`. Then test a trusted, locally available CUDA PyTorch image with a matching CPU architecture. Replace IMAGE with its tag. The expected tensor sum is 6.

```sh
docker info --format '{{json .Runtimes}}'
docker run --rm --runtime=radeon-cuda IMAGE python -c "import torch; print(torch.arange(4, device='cuda').sum().item())"
```

To remove registration, run `./installer/install-radeon-cuda.ps1 -Unregister` on Windows or `sudo bash installer/install-radeon-cuda.sh --uninstall` on Linux. Staged files and caches may remain.

## Build from a source checkout

On Ubuntu 24.04 x86-64, install stable Rust via rustup. Install both targets where Cargo runs. WSL falls back to cargo.exe when Linux Cargo is absent.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake clang python3 curl dpkg g++-aarch64-linux-gnu
rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl
bash tools/build.sh --arch all --package --test
python3 tools/verify_packages.py
```

PowerShell 7 build command after setup

```powershell
./tools/build.ps1 -Arch all -Package -Test
```

Packages are written to `dist/`. SHA256SUMS covers the last invocation only. The verifier expects both standard ZIPs. The GitHub workflow runs manually or on a `v*` tag and uploads review artifacts. Only a pushed vX.Y.Z tag matching runtime/Cargo.toml publishes a release after verification.

| Bash option | PowerShell | Effect |
| --- | --- | --- |
| `--arch arm64` | `-Arch arm64` | Build one CPU for Linux and WSL2. Also accepts x86_64. |
| `--offline` | `-Offline` | Use populated Cargo and build/pack-cache caches during the build. |
| `--bundle-deps --arch x86_64` | `-BundleDeps -Arch x86_64` | Include pinned vendor archives for private offline installation. System packages are still required. |
| `--clean` | `-Clean` | Delete build/rcd while retaining the download cache. |

The full offline installation has not been validated. Review vendor terms before redistributing dependencies.

## Local dependencies and experimental ARM64

Supply the ARM64 dependency tree at build time as `build/pack-cache/arm64-deps.tar.gz`, or set `RCD_ARM64_DEPS_ARCHIVE` to its path. Put the directories below at the archive root. For release builds configure the repository variables `RCD_ARM64_DEPS_URL` and `RCD_ARM64_DEPS_SHA256` with the HTTPS URL and checksum. The installer reads the bundled archive. Preserve symbolic links and executable permissions. The pinned x86-64 archives cannot supply these files. The installer checks selected ELF files in `installer/prepare.py` before staging.

```text
deps/
├── rcd/
│   ├── zluda/
│   ├── opt/rocm-7.2.1/
│   ├── deps/
│   └── noble/                 # ld-linux-aarch64.so.1 or ld-linux-x86-64.so.2 + glibc
├── blas/opt/rocm-7.2.1/
├── dnn/opt/rocm-7.2.1/
├── aot/lib/                   # AOTriton 0.15 + GPU images
└── hook/bin/                  # ptxas, nvdisasm, cuobjdump
```

ARM64 GPU execution remains unverified on both platforms. WSL2 also requires ARM64 DXG support. If preflight reports an architecture mismatch, check the Docker engine CPU and the archive name before replacing any libraries.
