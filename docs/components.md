# Experimental on-demand component mounts

[中文](components.cn.md) · [Existing installation](docker-mounts.md) · [Launcher](../tools/rcd_components.py) · [Example manifest](../tools/packages/components.example.json)

Different commands in one CUDA image can need different libraries. The host launcher mounts read-only Docker images for the selected components. Basic programs get only /rcd and /hook. It leaves Docker configuration, the application image and v0.3.0 installers unchanged. It needs no registered OCI runtime. Existing docker run commands do not enable it.

## Install and run

Use release scripts built with the new core ZIPs. Published v0.3.0 scripts lack these flags. Use Python 3.11+, curl, Docker with image mounts and a trusted application image already pulled locally. Run PowerShell 7 on Windows or use a regular user with Docker access on native Linux.

~~~powershell
./install-radeon-cuda.ps1 -OnDemand
python "$HOME/.local/share/radeon-cuda/run.py" IMAGE /usr/bin/python3 app.py
~~~

~~~bash
bash install-radeon-cuda.sh --on-demand
python3 ~/.local/share/radeon-cuda/run.py IMAGE /usr/bin/python3 app.py
~~~

The release installer verifies the platform ZIP. Registry releases ship the launcher, manifest, locks and documentation in the ZIP and pull two images during installation. After a source build, use the same flags on the scripts under installer. They use .local/components or prepare the core from the release payload. The default home is ~/.local/share/radeon-cuda. To override it, set the same RCD_HOME at install and launch. Tar installations retain the core archives. Registry installations pull the pinned digests again after cache pruning. Upgrades retain older archives and images.

AMD archive installs pull ubuntu:24.04 if missing and verify the locked downloads. DNN includes BLAS. Use an absolute ELF path or a name on the image PATH. Containers run without networking. A late load failure records the missing groups for the next invocation. Use `--retry` only for replay-safe commands or preload with `--include dnn`. Read-only binds use `-v HOST:TARGET:ro`.

After installation, the repository's `python examples/run.py ptx` and `cubin` select this launcher automatically. Pass `--full` for the registered runtime. Keep the full installation or a custom configuration for Qwen, AOTriton, FFT and workloads needing general Docker options.

## Registry downloads and rollback

Releases with manifest.json store Linux Core, WSL2 Core, Hook, BLAS and DNN as independent images in one GHCR repository. Installation fetches only the matching Core and shared Hook. BLAS and DNN load on demand. The installer pins the SHA-256 of the ZIP containing the manifest, which pins every image by digest.

- The default `RCD_DOWNLOAD_SOURCE=auto` checks all local candidates before the mirror and release registry. Failed BLAS or DNN pulls fall back to verified AMD archives and local assembly.
- `registry` disables AMD fallback. `amd` selects AMD for optional groups. Both modes still require cached or registry images for Core and Hook.
- `RCD_REGISTRY=registry.example.org/team/components` sets the full mirror repository without a scheme, tag or digest. Copies must preserve the original manifest digests.
- Use another release's installer to activate that version. Older launchers and locks remain under releases/X.Y.Z. List installed versions and switch the default below, substituting an installed version. RCD_VERSION overrides the default for a process. Rollback keeps cached images and can require network access after pruning.

~~~bash
python "$HOME/.local/share/radeon-cuda/run.py" --list-versions
python "$HOME/.local/share/radeon-cuda/run.py" --use-version 0.4.0
~~~

### Verify on-demand loading with PyTorch

Pull the trusted image below first. The launcher searches absolute directories on the image PATH for python without invoking a shell. Use a dynamically linked ELF executable and pass scripts to their interpreter. This matrix probe is safe to replay. The first attempt may report a cuBLAS error before the launcher adds only BLAS and preloads its compatibility libraries. Subsequent runs reuse the plan. Replace `--retry` with `--include blas` to request BLAS up front.

~~~bash
python "$HOME/.local/share/radeon-cuda/run.py" --retry pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime python -c "import torch; x=torch.ones((16,16),device='cuda'); print((x@x)[0,0].item())"
~~~

The R9700 returned 16.0 without DNN or FFT. Pass both `--dnn --torch` to the integration script to run all 12 cases.

## Reproduce

Use a Linux container engine with experimental `--mount type=image` support. Tested with Docker Desktop 29.5.3, WSL2, R9700 and ROCm 7.2.1. The host launcher needs Python 3.11+ and curl. Run commands from the repository root.

On Ubuntu WSL, follow the [build guide](packages.md) for prerequisites including Python 3.12+. Skip compilation if you have a trusted release payload. Preparation downloads only rcd and bin. Building also requires headers and other build inputs. Use a new output directory. The tar archives preserve Linux filename case and symlinks.

~~~bash
bash tools/build.sh --release --arch x86_64
python3 installer/prepare.py wsl2 --core-from-build build/rcd/x86_64/release/payload --output .local/components
~~~

Back in PowerShell, prefetch the extraction helper. The base probe does not need the helper. The large CUDA development image is only a test fixture. The first /linked or full integration test can download about 1.78 GB of BLAS archives and requires extra space for extraction and image import.

~~~powershell
docker pull --platform linux/amd64 ubuntu:24.04
docker build --network=none -t rcd-lab/probes:dev tests/integration/components
python tools/rcd_components.py --manifest tools/packages/components.example.json rcd-lab/probes:dev /base
python tools/rcd_components.py --manifest tools/packages/components.example.json rcd-lab/probes:dev /linked
python tools/rcd_components.py --manifest tools/packages/components.example.json --retry rcd-lab/probes:dev /dynamic
python tests/integration/components/run.py tools/packages/components.example.json
~~~

Append `--dnn` to run all ten cases. The DNN group adds about 347 MB of MIOpen and rocRAND archives and reuses BLAS. Concurrent launchers for one user lock each image reference and recheck the local image after acquiring the lock. Extracting and importing large images can take minutes on the first run. Subsequent launches mount the cached images.

Substitute a trusted local image and absolute ELF path, for example `IMAGE /opt/conda/bin/python /app/test.py`. An explicit command overrides the entry point. Omitting it combines ENTRYPOINT and CMD. The launcher disables application networking and never mounts the Docker socket. For native Linux replace wsl2 with linux during preparation and pass `--platform linux` to the launcher. This platform was not tested.

## Selection rules

- The bundled glibc loader walks ELF dependencies with --list without calling main. Files merely present in the application image do not trigger provisioning. cuBLAS and cuBLASLt select blas. cuDNN selects dnn and its transitive dependency blas. rocBLAS itself links hipBLASLt.
- LD_DEBUG=libs tracks late library searches with some overhead. When a command fails and requests a missing component, the launcher records the plan and returns the failure. The next explicit invocation provisions the component. Use `--retry` only for idempotent tasks as it restarts the entire container. Successful optional probes do not add missing components. Silent CPU fallback may require `--include blas`.
- Plans under ~/.cache/radeon-cuda/plans are keyed by application image ID, command arguments, manifest, core image IDs and platform. Only group names and verification state are stored. Use `--refresh` to rescan. Use `--plan` to provision static dependencies without executing main. This can download components.
- Trust both the host manifest and the workload. Container logs can influence selection among configured components. Pin remote images to `repository@sha256:digest`. Local images are reused by tag, so change tags when updating components. For missing local images, sources accepts a component root directory, trusted tar, `volume:name` or `locked` for blas/dnn. Locked downloads use the existing SHA-256 manifest. Importing an existing directory or volume takes additional space for an image copy.
- Library resolution does not establish which math functions ran. Absolute paths, child processes, silent fallbacks and eager binding can affect detection. Supply separate images for math and aot. The launcher does not enable existing PyTorch profiles or replace operators automatically.

## Validation

The [GPU test](../tests/integration/components/run.py) exercises a driver memory write and two 1×1 SGEMM paths in one image. /base returned 42 without BLAS. /linked selected BLAS before launch. /dynamic learned the dependency after failure and computed 6×7=42 after replay. A cache hit avoided replay. A final /base invocation still had no BLAS. The probes also reject /dnn and /aot mounts.

Core preparation fetched ten locked archives totaling 162,208,998 bytes, excluding application images, build dependencies and locally built binaries. A separate run used fresh tags to download, verify and import BLAS and DNN from the locked AMD sources. The extraction helper was a local CUDA 12.8.1 development image. Archive sizes exclude the additional storage needed for extraction and Docker images.

On the R9700 the [cuDNN 9 convolution probe](../tests/integration/components/dnn.cpp) loaded cuDNN with dlopen. An explicit retry mounted DNN and its BLAS dependency. All four outputs of a 1×1 convolution with weight 11 matched the CPU calculation. The next run hit the cache. A subsequent matrix probe omitted DNN and the base probe also omitted BLAS. A separate cudnnAddTensor call returned error 3000. Convolution coverage does not imply support for other operators.

A temporary loopback registry verified digest-pinned pulls. Two concurrent requests for a new hook image produced a single 20,140,608-byte layer download in the registry log. The cached base test still ran after the registry stopped. No images were published externally. Public registry authentication was not tested.
