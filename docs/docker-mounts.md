# How Docker mounts the Radeon runtime libraries

[中文](docker-mounts.cn.md)

This guide covers installations from a release ZIP. To use the same image and launch command on another host, install the release there and verify that the active Docker engine has registered `radeon-cuda`.

## Where the installer puts the files

1. For online x86-64 installations, the installer caches archives in `~/.cache/radeon-cuda/` on Linux or in WSL Ubuntu. It verifies the archives and assembles the dependency tree. ARM64 requires local dependencies. See the [installation guide](packages.md).
2. The installer deploys that tree to `/var/lib/docker/radeon-cuda/native/` **as seen by dockerd**. On Windows, Ubuntu and Docker Desktop have different filesystem views. The deployment script accesses the engine's root through `/proc/<dockerd PID>/root`. See the [Desktop deployment script](../installer/deploy-runtime.sh).
3. The installer registers an OCI runtime named `radeon-cuda`. Docker Desktop uses `/var/lib/docker/radeon-cuda/runtime`. Native Linux uses `/var/lib/docker/radeon-cuda/native/runtime`. See the [Linux installer](../installer/native-linux.sh).

## What happens when a container starts

With `docker run --runtime=radeon-cuda …`, the engine invokes the wrapper. The wrapper adds the mounts, library search paths and GPU device rules to the container's OCI configuration, then hands it to runc. Read-only bind mounts let multiple containers share the installed libraries. See the [runtime implementation](../runtime/src/main.rs).

| Source relative to the engine's `/var/lib/docker/radeon-cuda/native/` | Container path | When it is mounted |
| --- | --- | --- |
| `rcd/` | `/rcd` | All profiles. Contains ZLUDA and the base ROCm libraries. |
| `hook/` | `/hook` | All profiles. Contains the compatibility layer and tools. |
| `blas/`, `dnn/`, `aot/` | `/blas`, `/dnn`, `/aot` | The `torch26` and `cudnn` profiles, when the container starts a supported Conda Python executable directly. |

WSL2 also mounts the host's `/usr/lib/wsl/lib` at the same absolute path in the container. The OCI device configuration exposes `/dev/dxg` on WSL2, or `/dev/kfd` and AMD render nodes on native Linux. The default `base` profile supports the small kernel tests below.

By default, `/rcdcache` is a writable 512 MiB tmpfs. To reuse the cache across containers, mount a Docker volume there. Use `-v` to supply application files such as weights and scripts. Legacy WSL development builds use a different volume layout from the release packages described here.

## How to verify the mounts

**GitHub CI without a GPU** can supply a sample OCI configuration and check the resulting mount sources, destinations, device entries and cache settings. The device numbers are test inputs. The CI workflow runs the [Rust unit tests](../runtime/src/main.rs) and [installer tests](../installer/test-native.py). See the [CI workflow](../.github/workflows/ci.yml).

**On a host with a compatible AMD GPU**, run these commands from the repository root after following the [example prerequisites](../examples/README.md).

```sh
docker info --format '{{json .Runtimes}}'
docker run --rm --runtime=radeon-cuda nvidia/cuda:12.8.1-base-ubuntu24.04 cat /proc/self/mountinfo
python examples/run.py ptx
python examples/run.py cubin
```

The first command should list `radeon-cuda`. An `unknown or invalid runtime name` error occurs before the wrapper runs. Check the active Docker context and runtime registration. In the second command's output, look for `/rcd`, `/hook` and `/rcdcache`. The final two commands execute a PTX kernel and an SM80-only CUBIN respectively. Both should report `PASS 256/256`.

To check reproducibility, install the release on a second host and record the GPU, driver, Docker version and results. To check registration persistence on Docker Desktop, repeat the four commands after restarting Desktop. For cuDNN or model inference, also run the actual workload with its accelerated profile.
