# Architecture and execution flow

[中文](architecture.cn.md) · [Install](packages.md)

The Docker runtime prepares a Linux process. Native libraries in that process handle CUDA calls. A separate Rust worker translates selected GPU modules on demand. An application can use several paths in one forward pass: an elementwise kernel might need translation, a matrix product can reach ZLUDA's cuBLAS provider, and a matching cuDNN graph can run on AOTriton.

This page describes the packaged runtime. The source-tree probes and older framework experiments have separate launchers. A binary being present in an archive does not mean the loader selects it.

```mermaid
flowchart TD
  D["Docker / containerd"] --> R["radeon-cuda-runtime"]
  R -->|create / run| O["OCI config.json"]
  O --> U["runc"]
  R -->|other commands| U
  U --> P["Linux application"]
  P -->|Driver API| H["/hook/libcuda.so.1"]
  P -->|intercepted CUDA Runtime calls| F["register.so"]
  F --> H
  H -->|selected APIs| I["HIP"]
  H -->|provider calls| Z["ZLUDA"]
  H -->|module conversion| W["rcd-het + /rcdcache"]
  W -->|PTX via hook| Z
  P -->|cuBLAS| B["ZLUDA BLAS provider"]
  P -->|cuDNN Backend| G["graph.so"]
  G -->|matched SDPA| A["flash.so / AOTriton"]
  G -->|supported graph nodes| M["DNN adapters / MIOpen"]
  Z --> I
  B --> X["ROCm / AMD GPU"]
  M --> X
  A --> X
  I --> X
```

## 1. From an archive to a container

1. **Build.** `tools/build.sh` builds two musl Rust executables and CMake builds the Linux shared objects. `tools/assemble.py` checks the ELF architecture and stages selected files. The provider placeholders under `link-only/` only record library names at link time. The real providers must be available when the application starts.
2. **Install.** `installer/prepare.py` checks the platform, CPU and payload hashes, then prepares dependencies. Online x86-64 packages download locked archives at installation. ARM64 kits require an external tree. Windows uses PowerShell and Ubuntu WSL2 to stage Linux files in Docker Desktop. Linux uses the system Docker daemon. Registration adds a named runtime and leaves the default unchanged.
3. **Create.** Docker supplies an OCI bundle. `runtime/src/main.rs` recognizes `create` or `run` with an explicit bundle path, reads its `config.json`, adjusts devices, mounts, environment and sometimes argv, writes a private temporary file and renames it over the spec. It then replaces itself with `/usr/bin/runc` using the original arguments. Other commands pass through. The wrapper neither opens the Docker socket nor scans image layers.
4. **Execute.** The dynamic loader resolves libraries in the container. The Rust wrapper has already handed off control. Kernel launches do not call Docker. The image layers stay unchanged; the process can see additional files and devices.

### Devices and mounts

WSL2 uses the character device `/dev/dxg` and host WSL libraries. Otherwise the wrapper requires `/dev/kfd` and enumerates DRM render nodes with vendor ID `0x1002`. It grants read/write access to all matching nodes by major and minor number. This path has no per-GPU selector.

| Container path | Content and lifetime |
| --- | --- |
| `/hook`, `/rcd` | Read-only project hooks, worker, tools, ZLUDA, ROCm and support libraries |
| `/blas`, `/dnn`, `/aot` | Read-only accelerated profile dependencies |
| `/usr/lib/wsl/lib` | WSL host libraries only |
| `/rcdcache` | Existing mount if supplied, otherwise a 512 MiB tmpfs. Independent of `/dev/shm`. |

Packaged runtimes use `/var/lib/docker/radeon-cuda/native` for project files. The older unbundled WSL build uses fixed Docker volumes and includes `/rcdpy`. Collisions with reserved library mount destinations abort creation. Use a private writable cache and trusted inputs.

## 2. Library selection

| RCD_PROFILE | Process startup | Scope |
| --- | --- | --- |
| `base` (default) | Preserve argv and prepend the driver and provider directories to LD_LIBRARY_PATH | Driver API. No automatic registration or graph preload. |
| `cudnn` | Use the architecture-specific loader under /rcd/noble with --library-path and --preload | register.so, ZLUDA BLAS and DNN providers, flash.so, graph.so, rocRAND and dnn.so |
| `torch26` | Also load libc10 and torch-router.so | Legacy ATen ABI experiment. Requires separate development assets missing from the standard packages. |

Both accelerated profiles accept only a direct `python`, `python3` or `python3.11` executable, bare or under `/opt/conda/bin/`. Bare names resolve there. A shell entrypoint, `python3.12` or an unknown profile fails before runc. The wrapper preserves the original argv[0] through the loader. No Python startup hook is needed for `cudnn`. A statically linked call or an absolute library path can bypass normal dynamic lookup.

The wrapper sets defaults only for absent keys, including `RCD_PER_KERNEL=1`, `RCD_CONTEXT_OWNS_MODULES=1` and `CUDA_LAUNCH_BLOCKING=1`. The last setting can change timing. Record it when comparing benchmarks. Some hooks test variable presence, so setting a flag to zero may still enable it.

## 3. CUDA calls and kernel translation

**Driver API.** The shim handles direct symbols and intercepts selected lookups through `cuGetProcAddress`. Local code covers module and library handles, streams and pitched memory. Selected calls map directly to HIP, for example `cuMemAllocAsync → hipMallocAsync`. Other calls can reach ZLUDA's `libnvcuda.so`. The HIP list and generated stream wrappers define the available routes. A missing provider function is not synthesized automatically.

**CUDA Runtime.** When `register.so` is active, it forwards `__cudaRegisterFatBinary` and `__cudaRegisterFunction` while recording the image cookie, host stub and device symbol. For tracked launches it resolves the requested kernel lazily and launches via the driver. Unknown stubs return to the next runtime implementation. Registration alone does not compile every embedded kernel. Direct Driver API callers can reach module loading without registration.

```mermaid
sequenceDiagram
    participant App
    participant Hook as libcuda.so.1
    participant Worker as rcd-het
    participant Cache as /rcdcache
    participant Z as ZLUDA
    App->>Hook: cuModuleLoadData or tracked kernel
    alt input needs translation
        Hook->>Worker: module + optional symbol and specialization
        Worker->>Cache: lookup and validate
        alt valid hit
            Cache-->>Worker: PTX
        else miss
            Worker->>Worker: select embedded PTX or recover supported SM80
            opt successful translation
                Worker->>Cache: commit PTX
            end
        end
        Worker-->>Hook: PTX or error
    end
    alt usable module
        Hook->>Z: load original input or PTX
        Z-->>Hook: module handle or provider error
        Hook-->>App: result
    else failed conversion
        Hook-->>App: BAD_IMAGE
    end
```

1. **Classify.** The driver reads bounded input from a path or memory. Plain PTX can pass through. Recognized Fatbins and eligible SM80 ELF objects enter the worker through file descriptors. A conversion failure is distinct from an input the shim leaves to the provider.
2. **Choose PTX.** The worker inspects entries and prefers an SM80 PTX record, otherwise the highest available PTX target. It checks symbol coverage against the SM80 image when present. Experimental scoped translation can select a single requested entry. An unrelated PTX module cannot safely stand in for missing symbols.
3. **Recover supported SASS.** For eligible SM80 code, Rust reads the CUBIN and uses disassembly where required. It checks output entry coverage and invokes `ptxas -arch=sm_80` to validate recovered PTX. Assembly success cannot establish numerical equivalence. Unsupported instructions, layouts or missing entries can stop conversion.
4. **Load and launch.** ZLUDA consumes PTX for the AMD target. The validation CUBIN never runs on Radeon. The per-kernel path can request argument specialization before loading. The caller still supplies launch geometry, arguments and stream.

**Reuse.** The worker hashes the hook version, translation mode, kernel name, specialization and input bytes. A lock serializes work for the key. Invalid entries are rebuilt and successful results are committed via a temporary file. This cache holds PTX, not live module handles or model KV tensors. Use a trusted private volume at `/rcdcache` for reuse across containers. Changing `--shm-size` does not resize that mount.

## 4. How a Qwen attention call reaches AOTriton

The following flags reproduce the dispatch configuration of the PyTorch 2.9.1 CUDA 13.0 / cuDNN 9.13 experiment on the R9700. Use a compatible image with a direct Conda Python entrypoint. This is an opt-in experiment. The framework still chooses its SDPA backend.

```text
--runtime=radeon-cuda --shm-size=512m -e RCD_PROFILE=cudnn -e RCD_EXPERIMENTAL_SM90=1
```

1. The runtime prepends `/hook/sm90`. The experimental driver reports SM90 process-wide. This affects unrelated kernel choices and does not implement arbitrary Hopper instructions. A PyTorch build preferring its own Flash kernel may bypass cuDNN entirely.
2. If PyTorch selects cuDNN SDPA, it describes tensors and operations through the Backend API. The graph adapter parses attributes and finalizes a plan. It checks the operation sequence and data dependencies, including scaled QK, softmax and multiplication by V, or the corresponding backward pattern.
3. The fused path requires a compatible stream (currently the null stream), FP16 or BF16, head dimension 32, 64 or 128, matching head counts and supported strides. Causal matching requires equal query and key lengths. Backward needs saved statistics. A nonmatching graph can only run if the ordinary node executor supports its operations. Unsupported plans can return `CUDNN_STATUS_NOT_SUPPORTED`. Automatic fallback to framework math is not guaranteed.
4. At `cudnnBackendExecute`, the variant pack binds tensor IDs to current device pointers and workspace. The plan dispatches through `rcd_flash_strided` to AOTriton. The model owns KV cache growth. A single query attending to an already valid prefix can use a rectangular noncausal graph. Arbitrary masking, dropout and every GQA layout are outside this claim.

No libtorch C++ router is needed on this path. Compatibility still depends on framework backend selection, generated graph shape, CUDA device symbols and the provider ABI. The native SDPA notes (`docs/native-sdpa.md`) separate the measured configurations from the older torch26 experiment.

## 5. Diagnose by stage

| Observation | Check next |
| --- | --- |
| Docker cannot find the runtime | Check the active context and `docker info --format '{{json .Runtimes}}'`. |
| Failure before Python starts | Check device nodes, reserved mounts, actual argv[0], the Conda path and loader dependencies. |
| Missing symbol or invalid image | Add `-e RCD_API_AUDIT=1 -e RCD_TRACE_LOAD=1`. Look for `RCD_LOOKUP` and `[rcd] load`. Compare the requested symbol with the PTX or SM80 entries. |
| Repeated translation | Check cache lifetime, writable space and changes in the worker key. A new container normally starts cold. |
| Slow attention | Check framework selection before graph matching. `[sdpa] AOTriton` records a fused call. A successful CUDA allocation or graph creation alone does not demonstrate fusion. |

## Source map

- [OCI](../runtime/src/main.rs) · [Installer](../installer/prepare.py) · [Build](../tools/assemble.py)
- [Driver](../hook/src/driver/module.c) · [CUDA Runtime](../hook/src/driver/register.c) · [HIP](../hook/src/driver/hip_routes.inc) · [API generation](../hook/tools/generate_api.py)
- [Worker](../lift/src/worker.rs) · [SM80](../lift/src/native.rs)
- [Graph](../hook/src/dnn/graph.cpp) · [SDPA](../hook/src/dnn/attention.cpp) · [AOTriton](../hook/src/attention/flash.cpp)
