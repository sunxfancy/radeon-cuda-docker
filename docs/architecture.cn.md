# 架构与运行流程

[English](architecture.md) · [安装](packages.cn.md)

Docker Runtime 负责准备 Linux 进程环境。应用启动后，进程内的原生动态库接管部分 CUDA 调用。遇到需要转换的 GPU 模块时，再启动独立的 Rust Worker。同一次模型前向计算可以同时走多条路径。例如逐元素内核可能需要翻译，矩阵乘法可能进入 ZLUDA 的 cuBLAS 实现，匹配的 cuDNN 注意力图则可交给 AOTriton。

本文以安装包中的 Runtime 为主。源码探针和早期框架实验还有各自的启动方式。判断某个组件是否生效时，要看挂载、动态链接顺序和实际调用，不能只看压缩包里有没有这个文件。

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

## 1. 从安装包到容器进程

1. **构建。** `tools/build.sh` 构建两个采用 musl 的 Rust 可执行文件，CMake 编译 Linux 动态库。`tools/assemble.py` 检查 ELF 架构并挑选发布文件。`link-only/` 下的占位库仅在链接时记录依赖名称，应用运行时必须有真实的后端库。
2. **安装。** `installer/prepare.py` 校验平台、CPU 和包内文件摘要，再准备依赖。x86-64 在线包在安装时下载锁定的归档。ARM64 组件包需要外部依赖目录。Windows 通过 PowerShell 和 Ubuntu WSL2 把 Linux 文件部署到 Docker Desktop；原生 Linux 使用系统 Docker 守护进程。安装器注册具名 Runtime，保留原来的默认 Runtime。
3. **创建。** Docker 提供 OCI bundle。`runtime/src/main.rs` 识别带显式 bundle 路径的 `create` 或 `run`，读取其中的 `config.json`，调整设备、挂载、环境变量和部分启动参数。它先写权限受限的临时文件，再以重命名替换原配置，最后用原始参数执行 `/usr/bin/runc`。其他命令直接转交。包装器不连接 Docker Socket，也不扫描镜像层。
4. **执行。** 容器内的动态加载器解析库依赖。此时 Rust 包装器已交出控制权，每次发射内核都无需再调用 Docker。镜像层保持原样，进程则可以看到新增的文件和设备。

### 设备和挂载

WSL2 使用字符设备 `/dev/dxg` 和宿主 WSL 库。没有 DXG 时，包装器要求存在 `/dev/kfd`，并枚举厂商 ID 为 `0x1002` 的 DRM 渲染节点。它按主次设备号授予所有匹配节点读写权限，当前没有逐卡筛选功能。

| 容器内路径 | 内容和生命周期 |
| --- | --- |
| `/hook`、`/rcd` | 只读挂载的 Hook、Worker、工具、ZLUDA、ROCm 和辅助库 |
| `/blas`、`/dnn`、`/aot` | 加速配置额外挂载的只读依赖 |
| `/usr/lib/wsl/lib` | 仅 WSL 使用的宿主库 |
| `/rcdcache` | 优先保留用户挂载，否则创建 512 MiB 的 tmpfs。与 `/dev/shm` 分开计量。 |

安装包使用宿主引擎的 `/var/lib/docker/radeon-cuda/native` 目录存放项目文件。旧版未启用 bundled 特性的 WSL 构建使用固定 Docker 卷，还会挂载 `/rcdpy`。如果用户挂载与保留的库目录冲突，容器创建会中止。请使用独享的可写缓存和可信输入。

## 2. 动态库如何被选中

| RCD_PROFILE | 进程启动方式 | 生效范围 |
| --- | --- | --- |
| `base`（默认） | 保留 argv，把驱动和后端库目录放到 LD_LIBRARY_PATH 前面 | Driver API 层，不自动预加载注册 Hook 或图引擎 |
| `cudnn` | 使用 /rcd/noble 下对应架构的加载器，通过 --library-path 和 --preload 指定库 | register.so、ZLUDA 的 BLAS 和 DNN 库、flash.so、graph.so、rocRAND 和 dnn.so |
| `torch26` | 额外加载 libc10 与 torch-router.so | 旧版 ATen ABI 实验，依赖标准包未附带的开发资产 |

两个加速配置都要求直接启动 `python`、`python3` 或 `python3.11`，可使用裸命令或 `/opt/conda/bin/` 下的绝对路径。裸命令也会解析到该目录。若实际入口是 Shell、`python3.12` 或配置名未知，包装器会在调用 runc 前报错。加载器通过 --argv0 保留原始程序名。`cudnn` 无需 Python 启动注入。静态链接调用或显式指定库的绝对路径可能绕开常规动态查找。

包装器只为尚未设置的键补充默认值，包括 `RCD_PER_KERNEL=1`、`RCD_CONTEXT_OWNS_MODULES=1` 和 `CUDA_LAUNCH_BLOCKING=1`。最后一项会影响计时，对比性能时应记录。部分 Hook 仅检查变量是否存在，把值设为 0 仍可能启用对应逻辑。

## 3. CUDA 调用与内核转换

**Driver API。** 驱动代理库既提供直接链接的函数符号，也拦截经 `cuGetProcAddress` 获取的部分函数指针。本地代码处理模块和库句柄、流与带行跨度的内存。一部分调用直接映射到 HIP，例如 `cuMemAllocAsync → hipMallocAsync`。其他调用可进入 ZLUDA 的 `libnvcuda.so`。HIP 路由表和构建时生成的流函数包装代码决定可用路径。缺失的后端函数不会自动生成。

**CUDA Runtime。** 启用 `register.so` 后，它转发 `__cudaRegisterFatBinary` 和 `__cudaRegisterFunction`，同时记录镜像注册句柄、主机桩函数与设备符号的关系。发射已跟踪的内核时，Hook 才按需解析目标并通过驱动启动。未跟踪的桩函数继续交给下一层 Runtime。注册阶段无需编译 Fatbin 中的所有内核。直接使用 Driver API 的程序也能绕过注册阶段进入模块加载流程。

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

1. **识别输入。** 驱动从文件或内存读取有大小限制的输入。纯 PTX 可直接转交。识别出的 Fatbin 和符合条件的 SM80 ELF 通过文件描述符传给 Worker。代理无需处理的输入可以转交后端，已经进入转换流程但失败的输入则会报错。
2. **选择 PTX。** Worker 检查入口，优先选 SM80 PTX，否则选目标架构编号最高的 PTX。若存在 SM80 镜像，还会核对符号覆盖。实验性的按内核转换可只提取请求的入口。Fatbin 中即使有 PTX，也可能缺少当前内核。
3. **恢复受支持的 SASS。** 对符合条件的 SM80 代码，Rust 读取 CUBIN，必要时利用反汇编结果恢复 PTX。它检查生成的入口，再用 `ptxas -arch=sm_80` 验证能否汇编。汇编通过无法证明数值等价。遇到不支持的指令、布局或缺失入口时，转换可能中止。
4. **加载并发射。** ZLUDA 接收 PTX 并面向 AMD 目标编译。验证过程中生成的 CUBIN 不会在 Radeon 上执行。按内核加载时，Worker 还可能请求根据参数值进行特化。发射网格、参数和流仍来自调用方。

**缓存复用。** Worker 根据 Hook 版本、转换模式、内核名、特化参数和输入字节计算缓存键。相同键的任务通过锁协调，损坏的条目会重建，成功结果通过临时文件提交。这里缓存的是 PTX。已加载的模块句柄归进程和上下文管理，模型的 KV 张量由框架管理。跨容器复用 PTX 需要在 `/rcdcache` 挂载可信的独享卷。修改 `--shm-size` 不会改变这个挂载的容量。

## 4. 以 Qwen 为例，注意力调用如何进入 AOTriton

下面是 R9700 上 PyTorch 2.9.1、CUDA 13.0 和 cuDNN 9.13 实验使用的调度配置。需要能直接启动 Conda Python 的兼容镜像。此实验需显式启用，最终选择哪个 SDPA 后端仍由框架决定。

```text
--runtime=radeon-cuda --shm-size=512m -e RCD_PROFILE=cudnn -e RCD_EXPERIMENTAL_SM90=1
```

1. Runtime 将 `/hook/sm90` 放在查找路径最前面。实验驱动在进程范围内报告 SM90 能力，其他内核的选择也会受影响。这并不代表能执行任意 Hopper 指令。若某个 PyTorch 构建优先使用内置 Flash 内核，调用可能完全绕过 cuDNN。
2. PyTorch 选择 cuDNN SDPA 后，通过 Backend API 描述张量和操作。图适配层解析属性并生成执行计划，核对算子序列与数据依赖，包括缩放后的 QK、Softmax、与 V 的矩阵乘法，或相应的反向模式。
3. 融合路径要求兼容的流（目前检查空流）、FP16 或 BF16、32/64/128 的头维度、匹配的注意力头数和受支持的步幅。因果图要求查询与键的长度相等。反向还需要前向保存的统计量。融合不匹配时，只有普通节点执行器支持相应操作，图才可能继续执行。否则可能返回 `CUDNN_STATUS_NOT_SUPPORTED`，框架未必自动切到数学实现。
4. 调用 `cudnnBackendExecute` 时，Variant Pack 把张量 ID 绑定到本次设备指针和工作区，计划通过 `rcd_flash_strided` 调用 AOTriton。模型管理 KV Cache 的增长。单个查询若只面对有效的历史前缀，可使用矩形非因果图。该结果不覆盖任意掩码、Dropout 或所有 GQA 布局。

这条路径不需要链接 libtorch C++ 路由库。兼容性仍取决于框架的后端选择、生成的图结构、CUDA 设备符号和后端库 ABI。详见原生 SDPA 实验记录（源码仓库中的 `docs/native-sdpa.cn.md`），其中单独列出了旧版 torch26 实验。

## 5. 按阶段定位问题

| 现象 | 下一步检查 |
| --- | --- |
| Docker 找不到 Runtime | 检查当前上下文和 `docker info --format '{{json .Runtimes}}'`。 |
| Python 尚未启动就失败 | 检查设备节点、保留挂载点、实际 argv[0]、Conda 路径和加载器依赖。 |
| 找不到符号或镜像无效 | 加上 `-e RCD_API_AUDIT=1 -e RCD_TRACE_LOAD=1`，查看 `RCD_LOOKUP` 和 `[rcd] load`，核对请求的符号与 PTX 或 SM80 入口。 |
| 重复翻译 | 检查缓存生命周期、可写空间和缓存键变化。新容器默认从空缓存开始。 |
| 注意力性能低 | 先查框架选择，再查图匹配。`[sdpa] AOTriton` 表示发生了一次融合调用。仅分配 CUDA 显存成功或建图成功都不能证明已融合。 |

## 源码导航

- [OCI](../runtime/src/main.rs) · [Installer](../installer/prepare.py) · [Build](../tools/assemble.py)
- [Driver](../hook/src/driver/module.c) · [CUDA Runtime](../hook/src/driver/register.c) · [HIP](../hook/src/driver/hip_routes.inc) · [API generation](../hook/tools/generate_api.py)
- [Worker](../lift/src/worker.rs) · [SM80](../lift/src/native.rs)
- [Graph](../hook/src/dnn/graph.cpp) · [SDPA](../hook/src/dnn/attention.cpp) · [AOTriton](../hook/src/attention/flash.cpp)
