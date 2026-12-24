# 实现说明与实验记录

[失败实验与设计取舍](lessons.cn.md) · [架构与运行流程](architecture.cn.md) · [项目概览](../README.cn.md) · [安装指南](setup.cn.md) · [当前测量结果](benchmarks.cn.md) · [English](reference.md)

本文保留了不同修订版本下的实验记录。命令请从仓库根目录运行。部分测试程序需要本地权重、SDK 工具或历史测试夹具。如果是全新的机器，请先阅读安装指南。

## WSL2 上的跨框架验证

锁定配置的测试机使用 Radeon AI PRO R9700、ZLUDA caa2cea、ROCm 7.2.1 和 Linux x86-64 Docker 镜像。请使用 PowerShell 7。HIP 路由依赖该 Provider 的原生句柄，更换 Provider 之前请重新审查 ABI。如果仓库环境已按下文备齐运行时、CUDA SDK、BLAS、DNN、图引擎和 AOTriton 等前置条件，请运行

    ./tests/integration/setup/setup-hook.ps1
    ./tests/integration/setup/setup-math.ps1
    ./tests/integration/setup/build-hook.ps1 -Target blas -Stage
    ./tests/integration/setup/setup-tensorflow.ps1
    ./tests/integration/verify-runtime.ps1 -StaticRuntime
    ./tests/integration/verify-stack.ps1

最后一条命令会依次运行单元测试、CUDA 审计、独立数学测试、cuDNN 图测试、PyTorch 训练测试、TensorFlow 测试和可选的框架加速测试。它需要 verify-runtime 预先构建好的演示程序和静态链接二进制文件。验证记录见 .local/verify-*.log。

* P0 覆盖显式流、事件、带 pitch 的传输、托管内存访问、预取和有序的内存池分配。托管内存范围查询仍不受支持。
* P1 测试图捕获、拓扑、旧版实例化、事件变更、重放、主机回调更新和逐内核缓存复用。下文所述的 SM80 提升限制仍然适用。一项图测试不能覆盖所有节点类型。
* P2 使用原版 CUDA 基础镜像测试 SGEMM、指针模式切换、C2C FFT 和 COO SpMM。给 tests/integration/run.ps1 加上 -Math 可以挂载 BLAS 和数学库依赖。指针模式镜像状态只适用于经由带版本号的 cuBLAS 12 代理的调用。绕过代理的调用可能改变实际状态，而镜像状态不会随之更新。cuDNN 图测试使用单独的 -Graph 启动选项和 MIOpen。
* P3 测试 PyTorch 2.6 训练，以及 TensorFlow 2.18.1 的矩阵乘法和梯度。TensorFlow 从只读卷运行，使用同一个 CUDA 12.4 Python 镜像，不导入 torch。测试关闭了软放置，并将结果与期望值对比。这不能算作对 TensorFlow 官方镜像的测试。PyTorch 的 AOTriton 加速需要手动启用。

审计会生成 .local/inventory/queries.csv 和 unresolved.csv。每行对应一个观测到的驱动函数名、版本和流标志组合。仅凭地址解析成功，不能保证执行正确。未被查询的 API 不在此清单范围内。数值结果需要另行检查。

## WSL2 上的 CUDA 模块自动拦截

在这台准备好的机器上，Hook 已经构建完成。修改兼容层、适配器或第三方源码后，需要重新构建。前置条件包括 Windows 版 Python、装有 gcc 的 WSL Ubuntu、Docker Desktop，以及下文介绍的 ZLUDA 运行时卷。

    ./tests/integration/setup/setup-hook.ps1
    ./tests/integration/run.ps1 -AutoLift nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/probe /rcd/store_tid.cubin
    python -m pip install --target .local/fat --no-deps nvidia-nvfatbin-cu12==12.9.82
    python lift/tools/differential.py --suite hook

应用打开的仍是原始 CUBIN。启动器将只读的 libcuda 兼容层放到 LD_LIBRARY_PATH 最前面，并保留镜像的入口点。兼容层通过其 libnvcuda.so 依赖转发无关符号。cuModuleLoad、cuModuleLoadData 和 cuModuleLoadDataEx 接受原始的 SM80 ELF64 CUBIN。对于这些函数，cuGetProcAddress 及其 v2 入口会重定向成功的查询。内存中的数据通过 /proc/self/mem 检查。PTX 文本直接透传。模块加载时（包括 cuModuleLoadFatBinary）能够识别原始 Fatbin v1 和内存中的 CUDA wrapper v1。所选镜像由 cuobjdump 解压。选择器优先使用 SM80 PTX，否则使用可用的最高 PTX 目标。如果存在 SM80 CUBIN，选择器会检查其中的 ENTRY 符号。如果 PTX 只覆盖其中一部分，则通过 Rust lift 恢复整个 SM80 镜像。内核集合互不相交、所选架构记录重复，以及只含 SASS 但没有 SM80 的包，都会明确报错。适配器只检查恢复出的名称，不检查完整的 ABI 兼容性。支持在一个镜像中包含多个内核入口。不支持扫描任意主机 ELF、版本 2 的链接 wrapper、静态绑定的驱动，也不拦截静态注册符号。这条路径与 -LiftCubin 和 -NobleLoader 相互独立。

对于不带选项的 cuLibraryLoadData 和 cuLibraryLoadFromFile，library.inc 会为经过测试的 ZLUDA 版本提供仅限单个当前上下文的模块视图。它提供 cuLibraryGetModule，以及 cuLibraryGetKernel -> cuKernelGetFunction。不支持其他 CUkernel 操作和跨上下文使用。

兼容层直接启动 /hook/bin/rcd-het --worker。请只运行可信的代码和镜像。Worker 使用 Rust lift 和 ptxas，然后将 PTX 返回给 ZLUDA。名为 rcd-cache-<image ID hex> 的 Docker 卷用于保存结果，其 SHA-256 键涵盖已部署的二进制文件、内核名称、特化字节和模块字节。Hook 通过 memfd 交换模块字节和 PTX。CUDA 工具使用 /dev/shm（tmpfs）。缓存命中时无需加锁。冷构建共用一个目录锁，并且只以原子方式发布带校验和的 PTX。缓存会持久保存，且不会自动淘汰。命中缓存时会跳过翻译和 ptxas，但仍会启动 Rust Worker。缓存保存的是 PTX，不是 AMD 机器码。恢复失败时返回 CUDA 错误 200。

测试使用小型的单入口和双入口 SM80 测试夹具（输入上限为 16 MiB），环境是以 root 身份运行的 CUDA 12.8.1 Ubuntu 24.04 基础镜像。容器需要兼容的 glibc、可读的 /proc/self/mem，以及可写的 /tmp 和 /rcdcache。hook 套件通过四种 API 路径运行 7 个数值用例，然后在一次性的 tmpfs 中检查冷启动并发、损坏恢复和 PTX 透传。Windows 测试夹具生成器使用 NVIDIA nvFatbin 测试压缩与未压缩的 SM86+SM80 镜像，包括完整、部分覆盖和仅含 PTX 的内容，并以仅含 SM86 的镜像作为反向对照。额外的 pip 依赖仅供测试使用。

## CUDA Runtime 自动注册

在准备好的主机上，直接运行已编译的 CUDA C++ 演示程序，或者先重新构建。

    ./tests/integration/verify-runtime.ps1
    ./tests/integration/run.ps1 -AutoLift -AppBinary .local/app/demo nvidia/cuda:12.8.1-base-ubuntu24.04

如果镜像自带动态链接的可执行文件，请省略 -AppBinary。这个开关只是将本地的 Linux 可执行文件以只读方式挂载为入口点。-AutoLift 会将 /hook/register.so 添加到 LD_PRELOAD，并保留已有条目。运行时 Hook 将注册请求转发给 libcudart，记录 __cudaRegisterFunction 传入的主机桩函数，并通过驱动兼容层调度匹配的 cudaLaunchKernel 调用。加载是惰性的，在注销之前，每个活动上下文都会复用已加载的模块。未匹配的启动请求直接透传。无需修改应用源码。

演示程序使用 WSL Clang 21 编译 runtime_app.cu 的主机和设备两部分，使用 ptxas 生成 SM80 设备 ELF，使用官方 nvFatbin 打包，并使用镜像中的动态 CUDA 12.8 运行时。Clang 会提示仅部分支持 CUDA 12.8。cuobjdump 用于确认没有内嵌 PTX。程序交替运行两个内核，并各检查 256 个输出。构建需要上述工具、WSL 的 clang++，以及 hook 套件使用的 nvFatbin wheel。该示例不使用 cuRAND。

注册功能支持的范围是仅含一个 SM80 镜像、只有 SASS 的 v1 Fatbin，以及普通的动态 cudaLaunchKernel 调用。不支持链接的设备代码、设备全局变量、launch-ex API、图、上下文重置，也不支持完整的运行时错误转换。仍在提交某个 DSO 的内核时，应用不得卸载该 DSO。含有 PTX 的注册由 libcudart 处理。Library API 和 Driver API 的拦截仍是各自独立的。

## 通过 Driver API 使用静态 CUDA Runtime

    ./tests/integration/verify-runtime.ps1 -StaticRuntime

该命令会运行两种链接方式的版本。它将适用于 Ubuntu 24.04 的 NVIDIA cuda-cudart-dev-12-8 12.8.90 下载到 .local，并核对锁定的 SHA-256。WSL Clang 将静态演示程序与 libcudart_static.a 链接。readelf 验证动态依赖，cuobjdump 验证两个演示程序都没有内嵌 PTX。两者都会在默认流和非阻塞流上交替运行同样的两个内核。

静态 libcudart 会绕过用于注册的预加载库。经过测试的 12.8 运行时仍使用动态加载的 Driver API。对于需要翻译的 cuLibraryLoadData 请求，兼容层会移除 CU_LIBRARY_BINARY_IS_PRESERVED，因为只有原始 Fatbin 具备相应的生命周期。其他选项会保留，如果没有剩余选项，则使用模块视图。在 R9700 上，独立的静态可执行文件在缓存为空且没有预加载注册库的情况下通过了测试。这不代表支持所有驱动查询路径或所有 CUDA 运行时版本。

## 启动

需要 Python 3.10+、使用本地守护进程的原生 Linux Docker、/dev/kfd 和 /dev/dri，以及已拉取的 Linux 镜像。请提供一个可信目录，其中包含 libcuda.so.1 及其依赖。以 [ZLUDA](https://github.com/vosen/ZLUDA) 为例：

    python lift/tools/rcd.py run --dry-run --libs /opt/zluda --rocm /opt/rocm IMAGE
    python lift/tools/rcd.py run --libs /opt/zluda --rocm /opt/rocm IMAGE python train.py

启动器会解析本地镜像 ID，保留其入口点，并将库路径添加到最前面。所有渲染设备都会开放给容器。请在专用机器上使用可信镜像。挂载均为只读。主机库与容器库必须 ABI 兼容。[AMDA](https://github.com/cleett/amda) 是另一个未经测试的库提供方。对于使用 /dev/dxg 的 WSL，请使用 tests/integration/run.ps1。

## 离线恢复仅含 SASS 的程序

    python lift/tools/rcd.py inspect examples/store_tid.cubin
    python lift/tools/rcd.py recover examples/store_tid.cubin recovered.ptx --arch sm_80
    python -m unittest -v

需要 Rust/Cargo，且 cuobjdump、nvdisasm 和 ptxas 须在 PATH 中。WSL 启动器还会在 .local/bin 中查找 NVIDIA 工具。在准备好的 Windows 主机上运行：

    ./tests/integration/run.ps1 -LiftCubin examples/store_tid.cubin nvidia/cuda:12.8.1-base-ubuntu24.04

这个测试程序要求内核名为 store_tid，且输出缓冲区有 256 个元素。请只使用符合该约定的可信内核。启动器会将恢复出的 PTX 作为只读文件提供给该测试程序。运行时拦截请使用上文介绍的 -AutoLift。

lift/src 包含五个改编自 [hetGPU](https://github.com/Multi-V-VM/hetGPU/tree/67bef2966eed98a4e4cb9634f6310ed0b46d03ed/ptx/src/sass) 的 Rust 模块，上游许可证保存在 lift/ 中。我们的 main.rs 运行 TextDisassemblyParser 和 PtxReconstructor。原始恢复结果会将 LEA 保留为注释。het_lift.py 检查单个 SM80 u64 参数的 ABI，并利用解析出的操作码和操作数，对受支持的线程索引、地址和全局存储指令进行下降转换。遇到未知且实际生效的指令时会报错。输出通过了 ptxas 和 R9700 测试程序（256/256）。如需单独对比上游命令行工具，请使用 --lifter sass_inliner。

该测试夹具有一个 u64 输出指针。对于一个包含 N 个线程的线程块，元素 i 必须等于 i（u32）。请在本项目的根目录中重新生成：

    ptxas -arch=sm_80 examples/store_tid.ptx -o examples/store_tid.cubin
    cuobjdump -sass examples/store_tid.cubin > examples/store_tid.sass

## 集成路线图

1. 优先保证与框架无关的 CUDA Driver 和 Runtime 的正确性。分别跟踪每个符号、ABI 和流模式。先处理内存管理、传输、上下文、流、事件、模块和启动，再处理图执行、库调用和其余 API 系列。
2. 用独立的 CUDA 应用复现缺口。在 GPU 上运行 tests/integration/audit.ps1，并要求每个新适配器都有数值检查、错误用例和顺序测试。明确标出不支持的情况。查询覆盖率与已确认执行的调用应分开报告。
3. 将 PTX 和 SASS 恢复测试及缓存测试扩展到更多编译器版本。检查参数布局，并将输出与参考结果对比。
4. 特定框架的适配器应保持可选。框架基准测试不能代替独立的 API 测试套件。应优先补全缺失的通用功能，而不是继续针对特定模型进行优化。

### 线性 pitch 内存

驱动兼容层针对经过审计的 CUDA 12.8 Provider，适配了 cuMemcpy2DAsync、cuMemcpy3DAsync 和 cuMemsetD2D8Async。它先检查两侧的内存范围是否存在算术溢出，再在指定的流上逐行提交操作。支持主机到设备、设备到主机和设备到设备的复制。数组、统一地址和仅主机端的复制不在该适配器范围内。线程级默认流和特殊流句柄在 _ptsz 路径上保持 Provider 的行为。行数很多的复制可能产生明显的提交开销。

独立测试程序 tests/integration/cuda/pitched.cpp 和 tests/integration/cuda/pitched_runtime.cpp 测试直接导出函数、带版本的驱动查询和 libcudart。它们检查偏移、切片 pitch、填充、无效 pitch 和溢出，不加载 PyTorch。测试通过只能说明所测路径可用。

## 在 Radeon AI PRO R9700 上进行 WSL2 冒烟测试

PowerShell 启动器使用 Docker Desktop 和 /dev/dxg。请在准备好的机器上从仓库根目录运行。上文的 Python 命令行工具仍以原生 Linux 为目标。

    ./tests/integration/run.ps1 -NobleLoader nvcr.io/nvidia/k8s/cuda-sample:vectoradd-cuda12.5.0
    ./tests/integration/run.ps1 nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/probe /rcd/store_tid.ptx
    ./tests/integration/run.ps1 nvidia/cuda:12.8.1-base-ubuntu24.04 /rcd/runtime

必须存在本地 Docker 卷 rcd-wsl-721-zluda-caa2cea，它会以只读方式挂载。卷中包含 ZLUDA v7-preview.24-rcd.1、ROCm 7.2.1 运行时库、ROCDXG 1.2.2、辅助 Linux 库、测试程序和 Ubuntu 24.04 动态加载器。启动器会禁用网络。请使用 ./tests/integration/setup/setup-runtime.ps1 创建该卷。

NGC vectorAdd（摘要 sha256:7c7540bdf1f942d4fb6db97069fd6c289471b54ac29e3c7fcdf914cf77af7d41）在不注入兼容库时运行失败，使用默认的 Ubuntu 22.04 加载器时也会失败。NobleLoader 会覆盖入口点，通过较新的加载器运行现有的 ELF。未经修改的 vectorAdd 可执行文件两次通过了 50,000 个元素的检查。cuobjdump -lptx 找到了 sm_90 PTX。CUDA 12.8.1 测试程序通过了 256 个线程 ID 的检查和一次 libcudart 内存往返测试。加载仅含 SASS 的 store_tid.cubin 时，在 cuModuleGetFunction 处失败（错误 500）。这项对照测试绕过了恢复流程。-LiftCubin 路径测试通过。


## NBAssembler 与可复现的对比

请只使用自行构建的可信内核。NBAssembler 支持内嵌 Python 代码。引入的 MIT 代码和 ELF 兼容性修改记录在 vendor/nbassembler/README.md 中。PowerShell 测试默认使用 nbas，Python 命令行工具仍默认使用 hetgpu。可以用以下方式明确指定：

    python lift/tools/rcd.py recover examples/store_tid.cubin candidate.ptx --lifter nbas
    ./tests/integration/run.ps1 -LiftCubin examples/store_tid.cubin -Lifter nbas nvidia/cuda:12.8.1-base-ubuntu24.04
    python lift/tools/differential.py --suite compare
    python lift/tools/differential.py --suite compare --latimer /tmp/rcd1223/lat

请在 PowerShell 中从仓库根目录运行。需要准备好的 Docker 卷、Ubuntu WSL gcc、Cargo，以及位于 .local/bin 或 PATH 中的工具。Latimer 是可选的。测试使用的提交是 bb77264b61b99787140ac75ee71d90eb29b0cb7a，在 WSL 中使用 gcc 和 nasm，通过 make latimer ltrun scan 构建。对比使用 Latimer 已实现的 cuModuleLoadData，将未经修改的 CUBIN 传给 CPU 上的 Latimer。其 SM70+ 前端位于 src/fe/sass/lt_slow.c，会下降转换为 Lingua IR。如果要生成 PTX，还需要将参数块、谓词、标签、调用和内存空间映射回 PTX。当前构建中没有在此验证过的 R9700 后端。

matrix.py 使用 ptxas 编译单参数的 SM80 内核。转换器只接收 CUBIN 文件。compare 套件将每个内核的 256 个输出与独立的 CPU 公式对比，并以原始 PTX 作为对照。输出为 .local/matrix/results.json。source 或 nbas 检查失败时，命令会返回失败。其他后端的结果仅供参考。

| 测试夹具 | ZLUDA source | ZLUDA nbas + 适配器 | ZLUDA hetgpu 适配器 | Latimer CPU |
|---|---|---|---|---|
| 线程 ID | 通过 | 通过 | 通过 | 通过 |
| 整数向量加法 | 通过 | 通过 | 无 PTX | 通过 |
| FP32 FMA | 通过 | 通过 | 无 PTX | 错误 200 |
| 谓词条件分支 | 通过 | 通过 | 无 PTX | 通过 |
| 数据相关循环 | 通过 | 通过 | 无 PTX | 通过 |
| 共享内存相邻交换 | 通过 | 通过 | 无 PTX | 通过 |
| 16x16 整数矩阵乘法 | 通过 | 通过 | 无 PTX | 通过 |

nb_lift.py 针对字面量打包、FMA、LOP3、静态共享地址、屏障和仅涉及寄存器的重汇合应用了一些适用范围较窄的规则。这些都是实验性的模式。它不保证普遍等价，不覆盖 Tensor Core 或 warp 操作，也不会自动从 wheel 中加载内核。对比其他工作负载时，不使用只适用于 store_tid 的 Docker 测试程序。

## 原版 PyTorch 镜像冒烟测试

    ./tests/integration/torch.ps1

该测试使用本地锁定版本的 PyTorch 2.6 CUDA 12.4 镜像和已准备好的卷。它测试 ZLUDA 设备发现、加法和矩阵乘法，不会替换 PyTorch，也不会拦截模块加载。该卷没有完整安装 ROCm 数学库。仅通过 CUDA 驱动测试，并不意味着 cuBLAS 可用。





## CUDA API 清单

运行 setup-hook.ps1 和 verify-runtime.ps1 -StaticRuntime 之后，从仓库根目录运行 ./tests/integration/audit.ps1。它读取 x86-64 ELF 导出符号和类似 CUDA 名称的字符串，通过 RCD_API_AUDIT=1 跟踪 cuGetProcAddress 查询，然后测试 21 个显式流入口。结果保存在 .local/inventory/symbols.csv 和 queries.csv 中。查询次数包含运行时初始化阶段，不等于实际调用次数。只能检测直接返回常量 801 的情况，其他 ZLUDA 函数仍可能不完整。streams.c 适配器针对经过测试的 12.8 ABI，将真实的流句柄转发给对应的普通 API。空句柄和特殊句柄保持原生行为。

CMake 根据经过审查的快照和 CUDA 头文件生成 `build/hook/generated/generated_streams.inc`。请使用 `./tests/integration/setup/setup-hook.ps1` 重新构建，再重新运行 `./tests/integration/audit.ps1`。审计会检查生成的文件，并写入 `.local/inventory/streams.csv`。Clang 提取 CUDA 12.8 的声明，策略则将重定向限制在经过审查的版本范围内。如果某个经过审查的函数对消失或签名不一致，生成器会报错。每个新的策略条目都要添加数值测试程序。2D 32 位填充适配器会逐行提交 D32 操作，因为测试的后端会重复最低字节。对于行数很多的缓冲区，这样做的开销可能更高。只有显式流的 _ptsz 路径使用这一变通方法。

### 上游 ZLUDA 调度

如需核对源码，请在完成运行时安装后，从项目根目录运行以下命令。

    git clone --depth 1 --branch v7-preview.24-rcd.1 https://github.com/sunxfancy/ZLUDA.git .local/zsrc
    ./tests/integration/audit.ps1

如果存在该源码目录，审计会将锁定的 Git 对象与 `hook/tools/zluda_routes.json` 核对，并在 `.local/inventory/upstream.csv` 中将观测到的每次查询与 Linux 实现列表关联。如果没有该源码目录，则使用仓库中已提交的快照生成。审查上游变更后如需刷新，请先更新 REV 并运行 `python hook/tools/zluda_routes.py .local/zsrc`，再重新生成。提取器会将 zluda_bindgen/src/process_table.rs 中标志为 2 和 0 的条目，与 zluda/src/lib.rs 中的 Linux 分组以及我们支持的 CUDA 7.0 到 12.8 版本范围取交集。列出的函数仍需进行数值验证。

### 在 WSL R9700 上运行 PyTorch CUDA 12.4

使用原版 pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime 镜像和现有的 RCD ROCm 卷。在 PowerShell 中从仓库根目录运行

    ./tests/integration/setup/setup-hook.ps1
    ./tests/integration/torch.ps1 -Hook -Op vector
    ./tests/integration/setup/setup-blas.ps1
    ./tests/integration/torch.ps1 -Hook -Blas -Op both

BLAS 安装脚本会验证三个 AMD Debian 软件包，并将其部署到 rcd-blas-721。测试以只读方式挂载该卷，并通过 Noble 加载器预加载 ZLUDA BLAS 库。镜像层保持不变。如需在 PyTorch 持有的存储上进行独立的驱动测试，请使用 -Op ptx。

-Hook 会为动态注册的、仅含 SASS 的镜像启用 RCD_PER_KERNEL。每个绑定在每个上下文中都有一个模块，翻译键包含内核名称。对于共享可变设备全局变量或需要跨内核链接的模块，请避免使用此模式。RCD_CONTEXT_OWNS_MODULES 会将释放推迟到上下文销毁时，因为在 Python 中，驱动的 TLS 可能先于 CUDA 注销消失。这可能会让长期存活的上下文持续占用内存。经过审计的 PyTorch FP32 向量化加法翻译，仅在 SM80 CUBIN 哈希和符号匹配时启用。其他 dtype、布局和构建版本需要单独测试。


### MNIST 分类器

安装 Hook 和 BLAS 后，运行

    ./tests/integration/torch.ps1 -Hook -Blas -Op model

启动器首次使用时会从 OSSCI 镜像站下载四个 MNIST gzip 文件，核对 SHA-256，并以只读方式挂载。CPU 参考程序使用固定的随机种子和 60,000 张图像，对一个无偏置的 784-128-10 ReLU MLP 训练四个 epoch。CUDA 模型以 FP32 运行全部 10,000 张留出图像。Hook 会验证计算是否位于 CUDA 上。每次前向计算后，CPU 会对比激活值和 logits，再计算 argmax 和准确率。clamp 的翻译仅限于经过审计的 TensorCompare SM80 镜像和内核名称。该测试程序不测试 CUDA 反向计算或 GPU 训练。

### 预训练 torchvision 测试程序

安装 Hook 和 BLAS 后，在 PowerShell 中运行

    ./tests/integration/setup/setup-assets.ps1 -Set vision
    foreach ($model in 'resnet18','mobilenet_v2','squeezenet1_1') {
        ./tests/integration/torch.ps1 -Hook -Blas -VisionOps -Op $model
        if ($LASTEXITCODE) { throw "Failed $model" }
    }

如需通过 MIOpen 使用原生 torchvision，请将 -VisionOps 换成 -Dnn。三个 torchvision 0.21 模型使用 DEFAULT 权重，对 PyTorch Hub 的狗照片采用各自的预处理，另外使用一份固定种子的噪声输入。两个 top-1 索引和全部 logits 都会与 CPU 对比，atol 为 0.001，rtol 为 0.0001。

VisionOps 是一个需手动启用的 TorchFunctionMode，只适用于这几个 FP32 NCHW 推理图。它将分组卷积、池化和归一化等选定操作，分派给由 NVRTC 编译为 PTX 并通过 ZLUDA 启动的自定义 CUDA 内核。每次启动自定义内核后都会同步。它不是 cuDNN 的实现，也不支持通用布局或训练。

### Qwen2.5-0.5B-Instruct

请使用主机上的 Python 3.11+，以及视觉测试程序所用的 PyTorch 镜像。安装 Hook 和 BLAS 后，在 PowerShell 中运行以下命令。

    ./tests/integration/setup/setup-qwen.ps1
    ./tests/integration/torch.ps1 -Hook -Blas -Op qwen-native
    ./tests/integration/torch.ps1 -Hook -Blas -Op qwen
    ./tests/integration/torch.ps1 -Hook -Blas -Op qwen-generate -Question "What is the capital of France?" -NewTokens 16

安装脚本会将锁定版本的 Hugging Face Qwen/Qwen2.5-0.5B-Instruct 检查点和 CPython 3.11 Linux wheel 下载到 .local/llm。离线容器以只读方式挂载它们。检查点修订版本和哈希记录在 tools/setup_qwen.py 中。组装过程约需 2 GB 临时空间。

qwen 测试程序会将每一步贪心解码与 CPU 上的 Transformers 参考结果对比。qwen-generate 会跳过参考推理。qwen-native 先在 CPU 上调用 Transformers 的 model.generate() 作为参考，再在 CUDA 上使用 FP32 权重、eager 注意力和贪心解码运行。它检查所有输出 token ID（包括 EOS）是否完全一致。原生测试不会挂载 vision_ops.py 或 qwen.cu。如需定位回归问题，可以使用 -Op embedding、index、pos、cast、cat、trig、rope、rms、softmax、warp、silu、argmax、stop 或 kv。CUB 前缀扫描目前只支持单线程块启动。多线程块的 lookback 还需要更多的内存序和同步支持。原生路径是实验性的。翻译器只处理 SM80 指令的一个子集，遇到未解析的设备调用或常量表（包括大角度三角函数的范围缩减）时可能会触发 trap。qwen-smoke 使用随机权重和缩减的词表，只检查结构。

适配路径以 FP32 使用官方检查点，通过 ZLUDA BLAS 运行 PyTorch 矩阵乘法，其他前向操作则使用测试专用的 NVRTC 内核。常量准备、分词、选择最大 logit 和解码由 CPU 代码完成。它只处理单个序列和 128 个输入位置，不使用 KV 缓存，也不训练。这是正确性测试，不是基准测试。

### 本地 SSUI 与 Hugging Face 测试程序

安装 Qwen 依赖和 Hook 后，以下离线检查会以只读方式挂载现有权重，并将第一个 FP32 输出张量与 CPU 对比，atol=rtol=0.001。结果不匹配时，命令会以非零状态退出。运行 ./tests/integration/test.ps1 -Suite ssui 可以执行全部四项测试，并进行额外的日志检查。

    ./tests/integration/torch.ps1 -Hook -Blas -Op bge
    ./tests/integration/torch.ps1 -Hook -Blas -Op cosy
    ./tests/integration/torch.ps1 -Hook -Blas -Op clip
    ./tests/integration/torch.ps1 -Hook -Blas -Op whisper -NoCudnn

BGE-small-zh-v1.5 读取本地 HF 快照，并检查 BERT 隐藏状态。CosyVoice-BlankEN 只检查 Qwen2 logits。CLIP 使用 77 个固定 ID 和 DreamShaper 8 的文本编码器权重。Whisper Base 会重新映射 OpenAI 检查点中的名称，以便 Transformers 严格加载，并使用固定种子的合成 mel 特征和四个解码器 ID。Whisper 请使用 -NoCudnn，此时 PyTorch 会运行自身的卷积路径。也可以改用 -Dnn，通过 MIOpen 运行两个卷积（见下文）。这些检查只覆盖 DreamShaper 和 CosyVoice 的文本组件。

如需额外进行贪心转写检查，请将单声道 16 kHz PCM16 样本放到 .local/speech.wav，并将 OpenAI Whisper 的 multilingual.tiktoken 文件放到 .local/。如果 Windows 上装有英语 SAPI 语音和 SSUI，以下命令会创建缺失的文件并运行测试。

    if (!(Test-Path .local/speech.wav)) {
        $voice=New-Object -ComObject SAPI.SpVoice
        $voice.Voice=$voice.GetVoices("Language=409").Item(0)
        $stream=New-Object -ComObject SAPI.SpFileStream
        $stream.Format.Type=18
        $stream.Open("$PWD\.local\speech.wav",3,$false)
        try {
            $voice.AudioOutputStream=$stream
            [void]$voice.Speak("Hello world. One, two, three.")
        } finally { $stream.Close() }
    }
    if (!(Test-Path .local/multilingual.tiktoken)) {
        Copy-Item ~/Workspace/SSUI/.venv/Lib/site-packages/whisper/assets/multilingual.tiktoken .local/
    }
    ./tests/integration/torch.ps1 -Hook -Blas -Op whisper -NoCudnn -SpeechTest

这项额外检查要求生成的 token ID 完全一致。请同时查看 stderr。该样本与 CPU 结果一致，但在处理时间戳时，CUB DeviceSelectSweepKernel 翻译失败。时间戳选择仍未验证。

### WSL2 上的 cuDNN 9 卷积

运行 setup-hook 和 setup-blas 之后，将 MIOpen 和 rocRAND 部署到单独的卷中。原版 PyTorch 镜像保持不变。

    ./tests/integration/setup/setup-dnn.ps1
    ./tests/integration/torch.ps1 -Hook -Blas -Dnn -Op dnn
    ./tests/integration/torch.ps1 -Hook -Blas -Dnn -Op whisper
    ./tests/integration/test.ps1 -Suite ssui -Dnn

-Dnn 会预加载 ZLUDA libcudnn.so.9，并设置 TORCH_CUDNN_V8_API_DISABLED=1，以选择旧版卷积 API。PyTorch 的 cuDNN 仍保持启用。镜像也可能同时映射 NVIDIA libcudnn。请在日志中查找 miopenRunSolution，以确认实际的调度情况。测试套件要求 Whisper 有两次这样的调用。直接测试程序使用 aten.cudnn_convolution、FP32 输入和默认的 allow_tf32 设置，将三种形状与 CPU 对比。

安装视觉和 Whisper 资源后，请运行完整的 DNN 回归测试套件。更新 hook/src/dnn/dnn.c 后，请重新运行 setup-dnn。

    ./tests/integration/setup/setup-assets.ps1 -Set vision
    ./tests/integration/test.ps1 -Suite dnn

该命令会运行两次直接测试程序（默认模式和 -Op dnn-strict），以及 ResNet18、SqueezeNet 1.1、MobileNetV2 和 Whisper Base。视觉检查使用原生 torchvision 算子。空间推理 BatchNorm 会映射到调用方 HIP 流上的 MIOpen。MaxPool2d 使用 PyTorch 经翻译的 CUDA 内核。兼容层依赖锁定版本 ZLUDA 的张量描述符 ABI。

在显式 FMA 模式下，前向 v7 查询会将测试用 R9700 上的 FP32 候选实现限制为 MIOpen GEMM。如果没有匹配的候选实现，则返回不支持。严格测试程序还会检查单抽头卷积能否精确保留 1 + 2^-13。这不能证明任意卷积都逐位一致。Graph API、训练、混合精度和非空间 BatchNorm 仍不在该测试套件的范围内。

### cuDNN 后端图测试程序与 Stable Diffusion

完成 setup-hook、setup-blas、setup-dnn 并安装 Qwen 的 Transformers 软件包后，运行：

    ./tests/integration/setup/setup-graph.ps1
    ./tests/integration/test.ps1 -Suite graph
    ./tests/integration/torch.ps1 -Hook -Blas -Graph -Op gn
    ./tests/integration/torch.ps1 -Hook -Blas -Graph -Op sdops

-Graph 会启用 PyTorch 的 cuDNN 前端。锁定的 9.1 ABI 有 7 个后端函数和 34 种描述符。hook/src/dnn/graph.cpp 实现这些入口，持有不可变的描述符快照，按 UID 排列节点，在调用方的工作空间中分配虚拟张量，并复用每个节点的暂存空间。节点在调用方的 HIP 流上顺序执行。这不同于捕获 CUDA Graph，也不同于编译融合的 GPU 内核。

更新兼容层后，请运行 setup-graph。它需要 Ubuntu WSL g++ 及其匹配的 C++ 头文件，以及锁定版本的 ROCm hip-dev 头文件包。HIPRTC 所需的头文件部署在 rcd-graph-std 中，并以只读方式挂载。

graph 套件运行三个前向测试程序，以及 grad 和 dag。它在 R9700 上检查以下路径。

| 路径 | 范围 |
| --- | --- |
| cuDNN 卷积 | 对称填充的 2D 互相关；前向、数据梯度和滤波器梯度；分组数为 1 和 2；NCHW 和 channels-last；FP32，以及以 FP32 计算的 FP16 和 BF16 |
| 图执行 | 重排的依赖、虚拟张量、计划复用、多个输出、反向 UID 绑定、无效描述符、缺失输入和拒绝循环图 |
| 逐点操作 | 卷积 + 偏置 + ReLU，以及 ReLU、sigmoid、tanh 和 ELU 的前向与反向 |
| 矩阵与张量操作 | 以 FP32 累加的批量稠密矩阵乘法、求和约简、拼接和 reshape |
| 池化 | 整数窗口的最大池化和平均池化，前向与反向，无索引输出 |
| 归一化 | 空间 FP32 BatchNorm 的训练与反向、统计信息、训练最终确定、滑动统计量和等价的仿射梯度 |
| RNG 与信号 | 使用 rocRAND Philox、固定种子的 FP32 单位均匀分布和正态分布，本地 HIP 信号的设置与等待 |
| 元数据 | 全部 34 种描述符的生命周期，以及中间、布局和 knob 描述符的回读 |

上表只覆盖选定的组合。通用步长张量、3D 卷积、任意逐点模式、层归一化和实例归一化、注意力图、引擎调优和 JSON 计划序列化，都不在验证范围内。随机数流不保证与 NVIDIA 逐位一致。信号只在单个设备上测试过。图测试会将数值输出与 CPU 对比，并要求确实调度到了 GPU。

离线 SD 测试程序使用本地 SSUI 的 video-smoke/sd1/dreamshaper_8.safetensors 检查点，以及缓存的 stable-diffusion-v1-5/stable-diffusion-v1-5 配置和分词器。不加载安全检查器权重。这是一项使用固定风景提示词的本地测试。它以 FP32 在 CUDA 上运行 CLIP、UNet 和 VAE 解码器，使用 eager 注意力和由 CPU 设定种子的随机数生成器。

    ./tests/integration/setup/setup-sd.ps1
    ./tests/integration/torch.ps1 -Hook -Blas -Graph -Op sd

图像会写入 .local/sdout/lighthouse.png。

加上 -SdSize 512 会使用 512 x 512 分辨率和 20 个 DDIM 步骤，并写入 .local/sdout/lighthouse512.png。默认使用 256 x 256 和 12 个步骤。这两张图像都不是端到端的 FP16/BF16 基准测试。图回归测试在 16 和 320 个输入通道下覆盖了这两种低精度存储格式。

### 完整的 TensorFlow 模型

完成跨框架安装后，在 PowerShell 7 中运行以下命令。

    ./tests/integration/test.ps1 -Suite tensorflow
    ./tests/integration/setup/setup-assets.ps1 -Set imagenet
    ./tests/integration/test.ps1 -Suite tensorflow -ImageNet

第一条命令检查使用 VALID 和 SAME 填充的最大池化与平均池化、softmax、约简，以及标量和打包的 PTX 半精度比较。它在 CPU 和 GPU 上使用相同的 128 个 MNIST 样本，各运行五步 Keras SGD，检查梯度是否位于所要求的设备上，并将损失和最终权重与 CPU 对比。随后，它使用 8,192 个样本在 CPU 上训练三个 Keras 模型，各训练三个 epoch，并对比全部 10,000 张测试图像的推理结果。两个分类器都使用 Softmax。CNN 包含 MaxPooling2D 和 BatchNormalization。第三个模型通过 32 单元的瓶颈层重建图像。

第二条命令部署 Keras ImageNet 权重和 PyTorch Hub 的狗照片。第三条命令重新运行该套件，并运行 MobileNetV2、EfficientNetB0 和 ResNet50。如果只测试一个模型，请在安装后使用以下命令。

    ./tests/integration/torch.ps1 -Op tensorflow -Hook -Blas -Graph -ImageNet MobileNetV2

推理过程离线进行。同一个在 CPU 上初始化的 Keras 模型会分别在明确指定的 CPU 和 GPU 设备作用域下调用，并关闭软放置。ImageNet 测试程序在一个中心裁剪上检查全部 1,000 个概率和 top-1 是否一致，不测量数据集准确率。请在 .local 中查看 ops.log、tf-train.log、tensorflow-models.log，以及以各 ImageNet 模型命名的日志。

实现说明

* TensorFlow 启动器会预加载 dnn9.so。这是一个带版本号的 cuDNN 代理，依赖锁定版本的 ZLUDA 库。修改 dnn.c 或 pooling.inc 后，请使用 build-hook.ps1 -Target dnn9 -Stage 重新构建。setup-tensorflow.ps1 也会构建它。
* HIPRTC 池化内核支持在单个设备和上下文上进行 FP32 2D 前向计算。池化反向计算和混合精度池化不在此测试范围内。
* 启动器以只读方式开放 CUDA 编译器的 libdevice 目录，供 TensorFlow JIT 使用。Fatbin PTX 提取会将仅涉及寄存器的 set.eq.f16 和 set.eq.f16x2 转换为逐通道比较和浮点选择。这样，即使要运行的是不相关的 FP32 内核，含有这些指令的模块也能加载。请使用 setup-hook.ps1 重新构建，以更新翻译缓存版本。

### 在 Radeon AI PRO R9700 上进行 WSL2 跨框架检查

完成常规的 WSL、Hook、BLAS、cuDNN 和 ImageNet 测试夹具安装后，从项目根目录运行。请只使用可信的二进制文件。

```powershell
./tests/integration/setup/setup-providers.ps1
./tests/integration/test.ps1 -Suite providers
./tests/integration/tensorrt/test-trt-build.ps1
```

providers 套件会导出一次预训练的 ResNet18，并单独运行 ONNX Runtime 1.21。在关闭图优化并禁用 CPU 回退的情况下，性能分析记录的全部 49 个节点事件都使用了 CUDAExecutionProvider。该套件还会创建 TensorRT Lean 运行时。单独的构建器测试会将数 GB 的 TensorRT 10.8.0.43 软件包下载到 tmpfs，需要大量内存。它选用支持延迟加载模块的实验性 SM80 驱动兼容层，并测试引擎创建、反序列化和四个 FP32 ReLU 输入。不受支持的 tactic 可能在选择阶段失败。默认检查只覆盖单个层。请勿在常规工作负载中使用该实验性驱动。

```powershell
./tests/integration/setup/stage-tf180.ps1
./tests/integration/torch.ps1 -TFRoot -Hook -Graph -Blas -Op tensorflow
foreach ($model in 'MobileNetV2','ResNet50','EfficientNetB0') {
    ./tests/integration/torch.ps1 -TFRoot -Hook -Graph -Blas -Op tensorflow -ImageNet $model
}
```

部署需要 Python 3.11+ 和 requests，以及存放压缩层和展开后 Docker 卷的空间。它会验证 tensorflow/tensorflow:2.18.0-gpu 的锁定配置和 18 个层的哈希，并将提取出的 /usr 以只读方式叠加到 CUDA Ubuntu 载体镜像上。不会复现 OCI whiteout 和原镜像的启动设置。因此，这只验证了打包的 TensorFlow 运行时。对于一张狗照片，三个预训练分类器的最高概率类别都是 258，与 CPU 一致。

#### 实验性 TensorRT ResNet18 检查

运行 setup-providers.ps1 之后，在 PowerShell 中运行以下命令。

```powershell
./tests/integration/tensorrt/test-trt-build.ps1 -Prefix
# 使用两个 TensorRT 引擎运行完整网络
./tests/integration/tensorrt/test-trt-build.ps1 -ResNet18
```

前缀测试提取前五个 ONNX 节点，直到第一个残差块的第一个 ReLU 为止。GPU 引擎运行两个卷积、两个 ReLU 和一个最大池化。ONNX Runtime CPU 在单独的进程中提供参考值。测试会对比全部 200704 个 FP32 激活值。两种模式都在 CUDA 报告 L2 为零时使用实验性的 4 MiB 计时估计值，并且由于观测到卡死现象，将 SM80 FP32 隐式 GEMM 限制为两阶段 tactic。这些设置只作用于测试进程。完整测试在全局平均池化处拆分原始 ONNX 图。输入到残差加法的卷积输出会标记为额外输出，以避免使用不可用的融合 tactic。特征引擎使用优化级别 3，分类引擎使用级别 0。两者在同一个流上运行，共用一块设备缓冲区。测量之前和测量过程中，都会将全部 1000 个 logits 与 ONNX Runtime CPU 对比。用于诊断的 -ResNet18 -SingleEngine 路径，在分类器的 Myelin 计时阶段仍会失败。部分不受支持的候选内核会被跳过。修改翻译器后，请使用 ./tests/integration/setup/setup-hook.ps1 重新构建。对于整个模块，缓存会记住确定性的“指令不受支持”错误，直到翻译器版本或模块发生变化。

### 历史数据：复用句柄之前的 R9700 FP32 推理基准

部署好上文的 WSL Hook、BLAS、DNN、Graph、视觉、Keras 权重和 TFRoot 测试夹具后，在 PowerShell 中运行 `./tests/integration/benchmarks/bench-inference.ps1`。可以用 `-Cases pt,tf` 或 `-Cases trt` 选择单个用例。后者会将锁定版本的 3.1 GB TensorRT wheel 下载到临时内存，并在 CPU 上训练一个 784-64-10 ReLU 分类器，共三个 epoch。请为解压留出足够的内存。.local/bench-{pt,tf,trt}.log 中的日志包含一条 BENCH JSON 记录，其中有每个批次的原始样本。

| 框架与模型 | 批大小 | 中位数（ms） | P95（ms） | 图像/秒 |
|---|---:|---:|---:|---:|
| PyTorch 2.6 ResNet18 | 1 | 165.58 | 173.46 | 6.01 |
| TensorFlow 2.18 MobileNetV2 | 1 | 169.66 | 177.27 | 5.91 |
| TensorRT 10.8 MNIST MLP | 16 | 0.604 | 0.694 | 26295 |

这些历史测量采用每个用例的第二次成功运行，先预热五次，再同步运行 20 个批次。输入驻留在设备上。主机计时包含框架调度、已启用的诊断日志和输出回读。CPU 对比不计入时间。吞吐量按样本总耗时计算。每项 ImageNet 测试都重复使用同一张照片。TensorFlow 以 eager 模式运行，权重在 CPU 上创建，并严格要求在 GPU 上执行。TensorRT 先验证全部 10000 个 MNIST 测试样本（准确率 96.23%，top-1 差异为零），再对大小固定为 16 的批次计时。由于默认的 Myelin 自动调优会失败，它使用实验性的 SM80 配置、4 MiB 的 L2 估计值和构建器优化级别 0。工作负载各不相同，因此不能据此给框架排名。


### R9700 上的扩展回归测试

请使用 PowerShell 7，并准备好上述前置条件和 [QBENCH.md](../tests/integration/pytorch/QBENCH.md) 中的 Qwen 安装。可以单独运行额外用例，也可以使用组合的完整技术栈检查。每个 TensorRT 用例都会在临时容器中各自下载 3.1 GB 的 wheel。

```powershell
./tests/integration/benchmarks/bench-inference.ps1 -Cases resnet50,trt18
./tests/integration/test.ps1 -Suite qbench
# 完整技术栈，包括最初的三个用例和额外用例
./tests/integration/verify-stack.ps1 -IncludeBenchmarks
```

ResNet50 对同一张图像先以 eager 模式运行，再使用 tf.function 运行，XLA 处于关闭状态。两条路径都会验证完整的概率向量。Qwen 会写入 .local/qbench-summary.json，并检查每种精度下 math 与 Flash Attention 的贪心 token 是否一致。由于主机负载和首次使用时的编译会影响延迟，计时结果与正确性判定分开报告。Qwen 测试程序使用 QBENCH.md 中介绍的 SDPA 适配器和三次重复计时。

### ResNet 句柄复用性能分析

部署 DNN 和图 Hook 后，使用 PowerShell 7 从仓库根目录运行。

```powershell
./tests/integration/benchmarks/profile-resnet.ps1 -Matrix -TensorFlow -NativePython "C:\path\to\ROCm\python.exe"
wsl -d Ubuntu -- python3 hook/tests/check_mi_reuse.py
```

可选的原生解释器需要装有 ROCm PyTorch、torchvision、Pillow 和 NumPy。省略 -NativePython 则只运行容器用例。使用 -Matrix 时，baseline、quiet、async 和 both 都关闭句柄复用。quiet 会关闭显式启用的 MIOpen 详细日志标志。async 会取消强制的 CUDA 启动阻塞。将 both 与 reuse 对比，可以单独看出句柄改动的影响。两者仍会将每个被测输出复制回主机。默认的一对用例省略前三个对照。TensorFlow 会以 eager 模式和图模式运行 ResNet50，并使用同样的两种句柄设置。

每次测量都会在正确性检查通过后，先预热 5 次，再对 20 次批大小为 1 的前向计算计时。额外的双流检查会将八个交替使用原图和翻转图的输入与 CPU 参考结果对比。HOST_MS 记录在另外十次运行中，各叶子模块内的平均主机时间。GPU 工作可能重叠，并使同步开销在模块之间转移。这些数值不是设备内核的耗时。

DNN Hook 为每个存活的 cuDNN 上下文保留一个空闲的 MIOpen 句柄。句柄以独占方式取用，每次调用都会重新绑定当前流。销毁上下文时会丢弃空闲句柄。操作失败时会丢弃其句柄。如果 DNN Hook 导出了该句柄池，图执行也会共用它。如需使用对照路径，请加上 -NoMiReuse。Linux 生命周期测试使用桩库，检查重叠取用、上下文隔离、流重新绑定失败和销毁。
