# Rust SM80 / SM90 lift

[English](README.md)

原生 CLI 直接读取小端 SM80 CUBIN。不带参数运行时，保留原有的 hetGPU 文本转 JSON 接口。直接解码器不依赖 Python 或 cuobjdump。如果选定的内核超出该解码器支持的形式，CLI 会运行 cuobjdump -sass -fun，先将每条指令的偏移和两个 64 位字与 CUBIN 核对，再用 Rust 将反汇编列表下降转换为 PTX。使用这种模式时，请将 cuobjdump 和 nvdisasm 放到 PATH 中。驱动兼容层直接启动 `rcd-het --worker`，由它负责 Fatbin 选择、校验、加锁和缓存。它会先调用 ptxas，再将生成的 PTX 返回给驱动 hook。

SM90 使用 `rcd-het --ptx FILE.cubin KERNEL`，需要将 cuobjdump 和 nvdisasm 加入 PATH。
Fatbin 同时包含 SM80 和 SM90 CUBIN 时优先选择 SM80。
经校验的反汇编路径支持从 0x210 开始的参数加载，以及通过从 0x208 加载的全局描述符执行 LDG/STG。
输出目标为 SM80。`--sass` 直接解码仅支持 SM80。

## SM90 GPU 回归测试

[验证脚本](tools/check_hopper.sh) 将 [17 个内核](tests/hopper.cu) 编译为一个 SM90 CUBIN，
检查实际生成的指令，拦截 `cuModuleLoad` 和 `cuTensorMapEncodeTiled`。Worker 核对反汇编、
生成 SM80 PTX 并调用 ptxas，再由 ZLUDA 执行。[CPU 参考实现](tests/hopper.cpp)
对每个内核执行 8 次，每次逐位比对全部 256 个 32 位字，包括不应改动的区域。
边界检查还会通过只含 SM90 机器码的 Fatbin 再跑一轮。

R9700 实测覆盖整数和浮点运算、循环与分支、多指针参数、含 ReLU 和选择谓词的整数 DPX、
有限 FP16 最小值与最大值、完整和部分活跃 warp 的选举、整数 warp 归约、全局原子加法，
以及 STSM x1、x2、x4 的普通与转置布局。选举选择编号最小的活跃线程。
前向分支不能跳过全局描述符加载。最后一次访问后，若无回跳再次使用描述符，允许复用该寄存器对。
PTX 头兼容且模块声明无冲突时可以省略内核名。单个不支持的入口可能导致整个模块加载失败。

### Hopper 协作指令

同一脚本还会将 [14 个内核](tests/collective.cu) 编译为 `sm_90a` CUBIN，
每个内核运行 8 次并与 [CPU 结果](tests/collective.cpp) 比对。加上 SM90 样例和 Fatbin 复测，
共启动 256 次。测试使用 CUDA 12.8.1 和通过 ZLUDA 接入的 R9700，单独构建两个相关 hook 入口。

- 双向批量复制同步执行，全局无符号 32 位加法使用原子操作。入站复制支持单生产者、
  单事务屏障、单阶段和奇偶位为零的等待。当前实现不保留异步重叠。
- Hook 为 32 位元素编码二维张量描述符，要求步长为一、无交错、无 swizzle 和 L2 提升。
  描述符复制到设备后以指针传入。内部编码与其他驱动生成的描述符及按值传递的网格常量不兼容。
  越界读取补零，越界写入跳过。
- 静态 2×1×1 Cluster 包含两个各 32 线程的 CTA。在每对块的偶数块中分阶段执行直线代码，
  分别保存寄存器和共享内存。启动时保留原始偶数网格。实测两个 Cluster 内的跨 CTA 读取。
  不支持分支分歧和动态 Cluster 维度。
- [SW128 多阶段路径](wmma/README.cn.md) 支持按值传入的二维 FP16 描述符、CTA 内屏障、部分预取、配套 gfx1201 后端的完整 32 KiB 预取与 LDS 滚动回填及未命中时的协作搬运。
- 单个 128 线程 Warp Group 使用无 swizzle 的 K-major 共享内存。FP16、BF16 和有符号 INT8 生成 `mma.sync`，E4M3 和二值 AND-popcount 保留标量路径。见 [R9700 原生 WMMA 与 CUTLASS 测试](wmma/README.cn.md)。

在已配置 ROCm/ZLUDA 运行时卷和 Docker Desktop 集成的 WSL 中，从仓库根目录运行以下命令。
脚本需要全新容器。

```bash
cargo build --locked --manifest-path lift/Cargo.toml --target-dir lift/target/linux
docker run --rm --network none --device /dev/dxg -e HSA_ENABLE_DXG_DETECTION=1 \
  -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro \
  -v "$PWD:/src:ro" --entrypoint bash nvidia/cuda:12.8.1-devel-ubuntu24.04 \
  -c 'source /src/benchmarks/env.sh; export PATH=/src/lift/target/linux/debug:$PATH; bash /src/lift/tools/check_hopper.sh'
```

### Hopper SASS 差异核对

对比 [CUDA Binary Utilities 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-binary-utilities/index.html)
表 7（Ampere 和 Ada 合表）与表 8（Hopper）的操作码列，后者多出 36 个名称。
下列清单仅反映文档差异，不能代表已支持的指令或完整的 SM80 编码差异。
CUDA 12.8 的 `sm_90` 汇编样例实际生成了 `ELECT`、`STSM.16.M88`、`UCGABAR_ARV`、
`UCGABAR_WAIT`、`UBLKCP.S.G` 和 `UTMALDG.2D`。FP16 WGMMA 样例需要
`sm_90a`，生成了 `HGMMA.64x8x16.F32` 和 `WARPGROUP` 指令。

```text
BGMMA HGMMA IGMMA QGMMA WARPGROUP WARPGROUPSET USETMAXREG
UTMACCTL UTMACMDFLUSH UTMALDG UTMAPF UTMAREDG UTMASTG
ACQBULK UBLKCP UBLKPF UBLKRED
CGAERRBAR UCGABAR_ARV UCGABAR_WAIT REDAS STAS SYNCS FENCE
ELECT ENDCOLLECTIVE PREEXIT ULEPC
LDGMC REDG STSM
VHMNMX VIADD VIADDMNMX VIMNMX VIMNMX3
```

## 离线 golden 测试

在仓库根目录运行 `cargo test --locked --manifest-path lift/Cargo.toml`。CI 使用同一条命令。这些测试不需要 GPU，也不需要 Docker、Python 或 CUDA 工具包。Cargo 需要锁定版本的依赖。

[tests/golden](tests/golden/math.gold) 中的每个文件覆盖一个主题。第一行给出用例名称和 lift 参数。输入一直持续到单独成行的 `>>>`，其后是预期结果。

```text
<<< reciprocal format=sass arch=sm80 kernel=probe args=- shared=0 expect=body
MUFU.RCP R0, R1
>>>
rcp.approx.ftz.f32 %r0, %r1;
```

所有字段都必须填写，用例名称之后的字段顺序不限。`format=sass` 接受指令，并对比 PTX 主体（`expect=body`）、完整内核（`expect=ptx`）或拒绝结果（`expect=error`）。`format=hex` 接受带注释的 SM80 字，并对比完整的 PTX。只支持 `arch=sm80`。`kernel` 指定生成的入口名称。`args` 按字节列出各参数的宽度，没有参数时写 `-`。`shared` 给出共享内存大小，单位为字节。例如，多参数用例以 `<<< multi format=hex arch=sm80 kernel=store_tid args=8,8,8,4 shared=0 expect=ptx` 开头。

- [数学](tests/golden/math.gold)、[位运算](tests/golden/bits.gold)、[谓词](tests/golden/predicates.gold)和[同步](tests/golden/synchronization.gold)用例在不使用反汇编器的情况下测试文本前端。[拒绝](tests/golden/rejections.gold)用例使用 `expect=error`，必须失败并匹配预期的诊断信息。
- [整数](tests/golden/integer.gold)、[浮点](tests/golden/floating.gold)、[控制流](tests/golden/control.gold)和[内存](tests/golden/memory.gold)用例包含完整的指令流。头部给出以字节为单位的参数宽度和共享存储大小。每一行将按文件顺序排列的 16 个字节与预期的反汇编结果对应起来。测试会先检查每条指令，再对模块做下降转换，并对比完整的 PTX。最初的 15 个指令流已与 NBAssembler 核对，其 PTX 也已用 ptxas 汇编。
- [CLI 测试](tests/cli.rs)检查内核选择、输出的确定性，以及对格式错误的二进制文件的拒绝。Golden 测试用于发现输出变化。GPU 数值测试仍单独进行。

### 指令覆盖与独立检查

SASS 分类参照 [CUDA Binary Utilities 中的 Ampere 指令表](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvidia-ampere-gpu-and-ada-instruction-set)。目标指令由 [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) 定义。文本输入使用合成的指令字来测试列表解析器，不能证明汇编器能够编码每一种输入写法。检查编码，或检查值来自机器码的立即数操作数时，请使用真实的 SM80 字。

| 主题 | 测试夹具 | 检查内容 |
| --- | --- | --- |
| 寄存器与算术 | [registers](tests/golden/registers.gold)、[arithmetic](tests/golden/arithmetic.gold) | 零寄存器、高编号寄存器和 uniform 寄存器，通道与网格索引，进位，宽乘法 |
| 逻辑与比较 | [logic](tests/golden/logic.gold)、[shifts](tests/golden/shifts.gold)、[comparison](tests/golden/comparison.gold) | LUT 操作数，移位量 0/1/31/32，有无符号，谓词组合 |
| 浮点 | [rounding](tests/golden/rounding.gold)、[conversion](tests/golden/conversion.gold) | 四种舍入模式下的加法、乘法和 FMA，FTZ 与饱和标志相互独立，窄化与打包 |
| 寻址 | [global](tests/golden/global.gold)、[shared](tests/golden/shared.gold)、[parameters](tests/golden/parameters.gold) | 有符号偏移、向量宽度、参数对齐、窄加载和最后一个参数字节 |
| Warp 与错误 | [warp](tests/golden/warp.gold)、[invalid](tests/golden/invalid.gold) | Shuffle 方向、ballot 与投票、寄存器溢出、缺失的存储和参数边界 |

列表路径还会恢复 ptxas 为标量与打包半精度运算、无符号 `dp4a`/`dp2a`、更多全局与共享原子操作、补充特殊寄存器、`tld4`、表面加载、`match.all`、`movmatrix`，以及 `mbarrier` 所用的共享 arrive 生成的 SM80 形式。往返成功表示恢复出的 PTX 能再次汇编到 SM80，本身并不等于数值等价。

这些形式的 golden 用例分别在 conversion、bits、registers、warp、synchronization、shared 和 invalid 夹具中。PATH 中有 `ptxas` 和 `cuobjdump` 时，[instruction_roundtrip.ptx](tests/instruction_roundtrip.ptx) 会检查每个恢复出的入口都能再次汇编：

```sh
cargo test --locked --manifest-path lift/Cargo.toml --test cli recovered_instruction_forms_reassemble -- --ignored --exact --nocapture
```


CPU 测试 `all_lop3_truth_tables` 解释执行所生成的布尔 PTX 子集，用两组 32 位输入检查全部 256 个查找表。它以三个输入位作为 LUT 的索引，独立计算预期的位。更新 gold 文件不会改变这项测试。

如果 PATH 中有 NVIDIA ptxas，可以选择汇编每个成功的用例，包括其内核声明。这项检查不需要 GPU，也不会更新任何测试夹具。它检查的是 PTX 能否被接受，而不是数值等价性。

```sh
cargo test --locked --manifest-path lift/Cargo.toml --bin rcd-het native::golden::assemble_successes -- --ignored --exact --nocapture
```

### 审查更改

添加一个输出为空的命名块，或者编辑输入。新的文件名主干需要在 [golden.rs](src/golden.rs) 的 `groups!` 中注册。然后在仓库根目录运行以下维护命令之一，这些命令需要手动执行。

```sh
python lift/tools/update_golden.py --file math.gold
python lift/tools/update_golden.py --all
```

更新工具会重新生成 PTX 或诊断文本，但绝不会为了匹配改动后的解码器而重写已解码的 SASS 注释。接受差异之前，请对照输入审查每一处变化的输出。刷新后对比通过，只能说明输出与新的参考结果一致。

## PTX 往返测试

[往返用例](tests/roundtrip.gold)从原始 PTX 开始。每个输出都引用 golden 文件中对应的 SM80 字和 PTX，因此只需审查一份预期的重建结果。多参数用例也在这个文件中，两个差分工具都直接从中读取 PTX。

普通的 Cargo 测试套件会重放捕获的机器指令，并在 CPU 上用独立的公式对比源 PTX 和恢复出的 PTX。16 个内核各在 256 个通道上运行，使用一组确定性序列，以及由 20 个生成的 Qwen token ID（包括 EOS）得到的第二组输入。[测试求值器](src/roundtrip.rs)只处理这里用到的 PTX 子集和输入范围，包括单个共享内存屏障。这是针对样本的回归检查，不是等价性证明，也不是 GPU 运行。

要进行全新的往返测试，请将 CUDA 12.9.86 的 ptxas 放到 PATH 中，并从仓库根目录运行。第二条命令还需要本地的 Qwen2.5-0.5B-Instruct 检查点，位于 .local/llm/model.safetensors。

```sh
cargo test --locked --manifest-path lift/Cargo.toml native::golden::roundtrip::compile -- --ignored --exact --nocapture
cargo test --locked --manifest-path lift/Cargo.toml native::golden::roundtrip::qwen_embeddings -- --ignored --exact --nocapture
```

第一条命令会汇编每个源文件，将原始代码与捕获的字节核对，对实际的 CUBIN 执行 lift，检查 PTX，然后再次汇编。其中十个用例要求内核代码段完全相同。branch、loop、matmul、BF16、select 和 multi 允许编码不同，但仍须通过数值对比。更换 ptxas 版本可能改变指令调度或寄存器分配。更新任何参考结果之前，请先审查输入的反汇编。第二条命令读取 20 个 token 位置上各自的前 256 个 BF16 元素，将其扩展为 FP32，并检查一个乘加内核。重复的 token ID 会复用嵌入行。不会存储任何权重。

## 开发者工具

请根据要排查的问题选择工具。每个文件开头都写有用途、前置条件和使用示例。

| 文件 | 适用场景 |
| --- | --- |
| [compare_sass.py](tools/compare_sass.py) | 检查某个操作码或操作数的解码结果是否与 NBAssembler 不同。 |
| [differential.py](tools/differential.py) | 将 GPU 结果与 CPU 参考结果对比，并检查冷、热两种路径。 |
| [update_golden.py](tools/update_golden.py) | 有意更改下降转换后，重新生成预期输出并审查差异。 |
| [multi 用例](tests/roundtrip.gold) | 在不使用模型的情况下，单独排查参数偏移和提前返回行为。 |
| [verify-torch.ps1](../tests/integration/pytorch/verify-torch.ps1) | 检查真实的 PyTorch 和 Transformers 工作负载是否使用原生 Worker。 |

## 构建与检查

从仓库根目录运行。离线测试请使用主机构建。

```powershell
cargo test --locked --manifest-path lift/Cargo.toml
cargo build --locked --manifest-path lift/Cargo.toml
./lift/target/debug/rcd-het.exe --sass examples/store_tid.cubin
./lift/target/debug/rcd-het.exe --ptx examples/store_tid.cubin store_tid
```

最后一个参数可选，用于在含有多个内核的 CUBIN 中选择单个入口。不指定时，每个入口都必须能够翻译。描述符路径要求显式选择内核，并会验证断言调用的重定位。它只生成 PTX 的下降转换与独立的反汇编路径是分开的。

## 在 WSL2 中使用

请先按照[运行时指南](../docs/setup.cn.md)操作。Hook 需要 **Linux x86-64** 二进制文件。请在 Ubuntu 中用 Cargo 构建，所用的 glibc 须与目标容器或已部署的 Noble 加载器兼容。Windows 和 Linux 构建请使用不同的 target 目录。

```powershell
wsl -d Ubuntu -- cargo build --release --locked --manifest-path lift/Cargo.toml --target-dir .local/lift-linux
./tests/integration/setup/setup-hook.ps1 -RustLift .local/lift-linux/release/rcd-het
./tests/integration/torch.ps1 -Hook -Lifter rust -Op vector
./tests/integration/torch.ps1 -Hook -Lifter rust -Op embedding
./tests/integration/torch.ps1 -Hook -Lifter rust -Blas -Op pos
```

对于由 [build_demo.py](../tools/build_demo.py) 构建的现有 [CUDA 演示程序](../tests/integration/cuda/runtime_app.cu)，请运行

```powershell
./tests/integration/run.ps1 -AutoLift -Lifter rust -AppBinary .local/app/demo nvidia/cuda:12.8.1-base-ubuntu24.04
```

Worker 在自己的进程中调用 Rust 解码器。如果内嵌的 PTX 覆盖了所有必需的入口，则优先使用它。转换失败或 ptxas 检查失败时会返回错误。NBAssembler 只用于离线对比。对 SASS 进行冷转换时，请查找 `[rcd] worker native` 和 `[rcd] lift rust`。仅有缓存命中，不能证明进行了新的转换。缓存文件加锁 API 需要 Rust 1.89+。

## Worker 存储

Linux 兼容层通过私有的 memfd 传递每个模块，Worker 以 fd 3 继承它，并通过同一个描述符写回 PTX。CUDA 工具使用 /dev/shm（tmpfs）上的私有目录，转换返回时会将其删除。WSL 启动脚本将共享内存上限设为 512 MiB。如果 tmpfs 缺失或已满，转换会失败，不会回退到磁盘。内存紧张时，Linux 可能会将这些内存页换出。

缓存命中时，会直接读取带校验和的条目，无需加锁。未命中时，Worker 会锁定缓存目录，重新检查该条目，并通过原子重命名发布最终的摘要和 PTX。同一个卷上不同的冷键会相互等待。在 Linux 上不会为每个键创建锁文件。GPU 软件栈可能需要可写的 /tmp。对于只读镜像，请将 /tmp 挂载为 tmpfs，并为应用提供可写的主目录。

## 复现对比

两个脚本都可以在 Windows 和 Linux 上从任意目录运行。它们需要 ptxas、cuobjdump 和 nvdisasm，这些工具应位于 PATH 或 .local/bin 中。在 Linux 上还会搜索 .local/hook/bin，setup-hook.ps1 会将 Linux 工具部署到那里。GPU 套件还需要 GCC（Windows 上通过 WSL 使用）、已部署的 hook、运行时卷、锁定版本的 NVIDIA 基础镜像，以及适用于主机系统的 nvFatbin 库：

```sh
python -m pip install --target .local/fat --no-deps nvidia-nvfatbin-cu12==12.9.82
```

如果 Windows 和 WSL 共用同一份源码检出，请将 Linux wheel 安装到 .local/fat-linux。在 Linux 上，如果没有 python 命令，请使用 python3。

```sh
python -B lift/tools/compare_sass.py
python -B lift/tools/compare_sass.py path/to/sm80.cubin
python -B lift/tools/differential.py
```

除非指定了 CUBIN 文件，否则 compare_sass.py 会自行构建测试夹具。它在 Cargo 的 target 目录中查找 rcd-het，也可以用 `--tool` 选择其他构建。differential.py 在 WSL2 下将 /dev/dxg 传给容器，在原生 Linux 上则传递 /dev/kfd 和 /dev/dri。它的 `--hook`、`--image`、`--volume` 和 `--distro` 选项可以替换参考机器上使用的名称。记录的结果来自 Windows 和 WSL2。原生 Linux 的 GPU 路径尚未在硬件上运行过。

第一项测试在解析标签、常量别名和操作数复用提示之后，对比 PC 和解码后的指令。第二项测试生成全新的 CUBIN，并在使用一次性缓存的容器中，将每个输出字与 CPU 参考结果核对。它还会测试压缩和未压缩的 Fatbin，每个都包含两个入口点。

### R9700 验证范围

- 15 个内核、512 个指令槽（包括填充）与参考反汇编一致。这里统计的是指令槽，不是不同操作码的数量。
- 46 项 GPU 检查通过，每项包含 256 个字。其中有 14 项离线 NBAssembler 参考、17 次 Rust 转换（包括两个 Fatbin）和 15 次缓存命中。立即数 FADD.FTZ 测试夹具的 GPU 对比只有 CPU 参考结果，因为 NBAssembler 会拒绝这种下降转换。
- Clang 注册演示程序通过了四次启动。PyTorch 2.6 CUDA 12.4 在严格 Rust 转换下通过了向量加法和 embedding 测试。
- 在 R9700 上，严格 Rust 模式使用 CUDA 版 PyTorch 2.6.0+cu124 通过了全部 17 组 PyTorch 算子测试，共进行 39 次冷 Rust 转换。测试程序覆盖 cast、compare、index、triu、warp、rms、cat、pos、argmax、silu、softmax、rope、padding、isin、stop、kv 和 trig。
- Qwen2.5-0.5B-Instruct（494,032,768 个参数）以 FP32 运行了 Transformers 的 `model.generate()` 路径，使用 eager 注意力和贪心解码。对于默认提示词，CPU 和 GPU 都生成了 [68990, 151645]，包括 EOS。第二个提示词生成了从一到十的中文数字。全部 20 个 token 都一致，包括 EOS。那次运行使用了隔离的运行器和 53 次 Rust 转换。模型和分词器文件都保留在本地。

### 不使用 NBAssembler 运行

请准备好 [torch.ps1](../tests/integration/torch.ps1) 使用的锁定版本 PyTorch 镜像、BLAS 卷和本地 Qwen 文件。从仓库根目录运行。

```powershell
./tests/integration/pytorch/verify-torch.ps1 -Suite operators
./tests/integration/pytorch/verify-torch.ps1 -Suite qwen -NewTokens 32 -Question "请按顺序写出从一到十的中文数字，用逗号分隔。"
```

省略 `-Suite` 会先运行算子测试，再运行 Qwen。传入 `-HookRoot` 可以选择另一个已部署的 Linux hook 目录。每个进程都会获得一个空的 tmpfs 翻译缓存。只会挂载驱动兼容层、版本清单、Rust CLI 和 CUDA 工具，不会挂载 nb_lift.py 和 vendor 目录。运行器会检查设备名称、成功的 Rust 转换、退出状态和测试程序的结果。每个测试程序都会在唯一的 .local/lift-check-* 路径下写入单独的日志。

这些结果适用于已测试的形状和锁定版本的 SM80 二进制文件。CUDA 的 warp 重汇聚、内存顺序、设备调用约定和错误路径只得到了部分建模。部分由编译器生成的错误调用会下降转换为 PTX trap。不同的编译器版本、dtype 和更大的多基本块工作负载需要重新对比。离线的 NBAssembler 参考不是运行时的回退方案。
