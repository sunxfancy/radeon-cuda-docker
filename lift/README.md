# Rust SM80 / SM90 lift

[中文](README.cn.md)

The native CLI reads a little-endian SM80 CUBIN directly. With no arguments
it retains the original hetGPU text-to-JSON interface. The direct decoder has
no Python or cuobjdump dependency. For a selected kernel outside that
decoder's supported forms, the CLI runs cuobjdump -sass -fun and checks
every instruction offset and both 64-bit words against the CUBIN before
lowering the listing to PTX in Rust. Put cuobjdump and nvdisasm on PATH
for that mode. The driver shim launches `rcd-het --worker` directly for
Fatbin selection, validation, locking and caching. It calls ptxas before
returning generated PTX to the driver hook.

For SM90, run `rcd-het --ptx FILE.cubin KERNEL` with cuobjdump and nvdisasm on PATH.
The worker prefers SM80 over SM90
when choosing between CUBINs. The verified listing path handles parameter loads
starting at 0x210 and LDG/STG through a verified global descriptor at
0x208. Output targets SM80. Direct `--sass` decoding is SM80-only.

## SM90 GPU regression

[The GPU check](tools/check_hopper.sh) builds [17 kernels](tests/hopper.cu) as one
SM90 CUBIN, verifies SASS opcode coverage, and interposes `cuModuleLoad` and
`cuTensorMapEncodeTiled`. The worker checks the listing, emits SM80 PTX and runs
ptxas. ZLUDA executes the result. The [CPU reference](tests/hopper.cpp) compares
all 256 words after each of eight launches per kernel, including untouched
memory. The bounds case also runs from a Fatbin containing only the SM90 image.

The R9700 run covered integer and floating-point loops and branches, pointer
parameters, packed integer DPX including ReLU and selection predicates,
finite FP16 min/max, full and partial warp election, integer warp reductions,
global atomic addition, and normal and transposed STSM x1/x2/x4. Election
chooses the lowest active lane. A forward branch must not bypass the global descriptor load.
Its registers can be reused after the last access if no back edge returns to it.
Omit the kernel name for modules with compatible PTX headers and no conflicting
module declarations. An unsupported entry can prevent whole-module loading.

### Hopper collectives

The same script assembles [14 additional kernels](tests/collective.cu) for
`sm_90a` and compares eight launches of each against [CPU results](tests/collective.cpp).
Together with the SM90 cases and the Fatbin rerun this gives 256 launches.
The test uses CUDA 12.8.1 and the R9700 via ZLUDA. It builds the two relevant
hook entry points in isolation.

- The [multi-stage SW128 path](wmma/README.md) supports by-value 2D FP16 maps, CTA-local barriers, partial lookahead, full 32 KiB lookahead with rolling LDS refill on the paired gfx1201 backend and cooperative copies on misses.
- Bulk copy runs synchronously in both directions. Global unsigned 32-bit add
  uses atomic operations. The inbound path models one producer, one transaction
  barrier, one phase and a parity-zero wait. No async overlap is preserved.
- The hook encodes a device-resident 2D map for 32-bit elements with unit steps,
  no interleave or swizzle and no L2 promotion. Pass its device pointer. The
  private encoding is incompatible with maps from another driver and with
  by-value grid constants. Loads zero-fill and stores skip out-of-bounds elements.
- A static 2×1×1 cluster with two 32-thread CTAs executes straight-line phases
  on the even block of each pair, using separate register and shared-memory
  regions. Launch the original even grid. Tests cover peer reads across
  two clusters. Divergent phases and dynamic cluster dimensions are unsupported.
- One 128-thread warpgroup operates on unswizzled K-major shared tiles. FP16, BF16 and signed INT8 emit `mma.sync`. E4M3 and binary AND-popcount retain scalar lowering. See [native WMMA and CUTLASS on R9700](wmma/README.md).

Run from the repository root in WSL with the existing ROCm/ZLUDA runtime
volume and Docker Desktop integration. The script needs a fresh container.

```bash
cargo build --locked --manifest-path lift/Cargo.toml --target-dir lift/target/linux
docker run --rm --network none --device /dev/dxg -e HSA_ENABLE_DXG_DETECTION=1 \
  -v /usr/lib/wsl/lib:/usr/lib/wsl/lib:ro -v rcd-wsl-721-zluda-caa2cea:/rcd:ro \
  -v "$PWD:/src:ro" --entrypoint bash nvidia/cuda:12.8.1-devel-ubuntu24.04 \
  -c 'source /src/benchmarks/env.sh; export PATH=/src/lift/target/linux/debug:$PATH; bash /src/lift/tools/check_hopper.sh'
```

### Hopper SASS audit

Comparing the opcode columns in tables 7 (Ampere/Ada combined) and 8 (Hopper)
of [CUDA Binary Utilities 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-binary-utilities/index.html)
gives 36 additional names. This is a documentation delta, not a support list
or a complete SM80 encoding comparison. CUDA 12.8 assembly probes for
`sm_90` produced `ELECT`, `STSM.16.M88`, `UCGABAR_ARV`, `UCGABAR_WAIT`,
`UBLKCP.S.G` and `UTMALDG.2D`. The FP16 WGMMA probe required `sm_90a`
and produced `HGMMA.64x8x16.F32` and `WARPGROUP` instructions.

```text
BGMMA HGMMA IGMMA QGMMA WARPGROUP WARPGROUPSET USETMAXREG
UTMACCTL UTMACMDFLUSH UTMALDG UTMAPF UTMAREDG UTMASTG
ACQBULK UBLKCP UBLKPF UBLKRED
CGAERRBAR UCGABAR_ARV UCGABAR_WAIT REDAS STAS SYNCS FENCE
ELECT ENDCOLLECTIVE PREEXIT ULEPC
LDGMC REDG STSM
VHMNMX VIADD VIADDMNMX VIMNMX VIMNMX3
```

## Offline golden tests

Run `cargo test --locked --manifest-path lift/Cargo.toml` from the repository
root. CI uses the same command. These tests require neither a GPU nor
Docker, Python or the CUDA toolkit. Cargo needs the locked dependencies.

Each file in [tests/golden](tests/golden/math.gold) covers one topic.
The first line names the case and supplies the lift parameters. The input
runs until a standalone `>>>` line. The expected result follows it.

```text
<<< reciprocal format=sass arch=sm80 kernel=probe args=- shared=0 expect=body
MUFU.RCP R0, R1
>>>
rcp.approx.ftz.f32 %r0, %r1;
```

Every field is required. Their order after the case name is flexible.
`format=sass` accepts instructions and compares the PTX body (`expect=body`),
the full kernel (`expect=ptx`) or a rejection (`expect=error`).
`format=hex` takes annotated SM80 words and compares full PTX.
Only `arch=sm80` is supported. `kernel` names the generated entry.
`args` lists argument widths in bytes, or `-` for no arguments.
`shared` gives the shared memory size in bytes. For example, the multi-argument
case starts with `<<< multi format=hex arch=sm80 kernel=store_tid args=8,8,8,4 shared=0 expect=ptx`.

- [Math](tests/golden/math.gold), [bits](tests/golden/bits.gold),
  [predicates](tests/golden/predicates.gold) and
  [synchronization](tests/golden/synchronization.gold) exercise the text
  frontend without a disassembler. [Rejections](tests/golden/rejections.gold)
  use `expect=error` and must fail and match the expected diagnostic.
- [Integer](tests/golden/integer.gold), [floating point](tests/golden/floating.gold),
  [control flow](tests/golden/control.gold) and [memory](tests/golden/memory.gold)
  contain full instruction streams. The header gives argument widths in
  bytes and shared storage size. Each row pairs 16 bytes in file order with
  the expected disassembly. The test checks each instruction before lowering
  the module and comparing the full PTX. The initial 15 streams were checked
  against NBAssembler and the PTX was assembled with ptxas.
- [CLI tests](tests/cli.rs) check selection, deterministic output and rejection
  of malformed binaries. Golden tests detect output changes. GPU numerical
  tests remain separate.

### Instruction coverage and independent checks

The [Ampere instruction table in CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvidia-ampere-gpu-and-ada-instruction-set)
guides the SASS categories. The [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
defines the target instructions. Text inputs exercise the listing parser
with synthetic instruction words. They do not establish that an assembler
can encode every input spelling. Use real SM80 words for encoding checks
or immediate operands whose value comes from the machine code.

| Topic | Fixtures | What to check |
| --- | --- | --- |
| Registers and arithmetic | [registers](tests/golden/registers.gold), [arithmetic](tests/golden/arithmetic.gold) | Zero, high and uniform registers, lane and grid indices, carries, wide multiply |
| Logic and comparisons | [logic](tests/golden/logic.gold), [shifts](tests/golden/shifts.gold), [comparison](tests/golden/comparison.gold) | LUT operands, shift counts 0/1/31/32, signedness, predicate composition |
| Floating point | [rounding](tests/golden/rounding.gold), [conversion](tests/golden/conversion.gold) | Add, multiply and FMA across four rounding modes with independent FTZ and saturation flags, narrowing and packing |
| Addressing | [global](tests/golden/global.gold), [shared](tests/golden/shared.gold), [parameters](tests/golden/parameters.gold) | Signed offsets, vector widths, argument alignment, narrow loads and the last argument byte |
| Warp and errors | [warp](tests/golden/warp.gold), [invalid](tests/golden/invalid.gold) | Shuffle direction, ballot and votes, register overflow, missing storage and argument bounds |

The listing path also recovers the SM80 forms that ptxas emits for scalar and packed half arithmetic, unsigned `dp4a`/`dp2a`, extra global and shared atomics, additional special registers, `tld4`, surface loads, `match.all`, `movmatrix`, and the shared arrive used by `mbarrier`. A successful round trip means the recovered PTX reassembles for SM80. It does not by itself prove numerical equivalence.

The golden cases for those forms live in the conversion, bits, registers, warp, synchronization, shared and invalid fixtures. With `ptxas` and `cuobjdump` on PATH, [instruction_roundtrip.ptx](tests/instruction_roundtrip.ptx) checks that each recovered entry reassembles:

```sh
cargo test --locked --manifest-path lift/Cargo.toml --test cli recovered_instruction_forms_reassemble -- --ignored --exact --nocapture
```


The CPU test `all_lop3_truth_tables` interprets the emitted Boolean PTX
subset and checks all 256 lookup tables with two sets of 32-bit inputs.
It computes the expected bit independently using the three input bits
as an index into the LUT. Updating the gold files cannot change this test.

With NVIDIA ptxas on PATH, optionally assemble every successful case
including its kernel declarations. This check needs no GPU and does not
update any fixture. It checks PTX acceptance, not numerical equivalence.

```sh
cargo test --locked --manifest-path lift/Cargo.toml --bin rcd-het native::golden::assemble_successes -- --ignored --exact --nocapture
```

### Review a change

Add a named block with an empty output or edit the input. Register a new
file stem in `groups!` in [golden.rs](src/golden.rs). Run one of these
explicit maintenance commands from the repository root.

```sh
python lift/tools/update_golden.py --file math.gold
python lift/tools/update_golden.py --all
```

The updater regenerates PTX or diagnostic text. It never rewrites decoded
SASS annotations to match a changed decoder. Review each changed output
against its input before accepting the diff. A passing comparison after a
refresh only establishes that the output matches the new reference.

## PTX round trips

[Round-trip cases](tests/roundtrip.gold) start with the original PTX. Each
output references the corresponding SM80 words and PTX in a golden file,
so there is only one expected reconstruction to review. The multi-argument
case lives in the same file and both differential tools read its PTX directly.

The ordinary Cargo suite replays the captured machine instructions and
compares source and recovered PTX on the CPU against independent formulas.
Each of 16 kernels runs on 256 lanes with a deterministic sequence and
a second input derived from 20 generated Qwen token IDs, including EOS.
The [test evaluator](src/roundtrip.rs) handles only the PTX subset and
input ranges used here, including a single shared-memory barrier. This
is a regression check on samples, not proof of equivalence or a GPU run.

For a fresh round trip, place CUDA 12.9.86 ptxas on PATH. Run from the
repository root. The second command additionally needs the local
Qwen2.5-0.5B-Instruct checkpoint in .local/llm/model.safetensors.

```sh
cargo test --locked --manifest-path lift/Cargo.toml native::golden::roundtrip::compile -- --ignored --exact --nocapture
cargo test --locked --manifest-path lift/Cargo.toml native::golden::roundtrip::qwen_embeddings -- --ignored --exact --nocapture
```

The first command assembles each source, checks the original code against
the captured bytes, lifts the actual CUBIN, checks the PTX and assembles
it again. Ten cases require identical kernel code sections. Branch, loop,
matmul, BF16, select and multi permit different encodings and still require
the numerical comparisons. Changing ptxas versions can change scheduling
or register allocation. Review the input disassembly before updating any
reference. The second command reads the first 256 BF16 elements at each
of the 20 token positions, widens them to FP32 and checks a multiply-add
kernel. Repeated token IDs reuse embedding rows. No weights are stored.

## Developer tools

Choose the tool according to the question being investigated. Each file
starts with its purpose, prerequisites and usage examples.

| File | When to use it |
| --- | --- |
| [compare_sass.py](tools/compare_sass.py) | Check whether an opcode or operand decodes differently from NBAssembler. |
| [differential.py](tools/differential.py) | Compare GPU results with CPU references and check cold and warm routing. |
| [update_golden.py](tools/update_golden.py) | Regenerate expected outputs for an intentional lowering change and review the diff. |
| [multi case](tests/roundtrip.gold) | Isolate parameter offsets and early return behavior without a model. |
| [verify-torch.ps1](../tests/integration/pytorch/verify-torch.ps1) | Check that real PyTorch and Transformers workloads use the native worker. |

## Build and inspect

Run from the repository root. Use the host build for offline tests.

```powershell
cargo test --locked --manifest-path lift/Cargo.toml
cargo build --locked --manifest-path lift/Cargo.toml
./lift/target/debug/rcd-het.exe --sass examples/store_tid.cubin
./lift/target/debug/rcd-het.exe --ptx examples/store_tid.cubin store_tid
```

The optional last argument selects a single entry in a multi-kernel CUBIN.
Without it, every entry must translate. The descriptor path requires explicit
kernel selection and validates the assertion call relocation. Its PTX-only
lowering is separate from the standalone disassembly path.

## Use in WSL2

Follow the [runtime guide](../docs/setup.md) first. The hook needs a **Linux
x86-64** binary. Build with Cargo in Ubuntu and a glibc compatible with the
target container or the staged Noble loader. Keep Windows and Linux builds
in separate target directories.

```powershell
wsl -d Ubuntu -- cargo build --release --locked --manifest-path lift/Cargo.toml --target-dir .local/lift-linux
./tests/integration/setup/setup-hook.ps1 -RustLift .local/lift-linux/release/rcd-het
./tests/integration/torch.ps1 -Hook -Lifter rust -Op vector
./tests/integration/torch.ps1 -Hook -Lifter rust -Op embedding
./tests/integration/torch.ps1 -Hook -Lifter rust -Blas -Op pos
```

For an existing [CUDA demo](../tests/integration/cuda/runtime_app.cu) built by
[build_demo.py](../tools/build_demo.py), run

```powershell
./tests/integration/run.ps1 -AutoLift -Lifter rust -AppBinary .local/app/demo nvidia/cuda:12.8.1-base-ubuntu24.04
```

The worker calls the Rust decoder in its own process. Embedded PTX takes
precedence if it covers all required entries. A failed conversion or ptxas
check returns an error. NBAssembler is available for offline comparisons only.
Look for `[rcd] worker native` and `[rcd] lift rust` on cold SASS conversions.
A cache hit alone gives no evidence of fresh conversion. Use Rust 1.89+
for the cache file locking API.

## Worker storage

The Linux shim sends each module through a private memfd inherited as fd 3.
The worker writes PTX back through the same descriptor. CUDA tools use a
private directory on /dev/shm (tmpfs), removed when the conversion returns.
The WSL launchers set a 512 MiB shared memory limit. If tmpfs is missing
or full, conversion fails without falling back to disk. Linux can swap
memory-backed pages under pressure.

Cache hits read the checksummed entry without taking a lock. On misses the
worker locks the cache directory, rechecks the entry, and publishes the
final digest and PTX by atomic rename. Different cold keys on the same
volume wait for one another. No per-key lock files are created on Linux.
The GPU stack may need a writable /tmp. For read-only images mount /tmp
as tmpfs and give the application a writable home.

## Reproduce the comparison

Both scripts run on Windows and Linux, from any directory. They need ptxas,
cuobjdump and nvdisasm on PATH or under .local/bin. Linux also searches
.local/hook/bin, where setup-hook.ps1 stages the Linux tools. The GPU suite
also needs GCC (through WSL on Windows), the staged hook, runtime volumes,
the pinned NVIDIA base image and the nvFatbin library for the host system:

```sh
python -m pip install --target .local/fat --no-deps nvidia-nvfatbin-cu12==12.9.82
```

Use .local/fat-linux as the target for the Linux wheel if Windows and WSL
share the checkout. On Linux, use python3 if there is no python command.

```sh
python -B lift/tools/compare_sass.py
python -B lift/tools/compare_sass.py path/to/sm80.cubin
python -B lift/tools/differential.py
```

compare_sass.py builds its own fixtures unless CUBIN files are given. It
looks for rcd-het in the Cargo target directory, and `--tool` selects another
build. differential.py passes /dev/dxg to the container under WSL2, or
/dev/kfd and /dev/dri on native Linux. Its `--hook`, `--image`, `--volume` and
`--distro` options replace the names used on the reference machine. The
recorded results come from Windows with WSL2. The native Linux GPU path has
not been run on hardware.

The first test compares PCs and decoded instructions after resolving
labels, constant aliases and operand reuse hints. The second generates
fresh CUBINs and checks every output word against a CPU reference in a
container with a disposable cache. It also exercises compressed and plain
Fatbins, each containing two entry points.

### R9700 validation scope

- 15 kernels and 512 instruction slots including padding matched the
  reference disassembly. This counts slots, not unique opcodes.
- 46 GPU checks passed with 256 words each. There were 14 offline NBAssembler
  references, 17 Rust conversions including two Fatbins, and 15 cache
  hits. The immediate FADD.FTZ fixture has only a CPU reference for the
  GPU comparison because NBAssembler rejects that lowering.
- The Clang registration demo passed four launches. PyTorch 2.6 CUDA 12.4
  passed vector addition and embedding with strict Rust conversion.
- Strict Rust passed all 17 PyTorch operator groups on the R9700 with
  CUDA PyTorch 2.6.0+cu124, using 39 cold Rust conversions. The probes
  cover cast, compare, index, triu, warp, rms, cat, pos, argmax, silu,
  softmax, rope, padding, isin, stop, kv and trig.
- Qwen2.5-0.5B-Instruct (494,032,768 parameters) ran the Transformers
  `model.generate()` path in FP32 with eager attention and greedy decoding.
  For the default prompt the CPU and GPU produced [68990, 151645],
  including EOS. A second prompt produced the numbers one through ten in
  Chinese. All 20 tokens matched, including EOS. That run used the isolated
  runner and 53 Rust conversions. Model and tokenizer files stay local.

### Run without NBAssembler

Prepare the pinned PyTorch image, BLAS volumes and local Qwen files used
by [torch.ps1](../tests/integration/torch.ps1). Run from the repository root.

```powershell
./tests/integration/pytorch/verify-torch.ps1 -Suite operators
./tests/integration/pytorch/verify-torch.ps1 -Suite qwen -NewTokens 32 -Question "请按顺序写出从一到十的中文数字，用逗号分隔。"
```

Omit `-Suite` to run the operators and then Qwen. Pass `-HookRoot` to
select another staged Linux hook directory. Each process gets an empty
tmpfs translation cache. Only the driver shims, version manifest,
Rust CLI and CUDA tools are mounted. Neither
nb_lift.py nor the vendor directory is mounted. The runner checks the
device name, successful Rust conversions, exit status and probe results.
Each probe writes a separate log under a unique .local/lift-check-* path.

These results apply to the tested shapes and pinned SM80 binaries. CUDA
warp reconvergence, memory ordering, device call conventions and error
paths are only partially modeled. Some compiler-generated error calls
lower to PTX trap. Different compiler versions, dtypes and larger
multi-block workloads need new comparisons. The offline NBAssembler reference is not a runtime fallback.
