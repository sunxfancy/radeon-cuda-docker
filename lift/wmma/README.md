# Hopper GMMA on R9700

Lift splits 64 rows across four wave32 groups and emits PTX MMA per eight columns. The optional ZLUDA backend exchanges registers across lanes to match the gfx1201 16×16 WMMA layout and combines two independent N=8 operations sharing A into one N=16 tile. Unpaired operations extract eight columns. FP16 and BF16 accumulate in FP32. Signed INT8 uses two K=16 operations per K=32. E4M3 and binary operations retain scalar lowering. See [AMD RDNA 4 matrix layout](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/).

## Reproduction

Run from the repository root in WSL with the Docker volume in the lift README, a separate ZLUDA tree with submodules and build prerequisites, and matching clang++, llvm-dis and llvm-as. Start with clean bitcode each time. prepare.py rewrites both modules, llvm_zluda/src/compile.rs and zluda/src/lib.rs. Change the build identifier for new variants to isolate caches. This library affects all matching MMA calls in the process. Tests load it inside a disposable container and leave the installed runtime intact.

```bash
# Z = disposable ZLUDA caa2cea checkout, LLVM_BIN = matching LLVM 24 bin directory
mkdir -p lift/target/wmma
git clone --branch v3.8.0 --depth 1 https://github.com/NVIDIA/cutlass.git lift/target/cutlass
python3 lift/wmma/prepare.py "$Z" "$LLVM_BIN"
(cd "$Z" && VERGEN_GIT_SHA=caa2cea-wmma21 cargo build --release --locked -p zluda)
cp "$Z/target/release/libnvcuda.so" lift/target/wmma/libcuda.so.1
bash lift/wmma/check.sh
```

For the paired comparison, run prepare.py with `--unfused` in a second clean tree, build with `caa2cea-wmma4-base`, copy its library to `lift/target/wmma/unfused/libcuda.so.1` and rerun check.sh. It tests both versions and verifies fused machine code with llvm-objdump-21.

## Measurement scope

CUDA 12.8 compiled a custom CUTLASS device_kernel using CuTe gemm and SM90_64x16x16_F32F16F16_SS. Inputs for 4096 independent matrices were prepacked in Layout_K_INTER. All 4,194,304 outputs per K passed against CPU double accumulation rounded to FP32 with tolerance 2e-5 + 2e-5 × |reference|. One isolated run used 20 warmups followed by 21 GPU event samples of 100 launches each. Medians exclude packing, transfers and initial loading.

| K | Stock MMA µs | Scalar µs | WMMA µs | Fused µs | Fused TFLOP/s | Max abs error | WMMA |
|---|---|---|---|---|---|---|---|
|16|19.457|23.178|26.087|22.059|6.084|3.815e-6|2 → 1|
|64|53.990|60.600|56.683|49.942|10.750|2.289e-5|8 → 4|

K=16 fluctuated and remained slower than stock ZLUDA. K=64 beat stock. Scalar PTX used RCD_GMMA_SCALAR=1. Both WMMA builds loaded the same CUBIN through the module hook.

## Upstream wgmma_sm90.cu

The [test](../tools/check_tutorial.sh) compiles the unchanged CUTLASS v3.8.0 example with CUDA 12.8.1 and compares the embedded image byte for byte with the standalone CUBIN. A test bridge reports virtual SM90 to main, forwards tensor maps and launches, and checks the first result on CPU. Both original entries retain all 11 arguments, a 4×2 grid and 128 threads per block. The lifter does not match tutorial names or code digests.

The [pipeline](../src/pipeline.rs) decodes 2D FP16 TMA, transaction bytes, barrier phases and HGMMA.64x64x16.F16 descriptors. Contiguous tensor dimensions must be multiples of 64. Transfers span 64 elements across a multiple of eight rows. Each barrier queues up to 32 transfers. Sources must remain stable. Access is CTA-local. Results round to FP16 every K=16. Bitwise equivalence to Hopper for arbitrary inputs is unverified.

### Overlapping a 32 KiB stage

Use the matching gfx1201 backend with `RCD_GFX12_SW128=1`. The hook checks the `rcd_gfx12_sw128_v4` export. The emitted PTX uses a private operand layout and requires this backend. Each lane looks up one page per 16×16 operand tile with page-relative SW128 XOR. Disjoint repeated accumulators with no intermediate reads convert layouts only at the group boundaries.

Full lookahead requires a prefilled contiguous ring, a single release and refill site, and at least 16 HGMMA instructions. Equal-height records must cover exactly 256 rows of 128 bytes with X aligned to eight FP16 elements. The CTA cooperatively loads the first stage. In steady state each thread fetches 16 vectors of 16 bytes for the next stage, totaling 128 × 16 × 16 = 32,768 bytes. When four disjoint accumulator groups recur across four K16 slices, the CTA synchronizes after the last read and refills 8 KiB at a time. NT reuses whole pages and TN reuses SW128-mapped 32-byte intervals within rows. Prefetch storage drops from 64 to 16 words per thread. NT aligns LDS pages to 1024 bytes so row deltas XOR directly into final addresses. Loop-private accumulators retain WMMA layout and return to SASS order via retired LDS on exit. Each WMMA overwrites its own FP32 accumulator. Results round to nearest even in FP16 after each K16. Empty inline assembly with tied operands keeps the values packed until the next expansion to limit live FP32 tiles.

Before each 8 KiB refill, each wave checks accumulated descriptor, page and prefetch faults for four HGMMA operations. Invalid addresses are masked before loads. NT clears the table after the final reads and publishes mappings between release barriers. TN alternates two 1 KiB tables, increasing static LDS from 42240 to 43264 bytes. The first K16 slice clears the spare table. Existing barriers separate clearing from population during the final slice, so release only switches the table pointer. Thread zero reads barrier state early. Hits combine alignment and transaction checks. Misses clear speculative mappings and rebuild from the actual queue. Tests check SGPR and VGPR spills and scratch accesses in both timed and instrumented rolling code.

TN reuses loaded A and B fragments within one K16 slice. For the traversal A0B0, A0B1, A1B1, A1B0, adjacent pairs share A, the middle products share B1 and the last product can reuse the saved B0. A full 64-bit descriptor mismatch falls back to page lookup and LDS load. With all hits the path requires 10 instead of 20 sixteen-byte operand loads per thread per K16. This is a path count, not a measured LDS transaction count. No cached fragment survives refill.

Run `RCD_TMA_COMPARE=1 bash lift/wmma/check.sh` to interleave synchronous, 3 KiB prefix, full register bank and rolling variants. Each driver test takes the median of 11 GPU event batches of ten launches. Separate instrumented builds read HW_REG_SHADER_CYCLES_LO. Compute includes prefetch, barriers and rolling refill. Cycles alone cannot establish complete latency hiding.

The script enables rolling with `RCD_TMA_ROLL=1`. Set `RCD_TMA_BANK=1` to force full register staging. The R9700 comparison uses three-run upstream main medians and 3136 steady-state stage samples per layout, full bank → rolling.

| 512×256×1024 | main (ms) | GPU event (µs) | shader cycles |
|---|---:|---:|---:|
| NT | 0.5774 → 0.2656 | 464.698 → 208.841 | 72848 → 32586 |
| TN | 0.5341 → 0.1865 | 440.841 → 140.103 | 45088 → 15734 |

Rolling NT/TN use 87/94 SGPRs and 239/204 VGPRs (90/98 and 247/203 with instrumentation). Neither build spills either register class or accesses scratch. Fractional inputs use integers in [-15,15] divided by 16 with seeds 1, 42 and 9700. All 786432 outputs matched the CPU reference rounded once per K16.

Six interleaved runs per version on the same CUBIN compared the previous TN double table with fragment reuse enabled. Median GPU event time was 148.777 → 130.497 µs and upstream main took 205.20 → 182.65 µs. Each run sampled 3136 steady-state stages. Median compute and refill cycles changed from 16231.5 to 15176, stage totals from 16759.5 to 15713 and wait from 699 to 696. Publication remained at 100. The static ds_load instruction count fell from 314 to 252.

### Instruction-based HGMMA chains

The [general lowering](../src/collective.rs) emits an additional `__rcd_gfx12_chain_v1` entry for matching SM90a kernels. Selection depends on instructions and register use. Supported chains use unswizzled K-major shared tiles, 64×16×16 FP16 or BF16 inputs and FP32 accumulation. The first product clears eight registers and subsequent products reuse them. Branches, intermediate result access, mixed types and unsupported operations disqualify the optimization. Each lane reads the hardware layout directly from shared memory. Only the last product converts back to SASS register order.

Public entries retain their behavior. The R9700 test programs explicitly select the new entry after checking for the driver export `rcd_gfx12_chain_v1`. check_cutlass.sh compares both entries of the same CUBIN. Set `RCD_TEST_CHAIN=1` with the matching runtime in check_hopper.sh for FP16 and BF16 tests. One run with 4096 independent CUTLASS matrices passed the above tolerances for all 4194304 outputs per row.

| K | Fused µs | Native chain µs | TFLOP/s | ds_bpermute |
|---|---|---|---|---|
|16|23.593|17.566|7.641|16 → 8|
|64|49.897|36.283|14.797|88 → 8|
