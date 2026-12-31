#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Run inside a fresh CUDA devel container. See lift/wmma/README.md.
set -euo pipefail
source /src/lift/tools/hopper_env.sh
C=${CUTLASS_ROOT:-/src/lift/target/cutlass}
test -s /out/libcuda.so.1
g++ -std=c++17 -O3 -march=native /src/lift/tests/cutlass_bench.cpp \
    -I/usr/local/cuda/include -L/usr/local/cuda/lib64/stubs -lcuda -o bench
for depth in 16 64; do
    f=cutlass$depth
    nvcc -O3 -std=c++17 -arch=sm_90a -I"$C/include" -I"$C/tools/util/include" \
        --expt-relaxed-constexpr -DRCD_CUTLASS_K=$depth -cubin \
        /src/lift/tests/cutlass_hopper.cu -o "/out/$f.cubin"
    cuobjdump -sass "/out/$f.cubin" >"$f.sass"
    test "$(grep -c HGMMA.64x16x16.F32 "$f.sass")" -eq "$((depth / 16))"
    k=$(cuobjdump -symbols "/out/$f.cubin" | awk '/ENTRY/ {print $4}')
    RCD_GMMA_SCALAR=1 rcd-het --ptx "/out/$f.cubin" >scalar.ptx
    rcd-het --ptx "/out/$f.cubin" >mma.ptx
    grep -q 'mma.sync.aligned.m16n8k16' mma.ptx
    timeout 60 ./bench mma.ptx "$k" "$depth"
    timeout 60 env LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" ./bench scalar.ptx "$k" "$depth"
    if test -s /out/unfused/libcuda.so.1; then
        echo "Single fragments"
        timeout 60 env LD_LIBRARY_PATH="/out/unfused:$LD_LIBRARY_PATH" LD_PRELOAD="$PWD/shim.so" \
            ./bench "/out/$f.cubin" "$k" "$depth"
    fi
    echo "Fused fragments"
    mkdir "$f"
    (cd "$f"
     timeout 60 env LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" LD_PRELOAD="$PWD/../shim.so" \
        GPU_DUMP_CODE_OBJECT=1 ../bench "/out/$f.cubin" "$k" "$depth"
     echo "Native shared operand chain"
     timeout 60 env LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" LD_PRELOAD="$PWD/../shim.so" \
        ../bench "/out/$f.cubin" "${k}__rcd_gfx12_chain_v1" "$depth"
     cp _code_object0000.o "/out/$f.o")
done
