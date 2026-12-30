#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail
source /src/lift/tools/hopper_env.sh
C=${CUTLASS_ROOT:-/src/lift/target/cutlass}
nvcc -O3 -std=c++17 -arch=sm_90a -I"$C/include" -I"$C/tools/util/include" \
    --expt-relaxed-constexpr -cubin "$C/examples/cute/tutorial/wgmma_sm90.cu" -o /out/tutorial.cubin
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror /src/lift/tests/tutorial_bench.cpp \
    -I/usr/local/cuda/include -L/usr/local/cuda/lib64/stubs -lcuda -o bench
rcd-het --ptx /out/tutorial.cubin > /out/tutorial.ptx
cuobjdump -sass /out/tutorial.cubin > listing
test "$(grep -c '^.visible .entry _Z11gemm_device' /out/tutorial.ptx)" = 2
test "$(grep -c 'st.shared.v4.b32 .*%z7' /out/tutorial.ptx)" = "$(grep -c 'UTMALDG.2D' listing)"
test "$(grep -c 'mma.sync.aligned.m16n8k16' /out/tutorial.ptx)" = 256
cuobjdump -symbols /out/tutorial.cubin >symbols
for order in NT TN; do
    major=1
    if [[ $order == TN ]]; then major=0; fi
    k=$(awk -v m="MajorE$major" '/ENTRY/ && index($4,m) {print $4}' symbols)
    test -n "$k"
    timeout 90 env LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" LD_PRELOAD="$PWD/shim.so" \
        GPU_DUMP_CODE_OBJECT=1 ./bench /out/tutorial.cubin "$k" "$order"
    for seed in 1 42 9700; do
        echo "fractional $order seed=$seed"
        timeout 90 env LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" LD_PRELOAD="$PWD/shim.so" \
            RCD_TEST_SEED="$seed" RCD_FRACTIONAL=1 RCD_CHECK_ONLY=1 ./bench /out/tutorial.cubin "$k" "$order"
    done
done
cp _code_object0000.o /out/tutorial.o

# Compile and run upstream main as well. Only launch a byte-identical
# embedded image. A waived example or missing CPU check fails the test.
nvcc -O3 -std=c++17 -arch=sm_90a -I"$C/include" -I"$C/tools/util/include" \
    --expt-relaxed-constexpr --cudart shared -L/usr/local/cuda/lib64/stubs -lcuda \
    "$C/examples/cute/tutorial/wgmma_sm90.cu" -o /out/upstream
cuobjdump -xelf all /out/upstream
for image in upstream.*.cubin; do
    if cmp -s "$image" /out/tutorial.cubin; then
        cp "$image" tutorial.cubin
        break
    fi
done
test -s tutorial.cubin
g++ -fPIC -shared -std=c++17 -O3 -march=native -Wall -Wextra -Werror \
    /src/lift/tests/tutorial_runtime.cpp -I/src/hook/include -I/usr/local/cuda/include \
    -L/usr/local/cuda/lib64/stubs -lcuda -ldl -o runtime.so
for order in NT TN; do
    args=()
    if [[ $order == TN ]]; then args=(512 256 1024 T N); fi
    timeout 90 env LD_PRELOAD="$PWD/runtime.so:$PWD/shim.so" \
        LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" /out/upstream "${args[@]}" 2>&1 | tee "$order.log"
    grep -q "$order compared=131072 errors=0" "$order.log"
    grep -q 'on 4x2 CTAs' "$order.log"
    grep -q CUTE_GEMM "$order.log"
done

# Vary only the pipeline depth in disposable copies. Exercise short K,
# partial rings and multiple phase wraps with the same driver ABI.
for depth in 2 3 4; do
    image=/out/tutorial.cubin
    if [[ $depth != 3 ]]; then
        image=/out/stage$depth.cubin
        sed -E "s/auto bP = Int< *3>/auto bP = Int<$depth>/g" \
            "$C/examples/cute/tutorial/wgmma_sm90.cu" >stage.cu
        test "$(grep -c "auto bP = Int<$depth>" stage.cu)" = 2
        nvcc -O3 -std=c++17 -arch=sm_90a -I"$C/include" -I"$C/tools/util/include" \
            --expt-relaxed-constexpr -cubin stage.cu -o "$image"
    fi
    cuobjdump -symbols "$image" >symbols
    for order in NT TN; do
        major=1
        if [[ $order == TN ]]; then major=0; fi
        k=$(awk -v m="MajorE$major" '/ENTRY/ && index($4,m) {print $4}' symbols)
        test -n "$k"
        for extent in 64 448 1024; do
            echo "depth=$depth K=$extent $order"
            timeout 90 env LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" LD_PRELOAD="$PWD/shim.so" \
                RCD_CHECK_ONLY=1 ./bench "$image" "$k" "$order" "$extent"
        done
    done
done

# Optional interleaved controls. The shim forwards the native mode only
# when the driver exports the matching capability. Each process checks C.
if [[ ${RCD_TMA_COMPARE:-0} == 1 ]]; then
    cuobjdump -symbols /out/tutorial.cubin >symbols
    for mode in sync prefix bank full full bank prefix sync sync prefix bank full; do
        (
            unset RCD_TMA_SYNC RCD_TMA_PREFIX RCD_TMA_BANK
            export RCD_GFX12_SW128=1
            if [[ $mode == sync ]]; then export RCD_TMA_SYNC=1; fi
            if [[ $mode == bank ]]; then export RCD_TMA_BANK=1; fi
            if [[ $mode == prefix ]]; then export RCD_TMA_PREFIX=1; fi
            echo "TMA comparison $mode"
            for order in NT TN; do
                major=1
                args=()
                if [[ $order == TN ]]; then major=0; args=(512 256 1024 T N); fi
                k=$(awk -v m="MajorE$major" '/ENTRY/ && index($4,m) {print $4}' symbols)
                timeout 90 env LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" LD_PRELOAD="$PWD/shim.so" \
                    ./bench /out/tutorial.cubin "$k" "$order"
                timeout 90 env LD_PRELOAD="$PWD/runtime.so:$PWD/shim.so" \
                    LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" /out/upstream "${args[@]}" 2>&1 | tee "$order.log"
                grep -q "$order compared=131072 errors=0" "$order.log"
                grep -q CUTE_GEMM "$order.log"
            done
        )
    done
fi

# Cycle instrumentation uses the test driver's private map extension only.
# It is never applied to the upstream executable or to timing runs.
if [[ ${RCD_MEASURE_TMA:-0} == 1 ]]; then
    cuobjdump -symbols /out/tutorial.cubin >symbols
    for mode in sync prefix bank full; do
        (
            unset RCD_TMA_SYNC RCD_TMA_PREFIX RCD_TMA_BANK
            export RCD_GFX12_SW128=1 RCD_TMA_CYCLES=1
            if [[ $mode == sync ]]; then export RCD_TMA_SYNC=1; fi
            if [[ $mode == bank ]]; then export RCD_TMA_BANK=1; fi
            if [[ $mode == prefix ]]; then export RCD_TMA_PREFIX=1; fi
            echo "TMA counters $mode"
            for order in NT TN; do
                major=1
                if [[ $order == TN ]]; then major=0; fi
                k=$(awk -v m="MajorE$major" '/ENTRY/ && index($4,m) {print $4}' symbols)
                timeout 90 env LD_LIBRARY_PATH="/out:$LD_LIBRARY_PATH" LD_PRELOAD="$PWD/shim.so" \
                    GPU_DUMP_CODE_OBJECT=1 ./bench /out/tutorial.cubin "$k" "$order"
            done
            cp _code_object0000.o "/out/cycles-$mode.o"
        )
    done
fi
