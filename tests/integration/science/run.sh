#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Mount PolyBench/GPU under /poly and NVIDIA cuda-samples under /samples.
set -eu
work=$(mktemp -d)
cd "$work"
cp -r /poly/{common,CUDA} .
# Smaller square grids and short time series for a smoke run.
sed -Ei 's/^(# *define +(N|NI|NJ|NK|NL|NM|NX|NY|M) +)[0-9]+[[:space:]]*$/\1256/;s/^(# *define +(TMAX|TSTEPS) +)[0-9]+[[:space:]]*$/\110/' CUDA/*/*.cuh
sed -i '/float percentDiff(double val1, double val2)/,+1 { /{/a\    if (!isfinite(val1) || !isfinite(val2)) return 1e9;
}' common/polybenchUtilFuncts.h
grep -q 'isfinite(val1)' common/polybenchUtilFuncts.h
sed -Ei 's/^(\s*)(cuda[A-Za-z]+\(.*\));/\1if (\2 != cudaSuccess || cudaGetLastError() != cudaSuccess) { fprintf(stderr, "CUDA failure at line %d\\n", __LINE__); exit(2); }/' CUDA/*/*.cu
failed=0
for name in ATAX BICG MVT GEMM 2MM 3MM SYRK SYR2K GESUMMV 2DCONV 3DCONV JACOBI1D JACOBI2D FDTD-2D BlackScholes binomialOptions fastWalshTransform quasirandomGenerator; do
    echo "=== $name ==="
    if [[ -d CUDA/$name ]]; then
        sources=(CUDA/"$name"/*.cu)
        pattern='Non-Matching .* Percent: 0$'
    else
        dir=/samples/Samples/5_Domain_Specific/$name
        sources=("$dir"/*.cu "$dir"/*.cpp)
        pattern='(Test passed|Result = PASS|Test PASSED)'
        if [[ $name == quasirandomGenerator ]]; then
            pattern='L1 norm:'
        fi
    fi
    if nvcc -O2 -Wno-deprecated-declarations -arch=compute_80 -code=compute_80 -I/samples/Common "${sources[@]}" -o "$name" &&
       timeout -k 5 120 "./$name" >log 2>&1 && grep -Eiq "$pattern" log &&
       { [[ $name != quasirandomGenerator ]] ||
         awk '/L1 norm:/ && $3 ~ /^[0-9.]+E[-+][0-9]+$/ && $3+0 < 1e-6 {n++} END {exit n!=2}' log; }; then
        echo PASS
    else
        echo FAIL
        failed=1
    fi
    if [[ -f log ]]; then tail -12 log; rm log; fi
done
exit "$failed"
