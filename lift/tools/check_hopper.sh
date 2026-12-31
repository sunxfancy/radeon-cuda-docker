#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Only inside a fresh CUDA 12.8 devel container. No installed hook or cache.
set -euo pipefail
source /src/lift/tools/hopper_env.sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror /src/lift/tests/hopper.cpp \
    -I/usr/local/cuda/include -L/usr/local/cuda/lib64/stubs -lcuda -o test
nvcc -std=c++17 -arch=sm_90 -cubin /src/lift/tests/hopper.cu -o h.cubin
cuobjdump -sass h.cubin >h.sass
for op in VIADD VIADDMNMX VIMNMX VIMNMX3 VHMNMX ELECT STSM REDUX REDG; do
    grep -qw "$op" h.sass || { echo "Missing SASS coverage for $op" >&2; exit 1; }
done
for k in bounds pointers floating election masked simd relu compare halfmin \
         reduction reduce_ops matrix{1,2,4} transpose{1,2,4}; do
    timeout 45 env LD_PRELOAD="$PWD/shim.so" ./test "$k" h.cubin
done
# Package only native machine code, so an embedded PTX fallback cannot mask a failure.
fatbinary --create=h.fatbin --image=profile=sm_90,file=h.cubin
timeout 45 env LD_PRELOAD="$PWD/shim.so" ./test bounds h.fatbin

# Hopper architecture-specific instructions require the 90a target.
g++ -std=c++17 -O2 -Wall -Wextra -Werror /src/lift/tests/collective.cpp \
    -I/usr/local/cuda/include -L/usr/local/cuda/lib64/stubs -lcuda -o collective
nvcc -std=c++17 -arch=sm_90a -cubin /src/lift/tests/collective.cu -o collective.cubin
cuobjdump -sass collective.cubin >collective.sass
for op in UBLKCP UBLKRED UTMASTG UTMALDG SYNCS UCGABAR_ARV UCGABAR_WAIT \
          HGMMA IGMMA BGMMA QGMMA WARPGROUP; do
    grep -qw "$op" collective.sass || { echo "Missing SASS coverage for $op" >&2; exit 1; }
done
for k in bulk bulk_reduce inbound tensor tensor_in cluster gemm bf16 int8mm fp8mm binarymm accumulate pairbf pairs8; do
    timeout 45 env LD_PRELOAD="$PWD/shim.so" ./collective "$k"
done
