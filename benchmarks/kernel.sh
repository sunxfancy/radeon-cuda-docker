# SPDX-License-Identifier: MPL-2.0
set -e
nvcc -O3 -arch=compute_80 -ptx k.cu
g++ -O3 "/bench/$1.cpp" -I/usr/local/cuda/include -L/usr/local/cuda/lib64/stubs \
    -lcuda -L/rcd/opt/rocm-7.2.1/lib -lhiprtc -lamdhip64 \
    -Wl,--allow-shlib-undefined -o test
timeout 60 /rcd/noble/ld-linux-x86-64.so.2 --library-path /rcd/noble:$LD_LIBRARY_PATH \
    --preload /newdrv/register.so ./test
