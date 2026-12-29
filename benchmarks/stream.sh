# SPDX-License-Identifier: MPL-2.0
set -e
cd /tmp
export LD_LIBRARY_PATH=/newdrv:/rcd/zluda:/rcd/opt/rocm-7.2.1/lib:/rcd/opt/rocm/lib:/usr/lib/wsl/lib:/rcd/deps:$LD_LIBRARY_PATH
ls /rcd/opt/rocm-7.2.1/lib/libhiprtc.so
echo 'using T=float;
#define startScalar (0.4)' > k.cu
sed -n '/^__global__ void copy_kernel/,/^}/p; /^__global__ void mul_kernel/,/^}/p; /^__global__ void add_kernel/,/^}/p; /^__global__ void triad_kernel/,/^}/p; /^__global__ void nstream_kernel/,/^}/p' /src/src/cuda/CUDAStream.cu | sed 's/^__global__/extern "C" __global__/;s/\r$//' >> k.cu
cat >> k.cu <<'EOF'
extern "C" __global__ void compute_kernel(float *a,float *b,float *c,size_t n){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 float x=a[i], y=b[i];
 #pragma unroll 16
 for(int j=0;j<512;j++) x=fmaf(x,0.999f,y);
 c[i]=x;
}
EOF
bash /bench/kernel.sh stream
