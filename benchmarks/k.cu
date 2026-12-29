// SPDX-License-Identifier: MPL-2.0 AND BSD-3-Clause
// Reduction adapted from vetter/shoc 00b25e2751dde4f1d7c595cadbb7fdb0873257b0.
// See SHOC-LICENSE.txt.
extern "C" __global__ void tiny(float *x) { x[threadIdx.x] += 1.f; }
using T = float;
#define blockSize 256
extern "C" __global__ void reduce(const T *__restrict__ g_idata,
                                  T *__restrict__ g_odata,
                                  const unsigned int n) {

  const unsigned int tid = threadIdx.x;
  unsigned int i = (blockIdx.x * (blockDim.x * 2)) + tid;
  const unsigned int gridSize = blockDim.x * 2 * gridDim.x;

  // Shared memory will be used for intrablock summation
  // NB: CC's < 1.3 seem incompatible with the templated dynamic
  // shared memory workaround.
  // Inspection with cuda-gdb shows sdata as a pointer to *global*
  // memory and incorrect results are obtained.  This explicit macro
  // works around this issue. Further, it is acceptable to specify
  // float, since CC's < 1.3 do not support double precision.

  volatile __shared__ float sdata[256];
  sdata[tid] = 0.0f;

  // Reduce multiple elements per thread
  while (i < n) {
    sdata[tid] += g_idata[i] + g_idata[i + blockSize];
    i += gridSize;
  }
  __syncthreads();

  // Reduce the contents of shared memory
  // NB: This is an unrolled loop, and assumes warp-syncrhonous
  // execution.
  if (blockSize >= 512) {
    if (tid < 256) {
      sdata[tid] += sdata[tid + 256];
    }
    __syncthreads();
  }
  if (blockSize >= 256) {
    if (tid < 128) {
      sdata[tid] += sdata[tid + 128];
    }
    __syncthreads();
  }
  if (blockSize >= 128) {
    if (tid < 64) {
      sdata[tid] += sdata[tid + 64];
    }
    __syncthreads();
  }
  if (tid < warpSize) {
    // NB2: This section would also need __sync calls if warp
    // synchronous execution were not assumed
    if (blockSize >= 64)
      sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32)
      sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16)
      sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8)
      sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4)
      sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2)
      sdata[tid] += sdata[tid + 1];
  }

  // Write result for this block to global memory
  if (tid == 0) {
    g_odata[blockIdx.x] = sdata[0];
  }
}
