// SPDX-License-Identifier: MPL-2.0
#include <cuda_fp16.h>
using U = unsigned;
#define K(name) extern "C" __global__ void name(U *p, U n)
K(bounds) {
  U i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    p[i] = (p[i] ^ i) * 3 + 7;
}
K(simd) {
  U i = threadIdx.x;
  U a = p[i], b = p[i + 32], c = p[i + 64];
  p[i] = __vadd2(a, b);
  p[i + 32] = __viaddmax_s16x2(a, b, c);
  p[i + 64] = __vimax3_u16x2(a, b, c);
  p[i + 96] = __vminu2(a, b);
  p[i + 128] = __viaddmin_u32(a, b, c);
  p[i + 160] = __vimax3_s32(a, b, c);
}
K(election) {
  U v;
  asm volatile(
      "{ .reg .pred q; elect.sync _|q, 0xffffffff; selp.u32 %0,1,0,q; }"
      : "=r"(v));
  p[threadIdx.x] = v;
}
K(reduction) {
  U i = threadIdx.x;
  U x = p[i];
  p[i + 32] = __reduce_add_sync(~0u, x);
  atomicAdd(p + 64, x);
}

K(floating) {
  U i = threadIdx.x;
  float x = __uint_as_float(p[i]);
  for (U j = 0; j < n; j++)
    x = fmaf(x, 0.5f, 1.0f);
  p[i] = __float_as_uint(x);
}
K(halfmin) {
  U i = threadIdx.x;
  __half2 *v = reinterpret_cast<__half2 *>(p);
  v[i] = __hmax2(__hmax2(v[i], v[i + 32]), v[i + 64]);
  v[i + 32] = __hmin2(v[i + 32], v[i + 64]);
}

K(masked) {
  U i = threadIdx.x;
  if (i < 7)
    return;
  U v;
  asm volatile("{ .reg .pred q; .reg .b32 leader; elect.sync leader|q, "
               "0xffffff80; selp.u32 %0,leader,99,q; }"
               : "=r"(v));
  p[i] = v;
}
K(reduce_ops) {
  U i = threadIdx.x;
  U x = p[i];
  p[i + 32] = __reduce_min_sync(~0u, x);
  p[i + 64] = __reduce_max_sync(~0u, x);
  p[i + 96] = __reduce_and_sync(~0u, x);
  p[i + 128] = __reduce_or_sync(~0u, x);
  p[i + 160] = __reduce_xor_sync(~0u, x);
  p[i + 192] = __reduce_min_sync(~0u, int(x));
  p[i + 224] = __reduce_max_sync(~0u, int(x));
}
extern "C" __global__ void pointers(U *out, U n, const U *a, const U *b) {
  U i = threadIdx.x + blockDim.x * blockIdx.x;
  if (i < n)
    out[i] = a[i] + b[i];
}

K(relu) {
  U i = threadIdx.x;
  U a = p[i], b = p[i + 32], c = p[i + 64];
  p[i] = __viaddmin_s16x2_relu(a, b, c);
  p[i + 32] = __vimax3_s32_relu(a, b, c);
  p[i + 64] = __vimin3_s16x2_relu(a, b, c);
  p[i + 96] = __viaddmax_s32_relu(a, b, c);
}
K(compare) {
  U i = threadIdx.x;
  U a = p[i], b = p[i + 32];
  bool hi, lo, ge;
  p[i] = __vibmin_s16x2(a, b, &hi, &lo);
  p[i + 32] = __vibmax_u32(a, b, &ge);
  p[i + 64] = U(hi);
  p[i + 96] = U(lo);
  p[i + 128] = U(ge);
}

template <int N, bool Transpose>
__device__ __forceinline__ void store_tile(U *p) {
  __shared__ __align__(16) U tile[32 * N];
  U i = threadIdx.x;
  U addr = __cvta_generic_to_shared(tile + 4 * (i % (8 * N)));
  // Only the first 8*N lanes provide row addresses.
#define STORE(layout)                                                          \
  if constexpr (N == 1) {                                                      \
    asm volatile("stmatrix.sync.aligned.m8n8.x1" layout                        \
                 ".shared.b16 [%0],{%1};" ::"r"(addr),                         \
                 "r"(p[i])                                                     \
                 : "memory");                                                  \
  } else if constexpr (N == 2) {                                               \
    asm volatile("stmatrix.sync.aligned.m8n8.x2" layout                        \
                 ".shared.b16 [%0],{%1,%2};" ::"r"(addr),                      \
                 "r"(p[i]), "r"(p[i + 32])                                     \
                 : "memory");                                                  \
  } else {                                                                     \
    asm volatile("stmatrix.sync.aligned.m8n8.x4" layout                        \
                 ".shared.b16 [%0],{%1,%2,%3,%4};" ::"r"(addr),                \
                 "r"(p[i]), "r"(p[i + 32]), "r"(p[i + 64]), "r"(p[i + 96])     \
                 : "memory");                                                  \
  }
  if constexpr (Transpose) {
    STORE(".trans")
  } else {
    STORE("")
  }
#undef STORE
  __syncthreads();
  for (int j = 0; j < 32 * N; j += 32)
    p[i + j + 32 * N] = tile[i + j];
}
K(matrix1) { store_tile<1, false>(p); }
K(matrix2) { store_tile<2, false>(p); }
K(matrix4) { store_tile<4, false>(p); }
K(transpose1) { store_tile<1, true>(p); }
K(transpose2) { store_tile<2, true>(p); }
K(transpose4) { store_tile<4, true>(p); }
