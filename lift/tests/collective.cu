// SPDX-License-Identifier: MPL-2.0
#include <cuda.h>
using U = unsigned;
#define K(name) extern "C" __global__ void name(U *p)
K(bulk) {
  __shared__ __align__(128) U tile[32];
  U i = threadIdx.x;
  tile[i] = p[i] ^ 123;
  __syncthreads();
  U s = __cvta_generic_to_shared(tile);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (!i)
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group [%0],[%1],128; "
        "cp.async.bulk.commit_group; cp.async.bulk.wait_group 0;" ::"l"(p + 32),
        "r"(s)
        : "memory");
}
extern "C" __global__ void tensor_in(U *p, const CUtensorMap *map) {
  __shared__ __align__(128) U tile[32];
  __shared__ unsigned long long bar;
  U i = threadIdx.x;
  U s = __cvta_generic_to_shared(tile), b = __cvta_generic_to_shared(&bar);
  if (!i)
    asm volatile(
        "mbarrier.init.shared.b64 [%0],1; fence.proxy.async.shared::cta; "
        "mbarrier.arrive.expect_tx.shared.b64 _,[%0],128; "
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::"
        "bytes [%1],[%2,{%3,%4}],[%0];" ::"r"(b),
        "r"(s), "l"(map), "r"(2), "r"(1)
        : "memory");
  __syncthreads();
  asm volatile("{.reg .pred q; L: mbarrier.try_wait.parity.shared.b64 "
               "q,[%0],0; @!q bra L;}" ::"r"(b)
               : "memory");
  p[i + 32] = tile[i];
}
K(inbound) {
  __shared__ __align__(128) U tile[32];
  __shared__ unsigned long long bar;
  U i = threadIdx.x;
  U s = __cvta_generic_to_shared(tile), b = __cvta_generic_to_shared(&bar);
  if (!i)
    asm volatile(
        "mbarrier.init.shared.b64 [%0],1; fence.proxy.async.shared::cta; "
        "mbarrier.arrive.expect_tx.shared.b64 _,[%0],128; "
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%1],[%2],128,[%0];" ::"r"(b),
        "r"(s), "l"(p)
        : "memory");
  __syncthreads();
  asm volatile("{.reg .pred q; L: mbarrier.try_wait.parity.shared.b64 "
               "q,[%0],0; @!q bra L;}" ::"r"(b)
               : "memory");
  p[i + 32] = tile[i];
}
template <int mode> __device__ __forceinline__ void product(U *p) {
  __shared__ __align__(128) U a[512], b[64];
  U i = threadIdx.x;
  for (int j = 0; j < 512; j += 128)
    a[i + j] = p[i + j];
  if (i < 64)
    b[i] = p[i + 512];
  __syncthreads();
  unsigned long long ad =
      (__cvta_generic_to_shared(a) >> 4) | (8ull << 16) | (16ull << 32);
  unsigned long long bd =
      (__cvta_generic_to_shared(b) >> 4) | (8ull << 16) | (16ull << 32);
  U x, y, z, w;
#define MMA(kind, scale)                                                       \
  asm volatile(                                                                \
      "wgmma.fence.sync.aligned; wgmma.mma_async.sync.aligned." kind           \
      " {%0,%1,%2,%3},%4,%5,0" scale                                           \
      "; wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;"    \
      : "=r"(x), "=r"(y), "=r"(z), "=r"(w)                                     \
      : "l"(ad), "l"(bd)                                                       \
      : "memory")
  if constexpr (mode == 0)
    MMA("m64n8k16.f32.f16.f16", ",1,1,0,0");
  if constexpr (mode == 1)
    MMA("m64n8k16.f32.bf16.bf16", ",1,1,0,0");
  if constexpr (mode == 2)
    MMA("m64n8k32.s32.s8.s8", "");
  if constexpr (mode == 3)
    MMA("m64n8k32.f32.e4m3.e4m3", ",1,1");
  if constexpr (mode == 4)
    MMA("m64n8k256.s32.b1.b1.and.popc", "");
#undef MMA
  reinterpret_cast<uint4 *>(p + 576)[i] = make_uint4(x, y, z, w);
}
K(gemm) { product<0>(p); }
K(bf16) { product<1>(p); }
K(int8mm) { product<2>(p); }
K(fp8mm) { product<3>(p); }
K(binarymm) { product<4>(p); }
extern "C" __global__ void tensor(U *p, const CUtensorMap *map) {
  __shared__ __align__(128) U tile[32];
  U i = threadIdx.x;
  tile[i] = p[i] ^ 123;
  __syncthreads();
  U s = __cvta_generic_to_shared(tile);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (!i)
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group "
                 "[%0,{%1,%2}],[%3]; cp.async.bulk.commit_group; "
                 "cp.async.bulk.wait_group 0;" ::"l"(map),
                 "r"(2), "r"(1), "r"(s)
                 : "memory");
}
extern "C" __global__ void __cluster_dims__(2, 1, 1) cluster(U *p) {
  __shared__ U tile[32];
  U i = threadIdx.x, idx = blockIdx.x * 32 + i;
  tile[i] = p[idx];
  U r = blockIdx.x % 2 ^ 1, s = __cvta_generic_to_shared(tile + i), v;
  asm volatile(
      "barrier.cluster.arrive; barrier.cluster.wait; ld.shared::cluster.u32 "
      "%0,[%1]; barrier.cluster.arrive; barrier.cluster.wait;"
      : "=r"(v)
      : "r"((s & 0xffffff) | (r << 24))
      : "memory");
  p[idx + 128] = v;
}
template <int mode> __device__ void pair_product(U *p) {
  __shared__ __align__(128) U a[512], b[128];
  U i = threadIdx.x;
  for (int j = 0; j < 512; j += 128)
    a[i + j] = p[i + j];
  b[i] = p[i + 512];
  __syncthreads();
  unsigned long long ad =
      (__cvta_generic_to_shared(a) >> 4) | (8ull << 16) | (16ull << 32);
  unsigned long long bd =
      (__cvta_generic_to_shared(b) >> 4) | (8ull << 16) | (16ull << 32);
  U x[8];
#define DOT(kind, scale, mods)                                                 \
  "wgmma.mma_async.sync.aligned.m64n16" kind                                   \
  " {%0,%1,%2,%3,%4,%5,%6,%7},%8,%9," scale mods ";"
#define PAIR(kind, mods)                                                       \
  asm volatile("wgmma.fence.sync.aligned;" DOT(kind, "0", mods)                \
                   DOT(kind, "1", mods) "wgmma.commit_group.sync.aligned; "    \
                                        "wgmma.wait_group.sync.aligned 0;"     \
               : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]),   \
                 "=r"(x[5]), "=r"(x[6]), "=r"(x[7])                            \
               : "l"(ad), "l"(bd)                                              \
               : "memory")
  if constexpr (mode == 0)
    PAIR("k16.f32.f16.f16", ",1,1,0,0");
  if constexpr (mode == 1)
    PAIR("k16.f32.bf16.bf16", ",1,1,0,0");
  if constexpr (mode == 2)
    PAIR("k32.s32.s8.s8", "");
#undef PAIR
#undef DOT
  for (int j = 0; j < 8; j++)
    p[640 + 128 * j + i] = x[j];
}
K(accumulate) { pair_product<0>(p); }
K(pairbf) { pair_product<1>(p); }
K(pairs8) { pair_product<2>(p); }
K(bulk_reduce) {
  __shared__ __align__(128) U tile[32];
  U i = threadIdx.x;
  tile[i] = p[i];
  __syncthreads();
  U s = __cvta_generic_to_shared(tile);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (!i)
    asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 "
                 "[%0],[%1],128; cp.async.bulk.commit_group; "
                 "cp.async.bulk.wait_group 0;" ::"l"(p + 32),
                 "r"(s)
                 : "memory");
}
