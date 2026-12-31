// SPDX-License-Identifier: MPL-2.0
// CUTLASS 3 device kernel with a CuTe Hopper tiled MMA mainloop.
#include <cute/tensor.hpp>
#include <cutlass/device_kernel.h>
using namespace cute;
#ifndef RCD_CUTLASS_K
#define RCD_CUTLASS_K 16
#endif
struct HopperGemm {
  static constexpr int K = RCD_CUTLASS_K;
  static_assert(K == 16 || K == 64);
  using T = cutlass::half_t;
  struct Params {
    const T *a, *b;
    float *c;
  };
  static constexpr int MaxThreadsPerBlock = 128, MinBlocksPerMultiprocessor = 1;

  __device__ void operator()(Params const &p, char *) {
    auto la =
        tile_to_shape(GMMA::Layout_K_INTER_Atom<T>{}, make_shape(_64{}, Int<K>{}));
    auto lb =
        tile_to_shape(GMMA::Layout_K_INTER_Atom<T>{}, make_shape(_16{}, Int<K>{}));
    __shared__ __align__(128) T sa[64 * K], sb[16 * K];
    auto A = make_tensor(make_smem_ptr(sa), la);
    auto B = make_tensor(make_smem_ptr(sb), lb);
    auto C = make_tensor(make_gmem_ptr(p.c + blockIdx.x * 1024),
                         make_shape(_64{}, _16{}), make_stride(_16{}, _1{}));
    auto mma = make_tiled_mma(
        SM90_64x16x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>{});
    auto thr = mma.get_thread_slice(threadIdx.x);
    auto D = thr.partition_C(C);
    auto acc = thr.make_fragment_C(D);
    clear(acc);
    auto a = thr.make_fragment_A(thr.partition_A(A));
    auto b = thr.make_fragment_B(thr.partition_B(B));
    unsigned i = threadIdx.x;
#pragma unroll
    for (int j = 0; j < K / 2; j++)
      sa[i + j * 128] = p.a[blockIdx.x * 64 * K + i + j * 128];
#pragma unroll
    for (int j = 0; j < K / 8; j++)
      sb[i + j * 128] = p.b[blockIdx.x * 16 * K + i + j * 128];
    __syncthreads();
    mma.accumulate_ = GMMA::ScaleOut::Zero;
    warpgroup_arrive();
#pragma unroll
    for (int j = 0; j < K / 16; j++) {
      cute::gemm(mma, a(_, _, j), b(_, _, j), acc);
      mma.accumulate_ = GMMA::ScaleOut::One;
    }
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    cute::copy(acc, D);
  }
};
template __global__ void cutlass::device_kernel<HopperGemm>(
    CUTLASS_GRID_CONSTANT HopperGemm::Params const);
