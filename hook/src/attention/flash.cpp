// SPDX-License-Identifier: MPL-2.0
#include <aotriton/flash.h>
using namespace aotriton;
using namespace aotriton::v3::flash;

// Dense, fixed length BHSD. Caller owns all allocations on the default stream.
extern "C" int rcd_flash_strided(int backward, int bf, int causal, float scale,
                                 int batch, int heads, int seq, int dim,
                                 int kv_heads, int kv_seq, intptr_t *args,
                                 const int *strides) {
  const uint64_t b = batch, h = heads, s = seq, d = dim;
  auto tensor = [&](int n, DType type) {
    const bool kv = n == 1 || n == 2 || n == 7 || n == 8;
    const uint64_t nh = kv ? kv_heads : h, ns = kv ? kv_seq : s;
    if (strides && n != 10) {
      auto st = strides + n * 4;
      return T4(args[n], {b, nh, ns, d},
                {uint64_t(st[0]), uint64_t(st[1]), uint64_t(st[2]), 1}, type);
    }
    return T4(args[n], {b, nh, ns, d}, {nh * ns * d, ns * d, d, 1}, type);
  };
  auto matrix = [&](int n) {
    return T2(args[n], {b * h, s}, {s, 1}, kFloat32);
  };
  auto type = bf ? kBFloat16 : kFloat16;
  auto init = [&](auto &p) {
    p.Q = tensor(0, type);
    p.K = tensor(1, type);
    p.V = tensor(2, type);
    p.B = T4::get_null_tensor(type);
    p.Out = tensor(3, type);
    p.L = matrix(4);
    p.Max_seqlen_q = seq;
    p.Max_seqlen_k = kv_seq;
    p.Sm_scale = scale;
    p.dropout_p = 0;
    p.causal_type = causal ? CausalType::WindowedAttention : CausalType::None;
    p.window_left = seq;
    p.window_right = causal ? 0 : kv_seq;
  };
  try {
    Stream stream;
    if (!backward) {
      attn_fwd_params p;
      init(p);
      p.persistent_atomic_counter = T0(args[5], kInt32);
      return attn_fwd(p, p.kVersion, stream);
    }
    attn_bwd_params p;
    init(p);
    p.DO = tensor(5, type);
    p.DQ = tensor(6, type);
    p.DK = tensor(7, type);
    p.DV = tensor(8, type);
    p.DB = T4::get_null_tensor(type);
    p.D.eager = matrix(9);
    p.DQ_ACC.eager = tensor(10, kFloat32);
    return attn_bwd(p, p.kVersion, stream);
  } catch (...) {
    return -1;
  }
}

extern "C" int rcd_flash(int backward, int bf, int causal, float scale,
                         int batch, int heads, int seq, int dim, int kv_heads,
                         int kv_seq, intptr_t *args) {
  return rcd_flash_strided(backward, bf, causal, scale, batch, heads, seq, dim,
                           kv_heads, kv_seq, args, nullptr);
}
