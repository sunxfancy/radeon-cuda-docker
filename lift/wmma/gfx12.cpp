// SPDX-License-Identifier: MPL-2.0
// Freestanding device helpers for ZLUDA's wave32 m16n8 PTX ABI.
using U = unsigned;
template <class T, int N> using V = T __attribute__((ext_vector_type(N)));
using VU8 = V<U, 8>;
using U4 = V<U, 4>;
using U2 = V<U, 2>;
using F4 = V<float, 4>;
using F8 = V<float, 8>;
using I8 = V<int, 8>;
using I2 = V<int, 2>;
using H8 = V<_Float16, 8>;
using S8 = V<short, 8>;

static inline U gather(U x, U lane) {
  return __builtin_amdgcn_ds_bpermute(lane * 4, x);
}
static inline U lane_id() { return __builtin_amdgcn_mbcnt_lo(~0u, 0); }
// Two select stages implement XOR by a lane-dependent index without
// lowering a dynamic vector access to a large chain of compares.
static inline U4 flip(U4 x, U mask) {
  x = (mask & 1) ? x.yxwz : x;
  x = (mask & 2) ? x.zwxy : x;
  return x;
}
// Exchange register index with lane bits using an XOR transpose. Each
// bpermute reads a distinct source word, including when the K half differs.
static inline U4 operand(U4 src, U l, bool b) {
  U4 tmp;
  src = flip(src, l);
  U slot = b ? (l >> 4) : (l >> 3);
#pragma unroll
  for (U j = 0; j < 4; j++)
    tmp[j] = gather(src[j], 4 * (l & 7) + (j ^ slot));
  return flip(tmp, slot);
}
static inline U key(U l) { return (l & 1) | ((l >> 3) & 2); }
static inline V<U, 8> accumulator(U4 src, U l) {
  VU8 tmp;
  src = flip(src, l >> 2);
#pragma unroll
  for (U j = 0; j < 8; j++)
    tmp[j] = gather(src[j & 3], 4 * (j ^ key(l)) + ((l >> 1) & 3));
  return __builtin_shufflevector(flip(tmp.lo, key(l)), flip(tmp.hi, key(l)), 0,
                                 1, 2, 3, 4, 5, 6, 7);
}
static inline U4 result(VU8 src, U l) {
  U4 tmp;
  U4 selected = flip((l & 8) ? src.hi : src.lo, key(l));
#pragma unroll
  for (U j = 0; j < 4; j++) {
    U s = j ^ ((l >> 2) & 3);
    U from = (l & 3) * 2 + (s & 1) + 8 * (s & 2);
    tmp[j] = gather(selected[j], from + ((l >> 1) & 8));
  }
  return flip(tmp, l >> 2);
}
#define CAST(T, x) __builtin_bit_cast(T, x)
template <bool bf> static inline F4 half_mma(U4 a, U2 b, F4 c) {
  U l = lane_id();
  U4 x = operand(a, l, false), y = operand(U4{b[0], b[1], 0, 0}, l, true);
  F8 acc = CAST(F8, accumulator(CAST(U4, c), l));
  if constexpr (bf)
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(CAST(S8, x),
                                                            CAST(S8, y), acc);
  else
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(CAST(H8, x),
                                                           CAST(H8, y), acc);
  return CAST(F4, result(CAST(VU8, acc), l));
}
extern "C" F4 rcd_f16(U4 a, U2 b, F4 c) { return half_mma<false>(a, b, c); }
extern "C" F4 rcd_bf16(U4 a, U2 b, F4 c) { return half_mma<true>(a, b, c); }
extern "C" U4 rcd_s8(U4 a, U2 b, U4 c) {
  U l = lane_id();
  // Each half of K=32 is an independent WMMA. The high lane bit
  // chooses one of two pairs of packed words within that half.
  I8 acc = CAST(I8, accumulator(c, l));
#pragma unroll
  for (U k = 0; k < 2; k++) {
    I2 x, y;
#pragma unroll
    for (U j = 0; j < 2; j++) {
      U from = 4 * (l & 7) + 2 * (l >> 4) + j;
      U lo = gather(a[2 * k], from), hi = gather(a[2 * k + 1], from);
      x[j] = (l & 8) ? hi : lo;
      y[j] = gather(b[k], from);
    }
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, y,
                                                           acc, false);
  }
  return result(CAST(VU8, acc), l);
}

// RDNA4 column bit 3 lives in the lane id. The two PTX fragments
// occupy disjoint columns, each spanning all eight accumulator words.
static inline VU8 pair_result(VU8 src, U l) {
  // XOR transpose between the lane column bit and the register row bit.
  U4 low = flip((l & 8) ? src.hi : src.lo, key(l));
  U4 high = flip((l & 8) ? src.lo : src.hi, key(l));
  U4 a, b;
#pragma unroll
  for (U j = 0; j < 4; j++) {
    U s = j ^ ((l >> 2) & 3);
    U from = (l & 3) * 2 + (s & 1) + 8 * (s & 2) + ((l >> 1) & 8);
    U x = gather(low[j], from);
    U y = gather(high[j], from ^ 8);
    a[j] = (l & 16) ? y : x;
    b[j] = (l & 16) ? x : y;
  }
  return __builtin_shufflevector(flip(a, l >> 2), flip(b, l >> 2), 0, 1, 2, 3,
                                 4, 5, 6, 7);
}
// Inverse transpose. Flip the source half by the source row bit
// before exchanging registers with lane bits.
static inline VU8 pair_acc(U4 a, U4 b, U l) {
  U4 low = flip((l & 16) ? b : a, l >> 2);
  U4 high = flip((l & 16) ? a : b, l >> 2);
  U4 x, y;
#pragma unroll
  for (U j = 0; j < 4; j++) {
    U from = 4 * (j ^ key(l)) + ((l >> 1) & 3) + ((l & 8) * 2);
    U u = gather(low[j], from);
    U v = gather(high[j], from ^ 16);
    x[j] = (l & 8) ? v : u;
    y[j] = (l & 8) ? u : v;
  }
  return __builtin_shufflevector(flip(x, key(l)), flip(y, key(l)), 0, 1, 2, 3,
                                 4, 5, 6, 7);
}
template <bool bf> static inline F8 pair_mma(U4 a, U2 b, F4 c, U2 d, F4 e) {
  U l = lane_id();
  U4 x = operand(a, l, false);
  U4 y = operand(U4{b[0], d[0], b[1], d[1]}, l, false);
  F8 acc = CAST(F8, pair_acc(CAST(U4, c), CAST(U4, e), l));
  if constexpr (bf)
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(CAST(S8, x),
                                                            CAST(S8, y), acc);
  else
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(CAST(H8, x),
                                                           CAST(H8, y), acc);
  return CAST(F8, pair_result(CAST(VU8, acc), l));
}
extern "C" F8 rcd_pair_f16(U4 a, U2 b, F4 c, U2 d, F4 e) {
  return pair_mma<false>(a, b, c, d, e);
}
extern "C" F8 rcd_pair_bf16(U4 a, U2 b, F4 c, U2 d, F4 e) {
  return pair_mma<true>(a, b, c, d, e);
}

extern "C" VU8 rcd_pair_s8(U4 a, U2 b, U4 c, U2 d, U4 e) {
  U l = lane_id();
  I8 acc = CAST(I8, pair_acc(c, e, l));
#pragma unroll
  for (U k = 0; k < 2; k++) {
    I2 x, y;
#pragma unroll
    for (U j = 0; j < 2; j++) {
      U from = 4 * (l & 7) + 2 * (l >> 4) + j;
      U lo = gather(a[2 * k], from), hi = gather(a[2 * k + 1], from);
      U left = gather(b[k], from), right = gather(d[k], from);
      x[j] = (l & 8) ? hi : lo;
      y[j] = (l & 8) ? right : left;
    }
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, y,
                                                           acc, false);
  }
  return pair_result(CAST(VU8, acc), l);
}

// K-major shared operands already arrive in hardware order. Only the
// last product restores the visible SASS accumulator layout.
template <bool BF, bool Last>
static inline F8 chain_mma(U4 a, U2 b, F4 c, U2 d, F4 e) {
  U4 y = __builtin_shufflevector(b, d, 0, 1, 2, 3);
  F8 acc = __builtin_shufflevector(c, e, 0, 1, 2, 3, 4, 5, 6, 7);
  if constexpr (BF)
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(CAST(S8, a),
                                                            CAST(S8, y), acc);
  else
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(CAST(H8, a),
                                                           CAST(H8, y), acc);
  if constexpr (Last)
    return CAST(F8, pair_result(CAST(VU8, acc), lane_id()));
  return acc;
}
extern "C" F8 rcd_pair_f16_step(U4 a, U2 b, F4 c, U2 d, F4 e) {
  return chain_mma<false, false>(a, b, c, d, e);
}
extern "C" F8 rcd_pair_f16_last(U4 a, U2 b, F4 c, U2 d, F4 e) {
  return chain_mma<false, true>(a, b, c, d, e);
}
extern "C" F8 rcd_pair_bf16_step(U4 a, U2 b, F4 c, U2 d, F4 e) {
  return chain_mma<true, false>(a, b, c, d, e);
}
extern "C" F8 rcd_pair_bf16_last(U4 a, U2 b, F4 c, U2 d, F4 e) {
  return chain_mma<true, true>(a, b, c, d, e);
}

// SW128 fragments read directly in RDNA4 lane order. Keep C/D in PTX order.
template<bool Last> static inline F8 lds_mma(U4 a, U2 b, F4 c, U2 d, F4 e) {
  U l = lane_id();
  U4 y = __builtin_shufflevector(b, d, 0, 1, 2, 3);
  F8 acc = CAST(F8, pair_acc(CAST(U4, c), CAST(U4, e), l));
  acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(CAST(H8, a),
                                                         CAST(H8, y), acc);
  if constexpr (Last)
    return CAST(F8, pair_result(CAST(VU8, acc), l));
  return acc;
}
extern "C" F8 rcd_pair_f16_lds(U4 a, U2 b, F4 c, U2 d, F4 e) {
  return lds_mma<true>(a,b,c,d,e);
}
extern "C" F8 rcd_pair_f16_first(U4 a, U2 b, F4 c, U2 d, F4 e) {
  return lds_mma<false>(a,b,c,d,e);
}
